"""企微智能机器人多媒体资源处理：下载 + 解密 + 转 data URL。

长连接模式下，image/file/video 回调里给的是加密资源的 url 和对应的 aeskey
（每个 url 唯一，32 字节 UTF-8 字符串，直接作为密钥，IV 取前 16 字节，
AES-256-CBC + PKCS#7 填充）。下载后必须用该 aeskey 解密才能使用。

URL 回调模式则用统一的 Encoding-AESKey 解密，本模块也提供兼容入口。

对外主要函数：
    image_to_data_url(url, aeskey) -> "data:image/...;base64,...."
    extract_images_and_text(body)  -> {"text": str, "images": [data_url, ...]}
"""

from __future__ import annotations

import base64
import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 单张图片上限 10MB
MAX_FILE_BYTES = 20 * 1024 * 1024   # 单个文件上限 20MB（解密后）
MAX_ANALYZE_CHARS = 120_000         # 送入模型的文本上限（约 12 万字符）
DOWNLOAD_TIMEOUT = 20.0


def _normalize_aeskey(aeskey: str, raw_key: Optional[bytes] = None) -> bytes:
    """把回调里的 aeskey 归一化为 32 字节密钥。

    企微不同版本/不同消息类型下 aeskey 有三种形态：
      1) 32 字节明文 UTF-8 字符串（老版长连接）
      2) 32 字节密钥的 base64 文本（43 字符无 padding 或 44 字符带 padding）
      3) URL 回调的 EncodingAESKey（本身已是 base64，由调用方传入 raw_key）
    之前直接对形态 2 做 utf-8 编码得到 43 字节，导致「aeskey 长度必须为 32 字节，实际 43」，
    图片明明下载成功却无法交给模型识别。
    """
    if raw_key is not None:
        key = raw_key
    else:
        key = (aeskey or "").encode("utf-8")
    if len(key) == 32:
        return key
    # base64 形态：先补齐 padding 再解码
    try:
        import base64 as _b64
        padded = aeskey + "=" * (-len(aeskey) % 4)
        decoded = _b64.b64decode(padded, validate=True)
        if len(decoded) == 32:
            return decoded
    except Exception:
        pass
    raise ValueError(f"aeskey 长度必须为 32 字节（或可解码为 32 字节的 base64），实际 {len(key)}")


def _decrypt_media(encrypted: bytes, aeskey: str = "",
                   raw_key: Optional[bytes] = None) -> bytes:
    """用回调里的 aeskey 解密多媒体资源（AES-256-CBC，IV=密钥前16字节）。"""
    key = _normalize_aeskey(aeskey, raw_key)
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    cipher = Cipher(algorithms.AES(key), modes.CBC(key[:16]))
    decryptor = cipher.decryptor()
    padded = decryptor.update(encrypted) + decryptor.finalize()
    if not padded:
        return b""
    pad_len = padded[-1]
    if 1 <= pad_len <= 32 and padded[-pad_len:] == bytes([pad_len]) * pad_len:
        return padded[:-pad_len]
    return padded


def _is_plain_image(data: bytes) -> bool:
    """下载到的字节是否已经是明文图片（企微部分图片 URL 直接返回明文）。"""
    return (data.startswith(b"\x89PNG\r\n\x1a\n")
            or data.startswith(b"\xff\xd8\xff")
            or (data.startswith(b"GIF87a") or data.startswith(b"GIF89a"))
            or (data.startswith(b"RIFF") and len(data) >= 12 and data[8:12] == b"WEBP")
            or data.startswith(b"BM"))


def _guess_mime(data: bytes, url: str = "") -> str:
    """按文件头识别图片类型，识别不出时回落到 jpeg。"""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    lower = url.lower()
    for ext, mime in ((".png", "image/png"), (".jpg", "image/jpeg"),
                      (".jpeg", "image/jpeg"), (".gif", "image/gif"),
                      (".webp", "image/webp")):
        if ext in lower:
            return mime
    return "image/jpeg"


def image_to_data_url(url: str, aeskey: str = "",
                      client: Optional[httpx.Client] = None,
                      encoding_aes_key: str = "") -> str:
    """下载企微图片资源，解密后转成可直接喂给多模态模型的 data URL。

    :param url: 回调 body.image.url（5 分钟内有效）
    :param aeskey: 长连接下 body.image.aeskey（32 字节明文字符串）
    :param encoding_aes_key: URL 回调模式的统一 EncodingAESKey（base64 字符串）
    :return: data:image/xxx;base64,...
    """
    if not url:
        raise ValueError("图片 url 为空")
    raw_key: Optional[bytes] = None
    if encoding_aes_key and not aeskey:
        import base64 as _b64
        raw_key = _b64.b64decode(encoding_aes_key + "=" * (-len(encoding_aes_key) % 4))
    own = client is None
    cli = client or httpx.Client(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True)
    try:
        resp = cli.get(url)
        resp.raise_for_status()
        raw = resp.content
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f"图片过大：{len(raw)} 字节，上限 {MAX_IMAGE_BYTES}")
        # 明文图片直接用；否则按 aeskey 解密（密钥支持明文 32 字节或 base64 形态）
        if _is_plain_image(raw):
            data = raw
        elif aeskey or raw_key:
            data = _decrypt_media(raw, aeskey, raw_key)
        else:
            data = raw
        if not data:
            raise ValueError("图片解密后为空")
        mime = _guess_mime(data, url)
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:{mime};base64,{b64}"
    finally:
        if own:
            cli.close()


def download_file(
    url: str, aeskey: str = "", client: Optional[httpx.Client] = None,
    encoding_aes_key: str = "", max_bytes: int = MAX_FILE_BYTES,
) -> bytes:
    """下载并解密企微文件资源，返回明文字节。

    长连接模式：aeskey 为回调 body.file.aeskey（32 字节明文字符串）。
    URL 回调模式：用统一的 EncodingAESKey（base64）解密。

    :param url: 回调 body.file.url（5 分钟内有效）
    :param aeskey: 长连接下每个 url 唯一的解密密钥
    :param encoding_aes_key: URL 回调模式下的统一 EncodingAESKey
    :param max_bytes: 解密后文件大小上限，超出则拒绝
    """
    if not url:
        raise ValueError("文件 url 为空")
    raw_key: Optional[bytes] = None
    if encoding_aes_key and not aeskey:
        import base64 as _b64
        raw_key = _b64.b64decode(
            encoding_aes_key + "=" * (-len(encoding_aes_key) % 4)
        )
    own = client is None
    cli = client or httpx.Client(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True)
    try:
        resp = cli.get(url)
        resp.raise_for_status()
        encrypted = resp.content
        if aeskey or raw_key:
            try:
                data = _decrypt_media(encrypted, aeskey, raw_key)
            except Exception as exc:
                # 部分链接直接返回明文文件；解密失败时按明文处理，避免整个问答失败
                logger.warning("文件解密失败，尝试按明文处理：%s", exc)
                data = encrypted
        else:
            data = encrypted
        if len(data) > max_bytes:
            raise ValueError(f"文件过大：{len(data)} 字节，上限 {max_bytes}")
        if not data:
            raise ValueError("文件解密后为空")
        return data
    finally:
        if own:
            cli.close()


def decode_file_text(data: bytes, filename: str = "") -> str:
    """把解密后的字节解码为文本，按常见编码依次尝试。

    支持 UTF-8 / UTF-8 BOM / UTF-16 / GBK；二进制文件（含大量 NUL 或
    解码失败）返回空串，调用方据此提示用户该文件不可按文本分析。
    """
    if not data:
        return ""
    # 二进制快速判定：含 NUL 字节基本可判定为非文本
    if b"\x00" in data[:4096]:
        return ""
    candidates = ["utf-8-sig", "utf-8", "utf-16", "gb18030", "gbk", "latin-1"]
    for enc in candidates:
        try:
            text = data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        # latin-1 永不报错，仅作为最后兜底：若乱码比例过高则视为二进制
        if enc == "latin-1":
            printable = sum(1 for c in text if c.isprintable() or c in "\r\n\t")
            if text and printable / len(text) < 0.9:
                return ""
        return text
    return ""


def extract_file(
    body: Dict[str, Any], client: Optional[httpx.Client] = None,
    encoding_aes_key: str = "",
) -> Dict[str, Any]:
    """从消息 body 中提取文件，下载解密并解码为文本。

    返回 {"filename": str, "text": str, "raw": bytes}。
    text 为空表示文件不存在、下载失败或不是文本文件（raw 仍可能非空）。
    """
    result: Dict[str, Any] = {"filename": "", "text": "", "raw": b""}
    file_obj = body.get("file") or {}
    url = file_obj.get("url", "")
    if not url:
        return result
    # 企微文件回调不直接给文件名，尽力从 url 路径猜一个
    filename = file_obj.get("filename") or ""
    if not filename:
        tail = url.split("?")[0].rstrip("/").split("/")[-1]
        filename = tail[:64] if tail else "uploaded_file"
    result["filename"] = filename
    try:
        raw = download_file(url, file_obj.get("aeskey", ""), client, encoding_aes_key)
    except Exception as exc:
        logger.warning("下载/解密文件失败: %s", exc)
        return result
    result["raw"] = raw
    result["text"] = decode_file_text(raw, filename)
    return result


def extract_images_and_text(
    body: Dict[str, Any], client: Optional[httpx.Client] = None,
    encoding_aes_key: str = ""
) -> Dict[str, Any]:
    """从消息 body 中提取文字与图片，统一返回 {"text": str, "images": [...]}。

    支持 text / image / mixed（图文混排）三种 msgtype。图片下载失败时记录日志
    并跳过，不影响文字部分继续问答。
    """
    msgtype = body.get("msgtype", "")
    result: Dict[str, Any] = {"text": "", "images": []}

    def add_image(image_obj: Dict[str, Any]) -> None:
        url = (image_obj or {}).get("url", "")
        aeskey = (image_obj or {}).get("aeskey", "")
        if not url:
            return
        try:
            result["images"].append(
                image_to_data_url(url, aeskey, client, encoding_aes_key)
            )
        except Exception as exc:
            logger.warning("下载/解密图片失败: %s", exc)

    if msgtype == "text":
        result["text"] = (body.get("text") or {}).get("content", "") or ""
    elif msgtype == "image":
        add_image(body.get("image") or {})
    elif msgtype == "mixed":
        for item in (body.get("mixed") or {}).get("msg_item", []) or []:
            if item.get("msgtype") == "text":
                t = (item.get("text") or {}).get("content", "") or ""
                if t:
                    result["text"] = (result["text"] + " " + t).strip()
            elif item.get("msgtype") == "image":
                add_image(item.get("image") or {})

    # 引用消息里的文字也带上（用户常"引用图片+提问"）
    quote = body.get("quote") or {}
    if quote:
        qtext = (quote.get("text") or {}).get("content", "") or ""
        if qtext and qtext not in result["text"]:
            result["text"] = (qtext + "\n" + result["text"]).strip()
        if quote.get("msgtype") == "image":
            add_image(quote.get("image") or {})

    return result


__all__ = [
    "image_to_data_url", "extract_images_and_text",
    "download_file", "decode_file_text", "extract_file",
]
