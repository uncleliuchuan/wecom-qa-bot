"""企业微信「智能机器人」URL 回调模式接入。

与长连接模式二选一：在后台「API 模式 → 使用 URL 回调」下填 URL/Token/EncodingAESKey。

协议与自建应用回调的共性：
  - 签名 msg_signature = SHA1(sort(token, timestamp, nonce, encrypt))
  - AES-256-CBC 加解密，EncodingAESKey 43 字符
差异：
  - 消息体是 JSON（非 XML），解密后是 JSON 对象
  - 回复：优先用回调里的 response_url 主动 POST 明文 JSON；
          或在响应体中返回加密后的回复（此处两种均实现）

注册方式：在 server.py 里 `app.include_router(aibot_router)`。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse

from src.config import get_settings
from src.crypto import decode_aes_key, decrypt_msg, encrypt_msg, verify_signature

logger = logging.getLogger(__name__)

aibot_router = APIRouter()


def _verify(msg_signature: str, timestamp: str, nonce: str, encrypt: str) -> bool:
    settings = get_settings()
    return verify_signature(
        settings.wechat_token, timestamp, nonce, encrypt, msg_signature
    )


def _decrypt(encrypt: str) -> Dict[str, Any]:
    settings = get_settings()
    aes = decode_aes_key(settings.wechat_encoding_aes_key)
    plain = decrypt_msg(encrypt, aes, settings.wechat_corp_id)
    return json.loads(plain)


def _encrypt(obj: Dict[str, Any]) -> str:
    settings = get_settings()
    aes = decode_aes_key(settings.wechat_encoding_aes_key)
    return encrypt_msg(json.dumps(obj, ensure_ascii=False), aes, settings.wechat_corp_id)


@aibot_router.get("/aibot/callback")
async def aibot_verify(
    msg_signature: str, timestamp: str, nonce: str, echostr: str
):
    """URL 有效性验证：验签 → 解密 echostr → 返回解密明文。"""
    if not _verify(msg_signature, timestamp, nonce, echostr):
        raise HTTPException(status_code=403, detail="invalid signature")
    try:
        settings = get_settings()
        aes = decode_aes_key(settings.wechat_encoding_aes_key)
        plain = decrypt_msg(echostr, aes, settings.wechat_corp_id)
    except Exception as exc:
        logger.warning("aibot echostr decrypt failed: %s", exc)
        raise HTTPException(status_code=400, detail="decrypt failed")
    return PlainTextResponse(plain)


@aibot_router.post("/aibot/callback")
async def aibot_message(request: Request):
    """接收消息：解密 JSON → RAG+LLM 生成 → 加密回复（同步响应）。"""
    qp = request.query_params
    msg_signature = qp.get("msg_signature", "")
    timestamp = qp.get("timestamp", "")
    nonce = qp.get("nonce", "")
    raw = (await request.body()).decode("utf-8", errors="replace")

    # 加密消息体：{"encrypt": "..."}；部分版本直接是密文字符串
    encrypt = raw
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            encrypt = parsed.get("encrypt") or parsed.get("Encrypt") or raw
    except Exception:
        pass

    if not _verify(msg_signature, timestamp, nonce, encrypt):
        raise HTTPException(status_code=403, detail="invalid signature")

    try:
        inbound = _decrypt(encrypt)
    except Exception as exc:
        logger.warning("aibot message decrypt failed: %s", exc)
        raise HTTPException(status_code=400, detail="decrypt failed")

    msgtype = inbound.get("msgtype", "")
    settings = get_settings()
    user_id = ((inbound.get("from") or {}).get("userid") or "").strip()
    file_ctx = None
    images: list = []
    question = ""

    if msgtype not in ("text", "image", "mixed", "file"):
        reply_text = f"[{msgtype}] 该消息类型暂未支持，请发送文本、图片或文件。"
    else:
        from src.media import extract_images_and_text, extract_file
        aes_kw = {"encoding_aes_key": settings.wechat_encoding_aes_key}
        try:
            content = extract_images_and_text(inbound, **aes_kw)
        except Exception as exc:
            logger.warning("webhook extract media failed: %s", exc)
            content = {"text": (inbound.get("text") or {}).get("content", ""), "images": []}
        question = (content["text"] or "").strip()
        images = content["images"]
        if question.startswith("@"):
            question = question.split(None, 1)[-1]

        # 文件消息：解密解码后缓存，配合后续提问分析
        if msgtype == "file":
            try:
                f = extract_file(inbound, **aes_kw)
            except Exception as exc:
                logger.warning("webhook extract file failed: %s", exc)
                f = {"filename": "", "text": "", "raw": b""}
            if f.get("text"):
                from src.file_store import get_file_store
                get_file_store().put(user_id, f["filename"], f["text"])
                file_ctx = {"filename": f["filename"], "text": f["text"]}
                if not question:
                    question = "请分析这个文件，给出内容概要和最值得关注的问题点。"
            else:
                reply_text = "文件下载失败，或不是可分析的文本格式，请重新发送。"
        # 文本/图片提问时关联最近文件
        if file_ctx is None and getattr(settings, "file_analysis_enabled", True):
            from src.file_store import get_file_store
            cached = get_file_store().get(user_id)
            if cached:
                file_ctx = {"filename": cached.filename, "text": cached.text}

        if "reply_text" not in locals():
            from src.aibot_service import get_aibot_service
            try:
                result = await get_aibot_service().answer(
                    question, user_id, images=images, file=file_ctx
                )
                reply_text = result["answer"]
            except Exception as exc:
                logger.error("aibot webhook answer error: %s", exc)
                from src.aibot_service import _friendly_error
                reply_text = _friendly_error(exc)

    reply_obj = {
        "msgtype": "text",
        "text": {"content": reply_text[:2048]},
    }
    # 加密回复体（企微对加密回调的同步响应要求）
    encrypted_reply = _encrypt(reply_obj)
    return PlainTextResponse(encrypted_reply)
