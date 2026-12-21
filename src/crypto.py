import base64
import hashlib
import secrets as pysecrets
import struct

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes


def _sha1(data: str) -> str:
    return hashlib.sha1(data.encode("utf-8")).hexdigest()


def compute_signature(token: str, timestamp: str, nonce: str, msg: str) -> str:
    """根据企微算法生成 SHA1 签名（用于构造响应签名）。"""
    parts = sorted([token, timestamp, nonce, msg])
    return _sha1("".join(parts))


def verify_signature(token: str, timestamp: str, nonce: str, msg: str, sig: str) -> bool:
    """校验企微回调签名，常量时间比较防止时序攻击。"""
    parts = sorted([token, timestamp, nonce, msg])
    expected = _sha1("".join(parts))
    return pysecrets.compare_digest(expected, sig)


def decode_aes_key(encoding_aes_key: str) -> bytes:
    """将 43/44 字符的 EncodingAESKey 解码为 32 字节 AES 密钥。"""
    key = encoding_aes_key.strip()
    pad_len = (4 - len(key) % 4) % 4
    if pad_len:
        key += "=" * pad_len
    raw = base64.b64decode(key)
    if len(raw) != 32:
        raise ValueError(f"invalid aes key length: {len(raw)}")
    return raw


def _pkcs7_pad(data: bytes, block_size: int = 32) -> bytes:
    pad_len = block_size - len(data) % block_size
    return data + bytes([pad_len] * pad_len)


def _pkcs7_unpad(data: bytes, block_size: int = 32) -> bytes:
    if not data:
        raise ValueError("empty data")
    pad_len = data[-1]
    if pad_len < 1 or pad_len > block_size:
        raise ValueError("invalid padding length")
    if data[-pad_len:] != bytes([pad_len] * pad_len):
        raise ValueError("invalid padding content")
    return data[:-pad_len]


def _aes_cbc_encrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    encryptor = cipher.encryptor()
    return encryptor.update(data) + encryptor.finalize()


def _aes_cbc_decrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    decryptor = cipher.decryptor()
    return decryptor.update(data) + decryptor.finalize()


def encrypt_msg(plain: str, aes_key: bytes, appid: str) -> str:
    """加密明文为企微格式的 Base64 密文。"""
    plain_bytes = plain.encode("utf-8")
    random_bytes = pysecrets.token_bytes(16)
    length_bytes = struct.pack(">I", len(plain_bytes))
    appid_bytes = appid.encode("utf-8")
    full = random_bytes + length_bytes + plain_bytes + appid_bytes
    padded = _pkcs7_pad(full, 32)
    iv = aes_key[:16]
    encrypted = _aes_cbc_encrypt(aes_key, iv, padded)
    return base64.b64encode(encrypted).decode("ascii")


def decrypt_msg(cipher: str, aes_key: bytes, appid: str) -> str:
    """解密密文，校验尾部 appid 并返回明文。"""
    raw = base64.b64decode(cipher)
    iv = aes_key[:16]
    decrypted = _aes_cbc_decrypt(aes_key, iv, raw)
    unpadded = _pkcs7_unpad(decrypted, 32)
    if len(unpadded) < 20:
        raise ValueError("decrypted data too short")
    length = struct.unpack(">I", unpadded[16:20])[0]
    content = unpadded[20 : 20 + length]
    trailing = unpadded[20 + length :]
    if trailing.decode("utf-8") != appid:
        raise ValueError("appid mismatch")
    return content.decode("utf-8")
