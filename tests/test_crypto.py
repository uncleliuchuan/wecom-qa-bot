import base64
import os

import pytest

from src import crypto


def test_signature_roundtrip():
    sig = crypto.compute_signature("token", "1234567890", "nonce", "msg")
    assert crypto.verify_signature("token", "1234567890", "nonce", "msg", sig)
    assert not crypto.verify_signature("token", "1234567890", "nonce", "msg", "bad")


def test_decode_aes_key():
    raw = os.urandom(32)
    key = base64.b64encode(raw).decode("ascii").rstrip("=")
    assert crypto.decode_aes_key(key) == raw
    with pytest.raises(ValueError):
        crypto.decode_aes_key("short")


def test_encrypt_decrypt_roundtrip():
    key = os.urandom(32)
    plain = "<xml><Content>hello</Content></xml>"
    appid = "ww1234567890"
    cipher = crypto.encrypt_msg(plain, key, appid)
    assert crypto.decrypt_msg(cipher, key, appid) == plain


def test_decrypt_appid_mismatch():
    key = os.urandom(32)
    cipher = crypto.encrypt_msg("hello", key, "ww123")
    with pytest.raises(ValueError):
        crypto.decrypt_msg(cipher, key, "ww456")
