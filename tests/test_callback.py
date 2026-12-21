import base64
import os
import xml.etree.ElementTree as ET
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from src.config import get_settings
from src.crypto import compute_signature, decode_aes_key, decrypt_msg, encrypt_msg
from src.handlers import build_text_message
from src.llm_client import FALLBACK_REPLY


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("WECHAT_CORP_ID", "ww_test")
    monkeypatch.setenv("WECHAT_TOKEN", "test_token")
    aes = base64.b64encode(os.urandom(32)).decode("ascii").rstrip("=")
    monkeypatch.setenv("WECHAT_ENCODING_AES_KEY", aes)
    monkeypatch.setenv("WECHAT_AGENT_ID", "1000002")
    monkeypatch.setenv("WECHAT_SECRET", "sec")
    monkeypatch.setenv("LLM_GATEWAY_BASE_URL", "http://llm")
    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "key")
    monkeypatch.setenv("LLM_MODEL", "model")
    monkeypatch.setenv("LLM_TIMEOUT", "0.1")
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture
def client(settings):
    from src.server import app

    return TestClient(app)


def _build_encrypt_body(plain_xml: str, settings) -> str:
    aes = decode_aes_key(settings.wechat_encoding_aes_key)
    enc = encrypt_msg(plain_xml, aes, settings.wechat_corp_id)
    return f"<xml><Encrypt><![CDATA[{enc}]]></Encrypt></xml>"


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_url_verify(client, settings):
    echostr = "hello_wecom_callback"
    aes = decode_aes_key(settings.wechat_encoding_aes_key)
    enc = encrypt_msg(echostr, aes, settings.wechat_corp_id)
    ts = "1234567890"
    nonce = "nonce123"
    sig = compute_signature(settings.wechat_token, ts, nonce, enc)
    resp = client.get(
        "/wecom/callback",
        params={
            "msg_signature": sig,
            "timestamp": ts,
            "nonce": nonce,
            "echostr": enc,
        },
    )
    assert resp.status_code == 200
    assert resp.text == echostr


def test_url_verify_bad_signature(client, settings):
    resp = client.get(
        "/wecom/callback",
        params={
            "msg_signature": "bad",
            "timestamp": "1",
            "nonce": "n",
            "echostr": "e",
        },
    )
    assert resp.status_code == 403


def test_text_qa(client, settings, monkeypatch):
    from src import server

    mock = MagicMock()
    mock.ask = AsyncMock(return_value="请登录 OA 提交差旅报销单")
    monkeypatch.setattr(server, "get_llm_client", lambda: mock)

    incoming = build_text_message(
        settings.wechat_corp_id, "ZhangSan", "如何报销差旅费？"
    )
    body = _build_encrypt_body(incoming, settings)
    enc = ET.fromstring(body).find("Encrypt").text
    ts = "123"
    nonce = "abc"
    sig = compute_signature(settings.wechat_token, ts, nonce, enc)
    resp = client.post(
        "/wecom/callback",
        params={"msg_signature": sig, "timestamp": ts, "nonce": nonce},
        content=body,
    )
    assert resp.status_code == 200
    root = ET.fromstring(resp.text)
    cipher = root.find("Encrypt").text
    aes = decode_aes_key(settings.wechat_encoding_aes_key)
    plain = decrypt_msg(cipher, aes, settings.wechat_corp_id)
    assert "OA" in plain


def test_non_text_message(client, settings):
    incoming = (
        "<xml>"
        f"<ToUserName><![CDATA[{settings.wechat_corp_id}]]></ToUserName>"
        "<FromUserName><![CDATA[ZhangSan]]></FromUserName>"
        "<CreateTime>123</CreateTime>"
        "<MsgType><![CDATA[image]]></MsgType>"
        "<PicUrl><![CDATA[http://example.com/pic.jpg]]></PicUrl>"
        "<MsgId>123</MsgId>"
        "<AgentID>1000002</AgentID>"
        "</xml>"
    )
    body = _build_encrypt_body(incoming, settings)
    enc = ET.fromstring(body).find("Encrypt").text
    ts = "123"
    nonce = "abc"
    sig = compute_signature(settings.wechat_token, ts, nonce, enc)
    resp = client.post(
        "/wecom/callback",
        params={"msg_signature": sig, "timestamp": ts, "nonce": nonce},
        content=body,
    )
    assert resp.status_code == 200
    assert resp.text == "success"


def test_invalid_signature(client, settings):
    incoming = build_text_message(
        settings.wechat_corp_id, "ZhangSan", "hello"
    )
    body = _build_encrypt_body(incoming, settings)
    enc = ET.fromstring(body).find("Encrypt").text
    resp = client.post(
        "/wecom/callback",
        params={"msg_signature": "bad", "timestamp": "1", "nonce": "n"},
        content=body,
    )
    assert resp.status_code == 403


def test_invalid_xml(client):
    resp = client.post(
        "/wecom/callback",
        params={"msg_signature": "s", "timestamp": "1", "nonce": "n"},
        content=b"not xml",
    )
    assert resp.status_code == 400


def test_llm_error_returns_fallback(client, settings, monkeypatch):
    from src import server

    async def fail_ask(messages, timeout=None):
        raise RuntimeError("llm down")

    mock = MagicMock()
    mock.ask = fail_ask
    monkeypatch.setattr(server, "get_llm_client", lambda: mock)

    incoming = build_text_message(
        settings.wechat_corp_id, "ZhangSan", "hello"
    )
    body = _build_encrypt_body(incoming, settings)
    enc = ET.fromstring(body).find("Encrypt").text
    ts = "123"
    nonce = "abc"
    sig = compute_signature(settings.wechat_token, ts, nonce, enc)
    resp = client.post(
        "/wecom/callback",
        params={"msg_signature": sig, "timestamp": ts, "nonce": nonce},
        content=body,
    )
    assert resp.status_code == 200
    root = ET.fromstring(resp.text)
    cipher = root.find("Encrypt").text
    aes = decode_aes_key(settings.wechat_encoding_aes_key)
    plain = decrypt_msg(cipher, aes, settings.wechat_corp_id)
    assert FALLBACK_REPLY in plain
