import base64
import os
import xml.etree.ElementTree as ET
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from src.config import get_settings
from src.crypto import compute_signature, decode_aes_key, decrypt_msg, encrypt_msg
from src.handlers import build_text_message
from src.session import get_session_manager


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("WECHAT_CORP_ID", "ww_integration")
    monkeypatch.setenv("WECHAT_TOKEN", "tok")
    aes = base64.b64encode(os.urandom(32)).decode("ascii").rstrip("=")
    monkeypatch.setenv("WECHAT_ENCODING_AES_KEY", aes)
    monkeypatch.setenv("WECHAT_AGENT_ID", "1000003")
    monkeypatch.setenv("WECHAT_SECRET", "sec")
    monkeypatch.setenv("LLM_GATEWAY_BASE_URL", "http://gateway")
    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "key")
    monkeypatch.setenv("LLM_MODEL", "gpt-model")
    get_settings.cache_clear()
    get_session_manager.cache_clear()
    return get_settings()


@pytest.fixture
def client(settings, monkeypatch):
    from src import server

    answers = iter(
        [
            "请登录 OA 提交差旅报销单。",
            "需要纸质发票，请附在报销单后。",
        ]
    )

    mock = MagicMock()
    mock.ask = AsyncMock(side_effect=lambda messages, timeout=None: next(answers))
    monkeypatch.setattr(server, "get_llm_client", lambda: mock)

    return TestClient(server.app)


def _encrypt_body(plain_xml: str, settings) -> str:
    aes = decode_aes_key(settings.wechat_encoding_aes_key)
    enc = encrypt_msg(plain_xml, aes, settings.wechat_corp_id)
    return f"<xml><Encrypt><![CDATA[{enc}]]></Encrypt></xml>"


def _send_text(client, settings, user, content):
    incoming = build_text_message(settings.wechat_corp_id, user, content)
    body = _encrypt_body(incoming, settings)
    enc = ET.fromstring(body).find("Encrypt").text
    ts = "123"
    nonce = "abc"
    sig = compute_signature(settings.wechat_token, ts, nonce, enc)
    return client.post(
        "/wecom/callback",
        params={"msg_signature": sig, "timestamp": ts, "nonce": nonce},
        content=body,
    )


def test_multi_turn_context(client, settings):
    resp1 = _send_text(client, settings, "ZhangSan", "如何报销差旅费？")
    assert resp1.status_code == 200
    root1 = ET.fromstring(resp1.text)
    plain1 = decrypt_msg(
        root1.find("Encrypt").text,
        decode_aes_key(settings.wechat_encoding_aes_key),
        settings.wechat_corp_id,
    )
    assert "OA" in plain1

    resp2 = _send_text(client, settings, "ZhangSan", "需要纸质发票吗？")
    assert resp2.status_code == 200
    root2 = ET.fromstring(resp2.text)
    plain2 = decrypt_msg(
        root2.find("Encrypt").text,
        decode_aes_key(settings.wechat_encoding_aes_key),
        settings.wechat_corp_id,
    )
    assert "发票" in plain2

    session = get_session_manager()
    import asyncio

    messages = asyncio.run(session.get_messages("ZhangSan"))
    assert len(messages) == 5
    assert messages[1]["content"] == "如何报销差旅费？"
    assert messages[3]["content"] == "需要纸质发票吗？"
