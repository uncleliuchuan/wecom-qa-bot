import asyncio
import logging
import random
import string
import time
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response

from src.config import get_settings, setup_logging
from src.crypto import (
    compute_signature,
    decrypt_msg,
    decode_aes_key,
    encrypt_msg,
    verify_signature,
)
from src.handlers import build_response_xml, build_text_message, parse_incoming_message
from src.llm_client import FALLBACK_REPLY, get_llm_client
from src.push_client import get_push_client
from src.rag import augment_messages
from src.session import get_session_manager
from src.aibot_webhook import aibot_router
from src.kb_admin import router as kb_router

logger = logging.getLogger(__name__)

_background_tasks: set = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings)
    yield
    try:
        await get_llm_client().close()
    except Exception:
        pass
    try:
        await get_push_client().close()
    except Exception:
        pass


app = FastAPI(lifespan=lifespan)

# 智能机器人 URL 回调模式（/aibot/callback）；长连接模式走独立脚本 run_aibot.py
app.include_router(aibot_router)

# 知识库上传管理页（/kb）与相关 API（/kb/api/*）
app.include_router(kb_router)


@app.get("/")
async def index_redirect():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/kb")


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "kb_page": "/kb"}


def _nonce(length: int = 10) -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=length))


@app.get("/wecom/callback")
async def wecom_callback_get(
    msg_signature: str,
    timestamp: str,
    nonce: str,
    echostr: str,
):
    """企业微信回调 URL 验证。"""
    settings = get_settings()
    if not verify_signature(
        settings.wechat_token, timestamp, nonce, echostr, msg_signature
    ):
        logger.warning("signature verification failed on url verification")
        raise HTTPException(status_code=403, detail="invalid signature")

    try:
        aes_key = decode_aes_key(settings.wechat_encoding_aes_key)
        plain = decrypt_msg(echostr, aes_key, settings.wechat_corp_id)
    except Exception as exc:
        logger.warning("decrypt echostr failed: %s", exc)
        raise HTTPException(status_code=400, detail="decrypt failed")

    return PlainTextResponse(plain)


@app.post("/wecom/callback")
async def wecom_callback_post(
    request: Request,
    msg_signature: str,
    timestamp: str,
    nonce: str,
):
    """接收并处理企业微信加密消息推送。"""
    body = await request.body()
    try:
        root = ET.fromstring(body)
        encrypt_node = root.find("Encrypt")
        if encrypt_node is None or not encrypt_node.text:
            raise ValueError("Encrypt node not found")
        encrypt = encrypt_node.text
    except Exception as exc:
        logger.warning("parse incoming xml failed: %s", exc)
        raise HTTPException(status_code=400, detail="invalid xml")

    settings = get_settings()
    if not verify_signature(
        settings.wechat_token, timestamp, nonce, encrypt, msg_signature
    ):
        logger.warning("signature verification failed on message push")
        raise HTTPException(status_code=403, detail="invalid signature")

    try:
        aes_key = decode_aes_key(settings.wechat_encoding_aes_key)
        plain = decrypt_msg(encrypt, aes_key, settings.wechat_corp_id)
    except Exception as exc:
        logger.warning("decrypt message failed: %s", exc)
        raise HTTPException(status_code=400, detail="decrypt failed")

    try:
        msg = parse_incoming_message(plain)
    except Exception as exc:
        logger.warning("parse decrypted message failed: %s", exc)
        raise HTTPException(status_code=400, detail="invalid message")

    if msg.get("MsgType") != "text":
        return PlainTextResponse("success")

    user_id = msg.get("FromUserName", "")
    question = msg.get("Content", "")
    corp_id = msg.get("ToUserName") or settings.wechat_corp_id

    session_mgr = get_session_manager()
    await session_mgr.add_user_message(user_id, question)

    try:
        messages = await session_mgr.get_messages(user_id)
        sources: list[str] = []
        if getattr(settings, "rag_enabled", True):
            augmented = augment_messages(messages, question, top_k=settings.rag_top_k)
            messages = augmented["messages"]
            sources = augmented["sources"]
        answer = await asyncio.wait_for(
            get_llm_client().ask(messages),
            timeout=settings.llm_timeout,
        )
        # 不展示「参考来源」行（用户要求去掉）。
        await session_mgr.add_assistant_message(user_id, answer)
    except asyncio.TimeoutError:
        logger.info("llm timeout, will reply via active push for user %s", user_id)
        task = asyncio.create_task(_async_push_reply(user_id, question))
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
        return PlainTextResponse("success")
    except Exception as exc:
        logger.error("llm error: %s", exc)
        try:
            from src.aibot_service import _friendly_error
            answer = _friendly_error(exc)
        except Exception:
            answer = FALLBACK_REPLY
        await session_mgr.add_assistant_message(user_id, answer)

    encrypted_xml = _build_encrypted_response(answer, corp_id, user_id)
    return Response(content=encrypted_xml, media_type="text/xml")


def _build_encrypted_response(answer: str, corp_id: str, user_id: str) -> str:
    """将回答加密并构造返回企微的 XML。"""
    settings = get_settings()
    aes_key = decode_aes_key(settings.wechat_encoding_aes_key)
    inner_xml = build_text_message(user_id, corp_id, answer[:2048])
    encrypted = encrypt_msg(inner_xml, aes_key, settings.wechat_corp_id)
    ts = str(int(time.time()))
    nonce = _nonce()
    sig = compute_signature(settings.wechat_token, ts, nonce, encrypted)
    return build_response_xml(encrypted, sig, ts, nonce)


async def _async_push_reply(user_id: str, question: str = "") -> None:
    """LLM 回调超时时，通过主动推送接口异步下发回答。"""
    settings = get_settings()
    session_mgr = get_session_manager()
    try:
        messages = await session_mgr.get_messages(user_id)
        sources: list[str] = []
        if getattr(settings, "rag_enabled", True):
            augmented = augment_messages(messages, question, top_k=settings.rag_top_k)
            messages = augmented["messages"]
            sources = augmented["sources"]
        answer = await get_llm_client().ask(
            messages, timeout=settings.llm_async_timeout
        )
        # 不展示「参考来源」行（用户要求去掉）。
        await session_mgr.add_assistant_message(user_id, answer)
    except Exception as exc:
        logger.error("async llm error: %s", exc)
        try:
            from src.aibot_service import _friendly_error
            answer = _friendly_error(exc)
        except Exception:
            answer = FALLBACK_REPLY
        await session_mgr.add_assistant_message(user_id, answer)

    try:
        await get_push_client().send_text(user_id, answer[:2048])
    except Exception as exc:
        logger.error("async push failed: %s", exc)
