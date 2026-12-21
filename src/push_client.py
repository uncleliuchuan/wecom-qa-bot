import asyncio
import logging
import time
from functools import lru_cache
from typing import Any, Dict

import httpx

logger = logging.getLogger(__name__)

TOKEN_URL = "https://qyapi.weixin.qq.com/cgi-bin/gettoken"
SEND_URL = "https://qyapi.weixin.qq.com/cgi-bin/message/send"


class PushClient:
    """企业微信主动推送客户端（应用消息）。"""

    def __init__(self, corp_id: str, secret: str, agent_id: int, timeout: float):
        self.corp_id = corp_id
        self.secret = secret
        self.agent_id = agent_id
        self.timeout = timeout
        self._client = httpx.AsyncClient()
        self._access_token: str = ""
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

    async def _get_access_token(self) -> str:
        async with self._token_lock:
            now = time.time()
            if self._access_token and now < self._token_expires_at - 300:
                return self._access_token
            params = {
                "corpid": self.corp_id,
                "corpsecret": self.secret,
            }
            try:
                resp = await self._client.get(
                    TOKEN_URL,
                    params=params,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                if data.get("errcode") != 0:
                    raise RuntimeError(f"gettoken failed: {data}")
                self._access_token = data["access_token"]
                expires_in = data.get("expires_in", 7200)
                self._token_expires_at = now + expires_in
                return self._access_token
            except Exception as exc:
                logger.error("failed to get wecom access token: %s", exc)
                raise

    async def send_text(self, user_id: str, content: str) -> Dict[str, Any]:
        access_token = await self._get_access_token()
        payload = {
            "touser": user_id,
            "msgtype": "text",
            "agentid": self.agent_id,
            "text": {"content": content},
            "safe": 0,
        }
        try:
            resp = await self._client.post(
                SEND_URL,
                params={"access_token": access_token},
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("errcode") != 0:
                if data.get("errcode") == 40014:
                    self._access_token = ""
                    self._token_expires_at = 0.0
                    return await self.send_text(user_id, content)
                raise RuntimeError(f"send message failed: {data}")
            return data
        except Exception as exc:
            logger.error("failed to push message to user %s: %s", user_id, exc)
            raise

    async def close(self) -> None:
        await self._client.aclose()


@lru_cache
def get_push_client() -> PushClient:
    from src.config import get_settings

    settings = get_settings()
    return PushClient(
        corp_id=settings.wechat_corp_id,
        secret=settings.wechat_secret,
        agent_id=settings.wechat_agent_id,
        timeout=settings.push_timeout,
    )
