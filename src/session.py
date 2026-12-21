import asyncio
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List


@dataclass
class ChatMessage:
    role: str
    content: str


class SessionManager:
    """基于内存的按用户会话管理，支持 TTL 与最大轮数裁剪。"""

    def __init__(self, ttl: int, max_turns: int, system_prompt: str):
        self.ttl = ttl
        self.max_turns = max_turns
        self.system_prompt = system_prompt
        self._sessions: Dict[str, Dict] = {}
        self._locks: Dict[str, asyncio.Lock] = {}

    def _get_lock(self, user_id: str) -> asyncio.Lock:
        if user_id not in self._locks:
            self._locks[user_id] = asyncio.Lock()
        return self._locks[user_id]

    async def get_messages(self, user_id: str) -> List[Dict[str, str]]:
        async with self._get_lock(user_id):
            self._cleanup()
            sess = self._sessions.get(user_id)
            if not sess:
                return [{"role": "system", "content": self.system_prompt}]
            sess["last_access"] = time.time()
            return [
                {"role": msg.role, "content": msg.content}
                for msg in sess["messages"]
            ]

    async def add_user_message(self, user_id: str, content: str) -> None:
        async with self._get_lock(user_id):
            self._ensure(user_id)
            self._sessions[user_id]["messages"].append(
                ChatMessage(role="user", content=content)
            )
            self._trim(user_id)
            self._sessions[user_id]["last_access"] = time.time()

    async def add_assistant_message(self, user_id: str, content: str) -> None:
        async with self._get_lock(user_id):
            self._ensure(user_id)
            self._sessions[user_id]["messages"].append(
                ChatMessage(role="assistant", content=content)
            )
            self._trim(user_id)
            self._sessions[user_id]["last_access"] = time.time()

    def _ensure(self, user_id: str) -> None:
        if user_id not in self._sessions:
            self._sessions[user_id] = {
                "messages": [ChatMessage(role="system", content=self.system_prompt)],
                "last_access": time.time(),
            }

    def _trim(self, user_id: str) -> None:
        messages = self._sessions[user_id]["messages"]
        non_system = [m for m in messages if m.role != "system"]
        keep_count = self.max_turns * 2
        if len(non_system) > keep_count:
            non_system = non_system[-keep_count:]
        self._sessions[user_id]["messages"] = [
            ChatMessage(role="system", content=self.system_prompt)
        ] + non_system

    def _cleanup(self) -> None:
        now = time.time()
        expired = [
            uid
            for uid, sess in self._sessions.items()
            if now - sess["last_access"] > self.ttl
        ]
        for uid in expired:
            self._sessions.pop(uid, None)


@lru_cache
def get_session_manager() -> SessionManager:
    from src.config import get_settings

    settings = get_settings()
    system_prompt = "你是企业微信智能客服助手，请用中文简洁回答。"
    return SessionManager(
        ttl=settings.session_ttl,
        max_turns=settings.session_max_turns,
        system_prompt=system_prompt,
    )
