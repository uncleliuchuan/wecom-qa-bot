"""按用户缓存「最近上传文件」，实现企微「先发文件、后提问」的关联分析。

企业微信机器人收到文件和文本是两条独立消息：用户先发一个 .log，
再发一句「分析一下这个堆栈」。本模块把每个用户最近成功解析的文件
暂存在内存里，后续文本提问时取出来一起喂给模型。

特性：
  - 线程安全：长连接业务跑在线程池 + 后台事件循环，使用 threading.Lock。
  - TTL 过期：文件缓存默认 10 分钟，超时自动忽略。
  - 文本截断：单文件送入模型的文本有上限，避免撑爆上下文。
  - 引用即更新访问时间：多轮追问同一文件不必重复上传。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional

from src.config import get_settings


@dataclass
class CachedFile:
    filename: str
    text: str
    updated_at: float


class FileStore:
    def __init__(self, ttl_sec: int = 600, max_chars: int = 120_000):
        self.ttl = ttl_sec
        self.max_chars = max_chars
        self._files: Dict[str, CachedFile] = {}
        self._lock = threading.RLock()

    def put(self, user_id: str, filename: str, text: str) -> None:
        """缓存某用户的最近文件（覆盖旧文件）。文本超长时截断并标注。"""
        if not user_id or not text:
            return
        if len(text) > self.max_chars:
            text = (
                text[: self.max_chars]
                + f"\n\n……（文件内容过长，已截断，共 {len(text)} 字符）"
            )
        with self._lock:
            self._files[user_id] = CachedFile(
                filename=filename or "uploaded_file",
                text=text,
                updated_at=time.time(),
            )

    def get(self, user_id: str, touch: bool = True) -> Optional[CachedFile]:
        """取回用户最近文件；不存在或已过期返回 None。

        :param touch: 命中时是否刷新访问时间（支持对同一文件多轮追问）
        """
        if not user_id:
            return None
        with self._lock:
            item = self._files.get(user_id)
            if not item:
                return None
            if time.time() - item.updated_at > self.ttl:
                self._files.pop(user_id, None)
                return None
            if touch:
                item.updated_at = time.time()
            return item

    def clear(self, user_id: str) -> None:
        with self._lock:
            self._files.pop(user_id, None)

    def cleanup(self) -> int:
        """清理所有过期缓存，返回清理条数。"""
        now = time.time()
        with self._lock:
            expired = [
                uid for uid, f in self._files.items()
                if now - f.updated_at > self.ttl
            ]
            for uid in expired:
                self._files.pop(uid, None)
            return len(expired)


@lru_cache
def get_file_store() -> FileStore:
    settings = get_settings()
    return FileStore(
        ttl_sec=getattr(settings, "file_cache_ttl_sec", 600),
        max_chars=getattr(settings, "file_max_chars", 120_000),
    )


__all__ = ["FileStore", "CachedFile", "get_file_store"]
