"""企业微信「智能机器人」长连接（WebSocket）客户端 —— 纯标准库实现。

协议要点（已对照官方 wecom-aibot-python-sdk 源码核对）：
  1. 连接地址 wss://openws.work.weixin.qq.com
  2. 建连后发订阅帧  cmd=aibot_subscribe, body={bot_id, secret}
  3. 收到消息帧      cmd=aibot_msg_callback, headers.req_id 需原样透传
  4. 回复消息帧      cmd=aibot_respond_msg, body={msgtype: stream, stream:{id, finish, content}}
  5. 心跳帧          cmd=ping（建议 30 秒一次）

设计目标：零第三方依赖（仅用 socket/ssl/json 等标准库），既能独立跑，
也能被业务层（aibot_service.py）以回调方式驱动。WebSocket 帧严格遵循 RFC6455：
客户端->服务端必须掩码，服务端->客户端不掩码。
"""

from __future__ import annotations

import base64
import json
import logging
import os
import socket
import ssl
import struct
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_WS_HOST = "openws.work.weixin.qq.com"
DEFAULT_WS_PORT = 443
DEFAULT_HEARTBEAT_SEC = 30
DEFAULT_SOCKET_TIMEOUT = 1.0  # 接收循环轮询间隔，用于检查心跳与停止信号

OP_CONT, OP_TEXT, OP_BINARY = 0x0, 0x1, 0x2
OP_CLOSE, OP_PING, OP_PONG = 0x8, 0x9, 0xA


class WsCmd:
    SUBSCRIBE = "aibot_subscribe"
    HEARTBEAT = "ping"
    RESPONSE = "aibot_respond_msg"
    RESPONSE_WELCOME = "aibot_respond_welcome_msg"
    RESPONSE_UPDATE = "aibot_respond_update_msg"
    SEND_MSG = "aibot_send_msg"


def generate_req_id(prefix: str = "req") -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


# ------------------------- WebSocket 帧编解码 -------------------------

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed during recv")
        buf.extend(chunk)
    return bytes(buf)


def _decode_frame(sock: socket.socket) -> tuple[int, bool, bytes]:
    """读取一帧，返回 (opcode, fin, payload)。服务端帧不掩码。"""
    b1, b2 = _recv_exact(sock, 2)
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    mask_key = _recv_exact(sock, 4) if masked else b""
    payload = _recv_exact(sock, length) if length else b""
    if masked and mask_key:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return opcode, fin, payload


def _encode_frame(payload: bytes, opcode: int = OP_TEXT, mask: bool = True) -> bytes:
    """构造一帧。客户端发往服务端必须掩码。"""
    b1 = 0x80 | opcode
    length = len(payload)
    mask_bit = 0x80 if mask else 0
    if length < 126:
        header = bytes([b1, mask_bit | length])
    elif length < (1 << 16):
        header = bytes([b1, mask_bit | 126]) + struct.pack("!H", length)
    else:
        header = bytes([b1, mask_bit | 127]) + struct.pack("!Q", length)
    if not mask:
        return header + payload
    key = os.urandom(4)
    masked = bytes(b ^ key[i % 4] for i, b in enumerate(payload))
    return header + key + masked


# ------------------------- 客户端 -------------------------

class AibotWSClient:
    """智能机器人长连接客户端，线程安全，可独立运行。

    用法：
        client = AibotWSClient(bot_id="...", secret="...")
        client.on("message.text", on_text)   # async 或同步回调均可
        client.run_forever()

    回调签名：handler(frame: dict)。frame 为解析后的 JSON 帧。
    """

    def __init__(
        self,
        bot_id: str,
        secret: str,
        host: str = DEFAULT_WS_HOST,
        port: int = DEFAULT_WS_PORT,
        path: str = "/",
        heartbeat_sec: int = DEFAULT_HEARTBEAT_SEC,
        max_workers: int = 8,
        max_reconnect_attempts: int = -1,
        reconnect_base_sec: float = 1.0,
        reconnect_max_sec: float = 30.0,
        socket_timeout: float = DEFAULT_SOCKET_TIMEOUT,
        use_tls: bool = True,
    ) -> None:
        self.bot_id = bot_id
        self.secret = secret
        self.host = host
        self.port = port
        self.path = path
        self.use_tls = use_tls
        self.heartbeat_sec = heartbeat_sec
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_base_sec = reconnect_base_sec
        self.reconnect_max_sec = reconnect_max_sec
        self.socket_timeout = socket_timeout

        self._sock: Optional[socket.socket] = None
        self._write_lock = threading.Lock()
        self._handlers: Dict[str, List[Callable[[dict], Any]]] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="aibot")
        self._stop = threading.Event()
        self._authenticated = threading.Event()
        self._last_heartbeat = 0.0
        self._reconnect_count = 0

    # ---- 事件注册 ----
    def on(self, event: str,
           handler: Optional[Callable[[dict], Any]] = None):
        """注册事件回调，同时支持两种写法：

        1) 装饰器：
               @client.on("message.text")
               def on_text(frame): ...
        2) 直接调用：
               client.on("message.text", on_text)

        handler 省略时返回一个装饰器函数（由 Python 把被装饰函数作为 handler 传入）。
        """
        if handler is None:
            # 装饰器模式：on("event") 返回装饰器，装饰时再注册
            def decorator(fn: Callable[[dict], Any]) -> Callable[[dict], Any]:
                self._handlers.setdefault(event, []).append(fn)
                return fn
            return decorator
        self._handlers.setdefault(event, []).append(handler)
        return self

    def _emit(self, event: str, frame: dict) -> None:
        for handler in list(self._handlers.get(event, [])) + list(self._handlers.get("*", [])):
            try:
                result = handler(frame)
                # 支持 async 回调：若返回 awaitable，放到新事件循环执行
                if hasattr(result, "__await__"):
                    import asyncio
                    asyncio.run(result)
            except Exception as exc:  # 单个 handler 异常不影响接收循环
                logger.exception("aibot handler error on %s: %s", event, exc)

    # ---- 连接管理 ----
    def _handshake(self, sock: socket.socket) -> None:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("utf-8"))
        resp = bytearray()
        while b"\r\n\r\n" not in resp:
            chunk = sock.recv(4096)
            if not chunk:
                raise ConnectionError("handshake: peer closed")
            resp.extend(chunk)
        head = bytes(resp).split(b"\r\n\r\n", 1)[0].decode("latin-1")
        if " 101 " not in head.split("\r\n", 1)[0]:
            raise ConnectionError(f"handshake failed: {head[:200]}")
        logger.debug("websocket handshake ok")

    def _connect_once(self) -> None:
        raw = socket.create_connection((self.host, self.port), timeout=10)
        if self.use_tls:
            ctx = ssl.create_default_context()
            sock = ctx.wrap_socket(raw, server_hostname=self.host)
        else:
            sock = raw
        sock.settimeout(self.socket_timeout)
        self._handshake(sock)
        self._sock = sock

        # 订阅认证
        sub = {
            "cmd": WsCmd.SUBSCRIBE,
            "headers": {"req_id": generate_req_id("sub")},
            "body": {"bot_id": self.bot_id, "secret": self.secret},
        }
        self._send_json(sub)
        logger.info("aibot subscribe sent (bot_id=%s***)", str(self.bot_id)[:4])

    def _send_json(self, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        with self._write_lock:
            if self._sock is None:
                raise ConnectionError("not connected")
            self._sock.sendall(_encode_frame(data, OP_TEXT, mask=True))

    def _send_heartbeat(self) -> None:
        self._send_json({
            "cmd": WsCmd.HEARTBEAT,
            "headers": {"req_id": generate_req_id("ping")},
        })
        self._last_heartbeat = time.time()

    # ---- 回复接口（业务层调用）----
    def reply(self, frame: dict, body: dict, cmd: str = WsCmd.RESPONSE) -> None:
        req_id = (frame.get("headers") or {}).get("req_id", "")
        self._send_json({
            "cmd": cmd,
            "headers": {"req_id": req_id},
            "body": body,
        })

    def reply_text(self, frame: dict, content: str) -> None:
        """非流式直接回复文本（ Enterprises 兼容 msgtype=text）。"""
        self.reply(frame, {"msgtype": "text", "text": {"content": content}})

    def reply_stream(
        self,
        frame: dict,
        stream_id: str,
        content: str,
        finish: bool = False,
        feedback: Optional[dict] = None,
    ) -> None:
        stream: Dict[str, Any] = {"id": stream_id, "finish": finish, "content": content}
        if feedback:
            stream["feedback"] = feedback
        self.reply(frame, {"msgtype": "stream", "stream": stream})

    def send_message(self, chatid: str, body: dict) -> None:
        """主动推送，不依赖收到的回调帧。"""
        self._send_json({
            "cmd": WsCmd.SEND_MSG,
            "headers": {"req_id": generate_req_id("send")},
            "body": dict(body, chatid=chatid),
        })

    # ---- 接收循环 ----
    def _handle_frame(self, opcode: int, payload: bytes) -> None:
        if opcode == OP_PING:
            with self._write_lock:
                if self._sock:
                    self._sock.sendall(_encode_frame(payload, OP_PONG, mask=True))
            return
        if opcode == OP_PONG:
            self._last_heartbeat = time.time()
            return
        if opcode == OP_CLOSE:
            raise ConnectionError("received close frame")
        if opcode not in (OP_TEXT, OP_BINARY):
            return
        try:
            frame = json.loads(payload.decode("utf-8"))
        except Exception:
            logger.warning("non-json frame ignored: %r", payload[:120])
            return
        if not isinstance(frame, dict):
            return
        cmd = frame.get("cmd", "")
        body = frame.get("body") or {}
        req_id = (frame.get("headers") or {}).get("req_id", "")

        # 回执帧（订阅/心跳/回复 ack）没有 cmd，靠 req_id 前缀识别（与官方 SDK 一致）
        if not cmd and "errcode" in frame:
            if req_id.startswith("sub_"):
                if frame.get("errcode") == 0:
                    self._authenticated.set()
                    self._last_heartbeat = time.time()
                    self._emit("authenticated", frame)
                else:
                    logger.error("aibot auth failed: %s", frame.get("errmsg"))
                return
            if req_id.startswith("ping_"):
                self._last_heartbeat = time.time()
                return
            # 回复 ack
            self._emit("ack", frame)
            return

        if cmd == "aibot_msg_callback":
            self._emit("message", frame)
            msgtype = body.get("msgtype", "")
            self._emit(f"message.{msgtype}", frame)
            return
        if cmd == "aibot_event_callback":
            self._emit("event", frame)
            etype = (body.get("event") or {}).get("eventtype", "")
            self._emit(f"event.{etype}", frame)
            return
        if cmd in ("aibot_subscribe",) and body.get("errcode") not in (0, None):
            logger.error("subscribe rejected: %s", body)
            return
        # 回执 / 其他 cmd
        self._emit(f"cmd.{cmd}", frame)

    def _read_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop.is_set():
            try:
                opcode, _fin, payload = _decode_frame(sock)
                self._handle_frame(opcode, payload)
            except socket.timeout:
                pass
            except (ConnectionError, OSError) as exc:
                if not self._stop.is_set():
                    logger.warning("read loop broken: %s", exc)
                raise
            # 心跳：复用协议层 ping 帧 + 应用层 cmd=ping 双保险
            if time.time() - self._last_heartbeat >= self.heartbeat_sec:
                try:
                    self._send_heartbeat()
                except Exception as exc:
                    logger.warning("heartbeat send failed: %s", exc)
                    raise

    def run_forever(self) -> None:
        """阻塞运行，断线自动重连（指数退避）。Ctrl-C 或 stop() 退出。"""
        attempt = 0
        while not self._stop.is_set():
            try:
                self._connect_once()
                self._reconnect_count = attempt
                self._read_loop()
            except KeyboardInterrupt:
                logger.info("aibot stopped by user")
                break
            except Exception as exc:
                if self._stop.is_set():
                    break
                logger.warning("aibot connection error: %s", exc)
            finally:
                self._authenticated.clear()
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except Exception:
                        pass
                    self._sock = None

            if self._stop.is_set():
                break
            if self.max_reconnect_attempts >= 0 and attempt >= self.max_reconnect_attempts:
                logger.error("reconnect attempts exhausted (%s)", self.max_reconnect_attempts)
                break
            attempt += 1
            delay = min(self.reconnect_base_sec * (2 ** (attempt - 1)), self.reconnect_max_sec)
            logger.info("reconnect in %.1fs (attempt %s)", delay, attempt)
            self._stop.wait(delay)

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
        self._executor.shutdown(wait=False)

    def submit(self, fn: Callable, *args, **kwargs):
        """把耗时业务（LLM 调用）交给线程池，避免阻塞接收循环。"""
        return self._executor.submit(fn, *args, **kwargs)


__all__ = [
    "AibotWSClient", "WsCmd", "generate_req_id",
    "_encode_frame", "_decode_frame",
]
