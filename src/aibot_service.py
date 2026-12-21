"""智能机器人业务层：把收到的消息接到 RAG + LLM，并流式回复。

同时被两种接入方式复用：
  - 长连接：AibotService.handle_frame() 由 aibot_ws 的回调触发
  - URL 回调：aibot_webhook 收到解密后的 JSON 后调用 answer()
"""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any, Dict, List, Optional

from src.config import get_settings

logger = logging.getLogger(__name__)

WELCOME_TEXT = "您好！我是知识库问答助手，可以直接问我问题，也可以发日志/堆栈文件让我分析。"
BUSY_TEXT = "当前服务繁忙，请稍后重试。"

# 文件分析专用指令：让模型像资深工程师一样分析日志/堆栈/配置
# 视觉模型常见坑：提示词太开放时把 max_tokens 全耗在 reasoning 上，
# content 为空，用户只能收到「思考摘要」。直接约束输出形式可避免。
VISION_ANSWER_DIRECTIVE = (
    "回答时直接给出结论与依据，不要输出思考过程、推理草稿或自我讨论；"
    "用中文、简洁、结构化，控制在 1000 字以内。"
)

FILE_ANALYSIS_PROMPT = (
    "你是资深软件工程师，擅长分析日志、错误堆栈、线程 dump 和配置文件。"
    "用户会上传一个文件并提问。请遵循：\n"
    "1. 先判断文件类型与内容（日志/堆栈/配置/代码/其他）。\n"
    "2. 针对堆栈/日志：识别线程与进程、定位报错或阻塞点、抽取关键异常与调用链、"
    "分析可能根因，并给出可执行的排查建议或修复方向。\n"
    "3. 回答使用中文、结构化（可用小标题/列表），结论前置，关键处引用文件中的原始行。\n"
    "4. 只依据文件内容与给定资料分析，不臆造未提供的事实；信息不足时明确指出需要补充什么。\n"
    "5. 若用户只是上传文件没有提问，主动给出文件内容概要和最值得关注的问题点。"
)


# ---- 长连接业务协程共用的持久事件循环 ----
# httpx.AsyncClient 的连接池、asyncio.Lock 都会绑定到「首次使用时的事件循环」。
# 若每条消息都用 asyncio.run() 新建并关闭循环，第二条消息复用同一个 client/lock 时
# 就会抛 "Event loop is closed"（表现为机器人回完第一条后不再回复）。
# 因此长连接下所有问答协程统一提交到这个后台常驻循环，保证 client/lock 长期有效。
_background_loop: Optional[asyncio.AbstractEventLoop] = None
_loop_guard = threading.Lock()


def get_background_loop() -> asyncio.AbstractEventLoop:
    """返回进程内唯一的后台事件循环（懒创建，异常关闭后可重建）。"""
    global _background_loop
    with _loop_guard:
        if _background_loop is None or _background_loop.is_closed():
            _background_loop = asyncio.new_event_loop()
            threading.Thread(
                target=_background_loop.run_forever,
                name="aibot-worker-loop",
                daemon=True,
            ).start()
            logger.info("aibot background event loop started")
        return _background_loop


def _friendly_error(exc: Exception) -> str:
    """把网关异常映射为用户提示。

    网关返回了原始 message（如配额耗尽的说明与升级链接）时原样透传，
    让用户看到真实原因；没有原始信息时才退回可读的兜底文案。
    """
    gateway_message = (getattr(exc, "gateway_message", "") or "").strip()
    if gateway_message:
        return gateway_message
    if isinstance(exc, (TimeoutError, FutureTimeoutError, asyncio.TimeoutError)):
        return ("模型服务响应超时（图片较大或网关较慢），请稍后重试；"
                "如持续出现，建议切换模型或缩小图片。")
    try:
        from src.llm_client import AuthError, QuotaExceededError, RateLimitError
    except ImportError:  # pragma: no cover
        return BUSY_TEXT
    if isinstance(exc, QuotaExceededError):
        return "模型服务额度已用尽，请联系管理员充值或升级套餐后重试。"
    if isinstance(exc, RateLimitError):
        return "当前咨询量较大，模型服务暂时限流，请稍后再试。"
    if isinstance(exc, AuthError):
        return "模型服务配置异常（密钥/额度），请联系管理员检查。"
    return BUSY_TEXT


def _llm_wait_deadline(settings) -> float:
    """外层等待上限必须大于客户端「单次超时×(重试次数+1) + 退避总和」。

    旧实现固定用 llm_async_timeout + 30，图片/文件分析时客户端仍在重试，
    外层却先抛 TimeoutError，用户只收到「服务繁忙」。这里按配置动态计算，
    并额外留 15 秒缓冲。
    """
    per_try = max(
        float(settings.llm_async_timeout),
        float(getattr(settings, "llm_vision_timeout", 60.0)),
        float(getattr(settings, "llm_file_timeout", 60.0)),
    )
    retries = max(0, int(getattr(settings, "llm_max_retries", 3)))
    base = float(getattr(settings, "llm_retry_base_sec", 1.0))
    cap = float(getattr(settings, "llm_retry_max_sec", 8.0))
    backoff = sum(min(base * (2 ** i), cap) for i in range(retries))
    return per_try * (retries + 1) + backoff + 15.0


class AibotService:
    def __init__(self, llm_client=None, session_mgr=None) -> None:
        self._llm = llm_client
        self._sessions = session_mgr

    def _llm_client(self):
        if self._llm is None:
            from src.llm_client import get_llm_client
            self._llm = get_llm_client()
        return self._llm

    def _session_manager(self):
        if self._sessions is None:
            from src.session import get_session_manager
            self._sessions = get_session_manager()
        return self._sessions

    # ---- 核心：单轮问答 ----
    async def answer(self, question: str, user_id: str = "",
                     images: Optional[List[str]] = None,
                     file: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """返回 {"answer": str, "sources": [...]}。RAG 注入 + LLM 生成。

        :param images: 图片的 data URL 列表；非空时走视觉模型 + 多模态消息。
        :param file: {"filename": str, "text": str}，非空时走「文件分析」模式，
                     把文件内容作为材料交给模型分析（日志/堆栈/配置/代码等）。
        """
        settings = get_settings()
        messages: List[Dict[str, Any]] = []
        file = file or {}
        file_text = (file.get("text") or "").strip()
        file_name = file.get("filename") or "上传的文件"

        # 会话历史（长连接下 userid 可作为会话键）
        if user_id:
            try:
                messages = await self._session_manager().get_messages(user_id)
            except Exception as exc:
                logger.warning("load session failed: %s", exc)

        sources: List[str] = []
        question = (question or "").strip()
        if getattr(settings, "rag_enabled", True):
            from src.rag import augment_messages
            aug = augment_messages(messages, question, top_k=settings.rag_top_k)
            messages = aug["messages"]
            sources = aug["sources"]

        images = images or []
        is_vision = bool(images) and getattr(settings, "vision_enabled", True)
        model_kw: Dict[str, Any] = {}

        if file_text:
            # ---- 文件分析模式 ----
            # 把分析指令 + 文件内容放进 system，用户问题作为 user，
            # 这样模型明确知道「这是一份待分析的材料」而不是普通知识片段。
            system = FILE_ANALYSIS_PROMPT
            if is_vision:
                system += "\n\n" + VISION_ANSWER_DIRECTIVE
            system += (
                f"\n\n===== 用户上传的文件：{file_name} ====="
                f"\n{file_text}"
                "\n===== 文件内容结束 ====="
            )
            # 替换/前置 system 消息，避免旧会话的客服 system 干扰分析角色
            messages = [m for m in messages if m.get("role") != "system"]
            messages.insert(0, {"role": "system", "content": system})
            user_question = question or "请分析这个文件，给出内容概要和最值得关注的问题点。"
            # 文件分析时图片作为附加证据（若有），仍走视觉模型
            if is_vision:
                user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_question}]
                for data_url in images:
                    user_content.append({"type": "image_url", "image_url": {"url": data_url}})
                messages.append({"role": "user", "content": user_content})
                model_kw = {
                    "model": getattr(settings, "llm_vision_model", "") or settings.llm_model,
                    "max_tokens": getattr(settings, "llm_vision_max_tokens", 1024),
                }
            else:
                messages.append({"role": "user", "content": user_question})
                model_kw = {
                    "max_tokens": getattr(settings, "llm_analysis_max_tokens", 2048),
                }
        elif is_vision:
            # ---- 纯图片问答 ----
            user_content: List[Dict[str, Any]] = []
            if question:
                user_content.append({"type": "text", "text": question})
            for data_url in images:
                user_content.append({"type": "image_url", "image_url": {"url": data_url}})
            if images and not question:
                user_content.insert(
                    0, {"type": "text", "text": "请描述这张图片的内容。"}
                )
            messages.append({"role": "user", "content": user_content})
            messages.insert(0, {"role": "system", "content": VISION_ANSWER_DIRECTIVE})
            vision_model = getattr(settings, "llm_vision_model", "") or settings.llm_model
            model_kw = {
                "model": vision_model,
                "max_tokens": getattr(settings, "llm_vision_max_tokens", 1024),
            }
        else:
            # ---- 纯文本问答 ----
            if not any(m.get("role") == "user" and m.get("content") == question
                       for m in messages):
                messages.append({"role": "user", "content": question})

        # 图片/文件分析（尤其长堆栈截图）生成耗时明显更长，单独给请求预算；
        # 否则每次都在 30s 被客户端掐断，再退避重试，最终触发外层超时。
        if file_text:
            req_timeout = getattr(settings, "llm_file_timeout", 60.0)
        elif is_vision:
            req_timeout = getattr(settings, "llm_vision_timeout", 60.0)
        else:
            req_timeout = settings.llm_async_timeout

        try:
            answer = await self._llm_client().ask(
                messages, timeout=req_timeout, **model_kw
            )
        except asyncio.TimeoutError:
            logger.warning("llm timeout in aibot answer")
            answer = BUSY_TEXT
        except Exception as exc:
            logger.error("llm error in aibot answer: %s", exc)
            answer = _friendly_error(exc)

        # 不再拼接「参考来源」：来源信息内部保留在返回值里供调试，
        # 但不展示给用户（用户要求去掉回答末尾的来源行）。

        if user_id:
            try:
                await self._session_manager().add_assistant_message(user_id, answer)
            except Exception as exc:
                logger.warning("save session failed: %s", exc)

        return {"answer": answer, "sources": sources}

    # ---- 长连接：处理一帧消息回调 ----
    def handle_frame(self, frame: dict, client) -> None:
        """由 aibot_ws 的 message.* 回调调用（同步入口，内部异步执行）。"""
        body = frame.get("body") or {}
        msgtype = body.get("msgtype", "")
        settings = get_settings()
        file_analysis_on = getattr(settings, "file_analysis_enabled", True)

        if msgtype not in ("text", "image", "mixed", "file"):
            content = f"[{msgtype}] 该消息类型暂未支持，请发送文字、图片或文件。"
            client.reply_stream(frame, _stream_id(), content, finish=True)
            return

        user_id = ((body.get("from") or {}).get("userid") or "").strip()
        images: List[str] = []
        file_ctx: Optional[Dict[str, Any]] = None

        # ---- 文件消息：下载解密 → 解码 → 缓存 → 回执或直接分析 ----
        if msgtype == "file":
            if not file_analysis_on:
                client.reply_stream(frame, _stream_id(),
                                    "文件分析功能未启用，请联系管理员。", finish=True)
                return
            try:
                from src.media import extract_file
                extracted = extract_file(body)
            except Exception as exc:
                logger.exception("extract file failed: %s", exc)
                extracted = {"filename": "", "text": "", "raw": b""}
            if not extracted.get("text"):
                client.reply_stream(
                    frame, _stream_id(),
                    "文件下载失败，或该文件不是可分析的文本格式"
                    "（支持 log/txt/md/json/xml/java/py 等文本）。请重新发送。",
                    finish=True,
                )
                return
            from src.file_store import get_file_store
            get_file_store().put(user_id, extracted["filename"], extracted["text"])
            file_ctx = {"filename": extracted["filename"], "text": extracted["text"]}
            # 文件回调本身通常不带提问文字；若带则直接分析，否则回执等下一句
            inline_q = (question_from_body(body)).strip()
            question = inline_q
            if not question:
                size_kb = len(extracted.get("raw") or b"") / 1024
                client.reply_stream(
                    frame, _stream_id(),
                    f"已收到文件「{extracted['filename']}」（{size_kb:.1f} KB）。"
                    "请告诉我需要分析什么，例如「分析一下这个堆栈」「找出报错原因」。",
                    finish=True,
                )
                return
        else:
            # ---- 文本/图片/图文：解出文字与图片 ----
            if msgtype in ("image", "mixed"):
                try:
                    from src.media import extract_images_and_text
                    extracted = extract_images_and_text(body)
                    question = extracted["text"]
                    images = extracted["images"]
                    logger.info("提取到 %d 张图片，文字 %d 字", len(images), len(question))
                except Exception as exc:
                    logger.exception("extract image failed: %s", exc)
                    question, images = "", []
            else:
                question = (body.get("text") or {}).get("content", "")

        # 群聊里 @机器人 的前缀去掉
        question = (question or "").strip()
        if question.startswith("@"):
            parts = question.split(None, 1)
            question = parts[1] if len(parts) > 1 else ""

        if msgtype in ("image", "mixed") and images and not question:
            # 用户只发图片没写文字时给一个默认提问，避免空问题让模型答非所问
            question = "请识别并分析这张图片中的内容；如果是报错截图，请指出错误信息和原因。"
        if msgtype in ("image", "mixed") and not images and not question:
            client.reply_stream(frame, _stream_id(),
                                "图片下载或解密失败，请重新发送。", finish=True)
            return

        # ---- 关联该用户最近上传的文件（「先发文件后提问」）----
        if file_ctx is None and file_analysis_on:
            from src.file_store import get_file_store
            cached = get_file_store().get(user_id)
            if cached:
                file_ctx = {"filename": cached.filename, "text": cached.text}

        # 取消/清除指令：显式清掉缓存，不做分析
        if question in ("清除文件", "取消文件", "清空文件", "不分析文件"):
            from src.file_store import get_file_store
            get_file_store().clear(user_id)
            client.reply_stream(frame, _stream_id(), "已清除已上传的文件。", finish=True)
            return

        def job():
            stream_id = _stream_id()
            # 企业微信 stream.content 是全量内容，每次推送都会覆盖上次显示，
            # 因此本地必须维护「当前全文」，不能只发增量分片。
            shown = ""
            try:
                if file_ctx:
                    hint = f"正在分析文件「{file_ctx['filename']}」…"
                elif images:
                    hint = "正在识别图片并回答…"
                else:
                    hint = "正在检索知识库并生成回答…"
                shown = hint
                client.reply_stream(frame, stream_id, _stream_text(shown), finish=False)
            except Exception as exc:
                logger.warning("send thinking stream failed: %s", exc)

            try:
                # 提交到常驻后台循环，避免 asyncio.run() 每次新建/关闭循环导致
                # 单例 httpx.AsyncClient、asyncio.Lock 绑定到已关闭循环而报错。
                future = asyncio.run_coroutine_threadsafe(
                    self.answer(question, user_id, images=images, file=file_ctx),
                    get_background_loop(),
                )
                settings = get_settings()
                deadline = _llm_wait_deadline(settings)
                elapsed = 0.0
                result = None
                while True:
                    step = min(30.0, deadline - elapsed)
                    if step <= 0:
                        break
                    try:
                        result = future.result(timeout=step)
                        break
                    except FutureTimeoutError:
                        elapsed += step
                        if elapsed >= deadline:
                            break
                        # 让用户在长等待期间知道机器人仍在处理，而不是静默后只收到繁忙
                        logger.warning("aibot llm still running after %.0fs", elapsed)
                        try:
                            shown += "\n\n模型响应较慢，仍在继续处理，请稍候…"
                            client.reply_stream(
                                frame, stream_id, _stream_text(shown), finish=False,
                            )
                        except Exception as progress_exc:
                            logger.warning("send progress stream failed: %s", progress_exc)
                if result is None:
                    future.cancel()
                    raise TimeoutError(f"模型响应超时（已等待 {deadline:.0f} 秒）")
                answer = result.get("answer") or BUSY_TEXT
            except Exception as exc:
                logger.exception("aibot answer failed: %s", exc)
                answer = _friendly_error(exc)

            # 分片只用于渐进展示；每次推送的内容必须是「截至当前的全文」
            chunks = _split_answer(answer, 600)
            try:
                shown = ""
                for idx, chunk in enumerate(chunks):
                    shown += chunk
                    is_last = idx == len(chunks) - 1
                    client.reply_stream(
                        frame, stream_id, _stream_text(shown), finish=is_last,
                    )
            except Exception as exc:
                logger.error("send final stream failed: %s", exc)

        client.submit(job)

    # ---- 进入会话：欢迎语 ----
    def handle_enter_chat(self, frame: dict, client) -> None:
        try:
            client.reply(
                frame,
                {"msgtype": "text", "text": {"content": WELCOME_TEXT}},
                cmd="aibot_respond_welcome_msg",
            )
        except Exception as exc:
            logger.warning("send welcome failed: %s", exc)


def question_from_body(body: dict) -> str:
    """尽力从消息 body 中取文字（文件消息一般不带，兼容引用/图文场景）。"""
    text = (body.get("text") or {}).get("content", "") or ""
    mixed = (body.get("mixed") or {}).get("msg_item", []) or []
    for item in mixed:
        if item.get("msgtype") == "text":
            t = (item.get("text") or {}).get("content", "") or ""
            if t:
                text = (text + " " + t).strip()
    quote = body.get("quote") or {}
    qtext = (quote.get("text") or {}).get("content", "") or ""
    if qtext and qtext not in text:
        text = (qtext + "\n" + text).strip()
    return text


# 企业微信 stream.content 限制：全量内容、UTF-8 编码不超过 20480 字节
STREAM_MAX_BYTES = 20480


def _stream_text(text: str) -> str:
    data = (text or "").encode("utf-8")
    if len(data) <= STREAM_MAX_BYTES:
        return text or ""
    return data[:STREAM_MAX_BYTES].decode("utf-8", errors="ignore")


def _stream_id() -> str:
    import uuid
    return "stream_" + uuid.uuid4().hex


def _split_answer(text: str, size: int) -> List[str]:
    """切成不超过 size 的片段；拼接后必须与原文逐字一致（含换行）。"""
    if len(text) <= size:
        return [text]
    out: List[str] = []
    left = 0
    total = len(text)
    while left < total:
        right = min(left + size, total)
        if right < total:
            # 尽量在换行处切，保留 markdown 段落结构；换行符本身不丢失
            idx = text.rfind("\n", left + 1, right)
            if idx > left:
                right = idx + 1
        out.append(text[left:right])
        left = right
    return out or [text]


_service: Optional[AibotService] = None


def get_aibot_service() -> AibotService:
    global _service
    if _service is None:
        _service = AibotService()
    return _service


__all__ = ["AibotService", "get_aibot_service"]
