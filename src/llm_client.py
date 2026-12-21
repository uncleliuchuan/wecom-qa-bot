import asyncio
import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

FALLBACK_REPLY = "当前服务繁忙，请稍后重试。"
RATE_LIMIT_REPLY = "当前咨询量较大，模型服务暂时限流，请稍后再试。"
AUTH_ERROR_REPLY = "模型服务配置异常，请联系管理员检查网关密钥或额度。"


class LLMError(Exception):
    """LLM 网关错误基类。

    gateway_message / gateway_type 保存网关原始错误体（如配额耗尽的说明与升级链接），
    便于业务层原样透传给用户，而不是笼统地说「服务繁忙」。
    """

    def __init__(self, message: str, status_code: Optional[int] = None,
                 retryable: bool = False, gateway_message: str = "",
                 gateway_type: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.gateway_message = gateway_message
        self.gateway_type = gateway_type


class RateLimitError(LLMError):
    """429 瞬时限流，可重试。"""

    def __init__(self, retry_after: Optional[float] = None,
                 gateway_message: str = "", gateway_type: str = ""):
        super().__init__(gateway_message or "llm gateway rate limited (429)",
                         status_code=429, retryable=True,
                         gateway_message=gateway_message, gateway_type=gateway_type)
        self.retry_after = retry_after


class QuotaExceededError(LLMError):
    """套餐/周期配额耗尽（如 weekly 7-day quota），重试无用，需升级或等待重置。"""

    def __init__(self, gateway_message: str = "", gateway_type: str = "",
                 status_code: int = 429):
        super().__init__(gateway_message or "llm gateway quota exceeded",
                         status_code=status_code, retryable=False,
                         gateway_message=gateway_message,
                         gateway_type=gateway_type or "exceeded_current_quota_error")


class AuthError(LLMError):
    """401/402/403 配置或额度问题，不可重试。"""

    def __init__(self, status_code: int, gateway_message: str = "",
                 gateway_type: str = ""):
        super().__init__(gateway_message or f"llm gateway auth/quota error ({status_code})",
                         status_code=status_code, retryable=False,
                         gateway_message=gateway_message, gateway_type=gateway_type)


class LLMClient:
    """复用现有 LLM 网关的异步客户端，带瞬态错误退避重试。"""

    RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        max_retries: int = 3,
        retry_base_sec: float = 1.0,
        retry_max_sec: float = 8.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.retry_base_sec = retry_base_sec
        self.retry_max_sec = retry_max_sec
        self._client = httpx.AsyncClient()

    @staticmethod
    def _parse_retry_after(resp: httpx.Response) -> Optional[float]:
        raw = resp.headers.get("Retry-After")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            return None

    @staticmethod
    def _error_detail(resp: httpx.Response) -> tuple:
        """从网关错误响应体提取 (message, type)，解析失败返回空串。

        兼容两种常见格式：
          {"message":"...","type":"exceeded_current_quota_error"}
          {"error":{"message":"...","type":"..."}}
        """
        try:
            data = resp.json()
        except (ValueError, TypeError):
            return "", ""
        if not isinstance(data, dict):
            return "", ""
        msg = data.get("message") or ""
        typ = data.get("type") or ""
        err = data.get("error")
        if isinstance(err, dict):
            msg = msg or err.get("message") or ""
            typ = typ or err.get("type") or ""
        return str(msg), str(typ)

    @staticmethod
    def _is_quota_error(gateway_type: str) -> bool:
        """配额/额度类错误：重试无用，需要升级套餐或等待周期重置。"""
        t = (gateway_type or "").lower()
        return any(k in t for k in ("quota", "exceeded", "insufficient_quota",
                                    "billing", "rate_limit_exceeded"))

    async def _post_once(self, payload: dict, req_timeout: float) -> str:
        """单次请求；把 HTTP 状态映射为类型化错误。"""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        try:
            resp = await self._client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=req_timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMError("llm gateway timeout", retryable=True) from exc
        except httpx.RequestError as exc:
            # 连接被重置/网络不可达：瞬态，可重试
            raise LLMError(f"llm gateway network error: {exc}", retryable=True) from exc

        status = resp.status_code
        gw_msg, gw_type = self._error_detail(resp)
        if status == 429:
            # 配额耗尽（周/月额度）：重试无用，透传原始错误让用户知道真实原因
            if self._is_quota_error(gw_type):
                raise QuotaExceededError(gw_msg, gw_type, status_code=status)
            # 普通瞬时限流：可重试，但也保留原始 message
            raise RateLimitError(self._parse_retry_after(resp), gw_msg, gw_type)
        if status in (401, 402, 403):
            # 余额不足/额度耗尽同样重试无用
            if self._is_quota_error(gw_type):
                raise QuotaExceededError(gw_msg, gw_type, status_code=status)
            raise AuthError(status, gw_msg, gw_type)
        if status >= 500:
            raise LLMError(f"llm gateway server error ({status})",
                           status_code=status, retryable=True,
                           gateway_message=gw_msg, gateway_type=gw_type)
        if status >= 400:
            raise LLMError(f"llm gateway client error ({status})",
                           status_code=status, retryable=False,
                           gateway_message=gw_msg, gateway_type=gw_type)
        try:
            data = resp.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content")
            # Qwen4-35B-A3B 等推理模型：max_tokens 不足时 content 为 null、
            # 答案留在 reasoning 里。兜底取 reasoning，避免用户收到空回复。
            if not content:
                reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
                if reasoning:
                    content = "（思考摘要）" + reasoning[-500:]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("llm gateway bad response payload", retryable=False) from exc
        return (content or "").strip()

    async def ask(self, messages: List[Dict[str, Any]],
                  timeout: Optional[float] = None,
                  model: Optional[str] = None,
                  max_tokens: Optional[int] = None) -> str:
        """带退避重试地问一次模型。

        - 429/5xx/网络抖动：指数退避重试，尊重 Retry-After；
        - 401/402/403：立即抛 AuthError（配置问题，不重试）；
        - 配额耗尽类 429：不重试，原样透传网关错误；
        - model/max_tokens 可单次覆盖（图片问答用视觉模型、更大 token 预算）。
        """
        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        req_timeout = timeout if timeout is not None else self.timeout
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                return await self._post_once(payload, req_timeout)
            except LLMError as exc:
                last_exc = exc
                if not exc.retryable or attempt >= self.max_retries:
                    logger.error("llm gateway error (no retry): %s", exc)
                    raise
                delay = self.retry_base_sec * (2 ** attempt)
                if isinstance(exc, RateLimitError) and exc.retry_after is not None:
                    delay = max(delay, exc.retry_after)
                delay = min(delay, self.retry_max_sec)
                logger.warning(
                    "llm gateway %s, retry %s/%s in %.1fs",
                    exc.status_code or "transient", attempt + 1, self.max_retries, delay,
                )
                await asyncio.sleep(delay)
        raise last_exc or LLMError("llm gateway failed")

    async def close(self) -> None:
        await self._client.aclose()


@lru_cache
def get_llm_client() -> LLMClient:
    from src.config import get_settings

    settings = get_settings()
    return LLMClient(
        base_url=settings.llm_gateway_base_url,
        api_key=settings.llm_gateway_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
        max_retries=getattr(settings, "llm_max_retries", 3),
        retry_base_sec=getattr(settings, "llm_retry_base_sec", 1.0),
        retry_max_sec=getattr(settings, "llm_retry_max_sec", 8.0),
    )
