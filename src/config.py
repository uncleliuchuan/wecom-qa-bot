import logging
from functools import lru_cache
from typing import Any, List

from pydantic_settings import BaseSettings, SettingsConfigDict


class SecretRedactingFilter(logging.Filter):
    """在日志消息中脱敏 Token、AESKey、Secret、API_KEY 等敏感配置。"""

    def __init__(self, secrets: List[Any]):
        super().__init__()
        self.secrets = [str(s) for s in secrets if s and len(str(s)) >= 3]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self.secrets:
            return True
        try:
            msg = record.getMessage()
        except Exception:
            return True
        for secret in self.secrets:
            msg = msg.replace(secret, "***")
        record.msg = msg
        record.args = ()
        return True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    wechat_corp_id: str
    wechat_token: str
    wechat_encoding_aes_key: str
    wechat_agent_id: int
    wechat_secret: str

    llm_gateway_base_url: str
    llm_gateway_api_key: str
    llm_model: str
    # 图片问答用的视觉模型；留空则复用 llm_model（需该模型支持 image_url）
    llm_vision_model: str = ""
    # 图片问答 max_tokens 要留足，推理模型 reasoning 会先吃掉预算
    llm_vision_max_tokens: int = 2048
    # 是否处理图片消息（关闭时机器人仍只回答文字）
    vision_enabled: bool = True

    # ---- 文件分析配置 ----
    # 是否处理文件消息（日志/堆栈/代码/文档等文本文件分析）
    file_analysis_enabled: bool = True
    # 模型分析 prompt 引用的文本上限（字符），超出会被 file_store 截断
    file_max_chars: int = 120_000
    # 「先发文件后提问」的关联缓存有效期（秒）
    file_cache_ttl_sec: int = 600
    # 文件分析专用 max_tokens（堆栈分析通常比普通问答长）
    llm_analysis_max_tokens: int = 2048

    session_ttl: int = 600
    session_max_turns: int = 10

    llm_timeout: float = 4.0
    # 普通问答单次请求超时；图片/文件分析单独给更长预算
    llm_async_timeout: float = 30.0
    llm_vision_timeout: float = 60.0
    llm_file_timeout: float = 60.0
    # 普通问答也要输出「结论 + 表格 + 引用」，512 容易把结构化答案截尾
    llm_max_tokens: int = 1536
    llm_temperature: float = 0.7
    # 网关 429/5xx 瞬态错误的自动重试（指数退避，尊重 Retry-After）
    llm_max_retries: int = 3
    llm_retry_base_sec: float = 1.0
    llm_retry_max_sec: float = 8.0

    push_timeout: float = 10.0
    log_level: str = "INFO"

    # ---- 智能机器人（aibot）配置 ----
    # aibot_mode: off | longconn | webhook
    #   longconn：长连接，凭证 aibot_bot_id + aibot_bot_secret（无需公网地址）
    #   webhook ：URL 回调，复用上面的 wechat_token / wechat_encoding_aes_key
    aibot_mode: str = "off"
    aibot_bot_id: str = ""
    aibot_bot_secret: str = ""
    aibot_heartbeat_sec: int = 30

    # ---- RAG / 向量库配置 ----
    # local：零依赖（SQLite + 哈希向量）
    # redis：Redis Stack / Redis 8+（RediSearch），需 pip install redis
    # chroma：需 pip install chromadb
    vector_backend: str = "local"
    vector_db_path: str = "./data/kb.sqlite3"
    redis_url: str = "redis://localhost:6379/0"
    redis_index: str = "wecom_kb_idx"
    chroma_persist_dir: str = "./.chroma"
    chroma_collection: str = "wecom_kb"
    rag_top_k: int = 6
    rag_enabled: bool = True

    # ---- 语义向量 / 重排（可选，需 pip install sentence-transformers）----
    # EMBEDDING_ENABLED=1 开启 bge 语义向量；未开启时保持 hash 向量零依赖。
    embedding_enabled: bool = False
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_model_path: str = ""  # 离线时指向本地模型目录
    # RERANK_ENABLED=1 开启 bge-reranker 二阶段精排（配合语义向量效果最佳）
    rerank_enabled: bool = False
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_model_path: str = ""

    # ---- 知识库上传管理 ----
    # 上传的 md/代码文件落到该目录并切片入库；Docker 部署时挂载为卷即可持久化
    kb_upload_dir: str = "./data/uploads"
    # 本地 Java 项目扫描根目录（可选，页面可触发索引）
    kb_project_dir: str = "./data/projects"


def setup_logging(settings: Settings) -> None:
    logger = logging.getLogger()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    secrets = [
        settings.wechat_token,
        settings.wechat_encoding_aes_key,
        settings.wechat_secret,
        settings.llm_gateway_api_key,
        getattr(settings, "aibot_bot_secret", ""),
        getattr(settings, "aibot_bot_id", ""),
    ]
    redact_filter = SecretRedactingFilter(secrets)
    for handler in logger.handlers:
        handler.addFilter(redact_filter)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    setup_logging(settings)
    return settings
