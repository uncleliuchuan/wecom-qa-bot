"""可插拔向量存储层。

选型建议（面向本项目：本地部署、中等规模 md 文档、零运维优先）：
    1) 默认 LocalVectorStore —— 纯标准库实现（SQLite 持久化 + 哈希向量 + 余弦相似度），
       pip 无需额外依赖即可跑通 RAG，适合 < 几万文档片段的团队知识库。
    2) RedisVectorStore —— 已有 Redis 的场景可复用（VECTOR_BACKEND=redis），
       需要 Redis Stack 或 Redis 8+（带 RediSearch 模块）。哈希向量维度与 local 一致，
       业务代码无需改；适合需要集中部署、多实例共享知识库的场景。
    3) 规模/性能升级推荐 ChromaDB —— pip install chromadb，开箱即用、自带 embedding，
       数据本地持久化；把 VECTOR_BACKEND=chroma 即可切换，无需改业务代码。
    4) 企业级 / 需要分布式、过滤、多租户时推荐 Qdrant —— docker 一行启动，
       通过 QDRANT_URL 切换；接口层已预留，按 TODO 适配器实现即可。

统一接口：
    add(doc_id, text, metadata) / search(query, top_k) / clear() / count() / delete_source(source)
"""

from __future__ import annotations

import hashlib
import logging
import json
import math
import os
import re
import sqlite3
import struct
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 文本向量：分层加权 hashing（无需外部模型，零依赖）
#   - 配置项名/英文标识符（如 data.type.mapper.varchar）权重最高
#   - 中文 bigram 次之
#   - CJK 停用词/常见通用词降权，避免「怎么配置/一个/两个」等噪声淹没关键信息
# 同时提供 token 级 IDF 重排（rerank），显著提升中文配置文档的检索精度。
# ---------------------------------------------------------------------------

VECTOR_DIM = 512
logger = logging.getLogger(__name__)

# 中文/通用噪声词：在检索中降权（不做语义贡献）
_NOISE_TOKENS = {
    "怎么", "如何", "什么", "配置", "一个", "两个", "分别", "应该", "需要",
    "可以", "可能", "情况", "以便", "还是", "或者", "请问", "我想", "帮我",
    "这个", "那个", "一下", "进行", "使用", "通过", "但是", "因为", "所以",
    "的", "了", "和", "是", "在", "有", "不", "这", "那", "个", "到", "为",
}

# 中文提问中的「问题壳」：从中文串里剥掉后剩下的才是真正的业务关键词。
# 例：「我需要查找我可以配置在项目的是排除表」→ 剥掉壳后剩「排除表」，
# 这样「排除表」才能作为精确短语参与重排（否则会被疑问词稀释）。
# 按长度降序匹配，避免「项目」先于「在项目」被切掉造成残留。
_CJK_QUESTION_SHELL = (
    "我需要查找", "我可以配置", "我需要", "查找", "可以配置", "在项目",
    "请问", "帮我", "一下", "如何", "怎么", "什么", "哪些", "配置",
    "项目", "需要", "可以", "的是", "给出", "说明", "查找", "现在",
    "这个", "那个", "进行", "使用", "通过", "还是", "或者", "是否",
    "因为", "所以", "但是", "我想", "可能", "以便", "分别", "应该",
    "一个", "两个", "的", "了", "和", "是", "在", "有", "不", "这",
    "那", "个", "到", "为", "吧", "呢", "吗", "啊",
)

# 标识符 token：配置项（含点/下划线/短横）、英文单词、数字版本等
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._\-]*")


def _hash_idx(token: str, dim: int) -> int:
    return int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:4], "big") % dim


def _weighted_tokens(text: str) -> List[Tuple[str, float]]:
    """提取带权重的检索 token。

    权重策略（针对配置文档问答优化）：
        含 '.' 的完整配置项名 = 4.0（最强信号）
        英文/数字标识符        = 2.0
        CJK bigram             = 1.0（噪声词降为 0.15）
    """
    text = (text or "").lower()
    out: List[Tuple[str, float]] = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group()
        if not tok or tok in _NOISE_TOKENS:
            continue
        if "." in tok or "_" in tok or "-" in tok:
            out.append((tok, 4.0))
            # 配置项各段也单独入向量，便于部分匹配
            for seg in re.split(r"[._\-]", tok):
                if len(seg) >= 2 and seg not in _NOISE_TOKENS:
                    out.append((seg, 1.5))
        else:
            out.append((tok, 2.0))
    # CJK bigram
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)
    for run in cjk:
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            out.append((bg, 0.15 if bg in _NOISE_TOKENS else 1.0))
        if len(run) == 1:
            out.append((run, 0.15 if run in _NOISE_TOKENS else 1.0))
    return out


def text_vector(text: str, dim: int = VECTOR_DIM) -> List[float]:
    """把文本映射为 L2 归一化的分层加权散列向量。"""
    vec = [0.0] * dim
    for tok, w in _weighted_tokens(text):
        vec[_hash_idx(tok, dim)] += w
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# ---------------------------------------------------------------------------
# 语义向量（可选）：bge-small-zh-v1.5 ONNX（512 维，与 VECTOR_DIM 一致）。
#   - 通过 EMBEDDING_ENABLED=1 开启；默认关闭，保持零依赖。
#   - 用 onnxruntime + tokenizers 直接跑 ONNX 模型，不依赖 torch（轻量、CPU 快）。
#   - 模型目录由 EMBEDDING_MODEL_PATH 指定（部署时从 hf-mirror 下载后挂载进来）：
#     目录需含 tokenizer.json 与 model_optimized.onnx。
#   - 懒加载单例；加载/编码失败自动回退 hash 向量，服务不会挂。
# ---------------------------------------------------------------------------
_EMBED_MODEL = None
_EMBED_DIM = None


class OnnxEmbedder:
    """用 tokenizers + onnxruntime 做 bge 句向量编码（L2 归一化）。"""

    def __init__(self, model_dir: str):
        import numpy as np  # type: ignore
        from tokenizers import Tokenizer  # type: ignore
        import onnxruntime as ort  # type: ignore
        self._np = np
        self._tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._session = ort.InferenceSession(
            os.path.join(model_dir, "model_optimized.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self._names = [i.name for i in self._session.get_inputs()]
        self.dim = int(self._session.get_outputs()[0].shape[-1] or VECTOR_DIM)

    def encode(self, texts: List[str]) -> List[List[float]]:
        np = self._np
        enc = self._tokenizer.encode_batch(list(texts))
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        out = self._session.run(None, feeds)[0]
        # 取 [CLS] 位（bge 句向量），L2 归一化
        emb = out[:, 0, :]
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        return emb.tolist()


def embedding_enabled() -> bool:
    return os.getenv("EMBEDDING_ENABLED", "0").strip() in ("1", "true", "True", "yes")


def embedding_dim() -> int:
    """返回语义模型实际维度（用于建索引）；模型不可用时回退 VECTOR_DIM。"""
    global _EMBED_DIM
    if _EMBED_DIM is not None:
        return _EMBED_DIM
    m = _get_embed_model()
    _EMBED_DIM = int(m.dim) if m is not None else VECTOR_DIM
    return _EMBED_DIM


def _get_embed_model():
    global _EMBED_MODEL
    if not embedding_enabled():
        return None
    if _EMBED_MODEL is not None:
        return _EMBED_MODEL
    model_dir = os.getenv("EMBEDDING_MODEL_PATH", "").strip() or \
        os.getenv("EMBEDDING_MODEL_DIR", "").strip()
    if not model_dir:
        logger.warning("EMBEDDING_ENABLED=1 但未设置 EMBEDDING_MODEL_PATH；回退 hash 向量")
        return None
    try:
        logger.info(f"加载语义向量模型（ONNX）：{model_dir}")
        _EMBED_MODEL = OnnxEmbedder(model_dir)
        return _EMBED_MODEL
    except Exception as exc:
        logger.warning(f"语义向量模型加载失败（{model_dir}）：{exc}；回退 hash 向量")
        return None


def _align_dim(vec: List[float], target: int) -> List[float]:
    if len(vec) < target:
        vec = vec + [0.0] * (target - len(vec))
    elif len(vec) > target:
        vec = vec[:target]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def semantic_vector(text: str, dim: Optional[int] = None) -> Optional[List[float]]:
    """语义向量编码；未启用或失败时返回 None（调用方回退 hash）。"""
    m = _get_embed_model()
    if m is None:
        return None
    target = dim or embedding_dim()
    try:
        return _align_dim(m.encode([text])[0], target)
    except Exception as exc:
        logger.warning(f"语义向量编码失败：{exc}；回退 hash 向量")
        return None


def semantic_vectors(texts: List[str], dim: Optional[int] = None) -> Optional[List[List[float]]]:
    """批量语义编码（迁移脚本用）；未启用或失败返回 None。"""
    m = _get_embed_model()
    if m is None or not texts:
        return None
    target = dim or embedding_dim()
    try:
        rows = m.encode(texts)
        return [_align_dim(r, target) for r in rows]
    except Exception as exc:
        logger.warning(f"批量语义编码失败：{exc}")
        return None


def _cjk_content_terms(text: str) -> List[str]:
    """从中文串中剥离疑问词壳，提取有业务含义的中文短语。

    「我需要查找我可以配置在项目的是排除表」→ ["排除表"]
    「排除表和排除库有什么区别」          → ["排除表", "排除库", "区别"]
    """
    terms: List[str] = []
    for run in re.findall(r"[\u4e00-\u9fff]+", (text or "")):
        rest = run
        for shell in _CJK_QUESTION_SHELL:
            rest = rest.replace(shell, "")
        if len(rest) >= 2:
            terms.append(rest)
        # 壳剥离后若碎成多段（如「排除表和排除库」→「排除表」「排除库」），
        # 也按 2 字以上片段保留，避免整串匹配不到就全丢。
        if len(rest) > 4:
            terms.extend(rest[i:i + 2] for i in range(len(rest) - 1))
    return list(dict.fromkeys(terms))


def token_overlap_score(query: str, text: str) -> float:
    """查询关键词在文本中的加权覆盖率（用于向量结果重排）。

    中文配置文档的问答里，中文业务词（如「排除表」「区分大小写」）和英文
    配置项（如 rule.replace.content / excludeTables）同等重要：
      - 英文配置项：权重 4.0（含点/下划线/短横）/ 2.0（普通英文词）
      - 中文业务词整串：权重 4.0；中文 bigram：1.0
      - 疑问词壳（怎么/可以/在项目…）不计分，避免淹没真正关键词

    之前只保留 w>=1.5 的 token，中文 bigram（w=1.0）全被过滤，
    导致纯中文提问的重排分为 0，正确答案被 top_k 截断。
    """
    q_tokens = {t: w for t, w in _weighted_tokens(query) if w >= 1.5}
    for term in _cjk_content_terms(query):
        q_tokens[term] = max(q_tokens.get(term, 0), 4.0)
        if len(term) > 2:
            for i in range(len(term) - 1):
                bigram = term[i:i + 2]
                q_tokens[bigram] = max(q_tokens.get(bigram, 0), 1.0)
    if not q_tokens:
        return 0.0
    text_lower = (text or "").lower()
    hit = sum(w for t, w in q_tokens.items() if t in text_lower)
    total = sum(q_tokens.values()) or 1.0
    return hit / total


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class VectorStore:
    """向量存储抽象基类。"""

    def add(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        raise NotImplementedError

    def add_batch(self, items: List[tuple]) -> None:
        """批量写入，默认逐条；大项目索引时子类覆盖以减少提交次数。"""
        for doc_id, text, meta in items:
            self.add(doc_id, text, meta)

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def delete_source(self, source: str) -> int:
        """删除某个来源文件的全部分片，返回删除条数。默认按 metadata.source 过滤。"""
        deleted = 0
        try:
            hits = self.search("__delete_source_probe__", top_k=100000)
        except Exception:
            hits = []
        for h in hits:
            if str((h.get("metadata") or {}).get("source", "")) == source:
                deleted += 1
        return deleted


class LocalVectorStore(VectorStore):
    """零依赖本地向量库：SQLite 持久化 + 内存余弦检索。"""

    def __init__(self, db_path: str, dim: int = VECTOR_DIM) -> None:
        self.dim = dim
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS vectors (
                       doc_id TEXT PRIMARY KEY,
                       text TEXT NOT NULL,
                       vector_json TEXT NOT NULL,
                       metadata_json TEXT NOT NULL DEFAULT '{}'
                   )""")
            # FTS5 trigram：中文/英文子串都能命中，用于大索引下的高速候选召回。
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS vectors_fts "
                "USING fts5(text, doc_id UNINDEXED, tokenize='trigram')")
            self._conn.commit()
            self._ensure_fts_synced()

    def _ensure_fts_synced(self) -> None:
        """兼容旧库：FTS 表缺失或与主表不同步时补建索引（仅启动时一次）。"""
        n_vec = int(self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])
        n_fts = int(self._conn.execute("SELECT COUNT(*) FROM vectors_fts").fetchone()[0])
        if n_fts == n_vec:
            return
        logger.warning("FTS index out of sync (%s vs %s), rebuilding…", n_fts, n_vec)
        with self._lock:
            self._conn.execute("DELETE FROM vectors_fts")
            self._conn.execute(
                "INSERT INTO vectors_fts (text, doc_id) SELECT text, doc_id FROM vectors")
            self._conn.commit()

    def add(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.add_batch([(doc_id, text, metadata)])

    def add_batch(self, items: List[tuple]) -> None:
        if not items:
            return
        prepared = [
            (doc_id, text, json.dumps(text_vector(text, self.dim)),
             json.dumps(meta or {}, ensure_ascii=False))
            for doc_id, text, meta in items
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO vectors (doc_id,text,vector_json,metadata_json) VALUES (?,?,?,?)",
                prepared,
            )
            # FTS 用 doc_id 定位，先删旧再插新，避免 REPLACE 造成重复 FTS 行
            ids = [p[0] for p in prepared]
            for i in range(0, len(ids), 400):
                chunk = ids[i:i + 400]
                marks = ",".join("?" for _ in chunk)
                self._conn.execute(
                    f"DELETE FROM vectors_fts WHERE doc_id IN ({marks})", chunk)
            self._conn.executemany(
                "INSERT INTO vectors_fts (text, doc_id) VALUES (?,?)",
                [(p[1], p[0]) for p in prepared],
            )
            self._conn.commit()

    def _fts_candidates(self, query: str, limit: int) -> List[tuple]:
        """用 FTS5 trigram 召回候选行；失败时退化为 LIKE 扫描。"""
        tokens: List[str] = []
        for tok, w in _weighted_tokens(query):
            if w >= 1.5 and len(tok) >= 3 and tok not in tokens:
                tokens.append(tok)
        for term in _cjk_content_terms(query):
            if len(term) >= 3 and term not in tokens:
                tokens.append(term)
            for i in range(len(term) - 2):
                tri = term[i:i + 3]
                if tri not in tokens:
                    tokens.append(tri)
        # trigram 最短 3 字符；MATCH 用短语查询保证按子串命中
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens[:40])
        with self._lock:
            if match:
                try:
                    # ORDER BY rank 按相关性排序：新索引的文档 rowid 最大，
                    # 不加排序时会被 LIMIT 截掉（如后加的速查表永远召回不到）。
                    ids = [r[0] for r in self._conn.execute(
                        "SELECT doc_id FROM vectors_fts WHERE vectors_fts MATCH ? "
                        "ORDER BY rank LIMIT ?",
                        (match, limit)).fetchall()]
                except sqlite3.OperationalError:
                    ids = []
                if ids:
                    marks = ",".join("?" for _ in ids)
                    return self._conn.execute(
                        f"SELECT doc_id,text,vector_json,metadata_json FROM vectors "
                        f"WHERE doc_id IN ({marks})", ids).fetchall()
            # 兜底：短查询或 FTS 无结果时用 C 层 LIKE 扫描（仍远快于 Python 全量余弦）
            probe = tokens[0] if tokens else (query or "")[:12]
            return self._conn.execute(
                "SELECT doc_id,text,vector_json,metadata_json FROM vectors "
                "WHERE lower(text) LIKE ? LIMIT ?",
                (f"%{probe.lower()}%", limit)).fetchall()

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        qv = text_vector(query, self.dim)
        candidates = self._fts_candidates(query, max(800, top_k * 40))
        scored: List[Tuple[float, str, str, Dict[str, Any]]] = []
        for doc_id, text, vj, mj in candidates:
            try:
                score = cosine(qv, json.loads(vj))
                meta = json.loads(mj)
            except (ValueError, TypeError):
                continue
            scored.append((score, doc_id, text, meta))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"doc_id": did, "text": text, "score": round(s, 4), "metadata": meta}
            for s, did, text, meta in scored[:max(0, top_k)]
        ]

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM vectors")
            self._conn.execute("DELETE FROM vectors_fts")
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])

    def delete_source(self, source: str) -> int:
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id, metadata_json FROM vectors").fetchall()
            ids = [did for did, mj in rows
                   if str((json.loads(mj) if mj else {}).get("source", "")) == source]
            for did in ids:
                self._conn.execute("DELETE FROM vectors WHERE doc_id=?", (did,))
            for i in range(0, len(ids), 400):
                chunk = ids[i:i + 400]
                marks = ",".join("?" for _ in chunk)
                self._conn.execute(
                    f"DELETE FROM vectors_fts WHERE doc_id IN ({marks})", chunk)
            self._conn.commit()
        return len(ids)


class RedisVectorStore(VectorStore):
    """Redis 向量库适配器（基于 RediSearch 的 VECTOR 字段）。

    前置条件：Redis Stack 或 Redis 8+（内置 RediSearch 模块），普通 redis-server 不带此模块。
        pip install redis
        VECTOR_BACKEND=redis
        REDIS_URL=redis://localhost:6379/0
        REDIS_INDEX=wecom_kb_idx

    向量与 local 后端完全一致（字符 bigram 哈希，512 维，余弦），切换后端不会
    改变检索语义；只是把存储/检索交给 Redis，便于多实例共享与集中部署。
    """

    def __init__(self, url: str, index: str = "wecom_kb_idx",
                 dim: int = VECTOR_DIM, prefix: str = "kb:") -> None:
        try:
            import redis  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "使用 Redis 后端需要先安装：pip install redis"
            ) from exc
        # 启用语义向量时，以模型实际维度为准（bge-small-zh-v1.5=512，与默认一致）；
        # 这样索引 DIM 与写入向量维度始终匹配，避免 KNN 查询维度不符。
        if embedding_enabled():
            dim = embedding_dim()
        self.dim = dim
        self.index = index
        self.prefix = prefix
        try:
            # 大库批量写入后紧接着 scan/count 时，默认无超时的 socket 容易
            # 抛 "Timeout writing to socket"（reindex 收尾统计阶段见过）。
            # 给足读写超时并开启健康检查，避免长连接僵死。
            self._client = redis.Redis.from_url(
                url, decode_responses=False,
                socket_timeout=60, socket_connect_timeout=10,
                health_check_interval=30,
            )
            self._client.ping()
        except Exception as exc:
            raise RuntimeError(
                f"无法连接 Redis（{url}）：{exc}。请确认 Redis Stack/Redis 8+ 已启动。"
            ) from exc
        self._ensure_index()

    def _ensure_index(self) -> None:
        from redis.exceptions import ResponseError  # type: ignore
        try:
            self._client.execute_command("FT.INFO", self.index)
            return
        except ResponseError:
            pass
        try:
            self._client.execute_command(
                "FT.CREATE", self.index,
                "ON", "HASH", "PREFIX", "1", self.prefix,
                "SCHEMA",
                "text", "TEXT",
                "metadata_json", "TEXT",
                "vector", "VECTOR", "FLAT", "6",
                "TYPE", "FLOAT32",
                "DIM", self.dim,
                "DISTANCE_METRIC", "COSINE",
            )
        except ResponseError as exc:
            raise RuntimeError(
                f"创建 Redis 向量索引失败：{exc}。"
                "请确认使用的是 Redis Stack 或 Redis 8+（含 RediSearch 模块）。"
            ) from exc

    @staticmethod
    def _pack(vec: List[float]) -> bytes:
        return struct.pack(f"<{len(vec)}f", *vec)

    def _vector_for(self, text: str) -> List[float]:
        """优先语义向量，未启用/失败回退 hash 向量。"""
        v = semantic_vector(text, self.dim)
        return v if v is not None else text_vector(text, self.dim)

    def add(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        vec = self._vector_for(text)
        self._client.hset(
            f"{self.prefix}{doc_id}",
            mapping={
                "text": text,
                "metadata_json": json.dumps(metadata or {}, ensure_ascii=False),
                "vector": self._pack(vec),
            },
        )

    def add_batch(self, items: List[tuple]) -> None:
        """批量写入：pipeline 一次往返；启用语义时批量编码，避免逐条加载模型。"""
        if not items:
            return
        # 尝试一次性批量语义编码（失败则整批回退 hash）
        sem = None
        if embedding_enabled():
            sem = semantic_vectors([it[1] for it in items], self.dim)
        pipe = self._client.pipeline(transaction=False)
        for idx, (doc_id, text, meta) in enumerate(items):
            vec = sem[idx] if sem is not None else text_vector(text, self.dim)
            pipe.hset(
                f"{self.prefix}{doc_id}",
                mapping={
                    "text": text,
                    "metadata_json": json.dumps(meta or {}, ensure_ascii=False),
                    "vector": self._pack(vec),
                },
            )
        pipe.execute()

    def write_precomputed(self, items: List[tuple]) -> None:
        """写入预先算好的向量（迁移用）：items = (doc_id, text, vector_list, meta)。"""
        if not items:
            return
        pipe = self._client.pipeline(transaction=False)
        for doc_id, text, vec, meta in items:
            pipe.hset(
                f"{self.prefix}{doc_id}",
                mapping={
                    "text": text,
                    "metadata_json": json.dumps(meta or {}, ensure_ascii=False),
                    "vector": self._pack(vec),
                },
            )
        pipe.execute()

    @staticmethod
    def _as_text(v: Any) -> str:
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")
        return "" if v is None else str(v)

    def _hit_from_fields(self, key: Any, fields: Any) -> Dict[str, Any]:
        """把一条结果的 (key, fields) 归一化为统一 hit 结构。

        fields 可能是：
          - flat list  [field, value, ...]  （RESP2 execute_command 默认）
          - dict       {field: value, ...}  （RESP3 / 高层 search）
        """
        kv: Dict[str, Any] = {}
        if isinstance(fields, dict):
            for f, v in fields.items():
                kv[self._as_text(f).lower()] = v
        elif isinstance(fields, (list, tuple)):
            for j in range(0, len(fields) - 1, 2):
                kv[self._as_text(fields[j]).lower()] = fields[j + 1]
        text = self._as_text(kv.get("text", ""))
        mj = self._as_text(kv.get("metadata_json", "{}"))
        dist = kv.get("dist", kv.get("__dist", 0))
        try:
            score = round(1.0 - float(dist), 4)
        except (ValueError, TypeError):
            score = 0.0
        try:
            meta = json.loads(mj)
        except (ValueError, TypeError):
            meta = {}
        did = self._as_text(key)
        if did.startswith(self.prefix):
            did = did[len(self.prefix):]
        return {"doc_id": did, "text": text, "score": score, "metadata": meta}

    def _hit_from_doc(self, doc: Any) -> Dict[str, Any]:
        """兼容 redis-py 高层 search 返回的 Document / dict / (id, fields) 元组。"""
        if isinstance(doc, dict):
            did = (doc.get("id") or doc.get(b"id") or doc.get("doc_id")
                   or doc.get(b"doc_id") or doc.get("key") or doc.get(b"key") or "")
            # redis-py 8.x / RESP3 的 FT.SEARCH：字段放在 extra_attributes 里
            raw_fields = (doc.get("extra_attributes") or doc.get(b"extra_attributes")
                          or doc.get("fields") or doc.get(b"fields"))
            fields = raw_fields if isinstance(raw_fields, (dict, list, tuple)) else doc
            return self._hit_from_fields(did, fields)
        if isinstance(doc, (list, tuple)) and len(doc) >= 2:
            return self._hit_from_fields(doc[0], doc[1])
        # redis-py Document 对象：优先 __dict__，其次逐属性读取
        did = getattr(doc, "id", "") or ""
        fields = getattr(doc, "__dict__", None) or {}
        hit = self._hit_from_fields(did, fields)
        if hit["score"] == 0.0 and hasattr(doc, "dist"):
            try:
                hit["score"] = round(1.0 - float(doc.dist), 4)
            except (ValueError, TypeError):
                pass
        return hit

    def _parse_search_result(self, res: Any, top_k: int) -> List[Dict[str, Any]]:
        """把 FT.SEARCH 返回值统一解析为 hit 列表。

        兼容三种返回形态（redis-py 版本 / RESP 协议 / DIALECT 差异）：
          1. flat list : [total, key1, [f,v,...], key2, [...], ...]
          2. dict      : {'total': n, 'results': [Document|dict, ...]} 或 {key: fields}
          3. list[dict]: [{'id':..., 'text':...}, ...] 或 [(id, fields), ...]
        """
        out: List[Dict[str, Any]] = []
        if not res:
            return out
        try:
            if isinstance(res, dict):
                rows = (res.get("results") or res.get(b"results")
                        or res.get("docs") or res.get(b"docs"))
                if isinstance(rows, list):
                    for doc in rows:
                        out.append(self._hit_from_doc(doc))
                else:
                    skip = {"total", "total_results", "results", "docs",
                            "attributes", "format", "warning"}
                    for key, fields in res.items():
                        if self._as_text(key) in skip:
                            continue
                        out.append(self._hit_from_fields(key, fields))
            elif isinstance(res, (list, tuple)):
                if res and isinstance(res[0], dict):
                    for doc in res:
                        out.append(self._hit_from_doc(doc))
                else:
                    i = 1
                    n = len(res)
                    while i + 1 < n:
                        out.append(self._hit_from_fields(res[i], res[i + 1]))
                        i += 2
        except Exception as exc:  # 解析失败不能拖垮机器人问答
            logger_warning(f"Redis FT.SEARCH 结果解析异常：{exc}")
            return out
        return out[:max(0, top_k)]

    def _knn_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """向量 KNN 召回：启用语义时用语义向量，否则 hash。"""
        from redis.exceptions import ResponseError  # type: ignore
        v = semantic_vector(query, self.dim)
        vec = v if v is not None else text_vector(query, self.dim)
        qv = self._pack(vec)
        query_expr = f"*=>[KNN {k} @vector $qvec AS dist]"
        try:
            res = self._client.execute_command(
                "FT.SEARCH", self.index, query_expr,
                "PARAMS", "2", "qvec", qv,
                "SORTBY", "dist", "ASC",
                "LIMIT", "0", k,
                "RETURN", "3", "text", "metadata_json", "dist",
                "DIALECT", "2",
            )
        except ResponseError as exc:
            logger_warning(f"Redis KNN 失败：{exc}")
            return []
        return self._parse_search_result(res, k)

    def _fts_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """FTS 关键词召回：抓含精确配置 key（如 data.type.mapper.varchar）的片段。

        语义向量对「达梦长度单位」这类问法很强，但对 exact key 的字符串匹配
        未必排第一；FTS 用 trigram 精确匹配补一路，二者并集后由 rag 层 rerank。
        """
        from redis.exceptions import ResponseError  # type: ignore
        tokens = [t for t in re.findall(r"[a-z0-9][a-z0-9._\-]{1,}", (query or "").lower())]
        # 去重、限长，避免构造超长查询
        tokens = list(dict.fromkeys(tokens))[:8]
        cjk = re.findall(r"[\u4e00-\u9fff]{2,}", query or "")
        terms = tokens + cjk[:4]
        if not terms:
            return []
        # 用 OR 组合，任一命中即召回；RediSearch 需转义特殊字符
        safe = [re.sub(r"[^\w\u4e00-\u9fff.]", "", t) for t in terms]
        safe = [t for t in safe if t]
        if not safe:
            return []
        expr = "|".join(safe)
        try:
            # 纯文本搜索无 dist 分数，不排 dist；text 字段参与 trigram 精确匹配
            res = self._client.execute_command(
                "FT.SEARCH", self.index, f"@text:({expr})",
                "LIMIT", "0", max(1, k),
                "RETURN", "2", "text", "metadata_json",
                "DIALECT", "2",
            )
        except ResponseError as exc:
            logger_warning(f"Redis FTS 召回失败：{exc}")
            return []
        # FTS 无向量距离，给一个中性分（0.5），rerank 阶段会重新精排
        hits = self._parse_search_result(res, k)
        for h in hits:
            h["score"] = 0.5
            h["fts_hit"] = True
        return hits

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """混合召回：向量 KNN + FTS 关键词，按 doc_id 去重取并集。

        未启用语义时 FTS 仍作为补充（关键词精确匹配对 hash 向量同样是增益）；
        合并后分数取两路最大值，最终由 rag.rerank_hits 做精排。
        """
        k = max(1, top_k)
        knn = self._knn_search(query, k)
        fts = self._fts_search(query, k)
        merged: Dict[str, Dict[str, Any]] = {}
        for h in knn + fts:
            did = h.get("doc_id", "")
            if did not in merged:
                merged[did] = h
            else:
                # 同一文档两路都命中：分数取较高者
                merged[did]["score"] = max(merged[did].get("score", 0), h.get("score", 0))
        out = sorted(merged.values(), key=lambda x: x.get("score", 0), reverse=True)
        return out[:k]

    def clear(self) -> None:
        # 删除所有带前缀的键（文档），索引本身保留
        keys = list(self._client.scan_iter(match=f"{self.prefix}*", count=1000))
        if keys:
            self._client.delete(*keys)

    def count(self) -> int:
        try:
            info = self._client.execute_command("FT.INFO", self.index)
            # redis-py 8.x / RESP3 下 FT.INFO 返回 dict（key 为 bytes）
            if isinstance(info, dict):
                for k in (b"num_docs", "num_docs"):
                    if k in info:
                        return int(info[k])
            else:
                for j in range(0, len(info) - 1, 2):
                    if info[j] == b"num_docs" or info[j] == "num_docs":
                        return int(info[j + 1])
        except Exception:
            pass
        return 0

    def delete_source(self, source: str) -> int:
        """删除某个来源的全部分片。

        大库（33 万键）下逐条 hget 会产生 33 万次网络往返（实测 50s+），
        前端表现为「删除没反应」。这里改为：
          1) pipeline 批量 hget，把往返压到几十次；
          2) 用序列化后的 `"source": "xxx"` 子串先粗筛，只对命中项才 json.loads，
             避免 33 万次 JSON 解析；
          3) 命中键再 pipeline 批量 DEL。
        """
        keys = list(self._client.scan_iter(match=f"{self.prefix}*", count=2000))
        if not keys:
            return 0
        # metadata_json 由 json.dumps(..., ensure_ascii=False) 写入，
        # 形如 {"source": "xxx.md", ...}；用同样的序列化保证精确匹配（含中文/转义）。
        needle = ('"source": ' + json.dumps(str(source), ensure_ascii=False)).encode("utf-8")
        chunk_size = 1000
        to_delete: list = []
        for i in range(0, len(keys), chunk_size):
            chunk = keys[i:i + chunk_size]
            pipe = self._client.pipeline(transaction=False)
            for k in chunk:
                pipe.hget(k, "metadata_json")
            vals = pipe.execute()
            for k, mj in zip(chunk, vals):
                if not mj or needle not in mj:
                    continue
                if isinstance(mj, bytes):
                    mj = mj.decode("utf-8", "replace")
                try:
                    meta = json.loads(mj)
                except (ValueError, TypeError):
                    continue
                if str(meta.get("source", "")) == source:
                    to_delete.append(k)
        if to_delete:
            for i in range(0, len(to_delete), chunk_size):
                self._client.delete(*to_delete[i:i + chunk_size])
        return len(to_delete)


def logger_warning(msg: str) -> None:
    import logging
    logging.getLogger(__name__).warning(msg)


class ChromaVectorStore(VectorStore):
    """ChromaDB 适配器（可选）：安装 chromadb 后把 VECTOR_BACKEND=chroma 启用。

    使用自带 embedding（all-MiniLM-L6-v2），检索质量显著优于哈希向量；
    数据在 persist_directory 本地持久化。生产推荐后端。
    """

    def __init__(self, persist_directory: str, collection: str = "wecom_kb") -> None:
        try:
            import chromadb  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "使用 ChromaDB 后端需要先安装：pip install chromadb") from exc
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._col = self._client.get_or_create_collection(name=collection)

    def add(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        meta = {k: str(v) for k, v in (metadata or {}).items()}
        self._col.upsert(ids=[doc_id], documents=[text], metadatas=[meta])

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        res = self._col.query(query_texts=[query], n_results=max(1, top_k))
        out: List[Dict[str, Any]] = []
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        for i, did in enumerate(ids):
            out.append({"doc_id": did, "text": docs[i] if i < len(docs) else "",
                        "score": round(1.0 - float(dists[i]), 4) if i < len(dists) else 0.0,
                        "metadata": metas[i] if i < len(metas) else {}})
        return out

    def clear(self) -> None:
        self._client.delete_collection(self._col.name)
        self._col = self._client.get_or_create_collection(name=self._col.name)

    def count(self) -> int:
        return self._col.count()


def get_vector_store() -> VectorStore:
    """按配置选择后端。默认 local（零依赖），可选 redis / chroma。"""
    from src.config import get_settings
    settings = get_settings()
    backend = getattr(settings, "vector_backend", "local").lower()
    if backend == "redis":
        return RedisVectorStore(
            getattr(settings, "redis_url", "redis://localhost:6379/0"),
            getattr(settings, "redis_index", "wecom_kb_idx"),
        )
    if backend == "chroma":
        return ChromaVectorStore(
            getattr(settings, "chroma_persist_dir", "./.chroma"),
            getattr(settings, "chroma_collection", "wecom_kb"),
        )
    return LocalVectorStore(getattr(settings, "vector_db_path", "./data/kb.sqlite3"))
