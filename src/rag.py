"""RAG：把 md 文档 / 代码项目切片入库，问答时检索相关片段生成带引用的答案。

既支持历史 md 知识库，也支持扫描 Java/Python/Go 等源码项目目录，
让机器人能基于真实代码回答问题（如「登录逻辑在哪」「XX 接口怎么调」）。
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.vectorstore import VectorStore, get_vector_store

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 120

# 中文业务词 -> 知识库里的配置键别名。
# 现场提问往往用中文叫法（「排除表」），而文档片段里写的是英文 key
# （excludeTab / rule.replace.content），纯中文向量召回容易漏掉。
# 这里做轻量查询扩展；需要新增别名时直接往字典里加即可（无需重建索引）。
QUERY_SYNONYMS: Dict[str, str] = {
    "排除表": "excludeTab excludeTables rule.replace.content",
    "不迁移表": "excludeTables rule.replace.content",
    "忽略表": "excludeTables rule.replace.content",
    "跳过表": "excludeTables rule.replace.content",
    "排除库": "exclude_dbs excludeUser rule.replace.content",
    "不迁移库": "exclude_dbs rule.replace.content",
    "忽略库": "exclude_dbs rule.replace.content",
    "表映射": "tabmap",
    "字段映射": "col tabmap",
    "区分大小写": "case sensitive",
    "断点续传": "resume",
    "线程数": "dumpThreads loadThreads",
    "已存在表": "existingTable keep_data truncate drop_to_recycle",
    "全局自定义": "globalCustomConfig customCfg",
    "mock进程": "ipc.mock.work",
    "mock配置": "ipc.mock.work",
    "源端类型": "source.db.type",
    "目标端类型": "target.db.type",
    "类型映射": "informix.number.sqlserver jdbcSqlType",
    "删除索引": "create.table.drop.on.begin",
    "不建分区": "debug.create.table.add.partition",
    "不建默认值": "debug.create.table.add.default",
    "ddl": "targetjdbc.loader.ddl.createtable.not.use.src.ddlsql",
    "不装载数据": "dump.no.data",
    "只建表结构": "dump.no.data",
    "增量": "source.dump.format.file.has.increment",
    "字符集信息": "create.table.charset.info",
    "字符集映射": "targetjdbc.column.collate.map",
    "连接池": "db.pool.type",
    "连接超时": "src.db.url.options tgt.db.url.options",
    "gbk": "characterEncoding",
    "兼容模式": "compatible.mode.opengauss",
    "transfer": "use.transfer.client",
    "导出数据太多": "queue.batch.size memory.check.enable",
    "队列": "queue.batch.size",
    # 新增：完整配置字典常用中文叫法
    # 注意版本归属：dm.varchar.length.in.char 仅9版本(iastream-parent)存在；
    # 8版本(dumper-rdbms)控制 varchar 长度单位的是 data.type.mapper.varchar 的 lengthUnit 字段。
    # 不能把查询只导向 9版 key，否则8版配置召不回、还会被误答成「两版通用」。
    "达梦": "varchar dm.varchar.length.in.char data.type.mapper.varchar lengthUnit",
    "varchar长度单位": "varchar lengthUnit data.type.mapper.varchar dm.varchar.length.in.char",
    "达梦varchar": "data.type.mapper.varchar lengthUnit dm.varchar.length.in.char",
    "varchar字段长度扩展": "type.conversion.string.extend.field.length.rate "
                        "type.conversion.char.type.enable.extend "
                        "dm.varchar.length.in.char data.type.mapper.varchar",
    "字段长度扩展": "type.conversion.string.extend.field.length.rate "
                  "type.conversion.char.type.enable.extend",
    "自动扩展": "type.conversion.string.extend.field.length.rate type.conversion.char.type.enable.extend",
    "表字符集": "mysql.table.character",
    "建表编码": "mysql.table.character create.table.charset.info",
    "排序规则": "mysql.table.collate targetjdbc.column.collate",
    "忽略外键": "handler.ignore.foreign.key",
    "延时创建索引": "handler.delay.create.index.at.full",
    "存在表处理": "handler.existing.table",
    "lob预读": "oracle.common.lob.prefetch",
    "并发查询": "oceanbase.common.client.query.parallel",
    "事务数": "db2.track.maxctx",
    "生命周期": "datahub.life.cycle",
    "大表分片": "sqlserver.dump.cut.bigtab",
}


def expand_query(query: str) -> str:
    """把中文业务词扩展为配置键别名，提升向量召回（不改历史消息）。"""
    q = (query or "").strip()
    extra = [keys for zh, keys in QUERY_SYNONYMS.items() if zh in q]
    return (q + " " + " ".join(extra)).strip() if extra else q

# 可索引的源码 / 文档扩展名 -> 语言标签（用于 metadata 与引用展示）
CODE_EXTENSIONS: Dict[str, str] = {
    ".java": "java", ".kt": "kotlin", ".py": "python", ".js": "javascript",
    ".ts": "typescript", ".jsx": "javascript", ".tsx": "typescript",
    ".go": "go", ".rs": "rust", ".c": "c", ".h": "c", ".cpp": "cpp",
    ".hpp": "cpp", ".cs": "csharp", ".php": "php", ".rb": "ruby",
    ".scala": "scala", ".sh": "shell", ".sql": "sql",
    ".md": "markdown", ".txt": "text", ".rst": "text",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".xml": "xml", ".properties": "config", ".gradle": "config",
    ".ini": "config", ".conf": "config",
}
# 默认跳过的目录（依赖、构建产物、版本控制、隐私目录）
DEFAULT_EXCLUDE_DIRS: Set[str] = {
    ".git", ".svn", ".hg", "node_modules", "target", "build", "dist",
    "__pycache__", ".venv", "venv", "env", ".idea", ".vscode", ".m2",
    ".gradle", "vendor", "bin", "obj", ".next", "coverage", ".chroma",
}


def split_markdown(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE,
                   overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """按行优先切分 md，保证表格行/配置项不被拦腰截断。

    配置文档多为表格，一行就是一个完整配置项（如
    `| data.type.mapper.varchar.to.nvarchar | ... | 源端utf8目标端gbk设true |`）。
    按字符硬切会把 key 和它的说明切到不同片段，导致检索命中 key 却丢失答案。
    因此这里以「整行」为最小单位累积成块，只有单行本身就超长时才按字符滑窗切。
    """
    text = (text or "").replace("\r\n", "\n")
    lines = text.split("\n")
    chunks: List[str] = []
    buf: List[str] = []

    def flush() -> None:
        if buf:
            block = "\n".join(buf).strip()
            if block:
                chunks.append(block)
            buf.clear()

    for line in lines:
        if len(line) > chunk_size:
            # 单行超长（极少见，如整段无换行的 JSON）：先冲刷，再按字符滑窗切
            flush()
            start = 0
            while start < len(line):
                chunks.append(line[start:start + chunk_size])
                start += chunk_size - overlap
            continue
        # 空行作为自然分隔：若已积累内容则单独成块（保留段落边界）
        if not line.strip():
            if buf:
                flush()
            continue
        cur_len = sum(len(x) + 1 for x in buf)
        if cur_len + len(line) + 1 > chunk_size and buf:
            flush()
        buf.append(line)
    flush()
    return chunks


def index_document(store: VectorStore, source: str, text: str,
                   chunk_size: int = DEFAULT_CHUNK_SIZE,
                   overlap: int = DEFAULT_OVERLAP) -> int:
    """把单个 md 文档切块入库，doc_id 形如 <source>#<序号>。"""
    chunks = split_markdown(text, chunk_size, overlap)
    store.add_batch([
        (f"{source}#{i}", chunk, {"source": source, "chunk": i})
        for i, chunk in enumerate(chunks)
    ])
    return len(chunks)


def index_directory(store: VectorStore, directory: str,
                    glob: str = "**/*.md") -> Dict[str, Any]:
    """递归索引目录下所有 md 文件，返回统计。"""
    root = Path(directory)
    files = sorted(p for p in root.glob(glob) if p.is_file()) if root.is_dir() else []
    total_chunks = 0
    indexed_files = 0
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            logger.warning("skip unreadable file: %s", p)
            continue
        n = index_document(store, str(p.relative_to(root)), text)
        total_chunks += n
        indexed_files += 1
    return {"files": indexed_files, "chunks": total_chunks,
            "total_in_store": store.count()}


def index_code_project(
    store: VectorStore,
    project_dir: str,
    source_name: str = "",
    extensions: Optional[Dict[str, str]] = None,
    exclude_dirs: Optional[Set[str]] = None,
    max_file_bytes: int = 512 * 1024,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    clear_source_first: bool = True,
    version: str = "",
) -> Dict[str, Any]:
    """递归扫描源码项目目录，把代码/文档文件切片入库。

    - source_name：入库来源前缀（如项目名），便于 delete_source 整体清除/重建。
    - extensions：要索引的扩展名 -> 语言标签；默认 CODE_EXTENSIONS。
    - exclude_dirs：跳过的目录名；默认 DEFAULT_EXCLUDE_DIRS。
    - max_file_bytes：单文件大小上限，跳过超大文件（如数据文件、二进制）。
    - clear_source_first：重建前先删除该项目旧的切片，避免重复累积。
    - version：版本标签（如「8版本」「9版本」），写入 metadata，回答时用于区分配置归属。

    返回统计信息：files / chunks / skipped / languages / total_in_store。
    """
    root = Path(project_dir)
    exts = extensions if extensions is not None else CODE_EXTENSIONS
    excludes = exclude_dirs if exclude_dirs is not None else DEFAULT_EXCLUDE_DIRS
    prefix = (source_name or root.name).strip("/\\")

    if clear_source_first:
        try:
            store.delete_source(prefix)
        except Exception as exc:  # pragma: no cover
            logger.warning("clear source failed: %s", exc)

    if not root.is_dir():
        return {"files": 0, "chunks": 0, "skipped": 0, "languages": {},
                "total_in_store": store.count(), "error": f"目录不存在：{project_dir}"}

    total_chunks = 0
    indexed_files = 0
    skipped: List[str] = []
    languages: Dict[str, int] = {}
    pending: List[tuple] = []
    BATCH_SIZE = 2000

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        # 跳过被排除目录中的任意层级文件
        if any(part in excludes for part in path.relative_to(root).parts[:-1]):
            continue
        suffix = path.suffix.lower()
        lang = exts.get(suffix)
        if lang is None:
            continue
        try:
            size = path.stat().st_size
            if size > max_file_bytes:
                skipped.append(f"{path.name} (超过 {max_file_bytes} 字节)")
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            skipped.append(f"{path.name} (无法读取：{exc})")
            continue

        rel = str(path.relative_to(root)).replace("\\", "/")
        source = f"{prefix}/{rel}" if prefix else rel
        chunks = split_markdown(text, chunk_size, overlap)
        for i, chunk in enumerate(chunks):
            meta: Dict[str, Any] = {"source": source, "language": lang,
                                    "chunk": i, "project": prefix}
            if version:
                meta["version"] = version
            pending.append((f"{source}#{i}", chunk, meta))
        total_chunks += len(chunks)
        indexed_files += 1
        languages[lang] = languages.get(lang, 0) + 1
        if len(pending) >= BATCH_SIZE:
            store.add_batch(pending)
            pending.clear()
    if pending:
        store.add_batch(pending)

    return {
        "files": indexed_files,
        "chunks": total_chunks,
        "skipped": len(skipped),
        "skipped_detail": skipped[:20],
        "languages": languages,
        "total_in_store": store.count(),
    }


def delete_document(store: VectorStore, source: str) -> int:
    """删除某个来源文件/项目的全部切片，返回删除条数。"""
    return store.delete_source(source)


_RERANK_MODEL = None


def _get_reranker():
    """懒加载 bge-reranker；未开启或失败返回 None。"""
    global _RERANK_MODEL
    import os
    if os.getenv("RERANK_ENABLED", "0").strip() not in ("1", "true", "True", "yes"):
        return None
    if _RERANK_MODEL is not None:
        return _RERANK_MODEL
    name = os.getenv("RERANK_MODEL_PATH", "").strip() or \
        os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base").strip()
    try:
        from sentence_transformers import CrossEncoder  # type: ignore
        logger.info(f"加载重排模型：{name}")
        _RERANK_MODEL = CrossEncoder(name)
        return _RERANK_MODEL
    except Exception as exc:
        logger.warning(f"重排模型加载失败（{name}）：{exc}；回退 token 重排")
        return None


def detect_version(query: str) -> str:
    """从提问里识别用户明确指定的版本，返回 '8版本'/'9版本' 或空串。

    只在用户明确点名版本时返回，避免误伤「达梦varchar长度单位」这类通用问法。
    """
    q = (query or "").lower()
    has8 = bool(re.search(r"8\s*版|8\.0|dumper[-_]?rdbms|develop\.learn", q))
    has9 = bool(re.search(r"9\s*版|9\.0|iastream[-_]?parent|feature/9", q))
    if has8 and not has9:
        return "8版本"
    if has9 and not has8:
        return "9版本"
    return ""


def rerank_hits(query: str, hits: List[Dict[str, Any]],
                vector_weight: float = 0.35) -> List[Dict[str, Any]]:
    """重排召回结果：优先 bge-reranker 精排，未开启则回退 token 精确匹配。

    - bge-reranker：把 (query, text) pair 送交叉编码器打分，语义级精排，
      对「达梦长度单位」这类中文问法与英文配置 key 的对应关系理解最准。
    - token 匹配 fallback：零依赖，配置名/英文标识符精确命中，够用。
    """
    from src.vectorstore import token_overlap_score
    model = _get_reranker()
    if model is not None and hits:
        try:
            pairs = [(query, (h.get("text", "") or "")[:512]) for h in hits]
            scores = model.predict(pairs)
            out: List[Dict[str, Any]] = []
            for h, s in zip(hits, scores):
                item = dict(h)
                item["rerank_score"] = round(float(s), 4)
                item["score"] = round(float(s), 4)
                out.append(item)
            out.sort(key=lambda x: x["score"], reverse=True)
            return out
        except Exception as exc:
            logger.warning(f"bge-reranker 精排失败：{exc}；回退 token 重排")

    out: List[Dict[str, Any]] = []
    for h in hits:
        text = h.get("text", "") or ""
        tok = token_overlap_score(query, text)
        vec = float(h.get("score", 0) or 0)
        final = vector_weight * vec + (1 - vector_weight) * tok
        # 信息量惩罚：只有一个 key 的短标题块（如「### ipc.mock.work」）覆盖率
        # 恒为 1.0，会挤掉包含 value/说明的完整答案块。按内容长度轻微降权，
        # 让「能真正回答问题」的片段排前面；不影响长文档的正常检索。
        n = len(text.strip())
        if n < 40:
            final *= 0.55
        elif n < 80:
            final *= 0.85
        item = dict(h)
        item["token_score"] = round(tok, 4)
        item["vector_score"] = round(vec, 4)
        item["score"] = round(final, 4)
        out.append(item)
    out.sort(key=lambda x: x["score"], reverse=True)
    return out


def build_context(query: str, top_k: int = 4, store: Optional[VectorStore] = None,
                  score_threshold: float = 0.02) -> Dict[str, Any]:
    """检索与问题相关的片段，构造可直接注入 LLM 的上下文与引用来源。"""
    store = store or get_vector_store()
    # 中文业务词先扩展成配置键别名，避免「排除表」召回不到 excludeTables 片段
    expanded = expand_query(query)
    # 先取更宽的候选集再重排，避免正确答案在 top_k 之外被直接丢弃
    candidate_k = max(top_k * 8, 32)
    raw_hits = store.search(expanded, top_k=candidate_k)
    # 版本硬过滤：用户明确指定版本时，剔除另一版本的源码切片，从根上杜绝版本混淆。
    # 无版本的速查表切片保留（其正文已带版本标注），避免8版专属问题被9版源码带偏。
    want_ver = detect_version(query)
    if want_ver:
        other = "9版本" if want_ver == "8版本" else "8版本"
        raw_hits = [h for h in raw_hits
                    if str((h.get("metadata") or {}).get("version", "")) != other]
    hits = rerank_hits(expanded, raw_hits)
    hits = [h for h in hits[:top_k] if h.get("score", 0) >= score_threshold]
    if not hits:
        return {"context": "", "sources": [], "hits": []}
    blocks: List[str] = []
    sources: List[str] = []
    for i, h in enumerate(hits, 1):
        meta = h.get("metadata") or {}
        src = str(meta.get("source", h.get("doc_id", "未知来源")))
        lang = str(meta.get("language", ""))
        ver = str(meta.get("version", ""))
        parts = [p for p in (ver, lang) if p]
        label = f"{src} [{' / '.join(parts)}]" if parts else src
        sources.append(label)
        blocks.append(f"[{i}] 来源：{label}\n{h.get('text', '')}")
    context = (
        "以下是从知识库检索到的参考资料，回答时严格依据这些内容作答，直接给出结论与配置值；"
        "只输出答案正文，不要附加任何来源清单、文件名或引用标记。\n"
        "重要：只要参考资料里出现了与提问相关的配置项（包括中文叫法对应的英文 key），"
        "就必须基于这些资料给出明确回答，禁止说「未检索到」「资料中没有」「建议转人工」——"
        "检索系统已经判定这些资料与问题相关，说未检索到是错误的。\n"
        "配置项常有中英文别名（例如「排除表」= excludeTab / excludeTables / "
        "rule.replace.content 中的 excludeTables，「排除库」= exclude_dbs / excludeUser）。"
        "提问用中文叫法、资料里写英文 key 时，按资料里的英文 key 和原文示例直接回答，"
        "不得因为提问没写出英文 key 就声称资料未给出该配置。\n"
        "版本区分（极其重要）：资料的「来源」可能标注「8版本」或「9版本」（8版本=dumper-rdbms，"
        "9版本=iastream-parent）。回答配置问题时必须说明该配置属于哪个版本；"
        "若同一配置在两个版本都存在且取值/说明不同，要分别列出「8版本：……」「9版本：……」，"
        "不得把不同版本的配置混为一谈。\n"
        "【达梦 varchar 长度单位/长度扩展的权威结论，必须严格遵守】"
        "8版本(dumper-rdbms)根本没有 dm.varchar.length.in.char 这个配置项，"
        "8版本控制 varchar 长度单位/长度扩展的是 data.type.mapper.varchar 这个 JSON 配置，"
        "其 lengthUnit 字段控制单位（空串=跟随数据库默认），完整默认值为 "
        "{\"multiFactor\":4, \"maxLength\": 4000, \"type0\": \"varchar2\", \"jdbcSqlType0\": 12, "
        "\"type1\": \"clob\", \"jdbcSqlType1\":2005, \"lengthUnit\":\"\", \"minLength\": 4}。"
        "dm.varchar.length.in.char 是9版本(iastream-parent)独有的配置（默认0，1=按字符char/0=按字节byte）。"
        "绝对禁止把 dm.varchar.length.in.char 说成「8/9版本通用」「两版key一致」——8版无此key。"
        "用户问到达梦 varchar 长度单位/长度扩展且未指定版本时，"
        "必须同时给出：8版本用 data.type.mapper.varchar（含 lengthUnit），9版本用 dm.varchar.length.in.char。\n\n"
        + "\n\n".join(blocks)
    )
    return {"context": context, "sources": list(dict.fromkeys(sources)), "hits": hits}


def augment_messages(messages: List[Dict[str, str]], query: str,
                     top_k: int = 4, store: Optional[VectorStore] = None) -> Dict[str, Any]:
    """在原有会话消息前注入 RAG 上下文 system 消息（不改历史消息）。"""
    rag = build_context(query, top_k=top_k, store=store)
    out: List[Dict[str, str]] = []
    if rag["context"]:
        out.append({"role": "system", "content": rag["context"]})
    out.extend(messages)
    return {"messages": out, "sources": rag["sources"], "hits": rag["hits"]}
