"""知识库上传管理页（/kb）。

提供可视化页面 + REST API：上传 md/代码文件、上传项目压缩包、按路径索引
本地 Java 项目、文件管理、重建索引、检索测试、后端配置查看。

设计要点：
- 页面为内嵌单文件 HTML（无外部 CDN 依赖），Docker 部署后直接可用。
- 所有写盘/解压路径做穿越防护，限制在 KB_UPLOAD_DIR 之内。
- 每个来源文件以 source 前缀切片入库，删除/重建时按 source 精确清理。
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from src.config import get_settings
from src.rag import (
    CODE_EXTENSIONS,
    build_context,
    delete_document,
    index_code_project,
    index_document,
)
from src.vectorstore import get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/kb", tags=["knowledge-base"])

# 单文件大小上限（默认 50MB）与上传总数上限
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_FILES = 500


def _upload_dir() -> Path:
    settings = get_settings()
    p = Path(getattr(settings, "kb_upload_dir", "./data/uploads")).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe_target(base: Path, name: str) -> Path:
    """把用户提供的文件名解析为 base 内的安全路径，防目录穿越。"""
    cleaned = (name or "").replace("\\", "/").lstrip("/")
    parts = [p for p in cleaned.split("/") if p not in ("", ".", "..")]
    if not parts:
        raise HTTPException(status_code=400, detail="非法文件名")
    target = (base.joinpath(*parts)).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise HTTPException(status_code=400, detail="路径穿越被拒绝")
    return target


def _ext_lang(name: str) -> str:
    from src.rag import CODE_EXTENSIONS as EXTS
    return EXTS.get(Path(name).suffix.lower(), "text")


# ---------------------------------------------------------------------------
# Git 源码仓库：克隆 / 同步 / 索引
# 仓库元数据保存在 projects/repos.json；源码目录保存在 kb_project_dir 下。
# ---------------------------------------------------------------------------
def _projects_root() -> Path:
    s = get_settings()
    p = Path(getattr(s, "kb_project_dir", "./data/projects")).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _repos_file() -> Path:
    return _projects_root() / "repos.json"


def _load_repos() -> List[Dict[str, Any]]:
    f = _repos_file()
    if not f.is_file():
        return []
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _save_repos(repos: List[Dict[str, Any]]) -> None:
    _repos_file().write_text(
        json.dumps(repos, ensure_ascii=False, indent=2), encoding="utf-8")


def _validate_repo_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", (name or "").strip()).strip("-.")
    if not cleaned:
        raise HTTPException(status_code=400, detail="非法仓库名")
    return cleaned


def _validate_repo_url(url: str) -> str:
    u = (url or "").strip()
    if not (u.startswith("ssh://") or u.startswith("http://")
            or u.startswith("https://") or re.match(r"^[\w.\-]+@[\w.\-]+:", u)):
        raise HTTPException(
            status_code=400, detail="仅支持 ssh://、http(s):// 或 git@host:path 形式的 Git 地址")
    return u


def _validate_branch(branch: str) -> str:
    b = (branch or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9._/\-]+", b):
        raise HTTPException(status_code=400, detail="非法分支名")
    return b


def _derive_repo_name(url: str) -> str:
    s = url.rstrip("/")
    if s.endswith(".git"):
        s = s[:-4]
    return _validate_repo_name(s.rsplit("/", 1)[-1].split(":")[-1])


def _run_git(args: List[str], timeout: int = 900) -> str:
    try:
        proc = subprocess.run(
            ["git"] + args, cwd=str(_projects_root()),
            capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail="服务器未安装 git") from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail="git 操作超时") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise HTTPException(status_code=400, detail=f"git 执行失败：{detail}")
    return proc.stdout or ""


def _index_repo(store, repo_dir: Path, name: str,
                version: str = "") -> Dict[str, Any]:
    """先清该仓库旧切片，再重新索引，避免重复累积。"""
    try:
        store.delete_source(name)
    except Exception:
        pass
    return index_code_project(store, str(repo_dir), source_name=name,
                              version=version)


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------
@router.get("", response_class=HTMLResponse)
@router.get("/", response_class=HTMLResponse)
def kb_page() -> HTMLResponse:
    return HTMLResponse(_HTML)


# ---------------------------------------------------------------------------
# 配置 / 统计
# ---------------------------------------------------------------------------
@router.get("/api/config")
def kb_config() -> Dict[str, Any]:
    s = get_settings()
    store = get_vector_store()
    backend = getattr(s, "vector_backend", "local").lower()
    masked_url = ""
    if backend == "redis":
        raw = getattr(s, "redis_url", "")
        # 隐藏密码
        if "@" in raw:
            scheme, rest = raw.split("://", 1)
            userinfo, hostpart = rest.rsplit("@", 1)
            user = userinfo.split(":", 1)[0]
            masked_url = f"{scheme}://{user}:***@{hostpart}"
        else:
            masked_url = raw
    backend_label = {"local": "本地 SQLite", "redis": "Redis", "chroma": "ChromaDB"}.get(backend, backend)
    return {
        "backend": backend,
        "backend_label": backend_label,
        "redis_url": masked_url,
        "redis_index": getattr(s, "redis_index", "wecom_kb_idx"),
        "vector_db_path": getattr(s, "vector_db_path", "./data/kb.sqlite3"),
        "upload_dir": str(_upload_dir()),
        "project_dir": getattr(s, "kb_project_dir", "./data/projects"),
        "rag_top_k": getattr(s, "rag_top_k", 4),
        "rag_enabled": getattr(s, "rag_enabled", True),
        "chunks_in_store": store.count(),
        "supported_exts": sorted(CODE_EXTENSIONS.keys()),
    }


@router.get("/api/files")
def kb_files() -> Dict[str, Any]:
    base = _upload_dir()
    files: List[Dict[str, Any]] = []
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        files.append({
            "name": str(p.relative_to(base)).replace("\\", "/"),
            "size": p.stat().st_size,
            "language": _ext_lang(p.name),
        })
    return {"files": files, "total": len(files)}


# ---------------------------------------------------------------------------
# 上传文件（md / 代码文件，可多选）
# ---------------------------------------------------------------------------
@router.post("/api/upload")
async def kb_upload(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="未选择文件")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"一次最多上传 {MAX_FILES} 个文件")

    base = _upload_dir()
    store = get_vector_store()
    results: List[Dict[str, Any]] = []
    total_chunks = 0

    for uf in files:
        name = uf.filename or "unnamed"
        target = _safe_target(base, name)
        try:
            data = await uf.read()
        finally:
            await uf.close()
        if len(data) > MAX_FILE_BYTES:
            results.append({"name": name, "ok": False, "error": "文件超过 50MB"})
            continue
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            results.append({"name": name, "ok": False, "error": "非 UTF-8 文本文件"})
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        source = str(target.relative_to(base)).replace("\\", "/")
        # 先清该来源旧切片再写入，避免重复累积
        try:
            store.delete_source(source)
        except Exception:
            pass
        n = index_document(store, source, text)
        total_chunks += n
        results.append({"name": name, "ok": True, "chunks": n,
                        "language": _ext_lang(name)})

    return {"results": results, "total_chunks": total_chunks,
            "chunks_in_store": store.count()}


# ---------------------------------------------------------------------------
# 上传项目压缩包（zip），解压后按源码项目索引
# ---------------------------------------------------------------------------
@router.post("/api/upload-zip")
async def kb_upload_zip(file: UploadFile = File(...)) -> Dict[str, Any]:
    name = file.filename or "project.zip"
    if not name.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="仅支持 .zip 文件")
    data = await file.read()
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=400, detail="压缩包超过 50MB")
    await file.close()

    base = _upload_dir()
    project_name = Path(name).stem or "project"
    project_dir = _safe_target(base, project_name)
    if project_dir.exists():
        shutil.rmtree(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                mname = member.filename.replace("\\", "/").lstrip("/")
                raw_parts = mname.split("/")
                # 含 .. 的条目一律跳过（zip-slip 防护），不进入索引
                if ".." in raw_parts:
                    continue
                parts = [p for p in raw_parts if p not in ("", ".")]
                if not parts:
                    continue
                target = (project_dir.joinpath(*parts)).resolve()
                try:
                    target.relative_to(project_dir.resolve())
                except ValueError:
                    continue  # 跳过 zip 内的路径穿越条目（zip-slip）
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="无效的 zip 文件")

    store = get_vector_store()
    stat = index_code_project(store, str(project_dir), source_name=project_name)
    return {"project": project_name, **stat}


# ---------------------------------------------------------------------------
# 按服务器端路径索引本地项目（Docker 挂载卷场景）
# ---------------------------------------------------------------------------
@router.post("/api/index-path")
def kb_index_path(payload: Dict[str, Any]) -> Dict[str, Any]:
    path = str(payload.get("path", "")).strip()
    source = str(payload.get("source", "")).strip()
    if not path:
        raise HTTPException(status_code=400, detail="请提供项目目录路径")
    p = Path(path).expanduser()
    if not p.is_dir():
        raise HTTPException(status_code=400, detail=f"目录不存在或不可访问：{path}")
    store = get_vector_store()
    stat = index_code_project(store, str(p.resolve()), source_name=source or p.name)
    return {"path": str(p.resolve()), **stat}


# ---------------------------------------------------------------------------
# Git 仓库管理 API
# ---------------------------------------------------------------------------
@router.get("/api/repos")
def kb_repos() -> Dict[str, Any]:
    root = _projects_root()
    items: List[Dict[str, Any]] = []
    for repo in _load_repos():
        name = str(repo.get("name", ""))
        target = _safe_target(root, name)
        item = dict(repo)
        item["exists"] = target.is_dir()
        item["path"] = str(target)
        items.append(item)
    return {"repos": items, "total": len(items)}


@router.post("/api/repos")
def kb_add_repo(payload: Dict[str, Any]) -> Dict[str, Any]:
    """克隆（或复用）Git 仓库的指定分支并索引到知识库。"""
    url = _validate_repo_url(str(payload.get("url", "")))
    branch = _validate_branch(str(payload.get("branch", "master")))
    name = _validate_repo_name(str(payload.get("name", "")) or _derive_repo_name(url))
    version = str(payload.get("version", "")).strip()
    update = bool(payload.get("update", False))

    root = _projects_root()
    target = _safe_target(root, name)
    if target.exists():
        if not target.is_dir():
            raise HTTPException(status_code=400, detail="同名路径已存在且不是目录")
        if update:
            _run_git(["-C", str(target), "fetch", "--depth", "1", "origin", branch])
            _run_git(["-C", str(target), "checkout", "-B", branch, "FETCH_HEAD"])
        action = "updated" if update else "reused"
    else:
        _run_git(["clone", "--depth", "1", "--branch", branch, url, str(target)])
        action = "cloned"

    if not target.is_dir():
        raise HTTPException(status_code=500, detail="仓库目录未生成")
    head = ""
    try:
        head = _run_git(["-C", str(target), "rev-parse", "--short", "HEAD"]).strip()
    except HTTPException:
        pass

    store = get_vector_store()
    stat = _index_repo(store, target, name, version=version)
    repos = _load_repos()
    repos = [r for r in repos if str(r.get("name")) != name]
    repos.append({
        "name": name, "url": url, "branch": branch, "head": head,
        "version": version,
        "path": str(target), "files": stat.get("files", 0),
        "chunks": stat.get("chunks", 0),
        "indexed_at": datetime.now().isoformat(timespec="seconds"),
    })
    _save_repos(repos)
    return {"action": action, "name": name, "url": url, "branch": branch,
            "version": version, "head": head, **stat}


@router.post("/api/repos/{name}/sync")
def kb_sync_repo(name: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """拉取仓库最新提交并重建该来源的索引。"""
    root = _projects_root()
    target = _safe_target(root, name)
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="仓库目录不存在，请重新添加")
    repos = _load_repos()
    record = next((r for r in repos if str(r.get("name")) == name), {})
    branch = _validate_branch(str((payload or {}).get("branch", record.get("branch", "master"))))

    _run_git(["-C", str(target), "fetch", "--depth", "1", "origin", branch])
    _run_git(["-C", str(target), "checkout", "-B", branch, "FETCH_HEAD"])
    head = _run_git(["-C", str(target), "rev-parse", "--short", "HEAD"]).strip()

    store = get_vector_store()
    version = str((payload or {}).get("version", record.get("version", ""))).strip()
    stat = _index_repo(store, target, name, version=version)
    for r in repos:
        if str(r.get("name")) == name:
            r.update({"branch": branch, "head": head, "version": version,
                      "files": stat.get("files", 0), "chunks": stat.get("chunks", 0),
                      "indexed_at": datetime.now().isoformat(timespec="seconds")})
    _save_repos(repos)
    return {"name": name, "branch": branch, "head": head,
            "version": version, **stat}


@router.delete("/api/repos/{name}")
def kb_delete_repo(name: str) -> Dict[str, Any]:
    """删除仓库目录及其全部索引切片。"""
    root = _projects_root()
    target = _safe_target(root, name)
    store = get_vector_store()
    deleted = store.delete_source(name)
    if target.is_dir():
        shutil.rmtree(target)
    repos = [r for r in _load_repos() if str(r.get("name")) != name]
    _save_repos(repos)
    return {"deleted_repo": name, "deleted_chunks": deleted,
            "chunks_in_store": store.count()}


@router.post("/api/reindex")
def kb_reindex() -> Dict[str, Any]:
    """从上传目录 + 已添加 Git 仓库重建全部索引（清空向量库后重新切片）。"""
    base = _upload_dir()
    store = get_vector_store()
    store.clear()
    files = sorted(p for p in base.rglob("*") if p.is_file())
    total_chunks = 0
    indexed = 0
    for p in files:
        try:
            text = p.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        source = str(p.relative_to(base)).replace("\\", "/")
        total_chunks += index_document(store, source, text)
        indexed += 1

    repos_indexed = 0
    root = _projects_root()
    for repo in _load_repos():
        name = str(repo.get("name", ""))
        target = _safe_target(root, name)
        if not target.is_dir():
            continue
        stat = index_code_project(store, str(target), source_name=name,
                                  version=str(repo.get("version", "")))
        total_chunks += stat.get("chunks", 0)
        repos_indexed += 1

    return {"files": indexed, "repos": repos_indexed, "chunks": total_chunks,
            "chunks_in_store": store.count()}


# ---------------------------------------------------------------------------
# 文件删除
# ---------------------------------------------------------------------------
@router.delete("/api/files/{name:path}")
def kb_delete_file(name: str) -> Dict[str, Any]:
    base = _upload_dir()
    target = _safe_target(base, name)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    source = str(target.relative_to(base)).replace("\\", "/")
    store = get_vector_store()
    deleted = store.delete_source(source)
    target.unlink()
    return {"deleted_file": source, "deleted_chunks": deleted,
            "chunks_in_store": store.count()}


# ---------------------------------------------------------------------------
# 检索测试
# ---------------------------------------------------------------------------
@router.post("/api/search")
def kb_search(payload: Dict[str, Any]) -> Dict[str, Any]:
    query = str(payload.get("query", "")).strip()
    if not query:
        raise HTTPException(status_code=400, detail="请输入问题")
    top_k = int(payload.get("top_k", 4))
    top_k = max(1, min(top_k, 20))
    ctx = build_context(query, top_k=top_k)
    hits = [{
        "source": str((h.get("metadata") or {}).get("source", h.get("doc_id", ""))),
        "language": str((h.get("metadata") or {}).get("language", "")),
        "score": h.get("score", 0),
        "text": h.get("text", "")[:500],
    } for h in ctx["hits"]]
    return {"query": query, "has_context": bool(ctx["context"]),
            "sources": ctx["sources"], "hits": hits}


# ---------------------------------------------------------------------------
# 内嵌页面
# ---------------------------------------------------------------------------
_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>知识库管理 · 企业微信问答机器人</title>
<style>
  :root{
    --bg:#f5f7fa; --card:#fff; --ink:#1f2937; --sub:#6b7280; --line:#e5e7eb;
    --brand:#2563eb; --brand-d:#1d4ed8; --ok:#16a34a; --warn:#d97706; --err:#dc2626;
    --chip:#eff6ff;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
    font-size:14px;line-height:1.6}
  header{background:linear-gradient(135deg,#1e3a8a,#2563eb);color:#fff;padding:18px 24px}
  header h1{margin:0;font-size:19px;font-weight:600}
  header p{margin:4px 0 0;opacity:.85;font-size:12px}
  .wrap{max-width:1080px;margin:20px auto;padding:0 16px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;
    padding:18px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
  .card h2{margin:0 0 4px;font-size:15px}
  .card .desc{color:var(--sub);font-size:12px;margin:0 0 14px}
  .span2{grid-column:1/-1}
  .drop{border:2px dashed #c7d2fe;border-radius:10px;padding:26px 16px;text-align:center;
    color:var(--sub);cursor:pointer;transition:.2s;background:#fafbff}
  .drop:hover,.drop.drag{border-color:var(--brand);background:var(--chip);color:var(--brand-d)}
  .drop b{color:var(--brand-d)}
  input[type=file]{display:none}
  button{border:0;border-radius:8px;padding:9px 16px;font-size:13px;cursor:pointer;
    background:var(--brand);color:#fff;font-weight:500;transition:.15s}
  button:hover{background:var(--brand-d)}
  button.ghost{background:#fff;color:var(--brand);border:1px solid var(--brand)}
  button.ghost:hover{background:var(--chip)}
  button.sm{padding:5px 10px;font-size:12px}
  button.danger{background:#fee2e2;color:var(--err)}
  button.danger:hover{background:#fecaca}
  button:disabled{opacity:.5;cursor:not-allowed}
  input[type=text],input[type=number]{width:100%;padding:9px 11px;border:1px solid var(--line);
    border-radius:8px;font-size:13px;font-family:inherit}
  label{display:block;font-size:12px;color:var(--sub);margin:10px 0 5px}
  .row{display:flex;gap:8px;align-items:center}
  .row>*{flex:1}
  .row .fix{flex:0 0 auto}
  table{width:100%;border-collapse:collapse;font-size:13px}
  th,td{text-align:left;padding:8px 6px;border-bottom:1px solid var(--line)}
  th{color:var(--sub);font-weight:500;font-size:12px}
  .tag{display:inline-block;padding:1px 8px;border-radius:20px;background:var(--chip);
    color:var(--brand-d);font-size:11px}
  .tag.g{background:#dcfce7;color:#15803d}
  .stat{display:flex;gap:24px;flex-wrap:wrap}
  .stat .item{background:#f8fafc;border:1px solid var(--line);border-radius:10px;
    padding:12px 18px;min-width:120px}
  .stat .num{font-size:22px;font-weight:700;color:var(--brand-d)}
  .stat .lbl{font-size:12px;color:var(--sub)}
  .kv{font-size:12px;color:var(--sub)}
  .kv b{color:var(--ink);font-weight:500}
  #log{background:#0f172a;color:#a5f3fc;border-radius:8px;padding:12px;
    font-family:Consolas,Monaco,monospace;font-size:12px;max-height:220px;overflow:auto;white-space:pre-wrap}
  .msg{padding:8px 12px;border-radius:8px;font-size:13px;margin:8px 0;display:none}
  .msg.show{display:block}
  .msg.ok{background:#dcfce7;color:#166534}
  .msg.err{background:#fee2e2;color:#991b1b}
  .hit{border:1px solid var(--line);border-radius:8px;padding:10px;margin:8px 0;background:#fafafa}
  .hit .meta{font-size:12px;color:var(--brand-d);margin-bottom:4px}
  .hit pre{white-space:pre-wrap;font-family:inherit;font-size:12px;color:#374151;margin:0}
  .tabs{display:flex;gap:6px;margin-bottom:14px;flex-wrap:wrap}
  .tabs button{background:#f1f5f9;color:#475569}
  .tabs button.on{background:var(--brand);color:#fff}
  .hint{background:#fffbeb;border:1px solid #fde68a;color:#92400e;
    border-radius:8px;padding:10px 12px;font-size:12px;margin-top:10px}
  /* 自定义确认弹窗 */
  .modal-mask{position:fixed;inset:0;background:rgba(15,23,42,.5);backdrop-filter:blur(3px);
    display:none;align-items:center;justify-content:center;z-index:9999;padding:16px}
  .modal-mask.show{display:flex}
  .modal{background:#fff;border-radius:16px;width:min(440px,94vw);padding:26px 26px 22px;
    box-shadow:0 24px 70px rgba(0,0,0,.28);animation:pop .18s ease-out}
  @keyframes pop{from{transform:scale(.94) translateY(8px);opacity:0}to{transform:scale(1) translateY(0);opacity:1}}
  .modal .mi{width:48px;height:48px;border-radius:50%;background:#fee2e2;color:#dc2626;
    display:flex;align-items:center;justify-content:center;margin-bottom:16px}
  .modal h3{margin:0 0 8px;font-size:18px;font-weight:600}
  .modal p{margin:0;color:var(--sub);font-size:13px;line-height:1.7;word-break:break-all}
  .modal .acts{display:flex;gap:10px;justify-content:flex-end;margin-top:24px}
  .modal .acts button{min-width:88px;padding:9px 18px}
  .danger-solid{background:var(--err);color:#fff}
  .danger-solid:hover{background:#b91c1c}
</style>
</head>
<body>
<header>
  <h1>📚 知识库管理 · 企业微信问答机器人</h1>
  <p>上传 MD 文档或整个 Java 项目，机器人即可基于内容回答问题 · 数据随服务部署，Docker 挂载卷后持久化</p>
</header>
<div class="wrap">
  <div id="msg" class="msg"></div>

  <div class="card" style="margin-bottom:16px">
    <div class="stat" id="stats">
      <div class="item"><div class="num" id="s-chunks">-</div><div class="lbl">向量切片</div></div>
      <div class="item"><div class="num" id="s-files">-</div><div class="lbl">已上传文件</div></div>
      <div class="item"><div class="num" id="s-backend">-</div><div class="lbl">向量库后端</div></div>
    </div>
    <div class="kv" id="config" style="margin-top:12px"></div>
  </div>

  <div class="grid">
    <!-- 上传文件 -->
    <div class="card span2">
      <h2>① 上传文档 / 代码文件</h2>
      <p class="desc">支持 .md .txt .java .py .go .js .ts .json .yaml .xml .sql 等文本，可多选或拖拽</p>
      <div class="drop" id="drop">
        <div style="font-size:28px">⬆️</div>
        <div>点击选择文件，或拖拽到这里 · <b>自动切片入库</b></div>
        <div style="font-size:12px;margin-top:4px">单个文件上限 50MB</div>
      </div>
      <input type="file" id="files" multiple>
      <div id="upload-result" style="margin-top:12px"></div>
    </div>

    <!-- 上传项目压缩包 -->
    <div class="card">
      <h2>② 上传 Java 项目（zip）</h2>
      <p class="desc">把整个项目打成 zip 上传，自动识别源码并建立索引</p>
      <input type="file" id="zipfile" accept=".zip">
      <div class="row" style="margin-top:10px">
        <button class="fix" onclick="uploadZip()">📦 上传并索引项目</button>
      </div>
      <div class="hint">适合：虚拟机/远程部署时，把本地 Java 项目打包上传到服务器</div>
    </div>

    <!-- 按路径索引 -->
    <div class="card">
      <h2>③ 按服务器路径索引</h2>
      <p class="desc">服务所在机器上的项目目录路径（Docker 场景填容器内路径）</p>
      <label>项目目录绝对路径</label>
      <input type="text" id="proj-path" placeholder="/app/projects/my-java-app 或 D:\work\my-app">
      <label>来源名称（可选，用于区分/清除）</label>
      <input type="text" id="proj-name" placeholder="留空则用目录名">
      <div class="row" style="margin-top:12px">
        <button class="fix" onclick="indexPath()">🔍 索引此项目</button>
      </div>
      <div class="hint">本地运行时可直接读你本机的 Java 项目；Docker 需用 -v 把目录挂载进容器</div>
    </div>

    <!-- Git 源码仓库 -->
    <div class="card span2">
      <h2>④ Git 源码仓库（克隆 + 索引）</h2>
      <p class="desc">填写 Git 地址和分支，自动克隆到项目目录并切片入库；后续可一键同步最新提交</p>
      <div class="row">
        <input type="text" id="repo-url" placeholder="ssh://git@host:port/group/repo.git 或 https://...">
        <input type="text" id="repo-branch" placeholder="分支，如 feature/9.0" style="max-width:160px">
        <input type="text" id="repo-version" placeholder="版本标签，如 9版本/8版本（可选）" style="max-width:180px">
        <input type="text" id="repo-name" placeholder="来源名（可选）" style="max-width:140px">
        <button class="fix" onclick="addRepo()">➕ 添加仓库</button>
      </div>
      <div class="hint">服务器需安装 git，并配置好对应仓库的 SSH key（ssh:// 地址）。分支需与仓库实际分支一致。</div>
      <table style="margin-top:12px">
        <thead><tr><th>仓库 / 分支</th><th>最新提交</th><th>文件/切片</th><th>索引时间</th><th>操作</th></tr></thead>
        <tbody id="repo-list"><tr><td colspan="5" style="color:#9ca3af">加载中…</td></tr></tbody>
      </table>
    </div>

    <!-- 文件管理 -->
    <div class="card span2">
      <div class="row" style="margin-bottom:8px">
        <h2 style="flex:1;margin:0">⑤ 已索引文件</h2>
        <button class="sm ghost fix" onclick="reindex()">♻️ 重建全部索引</button>
        <button class="sm ghost fix" onclick="refreshFiles()">🔄 刷新</button>
      </div>
      <table>
        <thead><tr><th>文件名</th><th>语言</th><th>大小</th><th>操作</th></tr></thead>
        <tbody id="file-list"><tr><td colspan="4" style="color:#9ca3af">加载中…</td></tr></tbody>
      </table>
    </div>

    <!-- 检索测试 -->
    <div class="card span2">
      <h2>⑥ 检索测试</h2>
      <p class="desc">验证知识库能否检索到相关内容（不调用 LLM，仅看召回）</p>
      <div class="row">
        <input type="text" id="q" placeholder="输入问题，例如：登录接口的逻辑在哪？" onkeydown="if(event.key==='Enter')doSearch()">
        <button class="fix" onclick="doSearch()">检索</button>
      </div>
      <div id="search-result" style="margin-top:12px"></div>
    </div>
  </div>

  <div class="card" style="margin-top:16px">
    <h2>运行日志</h2>
    <div id="log">就绪。所有操作会记录在这里。\n</div>
  </div>
</div>

<!-- 自定义确认弹窗 -->
<div class="modal-mask" id="confirm-mask">
  <div class="modal" role="dialog" aria-modal="true">
    <div class="mi">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2m3 0v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 4v8m4-8v8m4-8v8"/></svg>
    </div>
    <h3 id="confirm-title">确认删除</h3>
    <p id="confirm-text"></p>
    <div class="acts">
      <button class="ghost" id="confirm-cancel">取消</button>
      <button class="danger-solid" id="confirm-ok">确定删除</button>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
function log(s){ const l=$('log'); l.textContent += new Date().toLocaleTimeString()+' '+s+'\n'; l.scrollTop=l.scrollHeight; }
function msg(text, ok){ const m=$('msg'); m.textContent=text; m.className='msg show '+(ok?'ok':'err'); setTimeout(()=>m.className='msg',5000); }
async function api(url, opts){
  const r = await fetch(url, opts);
  let data; try{ data = await r.json(); }catch(e){ data={error:'响应解析失败'}; }
  if(!r.ok) throw new Error(data.detail||data.error||('HTTP '+r.status));
  return data;
}

// 自定义确认弹窗：替代原生 confirm，返回 Promise<boolean>
let _confirmResolve=null;
function askConfirm(text, title, okLabel){
  $('confirm-title').textContent=title||'确认操作';
  $('confirm-text').textContent=text||'';
  $('confirm-ok').textContent=okLabel||'确定删除';
  $('confirm-mask').classList.add('show');
  return new Promise(resolve=>{ _confirmResolve=resolve; });
}
function closeConfirm(result){
  $('confirm-mask').classList.remove('show');
  if(_confirmResolve){ const r=_confirmResolve; _confirmResolve=null; r(!!result); }
}
$('confirm-cancel').onclick=()=>closeConfirm(false);
$('confirm-ok').onclick=()=>closeConfirm(true);
$('confirm-mask').onclick=e=>{ if(e.target===$('confirm-mask')) closeConfirm(false); };
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && $('confirm-mask').classList.contains('show')) closeConfirm(false);
  if(e.key==='Enter' && $('confirm-mask').classList.contains('show')) closeConfirm(true);
});

async function refreshStats(){
  try{
    const cfg = await api('/kb/api/config');
    $('s-chunks').textContent = cfg.chunks_in_store;
    $('s-backend').textContent = cfg.backend_label;
    const files = await api('/kb/api/files');
    $('s-files').textContent = files.total;
    $('config').innerHTML = '后端：<b>'+cfg.backend+'</b> ｜ 索引字段：<b>'+cfg.redis_index+'</b> ｜ 上传目录：<b>'+cfg.upload_dir+'</b> ｜ 项目目录：<b>'+cfg.project_dir+'</b>'+
      (cfg.backend==='redis'?' ｜ Redis：<b>'+cfg.redis_url+'</b>':'');
    refreshFiles();
  }catch(e){ log('加载统计失败：'+e.message); }
}

async function refreshFiles(){
  try{
    const data = await api('/kb/api/files');
    const tb = $('file-list');
    if(!data.files.length){ tb.innerHTML='<tr><td colspan="4" style="color:#9ca3af">暂无文件，先上传吧</td></tr>'; return; }
    tb.innerHTML = data.files.map(f=>
      '<tr><td>'+escapeHtml(f.name)+'</td><td><span class="tag g">'+escapeHtml(f.language||'text')+'</span></td>'+
      '<td>'+fmtSize(f.size)+'</td><td><button class="sm danger" onclick="delFile(\''+encodeURIComponent(f.name)+'\',this)">删除</button></td></tr>'
    ).join('');
  }catch(e){ log('加载文件失败：'+e.message); }
}

// Git 仓库
async function refreshRepos(){
  try{
    const data=await api('/kb/api/repos');
    const tb=$('repo-list');
    if(!data.repos.length){ tb.innerHTML='<tr><td colspan="5" style="color:#9ca3af">暂无仓库，先添加一个吧</td></tr>'; return; }
    tb.innerHTML=data.repos.map(r=>
      '<tr><td>'+escapeHtml(r.name)+(r.version?' <span class="tag">'+escapeHtml(r.version)+'</span>':'')+(r.exists?'':' <span style="color:#dc2626">(目录缺失)</span>')+
      '<div style="font-size:11px;color:#6b7280">'+escapeHtml(r.branch||'-')+'</div></td>'+
      '<td>'+escapeHtml(r.head||'-')+'</td><td>'+escapeHtml(String(r.files||0))+' / '+escapeHtml(String(r.chunks||0))+'</td>'+
      '<td style="font-size:12px">'+escapeHtml(r.indexed_at||'-')+'</td>'+
      '<td><button class="sm ghost" onclick="syncRepo(\''+escapeHtml(r.name)+'\')">同步</button> '+
      '<button class="sm danger" onclick="delRepo(\''+escapeHtml(r.name)+'\')">删除</button></td></tr>'
    ).join('');
  }catch(e){ log('加载仓库失败：'+e.message); }
}

async function addRepo(){
  const url=$('repo-url').value.trim(), branch=$('repo-branch').value.trim(), name=$('repo-name').value.trim(), version=$('repo-version').value.trim();
  if(!url){ msg('请填写 Git 仓库地址',false); return; }
  if(!branch){ msg('请填写分支名',false); return; }
  msg('正在克隆并索引 '+url+'（'+branch+'），大仓库可能需要几分钟…',true);
  log('添加仓库：'+url+' 分支 '+branch);
  try{
    const data=await api('/kb/api/repos',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({url,branch,name,version})});
    msg('仓库 '+data.name+' '+data.action+' 完成：'+data.files+' 文件 / '+data.chunks+' 切片',true);
    log('仓库索引完成：'+JSON.stringify(data));
    $('repo-url').value=''; $('repo-branch').value=''; $('repo-name').value=''; $('repo-version').value='';
    refreshStats(); refreshRepos();
  }catch(e){ msg('添加仓库失败：'+e.message,false); log('添加仓库失败：'+e.message); }
}

async function syncRepo(name){
  msg('正在同步 '+name+'…',true);
  try{
    const data=await api('/kb/api/repos/'+encodeURIComponent(name)+'/sync',{method:'POST',
      headers:{'Content-Type':'application/json'},body:'{}'});
    msg(name+' 已同步到 '+data.head+'：'+data.files+' 文件 / '+data.chunks+' 切片',true);
    log('同步仓库完成：'+JSON.stringify(data));
    refreshStats(); refreshRepos();
  }catch(e){ msg('同步失败：'+e.message,false); log('同步失败：'+e.message); }
}

async function delRepo(name){
  if(!await askConfirm('确认删除仓库「'+name+'」及其全部索引切片？此操作不可恢复。','删除仓库')) return;
  try{
    const data=await api('/kb/api/repos/'+encodeURIComponent(name),{method:'DELETE'});
    msg('已删除 '+name+'，移除 '+data.deleted_chunks+' 个切片',true);
    log('删除仓库：'+name);
    refreshStats(); refreshRepos();
  }catch(e){ msg('删除失败：'+e.message,false); }
}

function fmtSize(n){ n=+n||0; return n>1048576?(n/1048576).toFixed(1)+'MB':n>1024?(n/1024).toFixed(1)+'KB':n+'B'; }
function escapeHtml(s){ return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

// 上传文件
const drop=$('drop'), fi=$('files');
drop.onclick=()=>fi.click();
drop.ondragover=e=>{e.preventDefault();drop.classList.add('drag')};
drop.ondragleave=()=>drop.classList.remove('drag');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('drag');uploadFiles(e.dataTransfer.files)};
fi.onchange=()=>uploadFiles(fi.files);
async function uploadFiles(fileList){
  if(!fileList||!fileList.length) return;
  const fd=new FormData();
  for(const f of fileList) fd.append('files', f, f.name);
  log('上传 '+fileList.length+' 个文件…');
  try{
    const data=await api('/kb/api/upload',{method:'POST',body:fd});
    const ok=data.results.filter(r=>r.ok).length;
    msg('成功索引 '+ok+' 个文件，新增 '+data.total_chunks+' 个切片',true);
    log('上传完成：'+JSON.stringify(data.results));
    $('upload-result').innerHTML = data.results.map(r=>
      '<div style="font-size:12px;color:'+(r.ok?'#166534':'#991b1b')+'">'+
      (r.ok?'✓':'✗')+' '+escapeHtml(r.name)+(r.ok?' · '+r.chunks+' 切片 · '+r.language:' · '+escapeHtml(r.error||'失败'))+'</div>').join('');
    refreshStats();
  }catch(e){ msg('上传失败：'+e.message,false); log('上传失败：'+e.message); }
}

async function uploadZip(){
  const f=$('zipfile').files[0];
  if(!f){ msg('请先选择 zip 文件',false); return; }
  const fd=new FormData(); fd.append('file',f,f.name);
  log('上传并索引项目包 '+f.name+'…');
  try{
    const data=await api('/kb/api/upload-zip',{method:'POST',body:fd});
    msg('项目索引完成：'+data.files+' 个文件 / '+data.chunks+' 切片',true);
    log('项目索引完成：'+JSON.stringify(data));
    refreshStats();
  }catch(e){ msg('项目索引失败：'+e.message,false); log('项目索引失败：'+e.message); }
}

async function indexPath(){
  const path=$('proj-path').value.trim();
  if(!path){ msg('请填写项目目录路径',false); return; }
  log('索引服务器路径：'+path);
  try{
    const data=await api('/kb/api/index-path',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({path, source:$('proj-name').value.trim()})});
    msg('索引完成：'+data.files+' 个文件 / '+data.chunks+' 切片',true);
    log('路径索引完成：'+JSON.stringify(data));
    refreshStats();
  }catch(e){ msg('索引失败：'+e.message,false); log('索引失败：'+e.message); }
}

async function delFile(encodedName, btn){
  const name=decodeURIComponent(encodedName);
  if(!await askConfirm('确认删除「'+name+'」及其所有索引切片？此操作不可恢复。','删除文件')) return;
  // 大库删除需扫描向量库（数秒），先给出可见进度，避免误以为「没反应」
  msg('正在删除「'+name+'」及其索引切片，请稍候…',true);
  if(btn){ btn.disabled=true; btn.textContent='删除中…'; }
  try{
    const data=await api('/kb/api/files/'+encodedName,{method:'DELETE'});
    msg('已删除「'+name+'」，移除 '+data.deleted_chunks+' 个切片',true);
    log('删除文件：'+name+'，移除 '+data.deleted_chunks+' 个切片');
    refreshStats();
  }catch(e){ msg('删除失败：'+e.message,false); log('删除失败：'+e.message); }
  finally{ if(btn){ btn.disabled=false; btn.textContent='删除'; } }
}

async function reindex(){
  if(!await askConfirm('将清空向量库并从上传目录重建，原有索引会被清除，确认继续？','重建全部索引','确认重建')) return;
  log('重建全部索引…');
  try{
    const data=await api('/kb/api/reindex',{method:'POST'});
    msg('重建完成：'+data.files+' 个文件 / '+data.chunks+' 切片',true);
    log('重建完成：'+JSON.stringify(data));
    refreshStats();
  }catch(e){ msg('重建失败：'+e.message,false); }
}

async function doSearch(){
  const q=$('q').value.trim();
  if(!q){ msg('请输入问题',false); return; }
  $('search-result').innerHTML='检索中…';
  try{
    const data=await api('/kb/api/search',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q})});
    if(!data.hits.length){ $('search-result').innerHTML='<div style="color:#92400e">未检索到相关内容，请先上传对应文档/项目。</div>'; return; }
    $('search-result').innerHTML=data.hits.map(h=>
      '<div class="hit"><div class="meta">'+escapeHtml(h.source)+(h.language?' ['+escapeHtml(h.language)+']':'')+
      ' · 相关度 '+h.score+'</div><pre>'+escapeHtml(h.text)+'</pre></div>').join('');
  }catch(e){ $('search-result').innerHTML='检索失败：'+escapeHtml(e.message); }
}

refreshStats(); refreshRepos();
</script>
</body>
</html>"""
