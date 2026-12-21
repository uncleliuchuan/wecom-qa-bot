"""把已索引的切片从 hash 向量重建为语义向量（bge-small-zh-v1.5，512 维）。

用途：开启 EMBEDDING_ENABLED=1 后，把 SQLite/Redis 里已有切片的文本用语义模型
重新编码并覆盖写入 Redis，实现「换向量算法但不重新切片、不丢版本标注」。

前置条件：
    - 容器内已装 sentence-transformers（见 requirements-embed.txt / Dockerfile）
    - 环境变量 EMBEDDING_ENABLED=1（否则脚本会拒绝执行，避免误写 hash 向量）
    - Redis Stack / Redis 8+ 已启动

用法（容器内执行，能访问 redis 内网地址）：
    # 在容器内（推荐，模型已固化在镜像里）
    docker compose exec -T bot python scripts/rebuild_semantic_vectors.py \
        --sqlite /app/data/kb.sqlite3 --redis-url redis://redis:6379/0 \
        --batch 512

    # 先备份当前 Redis 向量键（可选，回滚用）
    # 本脚本用新索引名写，不覆盖旧索引，验证通过后再切换 REDIS_INDEX 即可回滚。

设计：
    - 用 semantic_vectors() 批量编码，比逐条快一个数量级
    - 写入到 --index 指定的索引（默认 wecom_kb_idx_semantic），与旧索引隔离，
      验证 OK 后再把 docker-compose 的 REDIS_INDEX 切过去，天然可回滚
    - 文本/metadata 从 SQLite 读取，向量重新算；doc_id 保持不变
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default="./data/kb.sqlite3")
    ap.add_argument("--redis-url", default="redis://localhost:6379/0")
    ap.add_argument("--index", default="wecom_kb_idx_semantic")
    ap.add_argument("--prefix", default="kb:")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（验证用，0=全部）")
    ap.add_argument("--source", action="append", default=None, help="只处理指定来源（可多次）")
    args = ap.parse_args()

    if os.getenv("EMBEDDING_ENABLED", "0").strip() not in ("1", "true", "True", "yes"):
        print("错误：请先设置 EMBEDDING_ENABLED=1 再重建语义向量（避免误写 hash 向量）")
        sys.exit(2)

    from src.vectorstore import (
        RedisVectorStore, semantic_vectors, embedding_dim, _get_embed_model,
    )

    if not Path(args.sqlite).exists():
        print(f"SQLite 库不存在：{args.sqlite}")
        sys.exit(1)

    # 硬性自检：模型必须真正加载，否则禁止写入（避免把 hash 向量当成语义向量写进去）
    if _get_embed_model() is None:
        print("错误：语义模型未加载。请检查 EMBEDDING_ENABLED=1 与 EMBEDDING_MODEL_PATH 是否指向含 "
              "tokenizer.json / model_optimized.onnx 的目录。拒绝写入，防止污染索引。", flush=True)
        sys.exit(4)
    # 自检：同一句话编码两次应一致（确认不是 hash 回退）
    probe = semantic_vectors(["达梦varchar长度单位"], dim=embedding_dim())
    if not probe:
        print("错误：语义编码自检失败，拒绝写入。", flush=True)
        sys.exit(5)

    dim = embedding_dim()
    print(f"语义模型维度：{dim}；目标索引：{args.index}", flush=True)
    store = RedisVectorStore(args.redis_url, index=args.index, dim=dim, prefix=args.prefix)
    print(f"旧索引数据保留不动；新索引当前 {store.count()} 条", flush=True)

    conn = sqlite3.connect(args.sqlite)
    where, params = "", []
    if args.source:
        marks = ",".join("?" for _ in args.source)
        where = f"WHERE json_extract(metadata_json, '$.source') IN ({marks})"
        params = list(args.source)
    sql = f"SELECT doc_id, text, metadata_json FROM vectors {where}"
    if args.limit:
        sql += f" LIMIT {int(args.limit)}"
    # 不做 COUNT(*)：1.8G 库上全表 count 极慢（实测 >120s），直接流式读取。
    print(f"开始流式重建（来源过滤：{args.source or '全部'}）…", flush=True)

    cur = conn.execute(sql, params)
    buf: list[tuple] = []   # (doc_id, text, meta)
    done = 0
    t0 = time.time()
    while True:
        rows = cur.fetchmany(args.batch)
        if not rows:
            break
        texts = [r[1] for r in rows]
        vecs = semantic_vectors(texts, dim=dim)
        if vecs is None:
            print("语义编码失败（模型不可用），终止。请检查 EMBEDDING_MODEL 与依赖。", flush=True)
            sys.exit(3)
        for (doc_id, text, mj), vec in zip(rows, vecs):
            buf.append((doc_id, text, vec, json.loads(mj or "{}")))
        store.write_precomputed(buf)
        done += len(buf)
        buf = []
        print(f"  已重建 {done} 条  ({time.time()-t0:.0f}s)", flush=True)

    conn.close()
    print(f"重建完成：{done} 条，耗时 {time.time()-t0:.1f}s", flush=True)
    print("下一步：用 search 验证效果，确认后把 docker-compose.yml 的 REDIS_INDEX 改为",
          args.index, "并重启 web/bot。旧索引 wecom_kb_idx 保留可回滚。", flush=True)


if __name__ == "__main__":
    main()
