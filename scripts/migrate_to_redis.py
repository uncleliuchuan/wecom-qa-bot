"""把本地 SQLite 向量库（含 FTS）迁移到 Redis 后端。

用途：从 local 后端切换到 Redis 后端时，把已索引好的切片（含两个 Git 仓库、
配置速查表）整体迁过去，避免在虚拟机上重新索引 33 万切片耗时长。

前置条件：
    pip install redis            # 本机需先装 redis-py
    Redis Stack / Redis 8+ 已启动（含 RediSearch 模块）

用法（在宿主机执行，向量从 SQLite 读出后写入 Redis）：
    # 默认：从 ./data/kb.sqlite3 读到 redis://localhost:6379/0
    python scripts/migrate_to_redis.py

    # 指定 Redis 地址（部署到虚拟机后，Redis 在容器内或宿主机）
    python scripts/migrate_to_redis.py --redis-url redis://127.0.0.1:6379/0

    # 只迁某个来源（可多次）：例如只迁速查表 + 全量配置文档
    python scripts/migrate_to_redis.py --source dumper-配置速查-KV对照表.md \
                                       --source dumper-8.2.1-全量配置说明.md

    # 迁移前先清空 Redis 索引里的旧数据
    python scripts/migrate_to_redis.py --clear

说明：
    - 向量算法与 local 完全一致，迁移后检索语义不变
    - 分批 pipeline 写入，默认每批 1000 条
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vectorstore import RedisVectorStore, VECTOR_DIM  # noqa: E402


def migrate(sqlite_path: str, redis_url: str, index: str, prefix: str,
            sources: list[str] | None, clear: bool, batch: int) -> None:
    if not Path(sqlite_path).exists():
        print(f"SQLite 库不存在：{sqlite_path}")
        return

    store = RedisVectorStore(redis_url, index=index, dim=VECTOR_DIM, prefix=prefix)
    if clear:
        store.clear()
        print("已清空 Redis 中的旧向量数据")

    conn = sqlite3.connect(sqlite_path)
    where = ""
    params: list = []
    if sources:
        marks = ",".join("?" for _ in sources)
        where = f"WHERE json_extract(metadata_json, '$.source') IN ({marks})"
        params = list(sources)

    total = conn.execute(f"SELECT COUNT(*) FROM vectors {where}", params).fetchone()[0]
    print(f"待迁移切片：{total} 条（来源过滤：{sources or '全部'}）")

    cur = conn.execute(
        f"SELECT doc_id, text, vector_json, metadata_json FROM vectors {where}", params)
    buf: list[tuple] = []
    done = 0
    t0 = time.time()
    print("开始迁移（复用 SQLite 中已算好的向量，无需重新切片）…", flush=True)
    for doc_id, text, vector_json, metadata_json in cur:
        vec = json.loads(vector_json)
        buf.append((doc_id, text, vec, json.loads(metadata_json or "{}")))
        if len(buf) >= batch:
            store.write_precomputed(buf)
            done += len(buf)
            buf = []
            print(f"  已迁移 {done}/{total}", flush=True)
    if buf:
        store.write_precomputed(buf)
        done += len(buf)

    conn.close()
    print(f"迁移完成：{done} 条，耗时 {time.time()-t0:.1f}s，Redis 库内 {store.count()} 条")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default="./data/kb.sqlite3")
    ap.add_argument("--redis-url", default="redis://localhost:6379/0")
    ap.add_argument("--index", default="wecom_kb_idx")
    ap.add_argument("--prefix", default="kb:")
    ap.add_argument("--source", action="append", default=None)
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--batch", type=int, default=1000)
    args = ap.parse_args()
    migrate(args.sqlite, args.redis_url, args.index, args.prefix,
            args.source, args.clear, args.batch)


if __name__ == "__main__":
    main()
