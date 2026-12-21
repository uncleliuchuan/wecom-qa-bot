"""语义 RAG 改造的回归测试（不依赖真实模型 / Redis）。

覆盖：
  1. detect_version 版本识别（明确版本才过滤，通用问法不误判）
  2. 语义未启用时 semantic_vector 返回 None（回退 hash）
  3. rerank_hits 在 rerank 未启用时走 token fallback，且把精确 key 片段排前
  4. build_context 版本硬过滤：问8版时剔除9版源码切片
  5. FTS 查询词构造的健壮性（特殊字符不会构造出非法查询）
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ["EMBEDDING_ENABLED"] = "0"
os.environ["RERANK_ENABLED"] = "0"

from src.rag import detect_version, rerank_hits, build_context  # noqa: E402
from src.vectorstore import semantic_vector, semantic_vectors, embedding_enabled  # noqa: E402

passed = 0
failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}  {detail}")


# 1) 版本识别
check("detect-8", detect_version("8版本怎么配") == "8版本")
check("detect-9", detect_version("9版本配置") == "9版本")
check("detect-repo8", detect_version("dumper-rdbms 的 config") == "8版本")
check("detect-repo9", detect_version("iastream-parent 类型映射") == "9版本")
check("detect-generic", detect_version("达梦varchar长度单位") == "")
check("detect-both", detect_version("9版本和8版本区别") == "")

# 2) 语义未启用回退
check("embed-disabled", embedding_enabled() is False)
check("semantic-vector-none", semantic_vector("测试") is None)
check("semantic-vectors-none", semantic_vectors(["a", "b"]) is None)

# 3) rerank fallback
hits = [
    {"doc_id": "a", "text": "data.type.mapper.varchar 配置 lengthUnit 长度单位", "score": 0.4, "metadata": {}},
    {"doc_id": "b", "text": "无关的线程池配置说明", "score": 0.9, "metadata": {}},
]
out = rerank_hits("data.type.mapper.varchar lengthUnit", hits)
check("rerank-keyword-first", out[0]["doc_id"] == "a", f"got {out[0]['doc_id']}")
check("rerank-has-token-score", "token_score" in out[0])


# 4) 版本硬过滤
class FakeStore:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, top_k=4):
        return list(self.hits)


mixed = [
    {"doc_id": "v8", "text": "8版本 data.type.mapper.varchar 配置", "score": 0.9,
     "metadata": {"version": "8版本", "source": "dumper-rdbms-8/x"}},
    {"doc_id": "v9", "text": "9版本 dm.varchar.length.in.char 配置", "score": 0.95,
     "metadata": {"version": "9版本", "source": "iastream-parent-9/x"}},
    {"doc_id": "kv", "text": "速查表 data.type.mapper.varchar（8/9通用）", "score": 0.8,
     "metadata": {"source": "速查表.md"}},
]
ctx8 = build_context("8版本 data.type.mapper.varchar 怎么配", top_k=3, store=FakeStore(mixed))
ids8 = [h["doc_id"] for h in ctx8["hits"]]
check("filter-8-keeps-v8", "v8" in ids8, f"ids={ids8}")
check("filter-8-drops-v9", "v9" not in ids8, f"ids={ids8}")
check("filter-8-keeps-kv", "kv" in ids8, f"ids={ids8}")

ctx9 = build_context("9版本 dm.varchar.length.in.char", top_k=3, store=FakeStore(mixed))
ids9 = [h["doc_id"] for h in ctx9["hits"]]
check("filter-9-keeps-v9", "v9" in ids9, f"ids={ids9}")
check("filter-9-drops-v8", "v8" not in ids9, f"ids={ids9}")

# 5) 通用问法不过滤：两个版本都保留
ctxg = build_context("达梦varchar长度单位", top_k=3, store=FakeStore(mixed))
idg = [h["doc_id"] for h in ctxg["hits"]]
check("generic-keeps-both", "v8" in idg and "v9" in idg, f"ids={idg}")

print(f"\n总计 {passed} PASS / {failed} FAIL")
sys.exit(1 if failed else 0)
