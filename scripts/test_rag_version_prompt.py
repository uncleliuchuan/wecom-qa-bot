"""回归测试：版本标注 + 别名扩展 + prompt 去掉参考来源/序号标注。

不依赖真实 Redis：用假的 store 直接喂 hits 给 build_context。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import build_context, expand_query, QUERY_SYNONYMS

ok = True

def check(name, cond, detail=""):
    global ok
    if cond:
        print(f"PASS  {name} {detail}")
    else:
        ok = False
        print(f"FAIL  {name} {detail}")


class FakeStore:
    """返回带版本标签的假 hits。"""
    def __init__(self, hits):
        self._hits = hits

    def search(self, query, top_k=4):
        return self._hits


def hit(text, source, version=""):
    meta = {"source": source}
    if version:
        meta["version"] = version
    return {"doc_id": source + "#0", "text": text, "score": 0.8, "metadata": meta}


# 1) 别名扩展：varchar字段长度扩展 -> extend 配置键
exp = expand_query("达梦-达梦 场景下 varchar字段长度扩展 的参数配置")
check("别名-varchar长度扩展", "type.conversion.string.extend.field.length.rate" in exp, exp)

# 2) 版本标注：来源显示 [8版本] / [9版本]，且 prompt 要求区分版本
hits = [
    hit("dm.varchar.length.in.char 说明", "dumper-rdbms-8/src/a.properties", "8版本"),
    hit("type.conversion.string.extend.field.length.rate 说明", "iastream-parent-9/src/b.properties", "9版本"),
]
ctx = build_context("varchar字段长度扩展", top_k=2, store=FakeStore(hits))
check("版本标注-8版本", "8版本" in ctx["context"])
check("版本标注-9版本", "9版本" in ctx["context"])
check("prompt-要求区分版本", "版本区分" in ctx["context"])
check("prompt-禁止未检索到", "禁止说" in ctx["context"] and "未检索到" in ctx["context"])

# 3) prompt 不含 [序号] 标注指令 / 参考来源
check("prompt-无序号标注", "[序号]" not in ctx["context"])
check("prompt-无参考来源词", "参考来源" not in ctx["context"])

# 4) 无版本标签时不报错
hits2 = [hit("some text", "速查表.md")]
ctx2 = build_context("x", top_k=1, store=FakeStore(hits2))
check("无版本标签正常", ctx2["sources"][0] == "速查表.md")

if ok:
    print("\nALL OK")
else:
    sys.exit(1)
