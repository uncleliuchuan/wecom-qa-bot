"""RedisVectorStore.search 结果解析的回归测试（不需要真实 Redis）。

覆盖历史上踩过的坑：FT.SEARCH 在不同 redis-py / RESP / DIALECT 下
返回 flat list / dict / Document 列表三种形态，旧代码只认 flat list，
遇到 dict 时 res[1] 抛 KeyError: 1，直接拖垮机器人问答。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vectorstore import RedisVectorStore  # noqa: E402


def make_store() -> RedisVectorStore:
    s = object.__new__(RedisVectorStore)  # 绕过 __init__，不连 Redis
    s.prefix = "kb:"
    s.dim = 512
    s.index = "wecom_kb_idx"
    return s


class Doc:
    def __init__(self, doc_id, text, metadata_json, dist):
        self.id = doc_id
        self.text = text
        self.metadata_json = metadata_json
        self.dist = dist


def check(name, res, expected_n, expected_id=None, expected_meta=None):
    out = make_store()._parse_search_result(res, 6)
    assert len(out) == expected_n, f"{name}: 期望 {expected_n} 条，实际 {len(out)}: {out}"
    if expected_id is not None:
        assert out[0]["doc_id"] == expected_id, f"{name}: doc_id={out[0]['doc_id']}"
    if expected_meta is not None:
        assert out[0]["metadata"] == expected_meta, f"{name}: metadata={out[0]['metadata']}"
    print(f"PASS  {name}: n={len(out)} first={out[0] if out else None}")


# 1) 旧格式：RESP2 flat list（bytes）—— 修复前唯一支持的形态
check("flat-list-bytes", [
    2,
    b"kb:d1", [b"text", b"hello", b"metadata_json", b'{"source":"a.md"}', b"dist", b"0.2"],
    b"kb:d2", [b"text", b"world", b"metadata_json", b"{}", b"dist", b"0.5"],
], 2, "d1", {"source": "a.md"})

# 2) 本次事故形态：dict {'total':n, 'results':[Document, ...]}
check("dict-results-document", {
    "total": 2,
    "results": [
        Doc(b"kb:d1", b"hello", b'{"source":"b.md"}', 0.3),
        Doc(b"kb:d2", "world", "{}", 0.6),
    ],
}, 2, "d1", {"source": "b.md"})

# 3) dict 里是普通 dict（高层 search 返回）
check("dict-results-dict", {
    "total": 1,
    "results": [{"id": b"kb:d1", "text": b"x", "metadata_json": b"{}", "dist": b"0.4"}],
}, 1, "d1", {})

# 4) dict 直接是 {doc_id: fields} 映射
check("dict-key-fields", {
    b"kb:d1": {b"text": b"y", b"metadata_json": b'{"source":"c.md"}', b"dist": b"0.1"},
}, 1, "d1", {"source": "c.md"})

# 5) list of dict
check("list-of-dict", [
    {"id": "kb:d1", "text": "z", "metadata_json": "{}", "dist": 0.5},
], 1, "d1", {})

# 6) 线上真实格式：redis-py 8.2.1 + RESP3
#    字段在 extra_attributes 里，id 在 b'id'，顶层 b'results' 是 dict 列表
check("resp3-dict-real", {
    b"attributes": [], b"format": b"STRING",
    b"total_results": 2, b"warning": [],
    b"results": [
        {b"id": b"kb:d1", b"values": [],
         b"extra_attributes": {b"text": b"hello", b"metadata_json": b'{"source":"real.md"}', b"dist": b"0.15"}},
        {b"id": b"kb:d2", b"values": [],
         b"extra_attributes": {b"text": b"world", b"metadata_json": b"{}", b"dist": b"0.42"}},
    ],
}, 2, "d1", {"source": "real.md"})

# 7) 空结果 / 畸形数据：不能抛异常
check("empty-list", [], 0)
check("empty-total-only", [0], 0)
check("empty-dict", {}, 0)
check("resp3-empty-dict", {
    b"attributes": [], b"format": b"STRING",
    b"results": [], b"total_results": 0, b"warning": [],
}, 0)
check("malformed-fields", [1, b"kb:d1", b"not-a-field-list"], 1, "d1")

# 8) count() 兼容 FT.INFO 的 dict 返回
s = make_store()
s._client = type("C", (), {"execute_command": lambda self, *a: {
    b"num_docs": 613, b"index_name": b"wecom_kb_idx"}})()
assert s.count() == 613, f"count() 解析失败: {s.count()}"
print("PASS  count()-dict")

print("ALL OK")
