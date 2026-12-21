"""从 all.properties 生成速查表第五章「完整配置项速查字典」。

用法：
    python scripts/gen_config_dict.py <all.properties路径> <输出md片段路径>

每条格式：
    ### <key> — <中文短标题>
    常见问法：<中文关键词>、<key>
    key：<key>
    value：<默认值>（类型：<type>，范围：<min>~<max>）
    说明：<中文说明>

按官方 key 前缀分组，中英文问法都写进「常见问法」，保证中文描述和直接报 key 都能命中。
"""

from __future__ import annotations

import json
import re
import sys
from collections import OrderedDict


# 分组规则：按 key 前缀归类，顺序即输出顺序
GROUPS = [
    ("Oracle 数据库", lambda k: k.startswith("oracle.")),
    ("OceanBase 数据库", lambda k: k.startswith("oceanbase")),
    ("DB2 数据库", lambda k: k.startswith("db2.")),
    ("达梦(DM) 数据库", lambda k: k.startswith("dm.")),
    ("SQLServer 数据库", lambda k: k.startswith("sqlserver.")),
    ("GoldenDB / TDSQL / TBase 分布式", lambda k: k.startswith(("goldendb.", "tdsql.", "tbase."))),
    ("MySQL / MariaDB", lambda k: k.startswith("mysql.") or k.startswith("hotdb.")),
    ("Doris / StarRocks / SelectDB", lambda k: "stream.load" in k or "cache.model" in k
     or k.startswith(("handler.db.", "handler.doris", "handler.starrocks", "iacsvwriter.",
                      "handler.full.stream", "handler.file.load", "handler.query.table.struct",
                      "handler.table.data.replication", "handler.to.target.date",
                      "handler.ignore.nopk.table", "handler.to.target.number", "handler.create.additional",
                      "handler.many.to.one", "handler.doris2to3", "enable.ruizhong"))),
    ("Hudi / Flink", lambda k: "hudi" in k),
    ("XTP 数据库", lambda k: k.startswith("xtp.")),
    ("DataHub", lambda k: k.startswith("datahub.")),
    ("类型映射 / 字符集 / 数据转换", lambda k: k.startswith(
        ("type.conversion", "type.map", "data.type", "dbtype.number", "varchar.",
         "string.replace", "string.trim", "content.value.replace", "handler.column.type",
         "handler.number", "handler.char.to", "handler.convert", "handler.allow.encoding",
         "handler.charset", "handler.null", "handler.enable.null")) or "charset" in k
     or "collate" in k or "reference.type" in k or "type.to.type" in k),
    ("增量解析 / 追踪(track)", lambda k: ".track." in k or k.startswith("replicator.")),
    ("全量导出 / 装载(dump/load)", lambda k: ".dump." in k or ".load." in k or ".export." in k
     or ".import." in k or k.startswith(("dump.", "loader.", "queue.", "handler.full.stage",
                                         "handler.batch", "handler.loader", "handler.single.table",
                                         "handler.accumulate", "handler.listen", "handler.max.queue",
                                         "handler.min.queue", "handler.data.message"))),
    ("建表 / DDL / 约束", lambda k: "create.table" in k or "ddl" in k or ".index." in k
     or "primary.key" in k or "foreign.key" in k or "schema" in k or "sequence" in k
     or "tablespace" in k or k.startswith(("drop.cascade", "sync.enable", "sync.add"))),
    ("冲突处理 / 数据策略", lambda k: "conflict" in k or "insert." in k or "update." in k
     or "delete." in k or "existing.table" in k or "handler.load" in k or "handler.ignore" in k
     or "handler.skip" in k or "handler.delay" in k),
    ("连接 / 线程池 / 超时", lambda k: "connection" in k or "pool" in k or "timeout" in k
     or "url.options" in k or "socket" in k or "time.zone" in k or k.startswith(("db.", "source.db", "target.db"))),
    ("日志 / 调试", lambda k: k.startswith("log.") or "print" in k or "debug" in k),
    ("其他通用配置", lambda k: True),
]


def short_title(desc: str, key: str) -> str:
    """从中文说明提炼短标题（取第一个分句，去噪）。"""
    if not desc:
        return key
    # 取第一个句号/分号/逗号前的部分，最多 24 字
    first = re.split(r"[。；;，,（(]", desc)[0].strip()
    if len(first) > 24:
        first = first[:24] + "…"
    return first or key


def question_terms(desc: str, key: str) -> str:
    """构造常见问法：中文关键词 + key 本身。"""
    terms = []
    if desc:
        # 去掉常见句首套话，提取关键词
        cleaned = re.sub(r"^(针对|生效|配置|设置|指定|是否|程序|默认|该参数|生效范围|源端|目标端|备端)+", "", desc)
        first = re.split(r"[。；;，,（(]", cleaned)[0].strip()
        if first:
            terms.append(first[:30])
    # 中文说明里可能自带的关键英文配置名
    for m in re.findall(r"[a-z][a-z0-9]{3,}(\.[a-z0-9]+)+", desc):
        if m not in terms:
            terms.append(m)
            break
    terms.append(key)
    # 去重保序
    seen = set()
    out = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return "、".join(out)


def fmt_value(d: dict) -> str:
    t = d.get("type") or ""
    default = d.get("default")
    if default is None or default == "":
        v = "（未指定默认值）"
    else:
        v = f"`{default}`"
    extra = []
    if t:
        extra.append(f"类型：{t}")
    mn, mx = d.get("min_val"), d.get("max_val")
    if mn not in (None, "") and mx not in (None, ""):
        extra.append(f"范围：{mn}~{mx}")
    if extra:
        v += "（" + "，".join(extra) + "）"
    return v


def group_of(key: str) -> str:
    for name, pred in GROUPS:
        if pred(key):
            return name
    return "其他通用配置"


def main() -> None:
    src, out = sys.argv[1], sys.argv[2]
    data = json.load(open(src, encoding="utf-8"))
    by_group: dict[str, list] = OrderedDict()
    for d in data:
        key = d.get("name", "")
        if not key:
            continue
        by_group.setdefault(group_of(key), []).append(d)

    lines = [
        "## 五、完整配置项速查字典（官方 566 条）",
        "",
        "本章按官方配置清单整理，覆盖 Oracle / OceanBase / DB2 / DM / SQLServer / 分布式库 / 类型映射 / 增量 / 全量 / 建表 / 冲突 / 连接 / 日志等全部配置项。",
        "每条含中文问法、key、默认值与取值范围。提问时说中文描述或直接报 key 都能命中。",
        "",
    ]
    total = 0
    for group, items in by_group.items():
        lines += [f"### 【{group}】", ""]
        for d in items:
            key = d["name"]
            desc = (d.get("i18n") or {}).get("chinese") or ""
            title = short_title(desc, key)
            lines.append(f"#### {key} — {title}")
            lines.append(f"常见问法：{question_terms(desc, key)}")
            lines.append(f"key：`{key}`")
            lines.append(f"value：{fmt_value(d)}")
            if desc:
                lines.append(f"说明：{desc}")
            lines.append("")
            total += 1
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"生成 {total} 条配置项，{len(by_group)} 个分组 -> {out}")


if __name__ == "__main__":
    main()
