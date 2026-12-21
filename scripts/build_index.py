"""构建知识库索引：把 md 文档或整个源码项目切片写入向量库。

用法：
    # 索引默认目录 docs/ 与 knowledge/ 下所有 md
    python scripts/build_index.py

    # 索引一个 md 文档目录
    python scripts/build_index.py D:/workflow/我的项目文档

    # 索引一个 Java/其他源码项目（自动识别 .java/.py/.go 等）
    python scripts/build_index.py --project D:/workflow/my-java-app

    # 清空全部后重建某个项目
    python scripts/build_index.py --clear --project D:/workflow/my-java-app
"""

from __future__ import annotations

import sys
from pathlib import Path

# 允许从项目根目录导入 src
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import index_code_project, index_directory  # noqa: E402
from src.vectorstore import get_vector_store  # noqa: E402


def main() -> None:
    args = sys.argv[1:]
    clear = "--clear" in args
    project_mode = "--project" in args
    args = [a for a in args if a not in ("--clear", "--project")]
    directory = args[0] if args else None

    store = get_vector_store()
    if clear:
        store.clear()
        print("已清空现有索引")

    if project_mode:
        if not directory:
            print("请提供项目目录：python scripts/build_index.py --project <目录>")
            return
        stat = index_code_project(store, directory)
        print(f"源码项目索引完成：{directory}")
        print(f"  文件 {stat['files']} 个，切片 {stat['chunks']} 块，"
              f"跳过 {stat['skipped']} 个")
        print(f"  语言分布：{stat['languages']}")
        print(f"  库内总计 {stat['total_in_store']} 块")
        return

    targets: list[str] = []
    if directory:
        targets.append(directory)
    else:
        root = Path(__file__).resolve().parents[1]
        for name in ("docs", "knowledge", "knowledge_base", "kb"):
            p = root / name
            if p.is_dir():
                targets.append(str(p))

    if not targets:
        print("未找到可索引目录。请传入一个包含 md 文件的目录路径，"
              "或在项目根创建 docs/ 目录后重试。")
        return

    for target in targets:
        stat = index_directory(store, target)
        print(f"索引完成：{target}")
        print(f"  文件 {stat['files']} 个，切片 {stat['chunks']} 块，"
              f"库内总计 {stat['total_in_store']} 块")


if __name__ == "__main__":
    main()
