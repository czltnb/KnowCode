"""评测知识账本的过期识别，以及 codemap 的输出规模。不需要模型和 API key。

    python benchmarks/knowledge_staleness.py

做法：把旧版本里的每个函数记成一条知识，再把代码换成新版本，看账本的判断是否正确。
真值来自「文件 + 限定名」对应的函数源码是否逐行相同（忽略行尾空白），与账本按内容查找的做法相互独立。
"""

from __future__ import annotations

import ast
import asyncio
import subprocess
import tempfile
import time
from pathlib import Path

from knowcode.compaction import estimate_text
from knowcode.knowledge import MAX_SPAN, Evidence, Fact, Knowledge, fingerprint
from knowcode.tools import core_tools
from knowcode.tools.base import ToolContext
from knowcode.tools.search import list_files

CASES = [
    ("pallets/flask", "2.0.0", "3.0.0"),
    ("pallets/click", "8.0.0", "8.1.7"),
    ("encode/httpx", "0.23.0", "0.27.0"),
]
Functions = dict[tuple[str, str], tuple[int, int, list[str]]]


def clone(repo: str, tag: str, target: Path) -> Path:
    url = f"https://github.com/{repo}.git"
    command = ["git", "-c", "advice.detachedHead=false", "clone", "-q", "--depth", "1", "-b", tag, url, str(target)]
    subprocess.run(command, check=True, stderr=subprocess.DEVNULL)
    return target


def functions(root: Path) -> Functions:
    """(文件, 限定名) -> (起始行, 结束行, 源码)。同名重复定义（如 overload）无法对应，剔除。"""
    found: Functions = {}
    repeated = set()

    def walk(node: ast.AST, name: str, prefix: str, lines: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            if not isinstance(child, ast.ClassDef):
                key, start, end = (name, prefix + child.name), child.lineno, child.end_lineno or child.lineno
                if key in found:
                    repeated.add(key)
                if end - start < MAX_SPAN:
                    found[key] = (start, end, [line.rstrip() for line in lines[start - 1 : end]])
            walk(child, name, f"{prefix}{child.name}.", lines)

    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root).as_posix()
        if not any(part in name for part in ("test", "docs/", "example")):
            text = path.read_text("utf-8")
            walk(ast.parse(text), name, "", text.splitlines())
    return {key: value for key, value in found.items() if key not in repeated}


def staleness(old: Path, new: Path) -> dict[str, int]:
    """账本建立在 old 上，核对时面对的是 new。"""
    before, after = functions(old), functions(new)
    store = Knowledge(new)
    store._save([
        Fact(str(i), name, [Evidence(path, start, end, fingerprint(lines))], 0.0)
        for i, ((path, name), (start, end, lines)) in enumerate(before.items())
    ])  # fmt: skip
    begin = time.perf_counter()
    facts = store.load()
    result = dict.fromkeys(("facts", "changed", "caught", "unchanged", "kept", "moved", "wrong_line"), 0)
    result["ms"] = round((time.perf_counter() - begin) * 1000)
    result["facts"] = len(facts)
    for fact, (key, (start, _, lines)) in zip(facts, before.items(), strict=True):
        current = after.get(key)
        if current is None or current[2] != lines:
            result["changed"] += 1
            result["caught"] += fact.status == "stale"
            continue
        result["unchanged"] += 1
        result["moved"] += current[0] != start
        if fact.status != "stale":
            result["kept"] += 1
            result["wrong_line"] += fact.evidence[0].start != current[0]
    return result


async def codemap_size(root: Path) -> str:
    tool = next(t for t in core_tools() if t.name == "codemap")
    output = (await tool.run({}, ToolContext(root))).content
    sources = [p for p in list_files(root) if p.suffix == ".py"]
    total = sum(estimate_text(p.read_text("utf-8", "replace")) for p in sources)
    shown = sum("  (referenced " in line for line in output.splitlines())
    return f"{len(sources)} files, ~{total:,} tokens of source; codemap ~{estimate_text(output):,} tokens, top {shown} files"


def main() -> None:
    totals: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as folder:
        for repo, old_tag, new_tag in CASES:
            base = Path(folder).resolve() / repo.replace("/", "-")
            old, new = clone(repo, old_tag, base / "old"), clone(repo, new_tag, base / "new")
            print(f"{repo} {old_tag} -> {new_tag}")
            print("  codemap:", asyncio.run(codemap_size(new)))
            result = staleness(old, new)
            print("  ledger: ", result)
            for key, value in result.items():
                totals[key] = totals.get(key, 0) + value
    print(f"\nTotal: {totals}")
    print(f"Changed code flagged stale: {totals['caught']}/{totals['changed']} = {totals['caught'] / totals['changed']:.1%}")
    print(f"Unchanged facts kept:       {totals['kept']}/{totals['unchanged']} = {totals['kept'] / totals['unchanged']:.1%}")


if __name__ == "__main__":
    main()
