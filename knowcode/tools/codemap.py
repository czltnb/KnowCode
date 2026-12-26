"""codemap：代码地图。

列出每个文件定义了哪些符号，并按「被多少个其他文件引用」排序，让模型先看枢纽文件，
而不是一上来就把整个仓库读一遍。Python 用 ast 解析，其他语言用正则粗略提取。
"""

from __future__ import annotations

import ast
import asyncio
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from knowcode.tools.base import Tool, ToolContext, ToolError, ToolOutput, params, truncate_head
from knowcode.tools.search import list_files, read_source

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_C_LIKE = [
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:async\s+)?(class|interface|enum|function|type)\s+(\w+)", re.M),
    re.compile(r"^\s*export\s+(const)\s+(\w+)", re.M),
]
PATTERNS: dict[str, list[re.Pattern[str]]] = {
    **dict.fromkeys((".ts", ".tsx", ".js", ".jsx", ".mjs"), _C_LIKE),
    ".go": [re.compile(r"^(func)\s+(?:\([^)]*\)\s*)?(\w+)", re.M), re.compile(r"^(type)\s+(\w+)", re.M)],
    ".rs": [re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait|type)\s+(\w+)", re.M)],
    ".java": [re.compile(r"^\s*(?:(?:public|protected|private|static|final|abstract)\s+)*(class|interface|enum|record)\s+(\w+)", re.M)],
}
SUFFIXES = {".py", *PATTERNS}
MAX_FILES = 3000


@dataclass
class FileMap:
    path: Path
    symbols: list[tuple[int, str, str]] = field(default_factory=list)  # (行号, 展示文本, 名字)
    words: set[str] = field(default_factory=set)
    score: int = 0


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    text = f"{prefix} {node.name}({ast.unparse(node.args)}){returns}"
    return text if len(text) <= 140 else text[:139] + "…"


def symbols_of(path: Path, text: str) -> list[tuple[int, str, str]]:
    if path.suffix != ".py":
        found = []
        for pattern in PATTERNS[path.suffix]:
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start(2)) + 1
                found.append((line, f"{match.group(1)} {match.group(2)}", match.group(2)))
        return sorted(found)
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return []
    found = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found.append((node.lineno, _signature(node), node.name))
        elif isinstance(node, ast.ClassDef):
            found.append((node.lineno, f"class {node.name}", node.name))
            found += [
                (n.lineno, "  " + _signature(n), n.name)
                for n in node.body
                if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and not n.name.startswith("_")
            ]
    return found


def build(root: Path) -> tuple[list[FileMap], bool]:
    paths = [p for p in list_files(root) if p.suffix in SUFFIXES]
    maps = []
    for path in paths[:MAX_FILES]:
        if (text := read_source(path)) is not None:
            maps.append(FileMap(path, symbols_of(path, text), set(_WORD.findall(text))))
    # 名字在多个文件里都有定义时（main、run……）无法判断引用的是谁，不计入排名
    defined = Counter(name for m in maps for name in {s[2] for s in m.symbols if not s[1].startswith("  ")})
    used = Counter(word for m in maps for word in m.words if defined[word] == 1)
    for m in maps:
        names = {s[2] for s in m.symbols if defined[s[2]] == 1 and not s[1].startswith("  ")}
        m.score = sum(used[name] - 1 for name in names)
    return sorted(maps, key=lambda m: (-m.score, str(m.path))), len(paths) > MAX_FILES


def render(maps: list[FileMap], ctx: ToolContext, query: str = "") -> list[str]:
    query, out = query.lower(), []
    for m in maps:
        name = ctx.display(m.path)
        symbols = m.symbols
        if query and query not in name.lower():
            symbols = [s for s in symbols if query in s[2].lower()]
        if not symbols:
            continue
        out.append(f"{name}  (referenced {m.score}x)")
        out += [f"  {line}: {text}" for line, text, _ in symbols]
    return out


async def _codemap(args: dict, ctx: ToolContext) -> ToolOutput:
    root = ctx.resolve(args.get("path", "."))
    if not root.exists():
        raise ToolError(f"Path not found: {args['path']}")
    maps, capped = await asyncio.to_thread(build, root)
    lines = render(maps, ctx, args.get("query", ""))
    if not lines:
        return ToolOutput("No symbols found (supported: " + " ".join(sorted(SUFFIXES)) + ")")
    cut = truncate_head("\n".join(lines), args.get("limit", 300))
    note = "\n\n[Truncated; pass query or a narrower path]" if cut.truncated or capped else ""
    return ToolOutput(cut.text + note, {"files": len(maps)})


codemap = Tool(
    "codemap",
    "Outline the code: files with their classes and functions, most-referenced files first. Use it to get oriented in an "
    "unfamiliar codebase before reading files. References are counted by name, so treat the ranking as a hint.",
    params(
        [],
        path={"type": "string"},
        query={"type": "string", "description": "Only symbols or files whose name contains this"},
        limit={"type": "integer", "minimum": 1, "description": "Maximum output lines (default 300)"},
    ),
    _codemap,
)
