"""grep / find / ls：纯 Python 实现，不依赖 ripgrep；在 git 仓库里遵守 .gitignore。"""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import subprocess
import time
from pathlib import Path

from knowcode.permissions import is_sensitive
from knowcode.tools.base import Tool, ToolContext, ToolError, ToolOutput, params, truncate_head

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".tox", "dist", "build", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
MAX_FILE = 2 * 1024 * 1024
LINE_LIMIT = 500


def list_files(root: Path) -> list[Path]:
    """列出 root 下的文件；敏感文件（.env、私钥等）不出现在搜索范围里。"""
    if root.is_file():
        return [root]
    files: list[Path] | None = None
    try:
        done = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root, capture_output=True, timeout=20, check=False,
        )  # fmt: skip
        if done.returncode == 0:
            files = [root / os.fsdecode(name) for name in set(done.stdout.split(b"\0")) if name]
    except (OSError, subprocess.TimeoutExpired):
        pass
    if files is None:
        files = []
        for folder, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            files += [Path(folder) / n for n in names]
    # 符号链接可能指向目录外，搜索时跳过
    return sorted(f for f in files if f.is_file() and not f.is_symlink() and not is_sensitive(f))


def match_glob(relative: str, pattern: str) -> bool:
    if "/" not in pattern:
        return fnmatch.fnmatchcase(relative.rsplit("/", 1)[-1], pattern)
    # PurePath.full_match 支持 **，但 3.13 才有，这里自己翻译
    regex = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            regex, i = regex + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            regex, i = regex + ".*", i + 2
        elif pattern[i] == "*":
            regex, i = regex + "[^/]*", i + 1
        elif pattern[i] == "?":
            regex, i = regex + "[^/]", i + 1
        else:
            regex, i = regex + re.escape(pattern[i]), i + 1
    return re.fullmatch(regex, relative) is not None


def read_source(path: Path) -> str | None:
    """读取可搜索的文本；二进制和过大的文件返回 None。"""
    try:
        if path.stat().st_size > MAX_FILE:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    return None if b"\0" in data[:8192] else data.decode("utf-8", "replace")


def _root(args: dict, ctx: ToolContext) -> Path:
    root = ctx.resolve(args.get("path", "."))
    if not root.exists():
        raise ToolError(f"Path not found: {args['path']}")
    return root


def _grep_sync(args: dict, root: Path, ctx: ToolContext) -> tuple[list[str], bool]:
    try:
        flags = re.IGNORECASE if args.get("ignore_case") else 0
        regex = re.compile(re.escape(args["pattern"]) if args.get("literal") else args["pattern"], flags)
    except re.error as error:
        raise ToolError(f"Invalid regular expression: {error}") from None
    limit, context = args.get("limit", 100), args.get("context", 0)
    base = root if root.is_dir() else root.parent
    out: list[str] = []
    found, deadline = 0, time.monotonic() + 30
    for path in list_files(root):
        if time.monotonic() > deadline:
            out.append("[Stopped after 30s; narrow the path or glob]")
            return out, True
        if args.get("glob") and not match_glob(path.relative_to(base).as_posix(), args["glob"]):
            continue
        text = read_source(path)
        if text is None:
            continue
        lines, shown_to = text.splitlines(), 0
        for i, line in enumerate(lines):
            if not regex.search(line):
                continue
            for j in range(max(shown_to, i - context), min(len(lines), i + context + 1)):
                body = lines[j] if len(lines[j]) <= LINE_LIMIT else lines[j][:LINE_LIMIT] + " …"
                out.append(f"{ctx.display(path)}:{j + 1}{':' if j == i or regex.search(lines[j]) else '-'} {body}")
                shown_to = j + 1
            found += 1
            if found >= limit:
                return out, True
    return out, False


async def _grep(args: dict, ctx: ToolContext) -> ToolOutput:
    lines, more = await asyncio.to_thread(_grep_sync, args, _root(args, ctx), ctx)
    if not lines:
        return ToolOutput("No matches")
    cut = truncate_head("\n".join(lines))
    note = "\n\n[More matches exist; narrow the search or raise limit]" if more or cut.truncated else ""
    return ToolOutput(cut.text + note, {"matches": len(lines)})


async def _find(args: dict, ctx: ToolContext) -> ToolOutput:
    root, limit = _root(args, ctx), args.get("limit", 500)
    files = await asyncio.to_thread(list_files, root)
    base = root if root.is_dir() else root.parent
    hits = [ctx.display(f) for f in files if match_glob(f.relative_to(base).as_posix(), args["pattern"])]
    if not hits:
        return ToolOutput("No files found")
    note = f"\n\n[Showing {limit} of {len(hits)}]" if len(hits) > limit else ""
    return ToolOutput("\n".join(hits[:limit]) + note, {"files": len(hits)})


async def _ls(args: dict, ctx: ToolContext) -> ToolOutput:
    root, limit = _root(args, ctx), 500
    if not root.is_dir():
        raise ToolError(f"{args['path']} is not a directory")
    try:
        entries = sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError as error:
        raise ToolError(f"Cannot list {args.get('path', '.')}: {error.strerror}") from None
    names = [p.name + ("/" if p.is_dir() else "") for p in entries]
    note = f"\n\n[Showing {limit} of {len(names)}]" if len(names) > limit else ""
    return ToolOutput(("\n".join(names[:limit]) or "(empty)") + note, {"entries": len(names)})


_PATH = {"type": "string", "description": "File or folder to search (default: working directory)"}
grep = Tool(
    "grep",
    "Search file contents with a Python regular expression. Respects .gitignore and skips secrets files.",
    params(
        ["pattern"],
        pattern={"type": "string"},
        path=_PATH,
        glob={"type": "string", "description": "Only files matching this glob, e.g. *.py or src/**/*.ts"},
        ignore_case={"type": "boolean"},
        literal={"type": "boolean", "description": "Treat pattern as plain text"},
        context={"type": "integer", "minimum": 0},
        limit={"type": "integer", "minimum": 1, "description": "Maximum matches (default 100)"},
    ),
    _grep,
)
find = Tool(
    "find",
    "Find files by glob, e.g. *.py or src/**/test_*.py. Respects .gitignore.",
    params(["pattern"], pattern={"type": "string"}, path=_PATH, limit={"type": "integer", "minimum": 1}),
    _find,
)
ls = Tool("ls", "List one folder. Folders end with /.", params([], path={"type": "string"}), _ls)
