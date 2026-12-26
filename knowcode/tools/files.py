"""read / write / edit。"""

from __future__ import annotations

import difflib
from pathlib import Path

from knowcode.tools.base import (
    MAX_BYTES,
    Tool,
    ToolContext,
    ToolError,
    ToolOutput,
    file_lock,
    params,
    truncate_head,
)

BOM = "\ufeff"


def _read_text(path: Path, shown: str) -> str:
    if not path.exists():
        raise ToolError(f"File not found: {shown}")
    if path.is_dir():
        raise ToolError(f"{shown} is a directory; use ls")
    if not path.is_file():
        raise ToolError(f"{shown} is not a regular file")
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{shown} is not UTF-8 text") from None
    except OSError as error:
        raise ToolError(f"Cannot read {shown}: {error.strerror}") from None


async def _read(args: dict, ctx: ToolContext) -> ToolOutput:
    path = ctx.resolve(args["path"])
    text = _read_text(path, args["path"]).removeprefix(BOM).replace("\r\n", "\n")
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    start = args.get("offset", 1)
    if start > max(1, len(lines)):
        raise ToolError(f"offset {start} is past the end of the file ({len(lines)} lines)")
    end = len(lines) if "limit" not in args else min(len(lines), start - 1 + args["limit"])
    cut = truncate_head("\n".join(lines[start - 1 : end]))
    if not cut.shown_lines and end >= start:
        raise ToolError(f"Line {start} alone is larger than {MAX_BYTES // 1024}KB; inspect it with bash (e.g. cut -c)")
    last = start + cut.shown_lines - 1
    note = f"\n\n[Lines {start}-{last} of {len(lines)}. Continue with offset={last + 1}]" if last < len(lines) else ""
    return ToolOutput(cut.text + note, {"path": ctx.display(path), "start": start, "end": last})


def make_diff(before: str, after: str, name: str) -> str:
    lines = difflib.unified_diff(before.splitlines(), after.splitlines(), name, name, lineterm="", n=2)
    return "\n".join(list(lines)[2:])


async def _write(args: dict, ctx: ToolContext) -> ToolOutput:
    path = ctx.resolve(args["path"])
    async with file_lock(path):
        if path.is_dir():
            raise ToolError(f"{args['path']} is a directory")
        before = ""
        if path.exists():
            try:
                before = path.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                raise ToolError(f"{args['path']} is a binary file; refusing to overwrite it") from None
        ctx.before_write(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(args["content"].encode("utf-8"))
        except OSError as error:
            raise ToolError(f"Cannot write {args['path']}: {error.strerror}") from None
    name = ctx.display(path)
    return ToolOutput(
        f"Wrote {len(args['content'].encode('utf-8'))} bytes to {name}",
        {"path": name, "diff": make_diff(before, args["content"], name)},
    )


def apply_edits(text: str, edits: list[dict], shown: str) -> str:
    """每个 old 都与原文匹配（不是与前一次编辑后的结果匹配），必须唯一且互不重叠。"""
    if not edits:
        raise ToolError("edits is empty")
    spans: list[tuple[int, int, str, int]] = []
    for i, item in enumerate(edits):
        old, new = item["old"].replace("\r\n", "\n"), item["new"].replace("\r\n", "\n")
        if not old:
            raise ToolError(f"edits[{i}]: old text is empty; use write to create a file")
        at = text.find(old)
        if at < 0:
            raise ToolError(f"edits[{i}]: old text not found in {shown}. It must match exactly, including whitespace.")
        if text.find(old, at + 1) >= 0:
            raise ToolError(f"edits[{i}]: old text matches more than once in {shown}. Add surrounding lines to make it unique.")
        spans.append((at, at + len(old), new, i))
    spans.sort()
    for left, right in zip(spans, spans[1:], strict=False):
        if left[1] > right[0]:
            raise ToolError(f"edits[{left[3]}] and edits[{right[3]}] overlap; merge them")
    for start, end, new, _ in reversed(spans):
        text = text[:start] + new + text[end:]
    return text


async def _edit(args: dict, ctx: ToolContext) -> ToolOutput:
    path = ctx.resolve(args["path"])
    async with file_lock(path):
        original = _read_text(path, args["path"])
        bom = BOM if original.startswith(BOM) else ""
        crlf = "\r\n" in original
        if crlf and "\n" in original.replace("\r\n", ""):
            raise ToolError(f"{args['path']} mixes CRLF and LF line endings; normalise it first")
        text = original.removeprefix(BOM).replace("\r\n", "\n")
        updated = apply_edits(text, args["edits"], args["path"])
        if updated == text:
            raise ToolError("The edits change nothing")
        ctx.before_write(path)
        try:
            path.write_bytes((bom + (updated.replace("\n", "\r\n") if crlf else updated)).encode("utf-8"))
        except OSError as error:
            raise ToolError(f"Cannot write {args['path']}: {error.strerror}") from None
    name = ctx.display(path)
    diff = make_diff(text, updated, name)
    return ToolOutput(f"Edited {name} ({len(args['edits'])} change(s))\n\n{diff}", {"path": name, "diff": diff})


read = Tool(
    "read",
    "Read a UTF-8 text file. Output stops at 2000 lines or 50KB; use offset and limit to continue.",
    params(
        ["path"],
        path={"type": "string", "description": "File path, relative to the working directory or absolute"},
        offset={"type": "integer", "minimum": 1, "description": "First line to read (1-based)"},
        limit={"type": "integer", "minimum": 1, "description": "Number of lines to read"},
    ),
    _read,
)
write = Tool(
    "write",
    "Create a file or replace its whole content. Parent folders are created. Prefer edit for changes to existing files.",
    params(["path", "content"], path={"type": "string"}, content={"type": "string"}),
    _write,
    risk="write",
)
edit = Tool(
    "edit",
    "Replace exact text in one file. Put every change to the file in one call. Each old text is matched against the "
    "original file, must appear exactly once, and must not overlap another edit.",
    params(
        ["path", "edits"],
        path={"type": "string"},
        edits={
            "type": "array",
            "items": params(["old", "new"], old={"type": "string"}, new={"type": "string"}),
        },
    ),
    _edit,
    risk="write",
)
