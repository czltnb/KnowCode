"""把消息和工具调用画成终端文本。全部是纯函数：输入数据和宽度，输出 ANSI 字符串，便于测试。"""

from __future__ import annotations

import io
import json
import os

from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.padding import Padding
from rich.text import Text

from knowcode.tools.shell import clean
from knowcode.tui.theme import Theme

COLLAPSED = 8
COLORS = "truecolor" if os.environ.get("COLORTERM") in ("truecolor", "24bit") else "256"


def to_ansi(item: RenderableType, width: int) -> str:
    buffer = io.StringIO()
    console = Console(file=buffer, width=max(20, width), force_terminal=True, color_system=COLORS, highlight=False)
    console.print(item)
    return buffer.getvalue()


def user_block(text: str, theme: Theme, label: str = "") -> RenderableType:
    body = Text(clean(text), style=theme.text)
    if label:
        body = Text(f"{label}\n", style=f"bold {theme.accent}").append_text(body)
    return Padding(body, (1, 1), style=f"on {theme.user_bg}", expand=True)


def assistant_block(message: dict, theme: Theme, show_thinking: bool = True) -> RenderableType | None:
    parts: list[RenderableType] = []
    for block in message["blocks"]:
        if block["type"] == "text" and block["text"].strip():
            parts.append(Padding(Markdown(clean(block["text"]).strip(), code_theme=theme.code_theme), (1, 1, 0, 1)))
        elif block["type"] == "thinking" and block["text"].strip():
            text = clean(block["text"]).strip() if show_thinking else "Thinking..."
            parts.append(Padding(Text(text, style=f"italic {theme.muted}"), (1, 1, 0, 1)))
    if message["stop"] == "aborted":
        parts.append(Padding(Text("Operation aborted", style=theme.error), (1, 1, 0, 1)))
    elif message["stop"] in ("error", "refusal"):
        parts.append(Padding(Text(clean("Error: " + message.get("error", "unknown error")), style=theme.error), (1, 1, 0, 1)))
    elif message["stop"] == "length":
        parts.append(Padding(Text("Stopped: output limit reached", style=theme.warning), (1, 1, 0, 1)))
    return Group(*parts) if parts else None


def tool_title(name: str, args: object, theme: Theme) -> Text:
    title = Text(overflow="fold")
    if not isinstance(args, dict):
        args = {}
    if name == "bash":
        return title.append(f"$ {clean(str(args.get('command', '')))}", style=f"bold {theme.text}")
    title.append(name, style=f"bold {theme.text}")
    main = next((k for k in ("path", "pattern", "query", "question", "fact") if k in args), None)
    if main:
        title.append(f" {clean(str(args[main]))}", style=theme.accent)
    if name == "read" and ("offset" in args or "limit" in args):
        start = args.get("offset", 1)
        title.append(f":{start}" + (f"-{start + args['limit'] - 1}" if "limit" in args else ""), style=theme.warning)
    rest = {k: v for k, v in args.items() if k not in (main, "content", "edits", "evidence", "offset", "limit")}
    if rest:
        shown = json.dumps(rest, ensure_ascii=False)
        title.append(" " + clean(shown if len(shown) < 160 else shown[:159] + "…"), style=theme.dim)
    return title


def diff_text(diff: str, theme: Theme) -> Text:
    out = Text()
    for line in clean(diff).split("\n"):
        style = {"+": theme.success, "-": theme.error, "@": theme.accent}.get(line[:1], theme.muted)
        out.append(line + "\n", style=style)
    out.rstrip()
    return out


def tool_block(name: str, args: object, result: dict | None, theme: Theme, expanded: bool = False, partial: str = "") -> RenderableType:
    background = theme.pending_bg if result is None else theme.error_bg if result["is_error"] else theme.success_bg
    parts: list[RenderableType] = [tool_title(name, args, theme)]
    diff = (result or {}).get("details", {}).get("diff")
    if diff and not result["is_error"]:
        body = diff_text(diff, theme)
    else:
        body = Text(clean(result["content"] if result else partial).strip("\n"), style=theme.muted)
    lines = body.split("\n", allow_blank=True)
    limit = len(lines) if expanded else 30 if diff else COLLAPSED
    if body.plain:
        parts.append(Text())
        if len(lines) > limit:
            # 命令看结尾，其余看开头
            shown = lines[-limit:] if name == "bash" or result is None else lines[:limit]
            parts += shown
            parts.append(Text(f"... ({len(lines) - limit} more lines, /expand to see all)", style=theme.dim))
        else:
            parts += lines
    return Padding(Group(*parts), (1, 1), style=f"on {background}", expand=True)


def approval_preview(name: str, args: dict, theme: Theme, limit: int = 24) -> Text:
    """确认前让用户看到将要写入的内容，而不只是一个文件名。"""
    if name == "edit":
        lines: list[str] = []
        for item in args["edits"]:
            lines += ["-" + line for line in item["old"].splitlines()] + ["+" + line for line in item["new"].splitlines()]
    elif name == "write":
        lines = ["+" + line for line in args["content"].splitlines()]
    else:
        return Text()
    hidden = len(lines) - limit
    out = diff_text("\n".join(lines[:limit]), theme)
    if hidden > 0:
        out.append(f"\n... ({hidden} more lines)", style=theme.warning)
    return out


def notice(text: str, theme: Theme, kind: str = "muted") -> RenderableType:
    return Padding(Text(clean(text), style=getattr(theme, kind)), (1, 1, 0, 1))


def format_tokens(count: float) -> str:
    if count < 1000:
        return str(int(count))
    if count < 10_000:
        return f"{count / 1000:.1f}k"
    if count < 1_000_000:
        return f"{round(count / 1000)}k"
    return f"{count / 1_000_000:.1f}M"
