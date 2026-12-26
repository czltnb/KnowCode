"""终端界面，布局与交互仿照 Pi。

已完成的内容直接打印到终端的滚动区（可以用终端自带的滚动、搜索、复制），只有底部的动态区域
由 prompt_toolkit 重绘：正在生成的内容、运行状态、输入框、补全列表、底栏。
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from prompt_toolkit.application import Application
from prompt_toolkit.application.run_in_terminal import in_terminal
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea
from rich.console import Group, RenderableType
from rich.padding import Padding
from rich.text import Text

from knowcode import __version__
from knowcode.abort import start_now
from knowcode.config import EFFORTS
from knowcode.messages import text_of
from knowcode.permissions import MODES, Decision
from knowcode.providers import ProviderError
from knowcode.providers.registry import MODELS
from knowcode.runtime import Agent, Busy
from knowcode.session import Session, list_sessions
from knowcode.tools import Tool
from knowcode.tools.search import list_files
from knowcode.tui import render
from knowcode.tui.theme import EFFORT_COLORS, THEMES

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
LOGO = "█▄▀\n█ █"


@dataclass
class LiveTool:
    name: str
    args: object
    result: dict | None = None
    partial: str = ""


@dataclass
class Selection:
    title: str
    items: list[tuple[str, object]]
    future: asyncio.Future
    index: int = 0
    query: str = ""

    def matches(self) -> list[tuple[str, object]]:
        words = self.query.lower().split()
        return [i for i in self.items if all(w in i[0].lower() for w in words)]


@dataclass
class Command:
    description: str
    run: Callable
    idle: bool = field(default=True)  # 运行期间不可用


def git_branch(cwd: Path) -> str:
    for folder in (cwd, *cwd.parents):
        try:
            head = (folder / ".git" / "HEAD").read_text().strip()
        except OSError:
            continue
        return head.removeprefix("ref: refs/heads/") if head.startswith("ref: ") else head[:8]
    return ""


def fit(text: str, width: int) -> str:
    """按显示宽度截断，中文占两列。"""
    if get_cwidth(text) <= width:
        return text
    out = ""
    for char in text:
        if get_cwidth(out + char) > width - 1:
            break
        out += char
    return out + "…"


class App:
    def __init__(self, agent: Agent, theme: str = "dark", **app_options: object) -> None:
        self.agent = agent
        self.theme = THEMES[theme]
        agent.approve = self.approve
        agent.listeners.append(self.on_event)
        self.live_blocks: list[dict] = []
        self.live_tools: dict[str, LiveTool] = {}
        self.pending_name = ""
        self.preview: RenderableType | None = None
        self.last_tools: list[LiveTool] = []
        self.status = ""
        self.started = 0.0
        self.selection: Selection | None = None
        self.completion_index = 0
        self.dismissed = ""  # 用户按 Esc 关闭补全时的输入内容
        self.branch = git_branch(agent.cwd)
        self.files: list[str] | None = None
        self.stats = agent.stats()
        self.last_ctrl_c = 0.0
        self._select_lock = asyncio.Lock()
        self._output: asyncio.Queue[RenderableType] = asyncio.Queue()
        self._tasks: set[asyncio.Task] = set()
        self.commands = self._commands()
        self.editor = TextArea(multiline=True, wrap_lines=True, history=InMemoryHistory(), height=self._editor_height)
        self.editor.buffer.on_text_changed += self._text_changed
        self.app: Application = Application(
            layout=self._layout(), key_bindings=self._keys(), full_screen=False, mouse_support=False,
            color_depth=ColorDepth.TRUE_COLOR if render.COLORS == "truecolor" else ColorDepth.DEPTH_8_BIT, **app_options,
        )  # fmt: skip
        self.app.ttimeoutlen = 0.05
        self.app.timeoutlen = 0.2  # Esc 是 Alt 组合键的前缀，默认要等 1 秒才生效

    # ---- 输出到滚动区 ----

    @property
    def width(self) -> int:
        return self.app.output.get_size().columns

    def print(self, item: RenderableType | None) -> None:
        if item is not None:
            self._output.put_nowait(item)

    def notify(self, text: str, kind: str = "muted") -> None:
        self.print(render.notice(text, self.theme, kind))

    async def _printer(self) -> None:
        """单一消费者保证输出顺序；一次取完队列里的全部内容，减少重绘闪烁。"""
        while True:
            items = [await self._output.get()]
            while not self._output.empty():
                items.append(self._output.get_nowait())
            text = "".join(render.to_ansi(i, self.width) for i in items)
            async with in_terminal():
                self.app.output.write_raw(text.replace("\n", "\r\n"))
                self.app.output.flush()
            for _ in items:
                self._output.task_done()

    # ---- 布局 ----

    def _layout(self) -> Layout:
        def window(content: Callable, **options: object) -> Window:
            return Window(FormattedTextControl(content), dont_extend_height=True, wrap_lines=False, **options)

        self.selector = Window(FormattedTextControl(self._selector_text, focusable=True, show_cursor=False), dont_extend_height=True)
        selecting = Condition(lambda: self.selection is not None)
        running = Condition(lambda: bool(self.status))
        return Layout(
            HSplit([
                ConditionalContainer(window(self._live_text), Condition(self._has_live)),
                ConditionalContainer(window(self._status_text), running),
                ConditionalContainer(window(self._queue_text), Condition(lambda: bool(self.agent.queued))),
                Window(height=1),
                window(self._border, height=1),
                ConditionalContainer(self.selector, selecting),
                ConditionalContainer(self.editor, ~selecting),
                window(self._border, height=1),
                ConditionalContainer(window(self._completion_text), Condition(lambda: bool(self._completions()))),
                window(self._footer, height=2),
            ]),
            focused_element=self.editor,
        )  # fmt: skip

    def _editor_height(self) -> int:
        width = max(10, self.width)
        rows = sum(max(1, -(-(get_cwidth(line) + 1) // width)) for line in self.editor.text.split("\n"))
        return min(rows, max(3, self.app.output.get_size().rows // 3))

    def _border(self) -> StyleAndTextTuples:
        color = self.theme.success if self.editor.text.startswith("!") else EFFORT_COLORS[self.agent.effort]
        return [(f"fg:{color}", "─" * self.width)]

    def _has_live(self) -> bool:
        return bool(self.live_blocks or self.live_tools or self.pending_name or self.preview)

    def _live_text(self) -> ANSI:
        parts: list[RenderableType] = []
        if block := render.assistant_block({"blocks": self.live_blocks, "stop": "end"}, self.theme):
            parts.append(block)
        for tool in self.live_tools.values():
            parts += [Text(), render.tool_block(tool.name, tool.args, tool.result, self.theme, partial=tool.partial)]
        if self.pending_name:
            parts += [Text(), render.tool_block(self.pending_name, {}, None, self.theme)]
        if self.preview:
            parts.append(Padding(self.preview, (1, 1, 0, 1)))
        lines = render.to_ansi(Group(*parts), self.width).rstrip("\n").split("\n")
        # 动态区超过屏幕高度时终端无法正确重绘，只显示末尾；完整内容稍后进入滚动区
        room = max(3, self.app.output.get_size().rows - self._editor_height() - (18 if self.selection else 9))
        return ANSI("\n".join(lines[-room:]))

    def _status_text(self) -> StyleAndTextTuples:
        frame = SPINNER[int(time.monotonic() * 10) % len(SPINNER)]
        seconds = int(time.monotonic() - self.started)
        return [("", "\n "), (f"fg:{self.theme.accent}", frame), (f"fg:{self.theme.muted}", f" {self.status} {seconds}s (esc to interrupt)")]

    def _queue_text(self) -> StyleAndTextTuples:
        lines = [fit(" Queued: " + " ".join(text.split()), self.width) for text in self.agent.queued[:5]]
        return [(f"fg:{self.theme.dim}", "\n".join(lines))]

    def _selector_text(self) -> StyleAndTextTuples:
        selection = self.selection
        if not selection:
            return []
        items = selection.matches()
        selection.index = max(0, min(selection.index, len(items) - 1))
        top = max(0, min(selection.index - 4, len(items) - 10))
        out: StyleAndTextTuples = [(f"bold fg:{self.theme.accent}", fit(" " + selection.title, self.width))]
        if selection.query:
            out.append((f"fg:{self.theme.warning}", f"  filter: {selection.query}"))
        for i, (label, _) in enumerate(items[top : top + 10], top):
            style = f"bold fg:{self.theme.accent}" if i == selection.index else f"fg:{self.theme.text}"
            out.append((style, "\n" + fit((" → " if i == selection.index else "   ") + label, self.width)))
        if not items:
            out.append((f"fg:{self.theme.dim}", "\n   No matches"))
        out.append((f"fg:{self.theme.dim}", f"\n   ({min(selection.index + 1, len(items))}/{len(items)}) ↑↓ move · enter select · esc cancel · type to filter"))
        return out

    def _footer(self) -> StyleAndTextTuples:
        agent, stats, dim = self.agent, self.stats, f"fg:{self.theme.dim}"
        home = str(Path.home())
        folder = str(agent.cwd)
        where = "~" + folder[len(home):] if folder == home or folder.startswith(home + "/") else folder  # fmt: skip
        where += f" ({self.branch})" if self.branch else ""
        where += f" • {agent.session.name}" if agent.session.name else ""
        tokens = render.format_tokens
        parts = [f"{mark}{tokens(stats[key])}" for mark, key in (("↑", "input"), ("↓", "output"), ("R", "cache_read"), ("W", "cache_write")) if stats[key]]
        if stats["cost"]:
            parts.append(f"${stats['cost']:.3f}")
        left = " ".join(parts)
        context = f"{stats['percent']:.1f}%/{tokens(stats['window'])}" + (" (auto)" if agent.config.auto_compact else "")
        style = self.theme.error if stats["percent"] > 90 else self.theme.warning if stats["percent"] > 70 else self.theme.dim
        mode_color = {"plan": self.theme.border, "auto": self.theme.warning}.get(agent.mode, self.theme.dim)
        right = agent.model.id + (f" • {agent.effort}" if agent.model.reasoning else "")
        used = get_cwidth(left + context + agent.mode) + (1 if left else 0) + 1
        right = fit(right, max(0, self.width - used - 2)) if self.width - used > 3 else ""
        gap = " " * max(1, self.width - used - get_cwidth(right))
        return [
            (dim, fit(where, self.width) + "\n"), (dim, left + (" " if left else "")), (f"fg:{style}", context),
            (f"fg:{mode_color}", " " + agent.mode), (dim, gap + right),
        ]  # fmt: skip

    # ---- 补全 ----

    def _text_changed(self, _buffer: object) -> None:
        self.completion_index = 0
        if self.dismissed and self.dismissed != self.editor.text:
            self.dismissed = ""

    def _completions(self) -> list[tuple[str, str]]:
        text = self.editor.document.text_before_cursor
        if self.selection or not text or self.editor.text == self.dismissed:
            return []
        if text.startswith("/") and not any(c.isspace() for c in text):
            names = {name: c.description for name, c in self.commands.items()}
            names |= {name: body.split("\n")[0] for name, body in self.agent.prompts.items()}
            names |= {f"skill:{s.name}": s.description for s in self.agent.skills}
            wanted = text[1:].lower()
            return sorted(((f"/{n}", d) for n, d in names.items() if wanted in n), key=lambda i: (not i[0].startswith(text), i[0]))
        word = text.split()[-1] if not text[-1].isspace() else ""
        if word.startswith("@"):
            if self.files is None:
                self.files = [str(p.relative_to(self.agent.cwd)) for p in list_files(self.agent.cwd)[:20_000]]
            wanted = word[1:].lower()
            hits = sorted((f for f in self.files if wanted in f.lower()), key=lambda f: (wanted not in f.rsplit("/", 1)[-1].lower(), len(f)))
            return [("@" + f, "") for f in hits[:50]]
        return []

    def _completion_text(self) -> StyleAndTextTuples:
        items = self._completions()
        index = min(self.completion_index, len(items) - 1)
        top = max(0, min(index - 2, len(items) - 6))
        out: StyleAndTextTuples = []
        for i, (name, description) in enumerate(items[top : top + 6], top):
            style = f"bold fg:{self.theme.accent}" if i == index else f"fg:{self.theme.muted}"
            line = f"{' → ' if i == index else '   '}{name:<22} {' '.join(description.split())}"
            out.append((style, ("\n" if out else "") + fit(line, self.width)))
        return out

    def _accept_completion(self) -> bool:
        items = self._completions()
        if not items:
            return False
        chosen = items[min(self.completion_index, len(items) - 1)][0]
        buffer = self.editor.buffer
        word = buffer.document.text_before_cursor.split()[-1]
        if word == chosen:
            return False
        buffer.delete_before_cursor(len(word))
        buffer.insert_text(chosen + " ")
        return True

    # ---- 按键 ----

    def _keys(self) -> KeyBindings:
        keys = KeyBindings()
        selecting = Condition(lambda: self.selection is not None)
        completing = Condition(lambda: bool(self._completions()))

        def move(step: int) -> Callable[[KeyPressEvent], None]:
            def handler(_event: KeyPressEvent) -> None:
                if self.selection:
                    self.selection.index = (self.selection.index + step) % max(1, len(self.selection.matches()))
                else:
                    self.completion_index = (self.completion_index + step) % len(self._completions())

            return handler

        keys.add("up", filter=selecting | completing, eager=True)(move(-1))
        keys.add("down", filter=selecting | completing, eager=True)(move(1))

        @keys.add("enter", filter=selecting, eager=True)
        def _(_event: KeyPressEvent) -> None:
            items = self.selection.matches()
            if items and not self.selection.future.done():
                self.selection.future.set_result(items[self.selection.index][1])

        @keys.add("escape", filter=selecting)
        @keys.add("c-c", filter=selecting, eager=True)
        def _(_event: KeyPressEvent) -> None:
            if not self.selection.future.done():
                self.selection.future.set_result(None)

        @keys.add("backspace", filter=selecting, eager=True)
        def _(_event: KeyPressEvent) -> None:
            self.selection.query = self.selection.query[:-1]

        @keys.add(Keys.Any, filter=selecting)
        def _(event: KeyPressEvent) -> None:
            if event.data.isprintable():
                self.selection.query += event.data
                self.selection.index = 0

        @keys.add("tab", filter=completing & ~selecting, eager=True)
        def _(_event: KeyPressEvent) -> None:
            self._accept_completion()

        @keys.add("enter", filter=~selecting, eager=True)
        def _(_event: KeyPressEvent) -> None:
            text = self.editor.text
            if text.startswith("/") and self._completions() and text[1:] not in self.commands:
                self._accept_completion()  # 命令没打全：先补全，再按一次执行
                return
            if text.endswith("\\") and self.editor.document.is_cursor_at_the_end:
                self.editor.buffer.delete_before_cursor()
                self.editor.buffer.insert_text("\n")
                return
            self.submit()

        @keys.add("escape", "enter", filter=~selecting)
        def _(_event: KeyPressEvent) -> None:
            self.submit(follow_up=True)

        @keys.add("c-j", filter=~selecting)
        def _(_event: KeyPressEvent) -> None:
            self.editor.buffer.insert_text("\n")

        @keys.add("escape", filter=~selecting)
        def _(_event: KeyPressEvent) -> None:
            if self._completions():
                self.dismissed = self.editor.text
            elif self.agent.running:
                self.interrupt()

        @keys.add("c-c", filter=~selecting)
        def _(event: KeyPressEvent) -> None:
            now = time.monotonic()
            if now - self.last_ctrl_c < 1:
                self.agent.abort()
                event.app.exit()
            elif self.editor.text:
                self.editor.text = ""
            elif self.agent.running:
                self.interrupt()
            else:
                self.notify("Press ctrl+c again to exit", "dim")
            self.last_ctrl_c = now

        @keys.add("c-d", filter=Condition(lambda: not self.editor.text) & ~selecting)
        def _(event: KeyPressEvent) -> None:
            self.agent.abort()
            event.app.exit()

        @keys.add("s-tab", filter=~selecting)
        def _(_event: KeyPressEvent) -> None:
            self.agent.set_effort(EFFORTS[(EFFORTS.index(self.agent.effort) + 1) % len(EFFORTS)])

        @keys.add("c-g", filter=~selecting)
        def _(_event: KeyPressEvent) -> None:
            self.agent.set_mode(MODES[(MODES.index(self.agent.mode) + 1) % len(MODES)])

        @keys.add("c-o", filter=~selecting)
        def _(_event: KeyPressEvent) -> None:
            self.cmd_expand("")

        return keys

    def interrupt(self) -> None:
        """中止，并把还没送达的排队消息放回输入框。"""
        self.agent.abort()
        if waiting := self.agent.take_queue():
            self.set_editor("\n\n".join([*waiting, self.editor.text]).strip())

    def set_editor(self, text: str) -> None:
        self.editor.text = text
        self.editor.buffer.cursor_position = len(text)

    # ---- 选择框与权限确认 ----

    async def select(self, title: str, items: list[tuple[str, object]], index: int = 0) -> object:
        async with self._select_lock:
            self.selection = Selection(title, items, asyncio.get_running_loop().create_future(), index)
            self.app.layout.focus(self.selector)
            self.app.invalidate()
            try:
                return await self.selection.future
            finally:
                self.selection = None
                self.app.layout.focus(self.editor)
                self.app.invalidate()

    async def approve(self, tool: Tool, args: dict, decision: Decision) -> str:
        self.preview = render.approval_preview(tool.name, args, self.theme)
        items: list[tuple[str, object]] = [("Yes, once", "once")]
        if decision.remember:
            what = "all edits in this project" if decision.remember == "write:project" else "this exact command" if tool.name == "bash" else f"{tool.name}"
            items.append((f"Yes, and allow {what} for this session", "session"))
        items.append(("No", "deny"))
        subject = render.tool_title(tool.name, args, self.theme).plain.replace("\n", " ⏎ ")
        try:
            return str(await self.select(f"Allow? {decision.reason}: {subject}", items) or "deny")
        finally:
            self.preview = None

    # ---- 来自 agent 的事件 ----

    def on_event(self, event: dict) -> None:
        kind = event["type"]
        if kind in ("stream_text", "stream_thinking"):
            block_type = kind.removeprefix("stream_")
            if not self.live_blocks or self.live_blocks[-1]["type"] != block_type:
                self.live_blocks.append({"type": block_type, "text": ""})
            self.live_blocks[-1]["text"] += event["delta"]
        elif kind == "stream_tool_start":
            self.pending_name = event["name"]
        elif kind == "message":
            self._show_message(event["message"])
            self.stats = self.agent.stats()
        elif kind == "tool_start":
            self.live_tools[event["id"]] = LiveTool(event["name"], event["args"])
        elif kind == "tool_update" and event["id"] in self.live_tools:
            self.live_tools[event["id"]].partial = event["text"]
        elif kind == "tool_end" and event["id"] in self.live_tools:
            self.live_tools[event["id"]].result = event["result"]
        elif kind == "retry":
            self.live_blocks = []
            self.notify(f"{event['error']}\nRetrying in {event['delay']:.0f}s ({event['attempt']}/{event['max']})", "warning")
        elif kind == "notice":
            self.notify(event["text"], "warning")
        elif kind == "verify_start":
            self.status = f"Checking: {event['command']}"
        elif kind == "verify_end":
            self.status = "Working..."
            text = "✓ Check passed" if event["ok"] else "✗ Check failed" + ("; retry limit reached" if event["gave_up"] else "; sending the output back")
            self.notify(f"{text}: {self.agent.config.verify}", "success" if event["ok"] else "error")
        elif kind == "compact_start":
            self.status = "Compacting context..."
        elif kind == "compact_end":
            self.status = "Working..."
            if event["ok"]:
                tokens = render.format_tokens
                self.notify(f"Context compacted: {tokens(event['before'])} → {tokens(event['after'])} tokens")
        elif kind == "idle":
            self.status = ""
            self.live_blocks, self.live_tools, self.pending_name = [], {}, ""
            self.stats, self.branch, self.files = self.agent.stats(), git_branch(self.agent.cwd), None
        self.app.invalidate()

    def _show_message(self, message: dict) -> None:
        role = message["role"]
        if role == "user":
            label = {"steer": "steering", "verify": "automatic check"}.get(message.get("kind", ""), "")
            self.print(Group(Text(), render.user_block(message["content"], self.theme, label)))
        elif role == "assistant":
            self.live_blocks, self.pending_name = [], ""
            self.print(render.assistant_block(message, self.theme))
        elif role == "tool":
            tool = self.live_tools.pop(message["id"], None) or LiveTool(message["name"], {})
            tool.result = message
            self.last_tools = [*self.last_tools[-19:], tool]
            self.print(Group(Text(), render.tool_block(tool.name, tool.args, message, self.theme)))

    def replay(self) -> None:
        """恢复会话或切换分支后，把当前分支重新打印出来。"""
        for message in self.agent.session.context():
            if message["role"] == "summary":
                self.notify("[Earlier conversation was compacted]")
                continue
            if message["role"] == "assistant":
                for block in message["blocks"]:
                    if block["type"] == "tool_call":
                        self.live_tools[block["id"]] = LiveTool(block["name"], block["args"])
            self._show_message(message)
        self.live_tools = {}
        self.stats = self.agent.stats()

    # ---- 提交 ----

    def spawn(self, work) -> None:
        async def guarded() -> None:
            try:
                await work
            except (Busy, ProviderError, ValueError, KeyError, OSError) as error:
                self.notify(str(error), "error")
            except Exception as error:  # 界面不应因为一条命令出错而退出
                self.notify(f"{type(error).__name__}: {error}", "error")

        task = start_now(guarded())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def submit(self, follow_up: bool = False) -> None:
        text = self.editor.text.strip()
        if not text:
            return
        name, _, args = text[1:].partition(" ")
        is_command = text.startswith("/") and name in self.commands
        if is_command and self.agent.running and self.commands[name].idle:
            self.notify(f"/{name} is not available while the agent is working", "warning")
            return
        self.editor.buffer.append_to_history()
        self.editor.text = ""
        if is_command:
            self.spawn(self._run_command(name, args.strip()))
        elif text.startswith("/") and "/" not in name and self.agent.expand(text) == text:
            self.notify(f"Unknown command /{name}. Type / to see what is available.", "error")
        elif text.startswith("!") and not self.agent.running:
            self.spawn(self._shell(text))
        elif self.agent.running:
            (self.agent.follow_up if follow_up else self.agent.steer)(text)
        else:
            self._start("Working...")
            self.spawn(self._prompt(text))

    def _start(self, status: str) -> None:
        self.status, self.started = status, time.monotonic()

    async def _prompt(self, text: str) -> None:
        await self.agent.prompt(text)
        # 在最后一次检查队列之后才输入的消息，不能丢
        while waiting := self.agent.take_queue():
            self._start("Working...")
            await self.agent.prompt("\n\n".join(waiting))

    async def _shell(self, text: str) -> None:
        share = not text.startswith("!!")
        command = text.lstrip("!").strip()
        if not command:
            return
        self._start("Running...")
        output = await self.agent.user_shell(command, share)
        result = {"content": output, "is_error": False, "details": {}}
        self.print(Group(Text(), render.tool_block("bash", {"command": command}, result, self.theme, expanded=True)))

    async def _run_command(self, name: str, args: str) -> None:
        result = self.commands[name].run(args)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, str) and result:
            self.notify(result)

    # ---- 斜杠命令 ----

    def _commands(self) -> dict[str, Command]:
        table = {
            "help": Command("Show keys and commands", self.cmd_help, False),
            "model": Command("Choose a model, or /model provider/id", self.cmd_model),
            "effort": Command("Set reasoning effort", self.cmd_effort, False),
            "mode": Command("Permission mode: plan, ask, edit, auto", self.cmd_mode, False),
            "undo": Command("Undo the last prompt: files and conversation", self.cmd_undo),
            "tree": Command("Jump to any point in this session", self.cmd_tree),
            "resume": Command("Open another session from this folder", self.cmd_resume),
            "new": Command("Start a new session", self.cmd_new),
            "name": Command("Name this session", self.cmd_name, False),
            "compact": Command("Summarise older context now", self.cmd_compact),
            "know": Command("List recorded facts, or /know rm <id>", self.cmd_know, False),
            "verify": Command("Set the check to run after changes, or /verify off", self.cmd_verify, False),
            "session": Command("Show session file and usage", self.cmd_session, False),
            "expand": Command("Print the last tool output in full", self.cmd_expand, False),
            "quit": Command("Exit", self.cmd_quit, False),
        }
        for name, (description, handler) in self.agent.extensions.commands.items():
            if name not in table:
                table[name] = Command(description or "Extension command", lambda args, h=handler: h(args, self.agent))
        return table

    def cmd_help(self, _args: str) -> str:
        keys = (
            "enter        send; while working, steer the current run\nalt+enter    queue for after the current run\n"
            "ctrl+j       new line (or end a line with \\)\nesc          interrupt\nshift+tab    change reasoning effort\n"
            "ctrl+g       change permission mode\nctrl+o       print the last tool output in full\n@name        insert a file path\n"
            "!command     run a command and share its output (!! keeps it private)\nctrl+c x2    exit"
        )
        return keys + "\n\n" + "\n".join(f"/{n:<12}{c.description}" for n, c in self.commands.items())

    async def cmd_model(self, args: str) -> str | None:
        name = args
        if not name:
            names = list(MODELS)
            current = names.index(self.agent.model.name) if self.agent.model.name in names else 0
            name = await self.select("Model (or type /model provider/model-id)", [(n, n) for n in names], current)
        if not name:
            return None
        self.agent.set_model(str(name))
        self.stats = self.agent.stats()
        return f"Model: {self.agent.model.name}"

    async def cmd_effort(self, args: str) -> str | None:
        value = args or await self.select("Reasoning effort", [(e, e) for e in EFFORTS], EFFORTS.index(self.agent.effort))
        if value:
            self.agent.set_effort(str(value))
        return None

    async def cmd_mode(self, args: str) -> str | None:
        about = {
            "plan": "read only, every change is refused", "ask": "ask before edits and commands",
            "edit": "edit project files freely, ask before commands", "auto": "only ask about dangerous or protected actions",
        }  # fmt: skip
        value = args or await self.select("Permission mode", [(f"{m:<6} {about[m]}", m) for m in MODES], MODES.index(self.agent.mode))
        if value:
            self.agent.set_mode(str(value))
        return None

    async def cmd_undo(self, _args: str) -> str | None:
        result = self.agent.undo()
        if result and result.conflicts:
            shown = ", ".join(self._short(p) for p in result.conflicts)
            answer = await self.select(f"Changed since by something else: {shown}. Overwrite?", [("No, keep the files", False), ("Yes, restore anyway", True)])
            if not answer:
                return "Nothing was undone"
            result = self.agent.undo(force=True)
        if not result:
            return "Nothing to undo"
        if not self.editor.text:
            self.set_editor(result.prompt or "")
        self.stats = self.agent.stats()
        files = "\n".join(f"  {self._short(p)}" for p in result.restored)
        return "Went back to before that prompt." + (f" Restored:\n{files}" if files else " No files had been edited.") + "\nChanges made by shell commands are not undone."

    def _short(self, path: str) -> str:
        return str(Path(path).relative_to(self.agent.cwd)) if Path(path).is_relative_to(self.agent.cwd) else path

    async def cmd_tree(self, _args: str) -> str | None:
        session, items, index = self.agent.session, [], 0
        active = {e["id"] for e in session.path_to()}
        for entry, depth in session.tree():
            if entry["type"] != "message" or entry["message"]["role"] not in ("user", "assistant"):
                continue
            message = entry["message"]
            text = " ".join(text_of(message).split()) or "(tool calls)"
            if entry["id"] in active:
                index = len(items)
            items.append((f"{'  ' * depth}{'●' if entry['id'] in active else '○'} {message['role']}: {text}", entry))
        if not items:
            return "This session is empty"
        entry = await self.select("Session tree. Files on disk are not changed.", items, index)
        if not entry:
            return None
        if entry["message"]["role"] == "user":
            session.move_to(entry["parent"])  # 回到这条提问之前，改写后重发即产生新分支
            self.set_editor(entry["message"]["content"])
        else:
            session.move_to(entry["id"])
        self.notify("─── switched branch ───", "accent")
        self.replay()
        return None

    async def cmd_resume(self, _args: str) -> str | None:
        found = [s for s in list_sessions(self.agent.home, self.agent.cwd) if s.path != self.agent.session.path]
        if not found:
            return "No other sessions in this folder"
        items = [(f"{time.strftime('%m-%d %H:%M', time.localtime(s.modified))}  {s.messages:>3} msgs  {s.title}", s.path) for s in found]
        path = await self.select("Resume session", items)
        if path:
            self.agent.use_session(Session.open(path))
            self.notify("─── resumed session ───", "accent")
            self.replay()
        return None

    def cmd_new(self, _args: str) -> str:
        self.agent.use_session(Session.create(self.agent.home, self.agent.cwd, self.agent.session.path is not None))
        self.stats = self.agent.stats()
        return "Started a new session"

    def cmd_name(self, args: str) -> str:
        if not args:
            return f"Session name: {self.agent.session.name or '(none)'}"
        self.agent.session.append("name", name=args[:80])
        return f"Session name: {args[:80]}"

    async def cmd_compact(self, args: str) -> str | None:
        self._start("Compacting context...")
        return None if await self.agent.compact_now(args) else "Nothing to compact yet"

    def cmd_know(self, args: str) -> str:
        store = self.agent.knowledge
        if args.startswith("rm "):
            return "Removed" if store.remove(args[3:].strip()) else "No fact with that id"
        facts = store.load()
        return "\n".join(f.render() for f in facts) if facts else "No facts recorded yet. The agent adds them with the remember tool."

    def cmd_verify(self, args: str) -> str:
        if args:
            self.agent.config.verify = "" if args == "off" else args
        return f"Check after changes: {self.agent.config.verify or '(off)'}"

    def cmd_session(self, _args: str) -> str:
        stats, session = self.agent.stats(), self.agent.session
        usage = ", ".join(f"{k} {stats[k]:,.0f}" for k in ("input", "output", "cache_read", "cache_write"))
        cost = f"${stats['cost']:.4f} (estimated)" if self.agent.model.price else "unknown for this model"
        return f"File: {session.path or '(memory only)'}\nTokens: {usage}\nCost: {cost}\nContext: {stats['context']:,} of {stats['window']:,}"

    def cmd_expand(self, _args: str) -> None:
        if not self.last_tools:
            self.notify("No tool output yet")
            return
        tool = self.last_tools[-1]
        self.print(Group(Text(), render.tool_block(tool.name, tool.args, tool.result, self.theme, expanded=True)))

    def cmd_quit(self, _args: str) -> None:
        self.agent.abort()
        self.app.exit()

    # ---- 启动 ----

    def welcome(self) -> None:
        agent, theme = self.agent, self.theme
        head = Text(LOGO.split("\n")[0], style=f"bold {theme.accent}").append(f"  knowcode v{__version__}\n", style=f"bold {theme.text}")
        head.append(LOGO.split("\n")[1], style=f"bold {theme.accent}").append("  / commands · @ files · ! shell · esc interrupt · ctrl+g mode · /help", style=theme.dim)
        self.print(Padding(head, (1, 1, 0, 1)))
        loaded = [f"[Context] {', '.join(str(p) for p, _ in agent.instructions)}"] if agent.instructions else []
        if agent.skills:
            loaded.append(f"[Skills] {', '.join(s.name for s in agent.skills)}")
        if extra := [t.name for t in agent.extensions.tools] + [f"/{c}" for c in agent.extensions.commands]:
            loaded.append(f"[Extensions] {', '.join(extra)}")
        if facts := agent.knowledge.load():
            stale = sum(f.status == "stale" for f in facts)
            loaded.append(f"[Knowledge] {len(facts)} facts" + (f", {stale} stale because the code changed (/know)" if stale else ""))
        if agent.config.verify:
            loaded.append(f"[Check] {agent.config.verify}")
        if loaded:
            self.notify("\n".join(loaded))
        for error in agent.extensions.errors:
            self.notify(f"Extension not loaded: {error}", "error")

    async def _ticker(self) -> None:
        while True:
            await asyncio.sleep(0.1)
            if self.status:
                self.app.invalidate()

    async def run(self, first: str = "") -> int:
        background = [asyncio.ensure_future(self._printer()), asyncio.ensure_future(self._ticker())]
        self.welcome()
        if self.agent.session.entries:
            self.replay()
        if first:
            self.set_editor(first)
            self.submit()
        try:
            await self.app.run_async()
        finally:
            self.agent.abort()
            if self._tasks:  # 给正在执行的命令一点时间收尾，保证会话完整落盘
                await asyncio.wait(self._tasks, timeout=5)
            for task in background:
                task.cancel()
        if self.agent.session.path and self.agent.session.entries:
            print(f"\nContinue this session with: knowcode -c   ({self.agent.session.path})")
        return 0
