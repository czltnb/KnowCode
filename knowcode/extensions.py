"""扩展：一个 Python 文件，导出 `register(api)`。

    def register(api):
        @api.on("tool_call")
        async def guard(event):
            if event["tool"] == "bash" and "npm publish" in event["args"]["command"]:
                return "publishing is not allowed"        # 返回字符串即拦截

        @api.command("hello", "Say hello")
        async def hello(args, agent):
            return f"hello {args}"                         # 返回的文字显示给用户

        api.tool(name=..., description=..., schema=..., run=...)

扩展以当前用户的权限运行任意代码；项目里的扩展只有在目录被信任后才加载。
"""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Callable
from pathlib import Path

from knowcode.tools.base import Tool

EVENTS = ("tool_call", "tool_result", "turn_end")


class ExtensionAPI:
    def __init__(self) -> None:
        self.tools: list[Tool] = []
        self.commands: dict[str, tuple[str, Callable]] = {}
        self.handlers: dict[str, list[Callable]] = {name: [] for name in EVENTS}
        self.errors: list[str] = []

    def on(self, event: str) -> Callable:
        if event not in self.handlers:
            raise ValueError(f"Unknown event {event!r}. Available: {', '.join(EVENTS)}")

        def add(handler: Callable) -> Callable:
            self.handlers[event].append(handler)
            return handler

        return add

    def command(self, name: str, description: str = "") -> Callable:
        def add(handler: Callable) -> Callable:
            self.commands[name] = (description, handler)
            return handler

        return add

    def tool(self, name: str, description: str, schema: dict, run: Callable, sequential: bool = False) -> None:
        # 风险固定为 custom：扩展工具默认要经过用户确认，不能自称只读
        self.tools.append(Tool(name, description, schema, run, sequential, risk="custom"))

    async def fire(self, event: str, payload: dict) -> str | None:
        """依次执行；tool_call 的处理函数返回字符串表示拦截，后面的不再执行。"""
        for handler in self.handlers[event]:
            value = handler(payload)
            if inspect.isawaitable(value):
                value = await value
            if event == "tool_call" and isinstance(value, str) and value:
                return value
        return None


def load_extensions(folders: list[Path], reserved: set[str]) -> ExtensionAPI:
    api = ExtensionAPI()
    for path in (p for folder in folders for p in sorted(folder.glob("*.py"))):
        # 先注册到临时对象，半途出错的扩展不会留下一半的钩子
        draft = ExtensionAPI()
        try:
            spec = importlib.util.spec_from_file_location(f"knowcode_ext_{path.stem}", path)
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.register(draft)
            taken = reserved | {t.name for t in api.tools}
            if clash := [t.name for t in draft.tools if t.name in taken]:
                raise ValueError(f"tool name already in use: {', '.join(clash)}")
        except Exception as error:
            api.errors.append(f"{path.name}: {type(error).__name__}: {error}")
            continue
        api.tools += draft.tools
        api.commands |= draft.commands
        for name, handlers in draft.handlers.items():
            api.handlers[name] += handlers
    return api
