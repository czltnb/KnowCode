"""工具协议、参数校验、输出截断、同文件写入串行化。"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_LINES = 2000
MAX_BYTES = 50 * 1024


class ToolError(Exception):
    """预期内的失败：作为错误结果返回给模型，而不是让 agent 崩溃。"""


@dataclass
class ToolOutput:
    content: str
    details: dict = field(default_factory=dict)
    is_error: bool = False
    terminate: bool = False


@dataclass
class ToolContext:
    cwd: Path
    call_id: str = ""
    # 工具执行中的增量输出，界面用它实时刷新
    update: Callable[[str], None] = lambda text: None
    # 改文件前调用，让检查点先存一份原内容
    before_write: Callable[[Path], None] = lambda path: None

    def resolve(self, path: str) -> Path:
        # resolve 会展开符号链接，权限判断和实际写入因此看到的是同一个路径
        return (self.cwd / Path(path).expanduser()).resolve()

    def display(self, path: Path) -> str:
        return str(path.relative_to(self.cwd)) if path.is_relative_to(self.cwd) else str(path)


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    run: Callable[[dict, ToolContext], Awaitable[ToolOutput]]
    # 只要一批调用里有一个 sequential，整批就串行执行
    sequential: bool = False
    # read / write / exec / meta，权限层据此判断
    risk: str = "read"

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "schema": self.schema}


def params(required: list[str], **properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,), "array": (list,), "object": (dict,),
}  # fmt: skip


def validate(schema: dict, value: Any, where: str = "arguments") -> Any:
    """校验 JSON Schema 的常用子集，并修正模型常见的小毛病（把数组写成 JSON 字符串、把数字写成字符串）。"""
    kind = schema.get("type")
    if isinstance(value, str) and kind in ("array", "object", "integer", "number", "boolean"):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if kind == "array" and isinstance(value, dict):
        value = [value]
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        value = int(value)
    if kind:
        wrong_bool = isinstance(value, bool) and kind != "boolean"
        if wrong_bool or not isinstance(value, _TYPES[kind]):
            raise ToolError(f"{where}: expected {kind}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolError(f"{where}: must be one of {schema['enum']}")
    if "minimum" in schema and value < schema["minimum"]:
        raise ToolError(f"{where}: must be >= {schema['minimum']}")
    if kind == "object":
        properties = schema.get("properties", {})
        # 可选参数写成 null 等同于没写
        value = {k: v for k, v in value.items() if v is not None or k in schema.get("required", [])}
        if missing := [k for k in schema.get("required", []) if k not in value]:
            raise ToolError(f"{where}: missing {', '.join(missing)}")
        if schema.get("additionalProperties") is False and (extra := set(value) - set(properties)):
            raise ToolError(f"{where}: unknown {', '.join(sorted(extra))}")
        return {k: validate(properties[k], v, k) if k in properties else v for k, v in value.items()}
    if kind == "array":
        return [validate(schema.get("items", {}), item, f"{where}[{i}]") for i, item in enumerate(value)]
    return value


@dataclass
class Truncated:
    text: str
    truncated: bool
    total_lines: int
    shown_lines: int


def _fit(lines: list[str], max_lines: int, max_bytes: int) -> list[str]:
    kept, size = [], 0
    for line in lines[:max_lines]:
        size += len(line.encode("utf-8", "replace")) + 1
        if size > max_bytes:
            break
        kept.append(line)
    return kept


def truncate_head(text: str, max_lines: int = MAX_LINES, max_bytes: int = MAX_BYTES) -> Truncated:
    """保留开头，适合读文件：模型可以用 offset 接着读。"""
    lines = text.split("\n")
    kept = _fit(lines, max_lines, max_bytes)
    return Truncated("\n".join(kept), len(kept) < len(lines), len(lines), len(kept))


def truncate_tail(text: str, max_lines: int = MAX_LINES, max_bytes: int = MAX_BYTES) -> Truncated:
    """保留结尾，适合命令输出：报错通常在最后。"""
    lines = text.split("\n")
    kept = _fit(lines[::-1], max_lines, max_bytes)[::-1]
    if not kept:  # 单行就超限，例如压缩过的 JS
        kept = [lines[-1].encode("utf-8", "replace")[-max_bytes:].decode("utf-8", "ignore")]
    return Truncated("\n".join(kept), len(kept) < len(lines) or len(kept[0]) < len(lines[-len(kept)]), len(lines), len(kept))


_locks: dict[tuple[int, str], tuple[asyncio.Lock, list[int]]] = {}


@asynccontextmanager
async def file_lock(path: Path) -> AsyncIterator[None]:
    """同一个真实文件的读-改-写排队执行，不同文件互不影响。"""
    key = (id(asyncio.get_running_loop()), os.path.realpath(path))
    lock, users = _locks.setdefault(key, (asyncio.Lock(), [0]))
    users[0] += 1
    try:
        async with lock:
            yield
    finally:
        users[0] -= 1
        if not users[0]:
            _locks.pop(key, None)
