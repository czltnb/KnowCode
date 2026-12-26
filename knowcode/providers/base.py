"""模型层的公共接口：一次请求 = 一个事件流，最后一个事件一定是 done。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from knowcode.messages import Message


@dataclass(frozen=True)
class Model:
    provider: str
    id: str
    context_window: int = 128_000
    max_output: int = 16_000
    # 每百万 token 的美元价格：(input, output, cache_read, cache_write)。None 表示价格未知。
    price: tuple[float, float, float, float] | None = None
    reasoning: bool = False
    base_url: str | None = None
    api_key_env: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.id}"

    def cost(self, usage: dict) -> float:
        if not self.price:
            return 0.0
        keys = ("input", "output", "cache_read", "cache_write")
        return sum(usage.get(k, 0) * p for k, p in zip(keys, self.price, strict=True)) / 1_000_000


@dataclass
class Request:
    model: Model
    system: str
    messages: list[Message]
    tools: list[dict] = field(default_factory=list)  # {"name", "description", "schema"}
    effort: str = "medium"
    max_tokens: int | None = None


class ProviderError(Exception):
    """kind: overflow(上下文超长) / retryable(可重试) / auth / fatal"""

    def __init__(self, message: str, kind: str = "fatal") -> None:
        super().__init__(message)
        self.kind = kind


class Provider(Protocol):
    def stream(self, request: Request) -> AsyncIterator[dict]:
        """产出 {"type": "text"|"thinking", "delta"}、{"type": "tool_start", "name"}，
        最后产出 {"type": "done", "message": assistant 消息}。失败时抛 ProviderError。"""
        ...


OVERFLOW_HINTS = ("prompt is too long", "context length", "context window", "maximum context", "too many tokens")


def classify_error(status: int | None, text: str) -> str:
    lowered = text.lower()
    if status == 413 or (status in (400, 422, 200, None) and any(h in lowered for h in OVERFLOW_HINTS)):
        return "overflow"
    if status in (401, 403):
        return "auth"
    if status in (408, 409, 429, 529) or (status or 0) >= 500 or "overloaded" in lowered:
        return "retryable"
    return "fatal"
