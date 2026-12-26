"""统一消息格式。

整个 agent 内部只使用这里定义的 dict；只有在真正调用模型的那一刻，provider 才把它翻译成
各家 API 的格式。这样会话文件、压缩、界面都不依赖具体厂商。

- user      {"role": "user", "content": str, "kind": "prompt|steer|follow_up|verify"}
- assistant {"role": "assistant", "blocks": [...], "stop": str, "usage": {...}, "raw": [...]}
- tool      {"role": "tool", "id": str, "name": str, "content": str, "is_error": bool}
- summary   {"role": "summary", "content": str}   压缩产生的摘要
"""

from __future__ import annotations

from typing import Any

Message = dict[str, Any]

USAGE_KEYS = ("input", "output", "cache_read", "cache_write", "cost")


def user(content: str, kind: str = "prompt") -> Message:
    return {"role": "user", "content": content, "kind": kind}


def assistant(blocks: list[dict] | None = None, stop: str = "end", **extra: Any) -> Message:
    return {"role": "assistant", "blocks": blocks or [], "stop": stop, "usage": empty_usage(), **extra}


def tool_result(call: dict, content: str, is_error: bool = False, details: dict | None = None) -> Message:
    return {
        "role": "tool",
        "id": call["id"],
        "name": call["name"],
        "content": content,
        "is_error": is_error,
        "details": details or {},
    }


def summary(content: str) -> Message:
    return {"role": "summary", "content": content}


def empty_usage() -> dict[str, float]:
    return dict.fromkeys(USAGE_KEYS, 0)


def add_usage(total: dict, delta: dict | None) -> None:
    for key in USAGE_KEYS:
        total[key] = total.get(key, 0) + (delta or {}).get(key, 0)


def text_of(message: Message) -> str:
    if message["role"] == "assistant":
        return "".join(b["text"] for b in message["blocks"] if b["type"] == "text")
    return message.get("content", "")


def tool_calls(message: Message) -> list[dict]:
    return [b for b in message.get("blocks", []) if b["type"] == "tool_call"]


SUMMARY_PREFIX = "The conversation before this point was compacted into this summary:\n\n<summary>\n"
SUMMARY_SUFFIX = "\n</summary>\n\nContinue from here."


def summary_as_text(message: Message) -> str:
    return SUMMARY_PREFIX + message["content"] + SUMMARY_SUFFIX
