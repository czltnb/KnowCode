"""Claude：使用官方 anthropic SDK 的流式接口。

需要特别注意的是 thinking 块：它与产生它时的 system、tools 和全部前文绑定，改动前文再回传会被拒绝。
因此 KnowCode 的会话只追加不修改；确实要换掉前文时（压缩、环境变化）由会话层去掉旧 thinking。
"""

from __future__ import annotations

import os
import re
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from knowcode.messages import Message, assistant, summary_as_text
from knowcode.providers.base import ProviderError, Request, classify_error

FALLBACK_BETA = "server-side-fallback-2026-07-01"
STOP = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_use",
    "max_tokens": "length",
    "pause_turn": "pause",
    "refusal": "refusal",
}
THINKING = ("thinking", "redacted_thinking")


class ClaudeProvider:
    def __init__(self, client: Any = None) -> None:
        self._client = client
        # 代理和网关可能不认识较新的字段，只在直连官方地址时启用。
        self._official = client is not None or not os.environ.get("ANTHROPIC_BASE_URL")

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(max_retries=2)
        return self._client

    def build(self, request: Request) -> dict:
        tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["schema"]}
            | ({"eager_input_streaming": True} if self._official else {})
            for t in request.tools
        ]
        body: dict[str, Any] = {
            "model": request.model.id,
            "max_tokens": request.max_tokens or request.model.max_output,
            "system": [{"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}],
            "messages": to_claude(request.messages),
            "cache_control": {"type": "ephemeral"},
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": request.effort},
        }
        if tools:
            body["tools"] = tools
        if self._official and request.model.options.get("fallbacks"):
            body |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        return body

    async def stream(self, request: Request) -> AsyncIterator[dict]:
        try:
            async with self.client.beta.messages.stream(**self.build(request)) as stream:
                async for event in stream:
                    if event.type == "content_block_start" and event.content_block.type == "tool_use":
                        yield {"type": "tool_start", "name": event.content_block.name}
                    elif event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            yield {"type": "text", "delta": event.delta.text}
                        elif event.delta.type == "thinking_delta":
                            yield {"type": "thinking", "delta": event.delta.thinking}
                final = (await stream.get_final_message()).to_dict()
        except anthropic.APIStatusError as error:
            raise ProviderError(str(error.message), classify_error(error.status_code, str(error))) from error
        except anthropic.APIConnectionError as error:
            raise ProviderError(f"Connection failed: {error}", "retryable") from error
        except anthropic.AnthropicError as error:
            raise ProviderError(str(error), "auth") from error
        except ValueError as error:
            # SDK 解析不了工具参数的 JSON：此时没有完整的 tool_use 可回复，只能重发。
            raise ProviderError(f"Model produced unparseable tool input: {error}", "retryable") from error
        except TypeError as error:
            # 没有任何凭据时 SDK 在构造请求头阶段抛 TypeError。
            if "authentication" in str(error).lower():
                raise ProviderError(str(error), "auth") from error
            raise
        yield {"type": "done", "message": from_claude(final, request)}


def from_claude(final: dict, request: Request) -> Message:
    reason = final.get("stop_reason")
    if reason == "model_context_window_exceeded":
        raise ProviderError("Model context window exceeded", "overflow")
    if reason == "schema_enforcement_failed":
        raise ProviderError("Output did not match the tool schema", "retryable")
    blocks: list[dict] = []
    for block in final["content"]:
        if block["type"] == "text":
            blocks.append({"type": "text", "text": block["text"]})
        elif block["type"] == "thinking" and block.get("thinking"):
            blocks.append({"type": "thinking", "text": block["thinking"]})
        elif block["type"] == "tool_use":
            blocks.append({"type": "tool_call", "id": block["id"], "name": block["name"], "args": block["input"]})
        elif block["type"] == "fallback":
            # 回退前的模型被拒答：它留下的工具调用不能执行。
            blocks = [b for b in blocks if b["type"] != "tool_call"]
    raw_usage = final.get("usage") or {}
    usage = {
        "input": raw_usage.get("input_tokens") or 0,
        "output": raw_usage.get("output_tokens") or 0,
        "cache_read": raw_usage.get("cache_read_input_tokens") or 0,
        "cache_write": raw_usage.get("cache_creation_input_tokens") or 0,
    }
    usage["cost"] = request.model.cost(usage)
    message = assistant(blocks, STOP.get(reason, "error"), provider="anthropic", model=final.get("model"))
    message["usage"] = usage
    message["raw"] = replayable(final["content"])
    if message["stop"] == "refusal":
        details = final.get("stop_details") or {}
        message["error"] = "The model declined this request" + (f" ({details['category']})" if details.get("category") else "")
    elif message["stop"] == "error":
        message["error"] = f"Unexpected stop reason: {reason}"
    return message


def replayable(content: list[dict]) -> list[dict]:
    """去掉不能原样回传的块：没有签名的残缺 thinking，以及回退边界之前的 thinking / tool_use。"""
    boundary = max((i for i, b in enumerate(content) if b["type"] == "fallback"), default=-1)
    kept = []
    for i, block in enumerate(content):
        if i < boundary and block["type"] not in ("text", "fallback"):
            continue
        if block["type"] == "thinking" and not block.get("signature"):
            continue
        if block["type"] == "text" and not block["text"].strip():
            continue
        kept.append(block)
    return kept


def _tool_id(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", value)


def to_claude(messages: list[Message]) -> list[dict]:
    out: list[dict] = []

    def push(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for message in messages:
        role = message["role"]
        if role == "user":
            push("user", [{"type": "text", "text": message["content"]}])
        elif role == "summary":
            push("user", [{"type": "text", "text": summary_as_text(message)}])
        elif role == "tool":
            push("user", [{
                "type": "tool_result", "tool_use_id": _tool_id(message["id"]),
                "content": message["content"] or "(no output)", "is_error": message["is_error"],
            }])  # fmt: skip
        elif message["stop"] in ("error", "refusal"):
            continue  # 失败的回答只留在记录里，不再发给模型
        elif message.get("raw") is not None and message.get("provider") == "anthropic":
            raw = message["raw"]
            if message.get("strip_thinking"):
                raw = [b for b in raw if b["type"] not in (*THINKING, "fallback")]
            push("assistant", raw)
        else:
            blocks = []
            for block in message["blocks"]:
                if block["type"] == "text" and block["text"].strip():
                    blocks.append({"type": "text", "text": block["text"]})
                elif block["type"] == "tool_call":
                    blocks.append({"type": "tool_use", "id": _tool_id(block["id"]), "name": block["name"], "input": block["args"]})
            push("assistant", blocks)
    return out
