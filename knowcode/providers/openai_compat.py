"""OpenAI 兼容的 Chat Completions 接口（OpenAI、DeepSeek、通义千问、Ollama、vLLM……）。"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator

import httpx

from knowcode.messages import Message, assistant, summary_as_text, text_of, tool_calls
from knowcode.providers.base import Model, ProviderError, Request, classify_error

STOP = {"stop": "end", "tool_calls": "tool_use", "function_call": "tool_use", "length": "length", "content_filter": "refusal"}


class OpenAICompatProvider:
    def __init__(self, model: Model, transport: httpx.AsyncBaseTransport | None = None) -> None:
        key = os.environ.get(model.api_key_env or "", "")
        if model.api_key_env and not key:
            raise ProviderError(f"Set {model.api_key_env} to use {model.name}", "auth")
        self._url = (model.base_url or "").rstrip("/") + "/chat/completions"
        self._headers = {"authorization": f"Bearer {key}"} if key else {}
        self._transport = transport

    def build(self, request: Request) -> dict:
        options = request.model.options
        body = {
            "model": request.model.id,
            "messages": [
                {"role": "system", "content": request.system},
                *to_openai(request.messages, bool(options.get("echo_reasoning"))),
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            options.get("max_tokens_field", "max_tokens"): request.max_tokens or request.model.max_output,
        }
        if request.tools:
            body["tools"] = [
                {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["schema"]}}
                for t in request.tools
            ]
        return body | options.get("extra_body", {})

    async def stream(self, request: Request) -> AsyncIterator[dict]:
        text, thinking, finish, usage = [], [], None, {}
        calls: dict[int, dict] = {}
        timeout = httpx.Timeout(600, connect=20)
        try:
            async with (
                httpx.AsyncClient(timeout=timeout, transport=self._transport) as client,
                client.stream("POST", self._url, json=self.build(request), headers=self._headers) as response,
            ):
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", "replace")[:2000]
                    raise ProviderError(f"HTTP {response.status_code}: {detail}", classify_error(response.status_code, detail))
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if error := chunk.get("error"):
                        detail = str(error.get("message", error) if isinstance(error, dict) else error)
                        raise ProviderError(detail, classify_error(None, detail))
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices") or []:
                        finish = choice.get("finish_reason") or finish
                        delta = choice.get("delta") or {}
                        if part := delta.get("reasoning_content") or delta.get("reasoning"):
                            thinking.append(part)
                            yield {"type": "thinking", "delta": part}
                        if part := delta.get("content"):
                            text.append(part)
                            yield {"type": "text", "delta": part}
                        for piece in delta.get("tool_calls") or []:
                            index = piece.get("index", len(calls))
                            if index not in calls:
                                calls[index] = {"id": "", "name": "", "args": ""}
                            call, fn = calls[index], piece.get("function") or {}
                            call["id"] = piece.get("id") or call["id"]
                            if fn.get("name") and not call["name"]:
                                call["name"] = fn["name"]
                                yield {"type": "tool_start", "name": call["name"]}
                            call["args"] += fn.get("arguments") or ""
        except httpx.HTTPError as error:
            raise ProviderError(f"Connection failed: {error or type(error).__name__}", "retryable") from error
        except json.JSONDecodeError as error:
            raise ProviderError(f"Malformed stream: {error}", "retryable") from error
        if finish is None:
            raise ProviderError("Stream ended before the model finished", "retryable")

        blocks: list[dict] = []
        if thinking:
            blocks.append({"type": "thinking", "text": "".join(thinking)})
        if text:
            blocks.append({"type": "text", "text": "".join(text)})
        for index, call in sorted(calls.items()):
            block = {"type": "tool_call", "id": call["id"] or f"call_{index}", "name": call["name"]}
            try:
                block["args"] = json.loads(call["args"] or "{}")
            except json.JSONDecodeError:
                # 不猜测残缺参数：交给循环以错误结果回复模型，让它重新调用。
                block |= {"args": {}, "invalid": call["args"][:2000]}
            blocks.append(block)
        stop = STOP.get(finish, "end")
        if calls and stop == "end":
            stop = "tool_use"  # 有些兼容服务带工具调用时仍返回 stop
        message = assistant(blocks, stop, provider=request.model.provider, model=request.model.id)
        if stop == "refusal":
            message["error"] = "The response was blocked by the provider's content filter"
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
        message["usage"] = {
            "input": max(0, (usage.get("prompt_tokens") or 0) - cached),
            "output": usage.get("completion_tokens") or 0,
            "cache_read": cached,
            "cache_write": 0,
        }
        message["usage"]["cost"] = request.model.cost(message["usage"])
        yield {"type": "done", "message": message}


def to_openai(messages: list[Message], echo_reasoning: bool = False) -> list[dict]:
    out: list[dict] = []
    for message in messages:
        role = message["role"]
        if role == "user":
            out.append({"role": "user", "content": message["content"]})
        elif role == "summary":
            out.append({"role": "user", "content": summary_as_text(message)})
        elif role == "tool":
            prefix = "Error: " if message["is_error"] else ""
            out.append({"role": "tool", "tool_call_id": message["id"], "content": prefix + (message["content"] or "(no output)")})
        elif message["stop"] not in ("error", "refusal"):
            text, calls = text_of(message), tool_calls(message)
            if not text and not calls:
                continue
            item: dict = {"role": "assistant", "content": text or None}
            if calls:
                item["tool_calls"] = [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                    for c in calls
                ]  # fmt: skip
            reasoning = "".join(b["text"] for b in message["blocks"] if b["type"] == "thinking")
            if echo_reasoning and reasoning and message.get("provider") != "anthropic":
                item["reasoning_content"] = reasoning
            out.append(item)
    return out
