"""假模型：按脚本回答，不联网。测试靠它，`--model faux/demo` 也能让人不配 key 就看到界面。"""

from __future__ import annotations

import asyncio
import inspect
import itertools
from collections.abc import AsyncIterator, Callable

from knowcode.messages import Message, assistant
from knowcode.providers.base import ProviderError, Request

_ids = itertools.count(1)
Step = Message | Exception | Callable[[Request], object]


def say(text: str, **usage: float) -> Message:
    message = assistant([{"type": "text", "text": text}])
    message["usage"].update(usage)
    return message


def call(*calls: tuple[str, dict], text: str = "", **usage: float) -> Message:
    blocks: list[dict] = [{"type": "text", "text": text}] if text else []
    for name, args in calls:
        blocks.append({"type": "tool_call", "id": f"call_{next(_ids)}", "name": name, "args": args})
    message = assistant(blocks, "tool_use")
    message["usage"].update(usage)
    return message


class FauxProvider:
    def __init__(self, steps: list[Step], delay: float = 0) -> None:
        self.steps = list(steps)
        self.requests: list[Request] = []
        self.delay = delay

    async def stream(self, request: Request) -> AsyncIterator[dict]:
        # 保存当时的消息快照，测试可以逐次检查发给模型的内容
        self.requests.append(Request(**{**request.__dict__, "messages": list(request.messages)}))
        if not self.steps:
            raise ProviderError("Faux provider has no more scripted steps")
        step = self.steps[0] if len(self.steps) == 1 and getattr(self.steps[0], "repeat", False) else self.steps.pop(0)
        if callable(step):
            step = step(request)
            if inspect.isawaitable(step):
                step = await step
        if isinstance(step, Exception):
            raise step
        for block in step["blocks"]:
            if block["type"] == "tool_call":
                yield {"type": "tool_start", "name": block["name"]}
                continue
            for i in range(0, len(block["text"]), 6):
                await asyncio.sleep(self.delay)
                yield {"type": block["type"], "delta": block["text"][i : i + 6]}
        yield {"type": "done", "message": {**step, "provider": "faux", "model": request.model.id}}

    @classmethod
    def demo(cls) -> FauxProvider:
        def respond(request: Request) -> Message:
            last = request.messages[-1]
            used = {"input": sum(len(str(m.get("content", m.get("blocks", "")))) for m in request.messages) // 4}
            if last["role"] == "tool":
                return say(
                    "This is the **offline demo model**. It ran real tools, but the text you are reading is scripted.\n\n"
                    "- `ls` listed this folder\n- `codemap` ranked its most-referenced files\n\n"
                    "Set a provider key and use `/model` to talk to a real model.", output=60, **used,
                )  # fmt: skip
            return call(("ls", {"path": "."}), ("codemap", {"path": "."}), text="Let me look around first.", output=40, **used)

        respond.repeat = True  # type: ignore[attr-defined]
        return cls([respond], delay=0.012)
