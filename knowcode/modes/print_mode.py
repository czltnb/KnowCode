"""非交互模式：`knowcode -p "…"` 输出最终回答；`--json` 逐行输出全部事件，便于脚本处理。"""

from __future__ import annotations

import asyncio
import json
import signal
import sys

from knowcode.messages import text_of
from knowcode.runtime import Agent


async def run_print(agent: Agent, prompt: str, as_json: bool) -> int:
    def show(event: dict) -> None:
        if as_json:
            print(json.dumps(event, ensure_ascii=False), flush=True)
        elif event["type"] in ("notice", "retry"):
            print(event.get("text") or f"Retrying after error: {event['error']}", file=sys.stderr)
        elif event["type"] == "verify_end":
            print(f"[check {'passed' if event['ok'] else 'failed'}] {agent.config.verify}", file=sys.stderr)

    agent.listeners.append(show)
    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, agent.abort)
    for error in agent.extensions.errors:
        print(f"Extension not loaded: {error}", file=sys.stderr)
    last = await agent.prompt(prompt)
    if last is None:
        return 130
    if not as_json and text_of(last):
        print(text_of(last))
    if last["stop"] in ("error", "refusal", "aborted"):
        print(f"Error: {last.get('error', last['stop'])}", file=sys.stderr)
        return 130 if last["stop"] == "aborted" else 1
    return 0
