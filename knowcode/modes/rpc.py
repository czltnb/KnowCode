"""RPC 模式：stdin / stdout 上的 JSONL，供编辑器或其他程序嵌入。

请求  {"id": 1, "type": "prompt", "text": "…"}
响应  {"type": "response", "id": 1, "ok": true, "data": …}
事件  循环产生的所有事件原样输出；prompt 的最初几个事件会先于它的响应到达
确认  {"type": "approval_request", "approval": "a1", …} → {"type": "approve", "approval": "a1", "answer": "once"}
"""

from __future__ import annotations

import asyncio
import itertools
import json
import sys
import threading

from knowcode.abort import start_now
from knowcode.permissions import Decision
from knowcode.runtime import Agent
from knowcode.tools import Tool


class RpcServer:
    def __init__(self, agent: Agent, write=None) -> None:
        self.agent = agent
        self.write = write or (lambda line: print(line, flush=True))
        self._approvals: dict[str, asyncio.Future[str]] = {}
        self._ids = itertools.count(1)
        self._run: asyncio.Task | None = None
        agent.approve = self._approve
        agent.listeners.append(self.send)

    def send(self, payload: dict) -> None:
        self.write(json.dumps(payload, ensure_ascii=False))

    async def _approve(self, tool: Tool, args: dict, decision: Decision) -> str:
        key = f"a{next(self._ids)}"
        future = self._approvals[key] = asyncio.get_running_loop().create_future()
        self.send({
            "type": "approval_request", "approval": key, "tool": tool.name, "args": args,
            "reason": decision.reason, "can_remember": bool(decision.remember),
        })  # fmt: skip
        try:
            return await future
        finally:
            del self._approvals[key]

    async def _prompt(self, text: str) -> None:
        try:
            await self.agent.prompt(text)
        except Exception as error:
            self.send({"type": "notice", "text": f"{type(error).__name__}: {error}"})

    def handle(self, line: str) -> None:
        request_id = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            request_id = request.get("id")
            data = self._dispatch(request)
        except Exception as error:
            message = f"missing field {error}" if isinstance(error, KeyError) else str(error)
            self.send({"type": "response", "id": request_id, "ok": False, "error": message})
        else:
            self.send({"type": "response", "id": request_id, "ok": True, "data": data})

    def _dispatch(self, request: dict) -> object:
        agent, kind = self.agent, request.get("type")
        if kind == "prompt":
            if self._run and not self._run.done():
                raise ValueError("already running; use steer or follow_up")
            self._run = start_now(self._prompt(request["text"]))
        elif kind == "steer":
            agent.steer(request["text"])
        elif kind == "follow_up":
            agent.follow_up(request["text"])
        elif kind == "abort":
            agent.abort()
        elif kind == "approve":
            if request["answer"] not in ("once", "session", "deny"):
                raise ValueError("answer must be once, session or deny")
            future = self._approvals.get(request["approval"])
            if not future or future.done():
                raise ValueError("no such approval")
            future.set_result(request["answer"])
        elif kind == "set_mode":
            agent.set_mode(request["mode"])
        elif kind == "set_model":
            agent.set_model(request["model"])
        elif kind == "undo":
            result = agent.undo(bool(request.get("force")))
            return result and result.__dict__
        elif kind == "state":
            return {
                "running": agent.running, "model": agent.model.name, "effort": agent.effort, "mode": agent.mode,
                "session": agent.session.id, "queued": agent.queued, **agent.stats(),
            }  # fmt: skip
        elif kind == "messages":
            return agent.session.context()
        else:
            raise ValueError(f"unknown request type {kind!r}")
        return None

    async def serve(self) -> int:
        loop, lines = asyncio.get_running_loop(), asyncio.Queue()

        def read() -> None:
            for line in sys.stdin:
                loop.call_soon_threadsafe(lines.put_nowait, line)
            loop.call_soon_threadsafe(lines.put_nowait, None)

        # 守护线程：主程序退出时不会被一个阻塞的 readline 拖住
        threading.Thread(target=read, daemon=True).start()
        while (line := await lines.get()) is not None:
            if line.strip():
                self.handle(line)
        if self._run and not self._run.done():
            if self._approvals:  # 客户端已离开，没有人能再回答
                self.agent.abort()
            await self._run
        return 0
