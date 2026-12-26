"""Agent：把循环、会话、权限、检查点、压缩、验证接在一起。所有界面（TUI / print / RPC）都只用这个类。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from pathlib import Path

from knowcode import resources
from knowcode.abort import Aborted, AbortSignal
from knowcode.agent.explore import explore_tool
from knowcode.agent.loop import LoopConfig, run_loop
from knowcode.checkpoints import Checkpoints, UndoResult
from knowcode.compaction import compact, context_tokens, should_compact
from knowcode.config import EFFORTS, Config
from knowcode.extensions import load_extensions
from knowcode.knowledge import Knowledge, knowledge_tools
from knowcode.messages import Message, user
from knowcode.permissions import MODES, Decision, decide
from knowcode.providers import Provider, ProviderError, create_provider, resolve_model
from knowcode.session import Session
from knowcode.tools import Tool, ToolOutput, core_tools
from knowcode.tools.base import truncate_tail
from knowcode.tools.shell import run_command

# 返回 "once" / "session" / "deny"
Approver = Callable[[Tool, dict, Decision], Awaitable[str]]
VERIFY_TIMEOUT = 600


class Busy(Exception):
    pass


class Agent:
    def __init__(
        self,
        cwd: Path,
        home: Path,
        config: Config,
        session: Session,
        provider: Provider | None = None,
        trusted: bool = False,
        approve: Approver | None = None,
    ) -> None:
        self.cwd = cwd.resolve()
        self.home = home
        self.config = config
        self.trusted = trusted
        self.approve = approve
        self.model = resolve_model(config.model, config.providers)
        self._provider = provider
        self.effort = config.effort
        self.mode = config.mode
        self.listeners: list[Callable[[dict], None]] = []
        self.signal = AbortSignal()
        self.running = False
        self._steering: list[Message] = []
        self._follow_up: list[Message] = []
        self._allowed: set[str] = set()
        self._approval_lock = asyncio.Lock()
        self._unverified = False
        self._verify_left = 0
        self.knowledge = Knowledge(self.cwd)
        self.use_session(session)
        self._load_resources()

    # ---- 资源 ----

    def _load_resources(self) -> None:
        folders = [self.home / "extensions"] + ([self.cwd / ".knowcode" / "extensions"] if self.trusted else [])
        base = [*core_tools(), *knowledge_tools(self.knowledge), explore_tool(lambda: self)]
        self.extensions = load_extensions(folders, {t.name for t in base})
        self.tools: list[Tool] = base + self.extensions.tools
        self.skills = resources.load_skills(self.home, self.cwd, self.trusted)
        self.prompts = resources.load_prompts(self.home, self.cwd, self.trusted)
        self.instructions = resources.load_instructions(self.home, self.cwd, self.trusted)
        self.system = resources.build_system(self.cwd, self.tools, self.skills, self.instructions)

    def _ensure_env(self) -> None:
        """当前分支若是在另一套系统提示词 / 工具下产生的，插入 env 记录，之前的 thinking 便不再回传。"""
        content = self.system + json.dumps([t.spec() for t in self.tools], sort_keys=True)
        digest = hashlib.sha256(content.encode()).hexdigest()[:16]
        last = self.session.last("env")
        if not last or last["digest"] != digest:
            self.session.append("env", digest=digest)

    def use_session(self, session: Session) -> None:
        self._check_idle()
        self.session = session
        self.checkpoints = Checkpoints(session)
        self._unverified = False
        self._allowed.clear()

    @property
    def provider(self) -> Provider:
        # 延迟创建：没配 key 时仍能打开界面、切换模型
        if self._provider is None:
            self._provider = create_provider(self.model)
        return self._provider

    def set_model(self, name: str) -> None:
        self._check_idle()
        model = resolve_model(name, self.config.providers)
        self._provider = create_provider(model)
        self.model = model

    def set_effort(self, effort: str) -> None:
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
        self.effort = effort

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.mode = mode

    def _check_idle(self) -> None:
        if getattr(self, "running", False):
            raise Busy("Wait for the current run to finish, or abort it first")

    # ---- 事件 ----

    def emit(self, event: dict) -> None:
        if event["type"] == "message":
            self.session.append("message", message=event["message"])
        for listener in list(self.listeners):
            listener(event)

    # ---- 对话 ----

    def expand(self, text: str) -> str:
        """展开 /skill:名字 和提示词模板；不是模板时原样返回。"""
        if not text.startswith("/"):
            return text
        name, _, args = text[1:].partition(" ")
        if name.startswith("skill:"):
            skill = next((s for s in self.skills if s.name == name[6:]), None)
            if skill:
                body = skill.path.read_text("utf-8")
                return f'<skill name="{skill.name}" path="{skill.path}">\n{body}\n</skill>\n\n{args}'.strip()
        if name in self.prompts:
            return resources.expand_prompt(self.prompts[name], args)
        return text

    def steer(self, text: str) -> None:
        """中途插话：当前这一批工具跑完后立刻送达。"""
        self._steering.append(user(self.expand(text), "steer"))

    def follow_up(self, text: str) -> None:
        """排队：等当前任务全部做完再送达。"""
        self._follow_up.append(user(self.expand(text), "prompt"))

    def take_queue(self) -> list[str]:
        """取出尚未送达的消息，中止后放回输入框。"""
        texts = [m["content"] for m in self._steering + self._follow_up]
        self._steering.clear()
        self._follow_up.clear()
        return texts

    @property
    def queued(self) -> list[str]:
        return [m["content"] for m in self._steering + self._follow_up]

    def abort(self) -> None:
        self.signal.abort()

    async def prompt(self, text: str) -> Message | None:
        """发一条消息并运行到结束，返回最后一条 assistant 消息。"""
        self._check_idle()
        self.running = True
        self.signal = AbortSignal()
        self._verify_left = self.config.verify_rounds
        try:
            self._ensure_env()
            first = user(self.expand(text))
            if self.config.auto_compact and should_compact(self.session, self.model, self.system):
                try:
                    await self._auto_compact("threshold")
                except Aborted:
                    self.emit({"type": "message", "message": first})  # 提问不能丢，下次会接着回答
                    return None
            last = await self._run([first])
            if last and last.get("error_kind") == "overflow" and self.config.auto_compact:
                # 估算偏低或换了小窗口模型：压缩一次再继续，仍失败就如实报错
                try:
                    if await self._auto_compact("overflow"):
                        last = await self._run([])
                except Aborted:
                    pass
            return last
        finally:
            self.checkpoints.commit()
            self.running = False
            self.emit({"type": "idle"})

    async def _run(self, initial: list[Message]) -> Message | None:
        async def steering() -> list[Message]:
            if initial:
                taken = initial[:]
                initial.clear()
                return taken
            return [self._steering.pop(0)] if self._steering else []

        async def follow_up() -> list[Message]:
            if message := await self._verify():
                return [message]
            return [self._follow_up.pop(0)] if self._follow_up else []

        async def prepare() -> list[Message] | None:
            if self.config.auto_compact and should_compact(self.session, self.model, self.system):
                if await self._auto_compact("threshold"):
                    return self.session.context()
            return None

        async def turn_end(message: Message, results: list[Message]) -> None:
            if self.checkpoints.commit():
                self._unverified = True
            await self._fire("turn_end", {"message": message, "results": results})

        async def after(call: dict, output: ToolOutput) -> None:
            await self.extensions.fire("tool_result", {"tool": call["name"], "args": call["args"], "output": output})

        config = LoopConfig(
            provider=self.provider_or_error(),
            model=self.model,
            system=self.system,
            tools=self.tools,
            cwd=self.cwd,
            effort=self.effort,
            before_tool=self.check_permission,
            after_tool=after,
            before_write=self.checkpoints.before_write,
            on_turn_end=turn_end,
            prepare_turn=prepare,
            steering=steering,
            follow_up=follow_up,
            signal=self.signal,
        )
        messages = await run_loop(self.session.context(), config, self.emit)
        return next((m for m in reversed(messages) if m["role"] == "assistant"), None)

    def provider_or_error(self) -> Provider:
        """缺少 key 之类的问题也走正常的错误消息通道，提问仍会留在会话里。"""
        try:
            return self.provider
        except ProviderError as error:
            return _Broken(error)

    async def _fire(self, event: str, payload: dict) -> None:
        try:
            await self.extensions.fire(event, payload)
        except Exception as error:
            self.emit({"type": "notice", "text": f"Extension error in {event}: {type(error).__name__}: {error}"})

    # ---- 权限 ----

    async def check_permission(self, tool: Tool, args: dict, mode: str | None = None) -> str | None:
        """返回拦截原因；None 表示放行。扩展抛异常时由循环按拦截处理。"""
        if blocked := await self.extensions.fire("tool_call", {"tool": tool.name, "args": args}):
            return blocked
        decision = decide(tool.name, tool.risk, args, self.cwd, mode or self.mode)
        if decision.action == "allow" or (decision.remember and decision.remember in self._allowed):
            return None
        if decision.action == "deny":
            return decision.reason
        if self.approve is None:
            return f"{decision.reason}; needs approval, and there is no one to ask in this mode"
        # 并行的子 agent 可能同时请求确认，一次只弹一个
        async with self._approval_lock:
            if decision.remember and decision.remember in self._allowed:
                return None
            answer = await self.approve(tool, args, decision)
        if answer == "session" and decision.remember:
            self._allowed.add(decision.remember)
        return None if answer in ("once", "session") else "the user declined this action"

    # ---- 验证闭环 ----

    async def _verify(self) -> Message | None:
        """模型自称完成时，若改过文件就真的跑一遍验证命令；失败则把输出作为新消息送回去继续修。"""
        if not self.config.verify or not self._unverified or self.signal.aborted:
            return None
        self.emit({"type": "verify_start", "command": self.config.verify})
        code, output, _ = await self.signal.race(run_command(self.config.verify, self.cwd, VERIFY_TIMEOUT))
        if code == 0:
            self._unverified = False
            self.emit({"type": "verify_end", "ok": True, "output": output, "gave_up": False})
            return None
        gave_up = self._verify_left <= 0
        self.emit({"type": "verify_end", "ok": False, "output": output, "gave_up": gave_up})
        if gave_up:
            return None
        self._verify_left -= 1
        self._unverified = False  # 模型没有再改文件就不重复跑同一个必然失败的检查
        status = f"timed out after {VERIFY_TIMEOUT}s" if code is None else f"exited with code {code}"
        return user(
            f"Automatic check after your changes: `{self.config.verify}` {status}.\n\n"
            f"{truncate_tail(output, 200, 12_000).text}\n\n"
            "Fix the cause if your changes led to this. If it is unrelated or was already failing, say so instead of working around it.",
            "verify",
        )

    # ---- 压缩 ----

    async def _auto_compact(self, reason: str) -> bool:
        try:
            return await self._compact(reason)
        except ProviderError as error:
            self.emit({"type": "notice", "text": f"Automatic compaction failed: {error}"})
            return False

    async def _compact(self, reason: str, instructions: str = "") -> bool:
        self.emit({"type": "compact_start", "reason": reason})
        done = False
        try:
            done = await compact(self.session, self.provider, self.model, self.signal, instructions)
        finally:
            entry = self.session.last("compaction") if done else None
            self.emit({
                "type": "compact_end", "ok": done, "summary": entry["summary"] if entry else "",
                "before": entry["tokens_before"] if entry else 0,
                "after": context_tokens(self.session, self.system) if entry else 0,
            })  # fmt: skip
        return done

    async def compact_now(self, instructions: str = "") -> bool:
        self._check_idle()
        self.running, self.signal = True, AbortSignal()
        try:
            return await self._compact("manual", instructions)
        except Aborted:
            return False
        finally:
            self.running = False
            self.emit({"type": "idle"})

    async def user_shell(self, command: str, share: bool) -> str:
        """用户自己输入的 `!命令`。share 为真时把输出放进对话，供下一次提问参考。"""
        self._check_idle()
        self.running, self.signal = True, AbortSignal()
        try:
            code, output, _ = await self.signal.race(run_command(command, self.cwd, VERIFY_TIMEOUT))
            output = truncate_tail(output.rstrip("\n")).text + ("" if code == 0 else f"\n[exit code {code}]")
            if share:
                self._ensure_env()
                self.session.append("message", message=user(f"I ran `{command}`:\n\n{output or '(no output)'}", "shell"))
            return output
        except Aborted:
            return "[aborted]"
        finally:
            self.running = False
            self.emit({"type": "idle"})

    # ---- 时光机 ----

    def undo(self, force: bool = False) -> UndoResult | None:
        self._check_idle()
        self._unverified = False
        return self.checkpoints.undo(force)

    # ---- 状态 ----

    def stats(self) -> dict:
        used = context_tokens(self.session, self.system)
        return {
            **self.session.usage(),
            "context": used,
            "window": self.model.context_window,
            "percent": 100 * used / self.model.context_window,
        }


class _Broken:
    def __init__(self, error: ProviderError) -> None:
        self.error = error

    async def stream(self, request):  # noqa: ANN001
        raise self.error
        yield {}
