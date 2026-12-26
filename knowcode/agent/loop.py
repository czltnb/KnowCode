"""Agent 循环：整个项目的心脏。

结构沿用 Pi：
- 内层循环：调用模型 → 执行工具 → 取 steering 消息（用户中途插话）→ 再调用模型
- 外层循环：内层自然结束后取 follow-up 消息（排队的下一件事），有就继续
- 循环不认识会话、界面、权限，它们都通过 LoopConfig 里的回调接入

无论正常结束、出错还是被中止，循环都保证每个 tool_call 恰好对应一条 tool 结果，
否则下一次请求会被模型 API 拒绝。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from knowcode.abort import Aborted, AbortSignal
from knowcode.messages import Message, assistant, tool_calls, tool_result
from knowcode.providers.base import Model, Provider, ProviderError, Request
from knowcode.tools.base import Tool, ToolContext, ToolError, ToolOutput, validate

Emit = Callable[[dict], None]


async def _none(*_args: object) -> None:
    return None


async def _empty() -> list[Message]:
    return []


@dataclass
class LoopConfig:
    provider: Provider
    model: Model
    system: str
    tools: list[Tool]
    cwd: Path
    effort: str = "medium"
    max_tokens: int | None = None
    max_turns: int | None = None
    retries: int = 3
    retry_delay: float = 2.0
    # 返回字符串 = 拦截原因；返回 None = 放行。按调用顺序逐个执行，因此可以安全地弹出确认框。
    before_tool: Callable[[Tool, dict], Awaitable[str | None]] = _none
    after_tool: Callable[[dict, ToolOutput], Awaitable[None]] = _none
    before_write: Callable[[Path], None] = lambda path: None
    # 一轮彻底结束（工具结果都已入列）之后调用
    on_turn_end: Callable[[Message, list[Message]], Awaitable[None]] = _none
    # 下一次请求之前调用，可以返回替换后的上下文（用于压缩）
    prepare_turn: Callable[[], Awaitable[list[Message] | None]] = _none
    steering: Callable[[], Awaitable[list[Message]]] = _empty
    follow_up: Callable[[], Awaitable[list[Message]]] = _empty
    signal: AbortSignal = field(default_factory=AbortSignal)


async def run_loop(messages: list[Message], config: LoopConfig, emit: Emit) -> list[Message]:
    """messages 会被原地追加。返回本次运行新增的消息。"""
    new: list[Message] = []

    def push(message: Message) -> None:
        messages.append(message)
        new.append(message)
        emit({"type": "message", "message": message})

    emit({"type": "agent_start"})
    pending = await config.steering()
    turns = 0
    while True:
        more = True
        while more or pending:
            if turns:
                try:
                    prepared = await config.prepare_turn()
                except Aborted:
                    push(_aborted_message())
                    emit({"type": "agent_end", "messages": new})
                    return new
                if prepared is not None:
                    messages[:] = prepared
                # 压缩可能耗时很久，期间用户也许又说了话；已取到消息时不再取，避免一次塞进两条
                pending = pending or await config.steering()
            for message in pending:
                push(message)
            pending = []

            emit({"type": "turn_start"})
            reply = await _ask_model(messages, config, emit)
            push(reply)
            turns += 1
            if reply["stop"] in ("error", "aborted", "refusal"):
                await config.on_turn_end(reply, [])
                emit({"type": "turn_end", "message": reply})
                emit({"type": "agent_end", "messages": new})
                return new

            calls = tool_calls(reply)
            results: list[Message] = []
            terminate = False
            if calls:
                if reply["stop"] == "length":
                    # 输出被截断时，参数可能残缺却仍是合法 JSON，全部不执行
                    results = [
                        tool_result(c, "Not executed: the response hit the output limit, so the arguments may be cut off. "
                                       "Retry with smaller arguments.", True)
                        for c in calls
                    ]  # fmt: skip
                    for result in results:
                        emit({"type": "tool_end", "id": result["id"], "name": result["name"], "result": result})
                else:
                    results, terminate = await _run_tools(calls, config, emit)
                for result in results:
                    push(result)
            more = (bool(calls) and not terminate) or reply["stop"] == "pause"

            await config.on_turn_end(reply, results)
            emit({"type": "turn_end", "message": reply})
            if config.signal.aborted:
                emit({"type": "agent_end", "messages": new})
                return new
            if config.max_turns and turns >= config.max_turns:
                emit({"type": "notice", "text": f"Stopped after {turns} turns"})
                emit({"type": "agent_end", "messages": new})
                return new
            pending = await config.steering()

        try:
            pending = await config.follow_up()
        except Aborted:
            pending = []
        if not pending:
            break
    emit({"type": "agent_end", "messages": new})
    return new


def _aborted_message() -> Message:
    return assistant(stop="aborted", error="Aborted")


async def _ask_model(messages: list[Message], config: LoopConfig, emit: Emit) -> Message:
    request = Request(
        config.model, config.system, messages, [t.spec() for t in config.tools], config.effort, config.max_tokens
    )
    for attempt in range(config.retries + 1):
        partial: list[dict] = []

        async def consume(into: list[dict] = partial) -> Message:
            async for event in config.provider.stream(request):
                if event["type"] == "done":
                    return event["message"]
                if event["type"] in ("text", "thinking"):
                    if not into or into[-1]["type"] != event["type"]:
                        into.append({"type": event["type"], "text": ""})
                    into[-1]["text"] += event["delta"]
                emit({**event, "type": "stream_" + event["type"]})
            raise ProviderError("Stream ended without a result", "retryable")

        try:
            config.signal.check()
            return await config.signal.race(consume())
        except Aborted:
            # 保留已经说出来的文字；说到一半的工具调用没有执行，不保留
            return assistant(partial, "aborted", error="Aborted")
        except ProviderError as error:
            if error.kind != "retryable" or attempt == config.retries:
                return assistant(partial, "error", error=str(error), error_kind=error.kind)
            delay = config.retry_delay * 2**attempt
            emit({"type": "retry", "attempt": attempt + 1, "max": config.retries, "delay": delay, "error": str(error)})
            try:
                await config.signal.race(asyncio.sleep(delay))
            except Aborted:
                return _aborted_message()
        except Exception as error:  # provider 自身的缺陷不应丢掉整个会话
            return assistant(partial, "error", error=f"{type(error).__name__}: {error}", error_kind="fatal")
    raise AssertionError("unreachable")


async def _run_tools(calls: list[dict], config: LoopConfig, emit: Emit) -> tuple[list[Message], bool]:
    """先按顺序逐个检查（校验参数、权限确认），再并行执行，最后按原调用顺序返回结果。"""
    by_name = {t.name: t for t in config.tools}
    ready: list[tuple[dict, Tool, dict] | ToolOutput] = []
    for call in calls:
        # 权限提示和界面需要看到校验后的参数，所以先校验再广播
        try:
            tool = by_name.get(call["name"])
            if tool is None:
                raise ToolError(f"Unknown tool {call['name']!r}. Available: {', '.join(by_name)}")
            if "invalid" in call:
                raise ToolError(f"Arguments are not valid JSON: {call['invalid']}")
            args = validate(tool.schema, call["args"])
        except ToolError as error:
            emit({"type": "tool_start", "id": call["id"], "name": call["name"], "args": call["args"]})
            ready.append(ToolOutput(str(error), is_error=True))
            continue
        emit({"type": "tool_start", "id": call["id"], "name": call["name"], "args": args})
        try:
            config.signal.check()
            blocked = await config.signal.race(config.before_tool(tool, args))
        except Aborted:
            ready.append(ToolOutput("Aborted by the user", is_error=True))
            continue
        except Exception as error:  # 检查环节出错必须按拦截处理，不能放行
            blocked = f"permission check failed: {type(error).__name__}: {error}"
        ready.append(ToolOutput(f"Blocked: {blocked}", is_error=True) if blocked else (call, tool, args))

    async def execute(call: dict, item: tuple[dict, Tool, dict] | ToolOutput) -> ToolOutput:
        output = item if isinstance(item, ToolOutput) else await _run_one(*item, config, emit)
        try:
            await config.after_tool(call, output)
        except Exception as error:
            output = replace(output, content=f"{output.content}\n\n[after_tool hook failed: {error}]")
        result = tool_result(call, output.content, output.is_error, output.details)
        emit({"type": "tool_end", "id": call["id"], "name": call["name"], "result": result})
        return output

    pairs = list(zip(calls, ready, strict=True))
    if any(not isinstance(item, ToolOutput) and item[1].sequential for item in ready):
        outputs = [await execute(call, item) for call, item in pairs]
    else:
        outputs = await asyncio.gather(*(execute(call, item) for call, item in pairs))
    results = [tool_result(c, o.content, o.is_error, o.details) for c, o in zip(calls, outputs, strict=True)]
    return results, all(o.terminate for o in outputs)


async def _run_one(call: dict, tool: Tool, args: dict, config: LoopConfig, emit: Emit) -> ToolOutput:
    context = ToolContext(
        cwd=config.cwd,
        call_id=call["id"],
        update=lambda text: emit({"type": "tool_update", "id": call["id"], "name": call["name"], "text": text}),
        before_write=config.before_write,
    )
    try:
        config.signal.check()
        return await config.signal.race(tool.run(args, context))
    except Aborted:
        return ToolOutput("Aborted by the user", is_error=True)
    except ToolError as error:
        return ToolOutput(str(error), is_error=True)
    except Exception as error:
        return ToolOutput(f"{type(error).__name__}: {error}", is_error=True)
