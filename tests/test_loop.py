import asyncio

import pytest

from knowcode.agent.loop import LoopConfig, run_loop
from knowcode.messages import assistant, text_of, user
from knowcode.providers.base import Model, ProviderError
from knowcode.providers.faux import FauxProvider, call, say
from knowcode.tools.base import Tool, ToolError, ToolOutput, params

MODEL = Model("faux", "demo")


def tool(name, run, **options):
    return Tool(name, name, params([], n={"type": "integer"}), run, **options)


def config(steps, tools, tmp_path, **options):
    return LoopConfig(FauxProvider(steps), MODEL, "sys", tools, tmp_path, retry_delay=0.001, **options)


async def go(cfg, events=None):
    messages = [user("hi")]
    await run_loop(messages, cfg, (events if events is not None else []).append)
    return messages


def assert_paired(messages):
    """每个 tool_call 恰好对应一条结果，且紧跟其后、顺序一致。"""
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and m["stop"] not in ("error", "aborted", "refusal"):
            ids = [b["id"] for b in m["blocks"] if b["type"] == "tool_call"]
            assert [r["id"] for r in messages[i + 1 : i + 1 + len(ids)]] == ids


async def test_parallel_execution_keeps_call_order(tmp_path):
    finished = []

    async def run(args, ctx):
        await asyncio.sleep(0.05 if args["n"] == 1 else 0)
        finished.append(args["n"])
        return ToolOutput(str(args["n"]))

    messages = await go(config([call(("t", {"n": 1}), ("t", {"n": 2})), say("done")], [tool("t", run)], tmp_path))
    assert finished == [2, 1]  # 确实并行
    assert [m["content"] for m in messages if m["role"] == "tool"] == ["1", "2"]
    assert_paired(messages)


async def test_one_sequential_tool_serialises_the_batch(tmp_path):
    active, peak = 0, 0

    async def run(args, ctx):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return ToolOutput("ok")

    tools = [tool("a", run), tool("b", run, sequential=True)]
    await go(config([call(("a", {}), ("b", {}), ("a", {})), say("done")], tools, tmp_path))
    assert peak == 1


async def test_failures_become_error_results_and_do_not_stop_siblings(tmp_path):
    async def bad(args, ctx):
        raise ToolError("nope")

    async def crash(args, ctx):
        raise RuntimeError("bug")

    async def ok(args, ctx):
        return ToolOutput("fine")

    step = call(("bad", {}), ("crash", {}), ("missing", {}), ("ok", {"n": "x"}), ("ok", {"zzz": 1}), ("ok", {}))
    messages = await go(config([step, say("done")], [tool("bad", bad), tool("crash", crash), tool("ok", ok)], tmp_path))
    results = [m for m in messages if m["role"] == "tool"]
    assert [r["is_error"] for r in results] == [True] * 5 + [False]
    assert "nope" in results[0]["content"] and "RuntimeError: bug" in results[1]["content"]
    assert "Unknown tool" in results[2]["content"]
    assert_paired(messages)


async def test_truncated_reply_never_executes_tools(tmp_path):
    ran = []

    async def run(args, ctx):
        ran.append(1)
        return ToolOutput("x")

    cut = {**call(("t", {})), "stop": "length"}
    messages = await go(config([cut, say("done")], [tool("t", run)], tmp_path))
    assert not ran
    assert messages[2]["is_error"] and "output limit" in messages[2]["content"]


async def test_steering_arrives_after_the_batch_and_follow_up_after_the_end(tmp_path):
    steer, later = [user("steer", "steer")], [user("later")]

    async def run(args, ctx):
        return ToolOutput("r")

    async def steering():
        # 首次轮询发生在第一次请求之前，模拟工具执行期间才插话
        return [steer.pop()] if steer and len(provider.requests) == 1 else []

    async def follow_up():
        return [later.pop()] if later else []

    cfg = config([call(("t", {})), say("a"), say("b")], [tool("t", run)], tmp_path, steering=steering, follow_up=follow_up)
    provider = cfg.provider
    messages = await go(cfg)
    assert [m["role"] + ":" + text_of(m) for m in messages] == [
        "user:hi", "assistant:", "tool:r", "user:steer", "assistant:a", "user:later", "assistant:b",
    ]  # fmt: skip


async def test_retry_then_success_and_no_retry_on_auth(tmp_path):
    events = []
    messages = await go(config([ProviderError("busy", "retryable"), say("ok")], [], tmp_path), events)
    assert text_of(messages[-1]) == "ok" and [e["type"] for e in events].count("retry") == 1

    cfg = config([ProviderError("bad key", "auth"), say("never")], [], tmp_path)
    messages = await go(cfg)
    assert messages[-1]["stop"] == "error" and len(cfg.provider.requests) == 1


async def test_gives_up_after_retry_limit(tmp_path):
    cfg = config([ProviderError("busy", "retryable")] * 9, [], tmp_path)
    messages = await go(cfg)
    assert messages[-1]["error"] == "busy" and len(cfg.provider.requests) == 4


async def test_abort_during_tools_leaves_a_valid_transcript(tmp_path):
    cleaned = []

    async def slow(args, ctx):
        try:
            await asyncio.sleep(30)
        finally:
            cleaned.append(1)

    async def fast(args, ctx):
        return ToolOutput("fast")

    cfg = config([call(("slow", {}), ("fast", {})), say("never")], [tool("slow", slow), tool("fast", fast)], tmp_path)
    asyncio.get_running_loop().call_later(0.05, cfg.signal.abort)
    messages = await asyncio.wait_for(go(cfg), 2)
    assert cleaned and len(cfg.provider.requests) == 1
    assert [m["content"] for m in messages if m["role"] == "tool"] == ["Aborted by the user", "fast"]
    assert_paired(messages)


async def test_abort_while_streaming_keeps_partial_text(tmp_path):
    cfg = config([say("x" * 600)], [], tmp_path)
    cfg.provider.delay = 0.01
    asyncio.get_running_loop().call_later(0.1, cfg.signal.abort)
    messages = await asyncio.wait_for(go(cfg), 2)
    assert messages[-1]["stop"] == "aborted" and 0 < len(text_of(messages[-1])) < 600


async def test_failing_permission_hook_blocks(tmp_path):
    ran = []

    async def run(args, ctx):
        ran.append(1)
        return ToolOutput("x")

    async def before(tool, args):
        raise RuntimeError("hook bug")

    messages = await go(config([call(("t", {})), say("done")], [tool("t", run)], tmp_path, before_tool=before))
    assert not ran and "permission check failed" in messages[2]["content"]


async def test_pause_continues_and_refusal_stops(tmp_path):
    cfg = config([assistant([{"type": "text", "text": "part"}], "pause"), say("rest")], [], tmp_path)
    assert text_of((await go(cfg))[-1]) == "rest"
    refused = {**call(("t", {})), "stop": "refusal"}
    messages = await go(config([refused, say("never")], [], tmp_path))
    assert len(messages) == 2


@pytest.mark.parametrize("terminate,requests", [((True, True), 1), ((True, False), 2)])
async def test_terminate_needs_the_whole_batch(tmp_path, terminate, requests):
    async def run(args, ctx):
        return ToolOutput("x", terminate=terminate[args["n"]])

    cfg = config([call(("t", {"n": 0}), ("t", {"n": 1})), say("more")], [tool("t", run)], tmp_path)
    await go(cfg)
    assert len(cfg.provider.requests) == requests
