"""用真实 SDK 对着本地假服务发请求，检查报文格式和流解析。不访问网络。"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic
import pytest

from knowcode.messages import assistant, summary, text_of, tool_result, user
from knowcode.providers import ProviderError, Request, resolve_model
from knowcode.providers.claude import ClaudeProvider, to_claude
from knowcode.providers.openai_compat import OpenAICompatProvider, to_openai

TOOL = {"name": "ls", "description": "list", "schema": {"type": "object", "properties": {}}}


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state.requests.append((self.path, dict(self.headers), body))
            status, payload = state.replies.pop(0)
            self.send_response(status)
            self.send_header("content-type", "text/event-stream" if status == 200 else "application/json")
            self.end_headers()
            self.wfile.write(payload.encode())

        def log_message(self, *args):
            pass

    class State:
        requests: list = []
        replies: list = []

    state = State()
    state.requests, state.replies = [], []
    http = HTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{http.server_port}"
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield state
    http.shutdown()
    http.server_close()


def claude_stream(blocks, stop="tool_use"):
    events = [{"type": "message_start", "message": {
        "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": [], "stop_reason": None,
        "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}}}]  # fmt: skip
    for i, (start, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": i, "content_block": start})
        events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": i})
    events.append({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 30}})
    events.append({"type": "message_stop"})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


THINK = ({"type": "thinking", "thinking": "", "signature": ""}, [{"type": "thinking_delta", "thinking": "hmm"}, {"type": "signature_delta", "signature": "SIG"}])
TEXT = ({"type": "text", "text": ""}, [{"type": "text_delta", "text": "he"}, {"type": "text_delta", "text": "llo"}])
CALL = ({"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}}, [{"type": "input_json_delta", "partial_json": '{"path": '}, {"type": "input_json_delta", "partial_json": '"."}'}])


async def collect(provider, request):
    events = [e async for e in provider.stream(request)]
    return events, events[-1]["message"]


def claude(server):
    return ClaudeProvider(anthropic.AsyncAnthropic(api_key="test", base_url=server.url, max_retries=0))


async def test_claude_round_trip(server):
    server.replies = [(200, claude_stream([THINK, TEXT, CALL])), (200, claude_stream([TEXT], "end_turn"))]
    model = resolve_model("claude-opus-5-6")
    history = [user("hi")]
    events, message = await collect(claude(server), Request(model, "SYS", history, [TOOL], "high"))
    assert [e["type"] for e in events] == ["thinking", "text", "text", "tool_start", "done"]
    assert text_of(message) == "hello" and message["stop"] == "tool_use"
    assert message["blocks"][-1] == {"type": "tool_call", "id": "toolu_1", "name": "ls", "args": {"path": "."}}
    assert message["usage"]["cost"] == pytest.approx((10 * 4 + 30 * 20 + 100 * 0.2 + 20 * 5) / 1e6)

    path, headers, body = server.requests[0]
    assert path.startswith("/v1/messages") and "server-side-fallback" in headers["anthropic-beta"]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"} and body["output_config"] == {"effort": "high"}
    assert body["tools"][0]["eager_input_streaming"] is True and body["fallbacks"] == "default" and body["stream"] is True

    history += [message, tool_result(message["blocks"][-1], "files"), user("and?", "steer")]
    await collect(claude(server), Request(model, "SYS", history, [TOOL], "high"))
    second = server.requests[1][2]
    # 前缀逐字节不变，缓存和 thinking 校验才成立
    assert second["messages"][0] == body["messages"][0] and second["system"] == body["system"] and second["tools"] == body["tools"]
    assert second["messages"][1]["content"][0]["signature"] == "SIG"
    assert [b["type"] for b in second["messages"][2]["content"]] == ["tool_result", "text"]


@pytest.mark.parametrize(
    "status,message,kind",
    [(400, "prompt is too long: 9 > 8", "overflow"), (400, "bad field", "fatal"), (401, "no", "auth"), (429, "slow", "retryable"), (529, "Overloaded", "retryable")],
)
async def test_claude_errors(server, status, message, kind):
    server.replies = [(status, json.dumps({"type": "error", "error": {"type": "x", "message": message}}))]
    with pytest.raises(ProviderError) as caught:
        await collect(claude(server), Request(resolve_model("claude-opus-5-6"), "S", [user("hi")]))
    assert caught.value.kind == kind


async def test_claude_refusal_is_not_replayed(server):
    server.replies = [(200, claude_stream([TEXT], "refusal"))]
    _, message = await collect(claude(server), Request(resolve_model("claude-opus-5-6"), "S", [user("hi")]))
    assert message["stop"] == "refusal" and "declined" in message["error"]
    assert to_claude([user("a"), message, user("b")]) == [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]


async def test_claude_without_credentials(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    with pytest.raises(ProviderError) as caught:
        await collect(ClaudeProvider(), Request(resolve_model("claude-opus-5-6"), "S", [user("hi")]))
    assert caught.value.kind == "auth"


def test_strip_thinking_and_fallback_boundary():
    from knowcode.providers.claude import replayable

    think, text, use = {"type": "thinking", "thinking": "t", "signature": "s"}, {"type": "text", "text": "x"}, {"type": "tool_use", "id": "1", "name": "ls", "input": {}}
    assert replayable([think, text, use, {"type": "fallback"}, think, text]) == [text, {"type": "fallback"}, think, text]
    message = {**assistant(), "provider": "anthropic", "raw": [think, text], "strip_thinking": True}
    assert to_claude([user("a"), message])[1]["content"] == [text]
    assert "<summary>" in to_claude([summary("S")])[0]["content"][0]["text"]


def test_foreign_history_converts_to_claude():
    other = assistant([{"type": "thinking", "text": "t"}, {"type": "tool_call", "id": "call:1", "name": "ls", "args": {}}], "tool_use", provider="deepseek")
    out = to_claude([user("a"), other, tool_result(other["blocks"][1], "")])
    assert out[1]["content"] == [{"type": "tool_use", "id": "call_1", "name": "ls", "input": {}}]
    assert out[2]["content"][0]["tool_use_id"] == "call_1" and out[2]["content"][0]["content"]


def sse(*chunks):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def compat(server, monkeypatch):
    monkeypatch.setenv("KEY", "k")
    model = resolve_model("mine/m1", {"mine": {"base_url": server.url, "api_key_env": "KEY", "options": {"echo_reasoning": True}}})
    return model, OpenAICompatProvider(model)


async def test_openai_compatible_stream(server, monkeypatch):
    model, provider = compat(server, monkeypatch)
    delta = lambda d, finish=None: {"choices": [{"index": 0, "delta": d, "finish_reason": finish}]}  # noqa: E731
    server.replies = [(200, sse(
        delta({"reasoning_content": "hmm"}), delta({"content": "hi"}),
        delta({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "ls", "arguments": '{"pa'}}]}),
        delta({"tool_calls": [{"index": 1, "id": "c2", "function": {"name": "ls", "arguments": "{oops"}}]}),
        delta({"tool_calls": [{"index": 0, "function": {"arguments": 'th": "."}'}}]}), delta({}, "tool_calls"),
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 60}}},
    ))]  # fmt: skip
    _, message = await collect(provider, Request(model, "S", [user("q")], [TOOL]))
    calls = [b for b in message["blocks"] if b["type"] == "tool_call"]
    assert calls[0]["args"] == {"path": "."} and calls[1]["invalid"] == "{oops"
    assert (message["usage"]["input"], message["usage"]["cache_read"], message["usage"]["output"]) == (40, 60, 7)
    path, headers, body = server.requests[0]
    assert path == "/chat/completions" and headers["authorization"] == "Bearer k" and body["tools"][0]["function"]["name"] == "ls"
    replay = to_openai([message, tool_result(calls[0], "x", True)], True)
    assert replay[0]["reasoning_content"] == "hmm" and replay[1] == {"role": "tool", "tool_call_id": "c1", "content": "Error: x"}


async def test_openai_compatible_failures(server, monkeypatch):
    model, provider = compat(server, monkeypatch)
    server.replies = [(400, "maximum context length is 8"), (503, "down"), (200, sse({"choices": [{"delta": {"content": "x"}}]}))]
    kinds = []
    for _ in range(3):
        with pytest.raises(ProviderError) as caught:
            await collect(provider, Request(model, "S", [user("q")]))
        kinds.append(caught.value.kind)
    assert kinds == ["overflow", "retryable", "retryable"]  # 最后一种：流在结束标志前断开


def test_model_names():
    assert resolve_model("anthropic/claude-sonnet-5-6").price and resolve_model("deepseek/any-id").id == "any-id"
    for bad in ("nope", "nobody/x", "openai/"):
        with pytest.raises(ProviderError):
            resolve_model(bad)
