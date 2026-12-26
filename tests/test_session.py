import json
import os
import stat

import pytest

from knowcode.compaction import context_tokens, estimate_text, find_cut
from knowcode.messages import assistant, text_of, user
from knowcode.providers.base import ProviderError
from knowcode.providers.faux import call, say
from knowcode.session import Session, list_sessions


def texts(session):
    return [text_of(m) for m in session.context()]


def add(session, *messages):
    return [session.append("message", message=m)["id"] for m in messages]


def test_branching_and_reopening(home, project):
    s = Session.create(home, project)
    first = add(s, user("a"), say("b"), user("c"), say("d"))
    s.move_to(first[1])
    add(s, user("e"))
    assert texts(s) == ["a", "b", "e"]
    again = Session.open(s.path)
    assert texts(again) == ["a", "b", "e"] and len(again.children(first[1])) == 2
    again.move_to(first[3])
    assert texts(Session.open(s.path)) == ["a", "b", "c", "d"]  # 指针移动本身也会持久化
    assert stat.S_IMODE(os.stat(s.path).st_mode) == 0o600
    assert list_sessions(home, project)[0].title == "a"


def test_torn_last_line_is_recovered(home, project):
    s = Session.create(home, project)
    add(s, user("a"), say("b"))
    with open(s.path, "a") as f:
        f.write('{"type": "message", "id": "x", "par')
    s = Session.open(s.path)
    assert texts(s) == ["a", "b"]
    add(s, user("c"))
    assert texts(Session.open(s.path)) == ["a", "b", "c"]


def test_open_rejects_other_files(tmp_path):
    (tmp_path / "x").write_text("hello\n")
    with pytest.raises(ValueError):
        Session.open(tmp_path / "x")


def test_missing_tool_results_are_healed(home, project):
    s = Session.create(home, project, persist=False)
    step = call(("ls", {}), ("ls", {}))
    add(s, user("a"), step, {"role": "tool", "id": step["blocks"][1]["id"], "name": "ls", "content": "ok", "is_error": False, "details": {}}, user("b"))
    context = s.context()
    assert [m["role"] for m in context] == ["user", "assistant", "tool", "tool", "user"]
    assert {m["id"] for m in context[2:4]} == {b["id"] for b in step["blocks"]}


def test_thinking_is_dropped_only_before_a_prefix_change(home, project):
    s = Session.create(home, project, persist=False)
    s.append("env", digest="1")
    add(s, user("a"), say("b"))
    assert not s.context()[1].get("strip_thinking")
    s.append("env", digest="2")
    add(s, user("c"), say("d"))
    assert [bool(m.get("strip_thinking")) for m in s.context()] == [False, True, False, False]


def test_estimate_counts_cjk_heavier():
    assert estimate_text("abcd" * 10) == 10 and estimate_text("中文" * 10) == 20


def test_cut_never_lands_on_a_tool_result(home, project):
    s = Session.create(home, project, persist=False)
    for i in range(6):
        step = call(("ls", {}))
        add(s, user(f"q{i} " + "x" * 400), step, {"role": "tool", "id": step["blocks"][0]["id"], "name": "ls", "content": "y" * 400, "is_error": False, "details": {}}, say("z" * 400))
    path = s.path_to()
    for keep in range(1, 2000, 37):
        cut = find_cut(path, keep)
        assert cut is None or path[cut]["message"]["role"] != "tool"


async def test_automatic_compaction_keeps_recent_messages(make_agent):
    agent = make_agent([say("old answer", input=1500), say("SUMMARY ONE"), say("after")])
    await agent.prompt("old question " + "x" * 4000)
    agent.model = type(agent.model)("faux", "demo", context_window=1200)
    await agent.prompt("new question")
    context = agent.session.context()
    assert context[0]["role"] == "summary" and "SUMMARY ONE" in context[0]["content"]
    assert text_of(context[-1]) == "after"
    assert "old question" in agent.provider.requests[1].messages[0]["content"]  # 摘要请求包含被压缩的原文
    assert len([e for e in agent.session.entries.values() if e["type"] == "message"]) == 4  # 历史没有删除


async def test_second_compaction_updates_the_first_summary(make_agent):
    agent = make_agent([say("a" * 3000), say("S1"), say("b" * 3000), say("S2")])
    agent.model = type(agent.model)("faux", "demo", context_window=2000)
    agent.config.auto_compact = False
    await agent.prompt("q1")
    assert await agent.compact_now()
    await agent.prompt("q2")
    assert await agent.compact_now()
    request = agent.provider.requests[-1].messages[0]["content"]
    assert "<earlier-notes>\nS1" in request and "Update the earlier notes" in request
    assert "S2" in agent.session.context()[0]["content"]


async def test_failed_summary_leaves_the_session_untouched(make_agent):
    agent = make_agent([say("a" * 3000), {**say("half"), "stop": "length"}])
    agent.model = type(agent.model)("faux", "demo", context_window=2000)
    agent.config.auto_compact = False
    await agent.prompt("q1")
    before = agent.session.context()
    with pytest.raises(ProviderError, match="Compaction failed"):
        await agent.compact_now()
    assert agent.session.context() == before and not agent.running


async def test_overflow_compacts_once_and_continues(make_agent):
    overflow = ProviderError("prompt is too long", "overflow")
    agent = make_agent([say("a" * 400), overflow, say("NOTES"), say("recovered")])
    agent.model = type(agent.model)("faux", "demo", context_window=400)
    agent.config.auto_compact = False
    await agent.prompt("q1")
    agent.config.auto_compact = True
    agent.model = type(agent.model)("faux", "demo", context_window=100_000)
    import knowcode.compaction as c

    keep, c.KEEP_RECENT = c.KEEP_RECENT, 1
    try:
        last = await agent.prompt("q2")
    finally:
        c.KEEP_RECENT = keep
    assert text_of(last) == "recovered"
    assert [m["role"] for m in agent.provider.requests[-1].messages][:2] == ["summary", "user"]


def test_context_tokens_uses_reported_usage(home, project):
    s = Session.create(home, project, persist=False)
    add(s, user("a"), say("b", input=900, output=100), user("x" * 400))
    assert context_tokens(s) == 1000 + 108
    add(s, assistant(stop="error"))
    assert context_tokens(s) > 1000


def test_session_file_is_plain_jsonl(home, project):
    s = Session.create(home, project)
    add(s, user("你好"))
    lines = [json.loads(x) for x in s.path.read_text("utf-8").splitlines()]
    assert [x["type"] for x in lines] == ["session", "message"] and "你好" in s.path.read_text("utf-8")
