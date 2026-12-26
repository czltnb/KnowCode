import asyncio

import pytest

from knowcode.messages import text_of
from knowcode.providers.faux import call, say
from knowcode.runtime import Busy


def results(agent):
    return [m for m in agent.session.context() if m["role"] == "tool"]


def edit(path, old, new):
    return ("edit", {"path": path, "edits": [{"old": old, "new": new}]})


async def test_real_edit_through_the_whole_stack(make_agent, project):
    (project / "a.py").write_text("x = 1\n")
    agent = make_agent([call(("read", {"path": "a.py"})), call(edit("a.py", "1", "2")), say("done")])
    assert text_of(await agent.prompt("bump")) == "done"
    assert (project / "a.py").read_text() == "x = 2\n"
    assert "+x = 2" in results(agent)[1]["details"]["diff"]


# ---- 权限 ----


async def test_plan_mode_blocks_changes_without_changing_the_tool_list(make_agent, project):
    agent = make_agent([call(("write", {"path": "a", "content": "x"}), ("bash", {"command": "touch b"})), say("ok"), say("ok")], mode="plan")
    await agent.prompt("go")
    assert not (project / "a").exists() and not (project / "b").exists()
    assert all("read-only" in r["content"] or "plan mode" in r["content"] for r in results(agent))
    agent.set_mode("auto")
    await agent.prompt("again")
    first, last = agent.provider.requests[0], agent.provider.requests[-1]
    assert first.tools == last.tools and first.system == last.system  # 前缀不变，缓存才有效


async def test_approval_answers(make_agent, project):
    asked = []
    answers = iter(["deny", "once", "session"])

    async def approve(tool, args, decision):
        asked.append(args["path"])
        return next(answers)

    steps = [call(*[("write", {"path": f"f{i}", "content": "x"}) for i in range(5)]), say("ok")]
    agent = make_agent(steps, approve=approve, mode="ask")
    await agent.prompt("go")
    assert asked == ["f0", "f1", "f2"]  # 选了「本会话允许」之后不再询问
    assert sorted(p.name for p in project.glob("f*")) == ["f1", "f2", "f3", "f4"]
    assert "declined" in results(agent)[0]["content"]


async def test_no_approver_means_refusal(make_agent, project):
    agent = make_agent([call(("bash", {"command": "touch x"})), say("ok")], mode="ask")
    await agent.prompt("go")
    assert not (project / "x").exists() and "no one to ask" in results(agent)[0]["content"]


# ---- 时光机 ----


async def test_undo_restores_files_and_conversation(make_agent, project):
    (project / "a").write_bytes(b"one\r\n")
    steps = [say("hi"), call(edit("a", "one", "two"), ("write", {"path": "new/b", "content": "n"})), call(edit("a", "two", "three")), say("done")]
    agent = make_agent(steps)
    await agent.prompt("first")
    await agent.prompt("second")
    assert (project / "a").read_bytes() == b"three\r\n"
    result = agent.undo()
    assert result.prompt == "second" and not result.conflicts
    assert (project / "a").read_bytes() == b"one\r\n" and not (project / "new/b").exists()
    assert [text_of(m) for m in agent.session.context()] == ["first", "hi"]
    assert agent.undo().prompt == "first" and agent.undo() is None


async def test_undo_refuses_to_clobber_outside_changes(make_agent, project):
    (project / "a").write_text("one")
    agent = make_agent([call(edit("a", "one", "two")), say("done")])
    await agent.prompt("go")
    (project / "a").write_text("edited by hand")
    assert agent.undo().conflicts == [str(project / "a")]
    assert (project / "a").read_text() == "edited by hand" and agent.session.context()
    agent.undo(force=True)
    assert (project / "a").read_text() == "one"


async def test_undo_survives_a_restart(make_agent, project):
    from knowcode.session import Session

    (project / "a").write_text("one")
    agent = make_agent([call(edit("a", "one", "two")), say("done")])
    await agent.prompt("go")
    agent.use_session(Session.open(agent.session.path))
    agent.undo()
    assert (project / "a").read_text() == "one"


# ---- 验证闭环 ----


async def test_verify_feeds_failure_back_until_it_passes(make_agent, project):
    steps = [call(("write", {"path": "a", "content": "bad"})), say("done"), call(("write", {"path": "a", "content": "good"})), say("fixed")]
    agent = make_agent(steps, verify="grep good a || { echo WANT_GOOD; exit 1; }")
    assert text_of(await agent.prompt("go")) == "fixed"
    checks = [m for m in agent.session.context() if m.get("kind") == "verify"]
    assert len(checks) == 1 and "WANT_GOOD" in checks[0]["content"]
    assert [e["ok"] for e in agent.events if e["type"] == "verify_end"] == [False, True]


async def test_verify_is_bounded_and_skipped_without_changes(make_agent):
    steps = [say("nothing changed")]
    for i in range(5):
        steps += [call(("write", {"path": "a", "content": str(i)})), say("try")]
    agent = make_agent(steps, verify="false", verify_rounds=2)
    await agent.prompt("question")
    assert not [e for e in agent.events if e["type"] == "verify_start"]
    await agent.prompt("go")
    ends = [e for e in agent.events if e["type"] == "verify_end"]
    assert [e["gave_up"] for e in ends] == [False, False, True]


# ---- 子 agent ----


async def test_explore_is_isolated_and_read_only(make_agent, project):
    (project / "a.py").write_text("SECRET_SAUCE = 1\n")
    steps = [
        call(("explore", {"question": "where?"})),
        call(("grep", {"pattern": "SECRET"}), ("write", {"path": "x", "content": "x"}), input=50),
        say("a.py:1 defines it", input=70, output=5),
        say("found"),
    ]
    agent = make_agent(steps)
    await agent.prompt("go")
    assert results(agent)[0]["content"] == "a.py:1 defines it"
    child = agent.provider.requests[1]
    assert {t["name"] for t in child.tools} == {"read", "grep", "find", "ls", "codemap"} and len(child.messages) == 1
    assert not (project / "x").exists()
    assert len(agent.session.context()) == 4  # 子 agent 的过程没有进入主对话
    assert agent.session.usage()["input"] == 120  # 但用量照样计入


# ---- 排队、中止、并发 ----


async def test_steer_and_follow_up_while_running(make_agent):
    agent = make_agent([call(("bash", {"command": "sleep 0.3"})), say("a"), say("b")])
    run = asyncio.ensure_future(agent.prompt("go"))
    await asyncio.sleep(0.1)
    agent.follow_up("later")
    agent.steer("now")
    with pytest.raises(Busy):
        await agent.prompt("second")
    with pytest.raises(Busy):
        agent.undo()
    await run
    assert [text_of(m) for m in agent.session.context() if m["role"] == "user"] == ["go", "now", "later"]


async def test_abort_then_continue(make_agent):
    agent = make_agent([call(("bash", {"command": "sleep 30"})), say("fine")])
    asyncio.get_running_loop().call_later(0.2, agent.abort)
    await asyncio.wait_for(agent.prompt("go"), 3)
    assert not agent.running and results(agent)[0]["is_error"]
    assert text_of(await agent.prompt("next")) == "fine"


# ---- 扩展、信任、模板 ----

EXTENSION = """
def register(api):
    @api.on("tool_call")
    def guard(event):
        if event["tool"] == "bash" and "forbidden" in event["args"]["command"]:
            return "house rule"

    async def run(args, ctx):
        from knowcode.tools import ToolOutput
        return ToolOutput("pong " + args["x"])

    api.tool("ping", "Ping", {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}, run)
"""


async def test_project_extensions_need_trust(make_agent, project):
    folder = project / ".knowcode" / "extensions"
    folder.mkdir(parents=True)
    (folder / "ext.py").write_text(EXTENSION)
    (folder / "broken.py").write_text("def register(api):\n    api.on('tool_call')(print)\n    raise RuntimeError('x')\n")
    (project / "AGENTS.md").write_text("PROJECT RULES")
    plain = make_agent([])
    assert "ping" not in {t.name for t in plain.tools} and "PROJECT RULES" not in plain.system
    agent = make_agent([call(("ping", {"x": "1"}), ("bash", {"command": "echo forbidden"})), say("ok")], trusted=True)
    assert "PROJECT RULES" in agent.system
    assert len(agent.extensions.errors) == 1 and len(agent.extensions.handlers["tool_call"]) == 1
    await agent.prompt("go")
    assert [r["content"] for r in results(agent)] == ["pong 1", "Blocked: house rule"]


async def test_skills_and_prompt_templates(make_agent, home):
    (home / "skills" / "tidy").mkdir(parents=True)
    (home / "skills" / "tidy" / "SKILL.md").write_text("---\nname: tidy\ndescription: Tidy things\n---\nDo the tidying.")
    (home / "prompts").mkdir()
    (home / "prompts" / "fix.md").write_text("Fix this: $ARGUMENTS")
    agent = make_agent([say("ok")])
    assert "tidy: Tidy things" in agent.system
    assert agent.expand("/fix the bug") == "Fix this: the bug"
    assert "Do the tidying." in agent.expand("/skill:tidy now") and agent.expand("/nope x") == "/nope x"


async def test_missing_key_is_reported_not_raised(make_agent, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    agent = make_agent([])
    agent.config.model = "deepseek/some-model"
    from knowcode.providers import resolve_model

    agent.model, agent._provider = resolve_model("deepseek/some-model"), None
    last = await agent.prompt("hi")
    assert last["stop"] == "error" and "DEEPSEEK_API_KEY" in last["error"]
