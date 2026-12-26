import json
import os
import subprocess
import sys

import pytest

from knowcode.config import Config, ConfigError, load_config


def cli(project, home, *args, stdin=""):
    env = {**os.environ, "KNOWCODE_HOME": str(home)}
    return subprocess.run([sys.executable, "-m", "knowcode", *args], cwd=project, env=env, input=stdin, capture_output=True, text=True, timeout=30)


def test_print_json_and_continue(project, home):
    (project / "a.py").write_text("def hello(): ...\n")
    done = cli(project, home, "-m", "faux/demo", "-p", "look around")
    assert done.returncode == 0 and "offline demo model" in done.stdout, done.stderr
    done = cli(project, home, "-m", "faux/demo", "-c", "--json", stdin="again")
    events = [json.loads(line) for line in done.stdout.splitlines()]
    assert events[-1]["type"] == "idle" and {"tool_start", "tool_end", "message"} <= {e["type"] for e in events}
    assert len(list((home / "sessions").glob("*/*.jsonl"))) == 1  # -c 续写同一个会话


def test_untrusted_folder_is_reported(project, home):
    (project / "AGENTS.md").write_text("x")
    assert "Ignoring untrusted AGENTS.md" in cli(project, home, "-m", "faux/demo", "-p", "x").stderr
    assert "untrusted" not in cli(project, home, "-m", "faux/demo", "--trust", "-p", "x").stderr


def test_bad_input_exits_cleanly(project, home):
    for args in (["-p"], ["-p", "x", "-m", "nope"], ["hello"]):
        done = cli(project, home, *args)
        assert done.returncode == 1 and done.stderr and "Traceback" not in done.stderr


def test_slow_pipe_is_explained_and_not_lost(project, home):
    env = {**os.environ, "KNOWCODE_HOME": str(home)}
    command = [sys.executable, "-m", "knowcode", "-m", "faux/demo", "--json", "review"]
    with subprocess.Popen(command, cwd=project, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        assert "Waiting for piped input" in p.stderr.readline()
        out, _ = p.communicate("late input", timeout=30)
    assert "review\\n\\nlate input" in out


def test_rpc_with_approval(project, home):
    env = {**os.environ, "KNOWCODE_HOME": str(home)}
    with subprocess.Popen([sys.executable, "-m", "knowcode", "--rpc", "-m", "faux/demo"], cwd=project, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        lines = [{"id": 1, "type": "prompt", "text": "hi"}, {"id": 2, "type": "nope"}, {"id": 3, "type": "steer"}, {"id": 4, "type": "state"}]
        out, _ = p.communicate("".join(json.dumps(x) + "\n" for x in lines) + "garbage\n", timeout=30)
    events = [json.loads(x) for x in out.splitlines()]
    replies = {e["id"]: e for e in events if e["type"] == "response"}
    assert replies[1]["ok"] and not replies[2]["ok"] and "text" in replies[3]["error"] and replies[4]["data"]["running"]
    assert not replies[None]["ok"] and events[-1]["type"] == "idle"


async def test_rpc_approval_round_trip(make_agent, project):
    import asyncio

    from knowcode.modes.rpc import RpcServer
    from knowcode.providers.faux import call, say

    sent, asked = [], asyncio.Event()

    def write(line):
        sent.append(json.loads(line))
        if sent[-1]["type"] == "approval_request":
            asked.set()

    server = RpcServer(make_agent([call(("write", {"path": "a", "content": "x"})), say("ok")], mode="ask"), write)
    server.handle('{"id": 1, "type": "prompt", "text": "go"}')
    await asyncio.wait_for(asked.wait(), 5)
    asks = [e for e in sent if e["type"] == "approval_request"]
    server.handle(json.dumps({"id": 2, "type": "approve", "approval": asks[0]["approval"], "answer": "maybe"}))
    assert not (project / "a").exists() and not sent[-1]["ok"]
    server.handle(json.dumps({"id": 3, "type": "approve", "approval": asks[0]["approval"], "answer": "once"}))
    await server._run
    assert (project / "a").read_text() == "x"


async def test_rpc_abort_right_after_prompt_is_not_lost(make_agent):
    from knowcode.modes.rpc import RpcServer
    from knowcode.providers.faux import say

    sent = []
    server = RpcServer(make_agent([say("x" * 9000)]), lambda s: sent.append(json.loads(s)))
    for line in ('{"id": 1, "type": "prompt", "text": "go"}', '{"id": 2, "type": "state"}', '{"id": 3, "type": "abort"}'):
        server.handle(line)
    assert next(e for e in sent if e.get("id") == 2)["data"]["running"]
    await server._run
    context = server.agent.session.context()
    assert context[0]["content"] == "go"  # 提问仍然留在会话里
    assert all(m["stop"] == "aborted" for m in context[1:])


def test_project_config_cannot_loosen_safety(home, project):
    folder = project / ".knowcode"
    folder.mkdir()
    (folder / "config.json").write_text('{"verify": "make test"}')
    assert load_config(home, project, False).verify == "" and load_config(home, project, True).verify == "make test"
    for bad in ('{"mode": "auto"}', '{"providers": {}}', '{"nope": 1}', '{"effort": "huge"}', '{"verify": 3}', "[]", "{"):
        (folder / "config.json").write_text(bad)
        with pytest.raises(ConfigError):
            load_config(home, project, True)
    assert Config().mode == "ask"
