import json

import pytest

from knowcode.knowledge import Knowledge
from knowcode.providers.faux import call, say
from knowcode.tools.base import ToolError


@pytest.fixture
def store(project):
    (project / "app.py").write_text("import os\n\ndef price(x):\n    return x * 100  # cents\n")
    return Knowledge(project)


def add(store, text="Prices are stored in cents", start=3, end=4):
    return store.add(text, [{"path": "app.py", "start": start, "end": end}])


def test_fresh_moved_and_stale(store, project):
    add(store)
    assert store.load()[0].status == "fresh"
    source = (project / "app.py").read_text()
    (project / "app.py").write_text("# header\n# more\n" + source.replace("# cents\n", "# cents   \n"))
    fact = store.load()[0]
    assert fact.status == "moved" and (fact.evidence[0].start, fact.evidence[0].end) == (5, 6)
    (project / "app.py").write_text(source.replace("* 100", "* 1000"))
    assert store.load()[0].status == "stale"
    (project / "app.py").unlink()
    assert store.load()[0].status == "stale"


def test_ambiguous_move_is_stale(store, project):
    (project / "app.py").write_text("a\npass\n")
    add(store, start=2, end=2)
    (project / "app.py").write_text("pass\nb\npass\n")
    assert store.load()[0].status == "stale"


@pytest.mark.parametrize(
    "evidence",
    [[], [{"path": "none.py", "start": 1}], [{"path": "app.py", "start": 9}], [{"path": "app.py", "start": 3, "end": 1}],
     [{"path": "app.py", "start": 2}], [{"path": "../outside", "start": 1}], [{"path": ".env", "start": 1}]],
)  # fmt: skip
def test_facts_without_real_evidence_are_refused(store, project, evidence):
    (project / ".env").write_text("KEY=1")
    (project.parent / "outside").write_text("x")
    with pytest.raises(ToolError):
        store.add("claim", evidence)
    assert not store.path.exists()


def test_replace_search_and_remove(store):
    old = add(store)
    other = store.add("库存扣减在下单之后执行", [{"path": "app.py", "start": 1}])
    new = store.add("Prices are integers in cents", [{"path": "app.py", "start": 4}], replaces=old.id)
    assert [f.id for f in store.search("price cents")] == [new.id]
    assert [f.id for f in store.search("下单时的库存")] == [other.id]
    assert store.remove(new.id) and not store.remove(new.id)
    with pytest.raises(ToolError, match="No fact"):
        store.add("x", [{"path": "app.py", "start": 1}], replaces="zzz")


def test_hostile_or_damaged_ledger_is_harmless(store, project):
    (project.parent / "outside").write_text("x")
    add(store)
    bad = {"id": "1", "text": "t", "time": 1, "evidence": [{"path": "../outside", "start": 1, "end": 1, "hash": "x"}]}
    with open(store.path, "a") as f:
        f.write("<<<<<<< HEAD\n[]\n{}\n" + json.dumps(bad) + "\n")
    assert [f.status for f in store.load()] == ["fresh", "stale"]


async def test_facts_carry_over_to_the_next_session(make_agent, project):
    (project / "a.py").write_text("PORT = 8080\n")
    fact = {"fact": "The server listens on 8080", "evidence": [{"path": "a.py", "start": 1}]}
    await make_agent([call(("remember", fact)), say("noted")]).prompt("learn")
    agent = make_agent([call(("recall", {"query": "server port"})), say("ok"), call(("recall", {})), say("ok")])
    await agent.prompt("what port?")
    (project / "a.py").write_text("PORT = 9090\n")
    await agent.prompt("still?")
    shown = [m["content"] for m in agent.session.context() if m["role"] == "tool"]
    assert "(fresh) The server listens on 8080" in shown[0] and "(stale)" in shown[1]
    assert "8080" not in agent.system  # 仓库里的内容不进入系统提示词
