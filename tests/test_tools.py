import asyncio
import os
import time

import pytest

from knowcode.tools import core_tools
from knowcode.tools.base import ToolContext, ToolError, truncate_head, truncate_tail, validate
from knowcode.tools.shell import clean

TOOLS = {t.name: t for t in core_tools()}


@pytest.fixture
def use(project):
    async def run(name, **args):
        tool = TOOLS[name]
        return await tool.run(validate(tool.schema, args), ToolContext(project))

    return run


async def test_read_paging(use, project):
    (project / "a.txt").write_text("".join(f"line{i}\n" for i in range(1, 11)))
    out = await use("read", path="a.txt", offset=3, limit=2)
    assert out.content.startswith("line3\nline4\n") and "offset=5" in out.content
    assert "offset" not in (await use("read", path="a.txt")).content
    with pytest.raises(ToolError, match="past the end"):
        await use("read", path="a.txt", offset=99)


async def test_read_rejects_binary_missing_and_huge_line(use, project):
    (project / "b").write_bytes(b"\xff\xfe\x00")
    (project / "long").write_text("x" * 60_000)
    for name, why in (("b", "UTF-8"), ("none", "not found"), (".", "directory"), ("long", "larger than")):
        with pytest.raises(ToolError, match=why):
            await use("read", path=name)


async def test_edit_matches_against_original_and_keeps_format(use, project):
    file = project / "a.txt"
    file.write_bytes("\ufeffone\r\ntwo\r\nthree\r\n".encode())
    await use("edit", path="a.txt", edits=[{"old": "one", "new": "two"}, {"old": "two\nthree", "new": "2\n3"}])
    assert file.read_bytes() == "\ufefftwo\r\n2\r\n3\r\n".encode()


@pytest.mark.parametrize(
    "edits,why",
    [
        ([{"old": "zzz", "new": ""}], "not found"),
        ([{"old": "a", "new": "b"}], "more than once"),
        ([{"old": "bc", "new": "x"}, {"old": "cd", "new": "y"}], "overlap"),
        ([{"old": "", "new": "x"}], "empty"),
        ([], "empty"),
        ([{"old": "bcd", "new": "bcd"}], "change nothing"),
    ],
)
async def test_bad_edits_leave_the_file_alone(use, project, edits, why):
    (project / "f").write_text("a bcd a")
    with pytest.raises(ToolError, match=why):
        await use("edit", path="f", edits=edits)
    assert (project / "f").read_text() == "a bcd a"


async def test_concurrent_edits_to_one_file_all_survive(use, project):
    (project / "f").write_text("\n".join(f"<{i}>" for i in range(30)))
    os.symlink(project / "f", project / "link")
    await asyncio.gather(*(use("edit", path="link" if i % 2 else "f", edits=[{"old": f"<{i}>", "new": f"[{i}]"}]) for i in range(30)))
    assert (project / "f").read_text() == "\n".join(f"[{i}]" for i in range(30))


def test_validate_repairs_common_mistakes_and_rejects_the_rest():
    edit = TOOLS["edit"].schema
    good = {"path": "f", "edits": [{"old": "a", "new": "b"}]}
    assert validate(edit, {"path": "f", "edits": '[{"old": "a", "new": "b"}]'}) == good
    assert validate(edit, {"path": "f", "edits": {"old": "a", "new": "b"}}) == good
    assert validate(TOOLS["read"].schema, {"path": "f", "offset": "3", "limit": None}) == {"path": "f", "offset": 3}
    for bad in ({}, {"path": 1}, {"path": "f", "offset": 0}, {"path": "f", "offset": True}, {"path": "f", "x": 1}, []):
        with pytest.raises(ToolError):
            validate(TOOLS["read"].schema, bad)


async def test_bash_reports_exit_code_and_output(use):
    out = await use("bash", command="echo out; echo err >&2; exit 3")
    assert out.is_error and "out\nerr" in out.content and "Exit code 3" in out.content


async def test_bash_timeout_kills_the_whole_tree(use, project):
    start = time.monotonic()
    out = await use("bash", command="(sleep 3; touch leaked) & sleep 30", timeout=1)
    assert out.is_error and "Timed out" in out.content and time.monotonic() - start < 2.5
    await asyncio.sleep(2.5)
    assert not (project / "leaked").exists()


async def test_bash_does_not_wait_for_background_children(use):
    start = time.monotonic()
    out = await use("bash", command="sleep 5 & echo started")
    assert "started" in out.content and time.monotonic() - start < 3


async def test_bash_long_output_keeps_the_end_and_saves_everything(use):
    out = await use("bash", command="seq 1 60000")
    assert out.content.rstrip().endswith("60000") and len(out.content) < 60_000
    saved = open(out.details["log"]).read()
    assert saved.startswith("1\n2\n") and saved.count("\n") == 60_000
    os.unlink(out.details["log"])


def test_truncation_limits():
    head, tail = truncate_head("\n".join("abcde"), 2), truncate_tail("\n".join("abcde"), 2)
    assert (head.text, tail.text) == ("a\nb", "d\ne") and head.truncated and tail.truncated
    assert not truncate_head("a\nb").truncated and not truncate_tail("a\nb").truncated
    assert len(truncate_tail("字" * 50_000).text.encode()) <= 50 * 1024


def test_clean_removes_terminal_control():
    assert clean("\x1b[31mred\x1b[0m\x1b]0;title\x07 ok\x07\x9b2J") == "red ok2J"


async def test_search_respects_gitignore_and_hides_secrets(use, project):
    (project / ".gitignore").write_text("ignored/\n")
    (project / "ignored").mkdir()
    (project / "ignored" / "x.py").write_text("token = 1")
    (project / ".env").write_text("token=secret")
    (project / "src").mkdir()
    (project / "src" / "a.py").write_text("x\ntoken = 2\ny\n")
    out = (await use("grep", pattern="token", context=1)).content
    assert out == "src/a.py:1- x\nsrc/a.py:2: token = 2\nsrc/a.py:3- y"
    assert (await use("find", pattern="**/*.py")).content == "src/a.py"
    assert (await use("find", pattern="src/*.py")).content == "src/a.py"
    assert (await use("grep", pattern="token", glob="*.md")).content == "No matches"
    with pytest.raises(ToolError, match="regular expression"):
        await use("grep", pattern="(")


async def test_codemap_ranks_referenced_files_first(use, project):
    (project / "core.py").write_text("class Engine:\n    def start(self, n: int) -> bool: ...\n    def _x(self): ...\n")
    (project / "a.py").write_text("from core import Engine\ndef use_a(): Engine()\n")
    (project / "b.ts").write_text("export async function fetchIt() { return Engine }\n")
    (project / "broken.py").write_text("def (")
    out = (await use("codemap")).content
    assert out.startswith("core.py  (referenced 2x)\n  1: class Engine\n  2:   def start(self, n: int) -> bool")
    assert "_x" not in out and "1: function fetchIt" in out
    assert (await use("codemap", query="fetch")).content.startswith("b.ts")
