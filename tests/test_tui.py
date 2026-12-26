from pathlib import Path

import pytest
from terminal import CTRL_C, DOWN, ENTER, ESC, PYTHON, SHIFT_TAB, UP, Terminal

DRIVER = str(Path(__file__).with_name("drive_app.py"))


@pytest.fixture
def start(project, home):
    (project / "a.py").write_text("x = 1\n")
    opened = []

    def run(script, mode="auto", **size):
        t = Terminal([PYTHON, DRIVER, script, mode, str(home)], project, {}, **size)
        opened.append(t)
        t.wait("knowcode v")
        t.pump(0.2)
        return t

    yield run
    for t in opened:
        try:
            t.send(CTRL_C + CTRL_C)
        except OSError:
            continue  # 测试里已经关闭
        code = t.close()
        assert code == 0, f"did not exit cleanly ({code}):\n{t.text()}"
        assert "Traceback" not in t.text() and "Unhandled" not in t.text()


def test_approval_shows_the_change_then_undo_restores(start, project):
    t = start("edit", "ask")
    t.send("change it" + ENTER)
    t.wait("Allow? modifies a file: edit a.py")
    assert "-x = 1" in t.visible() and "+x = 2" in t.visible()
    assert (project / "a.py").read_text() == "x = 1\n"
    t.send(ENTER)
    t.wait("Edited.")
    assert (project / "a.py").read_text() == "x = 2\n"
    t.send("/undo" + ENTER)
    t.wait("Went back to before that prompt")
    assert (project / "a.py").read_text() == "x = 1\n"
    t.wait("\nchange it\n", visible=True)  # 提问回到了输入框


def test_declining_leaves_the_file(start, project):
    t = start("edit", "ask")
    t.send("change it" + ENTER)
    t.wait("Allow?")
    t.send(ESC, 0.4)
    t.wait("the user declined")
    t.wait("Edited.")
    assert (project / "a.py").read_text() == "x = 1\n"


def test_steer_and_queue_while_a_command_runs(start):
    t = start("bash")
    t.send("go" + ENTER)
    t.wait("one")
    t.send("use tabs" + ENTER)
    t.wait("Queued: use tabs")
    t.send("then docs" + ESC + ENTER)
    t.wait("Second done.")
    text = t.text()
    order = [text.index(s) for s in ("steering", "use tabs", "First done.", "then docs", "Second done.")]
    assert order == sorted(order)


def test_two_messages_in_one_burst(start):
    t = start("bash")
    t.send("go" + ENTER + "and tabs" + ENTER)  # 两次回车之间没有任何间隔
    t.wait("First done.")
    assert "and tabs" in t.text() and "Wait for the current run" not in t.text()


def test_interrupt_and_carry_on(start):
    t = start("stream")
    t.send("talk" + ENTER)
    t.wait("word word", visible=True)
    t.send(ESC, 0.5)
    t.wait("Operation aborted")
    assert "Working" not in t.visible()
    t.send("again" + ENTER)
    t.wait("Recovered.")


def test_long_output_reaches_scrollback_complete_and_once(start):
    t = start("long", rows=20)
    t.send("list" + ENTER)
    t.wait("row 119")
    t.pump(0.5)
    rows = [line.strip() for line in t.text().splitlines() if line.strip().startswith("row ")]
    assert rows == [f"row {i}" for i in range(120)]


def test_verify_loop_is_visible(start):
    t = start("verify")
    t.send("go" + ENTER)
    t.wait("✗ Check failed")
    t.wait("automatic check")
    t.wait("✓ Check passed: grep good b")


def test_tree_branches_from_an_earlier_prompt(start):
    t = start("chat")
    for i, word in enumerate(("alpha", "beta")):
        t.send(word + ENTER)
        t.wait(f"Answer {i}.")
        t.pump(0.2)
    t.send("/tree" + ENTER)
    t.wait("Session tree")
    t.send("beta", 0.3)
    t.wait("filter: beta")
    t.send(ENTER)
    t.wait("switched branch")
    t.wait("\nbeta\n", visible=True)
    t.send(" two" + ENTER)
    t.wait("Answer 2.")
    t.send("/tree" + ENTER)
    t.wait("● user: beta two")
    assert "○ user: beta" in t.visible()
    t.send(ESC, 0.4)


def test_keys_commands_and_completion(start, project):
    t = start("chat")
    t.send(SHIFT_TAB + "\x07")
    t.wait("0.2%/200k (auto) plan")
    t.send("/mod" + DOWN + "\t")
    t.wait("/model")
    t.send(ENTER)
    t.wait("anthropic/claude-opus-5-6")
    t.send(UP + ESC, 0.4)
    t.send("/bogus" + ENTER)
    t.wait("Unknown command /bogus")
    t.send(CTRL_C, 1.1)
    t.send("see @a.p\t", 0.3)
    t.wait("see @a.py")
    t.send("\nsecond line", 0.2)
    t.wait("\nsecond line", visible=True)
    t.send(CTRL_C, 1.1)
    t.send("!echo $((6*7))" + ENTER)
    t.wait("\n 42")
    t.send("/help" + ENTER)
    t.wait("steer the current run")


def test_tiny_terminal_survives(start):
    t = start("edit", "ask", rows=12, cols=30)
    t.send("改一下这个文件，说明写得长一点看看换行" + ENTER)
    t.wait("Allow?")
    t.send(ENTER)
    t.wait("Edited.")
