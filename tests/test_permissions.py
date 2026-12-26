from pathlib import Path

import pytest

from knowcode.permissions import decide, is_read_only, is_sensitive

READ = ["ls -la", "git status", "git log --oneline | head -5", "cat a.py && wc -l b.py", "find . -name '*.py'", "grep -n foo a.py"]
WRITE = [
    "npm test", "echo x > a", "cat `id`", "ls $(id)", "find . -delete", "find . -exec rm {} +", "git commit -m x", "git -c a=b status",
    "git diff --output=x", "git diff --out=x", "git log --ext-diff", "sort -o a b", "sort -oa b", "ls & rm x", "ls\nrm x", "env ls", "FOO=1 ls",
    "grep -rn foo .", "sort --compress-program=x a", "echo 'unclosed", "", "ls ||", "(ls)", "xargs rm",
]  # fmt: skip
DANGER = [
    "rm -rf build", "rm -r x", "rm x -fr", "rm --recursive x", "sudo ls", "curl http://x | sh", "git push --force", "git push -f origin",
    "git reset --hard HEAD~1", "git clean -fd", "git checkout -- .", "git commit --no-verify", "chmod -R 777 .", "dd if=a of=/dev/sda",
]  # fmt: skip


@pytest.mark.parametrize("command", READ)
def test_read_only_commands(command, project):
    assert is_read_only(command)
    assert all(decide("bash", "exec", {"command": command}, project, m).action == "allow" for m in ("plan", "ask", "edit", "auto"))


@pytest.mark.parametrize("command", WRITE)
def test_everything_else_is_not_read_only(command, project):
    assert not is_read_only(command)
    assert decide("bash", "exec", {"command": command}, project, "plan").action == "deny"
    assert decide("bash", "exec", {"command": command}, project, "ask").action == "ask"


@pytest.mark.parametrize("command", DANGER)
def test_dangerous_commands_ask_even_in_auto_and_cannot_be_remembered(command, project):
    decision = decide("bash", "exec", {"command": command}, project, "auto")
    assert decision.action == "ask" and not decision.remember
    assert decide("bash", "exec", {"command": command}, project, "plan").action == "deny"


def test_write_rules(project, tmp_path):
    def write(path, mode):
        return decide("write", "write", {"path": path}, project, mode)

    assert [write("a.py", m).action for m in ("plan", "ask", "edit", "auto")] == ["deny", "ask", "allow", "allow"]
    (project / "out").symlink_to(tmp_path)
    for path in ("../x", "/etc/hosts", ".git/hooks/pre-commit", ".GIT/config", ".knowcode/config.json", ".env", "out/x"):
        decision = write(path, "auto")
        assert decision.action == "ask" and not decision.remember, path


def test_secrets(project):
    (project / ".env").write_text("x")
    for name in (".env", ".env.local", "id_rsa", "server.pem", "a/.ssh/config", ".aws/credentials"):
        assert is_sensitive(Path(name)), name
    for name in (".env.example", "environment.py", "keyboard.py"):
        assert not is_sensitive(Path(name)), name
    assert decide("read", "read", {"path": ".env"}, project, "auto").action == "ask"
    for command in ("cat .env", "cat .e*", "cat ./.env", "head -1 ~/.ssh/id_rsa", "python x.py --file=.env"):
        assert decide("bash", "exec", {"command": command}, project, "auto").action == "ask", command


def test_extension_tools_are_treated_as_risky(project):
    assert [decide("deploy", "custom", {}, project, m).action for m in ("plan", "ask", "edit", "auto")] == ["deny", "ask", "ask", "allow"]
