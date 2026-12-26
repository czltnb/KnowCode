"""权限闸门（Pi 默认没有）。

模式：
- plan  只读：任何修改都直接拒绝
- ask   默认：修改文件和执行有副作用的命令前询问
- edit  项目内改文件不问，命令仍然询问
- auto  基本不问；危险命令、受保护路径、敏感文件仍然询问

这是防误操作的闸门，不是沙箱：命令一旦获准，就拥有当前用户的全部权限。
"""

from __future__ import annotations

import glob
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

MODES = ("plan", "ask", "edit", "auto")

_SENSITIVE_NAMES = re.compile(
    r"^(\.env(\..+)?|\.netrc|\.pgpass|\.npmrc|\.pypirc|\.git-credentials|credentials|id_(rsa|dsa|ecdsa|ed25519)|.+\.(pem|key|p12|pfx|keystore))$",
    re.I,
)
_SENSITIVE_DIRS = {".ssh", ".aws", ".gnupg", ".kube"}
_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}

DANGEROUS = [
    (re.compile(p, re.I), why)
    for p, why in (
        (r"\brm\b(?=[^;&|]*\s-\w*(r|f))|\brm\b[^;&|]*--(recursive|force)", "recursive or forced delete"),
        (r"\b(sudo|doas|su)\b", "runs as another user"),
        (r"\b(mkfs(\.\w+)?|fdisk|shutdown|reboot|diskutil)\b|\bdd\b[^;&|]*\bof=", "can damage the system"),
        (r"\b(curl|wget)\b.*\|\s*(sudo\s+)?(ba|z|da)?sh\b", "pipes a download into a shell"),
        (r"\bgit\b[^;&|]*\bpush\b[^;&|]*(\s-\w*f|--force|--mirror|--delete)", "rewrites a remote branch"),
        (r"\bgit\b[^;&|]*\b(reset\b[^;&|]*--hard|clean\b|checkout\s+(--\s|\.)|restore\b|branch\s+-D|stash\s+(drop|clear))", "discards git work"),
        (r"--no-verify\b", "skips git hooks"),
        (r"\bch(mod|own)\b[^;&|]*\s-\w*R", "changes permissions recursively"),
        (r":\(\)\s*\{", "fork bomb"),
        (r">\s*/dev/(sd|disk|nvme)", "writes to a raw disk"),
    )
]

# 只读命令白名单。不在表里、或者带有列出的参数时，一律当作有副作用处理。
_READERS: dict[str, tuple[str, ...]] = {
    "ls": (), "pwd": (), "cat": (), "head": (), "tail": (), "wc": (), "echo": (), "which": (), "file": (), "stat": (),
    "du": (), "df": (), "true": (), "false": (), "basename": (), "dirname": (), "uname": (), "cut": (), "diff": ("--output",),
    "cd": (), "tree": ("-o",), "sort": ("-o", "--output", "--compress-program", "-T"), "nl": (), "cmp": (),
    "grep": ("-r", "-R", "--recursive", "--dereference-recursive", "--directories", "-d"),
    "find": ("-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"),
}  # fmt: skip
_GIT_READERS = {"status", "diff", "log", "show", "ls-files", "blame", "rev-parse", "describe", "shortlog"}
_GIT_BLOCKED = ("--output", "--ext-diff", "--textconv", "--no-index", "-O", "--open-files-in-pager")


@dataclass(frozen=True)
class Decision:
    action: str  # allow / ask / deny
    reason: str = ""
    # 非空时，用户可以选择「本会话内都允许」，以它作为记忆的键
    remember: str = ""


def is_sensitive(path: Path) -> bool:
    if path.name.lower() in _ENV_TEMPLATES:
        return False
    return bool(_SENSITIVE_NAMES.match(path.name)) or any(part.lower() in _SENSITIVE_DIRS for part in path.parts)


def is_protected(path: Path, cwd: Path) -> str:
    """即使在 auto 模式下，写这些位置也要问。返回原因，空串表示不受保护。"""
    if not path.is_relative_to(cwd):
        return "outside the project"
    parts = {part.lower() for part in path.relative_to(cwd).parts}
    if ".git" in parts:
        return "inside .git"
    if ".knowcode" in parts:
        return "KnowCode's own configuration"
    if is_sensitive(path):
        return "may hold secrets"
    return ""


def _segments(command: str) -> list[list[str]] | None:
    """把命令拆成若干段；出现替换、重定向等无法静态判断的语法时返回 None。"""
    if re.search(r"[$`<>{}\\]|\n", command):
        return None
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        return None
    segments: list[list[str]] = [[]]
    for token in tokens:
        if token in ("&&", "||", ";", "|"):
            segments.append([])
        elif set(token) <= set(";&|()"):
            return None
        else:
            segments[-1].append(token)
    return segments if all(segments) else None


def is_read_only(command: str) -> bool:
    segments = _segments(command)
    if not segments:
        return False
    for program, *args in segments:
        if program == "git":
            if not args or args[0] not in _GIT_READERS:
                return False
            blocked = _GIT_BLOCKED
        elif program in _READERS:
            blocked = _READERS[program]
        else:
            return False
        for arg in args:
            if any(arg == b or arg.startswith(b + "=") for b in blocked):
                return False
            # 合并或紧贴取值的短参数：-rn、-ofile
            if program != "find" and re.match(r"-[^-]", arg) and any(len(b) == 2 and b[1] in arg[1:] for b in blocked):
                return False
            # 长参数可以缩写（--out=x），保守起见按前缀拦
            if arg.startswith("--") and any(b.startswith(arg.split("=")[0]) for b in blocked if b.startswith("--")):
                return False
    return True


def mentions_sensitive(command: str, cwd: Path) -> bool:
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    for word in words:
        for piece in re.split(r"[=:;|&<>()]", word):
            if not piece:
                continue
            candidates = [piece]
            if any(c in piece for c in "*?["):
                candidates += glob.glob(piece, root_dir=cwd, include_hidden=True)[:2000]
            if any(is_sensitive(Path(c)) for c in candidates):
                return True
    return False


def decide(tool: str, risk: str, args: dict, cwd: Path, mode: str) -> Decision:
    """纯函数：同样的输入永远得到同样的判断，便于穷举测试。"""
    path = (cwd / Path(args["path"]).expanduser()).resolve() if isinstance(args.get("path"), str) else None
    if risk == "read":
        if path and is_sensitive(path):
            return Decision("ask", f"{path.name} may hold secrets")
        return Decision("allow")
    if risk == "meta":
        return Decision("deny", "plan mode is read-only") if mode == "plan" else Decision("allow")
    if risk == "write" and path:
        if mode == "plan":
            return Decision("deny", "plan mode is read-only")
        if why := is_protected(path, cwd):
            return Decision("ask", why)
        return Decision("allow") if mode in ("edit", "auto") else Decision("ask", "modifies a file", "write:project")
    if tool == "bash":
        command = args["command"]
        danger = next((why for pattern, why in DANGEROUS if pattern.search(command)), "")
        sensitive = mentions_sensitive(command, cwd)
        read_only = is_read_only(command)
        if mode == "plan" and (danger or not read_only):
            return Decision("deny", "plan mode only allows simple read-only commands")
        if danger:
            return Decision("ask", danger)
        if sensitive:
            return Decision("ask", "touches a file that may hold secrets")
        if read_only or mode == "auto":
            return Decision("allow")
        return Decision("ask", "runs a command", f"bash:{command}")
    # 扩展提供的其他工具：无法判断副作用，按最保守的方式处理
    if mode == "plan":
        return Decision("deny", "plan mode is read-only")
    return Decision("allow") if mode == "auto" else Decision("ask", f"runs {tool}", f"tool:{tool}")
