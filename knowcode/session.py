"""会话：只追加的 JSONL 文件，记录之间用 id / parent 连成一棵树。

- 回到过去继续聊 = 移动 leaf 指针，然后往下追加，旧分支原样保留
- 压缩 = 追加一条 compaction 记录，历史不删除
- 崩溃最多丢最后一行，读取时跳过残行即可恢复

记录类型：message / compaction / checkpoint / env / model / name / leaf
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from knowcode.messages import Message, add_usage, empty_usage, summary, text_of, tool_calls, tool_result

VERSION = 1


def session_dir(home: Path, cwd: Path) -> Path:
    return home / "sessions" / ("--" + re.sub(r"[^\w.-]+", "-", str(cwd)).strip("-") + "--")


def heal(messages: list[Message]) -> list[Message]:
    """进程在工具执行途中被杀，或用户从中间分叉时，会留下没有结果的 tool_call，这里补上。"""
    out: list[Message] = []
    waiting: dict[str, dict] = {}

    def flush() -> None:
        out.extend(tool_result(c, "Interrupted before a result was recorded", True) for c in waiting.values())
        waiting.clear()

    for message in messages:
        if message["role"] == "tool":
            if waiting.pop(message["id"], None):
                out.append(message)
            continue
        flush()
        out.append(message)
        if message["role"] == "assistant" and message["stop"] not in ("error", "refusal", "aborted"):
            waiting = {c["id"]: c for c in tool_calls(message)}
    flush()
    return out


class Session:
    def __init__(self, path: Path | None, cwd: Path, id: str | None = None) -> None:
        self.path = path  # None 表示只存在内存里（--no-session）
        self.cwd = cwd
        self.id = id or secrets.token_hex(4)
        self.entries: dict[str, dict] = {}
        self.leaf: str | None = None
        self._written = False

    @classmethod
    def create(cls, home: Path, cwd: Path, persist: bool = True) -> Session:
        session = cls(None, cwd)
        if persist:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            session.path = session_dir(home, cwd) / f"{stamp}_{session.id}.jsonl"
        return session

    @classmethod
    def open(cls, path: Path) -> Session:
        records = []
        for line in path.read_text("utf-8", "replace").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
        if not records or records[0].get("type") != "session":
            raise ValueError(f"{path} is not a KnowCode session")
        header = records[0]
        if header.get("version") != VERSION:
            raise ValueError(f"{path}: unsupported session version {header.get('version')}")
        session = cls(path, Path(header["cwd"]), header["id"])
        session._written = True
        for record in records[1:]:
            if record["type"] == "leaf":
                if record["target"] is None or record["target"] in session.entries:
                    session.leaf = record["target"]
            elif record.get("parent") is None or record["parent"] in session.entries:
                session.entries[record["id"]] = record
                session.leaf = record["id"]
        return session

    def _write(self, record: dict) -> None:
        if not self.path:
            return
        data = json.dumps(record, ensure_ascii=False) + "\n"
        if not self._written:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            header = {"type": "session", "version": VERSION, "id": self.id, "cwd": str(self.cwd), "time": time.time()}
            data = json.dumps(header, ensure_ascii=False) + "\n" + data
        # 会话里可能有代码和命令输出，只允许本人读取
        fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "r+b") as file:
            size = file.seek(0, os.SEEK_END)
            if size:
                file.seek(size - 1)
                if file.read(1) != b"\n":  # 上次崩溃留下的残行
                    data = "\n" + data
            file.write(data.encode("utf-8", "replace"))
        self._written = True

    def append(self, type: str, **data: object) -> dict:
        entry = {"type": type, "id": secrets.token_hex(4), "parent": self.leaf, "time": time.time(), **data}
        while entry["id"] in self.entries:
            entry["id"] = secrets.token_hex(4)
        self._write(entry)
        self.entries[entry["id"]] = entry
        self.leaf = entry["id"]
        return entry

    def move_to(self, entry_id: str | None) -> None:
        if entry_id is not None and entry_id not in self.entries:
            raise KeyError(entry_id)
        if entry_id != self.leaf:
            if self._written:
                self._write({"type": "leaf", "target": entry_id})
            self.leaf = entry_id

    def path_to(self, entry_id: str | None = None) -> list[dict]:
        """从根到指定记录（默认当前 leaf）的一条分支。"""
        out, current = [], entry_id or self.leaf
        while current:
            entry = self.entries[current]
            out.append(entry)
            current = entry["parent"]
        return out[::-1]

    def children(self, entry_id: str | None) -> list[dict]:
        return [e for e in self.entries.values() if e["parent"] == entry_id]

    def last(self, type: str) -> dict | None:
        return next((e for e in reversed(self.path_to()) if e["type"] == type), None)

    def context(self) -> list[Message]:
        """当前分支真正要发给模型的消息。

        thinking 块与它之前的全部内容绑定，所以在最近一次「前文被换掉」（压缩，或系统提示词 /
        工具集变化）之前产生的 thinking 都要去掉。
        """
        path = self.path_to()
        reset = max((i for i, e in enumerate(path) if e["type"] in ("compaction", "env")), default=-1)
        compact = max((i for i, e in enumerate(path) if e["type"] == "compaction"), default=-1)
        out: list[Message] = []
        start = 0
        if compact >= 0:
            out.append(summary(path[compact]["summary"]))
            first = path[compact]["first_kept"]
            start = next((i for i, e in enumerate(path) if e["id"] == first), compact)
        for i, entry in enumerate(path[start:], start):
            if entry["type"] == "message":
                message = entry["message"]
                if i < reset and message["role"] == "assistant":
                    message = {**message, "strip_thinking": True}
                out.append(message)
        return heal(out)

    def usage(self) -> dict:
        """整个会话（含已离开的分支）的累计用量，因为它们都真实花了钱。"""
        total = empty_usage()
        for entry in self.entries.values():
            if entry["type"] == "message":
                add_usage(total, entry["message"].get("usage"))
                add_usage(total, (entry["message"].get("details") or {}).get("usage"))
            elif entry["type"] == "compaction":
                add_usage(total, entry.get("usage"))
        return total

    @property
    def name(self) -> str:
        names = [e["name"] for e in self.entries.values() if e["type"] == "name"]
        return names[-1] if names else ""

    def title(self) -> str:
        if self.name:
            return self.name
        for entry in self.entries.values():
            if entry["type"] == "message" and entry["message"]["role"] == "user":
                return " ".join(text_of(entry["message"]).split())[:80]
        return "(empty)"

    def tree(self) -> Iterator[tuple[dict, int]]:
        """深度优先遍历，只在真正分叉处增加缩进。"""
        by_parent: dict[str | None, list[dict]] = {}
        for entry in self.entries.values():
            by_parent.setdefault(entry["parent"], []).append(entry)
        stack = [(e, 0) for e in reversed(by_parent.get(None, []))]
        while stack:
            entry, depth = stack.pop()
            yield entry, depth
            kids = by_parent.get(entry["id"], [])
            deeper = depth + (len(kids) > 1)
            stack += [(k, deeper) for k in reversed(kids)]


@dataclass
class SessionInfo:
    path: Path
    title: str
    modified: float
    messages: int


def list_sessions(home: Path, cwd: Path) -> list[SessionInfo]:
    out = []
    for path in session_dir(home, cwd).glob("*.jsonl"):
        try:
            session = Session.open(path)
        except (ValueError, KeyError, OSError):
            continue
        count = sum(e["type"] == "message" for e in session.entries.values())
        out.append(SessionInfo(path, session.title(), path.stat().st_mtime, count))
    return sorted(out, key=lambda s: -s.modified)
