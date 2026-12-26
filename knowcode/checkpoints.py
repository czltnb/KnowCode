"""时光机：撤销时文件和对话一起回到过去。

write / edit 改文件之前先存一份原内容，每轮结束把「改前 / 改后」的哈希写进会话。/undo 据此还原文件，
并把会话指针移到那条提问之前。若文件之后被别的程序改过，则拒绝覆盖，由用户决定。

范围：只跟踪 write 和 edit。bash 命令造成的改动无法可靠得知，不在撤销范围内。
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from knowcode.session import Session


@dataclass
class UndoResult:
    restored: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    prompt: str | None = None  # 被撤销的提问，放回输入框方便修改后重发


class Checkpoints:
    def __init__(self, session: Session) -> None:
        self.session = session
        self._memory: dict[str, bytes] = {}
        self._before: dict[Path, str | None] = {}

    @property
    def _folder(self) -> Path | None:
        return self.session.path.with_suffix(".blobs") if self.session.path else None

    def _store(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        if not self._folder:
            self._memory[digest] = data
        elif not (target := self._folder / digest).exists():
            self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            temporary = target.with_suffix(".tmp")
            with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as file:
                file.write(data)
            temporary.replace(target)
        return digest

    def _load(self, digest: str) -> bytes:
        return (self._folder / digest).read_bytes() if self._folder else self._memory[digest]

    def _snapshot(self, path: Path, store: bool) -> str | None:
        if not path.is_file():
            return None
        data = path.read_bytes()
        return self._store(data) if store else hashlib.sha256(data).hexdigest()

    def before_write(self, path: Path) -> None:
        """同一轮里只记第一次，它才是这一轮开始前的样子。"""
        if path not in self._before:
            self._before[path] = self._snapshot(path, store=True)

    def commit(self) -> bool:
        """一轮结束时调用。返回这一轮是否真的改了文件。"""
        files = []
        for path, before in self._before.items():
            after = self._snapshot(path, store=False)
            if after != before:
                files.append({"path": str(path), "before": before, "after": after})
        self._before.clear()
        if files:
            self.session.append("checkpoint", files=files)
        return bool(files)

    def undo(self, force: bool = False) -> UndoResult | None:
        """撤销最近一次用户提问及其全部后果。没有可撤销的内容时返回 None。"""
        path = self.session.path_to()
        index = next(
            (i for i in range(len(path) - 1, -1, -1)
             if path[i]["type"] == "message" and path[i]["message"]["role"] == "user"
             and path[i]["message"].get("kind", "prompt") == "prompt"),
            None,
        )  # fmt: skip
        if index is None:
            return None
        original: dict[str, str | None] = {}
        latest: dict[str, str | None] = {}
        for entry in path[index:]:
            if entry["type"] == "checkpoint":
                for item in entry["files"]:
                    original.setdefault(item["path"], item["before"])
                    latest[item["path"]] = item["after"]
        result = UndoResult(prompt=path[index]["message"]["content"])
        for name, expected in latest.items():
            if self._snapshot(Path(name), store=False) not in (expected, original[name]):
                result.conflicts.append(name)
        if result.conflicts and not force:
            return result
        # 先把内容全部读出来，缺失时就不会只还原一半
        contents = {name: None if digest is None else self._load(digest) for name, digest in original.items()}
        for name, data in contents.items():
            target = Path(name)
            if data is None:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            result.restored.append(name)
        self.session.move_to(path[index]["parent"])
        return result
