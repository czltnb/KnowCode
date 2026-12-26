"""在真实伪终端里运行界面，用 pyte 还原屏幕内容。"""

from __future__ import annotations

import fcntl
import os
import pty
import select
import struct
import sys
import termios
import time
from pathlib import Path

import pyte

UP, DOWN, ENTER, ESC, CTRL_C, SHIFT_TAB = "\x1b[A", "\x1b[B", "\r", "\x1b", "\x03", "\x1b[Z"


class Terminal:
    def __init__(self, argv: list[str], cwd: Path, env: dict[str, str], rows: int = 40, cols: int = 100) -> None:
        self.screen = pyte.HistoryScreen(cols, rows, history=5000)
        self.stream = pyte.ByteStream(self.screen)
        self.raw = b""
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(cwd)
            os.execvpe(argv[0], argv, {**os.environ, "TERM": "xterm-256color", "COLORTERM": "truecolor", **env})
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def pump(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            if not select.select([self.fd], [], [], left)[0]:
                return
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                return
            if not data:
                return
            self.raw += data
            self.stream.feed(data)
            for _ in range(data.count(b"\x1b[6n")):  # 终端应回答光标位置查询
                os.write(self.fd, f"\x1b[{self.screen.cursor.y + 1};{self.screen.cursor.x + 1}R".encode())

    def text(self) -> str:
        def line(row) -> str:
            return "".join(row[x].data for x in range(self.screen.columns)).rstrip()

        return "\n".join([*(line(r) for r in self.screen.history.top), *(s.rstrip() for s in self.screen.display)])

    def visible(self) -> str:
        return "\n".join(s.rstrip() for s in self.screen.display)

    def wait(self, what: str, timeout: float = 10, visible: bool = False) -> None:
        end = time.monotonic() + timeout
        while what not in (self.visible() if visible else self.text()):
            if time.monotonic() > end:
                raise AssertionError(f"{what!r} never appeared. Screen:\n{self.text()}")
            self.pump(0.05)

    def send(self, keys: str, settle: float = 0.15) -> None:
        os.write(self.fd, keys.encode())
        self.pump(settle)

    def close(self) -> int | None:
        """等待正常退出并返回退出码；超时则强制结束并返回 None。"""
        end = time.monotonic() + 6
        while time.monotonic() < end:
            self.pump(0.05)
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                os.close(self.fd)
                return os.waitstatus_to_exitcode(status)
        os.kill(self.pid, 9)
        os.waitpid(self.pid, 0)
        os.close(self.fd)
        return None


PYTHON = sys.executable
