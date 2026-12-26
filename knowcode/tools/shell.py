"""bash：流式输出、超时、杀掉整个进程组、超长输出落盘。"""

from __future__ import annotations

import asyncio
import codecs
import os
import re
import signal
import tempfile
from pathlib import Path

from knowcode.tools.base import Tool, ToolContext, ToolError, ToolOutput, params, truncate_tail

DEFAULT_TIMEOUT = 120
MEMORY_LIMIT = 200_000  # 内存中只保留尾部，完整输出写入临时文件
_ANSI = re.compile(r"\x1b(\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(\x07|\x1b\\)|[@-Z\\-_])")


def clean(text: str) -> str:
    """去掉控制序列，避免命令输出操纵用户的终端。"""
    text = _ANSI.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    return "".join(c for c in text if c in "\n\t" or (c >= " " and not "\x7f" <= c <= "\x9f"))


def kill_group(process: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


async def run_command(command: str, cwd: Path, timeout: float, update=lambda text: None) -> tuple[int | None, str, str | None]:
    """返回 (退出码, 输出尾部, 完整输出文件)。退出码 None 表示超时。"""
    # 自建管道而不用 subprocess.PIPE：后者的 process.wait() 会等到管道关闭，
    # 遇到 `server &` 这种仍占着管道的后台子进程就会一直卡住。
    read_end, write_end = os.pipe()
    reader = asyncio.StreamReader()
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(read_end, "rb", 0)
    )
    try:
        process = await asyncio.create_subprocess_exec(
            "/bin/bash", "-c", command, cwd=cwd, stdin=asyncio.subprocess.DEVNULL,
            stdout=write_end, stderr=asyncio.subprocess.STDOUT, start_new_session=True,
        )  # fmt: skip
    except BaseException:
        transport.close()
        raise
    finally:
        os.close(write_end)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    tail, spill, saved, received = "", None, None, 0

    async def pump() -> None:
        nonlocal tail, spill, saved, received
        while chunk := await reader.read(65536):
            received += len(chunk)
            text = decoder.decode(chunk)
            if spill is None and len(tail) + len(text) > MEMORY_LIMIT:
                fd, saved = tempfile.mkstemp(prefix="knowcode-bash-", suffix=".log")
                spill = os.fdopen(fd, "w", encoding="utf-8")
                spill.write(tail)
            if spill:
                spill.write(text)
            tail = (tail + text)[-MEMORY_LIMIT:]
            update(clean(tail[-4000:]))

    async def finish() -> int:
        pumping = asyncio.ensure_future(pump())
        try:
            code = await process.wait()
            # 把管道里剩下的读完；一段时间没有新数据就不再等后台子进程
            while not pumping.done():
                before = received
                await asyncio.wait({pumping}, timeout=0.3)
                if received == before:
                    break
            return code
        finally:
            pumping.cancel()
            await asyncio.gather(pumping, return_exceptions=True)

    try:
        code: int | None = await asyncio.wait_for(finish(), timeout)
    except TimeoutError:
        code = None
    finally:
        if process.returncode is None:
            kill_group(process)
            await process.wait()
        transport.close()
        if spill:
            spill.close()
    return code, clean(tail), saved


async def _bash(args: dict, ctx: ToolContext) -> ToolOutput:
    timeout = args.get("timeout", DEFAULT_TIMEOUT)
    try:
        code, output, saved = await run_command(args["command"], ctx.cwd, timeout, ctx.update)
    except OSError as error:
        raise ToolError(f"Cannot start bash: {error}") from None
    cut = truncate_tail(output.rstrip("\n"))
    text = cut.text or "(no output)"
    if (cut.truncated or saved) and not saved:
        fd, saved = tempfile.mkstemp(prefix="knowcode-bash-", suffix=".log")
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(output)
    if saved:
        text = f"[Showing only the end of the output. Full output: {saved}]\n{text}"
    if code is None:
        text += f"\n\n[Timed out after {timeout}s and was killed]"
    elif code:
        text += f"\n\n[Exit code {code}]"
    return ToolOutput(text, {"exit_code": code, "log": saved}, is_error=code != 0)


bash = Tool(
    "bash",
    "Run a bash command in the working directory. Returns stdout and stderr together; long output keeps the end and is "
    f"saved to a file. Default timeout {DEFAULT_TIMEOUT}s. Commands get no stdin. Each call is a new shell.",
    params(
        ["command"],
        command={"type": "string"},
        timeout={"type": "integer", "minimum": 1, "description": "Seconds before the command is killed"},
    ),
    _bash,
    risk="exec",
)
