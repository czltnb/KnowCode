"""取消信号。循环自己从不被 task.cancel()，因此总有机会把会话收尾成合法状态。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Coroutine


class Aborted(Exception):
    """用户中止了当前操作。"""


class AbortSignal:
    def __init__(self) -> None:
        self._event = asyncio.Event()

    @property
    def aborted(self) -> bool:
        return self._event.is_set()

    def abort(self) -> None:
        self._event.set()

    def check(self) -> None:
        if self.aborted:
            raise Aborted

    async def race[T](self, work: Awaitable[T]) -> T:
        """等待 work；若期间触发中止，则取消 work、等它清理完，再抛 Aborted。"""
        task = asyncio.ensure_future(work)
        waiter = asyncio.ensure_future(self._event.wait())
        try:
            await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                return task.result()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise Aborted
        finally:
            waiter.cancel()
            if not task.done():
                task.cancel()


def start_now(work: Coroutine) -> asyncio.Task:
    """创建任务并立刻执行到第一个 await。

    普通的 create_task 要到下一轮事件循环才开始，其间 agent.running 仍为 False，
    紧跟着到来的中止或插话会落空。
    """
    return asyncio.Task(work, loop=asyncio.get_running_loop(), eager_start=True)
