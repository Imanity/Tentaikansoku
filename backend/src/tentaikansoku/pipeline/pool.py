"""可在步骤边界回收的共享进程池；只有没有在途任务时才释放资源。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Executor, Future
from typing import Any


class RecyclingPool(Executor):
    """保持一个共享池，空闲时关闭，下一次提交再按原配置创建。

    释放请求不取消其他项目的工作；忙时延后，末项完成后异步回收。
    关闭实际池时不持有状态锁，避免完成回调与日志回传死锁。
    """

    def __init__(self, factory: Callable[[], Executor]) -> None:
        self._factory = factory
        self._condition = threading.Condition(threading.RLock())
        self._pool: Executor | None = None
        self._pending = 0
        self._requested = False
        self._closed = False
        self._retiring = 0

    def submit[T](self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
        self.recycle_if_idle()
        with self._condition:
            if self._closed:
                raise RuntimeError("计算进程池已经关闭")
            if self._pool is None:
                self._pool = self._factory()
            self._pending += 1
            try:
                future = self._pool.submit(fn, *args, **kwargs)
            except BaseException:
                self._pending -= 1
                raise
            future.add_done_callback(self._finished)
            return future

    def _finished(self, future: Future[Any]) -> None:
        with self._condition:
            self._pending -= 1
            recycle = self._pending == 0 and self._requested and not self._closed
            if recycle:
                self._retiring += 1  # 将尚未启动的回收线程也计入 shutdown 的等待范围。
            self._condition.notify_all()
        if recycle:
            # Future 回调运行在进程池管理线程；在这里同步 shutdown 会等待自己而死锁。
            thread = threading.Thread(
                target=self._recycle_after_completion, name="pool-idle-release", daemon=True
            )
            try:
                thread.start()
            except RuntimeError:
                self._finish_retirement()

    def _finish_retirement(self) -> None:
        with self._condition:
            self._retiring -= 1
            self._condition.notify_all()

    def _recycle_after_completion(self) -> None:
        try:
            self.recycle_if_idle()
        finally:
            self._finish_retirement()

    def request_recycle(self) -> None:
        with self._condition:
            self._requested = True

    def recycle_if_idle(self, *, wait_for_idle: float = 0) -> bool:
        deadline = time.monotonic() + wait_for_idle
        with self._condition:
            if self._closed:
                return False
            while self._retiring and not self._requested:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            if not self._requested:
                return False
            while self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            pool, self._pool = self._pool, None
            self._requested = False
            if pool is None:
                return False
            self._retiring += 1
        try:
            pool.shutdown(wait=True)
        finally:
            self._finish_retirement()
        return True

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._condition:
            self._closed = True
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        if wait:
            with self._condition:
                while self._retiring:
                    self._condition.wait()
