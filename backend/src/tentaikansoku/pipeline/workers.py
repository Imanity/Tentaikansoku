"""计算进程侧的支撑代码（ADR-0004）。

``ctx.map()`` 把 :func:`run_task` 提交给进程池；工作函数内调用 :func:`log` 记录日志：

- 进程池模式：日志经 ``multiprocessing`` 队列回到服务进程，由 JobManager 按任务分发；
- 串行模式（测试或单核）：日志经上下文变量中的 sink 直接回调。

本模块会在计算进程中导入，模块级只依赖标准库（第三方库在函数内延迟导入）。
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class WorkerLogRecord:
    job_id: str
    step_id: str
    level: str
    msg: str
    data: dict[str, Any] = field(default_factory=dict)


LogSink = Callable[[WorkerLogRecord], None]

_queue: Any = None  # 计算进程中由 init_worker 设置的 multiprocessing.Queue
_task: ContextVar[tuple[str, str] | None] = ContextVar("tks_task", default=None)
_sink: ContextVar[LogSink | None] = ContextVar("tks_log_sink", default=None)


def init_worker(queue: Any) -> None:
    """进程池初始化函数：保存日志队列，并把各库的内部线程数限制为 1。

    并行已在进程层面展开（每核一个进程）；若每个进程里 OpenCV / OpenMP / blosc 再各开一组线程，
    CPU 会被过度订阅，实测堆栈反而慢一倍。
    """
    global _queue  # 进程级单例，仅在初始化时设置一次
    _queue = queue
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    import cv2
    import numcodecs.blosc

    cv2.setNumThreads(1)
    numcodecs.blosc.set_nthreads(1)


def run_task[R](
    fn: Callable[..., R],
    job_id: str,
    step_id: str,
    item: Any,
    kwargs: Mapping[str, Any],
    sink: LogSink | None = None,
) -> R:
    """在任务上下文中执行 ``fn(item, **kwargs)``。``sink`` 仅串行模式使用。"""
    task_token = _task.set((job_id, step_id))
    sink_token = _sink.set(sink)
    try:
        return fn(item, **kwargs)
    finally:
        _sink.reset(sink_token)
        _task.reset(task_token)


def log(level: str, msg: str, **data: Any) -> None:
    """在工作函数中记录日志（``level``：debug / info / warning / error）。"""
    task = _task.get()
    if task is None:
        return
    record = WorkerLogRecord(job_id=task[0], step_id=task[1], level=level, msg=msg, data=data)
    sink = _sink.get()
    if sink is not None:
        sink(record)
    elif _queue is not None:
        _queue.put(record)
