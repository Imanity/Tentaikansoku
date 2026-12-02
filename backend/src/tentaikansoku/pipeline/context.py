"""算子运行时上下文 :class:`StepContext`，实现 ``OpContext`` 协议。"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Executor, Future, wait
from pathlib import Path
from typing import Any, get_args

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.observer import ExecutionObserver
from tentaikansoku.pipeline.operator import Cancelled, LogLevel, Scale
from tentaikansoku.pipeline.pool import RecyclingPool
from tentaikansoku.pipeline.resources import available_memory_budget
from tentaikansoku.pipeline.review import write_review

_PREVIEW_NAME = re.compile(r"^[a-z0-9_\-]+$")
_PROGRESS_INTERVAL_S = 0.1
_MAP_POLL_S = 0.2
DEFAULT_MEMORY_BUDGET = 8 << 30
_LOG_LEVELS: frozenset[str] = frozenset(get_args(LogLevel))


def to_jsonable(value: Any) -> Any:
    """把日志 / 指标附带的数据转换为可 JSON 序列化的值。"""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    return str(value)


def _as_level(level: str) -> LogLevel:
    return level if level in _LOG_LEVELS else "info"  # type: ignore[return-value]


class _ObserverLogger:
    def __init__(self, observer: ExecutionObserver, step_id: str) -> None:
        self._observer = observer
        self._step_id = step_id

    def _emit(self, level: LogLevel, msg: str, data: dict[str, Any]) -> None:
        self._observer.on_log(self._step_id, level, msg, to_jsonable(data))

    def debug(self, msg: str, **data: Any) -> None:
        self._emit("debug", msg, data)

    def info(self, msg: str, **data: Any) -> None:
        self._emit("info", msg, data)

    def warning(self, msg: str, **data: Any) -> None:
        self._emit("warning", msg, data)

    def error(self, msg: str, **data: Any) -> None:
        self._emit("error", msg, data)


class StepContext:
    """单个步骤一次运行的上下文。"""

    def __init__(
        self,
        *,
        job_id: str,
        step_id: str,
        cache_key: str,
        scale: Scale,
        workdir: Path,
        previews_dir: Path,
        observer: ExecutionObserver,
        cancel_event: threading.Event,
        pool: Executor | None,
        parallelism: int = 1,
        memory_budget: int = DEFAULT_MEMORY_BUDGET,
    ) -> None:
        self._job_id = job_id
        self._step_id = step_id
        self._cache_key = cache_key
        self._scale: Scale = scale
        self._workdir = workdir
        self._previews_dir = previews_dir
        self._observer = observer
        self._cancel = cancel_event
        self._pool = pool
        self._parallelism = max(1, parallelism) if pool is not None else 1
        self._memory_budget = memory_budget
        self._log = _ObserverLogger(observer, step_id)
        self._last_progress_at = 0.0
        self._progress_started: dict[str, float] = {}
        self._last_count: tuple[str, int, int] | None = None

    # ---- 属性 ----
    @property
    def step_id(self) -> str:
        return self._step_id

    @property
    def scale(self) -> Scale:
        return self._scale

    @property
    def workdir(self) -> Path:
        return self._workdir

    @property
    def log(self) -> _ObserverLogger:
        return self._log

    @property
    def parallelism(self) -> int:
        return self._parallelism

    @property
    def memory_budget(self) -> int:
        return available_memory_budget(self._memory_budget)

    def release_workers(self) -> None:
        """请求回收空闲共享工作进程；其他项目仍有在途工作时延后。"""
        if isinstance(self._pool, RecyclingPool):
            self._pool.request_recycle()
            released = self._pool.recycle_if_idle(wait_for_idle=0.1)
            self.log.info("释放计算进程资源", released=released)

    # ---- 上报 ----
    def progress(
        self, current: int, total: int, message: str = "", *, fraction: float | None = None
    ) -> None:
        now = time.monotonic()
        started = self._progress_started.setdefault(message, now)
        is_edge = current <= 0 or current >= total
        if not is_edge and now - self._last_progress_at < _PROGRESS_INTERVAL_S:
            return
        self._last_progress_at = now
        eta: float | None = None
        count = (message, current, total)
        if 0 < current < total and count != self._last_count:
            eta = (now - started) / current * (total - current)
        self._last_count = count
        self._observer.on_progress(self._step_id, current, total, message, eta, fraction)

    def metric(self, name: str, value: float, *, frame_id: str | None = None) -> None:
        self._observer.on_metric(self._step_id, name, float(value), frame_id)

    def preview(self, name: str, image: npt.NDArray[np.uint8]) -> None:
        if not _PREVIEW_NAME.match(name):
            raise ValueError(f"预览名只能包含小写字母、数字、下划线和连字符：{name!r}")
        if image.dtype != np.uint8 or image.ndim not in (2, 3):
            raise ValueError("预览图必须是 (H, W) 或 (H, W, 3) 的 uint8 数组")
        bgr = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError(f"预览图编码失败：{name}")
        self._previews_dir.mkdir(parents=True, exist_ok=True)
        (self._previews_dir / f"{name}.png").write_bytes(buf.tobytes())
        self._observer.on_preview(self._step_id, self._cache_key, name)

    def check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise Cancelled

    def request_review(self, reason: str) -> None:
        write_review(self._workdir, reason)
        self._observer.on_log(self._step_id, "warning", "需要审核", {"reason": reason})

    # ---- 并行 ----
    def map[T, R](
        self,
        fn: Callable[..., R],
        items: Sequence[T],
        *,
        label: str,
        max_parallel: int | None = None,
        on_result: Callable[[int, R], None] | None = None,
        progress_range: tuple[float, float] | None = None,
        in_process: bool = False,
        **kwargs: Any,
    ) -> list[R]:
        total = len(items)
        if total == 0:
            return []

        def report(current: int, count: int) -> None:
            fraction = None
            if progress_range is not None:
                start, end = progress_range
                fraction = start + (end - start) * current / max(1, count)
            self.progress(current, count, label, fraction=fraction)

        report(0, total)
        if self._pool is None or in_process:
            return self._map_serial(fn, items, kwargs, on_result, report)
        limit = min(total, self._parallelism * 2)
        if max_parallel is not None:
            limit = min(limit, max(1, max_parallel))
        return self._map_pool(self._pool, fn, items, kwargs, limit, on_result, report)

    def _serial_sink(self, record: workers.WorkerLogRecord) -> None:
        self._observer.on_log(self._step_id, _as_level(record.level), record.msg, record.data)

    def _map_serial[T, R](
        self,
        fn: Callable[..., R],
        items: Sequence[T],
        kwargs: dict[str, Any],
        on_result: Callable[[int, R], None] | None,
        report: Callable[[int, int], None],
    ) -> list[R]:
        results: list[R] = []
        for i, item in enumerate(items):
            self.check_cancelled()
            result = workers.run_task(
                fn,
                self._job_id,
                self._step_id,
                item,
                kwargs,
                sink=self._serial_sink,
                cancel_check=self.check_cancelled,
            )
            results.append(result)
            if on_result is not None:
                on_result(i, result)
            report(i + 1, len(items))
        return results

    def _map_pool[T, R](
        self,
        pool: Executor,
        fn: Callable[..., R],
        items: Sequence[T],
        kwargs: dict[str, Any],
        limit: int,
        on_result: Callable[[int, R], None] | None,
        report: Callable[[int, int], None],
    ) -> list[R]:
        """在进程池中执行；同时在途的任务不超过 ``limit``（控制内存峰值）。"""
        total = len(items)
        index_of: dict[Future[R], int] = {}
        pending: set[Future[R]] = set()
        next_item = 0

        def submit_more() -> None:
            nonlocal next_item
            while next_item < total and len(pending) < limit:
                fut = pool.submit(
                    workers.run_task, fn, self._job_id, self._step_id, items[next_item], kwargs
                )
                index_of[fut] = next_item
                pending.add(fut)
                next_item += 1

        results: dict[int, R] = {}
        last_report = time.monotonic()
        try:
            submit_more()
            while pending:
                done, pending = wait(pending, timeout=_MAP_POLL_S, return_when=FIRST_COMPLETED)
                for fut in done:
                    i = index_of[fut]
                    results[i] = fut.result()
                    if on_result is not None:
                        on_result(i, results[i])
                if done or time.monotonic() - last_report >= 2.0:
                    report(len(results), total)
                    last_report = time.monotonic()
                self.check_cancelled()
                submit_more()
        except BaseException:
            # 返回前排空已开始的工作，调用方才能安全删除工作函数仍可能写入的临时目录。
            running = {fut for fut in pending if not fut.cancel()}
            while running:
                _, remaining = wait(running, timeout=_MAP_POLL_S)
                running = {fut for fut in remaining if not fut.done()}
            raise
        return [results[i] for i in range(total)]
