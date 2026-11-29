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

_PREVIEW_NAME = re.compile(r"^[a-z0-9_\-]+$")
_PROGRESS_INTERVAL_S = 0.1
_MAP_POLL_S = 0.2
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
        self._log = _ObserverLogger(observer, step_id)
        self._last_progress_at = 0.0
        self._progress_started: dict[str, float] = {}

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

    # ---- 上报 ----
    def progress(self, current: int, total: int, message: str = "") -> None:
        now = time.monotonic()
        started = self._progress_started.setdefault(message, now)
        is_edge = current <= 0 or current >= total
        if not is_edge and now - self._last_progress_at < _PROGRESS_INTERVAL_S:
            return
        self._last_progress_at = now
        eta: float | None = None
        if 0 < current < total:
            eta = (now - started) / current * (total - current)
        self._observer.on_progress(self._step_id, current, total, message, eta)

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

    # ---- 并行 ----
    def map[T, R](
        self, fn: Callable[..., R], items: Sequence[T], *, label: str, **kwargs: Any
    ) -> list[R]:
        total = len(items)
        if total == 0:
            return []
        self.progress(0, total, label)
        if self._pool is None:
            return self._map_serial(fn, items, label, kwargs)
        return self._map_pool(self._pool, fn, items, label, kwargs)

    def _serial_sink(self, record: workers.WorkerLogRecord) -> None:
        self._observer.on_log(self._step_id, _as_level(record.level), record.msg, record.data)

    def _map_serial[T, R](
        self, fn: Callable[..., R], items: Sequence[T], label: str, kwargs: dict[str, Any]
    ) -> list[R]:
        results: list[R] = []
        for i, item in enumerate(items):
            self.check_cancelled()
            results.append(
                workers.run_task(
                    fn, self._job_id, self._step_id, item, kwargs, sink=self._serial_sink
                )
            )
            self.progress(i + 1, len(items), label)
        return results

    def _map_pool[T, R](
        self,
        pool: Executor,
        fn: Callable[..., R],
        items: Sequence[T],
        label: str,
        kwargs: dict[str, Any],
    ) -> list[R]:
        total = len(items)
        index_of: dict[Future[R], int] = {
            pool.submit(workers.run_task, fn, self._job_id, self._step_id, item, kwargs): i
            for i, item in enumerate(items)
        }
        results: dict[int, R] = {}
        pending: set[Future[R]] = set(index_of)
        try:
            while pending:
                done, pending = wait(pending, timeout=_MAP_POLL_S, return_when=FIRST_COMPLETED)
                for fut in done:
                    results[index_of[fut]] = fut.result()
                if done:
                    self.progress(len(results), total, label)
                self.check_cancelled()
        except BaseException:
            for fut in pending:
                fut.cancel()
            raise
        return [results[i] for i in range(total)]
