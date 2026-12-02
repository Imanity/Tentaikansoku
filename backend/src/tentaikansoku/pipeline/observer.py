"""执行观察者协议：执行器通过它向外报告状态，从而不依赖服务层。"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from tentaikansoku.pipeline.operator import LogLevel

StepStatus = Literal[
    "idle",  # 从未运行
    "queued",  # 已排入当前任务
    "running",
    "done",  # 本次运行完成，或缓存中已有当前参数的结果
    "cached",  # 本次任务中命中缓存
    "needs_review",
    "failed",
    "cancelled",
    "stale",  # 曾运行过，但参数或上游已变化
]


class ExecutionObserver(Protocol):
    def on_step_status(
        self,
        step_id: str,
        status: StepStatus,
        *,
        cache_key: str,
        duration_s: float | None = None,
        error: str | None = None,
    ) -> None: ...

    def on_progress(
        self,
        step_id: str,
        current: int,
        total: int,
        message: str,
        eta_s: float | None,
        fraction: float | None = None,
    ) -> None: ...

    def on_log(self, step_id: str, level: LogLevel, msg: str, data: dict[str, Any]) -> None: ...

    def on_metric(self, step_id: str, name: str, value: float, frame_id: str | None) -> None: ...

    def on_preview(self, step_id: str, cache_key: str, name: str) -> None: ...
