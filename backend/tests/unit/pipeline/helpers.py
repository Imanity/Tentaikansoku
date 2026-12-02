"""管线测试工具：记录型观察者与测试算子。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.observer import StepStatus
from tentaikansoku.pipeline.operator import LogLevel, OpContext, Operator


@dataclass
class RecordingObserver:
    statuses: list[tuple[str, StepStatus]] = field(default_factory=list)
    logs: list[tuple[str, LogLevel, str, dict[str, Any]]] = field(default_factory=list)
    metrics: list[tuple[str, str, float]] = field(default_factory=list)
    previews: list[tuple[str, str]] = field(default_factory=list)
    progress: list[tuple[str, int, int]] = field(default_factory=list)

    def on_step_status(
        self,
        step_id: str,
        status: StepStatus,
        *,
        cache_key: str,
        duration_s: float | None = None,
        error: str | None = None,
    ) -> None:
        self.statuses.append((step_id, status))

    def on_progress(
        self,
        step_id: str,
        current: int,
        total: int,
        message: str,
        eta_s: float | None,
        fraction: float | None = None,
    ) -> None:
        self.progress.append((step_id, current, total))

    def on_log(self, step_id: str, level: LogLevel, msg: str, data: dict[str, Any]) -> None:
        self.logs.append((step_id, level, msg, data))

    def on_metric(self, step_id: str, name: str, value: float, frame_id: str | None) -> None:
        self.metrics.append((step_id, name, value))

    def on_preview(self, step_id: str, cache_key: str, name: str) -> None:
        self.previews.append((step_id, name))

    def final_status(self, step_id: str) -> StepStatus:
        return [s for sid, s in self.statuses if sid == step_id][-1]


class NoParams(BaseModel):
    pass


class FailingOperator(Operator[NoParams]):
    id: ClassVar[str] = "test_fail"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "总是失败"
    params_model = NoParams
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: NoParams
    ) -> Mapping[str, Artifact]:
        raise RuntimeError("故意失败")


class SlowParams(BaseModel):
    steps: int = Field(200, ge=1)


class SlowOperator(Operator[SlowParams]):
    id: ClassVar[str] = "test_slow"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "慢速"
    params_model = SlowParams
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: SlowParams
    ) -> Mapping[str, Artifact]:
        for i in range(params.steps):
            ctx.check_cancelled()
            time.sleep(0.01)
            ctx.progress(i + 1, params.steps)
        return {"image": ImageLayer(file="none.npy", width=1, height=1, channels=1)}
