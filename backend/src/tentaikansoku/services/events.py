"""事件模型（docs/architecture/overview.md §5.1）。

事件以判别联合（按 ``type``）定义并纳入 OpenAPI，前端类型由此自动生成。
新增事件类型：定义 Payload 与 Event 两个模型，加入 :data:`Event` 联合与 :data:`PAYLOAD_TYPES`。
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

from tentaikansoku.pipeline.observer import StepStatus
from tentaikansoku.pipeline.operator import LogLevel, Scale

Actor = Literal["user", "auto", "agent"]
JobStatus = Literal["queued", "running", "done", "failed", "cancelled", "paused"]
JobOutcome = Literal["done", "failed", "cancelled", "paused"]
"""paused：停在需要审核的步骤（见 ``review_step``），审核通过后再运行即从缓存继续。"""


# ---------------------------------------------------------------- payloads
class JobStartedPayload(BaseModel):
    target: str | None = Field(description="目标步骤；None 表示运行全部步骤")
    plan: list[str]
    scale: Scale


class JobFinishedPayload(BaseModel):
    status: JobOutcome
    duration_s: float
    error: str | None = None
    failed_step: str | None = Field(None, description="failed 时：出错的步骤")
    review_step: str | None = Field(None, description="paused 时：等待审核的步骤")


class StepStatusPayload(BaseModel):
    status: StepStatus
    cache_key: str
    duration_s: float | None = None
    error: str | None = None


class StepProgressPayload(BaseModel):
    current: int
    total: int
    message: str = ""
    eta_s: float | None = None
    fraction: float | None = Field(
        None, ge=0, le=1, description="整个步骤的完成比例；current/total 为当前阶段的计数"
    )


class LogPayload(BaseModel):
    level: LogLevel
    msg: str
    frame_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class MetricPayload(BaseModel):
    name: str
    value: float
    frame_id: str | None = None


class PreviewReadyPayload(BaseModel):
    name: str
    cache_key: str
    url: str


UserInputKind = Literal[
    "panorama",
    "panorama_view",
    "halpha",
    "sources",
    "selection",
    "mask_strokes",
    "gradient_exclusions",
    "preset",
    "review",
    "meteor_review",
    "meteor_refinement",
    "calibration",
    "ground_frames",
    "template",
]


class UserInputPayload(BaseModel):
    """用户修改了结构化输入（源文件、帧选择等），用于审计与刷新界面。"""

    kind: UserInputKind
    summary: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------- events
class EventBase(BaseModel):
    seq: int = Field(description="项目内单调递增序号，用于断线补发")
    ts: datetime
    project_id: str
    job_id: str | None = None
    step: str | None = None
    actor: Actor = "auto"


class JobStartedEvent(EventBase):
    type: Literal["job.started"]
    payload: JobStartedPayload


class JobFinishedEvent(EventBase):
    type: Literal["job.finished"]
    payload: JobFinishedPayload


class StepStatusEvent(EventBase):
    type: Literal["step.status"]
    payload: StepStatusPayload


class StepProgressEvent(EventBase):
    type: Literal["step.progress"]
    payload: StepProgressPayload


class LogEvent(EventBase):
    type: Literal["log"]
    payload: LogPayload


class MetricEvent(EventBase):
    type: Literal["metric"]
    payload: MetricPayload


class PreviewReadyEvent(EventBase):
    type: Literal["preview.ready"]
    payload: PreviewReadyPayload


class UserInputEvent(EventBase):
    type: Literal["user.input"]
    payload: UserInputPayload


Event = Annotated[
    JobStartedEvent
    | JobFinishedEvent
    | StepStatusEvent
    | StepProgressEvent
    | LogEvent
    | MetricEvent
    | PreviewReadyEvent
    | UserInputEvent,
    Field(discriminator="type"),
]
EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)

PAYLOAD_TYPES: dict[type[BaseModel], str] = {
    JobStartedPayload: "job.started",
    JobFinishedPayload: "job.finished",
    StepStatusPayload: "step.status",
    StepProgressPayload: "step.progress",
    LogPayload: "log",
    MetricPayload: "metric",
    PreviewReadyPayload: "preview.ready",
    UserInputPayload: "user.input",
}
