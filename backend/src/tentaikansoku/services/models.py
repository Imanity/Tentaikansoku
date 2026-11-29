"""服务层对外数据模型（同时作为 API 响应模型）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from tentaikansoku.pipeline.observer import StepStatus
from tentaikansoku.pipeline.operator import Scale
from tentaikansoku.services.events import JobStatus


def preview_url(project_id: str, cache_key: str, name: str) -> str:
    return f"/api/projects/{project_id}/previews/{cache_key}/{name}.png"


class TemplateInfo(BaseModel):
    id: str
    title: str
    description: str


class OperatorInfo(BaseModel):
    id: str
    version: int
    title: str
    description: str
    params_schema: dict[str, Any] = Field(description="参数的 JSON Schema（含 x-ui 扩展）")
    inputs: dict[str, str] = Field(description="输入名 → 产物类型")
    outputs: dict[str, str] = Field(description="输出名 → 产物类型")


class PreviewInfo(BaseModel):
    name: str
    url: str


class StepInfo(BaseModel):
    id: str
    operator: str
    title: str
    status: StepStatus
    cache_key: str
    depends_on: list[str]
    previews: list[PreviewInfo]
    error: str | None = None
    duration_s: float | None = None


class JobInfo(BaseModel):
    id: str
    project_id: str
    target: str
    scale: Scale
    force: bool
    status: JobStatus
    plan: list[str]
    created_at: datetime
    finished_at: datetime | None = None
    error: str | None = None


class ProjectSummary(BaseModel):
    id: str
    name: str
    path: str
    template: TemplateInfo
    steps: list[StepInfo]
    active_job: JobInfo | None = None
    last_seq: int = Field(description="当前最新事件序号；前端据此订阅事件流")


class StepParams(BaseModel):
    step: str
    operator: str
    values: dict[str, Any] = Field(description="生效的完整参数（默认值 + 覆盖项）")
    overrides: dict[str, Any] = Field(description="与默认值不同的参数")


class RecentProject(BaseModel):
    path: str
    name: str
    opened_at: datetime
    exists: bool
