"""请求体模型。响应模型直接复用 services.models / services.events。"""

from __future__ import annotations

from pydantic import BaseModel, Field

from tentaikansoku.pipeline.operator import Scale
from tentaikansoku.pipeline.templates import DEFAULT_TEMPLATE


class CreateProjectRequest(BaseModel):
    parent_dir: str = Field(description="项目将创建在此目录下：<parent_dir>/<name>.tkproj")
    name: str
    template: str = DEFAULT_TEMPLATE


class OpenProjectRequest(BaseModel):
    path: str = Field(description=".tkproj 目录或其中的 project.json")


class RunRequest(BaseModel):
    target: str | None = Field(None, description="目标步骤；为空表示运行到最后一步")
    scale: Scale = "full"
    force: bool = Field(False, description="目标步骤即使命中缓存也重新计算")


class SystemInfo(BaseModel):
    version: str
    dev: bool
    max_workers: int
    data_dir: str


class Health(BaseModel):
    status: str = "ok"
