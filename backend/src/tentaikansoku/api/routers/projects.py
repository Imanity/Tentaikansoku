from __future__ import annotations

from pathlib import Path as FsPath
from typing import Annotated, Any

from fastapi import APIRouter, Body, Path
from fastapi.responses import FileResponse

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.schemas import CreateProjectRequest, OpenProjectRequest
from tentaikansoku.api.state import State
from tentaikansoku.services.models import ProjectSummary, RecentProject, StepParams

router = APIRouter(prefix="/projects", tags=["projects"], responses=ERROR_RESPONSES)

CacheKey = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]
PreviewName = Annotated[str, Path(pattern=r"^[a-z0-9_\-]+$")]


@router.get("/recent", operation_id="listRecentProjects")
def recent(state: State) -> list[RecentProject]:
    return state.projects.recent()


@router.post("", status_code=201, operation_id="createProject")
def create(body: CreateProjectRequest, state: State) -> ProjectSummary:
    project = state.projects.create(FsPath(body.parent_dir), body.name, body.template)
    return state.summary(project)


@router.post("/open", operation_id="openProject")
def open_project(body: OpenProjectRequest, state: State) -> ProjectSummary:
    project = state.projects.open(FsPath(body.path))
    return state.summary(project)


@router.get("/{project_id}", operation_id="getProject")
def get_project(project_id: str, state: State) -> ProjectSummary:
    return state.summary(state.projects.get(project_id))


@router.get("/{project_id}/steps/{step_id}/params", operation_id="getStepParams")
def get_step_params(project_id: str, step_id: str, state: State) -> StepParams:
    return state.projects.step_params(state.projects.get(project_id), step_id)


@router.put("/{project_id}/steps/{step_id}/params", operation_id="setStepParams")
def set_step_params(
    project_id: str,
    step_id: str,
    state: State,
    values: Annotated[dict[str, Any], Body(description="完整参数；缺省字段取默认值")],
) -> StepParams:
    return state.projects.set_step_params(state.projects.get(project_id), step_id, values)


@router.get(
    "/{project_id}/previews/{cache_key}/{name}.png",
    operation_id="getPreview",
    response_class=FileResponse,
    responses={200: {"content": {"image/png": {}}}},
)
def get_preview(
    project_id: str, cache_key: CacheKey, name: PreviewName, state: State
) -> FileResponse:
    path = state.projects.preview_file(state.projects.get(project_id), cache_key, name)
    # 同一缓存键的预览内容不变，可长期缓存
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "max-age=86400"})
