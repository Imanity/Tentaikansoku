"""源文件、帧列表与人工选择（M1）。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query
from fastapi.responses import FileResponse

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.schemas import (
    SetMaskStrokesRequest,
    SetSelectionRequest,
    SetSourcesRequest,
)
from tentaikansoku.api.state import State
from tentaikansoku.services.models import (
    FrameList,
    FrameSelectionInfo,
    MaskStrokesInfo,
    SourcesInfo,
    StarsInfo,
)

router = APIRouter(prefix="/projects", tags=["frames"], responses=ERROR_RESPONSES)

FrameId = Annotated[str, Path(pattern=r"^[0-9a-f]{16}$")]
ArtifactKey = Annotated[str, Query(pattern=r"^[0-9a-f]{32}$", description="产物缓存键")]
# 同一缓存键下的文件内容不变，可长期缓存
_IMMUTABLE = {"Cache-Control": "max-age=31536000, immutable"}


@router.get("/{project_id}/sources", operation_id="getSources")
def get_sources(project_id: str, state: State) -> SourcesInfo:
    return state.frames.sources(state.projects.get(project_id))


@router.put("/{project_id}/sources", operation_id="setSources")
def set_sources(project_id: str, body: SetSourcesRequest, state: State) -> SourcesInfo:
    project = state.projects.get(project_id)
    return state.frames.set_sources(project, body.paths, prefer_raw=body.prefer_raw)


@router.get("/{project_id}/frames", operation_id="listFrames")
def list_frames(project_id: str, state: State) -> FrameList:
    return state.frames.frames(state.projects.get(project_id))


@router.put("/{project_id}/selection", operation_id="setSelection")
def set_selection(project_id: str, body: SetSelectionRequest, state: State) -> FrameSelectionInfo:
    project = state.projects.get(project_id)
    return state.frames.set_selection(project, body.excluded, body.reference)


@router.get("/{project_id}/inputs/mask-strokes", operation_id="getMaskStrokes")
def get_mask_strokes(project_id: str, state: State) -> MaskStrokesInfo:
    """天空蒙版的人工修正笔刷（项目输入 ``project.mask_strokes``）。"""
    return state.frames.mask_strokes(state.projects.get(project_id))


@router.put("/{project_id}/inputs/mask-strokes", operation_id="setMaskStrokes")
def set_mask_strokes(project_id: str, body: SetMaskStrokesRequest, state: State) -> MaskStrokesInfo:
    """整体替换蒙版笔刷。天地分离及其下游随之过期，重新运行后生效。"""
    project = state.projects.get(project_id)
    return state.frames.set_mask_strokes(project, body.strokes)


@router.get(
    "/{project_id}/frames/{frame_id}/thumbnail",
    operation_id="getFrameThumbnail",
    response_class=FileResponse,
    responses={200: {"content": {"image/jpeg": {}}}},
)
def get_thumbnail(
    project_id: str, frame_id: FrameId, key: ArtifactKey, state: State
) -> FileResponse:
    path = state.frames.thumbnail_file(state.projects.get(project_id), frame_id, key)
    return FileResponse(path, media_type="image/jpeg", headers=_IMMUTABLE)


@router.get(
    "/{project_id}/frames/{frame_id}/view",
    operation_id="getFrameView",
    response_class=FileResponse,
    responses={200: {"content": {"image/jpeg": {}}}},
)
def get_view(project_id: str, frame_id: FrameId, key: ArtifactKey, state: State) -> FileResponse:
    path = state.frames.view_file(state.projects.get(project_id), frame_id, key)
    return FileResponse(path, media_type="image/jpeg", headers=_IMMUTABLE)


@router.get(
    "/{project_id}/mask/overlay.png",
    operation_id="getMaskOverlay",
    response_class=FileResponse,
    responses={200: {"content": {"image/png": {}}}},
)
def get_mask_overlay(project_id: str, key: ArtifactKey, state: State) -> FileResponse:
    """天空蒙版叠加图（地景着色的 RGBA PNG，代理分辨率）。"""
    path = state.frames.mask_overlay_file(state.projects.get(project_id), key)
    return FileResponse(path, media_type="image/png", headers=_IMMUTABLE)


@router.get("/{project_id}/frames/{frame_id}/stars", operation_id="getFrameStars")
def get_stars(
    project_id: str,
    frame_id: FrameId,
    key: ArtifactKey,
    state: State,
    limit: Annotated[int, Query(ge=1, le=20000)] = 2000,
) -> StarsInfo:
    return state.frames.stars(state.projects.get(project_id), frame_id, key, limit)
