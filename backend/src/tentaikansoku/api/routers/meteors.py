"""流星候选与审核（M4）。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path
from fastapi.responses import FileResponse

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.schemas import SetMeteorRefinementRequest, SetMeteorReviewRequest
from tentaikansoku.api.state import State
from tentaikansoku.services.models import MeteorList, MeteorRefinementInfo, MeteorReviewInfo

router = APIRouter(prefix="/projects", tags=["meteors"], responses=ERROR_RESPONSES)

ArtifactKey = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]
CandidateId = Annotated[str, Path(pattern=r"^[0-9a-f]{12}$")]
_IMMUTABLE = {"Cache-Control": "max-age=31536000, immutable"}


@router.get("/{project_id}/meteors", operation_id="listMeteors")
def list_meteors(project_id: str, state: State) -> MeteorList:
    """流星识别的候选（分类、置信度、裁剪图）与生效的接受状态。"""
    return state.meteors.meteors(state.projects.get(project_id))


@router.get(
    "/{project_id}/meteors/{key}/crops/{candidate}.jpg",
    operation_id="getMeteorCrop",
    response_class=FileResponse,
    responses={200: {"content": {"image/jpeg": {}}}},
)
def get_crop(
    project_id: str, key: ArtifactKey, candidate: CandidateId, state: State
) -> FileResponse:
    path = state.meteors.crop_file(state.projects.get(project_id), key, candidate)
    return FileResponse(path, media_type="image/jpeg", headers=_IMMUTABLE)


@router.get("/{project_id}/inputs/meteor-review", operation_id="getMeteorReview")
def get_meteor_review(project_id: str, state: State) -> MeteorReviewInfo:
    """流星审核结果（项目输入 ``project.meteor_review``），含当前候选中已不存在的记录。"""
    return state.meteors.review(state.projects.get(project_id))


@router.get("/{project_id}/inputs/meteor-refinement", operation_id="getMeteorRefinement")
def get_refinement(project_id: str, state: State) -> MeteorRefinementInfo:
    """读取结果页流星精修，包含当前提取图层中已不存在的记录。"""
    return state.meteors.refinement(state.projects.get(project_id))


@router.put("/{project_id}/inputs/meteor-refinement", operation_id="setMeteorRefinement")
def set_refinement(
    project_id: str, body: SetMeteorRefinementRequest, state: State
) -> MeteorRefinementInfo:
    """保存逐颗显隐与亮度；只令流星贴回与导出过期，不启动任务。"""
    return state.meteors.set_refinement(state.projects.get(project_id), body.edits)


@router.put("/{project_id}/inputs/meteor-review", operation_id="setMeteorReview")
def set_meteor_review(
    project_id: str, body: SetMeteorReviewRequest, state: State
) -> MeteorReviewInfo:
    """整体替换识别审核：只让流星提取、最终贴回与导出过期（堆栈不受影响）。"""
    project = state.projects.get(project_id)
    return state.meteors.set_review(project, body.decisions)
