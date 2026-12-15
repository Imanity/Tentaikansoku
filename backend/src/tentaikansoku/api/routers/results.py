"""结果：堆栈结果的 DZI 瓦片与导出文件下载（M2）。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path
from fastapi.responses import FileResponse, Response

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.schemas import ResultPreviewRequest
from tentaikansoku.api.state import State
from tentaikansoku.services.halpha_service import (
    HalphaInfo,
    HalphaPreviewInfo,
    HalphaPreviewRequest,
)
from tentaikansoku.services.models import ResultPreviewInfo, ResultPreviewJob, ResultsInfo
from tentaikansoku.services.panorama_service import (
    PanoramaInfo,
    PanoramaJob,
    PanoramaOutput,
    PanoramaViewRequest,
)
from tentaikansoku.storage.panorama import PanoramaSettings
from tentaikansoku.storage.project_file import HalphaSettings

router = APIRouter(prefix="/projects", tags=["results"], responses=ERROR_RESPONSES)

CacheKey = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]
OutputName = Annotated[str, Path(pattern=r"^[a-z][a-z0-9_]*$")]
FileName = Annotated[str, Path(pattern=r"^[A-Za-z0-9_.\-]+$")]
_IMMUTABLE = {"Cache-Control": "max-age=31536000, immutable"}


@router.get("/{project_id}/results", operation_id="getResults")
def get_results(project_id: str, state: State) -> ResultsInfo:
    return state.results.results(state.projects.get(project_id))


@router.post("/{project_id}/result-previews", status_code=202, operation_id="createResultPreview")
def create_preview(project_id: str, body: ResultPreviewRequest, state: State) -> ResultPreviewJob:
    """以后台任务生成真实像素局部草稿，不保存设置、不更新正式成片或导出。"""
    return state.results.start_preview(
        state.projects.get(project_id), **body.model_dump(exclude={"edits"}), edits=body.edits
    )


@router.get("/{project_id}/result-previews/{key}", operation_id="getResultPreview")
def get_preview(project_id: str, key: CacheKey, state: State) -> ResultPreviewInfo:
    return state.results.preview_info(state.projects.get(project_id), key)


@router.get(
    "/{project_id}/images/{key}/{output}.dzi",
    operation_id="getImageDzi",
    response_class=Response,
    responses={200: {"content": {"application/xml": {}}}},
)
def get_dzi(project_id: str, key: CacheKey, output: OutputName, state: State) -> Response:
    """全分辨率图像的 DZI 描述。首次请求时生成全部瓦片（数秒）。"""
    xml = state.results.dzi(state.projects.get(project_id), key, output)
    return Response(xml, media_type="application/xml", headers=_IMMUTABLE)


@router.get(
    "/{project_id}/images/{key}/{output}_files/{level}/{col}_{row}.jpg",
    operation_id="getImageTile",
    response_class=FileResponse,
    responses={200: {"content": {"image/jpeg": {}}}},
)
def get_tile(
    project_id: str,
    key: CacheKey,
    output: OutputName,
    level: int,
    col: int,
    row: int,
    state: State,
) -> FileResponse:
    path = state.results.tile_file(state.projects.get(project_id), key, output, level, col, row)
    return FileResponse(path, media_type="image/jpeg", headers=_IMMUTABLE)


@router.get(
    "/{project_id}/exports/{key}/{name}",
    operation_id="downloadExport",
    response_class=FileResponse,
    responses={200: {"content": {"application/octet-stream": {}}}},
)
def download_export(project_id: str, key: CacheKey, name: FileName, state: State) -> FileResponse:
    path = state.results.export_file(state.projects.get(project_id), key, name)
    return FileResponse(path, filename=name, headers=_IMMUTABLE)


@router.get("/{project_id}/inputs/halpha", operation_id="getHalpha")
def get_halpha(project_id: str, state: State) -> HalphaInfo:
    return state.halpha.info(state.projects.get(project_id))


@router.put("/{project_id}/inputs/halpha", operation_id="setHalpha")
def set_halpha(project_id: str, body: HalphaSettings, state: State) -> HalphaInfo:
    return state.halpha.save(state.projects.get(project_id), body)


@router.post("/{project_id}/halpha-previews", status_code=202, operation_id="createHalphaPreview")
def create_halpha_preview(
    project_id: str, body: HalphaPreviewRequest, state: State
) -> ResultPreviewJob:
    return state.halpha.preview(state.projects.get(project_id), body)


@router.get("/{project_id}/halpha-previews/{key}", operation_id="getHalphaPreview")
def get_halpha_preview(project_id: str, key: CacheKey, state: State) -> HalphaPreviewInfo:
    return state.halpha.preview_info(state.projects.get(project_id), key)


@router.get("/{project_id}/panorama", operation_id="getPanorama")
def get_panorama(project_id: str, state: State) -> PanoramaInfo:
    return state.panorama.info(state.projects.get(project_id))


@router.put("/{project_id}/panorama", operation_id="setPanorama")
def set_panorama(project_id: str, body: PanoramaSettings, state: State) -> PanoramaInfo:
    return state.panorama.save(state.projects.get(project_id), body)


@router.post("/{project_id}/panorama/build", status_code=202, operation_id="buildPanorama")
def build_panorama(project_id: str, body: PanoramaSettings, state: State) -> PanoramaJob:
    return state.panorama.build(state.projects.get(project_id), body)


@router.post("/{project_id}/panorama/views", status_code=202, operation_id="renderPanorama")
def render_panorama(project_id: str, body: PanoramaViewRequest, state: State) -> PanoramaJob:
    return state.panorama.render(state.projects.get(project_id), body)


@router.post(
    "/{project_id}/panorama/gain-diagnostics", status_code=202, operation_id="diagnosePanoramaGain"
)
def diagnose_panorama_gain(project_id: str, state: State) -> PanoramaJob:
    return state.panorama.diagnose_gain(state.projects.get(project_id))


@router.get("/{project_id}/panorama/outputs/{key}", operation_id="getPanoramaOutput")
def get_panorama_output(project_id: str, key: CacheKey, state: State) -> PanoramaOutput:
    return state.panorama.output(state.projects.get(project_id), key)
