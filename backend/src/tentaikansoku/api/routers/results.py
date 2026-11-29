"""结果：堆栈结果的 DZI 瓦片与导出文件下载（M2）。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path
from fastapi.responses import FileResponse, Response

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.state import State
from tentaikansoku.services.models import ResultsInfo

router = APIRouter(prefix="/projects", tags=["results"], responses=ERROR_RESPONSES)

CacheKey = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]
OutputName = Annotated[str, Path(pattern=r"^[a-z][a-z0-9_]*$")]
FileName = Annotated[str, Path(pattern=r"^[A-Za-z0-9_.\-]+$")]
_IMMUTABLE = {"Cache-Control": "max-age=31536000, immutable"}


@router.get("/{project_id}/results", operation_id="getResults")
def get_results(project_id: str, state: State) -> ResultsInfo:
    return state.results.results(state.projects.get(project_id))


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
