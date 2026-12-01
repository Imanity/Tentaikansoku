from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Response

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.schemas import SavePresetRequest
from tentaikansoku.api.state import State
from tentaikansoku.services.models import OperatorInfo, PresetInfo, TemplateInfo
from tentaikansoku.services.preset_service import PresetExport

router = APIRouter(tags=["pipeline"], responses=ERROR_RESPONSES)

PresetId = Annotated[str, Path(pattern=r"^[a-z0-9_]{1,40}$")]


@router.get("/operators", operation_id="listOperators")
def list_operators(state: State) -> list[OperatorInfo]:
    """全部算子及其参数 JSON Schema（前端表单与 AI 工具共用）。"""
    return state.projects.operators()


@router.get("/templates", operation_id="listTemplates")
def list_templates(state: State) -> list[TemplateInfo]:
    return state.projects.templates()


@router.get("/presets", operation_id="listPresets")
def list_presets(state: State) -> list[PresetInfo]:
    """内置预设与用户自定义预设：每个预设绑定一个模板，是一组跨步骤的参数覆盖。"""
    return state.projects.presets()


@router.post("/projects/{project_id}/presets", operation_id="savePreset")
def save_preset(project_id: str, body: SavePresetRequest, state: State) -> PresetInfo:
    """把项目当前生效的参数（所选预设 + 修改）存为自定义预设。"""
    project = state.projects.get(project_id)
    return state.presets.save_from_project(project, body.title, body.description)


@router.delete("/presets/{preset_id}", operation_id="deletePreset", status_code=204)
def delete_preset(preset_id: PresetId, state: State) -> Response:
    """删除自定义预设（内置预设不能删除）。已选用它的项目保留参数快照，不受影响。"""
    state.presets.delete(preset_id)
    return Response(status_code=204)


@router.get("/presets/{preset_id}/export", operation_id="exportPreset")
def export_preset(preset_id: PresetId, state: State) -> PresetExport:
    """导出预设（JSON），可在另一台电脑上导入。"""
    return state.presets.export(preset_id)


@router.post("/presets/import", operation_id="importPreset")
def import_preset(body: PresetExport, state: State) -> PresetInfo:
    """导入预设文件，作为新的自定义预设；参数按各步骤的参数模型校验。"""
    return state.presets.import_preset(body)
