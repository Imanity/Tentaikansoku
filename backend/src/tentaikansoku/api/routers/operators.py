from __future__ import annotations

from fastapi import APIRouter

from tentaikansoku.api.state import State
from tentaikansoku.services.models import OperatorInfo, PresetInfo, TemplateInfo

router = APIRouter(tags=["pipeline"])


@router.get("/operators", operation_id="listOperators")
def list_operators(state: State) -> list[OperatorInfo]:
    """全部算子及其参数 JSON Schema（前端表单与 AI 工具共用）。"""
    return state.projects.operators()


@router.get("/templates", operation_id="listTemplates")
def list_templates(state: State) -> list[TemplateInfo]:
    return state.projects.templates()


@router.get("/presets", operation_id="listPresets")
def list_presets(state: State) -> list[PresetInfo]:
    """内置预设：每个预设绑定一个模板，是一组跨步骤的参数覆盖。"""
    return state.projects.presets()
