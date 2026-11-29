from __future__ import annotations

from fastapi import APIRouter

from tentaikansoku.api.state import State
from tentaikansoku.services.models import OperatorInfo, TemplateInfo

router = APIRouter(tags=["pipeline"])


@router.get("/operators", operation_id="listOperators")
def list_operators(state: State) -> list[OperatorInfo]:
    """全部算子及其参数 JSON Schema（前端表单与 AI 工具共用）。"""
    return state.projects.operators()


@router.get("/templates", operation_id="listTemplates")
def list_templates(state: State) -> list[TemplateInfo]:
    return state.projects.templates()
