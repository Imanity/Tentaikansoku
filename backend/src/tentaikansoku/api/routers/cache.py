"""项目缓存占用与清理（PRJ-06）。"""

from __future__ import annotations

from fastapi import APIRouter

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.schemas import CleanCacheRequest
from tentaikansoku.api.state import State
from tentaikansoku.services.models import CacheUsage

router = APIRouter(prefix="/projects", tags=["cache"], responses=ERROR_RESPONSES)


@router.get("/{project_id}/cache", operation_id="getCacheUsage")
def get_cache_usage(project_id: str, state: State) -> CacheUsage:
    """项目缓存占用：在用的产物、不再使用的产物、查看用瓦片、未提交的临时文件。"""
    return state.cache.usage(state.projects.get(project_id))


@router.post("/{project_id}/cache/clean", operation_id="cleanCache")
def clean_cache(project_id: str, body: CleanCacheRequest, state: State) -> CacheUsage:
    """清理缓存（有任务运行时返回 409）。源文件与导出目录不受影响。"""
    return state.cache.clean(state.projects.get(project_id), body.scope)
