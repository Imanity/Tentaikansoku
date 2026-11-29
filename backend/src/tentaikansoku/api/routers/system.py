from __future__ import annotations

from fastapi import APIRouter

from tentaikansoku import __version__
from tentaikansoku.api.schemas import Health, SystemInfo
from tentaikansoku.api.state import State

router = APIRouter(prefix="/system", tags=["system"])

HEALTH_PATH = "/api/system/health"


@router.get("/health", operation_id="health")
def health() -> Health:
    """存活检查（免令牌，不含任何敏感信息）。"""
    return Health()


@router.get("/info", operation_id="systemInfo")
def info(state: State) -> SystemInfo:
    return SystemInfo(
        version=__version__,
        dev=state.settings.dev,
        max_workers=state.settings.resolved_workers(),
        data_dir=str(state.settings.data_dir),
    )
