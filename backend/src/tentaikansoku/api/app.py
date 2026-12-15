"""FastAPI 应用工厂。"""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from tentaikansoku import __version__
from tentaikansoku.api.errors import install_error_handlers
from tentaikansoku.api.routers import (
    cache,
    events,
    frames,
    fs,
    jobs,
    meteors,
    operators,
    projects,
    results,
    system,
)
from tentaikansoku.api.security import LocalOnlyMiddleware
from tentaikansoku.api.state import AppState
from tentaikansoku.config import HOST, Settings
from tentaikansoku.logs import configure_logging
from tentaikansoku.pipeline.registry import build_default_registry
from tentaikansoku.services.artifact_reader import ArtifactReader
from tentaikansoku.services.cache_service import CacheService
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.frame_service import FrameService
from tentaikansoku.services.halpha_service import HalphaService
from tentaikansoku.services.job_manager import JobManager
from tentaikansoku.services.meteor_service import MeteorService
from tentaikansoku.services.panorama_service import PanoramaService
from tentaikansoku.services.preset_service import PresetService
from tentaikansoku.services.project_service import ProjectService
from tentaikansoku.services.result_service import ResultService
from tentaikansoku.storage.recent import RecentProjects
from tentaikansoku.storage.user_presets import UserPresets

_log = structlog.get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    allowed_hosts: Iterable[str] | None = None,
    use_processes: bool = True,
) -> FastAPI:
    """构建应用。

    Args:
        settings: 配置；默认从环境变量读取。
        allowed_hosts: 覆盖 Host 白名单（测试用）。
        use_processes: False 时算子在任务线程内串行计算（测试用）。
    """
    settings = settings or Settings()
    configure_logging(settings.log_level)
    token = settings.token or secrets.token_urlsafe(24)

    bus = EventBus()
    project_service = ProjectService(
        build_default_registry(),
        bus,
        RecentProjects(settings.data_dir),
        UserPresets(settings.data_dir),
        models_dir=settings.data_dir / "models",
    )
    job_manager = JobManager(
        project_service,
        bus,
        max_workers=settings.resolved_workers(),
        use_processes=use_processes,
        memory_budget=int(settings.memory_limit_gb * (1 << 30)),
    )
    reader = ArtifactReader(project_service)
    state = AppState(
        settings=settings,
        token=token,
        bus=bus,
        projects=project_service,
        jobs=job_manager,
        frames=FrameService(reader, bus, project_service),
        results=ResultService(reader, job_manager),
        halpha=HalphaService(project_service, job_manager, reader, bus),
        panorama=PanoramaService(project_service, job_manager, reader, bus),
        meteors=MeteorService(reader, bus, project_service),
        presets=PresetService(project_service),
        cache=CacheService(project_service, job_manager),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        job_manager.start()
        _log.info(
            "API 已启动",
            url=f"http://{HOST}:{settings.port}",
            workers=settings.resolved_workers(),
            dev=settings.dev,
            token=None if settings.token else token,
        )
        try:
            yield
        finally:
            await asyncio.to_thread(job_manager.shutdown)
            project_service.close_all()

    app = FastAPI(
        title="Tentaikansoku API",
        version=__version__,
        description="广域星野 / 星空风光照片处理工具的本地 API。",
        lifespan=lifespan,
    )
    app.state.tks = state
    for module in (system, fs, operators, projects, frames, meteors, results, cache, jobs, events):
        app.include_router(module.router, prefix="/api")
    install_error_handlers(app)

    port = settings.port
    hosts = (
        set(allowed_hosts) if allowed_hosts is not None else {f"{HOST}:{port}", f"localhost:{port}"}
    )
    origins = {f"http://{HOST}:{port}", f"http://localhost:{port}"}
    if settings.dev:
        fe = settings.dev_frontend_port
        origins |= {f"http://{HOST}:{fe}", f"http://localhost:{fe}"}
    app.add_middleware(
        LocalOnlyMiddleware,
        token=token,
        allowed_hosts=hosts,
        allowed_origins=origins,
        exempt_paths={system.HEALTH_PATH},
    )
    return app
