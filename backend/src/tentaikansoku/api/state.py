"""应用级依赖容器，挂在 ``app.state.tks`` 上。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from starlette.requests import HTTPConnection

from tentaikansoku.config import Settings
from tentaikansoku.services.cache_service import CacheService
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.frame_service import FrameService
from tentaikansoku.services.halpha_service import HalphaService
from tentaikansoku.services.job_manager import JobManager
from tentaikansoku.services.meteor_service import MeteorService
from tentaikansoku.services.models import ProjectSummary
from tentaikansoku.services.panorama_service import PanoramaService
from tentaikansoku.services.preset_service import PresetService
from tentaikansoku.services.project_service import OpenProject, ProjectService
from tentaikansoku.services.result_service import ResultService


@dataclass
class AppState:
    settings: Settings
    token: str
    bus: EventBus
    projects: ProjectService
    jobs: JobManager
    frames: FrameService
    results: ResultService
    halpha: HalphaService
    panorama: PanoramaService
    meteors: MeteorService
    presets: PresetService
    cache: CacheService

    def summary(self, project: OpenProject) -> ProjectSummary:
        """项目概要：合并任务管理器中的实时步骤状态。"""
        job = self.jobs.active_job(project.id)
        return self.projects.summary(
            project,
            active_job=job.info() if job else None,
            live=dict(job.live) if job else None,
        )


def get_state(conn: HTTPConnection) -> AppState:
    state: AppState = conn.app.state.tks
    return state


def _state_from_request(request: Request) -> AppState:
    return get_state(request)


State = Annotated[AppState, Depends(_state_from_request)]
