"""缓存管理（PRJ-06）：查看项目缓存占用，清理不再使用的产物、瓦片或全部缓存。

「在用」的产物 = 当前参数下各步骤的缓存键 ∪ 各步骤最近一次成功的结果（参数改了但还没重新运行时，
界面仍显示上次结果）。清理只能在没有任务运行时进行。源文件与导出目录不受影响。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal

from tentaikansoku.pipeline.cache import directory_size
from tentaikansoku.services.errors import ConflictError
from tentaikansoku.services.job_manager import JobManager
from tentaikansoku.services.models import CacheUsage
from tentaikansoku.services.project_service import OpenProject, ProjectService

CleanScope = Literal["unused", "tiles", "all"]


class CacheService:
    def __init__(self, projects: ProjectService, jobs: JobManager) -> None:
        self._projects = projects
        self._jobs = jobs

    def usage(self, project: OpenProject) -> CacheUsage:
        keep = self._in_use(project)
        artifacts = project.layout.artifacts_dir
        used = unused = 0
        unused_count = 0
        for d in _entries(artifacts):
            size = directory_size(d)
            if d.name in keep:
                used += size
            else:
                unused += size
                unused_count += 1
        unused += sum(
            directory_size(d) for d in _entries(project.layout.previews_dir) if d.name not in keep
        )
        tiles = directory_size(project.layout.tiles_dir)
        temp = directory_size(artifacts / ".tmp")
        return CacheUsage(
            in_use_bytes=used,
            unused_bytes=unused,
            unused_artifacts=unused_count,
            tiles_bytes=tiles,
            temp_bytes=temp,
            total_bytes=used + unused + tiles + temp,
        )

    def clean(self, project: OpenProject, scope: CleanScope) -> CacheUsage:
        if self._jobs.active_job(project.id) is not None:
            raise ConflictError(
                "有任务正在运行，不能清理缓存", message_key="errors.job_already_running"
            )
        layout = project.layout
        if scope == "tiles":
            _remove_children(layout.tiles_dir)
        elif scope == "all":
            for folder in (layout.artifacts_dir, layout.previews_dir, layout.tiles_dir):
                _remove_children(folder)
        else:
            keep = self._in_use(project)
            project.cache.purge_workdirs()
            for folder in (layout.artifacts_dir, layout.previews_dir):
                for d in _entries(folder):
                    if d.name not in keep:
                        shutil.rmtree(d, ignore_errors=True)
            for d in _entries(layout.tiles_dir):  # 瓦片目录名为 <产物键>_<输出>_v<版本>
                if d.name.split("_", 1)[0] not in keep:
                    shutil.rmtree(d, ignore_errors=True)
        return self.usage(project)

    def _in_use(self, project: OpenProject) -> set[str]:
        keys = set(self._projects.graph(project).cache_keys("full").values())
        keys |= {s.last_key for s in project.db.step_states().values()}
        return keys


def _entries(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return [d for d in folder.iterdir() if d.is_dir() and not d.name.startswith(".")]


def _remove_children(folder: Path) -> None:
    if not folder.is_dir():
        return
    for child in folder.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)
