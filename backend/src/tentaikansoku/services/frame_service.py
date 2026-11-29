"""源文件与帧：设置源文件、汇总帧列表（导入 + 代理图 + 质量）、人工选择。"""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from tentaikansoku.core.io import source_kind
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameAnalysis, FrameIndex, ProxyFrames
from tentaikansoku.pipeline.graph import Graph
from tentaikansoku.services.errors import InvalidRequestError, NotFoundError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import UserInputPayload
from tentaikansoku.services.models import (
    FrameEntry,
    FrameList,
    FrameQualityInfo,
    FrameSelectionInfo,
    SourceFileInfo,
    SourcesInfo,
    StarsInfo,
)
from tentaikansoku.services.project_service import OpenProject, ProjectService
from tentaikansoku.storage.db import StepStateRow
from tentaikansoku.storage.project_file import FrameSelection, SourceEntry

MAX_SOURCES = 10_000
FRAME_ID = re.compile(r"^[0-9a-f]{16}$")
_ARTIFACT_LRU = 16


class FrameService:
    def __init__(self, projects: ProjectService, bus: EventBus) -> None:
        self._projects = projects
        self._bus = bus
        self._loaded: OrderedDict[tuple[str, str], dict[str, Artifact]] = OrderedDict()
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 源文件
    def sources(self, project: OpenProject) -> SourcesInfo:
        return _sources_info(project.file.sources)

    def set_sources(
        self, project: OpenProject, paths: list[str], *, prefer_raw: bool = True
    ) -> SourcesInfo:
        """以 ``paths``（文件或文件夹，文件夹不递归）替换源文件列表。

        ``prefer_raw`` 为 True 时，同一文件夹中同名（不同扩展名）的 RAW 与 JPEG / TIFF 只保留 RAW。
        """
        found: dict[str, Path] = {}
        for raw in paths:
            path = Path(raw).expanduser()
            if path.is_dir():
                try:
                    candidates = [c for c in path.iterdir() if c.is_file() and source_kind(c)]
                except OSError as exc:
                    raise InvalidRequestError(
                        str(exc), message_key="errors.directory_unreadable", params={"path": raw}
                    ) from exc
            elif path.is_file():
                if source_kind(path) is None:
                    raise InvalidRequestError(
                        f"不支持的文件类型：{path.name}",
                        message_key="errors.unsupported_file",
                        params={"path": raw},
                    )
                candidates = [path]
            else:
                raise InvalidRequestError(
                    f"路径不存在：{raw}", message_key="errors.path_not_found", params={"path": raw}
                )
            for candidate in candidates:
                resolved = candidate.resolve()
                found[os.path.normcase(str(resolved))] = resolved
        if len(found) > MAX_SOURCES:
            raise InvalidRequestError(
                f"源文件过多：{len(found)}",
                message_key="errors.too_many_sources",
                params={"count": len(found), "max": MAX_SOURCES},
            )
        files = _prefer_raw(list(found.values())) if prefer_raw else list(found.values())
        files.sort(key=lambda p: (p.name.lower(), str(p).lower()))
        entries = []
        for f in files:
            st = f.stat()
            entries.append(SourceEntry(path=str(f), size=st.st_size, mtime_ns=st.st_mtime_ns))
        with project.lock:
            project.file.sources = entries
            project.file.save(project.layout.project_file)
        info = _sources_info(entries)
        self._bus.publish(
            project.id,
            UserInputPayload(
                kind="sources", summary={"count": len(entries), "total_size": info.total_size}
            ),
            actor="user",
        )
        return info

    # ---------------------------------------------------------------- 选择
    def set_selection(
        self, project: OpenProject, excluded: list[str], reference: str | None
    ) -> FrameSelectionInfo:
        for fid in [*excluded, *([reference] if reference else [])]:
            if not FRAME_ID.match(fid):
                raise InvalidRequestError(
                    f"帧 ID 不合法：{fid}",
                    message_key="errors.invalid_frame_id",
                    params={"id": fid},
                )
        unique = sorted(set(excluded))
        if reference is not None and reference in unique:
            raise InvalidRequestError(
                "基准帧不能被剔除",
                message_key="errors.reference_excluded",
                params={"id": reference},
            )
        with project.lock:
            project.file.selection = FrameSelection(excluded=unique, reference=reference)
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(
                kind="selection", summary={"excluded": len(unique), "reference": reference}
            ),
            actor="user",
        )
        return FrameSelectionInfo(excluded=unique, reference=reference)

    # ---------------------------------------------------------------- 帧列表
    def frames(self, project: OpenProject) -> FrameList:
        graph = self._projects.graph(project)
        keys = graph.cache_keys("full")
        states = project.db.step_states()
        index, ingest_key, ingested = self._resolve(
            project, graph, keys, states, "ingest", "frames"
        )
        proxies, decode_key, decoded = self._resolve(
            project, graph, keys, states, "decode", "proxies"
        )
        analysis, analyze_key, analyzed = self._resolve(
            project, graph, keys, states, "analyze", "analysis"
        )
        selection = project.file.selection
        result = FrameList(
            frames=[],
            skipped=[],
            selection=FrameSelectionInfo(
                excluded=list(selection.excluded), reference=selection.reference
            ),
            ingested=ingested,
            decoded=decoded,
            analyzed=analyzed,
        )
        if not isinstance(index, FrameIndex):
            return result

        base = f"/api/projects/{project.id}/frames"
        views = {p.id: p for p in proxies.frames} if isinstance(proxies, ProxyFrames) else {}
        qualities = (
            {q.id: q for q in analysis.frames} if isinstance(analysis, FrameAnalysis) else {}
        )
        excluded = set(selection.excluded)
        for frame in index.frames:
            quality = qualities.get(frame.id)
            result.frames.append(
                FrameEntry(
                    id=frame.id,
                    index=frame.index,
                    name=Path(frame.source).name,
                    source=frame.source,
                    kind=frame.kind,
                    width=frame.width,
                    height=frame.height,
                    metadata=frame.metadata,
                    thumbnail_url=f"{base}/{frame.id}/thumbnail?key={ingest_key}"
                    if frame.thumbnail
                    else None,
                    view_url=f"{base}/{frame.id}/view?key={decode_key}"
                    if frame.id in views
                    else None,
                    stars_url=f"{base}/{frame.id}/stars?key={analyze_key}"
                    if quality is not None and quality.stars
                    else None,
                    quality=FrameQualityInfo(
                        star_count=quality.star_count,
                        fwhm=quality.fwhm,
                        eccentricity=quality.eccentricity,
                        background=quality.background,
                        noise=quality.noise,
                        score=quality.score,
                        flags=list(quality.flags),
                    )
                    if quality is not None
                    else None,
                    excluded=frame.id in excluded,
                )
            )
        result.skipped = list(index.skipped)
        if isinstance(analysis, FrameAnalysis):
            result.recommended_reference = analysis.recommended_reference
        return result

    # ---------------------------------------------------------------- 文件
    def thumbnail_file(self, project: OpenProject, frame_id: str, key: str) -> Path:
        return self._artifact_file(project, key, f"thumbs/{frame_id}.jpg")

    def view_file(self, project: OpenProject, frame_id: str, key: str) -> Path:
        return self._artifact_file(project, key, f"view/{frame_id}.jpg")

    def stars(self, project: OpenProject, frame_id: str, key: str, limit: int) -> StarsInfo:
        path = self._artifact_file(project, key, f"stars/{frame_id}.npy")
        stars = np.load(path)[:limit]
        return StarsInfo(
            x=np.round(stars["x"], 2).tolist(),
            y=np.round(stars["y"], 2).tolist(),
            fwhm=np.round(stars["fwhm"], 2).tolist(),
            flux=stars["flux"].astype(float).tolist(),
        )

    def _artifact_file(self, project: OpenProject, key: str, rel: str) -> Path:
        path = project.cache.dir_of(key) / rel
        if not project.cache.has(key) or not path.is_file():
            raise NotFoundError(
                f"文件不存在：{key}/{rel}", message_key="errors.frame_file_not_found"
            )
        return path

    # ---------------------------------------------------------------- 产物解析
    def _resolve(
        self,
        project: OpenProject,
        graph: Graph,
        keys: Mapping[str, str],
        states: Mapping[str, StepStateRow],
        operator_id: str,
        output: str,
    ) -> tuple[Artifact | None, str | None, bool]:
        """找到模板中使用 ``operator_id`` 的步骤的产物。

        当前参数下的缓存存在时返回它（``fresh=True``）；否则退回该步骤最近一次运行的产物
        （``fresh=False``，界面据此提示「已过期」）。
        """
        step = next((s for s in graph.order if graph.nodes[s].operator.id == operator_id), None)
        if step is None:
            return None, None, False
        key, fresh = keys[step], True
        if not project.cache.has(key):
            state = states.get(step)
            if state is None or not project.cache.has(state.last_key):
                return None, None, False
            key, fresh = state.last_key, False
        return self._load(project, key).get(output), key, fresh

    def _load(self, project: OpenProject, key: str) -> dict[str, Artifact]:
        cache_id = (project.id, key)
        with self._lock:
            hit = self._loaded.get(cache_id)
            if hit is not None:
                self._loaded.move_to_end(cache_id)
                return hit
        outputs = project.cache.load(key)  # 同一键的产物不可变，可安全缓存
        with self._lock:
            self._loaded[cache_id] = outputs
            while len(self._loaded) > _ARTIFACT_LRU:
                self._loaded.popitem(last=False)
        return outputs


def _prefer_raw(files: list[Path]) -> list[Path]:
    """同一文件夹内同名的 RAW 与常规图像只保留 RAW。"""
    raw_stems = {(p.parent, p.stem.lower()) for p in files if source_kind(p) == "raw"}
    return [
        p for p in files if source_kind(p) == "raw" or (p.parent, p.stem.lower()) not in raw_stems
    ]


def _sources_info(entries: list[SourceEntry]) -> SourcesInfo:
    return SourcesInfo(
        files=[SourceFileInfo(path=e.path, name=Path(e.path).name, size=e.size) for e in entries],
        total_size=sum(e.size for e in entries),
    )
