"""源文件与帧：设置源文件、汇总帧列表（导入 + 代理图 + 质量）、人工选择。"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from tentaikansoku.core.io import source_kind
from tentaikansoku.pipeline.alignment import TransformSet
from tentaikansoku.pipeline.frames import FrameAnalysis, FrameIndex, ProxyFrames, ScenarioResult
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.services.artifact_reader import ArtifactReader
from tentaikansoku.services.errors import InvalidRequestError, NotFoundError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import UserInputPayload
from tentaikansoku.services.models import (
    CalibrationInfo,
    FrameAlignmentInfo,
    FrameEntry,
    FrameList,
    FrameQualityInfo,
    FrameSelectionInfo,
    GradientExclusionsInfo,
    GroundFramesInfo,
    MaskStrokesInfo,
    ScenarioInfo,
    SourceFileInfo,
    SourcesInfo,
    StarsInfo,
)
from tentaikansoku.services.project_service import OpenProject, ProjectService
from tentaikansoku.storage.project_file import (
    CalibrationEntry,
    ExclusionStroke,
    FrameSelection,
    MaskStroke,
    SourceEntry,
)

MAX_SOURCES = 10_000
MAX_STROKE_POINTS_TOTAL = 100_000
FRAME_ID = re.compile(r"^[0-9a-f]{16}$")


class FrameService:
    def __init__(self, reader: ArtifactReader, bus: EventBus, projects: ProjectService) -> None:
        self._reader = reader
        self._bus = bus
        self._projects = projects

    # ---------------------------------------------------------------- 源文件
    def sources(self, project: OpenProject) -> SourcesInfo:
        return _sources_info(project.file.sources)

    def set_sources(
        self, project: OpenProject, paths: list[str], *, prefer_raw: bool = True
    ) -> SourcesInfo:
        """以 ``paths``（文件或文件夹，文件夹不递归）替换源文件列表。

        ``prefer_raw`` 为 True 时，同一文件夹中同名（不同扩展名）的 RAW 与 JPEG / TIFF 只保留 RAW。
        """
        entries = _expand_sources(paths, prefer_raw=prefer_raw)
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
        # 按第一张照片的等效焦距推荐预设（用户手动选过预设时不变）
        self._projects.auto_preset(project)
        return info

    # ---------------------------------------------------------------- 场景识别
    def scenario(self, project: OpenProject) -> ScenarioInfo:
        resolved = self._reader.snapshot(project).resolve("scenario", "scenario")
        info = ScenarioInfo(current_template=project.file.template)
        result = resolved.artifact
        if isinstance(result, ScenarioResult):
            scene = result.scene if result.scene in ("fixed", "tracking", "panorama") else "unknown"
            info = ScenarioInfo(
                scene=scene,
                confidence=result.confidence,
                reasons=list(result.reasons),
                recommended_template=result.recommended_template,
                current_template=project.file.template,
                fresh=resolved.fresh,
                star_motion_px=result.star_motion_px,
                ground_shift_px=result.ground_shift_px,
            )
        return info

    # ---------------------------------------------------------------- 地景帧
    def set_ground_frames(self, project: OpenProject, frames: list[str]) -> GroundFramesInfo:
        """整体替换指定的地景帧（STK-11）；地景堆栈（跟踪模式下还有天地分离与天空堆栈）随之过期。"""
        for fid in frames:
            if not FRAME_ID.match(fid):
                raise InvalidRequestError(
                    f"帧 ID 不合法：{fid}",
                    message_key="errors.invalid_frame_id",
                    params={"id": fid},
                )
        unique = sorted(set(frames))
        with project.lock:
            project.file.ground_frames = unique
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(kind="ground_frames", summary={"frames": len(unique)}),
            actor="user",
        )
        return GroundFramesInfo(frames=unique)

    # ---------------------------------------------------------------- 校准帧
    def calibration(self, project: OpenProject) -> CalibrationInfo:
        cal = project.file.calibration
        return CalibrationInfo(
            darks=_sources_info(cal.darks).files,
            flats=_sources_info(cal.flats).files,
            biases=_sources_info(cal.biases).files,
        )

    def set_calibration(
        self, project: OpenProject, darks: list[str], flats: list[str], biases: list[str]
    ) -> CalibrationInfo:
        """整体替换校准帧（只收 RAW）。校准步骤及其下游随之过期。"""
        entry = CalibrationEntry(
            darks=_expand_sources(darks, prefer_raw=True, raw_only=True),
            flats=_expand_sources(flats, prefer_raw=True, raw_only=True),
            biases=_expand_sources(biases, prefer_raw=True, raw_only=True),
        )
        with project.lock:
            project.file.calibration = entry
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(
                kind="calibration",
                summary={
                    "darks": len(entry.darks),
                    "flats": len(entry.flats),
                    "biases": len(entry.biases),
                },
            ),
            actor="user",
        )
        return self.calibration(project)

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

    # ---------------------------------------------------------------- 蒙版笔刷
    def mask_strokes(self, project: OpenProject) -> MaskStrokesInfo:
        return MaskStrokesInfo(strokes=list(project.file.mask_strokes))

    def set_mask_strokes(self, project: OpenProject, strokes: list[MaskStroke]) -> MaskStrokesInfo:
        """以 ``strokes`` 整体替换蒙版笔刷（项目输入 ``project.mask_strokes``）。"""
        total = sum(len(s.points) for s in strokes)
        if total > MAX_STROKE_POINTS_TOTAL:
            raise InvalidRequestError(
                f"笔迹点太多：{total}",
                message_key="errors.too_many_stroke_points",
                params={"count": total, "max": MAX_STROKE_POINTS_TOTAL},
            )
        with project.lock:
            project.file.mask_strokes = list(strokes)
            project.file.save(project.layout.project_file)
        counts = {label: sum(s.label == label for s in strokes) for label in ("sky", "ground")}
        self._bus.publish(
            project.id,
            UserInputPayload(
                kind="mask_strokes",
                summary={"strokes": len(strokes), "points": total, **counts},
            ),
            actor="user",
        )
        return self.mask_strokes(project)

    # ---------------------------------------------------------------- 梯度排除区域
    def gradient_exclusions(self, project: OpenProject) -> GradientExclusionsInfo:
        return GradientExclusionsInfo(strokes=list(project.file.gradient_exclusions))

    def set_gradient_exclusions(
        self, project: OpenProject, strokes: list[ExclusionStroke]
    ) -> GradientExclusionsInfo:
        """以 ``strokes`` 整体替换梯度排除区域（项目输入 ``project.gradient_exclusions``）。"""
        total = sum(len(s.points) for s in strokes)
        if total > MAX_STROKE_POINTS_TOTAL:
            raise InvalidRequestError(
                f"笔迹点太多：{total}",
                message_key="errors.too_many_stroke_points",
                params={"count": total, "max": MAX_STROKE_POINTS_TOTAL},
            )
        with project.lock:
            project.file.gradient_exclusions = list(strokes)
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(
                kind="gradient_exclusions",
                summary={
                    "strokes": len(strokes),
                    "points": total,
                    "exclude": sum(s.label == "exclude" for s in strokes),
                },
            ),
            actor="user",
        )
        return self.gradient_exclusions(project)

    # ---------------------------------------------------------------- 帧列表
    def frames(self, project: OpenProject) -> FrameList:
        snap = self._reader.snapshot(project)
        ingest = snap.resolve("ingest", "frames")
        decode = snap.resolve("decode", "proxies")
        analyze = snap.resolve("analyze", "analysis")
        align = snap.resolve("align", "transforms")
        segment = snap.resolve("segment", "mask")
        index, proxies, analysis = ingest.artifact, decode.artifact, analyze.artifact
        transforms = align.artifact
        selection = project.file.selection
        result = FrameList(
            frames=[],
            skipped=[],
            selection=FrameSelectionInfo(
                excluded=list(selection.excluded), reference=selection.reference
            ),
            ingested=ingest.fresh,
            decoded=decode.fresh,
            analyzed=analyze.fresh,
            aligned=align.fresh,
            ground_frames=list(project.file.ground_frames),
        )
        if not isinstance(index, FrameIndex):
            return result

        base = f"/api/projects/{project.id}/frames"
        views = {p.id: p for p in proxies.frames} if isinstance(proxies, ProxyFrames) else {}
        qualities = (
            {q.id: q for q in analysis.frames} if isinstance(analysis, FrameAnalysis) else {}
        )
        alignments = (
            {a.id: a for a in transforms.frames} if isinstance(transforms, TransformSet) else {}
        )
        excluded = set(selection.excluded)
        for frame in index.frames:
            quality = qualities.get(frame.id)
            aligned = alignments.get(frame.id)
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
                    thumbnail_url=f"{base}/{frame.id}/thumbnail?key={ingest.key}"
                    if frame.thumbnail
                    else None,
                    view_url=f"{base}/{frame.id}/view?key={decode.key}"
                    if frame.id in views
                    else None,
                    stars_url=f"{base}/{frame.id}/stars?key={analyze.key}"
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
                    alignment=FrameAlignmentInfo(
                        status=aligned.status,
                        matched=aligned.matched,
                        rms_px=aligned.rms_px,
                        reason=aligned.reason,
                    )
                    if aligned is not None
                    else None,
                    excluded=frame.id in excluded,
                )
            )
        result.skipped = list(index.skipped)
        if isinstance(analysis, FrameAnalysis):
            result.recommended_reference = analysis.recommended_reference
        if isinstance(transforms, TransformSet):
            result.aligned_reference = transforms.reference
        mask = segment.artifact
        if isinstance(mask, SkyMask) and mask.overlay and mask.has_ground:
            result.mask_overlay_url = (
                f"/api/projects/{project.id}/mask/overlay.png?key={segment.key}"
            )
            result.mask_fresh = segment.fresh
        return result

    def mask_overlay_file(self, project: OpenProject, key: str) -> Path:
        return self._artifact_file(project, key, "overlay.png")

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


def _expand_sources(
    paths: list[str], *, prefer_raw: bool, raw_only: bool = False
) -> list[SourceEntry]:
    """文件或文件夹（不递归）展开为源文件条目，按文件名排序。``raw_only`` 时只保留 RAW。"""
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
    if raw_only:
        files = [f for f in files if source_kind(f) == "raw"]
    files.sort(key=lambda p: (p.name.lower(), str(p).lower()))
    entries = []
    for f in files:
        st = f.stat()
        entries.append(SourceEntry(path=str(f), size=st.st_size, mtime_ns=st.st_mtime_ns))
    return entries
