"""固定机位天空全景：持久化设置与独立后台任务。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from tentaikansoku.pipeline.graph import Graph, PipelineTemplate, StepSpec
from tentaikansoku.pipeline.operator import Scale
from tentaikansoku.pipeline.operators.export import ExportFiles
from tentaikansoku.pipeline.panorama import (
    FrozenPanoramaArtifact,
    PanoramaRender,
    PanoramaRenderInput,
    PanoramaSources,
    SkyPanorama,
)
from tentaikansoku.pipeline.panorama_gain import PanoramaGainDiagnostic, PanoramaGainReport
from tentaikansoku.services.artifact_reader import ArtifactReader
from tentaikansoku.services.errors import ConflictError, InvalidRequestError, NotFoundError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import UserInputPayload
from tentaikansoku.services.job_manager import JobManager
from tentaikansoku.services.models import ExportFileInfo, JobInfo, preview_url
from tentaikansoku.services.project_service import OpenProject, ProjectService
from tentaikansoku.storage.panorama import PanoramaSettings, PanoramaView


class PanoramaGroundOption(BaseModel):
    id: str
    name: str
    time_seconds: float


class PanoramaInfo(BaseModel):
    settings: PanoramaSettings
    ready: bool = False
    available: bool = True
    atlas_key: str | None = None
    width: int = 0
    height: int = 0
    valid_fraction: float = 0
    rms_px: float | None = None
    time_min: float = 0
    time_max: float = 0
    epoch_label: str | None = None
    frames: list[PanoramaGroundOption] = Field(default_factory=list)
    skipped_frames: int = 0
    preview_url: str | None = None
    photometry_applied: bool = False
    photometry_before: float | None = None
    photometry_after: float | None = None
    photometry_shadow_limited: int = 0
    photometry_model: str = "none"
    photometry_spatial_fallback: bool = False
    photometry_shared_fallback: bool = False
    photometry_shared_reason: str | None = None
    photometry_output_scale: float = 1
    photometry_regional_preview_url: str | None = None
    photometry_regional_supported: int = 0
    photometry_regional_unsupported: int = 0
    photometry_regional_worsened: int = 0
    photometry_boundary_supported: int = 0
    photometry_boundary_unsupported: int = 0
    photometry_boundary_worsened: int = 0
    photometry_boundary_candidate_limited: int = 0
    photometry_boundary_sampling_limited: int = 0
    seam_changed_fraction: float | None = None
    seam_partial: bool = False
    gain_diagnostic_key: str | None = None
    gain_diagnostic: PanoramaGainReport | None = None
    gain_preview_url: str | None = None


class PanoramaViewRequest(BaseModel):
    atlas_key: str = Field(pattern=r"^[0-9a-f]{32}$")
    view: PanoramaView
    export: bool = False
    format: Literal["png16", "tiff16"] = "png16"


class PanoramaJob(BaseModel):
    job: JobInfo
    cache_key: str
    preview_key: str


class PanoramaOutput(BaseModel):
    preview_url: str | None = None
    valid_fraction: float | None = None
    width: int = 0
    height: int = 0
    exports: list[ExportFileInfo] = Field(default_factory=list)
    gain_diagnostic: PanoramaGainReport | None = None


class PanoramaService:
    def __init__(
        self, projects: ProjectService, jobs: JobManager, reader: ArtifactReader, bus: EventBus
    ) -> None:
        self._projects, self._jobs, self._reader, self._bus = projects, jobs, reader, bus

    def _sources(self, project: OpenProject) -> PanoramaSources:
        if project.file.template != "fixed":
            raise InvalidRequestError(
                "首版天空全景仅支持固定机位项目", message_key="errors.panorama_fixed_only"
            )
        snapshot = self._reader.snapshot(project)
        resolved = {
            name: snapshot.resolve(op, output)
            for name, op, output in [
                ("frames", "ingest", "frames"),
                ("proxies", "decode", "proxies"),
                ("analysis", "analyze", "analysis"),
                ("mask", "segment", "mask"),
            ]
        }
        frozen = {}
        for name, value in resolved.items():
            if not value.fresh or value.key is None or value.artifact is None:
                raise ConflictError(
                    "请先完成照片分析并审核天空蒙版", message_key="errors.panorama_inputs_not_ready"
                )
            frozen[name] = FrozenPanoramaArtifact(
                key=value.key, kind=value.artifact.kind, data=value.artifact.model_dump(mode="json")
            )
        return PanoramaSources(**frozen, excluded=list(project.file.selection.excluded)).bind(
            project.layout.artifacts_dir
        )

    def _graph(self, project: OpenProject) -> Graph:
        return Graph.build(
            PipelineTemplate(
                id="sky_panorama",
                title="天空全景",
                steps=[
                    StepSpec(
                        id="pano_geometry",
                        operator="panorama_geometry",
                        inputs={"sources": "project.panorama_sources"},
                    ),
                    StepSpec(
                        id="pano_photometry",
                        operator="panorama_photometry",
                        inputs={
                            "sources": "project.panorama_sources",
                            "geometry": "pano_geometry.geometry",
                        },
                    ),
                    StepSpec(
                        id="pano_atlas",
                        operator="sky_panorama",
                        inputs={
                            "sources": "project.panorama_sources",
                            "geometry": "pano_geometry.geometry",
                            "photometry": "pano_photometry.photometry",
                        },
                    ),
                ],
            ),
            {
                "pano_geometry": {"focal_35mm": project.file.panorama.focal_35mm},
                "pano_photometry": {"mode": project.file.panorama.photometric},
                "pano_atlas": {
                    "max_frames": project.file.panorama.max_frames,
                    "fusion": project.file.panorama.fusion,
                },
            },
            self._projects.registry,
            {"panorama_sources": self._sources(project)},
        )

    def _diagnostic_graph(self, project: OpenProject) -> Graph:
        return Graph.build(
            PipelineTemplate(
                id="panorama_gain_diagnostic",
                title="恒星通量诊断",
                steps=[
                    StepSpec(
                        id="pano_geometry",
                        operator="panorama_geometry",
                        inputs={"sources": "project.panorama_sources"},
                    ),
                    StepSpec(
                        id="pano_gain",
                        operator="panorama_gain_diagnostic",
                        inputs={
                            "sources": "project.panorama_sources",
                            "geometry": "pano_geometry.geometry",
                        },
                    ),
                ],
            ),
            {"pano_geometry": {"focal_35mm": project.file.panorama.focal_35mm}},
            self._projects.registry,
            {"panorama_sources": self._sources(project)},
        )

    def diagnose_gain(self, project: OpenProject) -> PanoramaJob:
        with project.lock:
            self._idle(project)
            graph = self._diagnostic_graph(project)
            job = self._jobs.submit_graph(project.id, graph, target="pano_gain", scale="full")
        key = graph.cache_keys("full")["pano_gain"]
        return PanoramaJob(job=job.info(), cache_key=key, preview_key=key)

    def info(self, project: OpenProject) -> PanoramaInfo:
        result = PanoramaInfo(
            settings=project.file.panorama, available=project.file.template == "fixed"
        )
        if not result.available:
            return result
        try:
            graph = self._graph(project)
        except ConflictError:
            return result
        result.ready = True
        diagnostic_key = self._diagnostic_graph(project).cache_keys("full")["pano_gain"]
        if project.cache.has(diagnostic_key):
            diagnostic = self._reader.load(project, diagnostic_key).get("diagnostic")
            if isinstance(diagnostic, PanoramaGainDiagnostic):
                result.gain_diagnostic_key = diagnostic_key
                result.gain_diagnostic = diagnostic.report
                result.gain_preview_url = preview_url(project.id, diagnostic_key, "measurements")
        key = graph.cache_keys("full")["pano_atlas"]
        if not project.cache.has(key):
            return result
        atlas = self._reader.load(project, key).get("atlas")
        if not isinstance(atlas, SkyPanorama):
            return result
        result.atlas_key, result.width, result.height = key, atlas.width, atlas.height
        result.valid_fraction, result.rms_px = atlas.valid_fraction, atlas.geometry.rms_px
        if atlas.seam is not None:
            result.seam_changed_fraction = atlas.seam.changed_fraction
            result.seam_partial = (
                atlas.seam.pairs < atlas.seam.total_pairs or atlas.seam.limited_pairs > 0
            )
        if atlas.photometry is not None:
            result.photometry_applied = atlas.photometry.applied
            validation = atlas.photometry.shared_validation
            if validation is not None and validation.regional is not None:
                regional = validation.regional
                result.photometry_regional_supported = regional.supported
                result.photometry_regional_unsupported = regional.unsupported
                result.photometry_regional_worsened = regional.worsened
                result.photometry_boundary_supported = regional.boundary_supported
                result.photometry_boundary_unsupported = regional.boundary_unsupported
                result.photometry_boundary_worsened = regional.boundary_worsened
                result.photometry_boundary_candidate_limited = regional.boundary_candidate_limited
                result.photometry_boundary_sampling_limited = regional.boundary_sampling_limited
                photometry_key = graph.cache_keys("full")["pano_photometry"]
                if regional.cells and project.cache.has(photometry_key):
                    result.photometry_regional_preview_url = preview_url(
                        project.id, photometry_key, "regional_validation"
                    )
            result.photometry_before = atlas.photometry.validation_before
            result.photometry_after = atlas.photometry.validation_after
            result.photometry_shadow_limited = atlas.photometry.shadow_limited_frames
            result.photometry_model = atlas.photometry.model
            result.photometry_spatial_fallback = atlas.photometry.spatial_fallback
            result.photometry_shared_fallback = atlas.photometry.shared_fallback
            result.photometry_shared_reason = atlas.photometry.shared_reason
            result.photometry_output_scale = atlas.photometry.output_scale
        result.frames = [
            PanoramaGroundOption(
                id=f.frame.id,
                name=Path(f.frame.source).name,
                time_seconds=f.seconds - atlas.geometry.epoch,
            )
            for f in atlas.geometry.frames
        ]
        result.time_min = min(f.time_seconds for f in result.frames)
        result.time_max = max(f.time_seconds for f in result.frames)
        anchor = next(f for f in atlas.geometry.frames if f.frame.id == atlas.geometry.anchor)
        result.epoch_label = (
            anchor.frame.metadata.captured_local or anchor.frame.metadata.captured_utc
        )
        result.skipped_frames = len(atlas.geometry.skipped)
        result.preview_url = preview_url(project.id, key, "result")
        return result

    def _idle(self, project: OpenProject) -> None:
        if self._jobs.active_job(project.id) is not None:
            raise ConflictError("已有任务运行中", message_key="errors.job_already_running")

    def save(self, project: OpenProject, settings: PanoramaSettings) -> PanoramaInfo:
        with project.lock:
            self._idle(project)
            project.file.panorama = settings
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(
                kind="panorama",
                summary={
                    "max_frames": settings.max_frames,
                    "mode": settings.view.mode,
                    "photometric": settings.photometric,
                },
            ),
            actor="user",
        )
        return self.info(project)

    def build(self, project: OpenProject, settings: PanoramaSettings) -> PanoramaJob:
        self._sources(project)
        with project.lock:
            self.save(project, settings)
            graph = self._graph(project)
            job = self._jobs.submit_graph(project.id, graph, target="pano_atlas", scale="full")
        key = graph.cache_keys("full")["pano_atlas"]
        return PanoramaJob(job=job.info(), cache_key=key, preview_key=key)

    def render(self, project: OpenProject, request: PanoramaViewRequest) -> PanoramaJob:
        with project.lock:
            self._idle(project)
            graph = self._graph(project)
            expected = graph.cache_keys("full")["pano_atlas"]
            if expected != request.atlas_key or not project.cache.has(expected):
                raise ConflictError(
                    "天空输入或选源参数已经改变，请重新生成全景",
                    message_key="errors.panorama_stale",
                )
            atlas = self._reader.load(project, expected).get("atlas")
            assert isinstance(atlas, SkyPanorama)
            times = [f.seconds - atlas.geometry.epoch for f in atlas.geometry.frames]
            if (
                request.view.mode == "view"
                and not min(times) - 0.001 <= request.view.time_seconds <= max(times) + 0.001
            ):
                raise InvalidRequestError(
                    "显示时间超出拍摄范围", message_key="errors.panorama_time_range"
                )
            if request.view.ground_frame and request.view.ground_frame not in {
                f.frame.id for f in atlas.geometry.frames
            }:
                raise InvalidRequestError(
                    "地景帧不在全景输入中", message_key="errors.panorama_ground_frame"
                )
            steps = [
                StepSpec(
                    id="pano_view",
                    operator="panorama_render",
                    inputs={"input": "project.panorama_view"},
                )
            ]
            if request.export:
                steps.append(
                    StepSpec(
                        id="pano_export",
                        operator="panorama_export",
                        inputs={"render": "pano_view.render", "input": "project.panorama_view"},
                    )
                )
            graph = Graph.build(
                PipelineTemplate(id="panorama_view", title="全景取景", steps=steps),
                {"pano_export": {"format": request.format}} if request.export else {},
                self._projects.registry,
                {
                    "panorama_view": PanoramaRenderInput(
                        atlas_key=expected, atlas=atlas, view=request.view
                    ).bind(project.layout.artifacts_dir)
                },
            )
            scale: Scale = "full" if request.export else "proxy"
            target = "pano_export" if request.export else "pano_view"
            job = self._jobs.submit_graph(project.id, graph, target=target, scale=scale)
            project.file.panorama = project.file.panorama.model_copy(update={"view": request.view})
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(
                kind="panorama_view",
                summary={
                    "time_seconds": request.view.time_seconds,
                    "mode": request.view.mode,
                    "export": request.export,
                },
            ),
            actor="user",
        )
        keys = graph.cache_keys(scale)
        return PanoramaJob(job=job.info(), cache_key=keys[target], preview_key=keys["pano_view"])

    def output(self, project: OpenProject, key: str) -> PanoramaOutput:
        if not project.cache.has(key):
            raise NotFoundError("全景产物不存在", message_key="errors.not_found")
        outputs = self._reader.load(project, key)
        result = PanoramaOutput()
        diagnostic = outputs.get("diagnostic")
        if isinstance(diagnostic, PanoramaGainDiagnostic):
            result.gain_diagnostic = diagnostic.report
        render = outputs.get("render")
        atlas = outputs.get("atlas")
        image = (
            render
            if isinstance(render, PanoramaRender)
            else atlas
            if isinstance(atlas, SkyPanorama)
            else None
        )
        if image is not None:
            result.width, result.height, result.valid_fraction = (
                image.width,
                image.height,
                image.valid_fraction,
            )
            result.preview_url = preview_url(project.id, key, "result")
        files = outputs.get("files")
        if isinstance(files, ExportFiles):
            result.exports = [
                ExportFileInfo(
                    name=f.name,
                    format=f.format,
                    size=f.size,
                    url=f"/api/projects/{project.id}/exports/{key}/{f.name}",
                )
                for f in files.files
            ]
        return result
