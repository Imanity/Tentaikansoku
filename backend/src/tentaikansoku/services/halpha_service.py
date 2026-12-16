"""外部观测结果层：设置持久化与只读快照草稿的任务编排。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from pydantic import BaseModel, Field

from tentaikansoku.pipeline.artifacts import ImageLayer
from tentaikansoku.pipeline.frames import FrameAnalysis
from tentaikansoku.pipeline.graph import Graph, PipelineTemplate, StepSpec
from tentaikansoku.pipeline.halpha import (
    LICENSE_URL,
    SURVEY_FILES,
    SURVEY_URL,
    FrozenArtifact,
    HalphaEnhancement,
    HalphaSnapshotInput,
)
from tentaikansoku.pipeline.operators.halpha_prototype import SkySolution
from tentaikansoku.services.artifact_reader import ArtifactReader
from tentaikansoku.services.errors import ConflictError, InvalidRequestError, NotFoundError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import UserInputPayload
from tentaikansoku.services.job_manager import JobManager
from tentaikansoku.services.models import ResultPreviewJob, preview_url
from tentaikansoku.services.project_service import OpenProject, ProjectService, project_inputs
from tentaikansoku.storage.project_file import HalphaSettings


class HalphaInfo(BaseModel):
    settings: HalphaSettings
    available: bool
    ready: bool
    source: str = "Finkbeiner v1.1 · WHAM / VTSS / SHASSA · 6′"
    source_url: str = SURVEY_URL
    license_url: str = LICENSE_URL
    fresh: bool = False
    matches: int | None = None
    validation_rms_px: float | None = None
    validation_p95_px: float | None = None
    source_hashes: dict[str, str] = Field(default_factory=dict)


class HalphaPreviewRequest(BaseModel):
    settings: HalphaSettings
    expected_key: str = Field(pattern=r"^[0-9a-f]{32}$")


class HalphaPreviewInfo(BaseModel):
    before_url: str
    result_url: str


class HalphaService:
    def __init__(
        self, projects: ProjectService, jobs: JobManager, reader: ArtifactReader, bus: EventBus
    ) -> None:
        self._projects = projects
        self._jobs = jobs
        self._reader = reader
        self._bus = bus

    def info(self, project: OpenProject) -> HalphaInfo:
        snap = self._reader.snapshot(project)
        base = snap.resolve("star_reduce", "image")
        final = snap.resolve("meteor_paste", "image")
        solution = snap.resolve("halpha_solve", "solution")
        layer = snap.resolve("halpha_layer", "enhancement")
        info = HalphaInfo(
            settings=project.file.halpha,
            available=all(importlib.util.find_spec(m) is not None for m in ["astropy", "tetra3"]),
            ready=base.fresh and final.fresh and isinstance(base.artifact, ImageLayer),
            fresh=layer.fresh,
        )
        if isinstance(solution.artifact, SkySolution):
            info.matches = solution.artifact.matches
            info.validation_rms_px = solution.artifact.validation_rms_px
            info.validation_p95_px = solution.artifact.validation_p95_px
        if isinstance(layer.artifact, HalphaEnhancement):
            info.source_hashes = layer.artifact.source_hashes
        return info

    def _validate(self, project: OpenProject, settings: HalphaSettings) -> HalphaSettings:
        if project.file.template not in ("fixed", "tracking"):
            raise InvalidRequestError("该模板不支持 Hα", message_key="errors.halpha_unavailable")
        settings = settings.model_copy(deep=True)
        if settings.directory:
            settings.directory = str(Path(settings.directory).expanduser().resolve())
        if settings.active:
            if not all(importlib.util.find_spec(m) is not None for m in ["astropy", "tetra3"]):
                raise InvalidRequestError(
                    "请安装 halpha 可选组件", message_key="errors.halpha_dependencies"
                )
            if not settings.directory or not all(
                (Path(settings.directory) / n).is_file() for n in SURVEY_FILES
            ):
                raise InvalidRequestError(
                    "请选择包含三个巡天 FITS 的目录", message_key="errors.halpha_source"
                )
        return settings

    def save(self, project: OpenProject, settings: HalphaSettings) -> HalphaInfo:
        if self._jobs.active_job(project.id) is not None:
            raise ConflictError(
                "有任务运行中，不能修改 Hα", message_key="errors.job_already_running"
            )
        settings = self._validate(project, settings)
        with project.lock:
            project.file.halpha = settings
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(
                kind="halpha",
                summary={
                    "enabled": settings.enabled,
                    "strength": settings.strength,
                    "exclusions": len(settings.exclusions),
                },
            ),
            actor="user",
        )
        return self.info(project)

    def preview(self, project: OpenProject, request: HalphaPreviewRequest) -> ResultPreviewJob:
        settings = self._validate(project, request.settings)
        snap = self._reader.snapshot(project)
        final = snap.resolve("meteor_paste", "image")
        if not final.fresh or final.key != request.expected_key:
            raise ConflictError(
                "正式成片已改变，请刷新后重试", message_key="errors.result_preview_stale"
            )
        resolved = {
            name: snap.resolve(op, output)
            for name, op, output in [
                ("image", "star_reduce", "image"),
                ("protection", "gradient_remove", "image"),
                ("mask", "segment", "mask"),
                ("view_mask", "panorama_view", "mask"),
                ("view", "panorama_view", "view"),
                ("analysis", "analyze", "analysis"),
                ("transforms", "align", "transforms"),
            ]
        }
        if any(not v.fresh or v.key is None or v.artifact is None for v in resolved.values()):
            raise ConflictError("预览输入已经过期", message_key="errors.result_preview_stale")
        frozen = {}
        reference = getattr(resolved["transforms"].artifact, "reference", None)
        for name, value in resolved.items():
            assert value.artifact is not None
            assert value.key is not None
            artifact = value.artifact
            if isinstance(artifact, FrameAnalysis):
                artifact = artifact.model_copy(
                    update={"frames": [f for f in artifact.frames if f.id == reference]}
                )
            frozen[name] = FrozenArtifact(
                key=value.key, kind=artifact.kind, data=artifact.model_dump(mode="json")
            )
        copy = project.file.model_copy(update={"halpha": settings})
        configured = project_inputs(copy)
        steps = [
            StepSpec(
                id="ha_draft_source",
                operator="halpha_snapshot",
                inputs={"snapshot": "project.snapshot"},
            )
        ]
        overrides = {}
        output = "ha_draft_source.image"
        if settings.active:
            steps.extend(
                [
                    StepSpec(
                        id="ha_draft_solve",
                        operator="halpha_solve",
                        inputs={
                            "analysis": "ha_draft_source.analysis",
                            "transforms": "ha_draft_source.transforms",
                            "mask": "ha_draft_source.mask",
                        },
                    ),
                    StepSpec(
                        id="ha_draft_project",
                        operator="halpha_project",
                        inputs={
                            "solution": "ha_draft_solve.solution",
                            "survey": "project.halpha_survey",
                            "view": "ha_draft_source.view",
                        },
                    ),
                    StepSpec(
                        id="ha_draft_layer",
                        operator="halpha_layer",
                        inputs={
                            "image": "ha_draft_source.protection",
                            "mask": "ha_draft_source.view_mask",
                            "projection": "ha_draft_project.projection",
                            "solution": "ha_draft_solve.solution",
                            "regions": "project.halpha_regions",
                        },
                    ),
                    StepSpec(
                        id="ha_draft_apply",
                        operator="halpha_apply",
                        inputs={
                            "image": "ha_draft_source.image",
                            "enhancement": "ha_draft_layer.enhancement",
                        },
                    ),
                ]
            )
            overrides["ha_draft_apply"] = {"strength": settings.strength}
            output = "ha_draft_apply.image"
        steps.append(
            StepSpec(
                id="ha_preview",
                operator="halpha_compare",
                inputs={"image": output, "base": "ha_draft_source.image"},
            )
        )
        graph = Graph.build(
            PipelineTemplate(id="halpha_preview", title="Hα 底图草稿", steps=steps),
            overrides,
            self._projects.registry,
            {
                "snapshot": HalphaSnapshotInput(artifacts=frozen).bind(
                    project.layout.artifacts_dir
                ),
                "halpha_survey": configured["halpha_survey"],
                "halpha_regions": configured["halpha_regions"],
            },
        )
        job = self._jobs.submit_graph(project.id, graph, target="ha_preview", scale="proxy")
        return ResultPreviewJob(job=job.info(), cache_key=graph.cache_keys("proxy")["ha_preview"])

    def preview_info(self, project: OpenProject, key: str) -> HalphaPreviewInfo:
        if not project.cache.has(key):
            raise NotFoundError("Hα 草稿不存在", message_key="errors.not_found")
        image = self._reader.load(project, key).get("image")
        if (
            not isinstance(image, ImageLayer)
            or not (project.layout.previews_dir / key / "before.png").is_file()
        ):
            raise NotFoundError("Hα 草稿不存在", message_key="errors.not_found")
        return HalphaPreviewInfo(
            before_url=preview_url(project.id, key, "before"),
            result_url=preview_url(project.id, key, "result"),
        )
