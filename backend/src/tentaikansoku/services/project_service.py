"""项目服务：新建 / 打开项目、步骤参数、项目概要（含步骤状态推导）。"""

from __future__ import annotations

import re
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from tentaikansoku.core.errors import TentaikansokuError
from tentaikansoku.core.io.metadata import read_metadata
from tentaikansoku.pipeline.alignment import FrameSelectionInput
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.background import GradientExclusionsInput
from tentaikansoku.pipeline.cache import ArtifactCache
from tentaikansoku.pipeline.calibration import CalibrationInput
from tentaikansoku.pipeline.frames import GroundFramesInput, SourceFile, SourceList
from tentaikansoku.pipeline.graph import Graph, GraphError
from tentaikansoku.pipeline.halpha import SURVEY_FILES, HalphaRegionsInput, HalphaSurveyInput
from tentaikansoku.pipeline.meteors import MeteorRefinementInput, MeteorReviewInput
from tentaikansoku.pipeline.models import sky_model_input
from tentaikansoku.pipeline.observer import StepStatus
from tentaikansoku.pipeline.panorama import PanoramaOutputInput, PanoramaViewInput
from tentaikansoku.pipeline.presets import (
    DEFAULT_PRESETS,
    PRESETS,
    Preset,
    get_preset,
    merge_params,
    presets_for,
    recommend_preset,
)
from tentaikansoku.pipeline.registry import OperatorRegistry
from tentaikansoku.pipeline.review import ReviewPolicy, needs_review, read_review
from tentaikansoku.pipeline.segmentation import MaskStrokesInput
from tentaikansoku.pipeline.templates import TEMPLATES, get_template, with_halpha
from tentaikansoku.services.error_hints import error_hint
from tentaikansoku.services.errors import ConflictError, InvalidRequestError, NotFoundError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import JobFinishedPayload, LogPayload, UserInputPayload
from tentaikansoku.services.models import (
    JobInfo,
    OperatorInfo,
    PresetInfo,
    PreviewInfo,
    ProjectSummary,
    RecentProject,
    StepInfo,
    StepParams,
    TemplateInfo,
    preview_url,
)
from tentaikansoku.storage.db import ProjectDB, StepStateRow
from tentaikansoku.storage.layout import PROJECT_FILE, PROJECT_SUFFIX, ProjectLayout
from tentaikansoku.storage.project_file import (
    ProjectFile,
    ProjectFileError,
    SourceEntry,
    migrate_meteor_params,
)
from tentaikansoku.storage.recent import RecentProjects
from tentaikansoku.storage.user_presets import UserPresetEntry, UserPresets, is_user_preset

_INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MAX_APPROVED_REVIEWS = 200
_MAX_NAME = 100


@dataclass
class OpenProject:
    layout: ProjectLayout
    file: ProjectFile
    db: ProjectDB
    lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def id(self) -> str:
        return self.file.id

    @property
    def cache(self) -> ArtifactCache:
        return ArtifactCache(self.layout.artifacts_dir)


class ProjectService:
    def __init__(
        self,
        registry: OperatorRegistry,
        bus: EventBus,
        recent: RecentProjects,
        user_presets: UserPresets,
        models_dir: Path | None = None,
    ) -> None:
        self._registry = registry
        self._bus = bus
        self._recent = recent
        self.user_presets = user_presets
        self._models_dir = models_dir
        self._open: dict[str, OpenProject] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 元信息
    def templates(self) -> list[TemplateInfo]:
        return [
            TemplateInfo(id=t.id, title=t.title, description=t.description)
            for t in TEMPLATES.values()
        ]

    def presets(self) -> list[PresetInfo]:
        """内置预设在前，用户预设在后（按创建时间）。"""
        builtin = [_preset_info(p) for p in PRESETS.values()]
        return builtin + [_user_preset_info(e) for e in self.user_presets.entries()]

    @property
    def registry(self) -> OperatorRegistry:
        return self._registry

    def operators(self) -> list[OperatorInfo]:
        return [
            OperatorInfo(
                id=op.id,
                version=op.version,
                title=op.title,
                description=op.description,
                params_schema=op.params_model.model_json_schema(),
                inputs={k: v.kind for k, v in op.inputs.items()},
                outputs={k: v.kind for k, v in op.outputs.items()},
            )
            for op in self._registry.all()
        ]

    # ---------------------------------------------------------------- 打开 / 新建
    def create(self, parent_dir: Path, name: str, template_id: str) -> OpenProject:
        name = name.strip()
        if not name or len(name) > _MAX_NAME or _INVALID_NAME.search(name) or name.endswith("."):
            raise InvalidRequestError(
                f"项目名不合法：{name!r}", message_key="errors.invalid_project_name"
            )
        if template_id not in TEMPLATES:
            raise InvalidRequestError(
                f"未知模板：{template_id}",
                message_key="errors.unknown_template",
                params={"template": template_id},
            )
        parent = parent_dir.expanduser()
        if not parent.is_dir():
            raise InvalidRequestError(
                f"目录不存在：{parent}",
                message_key="errors.directory_not_found",
                params={"path": str(parent)},
            )
        root = parent / f"{name}{PROJECT_SUFFIX}"
        if root.exists():
            raise ConflictError(
                f"项目已存在：{root}",
                message_key="errors.project_exists",
                params={"path": str(root)},
            )
        layout = ProjectLayout(root)
        layout.create_dirs()
        project_file = ProjectFile(
            id=uuid.uuid4().hex,
            name=name,
            created_at=datetime.now(UTC),
            template=template_id,
            preset=DEFAULT_PRESETS.get(template_id),
        )
        project_file.save(layout.project_file)
        return self._register(layout, project_file)

    def open(self, path: Path) -> OpenProject:
        root = path.expanduser()
        if root.name == PROJECT_FILE:
            root = root.parent
        if not ProjectLayout.is_project_dir(root):
            raise NotFoundError(
                f"不是项目目录：{root}",
                message_key="errors.not_a_project",
                params={"path": str(root)},
            )
        layout = ProjectLayout(root)
        try:
            project_file = ProjectFile.load(layout.project_file)
        except (ProjectFileError, ValidationError) as exc:
            raise InvalidRequestError(
                str(exc), message_key="errors.invalid_project_file", params={"path": str(root)}
            ) from exc
        with self._lock:
            existing = self._open.get(project_file.id)
        if existing is not None:
            self._recent.add(existing.layout.root, existing.file.name)
            return existing
        layout.create_dirs()
        project = self._register(layout, project_file)
        if project.file.preset is None:  # 预设功能之前建的项目：按照片补上推荐预设
            self.auto_preset(project)
        return project

    def _register(self, layout: ProjectLayout, project_file: ProjectFile) -> OpenProject:
        db = ProjectDB(layout.db_file)
        project = OpenProject(layout=layout, file=project_file, db=db)
        with self._lock:
            self._open[project.id] = project
        self._bus.attach(project.id, db)
        self._recent.add(layout.root, project_file.name)
        self._recover(project)
        return project

    def _recover(self, project: OpenProject) -> None:
        """异常退出后的恢复（PRJ-05）：结束残留的任务、清掉未提交的工作目录。

        产物提交是原子的（写完 manifest 再整体改名），已完成的步骤重新运行时直接命中缓存；
        这里只需让界面不再显示「运行中」的任务，并释放残留的临时文件。
        """
        freed = project.cache.purge_workdirs()
        now = datetime.now(UTC)
        message = "上次运行时程序异常退出，任务中断；已完成的步骤会命中缓存，重新运行即可继续"
        for job_id, created_at in project.db.unfinished_jobs():
            project.db.update_job(
                job_id, status="failed", finished_at=now.isoformat(), error=message
            )
            try:
                elapsed = (now - datetime.fromisoformat(created_at)).total_seconds()
            except ValueError:
                elapsed = 0.0
            self._bus.publish(
                project.id,
                LogPayload(level="warning", msg=message, data={"freed_bytes": freed}),
                job_id=job_id,
            )
            self._bus.publish(
                project.id,
                JobFinishedPayload(status="failed", duration_s=max(0.0, elapsed), error=message),
                job_id=job_id,
            )

    def get(self, project_id: str) -> OpenProject:
        with self._lock:
            project = self._open.get(project_id)
        if project is None:
            raise NotFoundError(
                f"项目未打开：{project_id}",
                message_key="errors.project_not_open",
                params={"id": project_id},
            )
        return project

    def close_all(self) -> None:
        with self._lock:
            projects = list(self._open.values())
            self._open.clear()
        for project in projects:
            self._bus.detach(project.id)
            project.db.close()

    def recent(self) -> list[RecentProject]:
        return [
            RecentProject(
                path=e.path,
                name=e.name,
                opened_at=e.opened_at,
                exists=ProjectLayout.is_project_dir(Path(e.path)),
            )
            for e in self._recent.entries()
        ]

    # ---------------------------------------------------------------- 管线与参数
    def graph(self, project: OpenProject) -> Graph:
        try:
            enabled = project.file.halpha.active and project.file.template in ("fixed", "tracking")
            template = get_template(project.file.template)
            overrides = merge_params(preset_params(project.file), project.file.params)
            if enabled:
                template = with_halpha(template)
                overrides["ha_apply"] = {"strength": project.file.halpha.strength}
            return Graph.build(
                template,
                overrides,
                self._registry,
                project_inputs=project_inputs(project.file, self._models_dir),
            )
        except (GraphError, KeyError) as exc:
            raise InvalidRequestError(str(exc), message_key="errors.invalid_pipeline") from exc

    def step_params(self, project: OpenProject, step_id: str) -> StepParams:
        node = self._node(project, step_id)
        return StepParams(
            step=step_id,
            operator=node.operator.id,
            values=node.params.model_dump(mode="json"),
            overrides=dict(project.file.params.get(step_id, {})),
        )

    def set_step_params(
        self, project: OpenProject, step_id: str, values: Mapping[str, Any]
    ) -> StepParams:
        """以 ``values`` 替换该步骤参数（缺省字段取预设值），只持久化与预设值不同的项。"""
        op = self._node(project, step_id).operator
        preset_values = dict(preset_params(project.file).get(step_id, {}))
        try:
            params = op.parse_params({**preset_values, **values})
        except ValidationError as exc:
            raise InvalidRequestError(
                f"参数不合法：{exc}",
                message_key="errors.invalid_params",
                params={"step": step_id, "errors": exc.errors(include_url=False)},
            ) from exc
        defaults = op.parse_params(preset_values).model_dump(mode="json")
        dumped = params.model_dump(mode="json")
        overrides = {k: v for k, v in dumped.items() if defaults.get(k) != v}
        if step_id == "ha_apply":
            with project.lock:
                project.file.halpha = project.file.halpha.model_copy(
                    update={"strength": dumped["strength"]}
                )
                project.file.params.pop(step_id, None)
                project.file.save(project.layout.project_file)
            return StepParams(step=step_id, operator=op.id, values=dumped, overrides=overrides)
        with project.lock:
            if overrides:
                project.file.params[step_id] = overrides
            else:
                project.file.params.pop(step_id, None)
            project.file.save(project.layout.project_file)
        return self.step_params(project, step_id)

    # ---------------------------------------------------------------- 预设
    def set_preset(self, project: OpenProject, preset_id: str) -> None:
        """用户选择预设：覆盖全部步骤参数（清空用户覆盖项），此后不再按焦距自动更改。"""
        preset_id, snapshot = self._check_preset(project, preset_id)
        with project.lock:
            project.file.preset = preset_id
            project.file.preset_params = snapshot
            project.file.preset_auto = False
            project.file.preset_focal_35mm = None
            project.file.params = {}
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(kind="preset", summary={"preset": preset_id, "auto": False}),
            actor="user",
        )

    def auto_preset(self, project: OpenProject) -> None:
        """按第一张照片的等效焦距推荐预设；用户手动选过预设时不做任何事。"""
        if not project.file.preset_auto:
            return
        focal_35mm = _first_focal_35mm(project.file.sources)
        preset = recommend_preset(project.file.template, focal_35mm)
        if preset is None:
            return
        with project.lock:
            changed = project.file.preset != preset.id
            project.file.preset = preset.id
            project.file.preset_params = None
            project.file.preset_focal_35mm = focal_35mm
            project.file.save(project.layout.project_file)
        if changed:
            self._bus.publish(
                project.id,
                UserInputPayload(
                    kind="preset",
                    summary={"preset": preset.id, "auto": True, "focal_35mm": focal_35mm},
                ),
                actor="auto",
            )

    # ---------------------------------------------------------------- 审核
    def approve_review(self, project: OpenProject, step_id: str) -> None:
        """「看起来没问题，继续」：批准该步骤当前参数下的结果（缓存键）。"""
        node = self._node(project, step_id)
        if not node.operator.reviewable:
            raise InvalidRequestError(
                f"步骤 {step_id} 不需要审核",
                message_key="errors.step_not_reviewable",
                params={"step": step_id},
            )
        key = self.graph(project).cache_keys("full")[step_id]
        if not project.cache.has(key):
            raise ConflictError(
                f"步骤 {step_id} 还没有当前参数下的结果",
                message_key="errors.nothing_to_review",
                params={"step": step_id},
            )
        with project.lock:
            approved = [k for k in project.file.approved_reviews if k != key] + [key]
            project.file.approved_reviews = approved[-_MAX_APPROVED_REVIEWS:]
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(kind="review", summary={"step": step_id, "approved": True}),
            actor="user",
        )

    def set_template(self, project: OpenProject, template_id: str) -> None:
        """切换场景模板（如固定机位 → 赤道仪跟踪）。预设换成新模板的默认预设并恢复按焦距推荐；
        各步骤的手动修改保留（步骤 ID 相同）。"""
        if template_id not in TEMPLATES or template_id == "demo":
            raise InvalidRequestError(
                f"未知模板：{template_id}",
                message_key="errors.unknown_template",
                params={"template": template_id},
            )
        with project.lock:
            project.file.template = template_id
            project.file.preset = DEFAULT_PRESETS.get(template_id)
            project.file.preset_params = None
            project.file.preset_auto = True
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(kind="template", summary={"template": template_id}),
            actor="user",
        )
        self.auto_preset(project)

    def set_review_policy(self, project: OpenProject, policy: ReviewPolicy) -> None:
        with project.lock:
            project.file.review_policy = policy
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id, UserInputPayload(kind="review", summary={"policy": policy}), actor="user"
        )

    def _check_preset(
        self, project: OpenProject, preset_id: str
    ) -> tuple[str, dict[str, dict[str, Any]] | None]:
        """返回 ``(预设 ID, 用户预设的参数快照)``；内置预设的快照为 None。"""
        unknown = InvalidRequestError(
            f"未知预设：{preset_id}",
            message_key="errors.unknown_preset",
            params={"preset": preset_id},
        )
        if is_user_preset(preset_id):
            entry = self.user_presets.get(preset_id)
            if entry is None or entry.template != project.file.template:
                raise unknown
            return entry.id, migrate_meteor_params(entry.params)
        try:
            preset = get_preset(preset_id)
        except KeyError as exc:
            raise unknown from exc
        if preset not in presets_for(project.file.template):
            raise unknown
        return preset.id, None

    def _node(self, project: OpenProject, step_id: str) -> Any:
        graph = self.graph(project)
        if step_id not in graph.nodes:
            raise NotFoundError(
                f"未知步骤：{step_id}", message_key="errors.unknown_step", params={"step": step_id}
            )
        return graph.nodes[step_id]

    # ---------------------------------------------------------------- 概要
    def summary(
        self,
        project: OpenProject,
        *,
        active_job: JobInfo | None = None,
        live: Mapping[str, StepStatus] | None = None,
    ) -> ProjectSummary:
        graph = self.graph(project)
        keys = graph.cache_keys("full")
        states = project.db.step_states()
        cache = project.cache
        live = live or {}
        steps: list[StepInfo] = []
        for step_id in graph.order:
            node = graph.nodes[step_id]
            key = keys[step_id]
            state = states.get(step_id)
            cached = cache.has(key)
            request = read_review(cache, key) if cached and node.operator.reviewable else None
            pending = cached and needs_review(
                reviewable=node.operator.reviewable,
                policy=project.file.review_policy,
                approved=key in project.file.approved_reviews,
                request=request,
            )
            derived = "needs_review" if pending else _derive_status(key, cached, state)
            status = live.get(step_id) or derived
            same_key = state is not None and state.last_key == key
            steps.append(
                StepInfo(
                    id=step_id,
                    operator=node.operator.id,
                    title=node.operator.title,
                    status=status,
                    cache_key=key,
                    depends_on=graph.upstream(step_id),
                    previews=self._previews(project, key),
                    error=state.error if same_key and state is not None else None,
                    error_hint=error_hint(state.error)
                    if same_key and state is not None and status == "failed"
                    else None,
                    duration_s=state.duration_s if same_key and state is not None else None,
                    reviewable=node.operator.reviewable,
                    review_reason=request.reason if pending and request is not None else None,
                )
            )
        template = graph.template
        return ProjectSummary(
            id=project.id,
            name=project.file.name,
            path=str(project.layout.root),
            template=TemplateInfo(
                id=template.id, title=template.title, description=template.description
            ),
            steps=steps,
            active_job=active_job,
            last_seq=project.db.last_seq(),
            preset=project.file.preset,
            preset_auto=project.file.preset_auto,
            preset_focal_35mm=project.file.preset_focal_35mm,
            review_policy=project.file.review_policy,
        )

    def _previews(self, project: OpenProject, key: str) -> list[PreviewInfo]:
        folder = project.layout.previews_dir / key
        if not folder.is_dir():
            return []
        return [
            PreviewInfo(name=p.stem, url=preview_url(project.id, key, p.stem))
            for p in sorted(folder.glob("*.png"))
        ]

    def preview_file(self, project: OpenProject, key: str, name: str) -> Path:
        path = project.layout.previews_dir / key / f"{name}.png"
        if not path.is_file():
            raise NotFoundError(f"预览不存在：{key}/{name}", message_key="errors.preview_not_found")
        return path


def _first_focal_35mm(sources: list[SourceEntry]) -> float | None:
    """第一个源文件 EXIF 中的 35mm 等效焦距；读不到时为 None。"""
    if not sources:
        return None
    try:
        return read_metadata(Path(sources[0].path)).focal_length_35mm
    except TentaikansokuError:
        return None


def preset_params(project_file: ProjectFile) -> dict[str, dict[str, Any]]:
    """项目所选预设的参数：用户预设用项目里的快照，内置预设查表。"""
    if project_file.preset_params is not None:
        return migrate_meteor_params(project_file.preset_params)
    if project_file.preset is None or project_file.preset not in PRESETS:
        return {}
    return {step: dict(v) for step, v in PRESETS[project_file.preset].params.items()}


def _user_preset_info(entry: UserPresetEntry) -> PresetInfo:
    return PresetInfo(
        id=entry.id,
        template=entry.template,
        title=entry.title,
        description=entry.description,
        params={step: dict(v) for step, v in entry.params.items()},
        builtin=False,
    )


def _preset_info(preset: Preset) -> PresetInfo:
    return PresetInfo(
        id=preset.id,
        template=preset.template,
        title=preset.title,
        description=preset.description,
        params={step: dict(v) for step, v in preset.params.items()},
        max_focal_35mm=preset.max_focal_35mm,
    )


def project_inputs(
    project_file: ProjectFile, models_dir: Path | None = None
) -> dict[str, Artifact]:
    """由项目与本机模型安装状态构造管线输入（``project.<名称>``）。"""
    sources = SourceList(files=[SourceFile(**e.model_dump()) for e in project_file.sources])
    selection = FrameSelectionInput(
        excluded=list(project_file.selection.excluded), reference=project_file.selection.reference
    )
    strokes = MaskStrokesInput(strokes=list(project_file.mask_strokes))
    review = MeteorReviewInput(decisions=dict(project_file.meteor_review))
    cal = project_file.calibration
    calibration = CalibrationInput(
        darks=[SourceFile(**e.model_dump()) for e in cal.darks],
        flats=[SourceFile(**e.model_dump()) for e in cal.flats],
        biases=[SourceFile(**e.model_dump()) for e in cal.biases],
    )
    survey_files = []
    if project_file.halpha.directory and project_file.halpha.active:
        for name in SURVEY_FILES:
            path = Path(project_file.halpha.directory) / name
            try:
                stat = path.stat()
                survey_files.append(
                    SourceFile(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
                )
            except OSError:
                survey_files.append(SourceFile(path=str(path), size=0, mtime_ns=0))
    return {
        "halpha_survey": HalphaSurveyInput(files=survey_files),
        "halpha_regions": HalphaRegionsInput(
            clear_above=project_file.halpha.clear_above, strokes=project_file.halpha.exclusions
        ),
        "sources": sources,
        "sky_model": sky_model_input(models_dir),
        "calibration": calibration,
        "ground_frames": GroundFramesInput(frames=list(project_file.ground_frames)),
        "selection": selection,
        "mask_strokes": strokes,
        "gradient_exclusions": GradientExclusionsInput(
            strokes=list(project_file.gradient_exclusions)
        ),
        "meteor_review": review,
        "meteor_refinement": MeteorRefinementInput(edits=dict(project_file.meteor_refinement)),
        # 是否贴回地景单独成输入：只让合成及下游失效，不重新堆栈
        "panorama": PanoramaViewInput(
            settings=project_file.panorama.model_copy(update={"ground": True})
        ),
        "panorama_output": PanoramaOutputInput(ground=project_file.panorama.ground),
    }


def _derive_status(key: str, cached: bool, state: StepStateRow | None) -> StepStatus:
    if cached:
        return "done"
    if state is None:
        return "idle"
    if state.last_key == key and state.status in ("failed", "cancelled"):
        return "failed" if state.status == "failed" else "cancelled"
    return "stale"
