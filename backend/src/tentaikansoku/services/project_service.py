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

from tentaikansoku.pipeline.alignment import FrameSelectionInput
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.cache import ArtifactCache
from tentaikansoku.pipeline.frames import SourceFile, SourceList
from tentaikansoku.pipeline.graph import Graph, GraphError
from tentaikansoku.pipeline.observer import StepStatus
from tentaikansoku.pipeline.registry import OperatorRegistry
from tentaikansoku.pipeline.segmentation import MaskStrokesInput
from tentaikansoku.pipeline.templates import TEMPLATES, get_template
from tentaikansoku.services.errors import ConflictError, InvalidRequestError, NotFoundError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.models import (
    JobInfo,
    OperatorInfo,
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
from tentaikansoku.storage.project_file import ProjectFile, ProjectFileError
from tentaikansoku.storage.recent import RecentProjects

_INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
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
    def __init__(self, registry: OperatorRegistry, bus: EventBus, recent: RecentProjects) -> None:
        self._registry = registry
        self._bus = bus
        self._recent = recent
        self._open: dict[str, OpenProject] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 元信息
    def templates(self) -> list[TemplateInfo]:
        return [
            TemplateInfo(id=t.id, title=t.title, description=t.description)
            for t in TEMPLATES.values()
        ]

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
            id=uuid.uuid4().hex, name=name, created_at=datetime.now(UTC), template=template_id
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
        return self._register(layout, project_file)

    def _register(self, layout: ProjectLayout, project_file: ProjectFile) -> OpenProject:
        db = ProjectDB(layout.db_file)
        project = OpenProject(layout=layout, file=project_file, db=db)
        with self._lock:
            self._open[project.id] = project
        self._bus.attach(project.id, db)
        self._recent.add(layout.root, project_file.name)
        return project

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
            return Graph.build(
                get_template(project.file.template),
                project.file.params,
                self._registry,
                project_inputs=project_inputs(project.file),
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
        """以 ``values`` 替换该步骤参数（缺省字段取默认值），只持久化与默认值不同的项。"""
        op = self._node(project, step_id).operator
        try:
            params = op.parse_params(values)
        except ValidationError as exc:
            raise InvalidRequestError(
                f"参数不合法：{exc}",
                message_key="errors.invalid_params",
                params={"step": step_id, "errors": exc.errors(include_url=False)},
            ) from exc
        defaults = op.params_model().model_dump(mode="json")
        dumped = params.model_dump(mode="json")
        overrides = {k: v for k, v in dumped.items() if defaults.get(k) != v}
        with project.lock:
            if overrides:
                project.file.params[step_id] = overrides
            else:
                project.file.params.pop(step_id, None)
            project.file.save(project.layout.project_file)
        return self.step_params(project, step_id)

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
            status = live.get(step_id) or _derive_status(key, cache.has(key), state)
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
                    duration_s=state.duration_s if same_key and state is not None else None,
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


def project_inputs(project_file: ProjectFile) -> dict[str, Artifact]:
    """由 project.json 构造管线的项目输入（``project.<名称>``）。"""
    sources = SourceList(files=[SourceFile(**e.model_dump()) for e in project_file.sources])
    selection = FrameSelectionInput(
        excluded=list(project_file.selection.excluded), reference=project_file.selection.reference
    )
    strokes = MaskStrokesInput(strokes=list(project_file.mask_strokes))
    return {"sources": sources, "selection": selection, "mask_strokes": strokes}


def _derive_status(key: str, cached: bool, state: StepStateRow | None) -> StepStatus:
    if cached:
        return "done"
    if state is None:
        return "idle"
    if state.last_key == key and state.status in ("failed", "cancelled"):
        return "failed" if state.status == "failed" else "cancelled"
    return "stale"
