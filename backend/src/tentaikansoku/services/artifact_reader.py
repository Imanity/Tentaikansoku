"""按「模板中某算子的步骤」查找并读取产物，供帧列表、结果等只读视图共用。"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass

from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.graph import Graph
from tentaikansoku.services.project_service import OpenProject, ProjectService
from tentaikansoku.storage.db import StepStateRow

_LRU = 16


@dataclass(frozen=True)
class Resolved:
    artifact: Artifact | None
    key: str | None
    fresh: bool
    """True：当前参数下的结果；False：退回到该步骤上次运行的结果（已过期）。"""


NOT_FOUND = Resolved(None, None, False)


class ArtifactReader:
    def __init__(self, projects: ProjectService) -> None:
        self._projects = projects
        self._loaded: OrderedDict[tuple[str, str], dict[str, Artifact]] = OrderedDict()
        self._lock = threading.Lock()

    def snapshot(self, project: OpenProject) -> Snapshot:
        graph = self._projects.graph(project)
        return Snapshot(self, project, graph, graph.cache_keys("full"), project.db.step_states())

    def load(self, project: OpenProject, key: str) -> dict[str, Artifact]:
        cache_id = (project.id, key)
        with self._lock:
            hit = self._loaded.get(cache_id)
            if hit is not None:
                self._loaded.move_to_end(cache_id)
                return hit
        outputs = project.cache.load(key)  # 同一键的产物不可变，可安全缓存
        with self._lock:
            self._loaded[cache_id] = outputs
            while len(self._loaded) > _LRU:
                self._loaded.popitem(last=False)
        return outputs


@dataclass(frozen=True)
class Snapshot:
    """某一时刻的图与缓存键，避免一次请求中重复构图。"""

    reader: ArtifactReader
    project: OpenProject
    graph: Graph
    keys: Mapping[str, str]
    states: Mapping[str, StepStateRow]

    def resolve(self, operator_id: str, output: str) -> Resolved:
        """模板中第一个使用 ``operator_id`` 的步骤的输出。

        当前参数下的缓存存在时返回它；否则退回该步骤最近一次运行的产物（``fresh=False``）。
        """
        step = next(
            (s for s in self.graph.order if self.graph.nodes[s].operator.id == operator_id), None
        )
        if step is None:
            return NOT_FOUND
        cache = self.project.cache
        key, fresh = self.keys[step], True
        if not cache.has(key):
            state = self.states.get(step)
            if state is None or not cache.has(state.last_key):
                return NOT_FOUND
            key, fresh = state.last_key, False
        return Resolved(self.reader.load(self.project, key).get(output), key, fresh)
