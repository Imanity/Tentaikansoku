"""执行器：按拓扑序运行到目标步骤，命中缓存即跳过。"""

from __future__ import annotations

import shutil
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Executor as PoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.cache import ArtifactCache
from tentaikansoku.pipeline.context import DEFAULT_MEMORY_BUDGET, StepContext
from tentaikansoku.pipeline.graph import Graph, GraphNode
from tentaikansoku.pipeline.observer import ExecutionObserver
from tentaikansoku.pipeline.operator import Cancelled, Scale

RunStatus = Literal["done", "failed", "cancelled", "paused"]
ReviewGate = Callable[[str, str], bool]
"""``(步骤 ID, 缓存键) → 是否在此暂停等待审核``。由服务层按暂停策略与批准记录实现。"""


@dataclass(frozen=True)
class RunResult:
    status: RunStatus
    error: str | None = None
    failed_step: str | None = None
    review_step: str | None = None
    """``paused`` 时：等待审核的步骤。"""


class Executor:
    """一次任务的执行器。线程不安全：每个任务新建一个实例。"""

    def __init__(
        self,
        *,
        job_id: str,
        cache: ArtifactCache,
        previews_root: Path,
        observer: ExecutionObserver,
        cancel_event: threading.Event,
        pool: PoolExecutor | None = None,
        parallelism: int = 1,
        memory_budget: int = DEFAULT_MEMORY_BUDGET,
        review_gate: ReviewGate | None = None,
    ) -> None:
        self._job_id = job_id
        self._cache = cache
        self._previews_root = previews_root
        self._observer = observer
        self._cancel = cancel_event
        self._pool = pool
        self._parallelism = parallelism
        self._memory_budget = memory_budget
        self._review_gate = review_gate
        self._loaded: dict[str, dict[str, Artifact]] = {}

    def run(
        self, graph: Graph, target: str | None, scale: Scale, *, force: bool = False
    ) -> RunResult:
        """运行到 ``target``（``None`` 表示全部步骤）。

        ``force`` 为 True 时目标步骤即使命中缓存也重新计算（``target`` 为 ``None`` 时无效）。
        有审核闸门时，步骤完成（或命中缓存）后若需要审核且后面还有步骤，就在此暂停。
        """
        plan = graph.plan(target)
        keys = graph.cache_keys(scale)
        for step in plan:
            self._observer.on_step_status(step, "queued", cache_key=keys[step])

        for i, step in enumerate(plan):
            key = keys[step]
            if self._cancel.is_set():
                self._mark_cancelled(plan[i:], keys)
                return RunResult("cancelled")
            if self._cache.has(key) and not (force and target is not None and step == target):
                self._observer.on_step_status(step, "cached", cache_key=key)
                if self._pause_for_review(step, key, plan[i + 1 :]):
                    return RunResult("paused", review_step=step)
                continue

            node = graph.nodes[step]
            started = time.perf_counter()
            self._observer.on_step_status(step, "running", cache_key=key)
            try:
                self._run_step(graph, node, key, keys, scale)
            except Cancelled:
                self._mark_cancelled(plan[i:], keys)
                return RunResult("cancelled")
            except Exception as exc:  # noqa: BLE001 —— 任意算子异常都转换为步骤失败
                message = f"{type(exc).__name__}: {exc}"
                self._observer.on_log(step, "error", "步骤执行失败", {"error": message})
                self._observer.on_step_status(
                    step,
                    "failed",
                    cache_key=key,
                    duration_s=time.perf_counter() - started,
                    error=message,
                )
                return RunResult("failed", error=message, failed_step=step)
            self._observer.on_step_status(
                step, "done", cache_key=key, duration_s=time.perf_counter() - started
            )
            if self._pause_for_review(step, key, plan[i + 1 :]):
                return RunResult("paused", review_step=step)
        return RunResult("done")

    def _pause_for_review(self, step: str, key: str, rest: list[str]) -> bool:
        if not rest or self._review_gate is None or not self._review_gate(step, key):
            return False
        self._observer.on_step_status(step, "needs_review", cache_key=key)
        return True

    def _run_step(
        self, graph: Graph, node: GraphNode, key: str, keys: Mapping[str, str], scale: Scale
    ) -> None:
        inputs = {
            name: graph.project_inputs[ref.output]
            if ref.is_project
            else self._outputs_of(keys[ref.step])[ref.output]
            for name, ref in node.inputs.items()
        }
        previews_dir = self._previews_root / key
        shutil.rmtree(previews_dir, ignore_errors=True)
        workdir = self._cache.new_workdir(key)
        ctx = StepContext(
            job_id=self._job_id,
            step_id=node.id,
            cache_key=key,
            scale=scale,
            workdir=workdir,
            previews_dir=previews_dir,
            observer=self._observer,
            cancel_event=self._cancel,
            pool=self._pool,
            parallelism=self._parallelism,
            memory_budget=self._memory_budget,
        )
        try:
            outputs = node.operator().run(ctx, inputs, node.params)
            ctx.check_cancelled()
            _check_outputs(node, outputs)
            for art in outputs.values():
                art.bind(workdir)
            self._cache.commit(key, workdir, outputs)
            ctx.progress(1, 1, "处理完成", fraction=1.0)
        except BaseException:
            self._cache.discard(workdir)
            raise
        self._loaded.pop(key, None)

    def _outputs_of(self, key: str) -> dict[str, Artifact]:
        if key not in self._loaded:
            self._loaded[key] = self._cache.load(key)
        return self._loaded[key]

    def _mark_cancelled(self, steps: list[str], keys: Mapping[str, str]) -> None:
        for step in steps:
            self._observer.on_step_status(step, "cancelled", cache_key=keys[step])


def _check_outputs(node: GraphNode, outputs: Mapping[str, Artifact]) -> None:
    declared = node.operator.outputs
    if set(outputs) != set(declared):
        raise TypeError(
            f"算子 {node.operator.id} 输出 {sorted(outputs)} 与声明 {sorted(declared)} 不一致"
        )
    for name, art in outputs.items():
        if not isinstance(art, declared[name]):
            raise TypeError(
                f"算子 {node.operator.id} 输出 {name} 应为 {declared[name].__name__}，"
                f"实际为 {type(art).__name__}"
            )
