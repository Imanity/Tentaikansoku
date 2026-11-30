from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.pipeline.cache import ArtifactCache
from tentaikansoku.pipeline.executor import Executor
from tentaikansoku.pipeline.graph import Graph, PipelineTemplate, StepSpec
from tentaikansoku.pipeline.registry import OperatorRegistry, build_default_registry
from tentaikansoku.pipeline.templates import DEMO

from .helpers import FailingOperator, RecordingObserver, SlowOperator

FAST = {
    "generate": {"frames": 3, "width": 256, "height": 256, "stars": 40, "delay_ms": 0},
    "stack": {"delay_ms": 0},
}


def _executor(
    tmp_path: Path, observer: RecordingObserver, cancel: threading.Event | None = None
) -> Executor:
    return Executor(
        job_id="job",
        cache=ArtifactCache(tmp_path / "artifacts"),
        previews_root=tmp_path / "previews",
        observer=observer,
        cancel_event=cancel or threading.Event(),
    )


def test_demo_runs_and_produces_artifacts(tmp_path: Path) -> None:
    graph = Graph.build(DEMO, FAST, build_default_registry())
    obs = RecordingObserver()
    result = _executor(tmp_path, obs).run(graph, "stack", "full")

    assert result.status == "done"
    assert obs.final_status("generate") == "done"
    assert obs.final_status("stack") == "done"
    assert ("stack", "result") in obs.previews
    assert any(name == "snr_gain" and value > 1.0 for _, name, value in obs.metrics)

    cache = ArtifactCache(tmp_path / "artifacts")
    key = graph.cache_keys("full")["stack"]
    image = cache.load(key)["image"]
    data = np.load(image.path(image.file))  # type: ignore[attr-defined]
    assert data.shape == (256, 256)
    assert (tmp_path / "previews" / key / "result.png").is_file()


def test_rerun_hits_cache(tmp_path: Path) -> None:
    graph = Graph.build(DEMO, FAST, build_default_registry())
    _executor(tmp_path, RecordingObserver()).run(graph, "stack", "full")

    obs = RecordingObserver()
    _executor(tmp_path, obs).run(graph, "stack", "full")
    assert obs.final_status("generate") == "cached"
    assert obs.final_status("stack") == "cached"


def test_param_change_reruns_only_downstream(tmp_path: Path) -> None:
    registry = build_default_registry()
    _executor(tmp_path, RecordingObserver()).run(Graph.build(DEMO, FAST, registry), "stack", "full")

    changed = {**FAST, "stack": {"delay_ms": 0, "method": "max"}}
    obs = RecordingObserver()
    _executor(tmp_path, obs).run(Graph.build(DEMO, changed, registry), "stack", "full")
    assert obs.final_status("generate") == "cached"
    assert obs.final_status("stack") == "done"


def test_force_reruns_target(tmp_path: Path) -> None:
    graph = Graph.build(DEMO, FAST, build_default_registry())
    _executor(tmp_path, RecordingObserver()).run(graph, "stack", "full")
    obs = RecordingObserver()
    _executor(tmp_path, obs).run(graph, "stack", "full", force=True)
    assert obs.final_status("generate") == "cached"
    assert obs.final_status("stack") == "done"


def test_worker_logs_reach_observer_in_serial_mode(tmp_path: Path) -> None:
    graph = Graph.build(DEMO, FAST, build_default_registry())
    obs = RecordingObserver()
    _executor(tmp_path, obs).run(graph, "generate", "full")
    worker_logs = [log for log in obs.logs if log[2] == "已生成合成帧"]
    assert len(worker_logs) == 3
    assert all(step == "generate" for step, *_ in worker_logs)


@pytest.fixture
def test_registry() -> OperatorRegistry:
    registry = OperatorRegistry()
    registry.register(FailingOperator)
    registry.register(SlowOperator)
    return registry


def test_failure_is_reported_and_not_cached(
    tmp_path: Path, test_registry: OperatorRegistry
) -> None:
    template = PipelineTemplate(id="t", title="t", steps=[StepSpec(id="f", operator="test_fail")])
    graph = Graph.build(template, {}, test_registry)
    obs = RecordingObserver()
    result = _executor(tmp_path, obs).run(graph, "f", "full")

    assert result.status == "failed"
    assert result.failed_step == "f"
    assert "故意失败" in (result.error or "")
    assert obs.final_status("f") == "failed"
    assert not ArtifactCache(tmp_path / "artifacts").has(graph.cache_keys("full")["f"])
    tmp_dir = tmp_path / "artifacts" / ".tmp"
    assert not tmp_dir.exists() or not any(tmp_dir.iterdir())  # 工作目录已清理


def test_cancel_stops_running_step(tmp_path: Path, test_registry: OperatorRegistry) -> None:
    template = PipelineTemplate(id="t", title="t", steps=[StepSpec(id="s", operator="test_slow")])
    graph = Graph.build(template, {}, test_registry)
    obs = RecordingObserver()
    cancel = threading.Event()
    timer = threading.Timer(0.2, cancel.set)
    timer.start()
    result = _executor(tmp_path, obs, cancel).run(graph, "s", "full")
    timer.join()

    assert result.status == "cancelled"
    assert obs.final_status("s") == "cancelled"
    assert not ArtifactCache(tmp_path / "artifacts").has(graph.cache_keys("full")["s"])


def test_review_gate_pauses_before_downstream(tmp_path: Path) -> None:
    graph = Graph.build(DEMO, FAST, build_default_registry())
    asked: list[str] = []

    def gate(step: str, key: str) -> bool:
        asked.append(step)
        return step == "generate"

    obs = RecordingObserver()
    executor = Executor(
        job_id="job",
        cache=ArtifactCache(tmp_path / "artifacts"),
        previews_root=tmp_path / "previews",
        observer=obs,
        cancel_event=threading.Event(),
        review_gate=gate,
    )
    result = executor.run(graph, "stack", "full")
    assert (result.status, result.review_step) == ("paused", "generate")
    assert obs.final_status("generate") == "needs_review"
    assert obs.final_status("stack") == "queued"  # 没有运行
    # 最后一步之后不再询问：运行到 generate 为止时不会暂停
    assert executor.run(graph, "generate", "full").status == "done"
    assert asked == ["generate"]
