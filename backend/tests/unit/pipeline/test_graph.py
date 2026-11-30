from __future__ import annotations

import pytest

from tentaikansoku.pipeline.alignment import FrameSelectionInput
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.frames import SourceFile, SourceList
from tentaikansoku.pipeline.graph import Graph, GraphError, PipelineTemplate, StepSpec
from tentaikansoku.pipeline.meteors import MeteorReviewInput
from tentaikansoku.pipeline.registry import OperatorRegistry, build_default_registry
from tentaikansoku.pipeline.segmentation import MaskStrokesInput
from tentaikansoku.pipeline.templates import DEMO, FIXED
from tentaikansoku.storage.project_file import MaskStroke


def _sources(*names: str, size: int = 100) -> dict[str, Artifact]:
    files = [SourceFile(path=f"D:/photos/{n}", size=size, mtime_ns=1) for n in names]
    return {
        "sources": SourceList(files=files),
        "selection": FrameSelectionInput(),
        "mask_strokes": MaskStrokesInput(),
        "meteor_review": MeteorReviewInput(),
    }


@pytest.fixture
def registry() -> OperatorRegistry:
    return build_default_registry()


def test_demo_template_builds(registry: OperatorRegistry) -> None:
    graph = Graph.build(DEMO, {}, registry)
    assert graph.order == ["generate", "stack"]
    assert graph.plan("stack") == ["generate", "stack"]
    assert graph.plan("generate") == ["generate"]
    assert graph.upstream("stack") == ["generate"]


def test_cache_keys_propagate_downstream(registry: OperatorRegistry) -> None:
    base = Graph.build(DEMO, {}, registry).cache_keys("full")
    changed_stack = Graph.build(DEMO, {"stack": {"method": "median"}}, registry).cache_keys("full")
    changed_gen = Graph.build(DEMO, {"generate": {"frames": 5}}, registry).cache_keys("full")

    assert changed_stack["generate"] == base["generate"]
    assert changed_stack["stack"] != base["stack"]
    assert changed_gen["generate"] != base["generate"]
    assert changed_gen["stack"] != base["stack"]  # 上游变化 → 下游失效


def test_cache_keys_depend_on_scale(registry: OperatorRegistry) -> None:
    graph = Graph.build(DEMO, {}, registry)
    assert graph.cache_keys("full")["generate"] != graph.cache_keys("proxy")["generate"]


def test_cache_keys_are_stable(registry: OperatorRegistry) -> None:
    a = Graph.build(DEMO, {"stack": {"method": "max"}}, registry).cache_keys("full")
    b = Graph.build(DEMO, {"stack": {"method": "max"}}, registry).cache_keys("full")
    assert a == b


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ([StepSpec(id="a", operator="nope")], "未知算子"),
        ([StepSpec(id="a", operator="demo_stack", inputs={"frames": "x.frames"})], "尚未定义"),
        (
            [
                StepSpec(id="g", operator="demo_generate"),
                StepSpec(id="s", operator="demo_stack", inputs={"frames": "g.missing"}),
            ],
            "没有输出",
        ),
        ([StepSpec(id="s", operator="demo_stack")], "输入不匹配"),
        (
            [
                StepSpec(id="g", operator="demo_generate"),
                StepSpec(id="g", operator="demo_generate"),
            ],
            "重复",
        ),
    ],
)
def test_invalid_templates(registry: OperatorRegistry, steps: list[StepSpec], message: str) -> None:
    template = PipelineTemplate(id="t", title="t", steps=steps)
    with pytest.raises(GraphError, match=message):
        Graph.build(template, {}, registry)


def test_invalid_params_rejected(registry: OperatorRegistry) -> None:
    with pytest.raises(GraphError, match="参数不合法"):
        Graph.build(DEMO, {"generate": {"frames": 0}}, registry)


# ---------------------------------------------------------------- 项目输入


def test_fixed_template_plans(registry: OperatorRegistry) -> None:
    graph = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW"))
    assert graph.plan(None) == [
        "ingest",
        "decode",
        "analyze",
        "segment",
        "align",
        "meteors",
        "stack",
        "ground",
        "compose",
        "paste",
        "export",
    ]
    assert graph.plan("analyze") == ["ingest", "analyze"]  # decode 与 analyze 互不依赖
    assert graph.plan("align") == ["ingest", "decode", "analyze", "segment", "align"]
    assert graph.upstream("ingest") == []


def test_project_inputs_drive_cache_keys(registry: OperatorRegistry) -> None:
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    same = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    more = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW", "b.ARW"))
    touched = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW", size=101))
    assert base == same
    for other in (more.cache_keys("full"), touched.cache_keys("full")):
        assert all(other[step] != base[step] for step in base)


def test_selection_only_invalidates_alignment_and_later(registry: OperatorRegistry) -> None:
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    inputs = _sources("a.ARW")
    inputs["selection"] = FrameSelectionInput(excluded=["0123456789abcdef"])
    changed = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    changed_steps = [s for s in base if base[s] != changed[s]]
    assert changed_steps == ["align", "meteors", "stack", "ground", "compose", "paste", "export"]


def test_mask_strokes_invalidate_segment_and_later(registry: OperatorRegistry) -> None:
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    inputs = _sources("a.ARW")
    stroke = MaskStroke(label="sky", radius=0.01, points=[(0.2, 0.6), (0.3, 0.62)])
    inputs["mask_strokes"] = MaskStrokesInput(strokes=[stroke])
    changed = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    changed_steps = [s for s in base if base[s] != changed[s]]
    assert changed_steps == [
        "segment",
        "align",
        "meteors",
        "stack",
        "ground",
        "compose",
        "paste",
        "export",
    ]


def test_project_input_errors(registry: OperatorRegistry) -> None:
    with pytest.raises(GraphError, match="未提供的项目输入"):
        Graph.build(FIXED, {}, registry)
    wrong: dict[str, Artifact] = {
        "sources": ImageLayer(file="x.npy", width=1, height=1, channels=1),
        "selection": FrameSelectionInput(),
        "mask_strokes": MaskStrokesInput(),
        "meteor_review": MeteorReviewInput(),
    }
    with pytest.raises(GraphError, match="需要 SourceList"):
        Graph.build(FIXED, {}, registry, project_inputs=wrong)


def test_meteor_review_only_invalidates_paste_and_export(registry: OperatorRegistry) -> None:
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    inputs = _sources("a.ARW")
    inputs["meteor_review"] = MeteorReviewInput(decisions={"0123456789ab": "reject"})
    changed = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    # 审核结果不影响堆栈（全部候选都已从天空堆栈中剔除），只重算贴回与导出
    assert [s for s in base if base[s] != changed[s]] == ["paste", "export"]
