from __future__ import annotations

from datetime import UTC, datetime

import pytest

from tentaikansoku.pipeline.alignment import FrameSelectionInput
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.background import GradientExclusionsInput
from tentaikansoku.pipeline.calibration import CalibrationInput
from tentaikansoku.pipeline.frames import GroundFramesInput, SourceFile, SourceList
from tentaikansoku.pipeline.graph import Graph, GraphError, PipelineTemplate, StepSpec
from tentaikansoku.pipeline.meteors import MeteorRefinementInput, MeteorReviewInput
from tentaikansoku.pipeline.models import SkyModelInput
from tentaikansoku.pipeline.panorama import PanoramaOutputInput, PanoramaViewInput
from tentaikansoku.pipeline.registry import OperatorRegistry, build_default_registry
from tentaikansoku.pipeline.segmentation import MaskStrokesInput
from tentaikansoku.pipeline.templates import DEMO, FIXED, TRACKING
from tentaikansoku.storage.project_file import HorizonLevel, MaskStroke, PanoramaSettings


def _sources(*names: str, size: int = 100) -> dict[str, Artifact]:
    files = [SourceFile(path=f"D:/photos/{n}", size=size, mtime_ns=1) for n in names]
    return {
        "sources": SourceList(files=files),
        "calibration": CalibrationInput(),
        "ground_frames": GroundFramesInput(),
        "selection": FrameSelectionInput(),
        "mask_strokes": MaskStrokesInput(),
        "gradient_exclusions": GradientExclusionsInput(),
        "meteor_review": MeteorReviewInput(),
        "meteor_refinement": MeteorRefinementInput(),
        "sky_model": SkyModelInput(),
        "panorama": PanoramaViewInput(),
        "panorama_output": PanoramaOutputInput(),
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
        "calibrate",
        "decode",
        "analyze",
        "scenario",
        "segment",
        "align",
        "meteors",
        "atlas",
        "view",
        "stack",
        "ground",
        "compose",
        "gradient",
        "stars",
        "extract",
        "paste",
        "export",
    ]
    assert graph.plan("analyze") == ["ingest", "analyze"]  # decode 与 analyze 互不依赖
    assert graph.plan("align") == ["ingest", "calibrate", "decode", "analyze", "segment", "align"]
    assert graph.upstream("ingest") == []


def test_project_inputs_drive_cache_keys(registry: OperatorRegistry) -> None:
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    same = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    more = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW", "b.ARW"))
    touched = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW", size=101))
    assert base == same
    for other in (more.cache_keys("full"), touched.cache_keys("full")):
        assert all(other[step] != base[step] for step in base)


def test_selection_invalidates_preparation_review_and_alignment(registry: OperatorRegistry) -> None:
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    inputs = _sources("a.ARW")
    inputs["selection"] = FrameSelectionInput(excluded=["0123456789abcdef"])
    changed = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    changed_steps = [s for s in base if base[s] != changed[s]]
    assert changed_steps == [
        "scenario",
        "align",
        "meteors",
        "atlas",
        "view",
        "stack",
        "ground",
        "compose",
        "gradient",
        "stars",
        "extract",
        "paste",
        "export",
    ]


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
        "atlas",
        "view",
        "stack",
        "ground",
        "compose",
        "gradient",
        "stars",
        "extract",
        "paste",
        "export",
    ]


def test_calibration_frames_invalidate_everything_after_ingest_except_analysis(
    registry: OperatorRegistry,
) -> None:
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    inputs = _sources("a.ARW")
    dark = SourceFile(path="D:/darks/d1.ARW", size=10, mtime_ns=1)
    inputs["calibration"] = CalibrationInput(darks=[dark])
    changed = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    unchanged = [s for s in base if base[s] == changed[s]]
    assert unchanged == ["ingest", "analyze"]


def test_ground_frames_only_invalidate_ground_and_later_in_fixed_mode(
    registry: OperatorRegistry,
) -> None:
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    inputs = _sources("a.ARW")
    inputs["ground_frames"] = GroundFramesInput(frames=["0123456789abcdef"])
    changed = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    assert [s for s in base if base[s] != changed[s]] == [
        "ground",
        "compose",
        "gradient",
        "stars",
        "paste",
        "export",
    ]
    # 跟踪模板：地景帧还决定天地分离与天空堆栈
    tracking = Graph.build(TRACKING, {}, registry, project_inputs=_sources("a.ARW"))
    moved = Graph.build(TRACKING, {}, registry, project_inputs=inputs)
    keys, keys2 = tracking.cache_keys("full"), moved.cache_keys("full")
    assert "segment" in [s for s in keys if keys[s] != keys2[s]]


def test_ground_toggle_only_recomposes(registry: OperatorRegistry) -> None:
    """是否贴回地景不改变视角几何：不重新堆栈，只重算合成及其下游。"""
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    inputs = _sources("a.ARW")
    inputs["panorama_output"] = PanoramaOutputInput(ground=False)
    changed = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    assert [s for s in base if base[s] != changed[s]] == [
        "compose",
        "gradient",
        "stars",
        "paste",
        "export",
    ]


def test_project_inputs_split_ground_from_view_geometry() -> None:
    from tentaikansoku.services.project_service import project_inputs
    from tentaikansoku.storage.project_file import PanoramaSettings, ProjectFile

    def inputs(**settings: object) -> dict[str, Artifact]:
        project = ProjectFile(
            id="p",
            name="p",
            created_at=datetime(2026, 12, 16, tzinfo=UTC),
            template="fixed",
            panorama=PanoramaSettings.model_validate(settings),
        )
        return project_inputs(project)

    off, on = inputs(ground=False, projection="cylindrical"), inputs(projection="cylindrical")
    assert off["panorama"] == on["panorama"]
    assert isinstance(off["panorama_output"], PanoramaOutputInput)
    assert not off["panorama_output"].ground
    assert inputs(projection="mercator")["panorama"] != on["panorama"]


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
    assert [s for s in base if base[s] != changed[s]] == ["extract", "paste", "export"]


def test_horizon_level_keys_view_only_when_set(registry: OperatorRegistry) -> None:
    # 未校平时不写 level：与加入校平之前同一缓存键（旧项目不必从原片重新堆栈）
    assert "level" not in PanoramaViewInput().model_dump(mode="json")["settings"]
    base = Graph.build(FIXED, {}, registry, project_inputs=_sources("a.ARW")).cache_keys("full")
    leveled = _sources("a.ARW")
    level = HorizonLevel(elevation_deg=18.0, tilt_deg=1.5)
    leveled["panorama"] = PanoramaViewInput(settings=PanoramaSettings(level=level))
    keys = Graph.build(FIXED, {}, registry, project_inputs=leveled).cache_keys("full")
    assert keys["view"] != base["view"]
    assert keys["stack"] != base["stack"]
    assert keys["atlas"] == base["atlas"]
    assert keys["segment"] == base["segment"]
