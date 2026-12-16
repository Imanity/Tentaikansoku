"""内置预设：参数能通过各算子的参数模型校验；按焦距推荐；参数合并。"""

from __future__ import annotations

import pytest

from tentaikansoku.pipeline.graph import Graph
from tentaikansoku.pipeline.presets import (
    DEFAULT_PRESETS,
    PRESETS,
    Preset,
    merge_params,
    presets_for,
    recommend_preset,
)
from tentaikansoku.pipeline.registry import build_default_registry
from tentaikansoku.pipeline.templates import TEMPLATES

from .test_graph import _sources


@pytest.mark.parametrize("preset", list(PRESETS.values()), ids=lambda p: p.id)
def test_preset_params_are_valid(preset: Preset) -> None:
    template = TEMPLATES[preset.template]
    graph = Graph.build(
        template, preset.params, build_default_registry(), project_inputs=_sources("a.ARW")
    )
    for step, values in preset.params.items():
        fields = graph.nodes[step].operator.params_model.model_fields
        assert set(values) <= set(fields), (step, set(values) - set(fields))
        dumped = graph.nodes[step].params.model_dump(mode="json")
        assert all(dumped[k] == v for k, v in values.items())
    # 内置预设不覆盖统一的数量策略：天空默认全部帧（全景），地景默认单帧。
    assert graph.nodes["stack"].params.model_dump()["max_frames"] == 0
    assert graph.nodes["ground"].params.model_dump()["max_frames"] == 1


def test_every_template_default_exists() -> None:
    for template, preset_id in DEFAULT_PRESETS.items():
        assert PRESETS[preset_id].template == template
    assert {p.id for p in presets_for("fixed")} == {
        "fixed_wide",
        "fixed_standard",
        "meteor_shower",
        "meteor_night",
    }


@pytest.mark.parametrize(
    ("focal", "expected"),
    [(14.0, "fixed_wide"), (28.0, "fixed_wide"), (35.0, "fixed_standard"), (None, "fixed_wide")],
)
def test_recommend_by_focal_length(focal: float | None, expected: str) -> None:
    preset = recommend_preset("fixed", focal)
    assert preset is not None
    assert preset.id == expected


def test_no_preset_for_templates_without_presets() -> None:
    assert recommend_preset("demo", 14.0) is None


def test_scenario_presets_are_never_auto_recommended() -> None:
    for focal in (10.0, 50.0, 200.0):
        preset = recommend_preset("fixed", focal)
        assert preset is not None
        assert preset.id != "meteor_shower"


def test_presets_change_cache_keys_only_where_they_differ() -> None:
    registry = build_default_registry()
    keys = {
        pid: Graph.build(
            TEMPLATES["fixed"], p.params, registry, project_inputs=_sources("a.ARW")
        ).cache_keys("full")
        for pid, p in PRESETS.items()
    }
    wide, standard = keys["fixed_wide"], keys["fixed_standard"]
    changed = [s for s in wide if wide[s] != standard[s]]
    assert changed == [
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


def test_merge_params_prefers_overrides() -> None:
    base = {"align": {"fit_distortion": False, "model": "auto"}}
    merged = merge_params(base, {"align": {"fit_distortion": True}, "stack": {"kappa": 2.5}})
    assert merged == {
        "align": {"fit_distortion": True, "model": "auto"},
        "stack": {"kappa": 2.5},
    }
    assert base["align"]["fit_distortion"] is False  # 不修改输入
