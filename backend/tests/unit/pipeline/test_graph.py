from __future__ import annotations

import pytest

from tentaikansoku.pipeline.graph import Graph, GraphError, PipelineTemplate, StepSpec
from tentaikansoku.pipeline.registry import OperatorRegistry, build_default_registry
from tentaikansoku.pipeline.templates import DEMO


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
