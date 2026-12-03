"""结果精修：改显隐 / 亮度不再解码，合成与独立导出严格一致。"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.pipeline.artifacts import ImageLayer
from tentaikansoku.pipeline.context import StepContext
from tentaikansoku.pipeline.graph import Graph
from tentaikansoku.pipeline.meteors import MeteorLayer, MeteorPatch, MeteorRefinementInput
from tentaikansoku.pipeline.operators.export import _meteor_rgba
from tentaikansoku.pipeline.operators.meteor_paste import MeteorPasteOperator, PasteParams
from tentaikansoku.pipeline.registry import build_default_registry
from tentaikansoku.pipeline.templates import FIXED
from tentaikansoku.storage.project_file import MeteorEdit, migrate_meteor_params

from .helpers import RecordingObserver
from .test_graph import _sources


@pytest.mark.parametrize(
    ("enabled", "gain", "global_gain"), [(False, 1.0, 1.0), (True, 0.4, 1.5), (True, 1.0, 0.0)]
)
def test_refinement_composite_and_standalone_layer_agree(
    tmp_path: Path, enabled: bool, gain: float, global_gain: float
) -> None:
    base = np.full((32, 48, 3), 0.02, np.float32)
    np.save(tmp_path / "base.npy", base)
    data = np.full((8, 12, 3), 0.1, np.float32)
    np.save(tmp_path / "patch.npy", data)
    extracted = MeteorLayer(
        width=48,
        height=32,
        patches=[
            MeteorPatch(candidate="0123456789ab", x=10, y=12, width=12, height=8, file="patch.npy"),
        ],
    ).bind(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    ctx = StepContext(
        job_id="test",
        step_id="paste",
        cache_key="test",
        scale="full",
        workdir=work,
        previews_dir=tmp_path / "previews",
        observer=RecordingObserver(),
        cancel_event=threading.Event(),
        pool=None,
    )
    result = MeteorPasteOperator().run(
        ctx,
        {
            "image": ImageLayer(file="base.npy", width=48, height=32, channels=3).bind(tmp_path),
            "meteors": extracted,
            "refinement": MeteorRefinementInput(
                edits={"0123456789ab": MeteorEdit(enabled=enabled, gain=gain)}
            ),
        },
        PasteParams(gain=global_gain),
    )
    image = np.load(work / "result.npy")
    expected = base.copy()
    if enabled:
        expected[12:20, 10:22] += data * gain * global_gain
    assert np.max(np.abs(image - expected)) < 1e-7
    assert np.array_equal(np.load(tmp_path / "base.npy"), base)
    assert np.array_equal(np.load(tmp_path / "patch.npy"), data)
    # 删除上游文件后，输出流星层依旧自包含，独立导出亮度与最终结果一致。
    (tmp_path / "patch.npy").unlink()
    layer = result["layer"]
    assert isinstance(layer, MeteorLayer)
    exported = (
        _meteor_rgba(layer.bind(work), base.shape)[..., :3][..., ::-1].astype(np.float32) / 65535
    )
    assert np.max(np.abs(exported - (expected - base))) <= 1 / 65535


def test_refinement_and_base_adjustments_reuse_extraction() -> None:
    registry = build_default_registry()
    inputs = _sources("a.ARW")
    original = Graph.build(FIXED, {}, registry, inputs).cache_keys("full")
    inputs["meteor_refinement"] = MeteorRefinementInput(
        edits={"0123456789ab": MeteorEdit(enabled=False)}
    )
    refined = Graph.build(FIXED, {}, registry, inputs).cache_keys("full")
    assert [s for s in original if original[s] != refined[s]] == ["paste", "export"]
    for params in (
        {"stars": {"strength": 0.8}},
        {"gradient": {"neutralize": False}},
        {"paste": {"gain": 0.5}},
    ):
        changed = Graph.build(FIXED, params, registry, inputs).cache_keys("full")
        assert changed["extract"] == original["extract"]
        assert changed["paste"] != original["paste"]


def test_legacy_extraction_settings_migrate_without_overriding_explicit_new_settings() -> None:
    old = {
        "paste": {"gain": 0.8, "placement": "ground", "auto_accept": False, "feather": 3},
        "extract": {"feather": 4},
    }
    migrated = migrate_meteor_params(old)
    assert migrated == {
        "paste": {"gain": 0.8},
        "extract": {"placement": "ground", "auto_accept": False, "feather": 4},
    }
    assert old["paste"]["placement"] == "ground"
