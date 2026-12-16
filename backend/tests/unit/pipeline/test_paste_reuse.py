"""相邻流星共享源片：每源一次解码、两种位置与直接提取逐值一致。"""

from __future__ import annotations

import threading
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tentaikansoku.pipeline.alignment import TransformSpec
from tentaikansoku.pipeline.context import StepContext
from tentaikansoku.pipeline.operator import Cancelled
from tentaikansoku.pipeline.operators.meteor_extract import (
    Geometry,
    PasteItem,
    Placement,
    _temporal_samples,
    extract_patches,
    paste_frame,
)

from .helpers import RecordingObserver


def test_temporal_samples_match_whole_region_and_release_mappings(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    data = rng.normal(0.1, 0.02, (5, 280, 80, 3)).astype(np.float32)
    data[1:, 0, 0] = np.nan
    data[2, 150:200] = np.nan
    files = tuple(f"{i}.npy" for i in range(5))
    for file, image in zip(files, data, strict=True):
        np.save(tmp_path / file, image)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = data[0] - np.nanmedian(data[1:], axis=0).astype(np.float32)
    actual = _temporal_samples(files, str(tmp_path))
    np.testing.assert_array_equal(actual, expected, strict=True)
    for file in files:
        (tmp_path / file).unlink()  # Windows 上验证仍持有输出数组时，输入 mmap 也已关闭。


def test_temporal_samples_close_earlier_mappings_when_a_read_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    np.save(tmp_path / "0.npy", np.ones((200, 80, 3), np.float32))
    original = np.load
    opened = []

    def load(path: Path, **kwargs: Any) -> Any:
        if path.name == "missing.npy":
            raise OSError("read failed")
        value = original(path, **kwargs)
        if isinstance(value, np.memmap):
            opened.append(value)
        return value

    monkeypatch.setattr(np, "load", load)
    with pytest.raises(OSError, match="read failed"):
        _temporal_samples(("0.npy", "0.npy", "missing.npy"), str(tmp_path))
    assert len(opened) == 1
    assert opened[0]._mmap.closed


def _context(path: Path, pool: ThreadPoolExecutor | None = None) -> StepContext:
    path.mkdir()
    return StepContext(
        job_id="test",
        step_id="paste",
        cache_key="test",
        scale="full",
        workdir=path,
        previews_dir=path / "previews",
        observer=RecordingObserver(),
        cancel_event=threading.Event(),
        pool=pool,
        parallelism=2,
    )


def _items() -> list[PasteItem]:
    specs = [
        TransformSpec(
            model="homography", matrix=[[1, 0.003, i * 2.1], [0.002, 1, -i * 1.3], [0, 0, 1]]
        )
        for i in range(4)
    ]
    return [
        (
            "1",
            "1",
            specs[1],
            [("0", specs[0]), ("2", specs[2]), ("3", specs[3])],
            [("first", 3, 1, 75, 26, 2), ("second", 61, 43, 120, 65, 3)],
        ),
        (
            "2",
            "2",
            specs[2],
            [("0", specs[0]), ("1", specs[1]), ("3", specs[3])],
            [("third", 40, 55, 152, 82, 3)],
        ),
    ]


@pytest.mark.parametrize("placement", ["stars", "ground"])
@pytest.mark.parametrize("neighbors", [True, False])
def test_reuse_preserves_patch_values_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: Placement, neighbors: bool
) -> None:
    rng = np.random.default_rng(9)
    images = {str(i): rng.normal(0.2, 0.02, (96, 160, 3)).astype(np.float32) for i in range(4)}
    originals = {k: v.copy() for k, v in images.items()}
    calls: Counter[str] = Counter()

    def decode(path: Path, **kwargs: Any) -> np.ndarray:
        assert kwargs == {"white_balance": "daylight", "hot_pixels": None, "calibration": None}
        calls[path.name] += 1
        return images[path.name]

    monkeypatch.setattr("tentaikansoku.pipeline.operators.meteor_extract.load_linear", decode)
    mask = np.full((48, 80), 255, np.uint8)
    mask[40:] = 0
    np.save(tmp_path / "mask.npy", mask)
    options = {
        "mask_path": str(tmp_path / "mask.npy"),
        "width": 160,
        "height": 96,
        "white_balance": "daylight",
        "hot_pixels": None,
        "calibration": None,
        "feather": 2.0,
    }
    items = _items()
    if not neighbors:
        # 同帧多颗流星，且没有背景：直接路径也必须保持顺序和缺邻帧退化语义。
        items = [(i[0], i[1], i[2], [], i[4]) for i in items]
    baseline = tmp_path / "old"
    baseline.mkdir()
    geometry = Geometry(None, None, placement)
    expected = [paste_frame(i, out_dir=str(baseline), geometry=geometry, **options) for i in items]
    assert sum(calls.values()) == (8 if neighbors else 2)
    calls.clear()
    ctx = _context(tmp_path / "new")
    actual = extract_patches(ctx, items, geometry, out_dir=str(ctx.workdir), **options)
    assert actual == expected
    assert len(calls) == (4 if neighbors else 2)
    assert all(n == 1 for n in calls.values())
    for row in actual:
        for patch in row:
            np.testing.assert_array_equal(
                np.load(ctx.workdir / patch.file), np.load(baseline / patch.file), strict=True
            )
    for key in images:
        np.testing.assert_array_equal(images[key], originals[key], strict=True)
    assert not (ctx.workdir / "_samples").exists()


@pytest.mark.parametrize("error", [OSError, Cancelled])
def test_reuse_cleans_samples_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    ctx = _context(tmp_path / "work")

    def decode(path: Path, **_kwargs: Any) -> np.ndarray:
        if path.name == "2":
            raise error("interrupted")
        return np.ones((96, 160, 3), np.float32)

    monkeypatch.setattr("tentaikansoku.pipeline.operators.meteor_extract.load_linear", decode)
    with pytest.raises(error):
        extract_patches(
            ctx,
            _items(),
            Geometry(None, None, "stars"),
            out_dir=str(ctx.workdir),
            mask_path="unused",
            width=160,
            height=96,
            feather=2.0,
            white_balance="camera",
            hot_pixels=None,
            calibration=None,
        )
    assert not (ctx.workdir / "_samples").exists()


@pytest.mark.parametrize("error", [OSError, Cancelled])
def test_map_drains_running_writers_before_propagating_error(
    tmp_path: Path, error: type[Exception]
) -> None:
    started, failing, release = threading.Event(), threading.Event(), threading.Event()

    def worker(item: int) -> None:
        if item == 0:
            assert started.wait(5)
            failing.set()
            raise error("interrupted")
        started.set()
        assert release.wait(5)
        (tmp_path / "last-write").write_text("finished")

    with ThreadPoolExecutor(2) as pool, ThreadPoolExecutor(1) as caller:
        ctx = _context(tmp_path / "work", pool)
        result = caller.submit(ctx.map, worker, [0, 1], label="test")
        try:
            assert failing.wait(5)
            with pytest.raises(TimeoutError):
                result.result(timeout=0.05)
        finally:
            release.set()
        with pytest.raises(error):
            result.result(timeout=5)
    assert (tmp_path / "last-write").read_text() == "finished"
