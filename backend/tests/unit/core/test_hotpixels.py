"""热像素检测与修复（core.hotpixels）：合成 Bayer 序列上的召回率与误检率。"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.hotpixels import (
    SCORE_SCALE,
    excess_score,
    find_hot_pixels,
    repair_cfa,
    score_threshold,
)
from tentaikansoku.testing.synthetic import CfaSpec, CfaTruth, cfa_sequence


def _detect(frames: list[npt.NDArray[np.uint16]]) -> npt.NDArray[np.int32]:
    total = np.zeros(frames[0].shape, dtype=np.int32)
    for frame in frames:
        total += excess_score(frame)
    mean = total.astype(np.float32) / np.float32(SCORE_SCALE * len(frames))
    return find_hot_pixels(mean, len(frames))


def _as_set(coords: npt.NDArray[np.int32]) -> set[tuple[int, int]]:
    return {(int(y), int(x)) for y, x in coords}


@pytest.fixture(scope="module")
def sequence() -> tuple[list[npt.NDArray[np.uint16]], CfaTruth]:
    return cfa_sequence(CfaSpec())


def test_detects_hot_warm_and_dead_pixels(
    sequence: tuple[list[npt.NDArray[np.uint16]], CfaTruth],
) -> None:
    frames, truth = sequence
    found = _as_set(_detect(frames))
    hot, warm, dead = _as_set(truth.hot), _as_set(truth.warm), _as_set(truth.dead)
    assert len(found & hot) / len(hot) >= 0.95
    assert len(found & warm) / len(warm) >= 0.9  # 单帧只高出 2–5 σ
    assert len(found & dead) / len(dead) >= 0.9
    false = found - hot - dead
    assert len(false) <= 5e-5 * frames[0].size


def test_static_lights_and_moving_stars_are_kept(
    sequence: tuple[list[npt.NDArray[np.uint16]], CfaTruth],
) -> None:
    frames, truth = sequence
    found = _detect(frames)
    for x, y in truth.lights:  # 点光源有宽度，抬高相邻像素，不是孤立的离群点
        near = (np.abs(found[:, 0] - y) <= 3) & (np.abs(found[:, 1] - x) <= 3)
        assert not near.any()
    # 星每帧移动：单帧最多贡献 SCORE_CLIP / N，低于阈值
    single = find_hot_pixels(excess_score(frames[0]).astype(np.float32) / SCORE_SCALE / 12, 12)
    assert len(single) == 0


def test_repair_restores_neighbourhood(
    sequence: tuple[list[npt.NDArray[np.uint16]], CfaTruth],
) -> None:
    frames, truth = sequence
    coords = np.concatenate([truth.hot, truth.dead])
    frame = frames[0].copy()
    repair_cfa(frame, coords)
    ys, xs = coords[:, 0], coords[:, 1]
    expected = truth.clean[ys, xs]
    sigma = np.sqrt(6.0**2 + (expected - 512))
    error = np.abs(frame[ys, xs].astype(np.float32) - expected)
    assert np.mean(error < 4 * sigma) >= 0.95
    untouched = np.ones(frame.shape, dtype=bool)
    untouched[ys, xs] = False
    assert np.array_equal(frame[untouched], frames[0][untouched])


def test_repair_skips_other_bad_neighbours() -> None:
    cfa = np.full((12, 12), 1000, dtype=np.uint16)
    cfa[6, 6] = cfa[6, 8] = 9000  # 同色相邻的两个热像素
    repair_cfa(cfa, np.array([[6, 6], [6, 8]], dtype=np.int32))
    assert cfa[6, 6] == 1000
    assert cfa[6, 8] == 1000


def test_repair_handles_border_and_empty() -> None:
    cfa = np.full((8, 8), 500, dtype=np.uint16)
    cfa[0, 0] = 4000
    repair_cfa(cfa, np.array([[0, 0]], dtype=np.int32))
    assert cfa[0, 0] == 500
    repair_cfa(cfa, np.zeros((0, 2), dtype=np.int32))
    with pytest.raises(InvalidInputError):
        repair_cfa(cfa, np.array([[8, 0]], dtype=np.int32))


def test_threshold_and_input_checks() -> None:
    assert score_threshold(16) == pytest.approx(4.5 / 4)
    assert score_threshold(4) > score_threshold(64)
    with pytest.raises(InvalidInputError):
        excess_score(np.zeros((10, 10), dtype=np.float32))  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        score_threshold(0)


def test_64_frames_detect_subnoise_warm_pixels_without_many_false_repairs() -> None:
    frames, truth = cfa_sequence(
        CfaSpec(
            width=192,
            height=144,
            frames=64,
            warm=60,
            hot=20,
            dead=5,
            stars=15,
            lights=4,
            warm_sigma_range=(0.8, 1.2),
            seed=8,
        )
    )
    warm = _as_set(truth.warm)
    short, long = _as_set(_detect(frames[::4])), _as_set(_detect(frames))
    recall_short, recall_long = len(short & warm) / len(warm), len(long & warm) / len(warm)
    assert recall_long >= 0.8
    assert recall_long - recall_short >= 0.25
    assert len(long - _as_set(truth.hot) - _as_set(truth.dead)) <= 1e-4 * frames[0].size
