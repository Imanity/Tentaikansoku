"""天地分离：合成广角序列（周日旋转 + 地平线 + 树 + 地面灯光）上的精度验收（IoU ≥ 0.95）。"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.segment import (
    activity,
    erode_sky,
    guided_filter,
    mask_rows,
    sample_mask,
    segment_sky,
)
from tentaikansoku.testing.synthetic import RenderOptions, SkySpec, sky_frame, sky_mask_truth

SPEC = SkySpec(
    900,
    600,
    focal_35mm=14.0,
    k1=-0.03,
    k2=0.004,
    interval_s=30.0,
    n_stars=2000,
    seed=7,
    trees=4,
    render=RenderOptions(psf_sigma=1.3, gradient=0.0, read_noise=0.004),
)


@cache
def _frames(n: int, step: int) -> tuple[np.ndarray, ...]:
    return tuple(sky_frame(i * step, SPEC)[0] for i in range(n))


def _iou(pred: np.ndarray, truth: np.ndarray) -> float:
    return float((pred & truth).sum() / max(1, (pred | truth).sum()))


@pytest.mark.parametrize(("n", "step"), [(8, 6), (4, 10), (2, 20)])
def test_segmentation_meets_iou_target(n: int, step: int) -> None:
    truth = sky_mask_truth(SPEC)
    result = segment_sky(list(_frames(n, step)))
    pred = result.mask >= 0.5
    assert result.has_ground
    assert result.used_motion == (n >= 3)
    assert result.mask.shape == truth.shape
    assert _iou(pred, truth) >= 0.95  # 天空
    # 地景面积小，同样的边界误差影响更大；只有 2 帧时没有星点移动线索，只能按亮度判断
    assert _iou(~pred, ~truth) >= (0.93 if n >= 3 else 0.85)
    assert result.mask.min() >= 0.0
    assert result.mask.max() <= 1.0


def test_sky_only_sequence_has_no_ground() -> None:
    spec = SkySpec(600, 400, horizon=False, n_stars=1500, seed=2, render=SPEC.render)
    result = segment_sky([sky_frame(i * 8, spec)[0] for i in range(5)])
    assert not result.has_ground
    assert float(result.mask.min()) == 1.0
    assert (result.horizon == 400).all()


def test_activity_is_higher_where_stars_move() -> None:
    frames = list(_frames(8, 6))
    act = activity(frames)
    truth = sky_mask_truth(SPEC)
    assert np.median(act[truth]) > 1.5 * np.median(act[~truth])
    with pytest.raises(InvalidInputError):
        activity(frames[:1])


def test_guided_filter_follows_guide_edges() -> None:
    guide = np.zeros((40, 40), np.float32)
    guide[:, 20:] = 1.0
    src = np.zeros((40, 40), np.float32)
    src[:, 17:] = 1.0  # 粗糙蒙版的边比真实边偏 3 像素
    out = guided_filter(guide, src, radius=4, eps=1e-4)
    assert out[20, 10] < 0.15
    assert out[20, 28] > 0.85
    assert abs(float(out[20, 19]) - float(out[20, 20])) > 0.3  # 边缘贴合到引导图的边


def test_mask_resampling_helpers() -> None:
    mask = np.zeros((10, 20), np.float32)
    mask[:5] = 1.0  # 上半为天空
    rows = mask_rows(mask, 200, 100, 0, 100)
    assert rows.shape == (100, 200)
    assert rows[10, 100] == pytest.approx(1.0)
    assert rows[90, 100] == pytest.approx(0.0)
    values = sample_mask(
        mask, np.array([100.0, 100.0, -50.0]), np.array([10.0, 90.0, 10.0]), 200, 100
    )
    np.testing.assert_allclose(values, [1.0, 0.0, 0.0], atol=1e-6)
    eroded = erode_sky(mask, 2)
    assert eroded[2, 10] == 1.0
    assert eroded[4, 10] == 0.0
