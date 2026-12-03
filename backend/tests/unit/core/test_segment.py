"""天地分离：合成广角序列（周日旋转 + 地平线 + 树 + 地面灯光）上的精度验收（IoU ≥ 0.95）。"""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import cv2
import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.segment import (
    LABEL_GROUND,
    LABEL_NONE,
    LABEL_SKY,
    Stroke,
    activity,
    erode_sky,
    erode_sky_fractional,
    guided_filter,
    mask_rows,
    rasterize_strokes,
    refine_with_strokes,
    sample_mask,
    segment_sky,
)
from tentaikansoku.testing.synthetic import (
    RenderOptions,
    SkySpec,
    low_cloud_mask,
    sky_frame,
    sky_mask_truth,
)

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


# 左侧压着一片低云：静止、遮住星点、比上方天空暗，自动分割会把它判为地景
CLOUD_SPEC = replace(SPEC, cloud_span=(0.05, 0.45))


@cache
def _frames(n: int, step: int) -> tuple[np.ndarray, ...]:
    return tuple(sky_frame(i * step, SPEC)[0] for i in range(n))


@cache
def _cloud_frames() -> tuple[np.ndarray, ...]:
    return tuple(sky_frame(i * 6, CLOUD_SPEC)[0] for i in range(8))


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
    # 大网格（超过 cv2.remap 32767 的单边上限，如长流星的外接框）保持形状
    gx, gy = np.meshgrid(np.arange(0, 200, 0.5), np.arange(0, 100, 0.25))
    grid = sample_mask(mask, gx, gy, 200, 100)
    assert grid.shape == gx.shape
    assert gx.size > 32767
    assert grid[40, 10] == pytest.approx(1.0)
    assert grid[360, 390] == pytest.approx(0.0)
    eroded = erode_sky(mask, 2)
    assert eroded[2, 10] == 1.0
    assert eroded[4, 10] == 0.0


@pytest.mark.parametrize("pixels", [0.25, 1.024, 2.75])
def test_fractional_erosion_preserves_requested_distance(pixels: float) -> None:
    y = np.arange(80, dtype=np.float32)[:, None]
    mask = np.broadcast_to(np.clip((50 - y) / 10, 0, 1), (80, 120)).copy()
    expected = np.broadcast_to(np.clip((50 - y - pixels) / 10, 0, 1), mask.shape)
    result = erode_sky_fractional(mask, pixels)
    # 线性软边上的位移应精确；饱和拐角只要求有界 / 单调，不把插值当作真实距离场。
    assert np.max(np.abs(result[42:46] - expected[42:46])) < 1e-6
    assert np.all(result <= mask + 1e-7)
    assert np.array_equal(erode_sky_fractional(mask, 2), erode_sky(mask, 2))
    assert np.array_equal(erode_sky_fractional(mask, 0), mask)
    with pytest.raises(InvalidInputError):
        erode_sky_fractional(mask, float("nan"))


def test_rasterize_strokes_in_order_with_eraser() -> None:
    sky = Stroke("sky", 0.1, ((0.25, 0.5), (0.75, 0.5)))  # 半径 10 px 的横线
    erase = Stroke("erase", 0.05, ((0.5, 0.5),))
    ground = Stroke("ground", 0.05, ((0.75, 0.5),))
    labels = rasterize_strokes([sky, erase, ground], 100, 50)
    assert labels[25, 30] == LABEL_SKY
    assert labels[25, 50] == LABEL_NONE  # 被橡皮擦掉
    assert labels[25, 75] == LABEL_GROUND  # 后画的覆盖先画的
    assert labels[3, 50] == LABEL_NONE
    with pytest.raises(InvalidInputError):
        rasterize_strokes([Stroke("tree", 0.1, ((0.5, 0.5),))], 10, 10)  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        rasterize_strokes([Stroke("sky", 0.0, ((0.5, 0.5),))], 10, 10)


def _cloud_stroke() -> Stroke:
    """沿低云的中线画一笔「加天空」，只盖住云的一小部分。"""
    cloud = low_cloud_mask(CLOUD_SPEC)
    h, w = cloud.shape
    points = []
    for x in range(round(w * 0.08), round(w * 0.42), 6):
        rows = np.flatnonzero(cloud[:, x])
        points.append(((x + 0.5) / w, (float(rows.mean()) + 0.5) / h))
    return Stroke("sky", 6 / w, tuple(points))


def test_sky_stroke_fixes_low_cloud() -> None:
    truth = sky_mask_truth(CLOUD_SPEC)
    cloud = low_cloud_mask(CLOUD_SPEC)
    h, w = truth.shape
    frames = list(_cloud_frames())
    auto = segment_sky(frames)
    assert np.mean(auto.mask[cloud] >= 0.5) < 0.1  # 复现问题：低云被判为地景

    stroke = _cloud_stroke()
    covered = rasterize_strokes([stroke], w, h) == LABEL_SKY
    assert covered[cloud].mean() < 0.35
    fixed = segment_sky(frames, strokes=[stroke])
    pred = fixed.mask >= 0.5
    assert pred[cloud].mean() >= 0.95  # 与笔刷颜色相近、相连的云整片改回天空
    assert _iou(pred, truth) >= 0.98
    assert _iou(~pred, ~truth) >= 0.95  # 边界贴合到山体剪影，地景没有被吞掉
    assert fixed.edited_fraction > 0.01


def test_strokes_are_hard_constraints_with_local_effect() -> None:
    frames = list(_frames(8, 6))
    truth = sky_mask_truth(SPEC)
    h, w = truth.shape
    strokes = [
        Stroke("ground", 5 / w, ((0.5, 0.15), (0.55, 0.15))),  # 天空中央「加地景」
        Stroke("sky", 5 / w, ((0.3, 0.97),)),  # 地景里「加天空」
    ]
    labels = rasterize_strokes(strokes, w, h)
    assert truth[labels == LABEL_GROUND].all()
    assert not truth[labels == LABEL_SKY].any()
    auto = segment_sky(frames)
    edited = segment_sky(frames, strokes=strokes, stroke_reach=0.1)
    assert float(edited.mask[labels == LABEL_GROUND].max()) == 0.0
    assert float(edited.mask[labels == LABEL_SKY].min()) == 1.0
    # 影响只在笔刷附近（0.1 画宽 + 导向滤波半径）；天空纹理均匀，翻转的面积与笔刷相当
    distance = cv2.distanceTransform((labels == LABEL_NONE).astype(np.uint8), cv2.DIST_L2, 5)
    far = distance > 0.15 * w
    np.testing.assert_allclose(edited.mask[far], auto.mask[far], atol=1e-5)
    flipped = (edited.mask >= 0.5) != (auto.mask >= 0.5)
    assert flipped.sum() <= 4 * (labels != LABEL_NONE).sum()


def test_refine_with_strokes_edge_cases() -> None:
    binary = np.ones((40, 60), np.uint8)
    image = np.full((40, 60, 3), 80, np.uint8)
    labels = np.zeros((40, 60), np.uint8)
    np.testing.assert_array_equal(refine_with_strokes(binary, image, labels, 10), binary)
    labels[20, 30] = LABEL_GROUND  # 区域内只有天空：无法建颜色模型，只施加笔刷本身
    out = refine_with_strokes(binary, image, labels, 10)
    assert out[20, 30] == 0
    assert int(out.sum()) == binary.size - 1
    with pytest.raises(InvalidInputError):
        refine_with_strokes(binary, image[:10], labels, 10)
    with pytest.raises(InvalidInputError):
        segment_sky(list(_frames(4, 10)), stroke_reach=-0.1)
