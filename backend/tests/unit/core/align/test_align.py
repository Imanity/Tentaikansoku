"""对齐算法：合成广角数据（14mm 等效、径向畸变、周日旋转）上的精度验收（NFR-04）。"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from tentaikansoku.core.align.camera import CameraModel, rotation_matrix
from tentaikansoku.core.align.match import match_stars
from tentaikansoku.core.align.models import (
    PointPairs,
    fit_homography,
    fit_rotation,
    refine_rotation_sequence,
    residuals,
)
from tentaikansoku.core.align.transform import HomographyTransform, RotationTransform
from tentaikansoku.core.stars.detect import detect_stars
from tentaikansoku.testing.synthetic import RenderOptions, SkySpec, sky_frame, sky_truth

W, H = 1500, 1000
SPEC = SkySpec(
    W,
    H,
    focal_35mm=14.0,
    k1=-0.03,
    k2=0.004,
    interval_s=30.0,
    n_stars=2500,
    seed=5,
    render=RenderOptions(psf_sigma=1.3, gradient=0.0, read_noise=0.004),
)
FRAMES = [0, 20, 40, 60, 80]
REF = 40


@cache
def _stars(index: int) -> np.ndarray:
    image, _ = sky_frame(index, SPEC)
    det = detect_stars(image, threshold_sigma=5.0, min_area=4).stars
    det = det[(det["fwhm"] < 8) & (det["ecc"] < 0.8)]
    return np.stack([det["x"], det["y"]], axis=1).astype(np.float64)


@cache
def _pairs() -> dict[int, PointPairs]:
    result = {}
    for i in FRAMES:
        if i == REF:
            continue
        m = match_stars(_stars(i), _stars(REF))
        assert m is not None
        result[i] = PointPairs(_stars(i)[m.src_idx], _stars(REF)[m.dst_idx])
    return result


def _grid_error(transform: RotationTransform | HomographyTransform, index: int) -> np.ndarray:
    """整幅画面（含四角、地景区）网格点上的映射误差。"""
    gx, gy = np.meshgrid(np.linspace(0, W - 1, 41), np.linspace(0, H - 1, 27))
    truth = RotationTransform(SPEC.camera, sky_truth(SPEC, index, reference=REF).rotation)
    tx, ty = truth.to_reference(gx.ravel(), gy.ravel())
    px, py = transform.to_reference(gx.ravel(), gy.ravel())
    return np.hypot(px - tx, py - ty)


def test_camera_roundtrip_with_distortion() -> None:
    cam = CameraModel.from_focal_35mm(6000, 4000, 14.0, k1=-0.03, k2=0.004)
    x = np.array([0.0, 2999.5, 5999.0, 100.0])
    y = np.array([0.0, 1999.5, 3999.0, 3900.0])
    rx, ry = cam.ray_to_pixel(cam.pixel_to_ray(x, y))
    np.testing.assert_allclose(rx, x, atol=1e-6)
    np.testing.assert_allclose(ry, y, atol=1e-6)
    assert cam.focal_35mm == pytest.approx(14.0)


def test_transforms_are_invertible() -> None:
    cam = CameraModel.from_focal_35mm(800, 600, 20.0, k1=-0.02)
    rot = RotationTransform(cam, rotation_matrix([0.1, 0.9, 0.4], 0.03))
    hom = HomographyTransform(np.array([[1.01, 0.02, 3.0], [-0.01, 0.99, -2.0], [1e-5, 0, 1]]))
    for t in (rot, hom):
        x, y = np.array([10.0, 400.0, 790.0]), np.array([20.0, 300.0, 590.0])
        bx, by = t.from_reference(*t.to_reference(x, y))
        np.testing.assert_allclose(bx, x, atol=1e-6)
        np.testing.assert_allclose(by, y, atol=1e-6)


def test_match_recovers_rotated_and_shifted_field() -> None:
    """星表按亮度排序；另一帧旋转 25°、缩放、平移，丢失 10% 的星并混入 30% 无关源。"""
    rng = np.random.default_rng(1)
    dst = rng.uniform(0, 1000, (300, 2))
    angle = np.radians(25)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = (dst - 500) @ rot.T * 1.02 + 500 + [40, -25] + rng.normal(0, 0.1, dst.shape)
    keep = np.flatnonzero(rng.random(len(dst)) > 0.1)
    src_points, truth = list(moved[keep]), list(keep)
    for _ in range(90):  # 按随机位置插入无关源（亮度顺序中的「杂星」）
        at = int(rng.integers(0, len(src_points)))
        src_points.insert(at, rng.uniform(0, 1000, 2))
        truth.insert(at, -1)
    m = match_stars(np.array(src_points), dst, n_bright=60)
    assert m is not None
    assert len(m) > 200
    np.testing.assert_array_equal(np.array(truth)[m.src_idx], m.dst_idx)


def test_match_returns_none_for_unrelated_fields() -> None:
    rng = np.random.default_rng(2)
    assert match_stars(rng.uniform(0, 1000, (80, 2)), rng.uniform(0, 1000, (80, 2))) is None


def test_rotation3d_sequence_fit_meets_accuracy_target() -> None:
    """联合优化焦距与畸变后，整幅画面映射误差 RMS ≤ 0.3 px（实际远小于此）。"""
    pairs = _pairs()
    cam0 = CameraModel.from_focal_35mm(W, H, 15.0)  # EXIF 焦距偏差 7%
    keys = list(pairs)
    fit = refine_rotation_sequence(cam0, [pairs[k] for k in keys])
    errors = np.concatenate([_grid_error(t, k) for k, t in zip(keys, fit.transforms, strict=True)])
    assert np.sqrt(np.mean(errors**2)) < 0.3
    assert errors.max() < 1.0
    assert fit.camera.focal_35mm == pytest.approx(14.0, rel=0.01)
    assert fit.camera.k1 == pytest.approx(-0.03, abs=0.005)
    for k, t in zip(keys, fit.transforms, strict=True):
        assert np.sqrt(np.mean(residuals(t, pairs[k]) ** 2)) < 0.3


def test_homography_and_plain_rotation_are_worse_at_the_edges() -> None:
    """S2 结论的回归测试：不建模畸变时四角误差明显更大。"""
    pairs = _pairs()
    k = FRAMES[0]
    hom = fit_homography(pairs[k])
    rot = fit_rotation(CameraModel.from_focal_35mm(W, H, 14.0), pairs[k])
    assert _grid_error(hom, k).max() > 1.0
    assert _grid_error(rot, k).max() > 1.0
