"""长序列对齐（core.align.pole）：由已对齐帧拟合天极，按时间预测旋转，引导配对。"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.match import match_stars
from tentaikansoku.core.align.models import fit_rotation
from tentaikansoku.core.align.pole import SIDEREAL_RATE, fit_pole, match_predicted
from tentaikansoku.testing.synthetic import SkySpec, sky_star_positions, sky_truth

SPEC = SkySpec(1800, 1200, focal_35mm=14.0, k1=-0.02, interval_s=30.0, n_stars=6000, seed=7)
REF = 240  # 基准帧：第 2 小时


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(float(np.linalg.norm(Rotation.from_matrix(a @ b.T).as_rotvec())))


def test_pole_from_nearby_frames_predicts_hours_away() -> None:
    # 只用基准帧前后 10 分钟的帧拟合天极，外推到 2 小时外
    near = [REF - 20, REF - 10, REF + 10, REF + 20]
    rotations = [sky_truth(SPEC, i, reference=REF).rotation for i in near]
    dts = [(i - REF) * SPEC.interval_s for i in near]
    pole = fit_pole(rotations, dts)
    assert pole is not None
    assert abs(pole.rate / SIDEREAL_RATE - 1.0) < 1e-3
    for far in (0, REF + 240):
        truth = sky_truth(SPEC, far, reference=REF).rotation
        predicted = pole.rotation((far - REF) * SPEC.interval_s)
        assert _angle_deg(predicted, truth) < 0.01


def test_pole_rejects_static_or_non_sidereal_rotations() -> None:
    eye = [np.eye(3), np.eye(3)]
    assert fit_pole(eye, [60.0, 120.0]) is None  # 星不动（跟踪拍摄）
    fast = [Rotation.from_rotvec([0, 0, 0.05 * k]).as_matrix() for k in (1, 2)]
    assert fit_pole(fast, [60.0, 120.0]) is None  # 转得远比恒星日快：不是固定机位
    assert fit_pole([], []) is None


def test_predicted_matching_aligns_frames_hours_apart() -> None:
    rng = np.random.default_rng(1)
    ref_xy, _ = sky_star_positions(REF, SPEC)
    near = [REF - 20, REF + 20]
    pole = fit_pole(
        [sky_truth(SPEC, i, reference=REF).rotation for i in near],
        [(i - REF) * SPEC.interval_s for i in near],
    )
    assert pole is not None
    camera = SPEC.camera
    for far in (REF - 240, REF + 240):  # 前后 2 小时：星空转过 30°
        frame_xy, _ = sky_star_positions(far, SPEC)
        frame_xy = frame_xy[:800] + rng.normal(0, 0.15, (min(800, len(frame_xy)), 2))
        refs = ref_xy[:800] + rng.normal(0, 0.15, (min(800, len(ref_xy)), 2))
        pairs = match_predicted(
            camera,
            pole.rotation((far - REF) * SPEC.interval_s),
            frame_xy,
            refs,
            radius=15.0,
            refine_radius=2.0,
        )
        assert pairs is not None
        assert len(pairs.frame) >= 100
        truth = sky_truth(SPEC, far, reference=REF).rotation
        assert _angle_deg(fit_rotation(camera, pairs).r, truth) < 0.01
        # 同样的两帧，三角形不变量初配做不到（投影变形）或配对很少
        direct = match_stars(frame_xy, refs)
        assert direct is None or len(direct.src_idx) < len(pairs.frame)


def test_relative_transform_maps_between_frames_without_the_reference_view() -> None:
    from tentaikansoku.core.align.transform import RotationTransform, relative_transform

    camera = SPEC.camera
    a, b = REF - 300, REF - 290  # 两帧都在基准帧 2.5 小时前，彼此相差 5 分钟
    ta = RotationTransform(camera, sky_truth(SPEC, a, reference=REF).rotation)
    tb = RotationTransform(camera, sky_truth(SPEC, b, reference=REF).rotation)
    xy_b, _ = sky_star_positions(b, SPEC)
    xy_a, _ = sky_star_positions(a, SPEC)
    rel = relative_transform(ta, tb)
    x, y = rel.to_reference(xy_b[:50, 0], xy_b[:50, 1])
    from scipy.spatial import cKDTree

    dist, _ = cKDTree(xy_a).query(np.stack([x, y], axis=1)[np.isfinite(x)])
    assert np.median(dist) < 1e-6
