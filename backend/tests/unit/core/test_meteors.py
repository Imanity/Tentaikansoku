"""流星识别（core.meteors）：合成序列上的召回率与误判率，以及线段拆分、跨帧关联、分类规则。"""

from __future__ import annotations

import math
from functools import cache

import cv2
import numpy as np
import pytest

import tentaikansoku.core.meteors as meteors
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.meteors import (
    DetectParams,
    Streak,
    associate,
    classify,
    find_streaks,
    star_mask,
    temporal_background,
    temporal_residual,
)
from tentaikansoku.testing.synthetic import (
    RenderOptions,
    SkySpec,
    Transient,
    TransientSpec,
    plan_transients,
    sky_frame,
    sky_mask_truth,
    transient_layer,
)

N = 12


def test_dense_compact_residuals_do_not_scan_every_pair_in_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """密集噪声团不能让末帧退化为数千万次 Python 配对。"""
    pieces = [
        meteors._piece(np.array([x, x + 1.0]), np.array([y, y + 1.0]), np.ones(2))
        for y in range(0, 200, 10)
        for x in range(0, 100, 10)
    ]
    comparisons = 0
    original = meteors._mergeable

    def counted(a: meteors._Piece, b: meteors._Piece, max_gap: float) -> bool:
        nonlocal comparisons
        comparisons += 1
        return original(a, b, max_gap)

    monkeypatch.setattr(meteors, "_mergeable", counted)
    result = meteors._merge(pieces, max_gap=12.0)
    assert len(result) == len(pieces)
    assert comparisons < 4 * len(pieces)


def test_incremental_merge_preserves_greedy_merge_order() -> None:
    """合并会改变方向和可达范围；新配对、失效配对都必须按原贪心顺序处理。"""
    rng = np.random.default_rng(91)
    pieces = []
    for _ in range(90):
        x, y = rng.uniform(0, 180), rng.choice([20.0, 40.0, 60.0])
        xs = x + np.arange(rng.integers(3, 20), dtype=np.float64)
        ys = np.full_like(xs, y) + rng.normal(0, 0.4, xs.size)
        pieces.append(meteors._piece(xs, ys, np.ones_like(xs)))

    expected = sorted(pieces, key=lambda p: -p.length)
    while True:
        pair = next(
            (
                (i, j)
                for i, a in enumerate(expected)
                for j in range(i + 1, len(expected))
                if meteors._mergeable(a, expected[j], 12.0)
            ),
            None,
        )
        if pair is None:
            break
        i, j = pair
        a, b = expected[i], expected.pop(j)
        expected[i] = meteors._piece(
            np.concatenate([a.xs, b.xs]),
            np.concatenate([a.ys, b.ys]),
            np.concatenate([a.w, b.w]),
        )
    result = meteors._merge(list(pieces), 12.0)
    assert len(result) == len(expected)
    for actual, wanted in zip(result, expected, strict=True):
        assert actual.cx == pytest.approx(wanted.cx, abs=1e-10)
        assert actual.cy == pytest.approx(wanted.cy, abs=1e-10)
        assert actual.length == pytest.approx(wanted.length, abs=1e-10)


def test_line_features_do_not_copy_the_whole_residual_for_each_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    residual = _line_image([(40.0, 60.0, 260.0, 120.0)])
    original = np.nan_to_num
    full_copies = 0

    def counted(values: np.ndarray, *args: object, **kwargs: object) -> np.ndarray:
        nonlocal full_copies
        full_copies += values.shape == residual.shape
        return original(values, *args, **kwargs)

    monkeypatch.setattr(np, "nan_to_num", counted)
    assert find_streaks(residual, 0)
    assert full_copies <= 1


def _spec(seed: int) -> SkySpec:
    # 星点几乎不动（相当于已对齐），只考察瞬态目标的检测与分类
    return SkySpec(
        900,
        600,
        focal_35mm=14.0,
        interval_s=0.2,
        n_stars=2000,
        seed=7 + seed,
        trees=4,
        render=RenderOptions(psf_sigma=1.3, gradient=0.0, read_noise=0.004),
    )


@cache
def _detect(seed: int) -> tuple[list[Transient], list[Streak], list[str]]:
    spec = _spec(seed)
    transients = plan_transients(
        spec, N, TransientSpec(meteors=10, planes=1, satellites=3, seed=seed)
    )
    frames = [sky_frame(i, spec)[0] + transient_layer(spec, i, transients) for i in range(N)]
    sky = sky_mask_truth(spec)
    streaks: list[Streak] = []
    for i in range(N):
        lo, hi = max(0, i - 3), min(N, i + 4)
        background = temporal_background(frames[lo:hi], i - lo)
        # 与 meteor_detect 相同：残差 = 本帧 − 背景，星点位置不参与阈值
        streaks += find_streaks(frames[i] - background, i, sky=sky, exclude=star_mask(background))
    classes = classify(streaks, associate(streaks), image_width=spec.width)
    return transients, streaks, [c.kind for c in classes]


def _on_segment(s: Streak, seg: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = seg
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    cx, cy = (s.x0 + s.x1) / 2, (s.y0 + s.y1) / 2
    perp = abs(-(cx - x0) * uy + (cy - y0) * ux)
    along = (cx - x0) * ux + (cy - y0) * uy
    return perp < 6 and -10 < along < length + 10


def test_meteor_recall_and_misclassification_on_synthetic_sequences() -> None:
    meteors_found = meteors = others_as_meteor = others = 0
    for seed in (0, 1, 2, 3, 4, 5):
        transients, streaks, kinds = _detect(seed)
        for t in transients:
            for frame, seg in zip(t.frames, t.segments, strict=True):
                hit = [
                    k
                    for k, s in zip(kinds, streaks, strict=True)
                    if s.frame == frame and _on_segment(s, seg)
                ]
                if t.kind == "meteor":
                    meteors += 1
                    meteors_found += "meteor" in hit
                else:
                    others += 1
                    others_as_meteor += "meteor" in hit
    # M4 验收：合成数据流星召回 ≥ 90%，飞机 / 卫星被判为流星 ≤ 10%
    assert meteors_found / meteors >= 0.9
    assert others_as_meteor / others <= 0.1


def _line_image(lines: list[tuple[float, float, float, float]], peak: float = 0.2) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.zeros((200, 300), np.float32)
    for x0, y0, x1, y1 in lines:
        cv2.line(img, (round(x0), round(y0)), (round(x1), round(y1)), peak, 2)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return (img + rng.normal(0, 0.004, img.shape)).astype(np.float32)


def test_crossing_lines_are_split() -> None:
    res = _line_image([(40, 40, 260, 160), (60, 170, 250, 30)])
    streaks = find_streaks(res, 0)
    assert len(streaks) == 2
    angles = sorted(math.degrees(s.angle) for s in streaks)
    assert angles[0] == pytest.approx(math.degrees(math.atan2(160 - 40, 220)), abs=3)
    assert angles[1] == pytest.approx(180 - math.degrees(math.atan2(140, 190)), abs=3)


def _streak(
    frame: int, x0: float, y0: float, x1: float, y1: float, profile: list[float] | None = None
) -> Streak:
    return Streak(frame, x0, y0, x1, y1, 2.0, 10.0, 20.0, tuple(profile or [1.0] * 32))


def test_collinear_segments_in_consecutive_frames_form_a_track() -> None:
    satellite = [_streak(i, 50 + 110 * i, 100, 150 + 110 * i, 100) for i in range(3)]
    # 流星雨：同一辐射点方向、相邻帧，但不在同一直线上首尾相接
    shower = [_streak(5, 100, 300, 200, 250), _streak(6, 120, 330, 220, 280)]
    tracks = associate(satellite + shower)
    assert tracks[0] is not None
    assert tracks[0] == tracks[1] == tracks[2]
    assert tracks[3] is None
    assert tracks[4] is None


def test_classification_rules() -> None:
    hump = [math.sin(math.pi * (i + 0.5) / 32) ** 1.5 for i in range(32)]
    blink = [1.0 if i % 6 == 0 else 0.05 for i in range(32)]
    flat = [1.0] * 32
    streaks = [
        _streak(0, 0, 0, 120, 0, hump),
        _streak(1, 0, 50, 120, 50, blink),
        _streak(2, 0, 90, 300, 90, flat),
    ]
    kinds = [c.kind for c in classify(streaks, [None, None, None], image_width=900)]
    assert kinds == ["meteor", "plane", "satellite"]
    tracked = classify(streaks[:1], [0], image_width=900)[0]
    assert (tracked.kind, tracked.track) == ("satellite", 0)  # 跨帧出现的不会是流星


def test_input_checks() -> None:
    with pytest.raises(InvalidInputError):
        temporal_residual([np.zeros((4, 4), np.float32)] * 2, 0)
    with pytest.raises(InvalidInputError):
        find_streaks(np.zeros((4, 4, 3), np.float32), 0)


def test_chains_of_fragments_are_not_lines_but_star_gaps_are_bridged() -> None:
    rng = np.random.default_rng(0)
    residual = rng.normal(0.0, 0.01, (120, 220)).astype(np.float32)
    # 四段短线沿同一直线排列，段间留 16 像素空隙（星场中残差碎片的典型样子）
    for k in range(4):
        x = 20 + k * 28
        residual[59:62, x : x + 12] += 0.2
    params = DetectParams(min_length=12.0)
    assert find_streaks(residual, 0, params=params) == []
    # 同样的缺口如果是星点排除区（真实的线被星点切断），仍是一条完整的线
    stars = np.zeros(residual.shape, dtype=bool)
    for k in range(3):
        stars[55:66, 32 + k * 28 : 48 + k * 28] = True
    found = find_streaks(residual, 0, exclude=stars, params=params)
    assert len(found) == 1
    assert found[0].coverage == 1.0
    assert found[0].length > 90


def test_noisier_regions_get_a_local_threshold() -> None:
    # 下半幅是地平线附近的光害区：噪声大 4 倍；上半幅有一条暗线
    rng = np.random.default_rng(3)
    residual = rng.normal(0.0, 0.01, (240, 320)).astype(np.float32)
    residual[120:] = rng.normal(0.0, 0.04, (120, 320))
    residual[45:48, 60:200] += 0.06
    found = find_streaks(residual, 0, params=DetectParams())
    assert len(found) == 1
    assert found[0].y0 < 60
    assert found[0].snr > 4  # 以该处（安静区）的噪声为单位


def _seg(frame: int, x0: float, x1: float) -> Streak:
    return Streak(frame, x0, 50.0, x1, 50.0, 3.0, 10.0, 12.0)


def test_single_segments_join_a_track_only_where_its_motion_predicts() -> None:
    track = [_seg(0, 0, 100), _seg(1, 108, 208)]
    # 第 2 帧没检出；第 3 帧的一段离第 1 帧太远，首尾相接判断不成立，但正好在匀速外推的位置上
    late = _seg(3, 330, 400)
    # 同一直线上、时间相近，但位置与运动对不上：恰好共线的流星
    coincident = _seg(3, -200, -120)
    far_in_time = _seg(9, 960, 1060)
    ids = associate([*track, late, coincident, far_in_time])
    assert ids[0] is not None
    assert ids[0] == ids[1] == ids[2]
    assert ids[3] is None
    assert ids[4] is None


def test_lines_inside_broad_bright_residual_are_not_meteors() -> None:
    """移动的云边、起伏的光害：阈值化后可能留下一条细长的「线」，但线外同样亮（halo）。"""
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 0.004, (200, 300)).astype(np.float32)
    line = _line_image([(40.0, 60.0, 260.0, 120.0)])
    yy, xx = np.mgrid[0:200, 0:300].astype(np.float32)
    # 一片沿对角方向拉长的亮斑（云边），中间带一条较亮的脊
    u = ((xx - 150) * 0.96 + (yy - 100) * 0.27) / 110.0
    v = (-(xx - 150) * 0.27 + (yy - 100) * 0.96) / 18.0
    cloud = 0.06 * np.exp(-(u**2) - v**2) + 0.05 * np.exp(-(u**2) - (v * 6) ** 2)
    found_line = find_streaks(line, 0)
    found_cloud = find_streaks((cloud + noise).astype(np.float32), 0)
    assert found_line
    assert max(s.halo for s in found_line) < 0.2
    kinds_line = {c.kind for c in classify(found_line, [None] * len(found_line), image_width=300)}
    assert "other" not in kinds_line  # 亮度均匀的细线：卫星；不受 halo 影响
    assert found_cloud  # 云边的脊被检出为线
    assert min(s.halo for s in found_cloud) > 0.35
    kinds_cloud = {
        c.kind for c in classify(found_cloud, [None] * len(found_cloud), image_width=300)
    }
    assert kinds_cloud == {"other"}
