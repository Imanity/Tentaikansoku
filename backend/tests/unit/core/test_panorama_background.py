"""二维背景的共同天区真值、空间留出与暗部约束。"""

import numpy as np

from tentaikansoku.core.panorama_background import (
    BackgroundSupport,
    SpatialOverlap,
    evaluate_background,
    fit_spatial_background,
)


def _scene(*, narrow: bool = False) -> tuple:
    rng = np.random.default_rng(72)
    coefficients = rng.normal(0, 0.002, (4, 6, 3)).astype(np.float32)
    coefficients[1] = 0
    edges = []
    for source, target in [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]:
        world = rng.uniform(-0.7, 0.7, (600, 2)).astype(np.float32)
        if narrow:
            world[:, 0] *= 0.1
        source_xy = world + np.array([source * 0.05, -source * 0.03], np.float32)
        target_xy = world + np.array([target * 0.05, -target * 0.03], np.float32)
        # 同一位置包含相同弥漫银河 / 星云，不应被拟合为来源背景。
        shared_sky = 0.05 + np.sin(world[:, :1] * 12) * 0.01
        left = shared_sky - evaluate_background(coefficients[source], source_xy)
        right = shared_sky - evaluate_background(coefficients[target], target_xy)
        difference = (right - left + rng.normal(0, 1e-5, left.shape)).astype(np.float32)
        difference[::29] += 0.04  # 少量局部云 / 星点错配。
        blocks = np.floor((world + 1) * 4).astype(int)
        held_out = (blocks[:, 0] + 2 * blocks[:, 1]) % 5 == 0
        edges.append(SpatialOverlap(source, target, source_xy, target_xy, difference, held_out))
    xx, yy = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 17))
    xy = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    support = [BackgroundSupport(xy, np.full((len(xy), 3), -0.04, np.float32)) for _ in range(4)]
    return coefficients, edges, support


def test_recovers_background_field_without_fitting_shared_milky_way() -> None:
    truth, edges, support = _scene()
    fit = fit_spatial_background(
        4, edges, support, anchor=1, baseline=np.zeros((4, 3), np.float32), check=lambda: None
    )
    assert fit.accepted
    assert fit.after < fit.baseline * 0.05
    assert not fit.coefficients[1].any()
    for i in range(4):
        error = evaluate_background(fit.coefficients[i] - truth[i], support[i].xy)
        assert np.quantile(np.abs(error), 0.95) < 0.0001
    # 在33MP像素尺度，平滑加性场对相邻星点 / 背景的影响远小于星点通量。
    points = np.array([[0.1, -0.1], [0.1 + 2 / 7008, -0.1]], np.float32)
    correction = evaluate_background(fit.coefficients[0], points)
    assert np.max(np.abs(correction[1] - correction[0])) < 1e-5


def test_rejects_unconstrained_narrow_overlap() -> None:
    _, edges, support = _scene(narrow=True)
    fit = fit_spatial_background(
        4, edges, support, anchor=1, baseline=np.zeros((4, 3), np.float32), check=lambda: None
    )
    assert not fit.accepted
    assert not fit.coefficients.any()


def test_spatial_holdout_rejects_training_only_cloud_pattern() -> None:
    _, edges, support = _scene()
    contaminated = []
    for edge in edges:
        data = edge.differences.copy()
        data[edge.validation] *= -1
        contaminated.append(
            SpatialOverlap(
                edge.source, edge.target, edge.source_xy, edge.target_xy, data, edge.validation
            )
        )
    fit = fit_spatial_background(
        4,
        contaminated,
        support,
        anchor=1,
        baseline=np.zeros((4, 3), np.float32),
        check=lambda: None,
    )
    assert not fit.accepted
    assert not fit.coefficients.any()


def test_limits_negative_field_on_entire_source_sky() -> None:
    _, edges, support = _scene()
    floors = [BackgroundSupport(s.xy, np.full_like(s.lower, -0.001)) for s in support]
    fit = fit_spatial_background(
        4, edges, floors, anchor=1, baseline=np.zeros((4, 3), np.float32), check=lambda: None
    )
    assert fit.limited_frames > 0
    for i, item in enumerate(floors):
        assert evaluate_background(fit.coefficients[i], item.xy).min() >= -0.001001


def test_rejects_a_worse_overlap_even_if_global_median_improves() -> None:
    _, edges, support = _scene()
    first = edges[0]
    data = first.differences.copy()
    data[first.validation] = 0
    edges[0] = SpatialOverlap(
        first.source, first.target, first.source_xy, first.target_xy, data, first.validation
    )
    fit = fit_spatial_background(
        4,
        edges,
        support,
        anchor=1,
        baseline=np.zeros((4, 3), np.float32),
        check=lambda: None,
    )
    assert fit.after < fit.baseline
    assert fit.worsened_pairs > 0
    assert not fit.accepted
    assert not fit.coefficients.any()


def test_refits_the_field_with_global_shadow_limits_in_the_model() -> None:
    truth, edges, support = _scene()
    lower = np.full((4, 3), -0.0015, np.float32)
    bounded = [
        SpatialOverlap(
            e.source,
            e.target,
            e.source_xy,
            e.target_xy,
            evaluate_background(truth[e.source], e.source_xy, lower[e.source])
            - evaluate_background(truth[e.target], e.target_xy, lower[e.target]),
            e.validation,
        )
        for e in edges
    ]
    fit = fit_spatial_background(
        4,
        bounded,
        support,
        anchor=1,
        baseline=np.zeros((4, 3), np.float32),
        lower_bounds=lower,
        check=lambda: None,
    )
    assert fit.accepted
    for i, item in enumerate(support):
        actual = evaluate_background(fit.coefficients[i], item.xy, lower[i])
        expected = evaluate_background(truth[i], item.xy, lower[i])
        assert actual.min() >= -0.001501
        assert np.quantile(np.abs(actual - expected), 0.95) < 0.0002


def test_constant_is_retained_if_spatial_model_adds_no_validation_benefit() -> None:
    _, edges, support = _scene()
    offsets = np.array(
        [[0.001, 0, 0.002], [0, 0, 0], [-0.003, 0.002, 0], [0, 0.001, 0]], np.float32
    )
    constant = [
        SpatialOverlap(
            e.source,
            e.target,
            e.source_xy,
            e.target_xy,
            np.tile(offsets[e.source] - offsets[e.target], (len(e.differences), 1)),
            e.validation,
        )
        for e in edges
    ]
    fit = fit_spatial_background(
        4, constant, support, anchor=1, baseline=offsets, check=lambda: None
    )
    assert not fit.accepted
    assert not fit.coefficients.any()
