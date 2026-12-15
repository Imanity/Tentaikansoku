"""天球重叠区的独立RGB偏移真值及星点相对通量保护。"""

import numpy as np

from tentaikansoku.core.panorama_photometry import BackgroundOverlap, fit_background_offsets


def test_overlapping_chain_corrects_color_without_erasing_sky_structure() -> None:
    rng = np.random.default_rng(91)
    offsets = np.array(
        [
            [0.012, 0.006, 0.002],
            [0.004, 0.001, -0.002],
            [0, 0, 0],
            [-0.003, 0.002, 0.007],
            [0.005, 0.008, 0.011],
        ],
        np.float32,
    )
    edges = []
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 3), (2, 4)]:
        # 同一天区包含弥漫银河与星点；差分中消去共同真实结构。
        sky = rng.uniform(0.01, 0.08, (200, 3))
        left = sky + offsets[i] + rng.normal(0, 0.0001, sky.shape)
        right = sky + offsets[j] + rng.normal(0, 0.0001, sky.shape)
        difference = (right - left).astype(np.float32)
        difference[::11] += 0.06  # 少量云 / 星点错配，不能拉偏整体颜色。
        edges.append(BackgroundOverlap(i, j, difference))
    fit = fit_background_offsets(5, edges, anchor=2, check=lambda: None)
    assert fit.accepted
    assert fit.validation_after < fit.validation_before * 0.05
    assert np.max(np.abs(fit.offsets + offsets)) < 0.0001
    assert np.linalg.norm(fit.offsets[2]) == 0
    star, background = np.array([0.4, 0.3, 0.2]), np.array([0.02, 0.03, 0.04])
    before = star - background
    after = star + fit.offsets[0] - (background + fit.offsets[0])
    assert np.max(np.abs(after - before)) < 1e-7


def test_photometry_rejects_excessive_changes_and_keeps_unconnected_sources() -> None:
    normal = np.full((80, 3), 0.01, np.float32)
    fit = fit_background_offsets(3, [BackgroundOverlap(0, 1, normal)], anchor=0, check=lambda: None)
    assert fit.accepted
    assert np.max(np.abs(fit.offsets[2])) == 0
    assert fit.connected == (0, 1)
    extreme = fit_background_offsets(
        2, [BackgroundOverlap(0, 1, normal * 20)], anchor=0, check=lambda: None
    )
    assert not extreme.accepted
    assert not extreme.offsets.any()


def test_no_photometric_change_does_not_create_a_correction() -> None:
    rng = np.random.default_rng(9)
    difference = rng.normal(0, 1e-5, (200, 3)).astype(np.float32)
    fit = fit_background_offsets(
        2, [BackgroundOverlap(0, 1, difference)], anchor=0, check=lambda: None
    )
    assert not fit.accepted
    assert not fit.offsets.any()


def test_negative_correction_respects_source_shadow_floor() -> None:
    edge = BackgroundOverlap(0, 1, np.full((100, 3), 0.02, np.float32))
    lower = np.array([[0, 0, 0], [-0.005, -0.004, -0.006]], np.float32)
    fit = fit_background_offsets(2, [edge], anchor=0, check=lambda: None, lower_bounds=lower)
    assert fit.accepted
    assert (fit.offsets >= lower).all()
    assert fit.limited_frames == 1
    assert fit.validation_after < fit.validation_before
