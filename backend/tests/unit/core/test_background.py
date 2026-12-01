"""背景梯度模型（core.background）：网格取样、剔除亮结构、多项式 / RBF 拟合。"""

from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.background import (
    block_mean,
    exclusion_mask,
    fit_background,
    grid_samples,
    normalized_grid,
)
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.segment import Stroke

H, W = 420, 640


def _sky(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """二阶多项式的光污染梯度（偏橙）+ 星团状亮斑 + 星点 + 噪声；下方 1/5 是地景。"""
    rng = np.random.default_rng(seed)
    x, y = normalized_grid(H, W)
    tint = np.array([1.0, 0.8, 0.55])
    gradient = 0.03 * (y + 0.7) + 0.02 * x**2 + 0.01 * x
    background = (0.04 + gradient[..., None] * tint).astype(np.float32)
    image = background.copy()
    for cx, cy in ((150, 120), (420, 90), (500, 200)):  # 星团 / 亮星云：约 40 像素的亮斑
        d2 = (np.arange(W)[None, :] - cx) ** 2 + (np.arange(H)[:, None] - cy) ** 2
        image += (0.05 * np.exp(-d2 / (2 * 18.0**2)))[..., None]
    for _ in range(1500):
        sx, sy = rng.integers(1, W - 1), rng.integers(1, H - 1)
        image[sy - 1 : sy + 2, sx - 1 : sx + 2] += rng.uniform(0.01, 0.2)
    image += rng.normal(0.0, 0.003, image.shape).astype(np.float32)
    sky = np.ones((H, W), bool)
    sky[int(H * 0.8) :] = False
    return image.astype(np.float32), background, sky


def test_polynomial_background_ignores_bright_structures() -> None:
    image, background, sky = _sky()
    samples = grid_samples(image, sky, cells=32)
    model = fit_background(samples, method="polynomial", order=2)
    assert (~model.used).sum() >= 5  # 星团所在的格被剔除
    x, y = normalized_grid(H, W)
    error = (model.evaluate(x, y) - background)[sky]
    amplitude = float(np.ptp(background[sky].mean(axis=1)))
    assert np.sqrt((error**2).mean()) < 0.05 * amplitude


def test_horizon_cells_are_kept_even_when_bright() -> None:
    image, _, sky = _sky()
    # 地平线上方的光害穹顶：亮，但属于背景
    x, y = normalized_grid(H, W)
    dome = 0.04 * np.exp(-((x - 0.1) ** 2 + (y - 0.45) ** 2) / 0.05)
    image = (image + dome[..., None]).astype(np.float32)
    samples = grid_samples(image, sky, cells=32)
    assert samples.horizon.sum() == samples.cell[1]  # 每列最下面的天空格
    model = fit_background(samples, method="polynomial", order=2)
    assert model.used[samples.horizon].all()


def test_rbf_follows_a_local_light_dome_better_than_a_plane() -> None:
    _, background, sky = _sky()
    x, y = normalized_grid(H, W)
    dome = 0.03 * np.exp(-((x - 0.3) ** 2 + (y - 0.4) ** 2) / 0.08)
    truth = (background + dome[..., None]).astype(np.float32)
    samples = grid_samples(truth, sky, cells=32)
    errors = {}
    for name, kwargs in {
        "plane": {"method": "polynomial", "order": 1},
        "rbf": {"method": "rbf", "smoothness": 0.3},
    }.items():
        model = fit_background(samples, clip_sigma=5.0, **kwargs)  # type: ignore[arg-type]
        errors[name] = float(np.abs(model.evaluate(x, y) - truth)[sky].mean())
    assert errors["rbf"] < 0.5 * errors["plane"]


def test_block_mean_and_input_checks() -> None:
    data = np.arange(6 * 8, dtype=np.float32).reshape(6, 8)
    small = block_mean(data, 2, rows_per_chunk=1)
    assert small.shape == (3, 4)
    assert small[0, 0] == pytest.approx((0 + 1 + 8 + 9) / 4)
    assert block_mean(data, 1).shape == (6, 8)
    with pytest.raises(InvalidInputError):
        grid_samples(np.zeros((3, 3, 3), np.float32), np.ones((3, 3), bool), cells=32)
    tiny = grid_samples(np.zeros((40, 40, 3), np.float32), np.zeros((40, 40), bool), cells=8)
    with pytest.raises(InvalidInputError):
        fit_background(tiny)


def test_excluded_region_is_not_sampled_and_not_a_horizon() -> None:
    image, _, sky = _sky()
    plain = grid_samples(image, sky, cells=32)
    strokes = [
        Stroke(label="exclude", radius=0.08, points=((0.3, 0.3), (0.6, 0.3))),
        Stroke(label="erase", radius=0.05, points=((0.6, 0.3),)),  # 擦掉右端一块
    ]
    excluded = exclusion_mask(strokes, W, H)
    assert excluded[int(0.3 * H), int(0.4 * W)]
    assert not excluded[int(0.3 * H), int(0.6 * W)]
    assert not excluded[int(0.7 * H), int(0.4 * W)]
    samples = grid_samples(image, sky, cells=32, exclude=excluded)
    assert samples.values.shape[0] < plain.values.shape[0] - 20
    _, _, ch, cw = samples.cell
    centres = excluded[
        ((samples.rows + 0.5) * ch).astype(int), ((samples.cols + 0.5) * cw).astype(int)
    ]
    assert not centres.any()  # 中心落在排除区域里的格都没有取样
    # 排除区域上方的格不会被当作「紧挨地平线」
    assert samples.horizon.sum() == plain.horizon.sum()
    with pytest.raises(InvalidInputError):
        grid_samples(image, sky, exclude=excluded[:-1])
