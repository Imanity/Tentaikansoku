from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.stars.detect import STAR_DTYPE, detect_stars, to_full_resolution
from tentaikansoku.testing.synthetic import RenderOptions, random_starfield, render_frame

W, H = 640, 480
SIGMA = 1.5


def _field(n: int = 300, seed: int = 3):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    field = random_starfield(W, H, n, rng=rng, flux_min=2.0, flux_max=40.0, cover_rotation=False)
    image = render_frame(
        field, W, H, options=RenderOptions(psf_sigma=SIGMA, read_noise=0.003), rng=rng
    )
    return field, image


def _match(xs, ys, tx, ty, radius=1.0, isolation=6.0):  # type: ignore[no-untyped-def]
    """每个检测找最近的真值，返回与**孤立**真值星（``isolation`` 像素内无其他星）的距离。

    相距一两个像素的双星在物理上不可分辨，其质心本就落在两星之间，不计入精度统计。
    """
    td2 = (tx[:, None] - tx[None, :]) ** 2 + (ty[:, None] - ty[None, :]) ** 2
    np.fill_diagonal(td2, np.inf)
    isolated = np.sqrt(td2.min(axis=1)) > isolation
    d2 = (xs[:, None] - tx[None, :]) ** 2 + (ys[:, None] - ty[None, :]) ** 2
    nearest, which = np.sqrt(d2.min(axis=1)), d2.argmin(axis=1)
    return nearest[(nearest < radius) & isolated[which]]


def test_detects_synthetic_stars_with_subpixel_accuracy() -> None:
    field, image = _field()
    det = detect_stars(image, threshold_sigma=5.0, min_area=3)
    assert det.stars.dtype == STAR_DTYPE
    assert np.all(np.diff(det.stars["flux"]) <= 0)  # 按亮度降序
    bright = det.stars[:50]
    dist = _match(bright["x"], bright["y"], field.x, field.y)
    assert dist.size >= 40
    assert float(np.sqrt(np.mean(dist**2))) < 0.1  # 孤立亮星质心误差 RMS < 0.1 px

    expected_fwhm = 2.3548 * SIGMA
    assert abs(float(np.median(bright["fwhm"])) - expected_fwhm) / expected_fwhm < 0.15
    assert float(np.median(bright["ecc"])) < 0.35
    assert det.background == pytest.approx(0.05 + 0.03 * 0.5, abs=0.01)


def test_binned_detection_maps_back_to_full_resolution() -> None:
    field, image = _field(seed=5)
    binned = image.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    det = detect_stars(binned.astype(np.float32), threshold_sigma=5.0, min_area=3)
    full = to_full_resolution(det.stars[:50], 2)
    dist = _match(full["x"], full["y"], field.x, field.y)
    assert dist.size >= 40
    assert float(np.sqrt(np.mean(dist**2))) < 0.2


def test_blur_increases_fwhm() -> None:
    import cv2

    _, image = _field(seed=7)
    blurred = cv2.GaussianBlur(image, (0, 0), 2.0)
    sharp = detect_stars(image, min_area=3).stars[:50]["fwhm"]
    soft = detect_stars(blurred, min_area=3).stars[:50]["fwhm"]
    assert np.median(soft) > 1.5 * np.median(sharp)


def test_rejects_non_2d_input() -> None:
    with pytest.raises(InvalidInputError):
        detect_stars(np.zeros((4, 4, 3), np.float32))
