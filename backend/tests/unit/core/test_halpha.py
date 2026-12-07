"""Hα 科学坐标与合成数据精度；不依赖网络或真实巡天。"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.halpha import (
    fit_sky,
    fuse_halpha,
    galactic_pixels,
    radec_vectors,
    sample_car,
    star_transmission,
)


def test_wide_field_camera_fit_on_independent_stars() -> None:
    rng = np.random.default_rng(7)
    truth = CameraModel.from_focal_35mm(7008, 4672, 14, k1=-0.012, k2=0.0001)
    truth = replace(truth, cx=truth.cx + 5, cy=truth.cy - 3)
    rotation = Rotation.from_euler("xyz", [0.4, -0.7, 1.2]).as_matrix()
    xy = rng.uniform([120, 120], [6800, 4400], (240, 2))
    sky = truth.pixel_to_ray(xy[:, 0], xy[:, 1]) @ rotation
    measured = xy + rng.normal(0, 0.08, xy.shape)
    measured[:3] += 15  # 鲁棒拟合不可被少量混叠星拖走。
    fit = fit_sky(measured[:180], sky[:180], CameraModel.from_focal_35mm(7008, 4672, 14.2))
    x, y = fit.camera.ray_to_pixel(sky[180:] @ fit.rotation.T)
    rms = np.sqrt(np.mean(np.sum((np.column_stack((x, y)) - xy[180:]) ** 2, axis=1)))
    assert rms < 0.15
    assert abs(fit.camera.focal_px - truth.focal_px) < 0.2


def test_equatorial_to_galactic_known_center_and_optional_astropy() -> None:
    # Galactic center J2000, numerical check independent of the fitted camera.
    center = radec_vectors(np.array([[266.4049948, -28.936174]]))
    c = CameraModel.from_focal_35mm(100, 80, 14)
    # right-handed camera basis with boresight toward Galactic center.
    right = np.cross([0, 0, 1], center[0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(center[0], right), center[0]])
    result = galactic_pixels(c, rotation, np.array([[c.cx, c.cy]]))
    assert np.max(np.abs(result)) < 1e-4
    coord = pytest.importorskip("astropy.coordinates")
    units = pytest.importorskip("astropy.units")
    xy = np.array([[0, 0], [99, 0], [0, 79], [99, 79], [49.5, 39.5]])
    rays = c.pixel_to_ray(xy[:, 0], xy[:, 1]) @ rotation
    ra = np.rad2deg(np.arctan2(rays[:, 1], rays[:, 0]))
    dec = np.rad2deg(np.arcsin(rays[:, 2]))
    expected = coord.SkyCoord(ra=ra * units.deg, dec=dec * units.deg, frame="icrs").galactic
    got = galactic_pixels(c, rotation, xy)
    delta = (got[:, 0] - expected.l.deg + 180) % 360 - 180
    assert np.max(np.abs(delta)) < 2e-5
    assert np.max(np.abs(got[:, 1] - expected.b.deg)) < 2e-5


def test_car_longitude_wrap_invalid_flags_and_nonfinite() -> None:
    values = np.tile(np.arange(8, dtype=np.float32), (4, 1))
    errors = np.ones_like(values)
    flags = np.full(values.shape, 2, np.uint8)
    pixels = np.array([[7.5, 1], [-0.5, 1], [0, -1], [np.nan, 0], [3, 3]])
    v, e, valid = sample_car(values, errors, flags, pixels)
    np.testing.assert_allclose(v[:2], [3.5, 3.5])
    assert valid.tolist() == [1, 1, 0, 0, 1]
    assert np.isfinite(v).all()
    assert np.isfinite(e).all()
    flags[1, 0] |= 32
    assert sample_car(values, errors, flags, pixels)[2][0] == 0
    flags[1, 0] = 0
    assert sample_car(values, errors, flags, pixels)[2][0] == 0


def test_fusion_zero_ground_invalid_and_star_colors() -> None:
    y, x = np.mgrid[:128, :160].astype(np.float32)
    star = 0.2 * np.exp(-((x - 60) ** 2 + (y - 35) ** 2) / 4)
    image = np.full((128, 160, 3), 0.01, np.float32)
    image += star[..., None] * np.array([1, 0.7, 0.5], np.float32)
    weight = star_transmission(image, threshold=0.005)
    weight[100:] = 0
    signal = np.ones(weight.shape, np.float32)
    signal[110:] = np.nan
    fused = fuse_halpha(image, signal, weight, strength=0.6, scale=0.01)
    np.testing.assert_array_equal(fuse_halpha(image, signal, weight, strength=0, scale=0.01), image)
    np.testing.assert_array_equal(fused[100:], image[100:])
    np.testing.assert_array_equal(fused[35, 60], image[35, 60])
    assert fused[60, 60, 0] > image[60, 60, 0]
    assert np.isfinite(fused).all()
    with pytest.raises(InvalidInputError):
        fuse_halpha(image, signal, weight, strength=1.1, scale=0.01)


def test_star_protection_strips_with_halo_match_full() -> None:
    rng = np.random.default_rng(8)
    image = rng.uniform(0.005, 0.03, (210, 120, 3)).astype(np.float32)
    image[97:101, 60] = 0.8
    whole = star_transmission(image, threshold=0.015)
    pieces = []
    for start in range(0, 210, 50):
        end = min(start + 50, 210)
        lo, hi = max(0, start - 32), min(210, end + 32)
        pieces.append(star_transmission(image[lo:hi], threshold=0.015)[start - lo : end - lo])
    np.testing.assert_array_equal(np.concatenate(pieces), whole)
