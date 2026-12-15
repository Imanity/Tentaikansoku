"""天空全景的独立几何真值、跨接缝投影与流式透明导出。"""

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.pole import SIDEREAL_RATE
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.io.rgba import write_rgba16
from tentaikansoku.core.panorama import fit_sky_sequence, sample_region, sky_bounds, view_rays


def test_sample_vector_keeps_input_shape() -> None:
    data = np.arange(200, dtype=np.float32).reshape(10, 20)
    x, y = np.array([2, 3], np.float32), np.array([1, 4], np.float32)
    sampled = sample_region(data, x, y)
    assert sampled.shape == (2,)
    assert sampled.tolist() == [22, 83]


def test_transparent_edge_preserves_valid_sky_brightness() -> None:
    sky = np.full((8, 8, 3), 0.03, np.float32)
    count = np.full((8, 8), 3, np.uint16)
    sky[:, :4] = 0
    count[:, :4] = 0
    x, y = np.array([3.25, 3.5, 3.75], np.float32), np.full(3, 4, np.float32)
    opacity = sample_region(count, x, y, binary=True)
    color = sample_region(sky, x, y) / opacity[:, None]
    assert np.max(np.abs(color - 0.03)) < 1e-6
    assert (opacity > 0).all()
    assert (opacity < 1).all()


def test_long_sequence_matches_without_common_reference_sky() -> None:
    rng = np.random.default_rng(41)
    camera = CameraModel.from_focal_35mm(640, 426, 50, k1=-0.02, k2=0.003)
    world = rng.normal(size=(40000, 3))
    world /= np.linalg.norm(world, axis=1, keepdims=True)
    axis = np.array([0.1, 0.95, 0.3])
    axis = axis / np.linalg.norm(axis) * SIDEREAL_RATE
    times = np.arange(25) * 1200.0
    truth = [Rotation.from_rotvec(axis * (t - times[12])).as_matrix() for t in times]
    catalogs = []
    identities = []
    for matrix in truth:
        x, y = camera.ray_to_pixel(world @ matrix)
        visible = np.isfinite(x) & (x > 4) & (x < 635) & (y > 4) & (y < 421)
        identities.append(set(np.flatnonzero(visible).tolist()))
        xy = np.column_stack([x[visible], y[visible]])[:1000]
        catalogs.append(xy + rng.normal(0, 0.015, xy.shape))
    assert not identities[0] & identities[-1]
    assert not identities[0] & identities[12]
    assert not identities[-1] & identities[12]
    fit = fit_sky_sequence(
        camera.with_intrinsics(camera.focal_px * 1.02, 0, 0),
        catalogs,
        times,
        12,
        check=lambda: None,
        progress=lambda _i, _n: None,
    )
    assert len(fit.connected) == 25
    assert fit.rms_px < 0.3
    angular = [
        np.linalg.norm(Rotation.from_matrix(a @ b.T).as_rotvec())
        for a, b in zip(fit.rotations, truth, strict=True)
    ]
    assert max(angular) * camera.focal_px < 0.3
    assert abs(np.linalg.norm(fit.axis_rate) / SIDEREAL_RATE - 1) < 0.001


def test_spherical_extent_wrap_and_view_projection() -> None:
    lon = np.deg2rad([175, 179, -179, -175])
    rays = np.column_stack([np.sin(lon), np.zeros(4), np.cos(lon)])
    extent = sky_bounds(rays)
    assert math.degrees(extent.longitude_span) < 12
    x, y = extent.pixels(rays, 1000, 500)
    recovered = extent.rays(x, y, 1000, 500)
    assert np.max(np.linalg.norm(recovered - rays, axis=1)) < 1e-6
    for projection in ("rectilinear", "cylindrical", "equirectangular"):
        center = view_rays(
            np.array([319.5]), np.array([212.5]), 640, 426, projection, math.radians(100)
        )
        assert np.linalg.norm(center[0] - [0, 0, 1]) < 1e-10
    with pytest.raises(InvalidInputError):
        view_rays(np.array([0]), np.array([0]), 640, 426, "rectilinear", math.pi)


@pytest.mark.parametrize("suffix", [".png", ".tif"])
def test_streaming_rgba_export_roundtrip(tmp_path: Path, suffix: str) -> None:
    rng = np.random.default_rng(4)
    image = rng.random((137, 193, 3), dtype=np.float32)
    alpha = np.ones((137, 193), np.float32)
    alpha[:, :20] = 0
    alpha[:, 20:40] = 0.5
    path = tmp_path / ("result" + suffix)
    write_rgba16(path, image, alpha, check=lambda: None, progress=lambda _i, _n: None)
    read = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert read is not None
    assert read.shape == (137, 193, 4)
    assert read.dtype == np.uint16
    assert np.max(np.abs(read[..., :3][..., ::-1].astype(float) / 65535 - image)) < 1 / 65535
    assert np.max(np.abs(read[..., 3].astype(float) / 65535 - alpha)) < 1 / 65535
