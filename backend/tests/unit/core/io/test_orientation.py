from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.io.orientation import (
    apply_flip,
    exif_orientation_to_flip,
    flip_points,
    flipped_size,
)

IMAGE = np.arange(4 * 6).reshape(4, 6)


@pytest.mark.parametrize(
    ("flip", "expected"),
    [
        (0, IMAGE),
        (3, np.rot90(IMAGE, 2)),
        (5, np.rot90(IMAGE, 1)),  # 逆时针 90°
        (6, np.rot90(IMAGE, -1)),  # 顺时针 90°
    ],
)
def test_apply_flip_matches_rotations(flip: int, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(apply_flip(IMAGE, flip), expected)


def test_apply_flip_keeps_channels() -> None:
    rgb = np.stack([IMAGE, IMAGE + 100, IMAGE + 200], axis=2)
    out = apply_flip(rgb, 6)
    assert out.shape == (6, 4, 3)
    np.testing.assert_array_equal(out[..., 1], np.rot90(IMAGE, -1) + 100)


@pytest.mark.parametrize("flip", range(8))
def test_flip_points_agrees_with_apply_flip(flip: int) -> None:
    h, w = IMAGE.shape
    ys, xs = np.mgrid[0:h, 0:w]
    fx, fy = flip_points(xs.ravel(), ys.ravel(), w, h, flip)
    flipped = apply_flip(IMAGE, flip)
    assert flipped.shape[::-1] == flipped_size(w, h, flip)
    np.testing.assert_array_equal(
        flipped[fy.astype(int), fx.astype(int)], IMAGE[ys.ravel(), xs.ravel()]
    )


@pytest.mark.parametrize(
    ("orientation", "flip"), [(1, 0), (3, 3), (6, 6), (8, 5), (None, 0), (42, 0)]
)
def test_exif_orientation_to_flip(orientation: int | None, flip: int) -> None:
    assert exif_orientation_to_flip(orientation) == flip
