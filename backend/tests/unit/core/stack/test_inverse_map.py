"""坐标插值执行优化：与旧式四角求值逐值一致，且保留条带 / ROI 边界。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from tentaikansoku.core.align.residual import ResidualGrid
from tentaikansoku.core.align.transform import HomographyTransform, ResidualTransform, Transform
from tentaikansoku.core.stack.warp import InverseMap, warp_strips


def _legacy_rows(
    transform: Transform, width: int, height: int, step: int
) -> Callable[..., tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]:
    """优化前四角双线性公式的独立参考；不使用优化实现的私有网格。"""
    xx, yy = np.meshgrid(np.arange(0, width + step, step), np.arange(0, height + step, step))
    mx, my = transform.from_reference(xx.ravel(), yy.ravel())
    maps = [np.asarray(m).reshape(xx.shape) for m in (mx, my)]

    def rows(
        _self: InverseMap, y0: int, y1: int, x0: int = 0, x1: int | None = None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        tx = np.arange(x0, width if x1 is None else x1, dtype=np.float64) / step
        ty = np.arange(y0, y1, dtype=np.float64) / step
        i = np.minimum(tx.astype(np.intp), maps[0].shape[1] - 2)
        j = np.minimum(ty.astype(np.intp), maps[0].shape[0] - 2)
        wx, wy = (tx - i)[None, :], (ty - j)[:, None]

        def interpolate(m: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
            a, b = m[j][:, i], m[j][:, i + 1]
            c, d = m[j + 1][:, i], m[j + 1][:, i + 1]
            top, bottom = a + (b - a) * wx, c + (d - c) * wx
            return np.asarray(top + (bottom - top) * wy, dtype=np.float32)

        return interpolate(maps[0]), interpolate(maps[1])

    return rows


def _transform() -> Transform:
    base = HomographyTransform(
        np.array([[0.996, 0.015, 2.3], [-0.012, 1.002, -1.7], [2e-5, -3e-5, 1.0]])
    )
    x, y = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 4))
    offsets = np.stack((0.7 * np.sin(x * 3) * y, 0.5 * np.cos(y * 4) * x), axis=2)
    return ResidualTransform(base, ResidualGrid(301, 211, offsets))


@pytest.mark.parametrize("step", [7, 16, 31])
def test_inverse_map_preserves_float32_coordinates_for_strips_and_rois(step: int) -> None:
    transform = _transform()
    inverse = InverseMap(transform, 301, 211, step)
    reference = _legacy_rows(transform, 301, 211, step)
    for region in [(0, 211), (1, 18, 3, 299), (209, 211, 300, 301), (15, 16), (17, 17)]:
        actual = inverse.rows(*region)
        expected = reference(inverse, *region)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b, strict=True)


@pytest.mark.parametrize("interpolation", ["linear", "cubic", "lanczos4"])
def test_warp_retains_pixels_mask_and_non_aligned_strips(
    interpolation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(5)
    image = rng.integers(0, 65536, (211, 301, 3), dtype=np.uint16)
    mask = np.ones((53, 76), dtype=np.float32)
    mask[40:] = 0
    transform = _transform()
    options = {"interpolation": interpolation, "source_mask": mask, "mask_offset": (1.7, -0.9)}
    with monkeypatch.context() as patch:
        patch.setattr(InverseMap, "rows", _legacy_rows(transform, 301, 211, 16))
        expected = np.concatenate(
            [block for _, _, block in warp_strips(image, transform, 301, 211, strip=19, **options)]
        )
    for strip in (1, 19, 64, 256):
        actual = np.concatenate(
            [
                block
                for _, _, block in warp_strips(image, transform, 301, 211, strip=strip, **options)
            ]
        )
        np.testing.assert_array_equal(actual, expected, strict=True)
    assert (expected[-20:] == 0).all()
