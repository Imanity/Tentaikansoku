"""地景平移微对齐：互相关的亚像素精度、方向约定、平移后边缘的无效标记；代理图坐标换算。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from tentaikansoku.core.align.transform import HomographyTransform, ScaledTransform
from tentaikansoku.core.align.translation import estimate_translation, highpass, shift_image
from tentaikansoku.core.errors import InvalidInputError


def _texture(h: int = 240, w: int = 400, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = cv2.GaussianBlur(rng.random((h, w)), (0, 0), 3.0)
    fine = cv2.GaussianBlur(rng.random((h, w)), (0, 0), 1.0)
    return (0.02 + 0.05 * coarse + 0.02 * fine).astype(np.float32)


def _shifted(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """景物向右下移动 (dx, dy)：输出 (x, y) 取自输入 (x - dx, y - dy)。"""
    m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    out = cv2.warpAffine(
        image, m, image.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
    )
    return np.asarray(out, dtype=np.float32)


@pytest.mark.parametrize(("dx", "dy"), [(1.5, -0.75), (-3.2, 2.4), (0.3, 0.0)])
def test_subpixel_translation(dx: float, dy: float) -> None:
    ref = _texture()
    rng = np.random.default_rng(1)
    frame = _shifted(ref, dx, dy) + rng.normal(0, 0.002, ref.shape).astype(np.float32)
    t = estimate_translation(highpass(ref), highpass(frame))
    assert t.dx == pytest.approx(dx, abs=0.06)
    assert t.dy == pytest.approx(dy, abs=0.06)
    assert t.response > 0.5


def test_featureless_ground_has_weak_response() -> None:
    rng = np.random.default_rng(2)
    flat = [
        np.full((200, 300), 0.02, np.float32) + rng.normal(0, 0.002, (200, 300)).astype(np.float32)
        for _ in range(2)
    ]
    t = estimate_translation(highpass(flat[0]), highpass(flat[1]))
    assert t.response < 0.1
    tiny = estimate_translation(np.zeros((8, 8), np.float32), np.zeros((8, 8), np.float32))
    assert (tiny.dx, tiny.dy, tiny.response) == (0.0, 0.0, 0.0)


def test_shift_image_aligns_and_marks_new_edges_invalid() -> None:
    ref = (_texture() * 60000).astype(np.uint16)
    moved = np.asarray(_shifted(ref.astype(np.float32), 2.0, -1.0), dtype=np.uint16)
    back = shift_image(np.maximum(moved, 1), 2.0, -1.0)
    inner = (slice(4, -4), slice(4, -4))
    error = np.abs(back[inner].astype(np.float32) - ref[inner].astype(np.float32))
    assert float(np.median(error)) < 0.01 * float(ref.mean())
    assert (back[:, -2:] == 0).all()  # 右边两列在原帧之外
    assert (back[:1] == 0).all()  # 顶上一行
    assert (back[2:-2, 1:-3] > 0).all()
    color = shift_image(np.ones((10, 12, 3), np.uint16), -1.5, 0.0)
    assert (color[:, :2] == 0).all()
    assert (color[:, 2:] == 1).all()


def test_input_checks() -> None:
    with pytest.raises(InvalidInputError):
        estimate_translation(np.zeros((40, 40), np.float32), np.zeros((40, 41), np.float32))
    with pytest.raises(InvalidInputError):
        highpass(np.zeros((4, 4, 3), np.float32))


def test_scaled_transform_maps_proxy_coordinates() -> None:
    shift = HomographyTransform(np.array([[1.0, 0, 10.0], [0, 1.0, 4.0], [0, 0, 1.0]]))
    half = ScaledTransform(shift, 0.5)  # 全分辨率平移 (10, 4) = 半尺寸平移 (5, 2)
    x, y = half.to_reference(np.array([3.0]), np.array([7.0]))
    assert (float(x[0]), float(y[0])) == pytest.approx((8.0, 9.0))
    bx, by = half.from_reference(x, y)
    assert (float(bx[0]), float(by[0])) == pytest.approx((3.0, 7.0))
