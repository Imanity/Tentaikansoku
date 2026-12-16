"""把帧重采样到基准帧坐标（algorithms.md §6.3）。

逆映射 ``基准像素 → 帧像素`` 先在粗网格（默认每 16 像素）上精确计算，再双线性插值到每个像素：
变换是光滑的，插值误差远小于 0.01 px，而计算量减少两个数量级（rotation3d 去畸变需要迭代）。
"""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.align.transform import Transform

Float32Array = npt.NDArray[np.float32]
_BORDER_MARGIN = 3.0  # 插值核需要的源图边距（Lanczos4 半宽 4，取 3 以免裁太多）

INTERPOLATIONS = {
    "lanczos4": cv2.INTER_LANCZOS4,
    "cubic": cv2.INTER_CUBIC,
    "linear": cv2.INTER_LINEAR,
}


class InverseMap:
    """基准帧像素 → 帧像素的映射，粗网格采样 + 双线性插值。"""

    def __init__(self, transform: Transform, width: int, height: int, step: int = 16) -> None:
        self.width, self.height, self.step = width, height, step
        gx = np.arange(0, width + step, step, dtype=np.float64)
        gy = np.arange(0, height + step, step, dtype=np.float64)
        xx, yy = np.meshgrid(gx, gy)
        mx, my = transform.from_reference(xx.ravel(), yy.ravel())
        self._mx = np.asarray(mx, dtype=np.float64).reshape(xx.shape)
        self._my = np.asarray(my, dtype=np.float64).reshape(xx.shape)

    def rows(
        self, y0: int, y1: int, x0: int = 0, x1: int | None = None
    ) -> tuple[Float32Array, Float32Array]:
        """输出区域 ``[y0, y1) × [x0, x1)`` 的源坐标（float32，供 ``cv2.remap``）。"""
        x1 = self.width if x1 is None else x1
        ty = np.arange(y0, y1, dtype=np.float64) / self.step
        tx = np.arange(x0, x1, dtype=np.float64) / self.step
        j0 = np.minimum(ty.astype(np.intp), self._mx.shape[0] - 2)
        i0 = np.minimum(tx.astype(np.intp), self._mx.shape[1] - 2)
        wy = (ty - j0)[:, None]
        wx = (tx - i0)[None, :]
        # 同一粗网格行会服务多个输出行，横向插值只计算一次；不缓存全分辨率映射。
        grid_rows, lookup = np.unique(np.concatenate((j0, j0 + 1)), return_inverse=True)

        def interp(m: npt.NDArray[np.float64]) -> Float32Array:
            selected = m[grid_rows]
            a = selected[:, i0]
            b = selected[:, i0 + 1]
            horizontal = a + (b - a) * wx
            top = horizontal[lookup[: j0.size]]
            bottom = horizontal[lookup[j0.size :]]
            return np.asarray(top + (bottom - top) * wy, dtype=np.float32)

        return interp(self._mx), interp(self._my)


def warp_strips(
    image: npt.NDArray[np.uint16],
    transform: Transform,
    width: int,
    height: int,
    *,
    strip: int = 256,
    interpolation: str = "lanczos4",
    source_mask: Float32Array | None = None,
    mask_threshold: float = 0.5,
    mask_offset: tuple[float, float] = (0.0, 0.0),
    source_valid: Float32Array | None = None,
    source_gain: Float32Array | None = None,
    source_offset: Float32Array | None = None,
    encoding: tuple[float, float] | None = None,
) -> Iterator[tuple[int, int, npt.NDArray[np.uint16]]]:
    """按水平条带把 ``image`` 重采样到基准帧坐标。

    Args:
        image: ``(H, W, C)`` uint16 线性图像（当前帧，显示方向）。
        transform: 当前帧 → 基准帧的变换。
        width, height: 基准帧尺寸（输出尺寸）。
        strip: 每个条带的行数。
        interpolation: ``lanczos4`` / ``cubic`` / ``linear``。
        source_mask: 可选的天空蒙版（当前帧的相机坐标系，任意分辨率，1 = 天空）；
            源位置的蒙版值低于 ``mask_threshold`` 的样本记为无效（地景不进入天空堆栈）。
        mask_offset: 本帧中地景相对蒙版的平移 ``(dx, dy)``（源图像素）：跟踪拍摄时地景在各帧中移动，
            蒙版按 ``(x − dx, y − dy)`` 取样。
        source_valid: 可选的第二张蒙版（源坐标，任意分辨率，不受 ``mask_offset`` 影响），
            低于 ``mask_threshold`` 的样本记为无效（云、流星等）。
        source_gain: 可选的增益图 ``(h, w)``（源坐标，任意分辨率，双线性取样），乘到样本上
            （暗角）。
        source_offset: 可选的背景图 ``(h, w, C)``（源坐标），在增益之后减去。
        encoding: ``(lo, span)``：校正后的线性值 ``v`` 编码为
            ``1 + round((v − lo) / span · 65534)``；给出增益或背景时必须提供
            （校正值可能为负或大于 1）。解码见 :func:`encoding_terms`。

    Yields:
        ``(y0, y1, block)``：``block`` 为 ``(y1-y0, width, C)`` uint16；**0 表示无效**
        （映射到源图之外），有效像素至少为 1。
    """
    flag = INTERPOLATIONS[interpolation]
    src_h, src_w = image.shape[:2]
    inverse = InverseMap(transform, width, height)
    for y0 in range(0, height, strip):
        y1 = min(height, y0 + strip)
        mx, my = inverse.rows(y0, y1)
        block = cv2.remap(image, mx, my, flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if block.ndim == 2:
            block = block[:, :, None]
        valid = (
            np.isfinite(mx)
            & np.isfinite(my)
            & (mx >= _BORDER_MARGIN)
            & (my >= _BORDER_MARGIN)
            & (mx <= src_w - 1 - _BORDER_MARGIN)
            & (my <= src_h - 1 - _BORDER_MARGIN)
        )
        if source_mask is not None:
            valid &= _sample(source_mask, mx, my, src_w, src_h, mask_offset) >= mask_threshold
        if source_valid is not None:
            valid &= _sample(source_valid, mx, my, src_w, src_h) >= mask_threshold
        if encoding is not None:
            lo, span = encoding
            value = block.astype(np.float32) * np.float32(1.0 / 65535.0)
            if source_gain is not None:
                value *= _sample(source_gain, mx, my, src_w, src_h)[..., None]
            if source_offset is not None:
                value -= _sample(source_offset, mx, my, src_w, src_h).reshape(value.shape)
            coded = np.rint((value - np.float32(lo)) * np.float32(65534.0 / span)) + 1.0
            block = np.clip(coded, 1.0, 65535.0).astype(np.uint16)
        elif source_gain is not None or source_offset is not None:
            raise ValueError("给出增益或背景时必须指定编码")
        block = np.maximum(block, 1)
        block[~valid] = 0
        yield y0, y1, block.astype(np.uint16, copy=False)


def _sample(
    image: Float32Array,
    mx: Float32Array,
    my: Float32Array,
    src_w: int,
    src_h: int,
    offset: tuple[float, float] = (0.0, 0.0),
) -> Float32Array:
    """在源坐标 ``(mx, my)`` 处双线性取样任意分辨率的源坐标图（边缘复制，无效坐标取 0 处）。"""
    h, w = image.shape[:2]
    ox, oy = offset
    sx = np.nan_to_num((mx - ox + 0.5) * (w / src_w) - 0.5, nan=0.0).astype(np.float32)
    sy = np.nan_to_num((my - oy + 0.5) * (h / src_h) - 0.5, nan=0.0).astype(np.float32)
    out = cv2.remap(image, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.asarray(out, dtype=np.float32)


def encoding_terms(encoding: tuple[float, float]) -> tuple[float, float]:
    """编码 ``(lo, span)`` 的解码系数：``v = raw / 65535 · scale + offset``。"""
    lo, span = encoding
    return span * 65535.0 / 65534.0, lo - span / 65534.0
