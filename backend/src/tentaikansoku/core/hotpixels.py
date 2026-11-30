"""热像素 / 坏点：从序列本身检测，并在去马赛克前修复（algorithms.md §2.1，PRE-08）。

不依赖暗场。三个步骤如下。

1. **逐帧分数**：Bayer CFA 的四个相位（2×2 子格）各是一种颜色。
   - 每个相位内取 3×3 同色中值，得到超出量 ``E = v − median``；
   - 再除以局部噪声（``|E|`` 的窗口均值换算为 σ），得到 ``z``，截断到 ±5 后量化为 int8。
2. **多帧平均**：对抽样帧的 ``z`` 取平均。
   - 热像素每帧都在同一传感器位置，平均后仍然显著；
   - 星点随天球移动，飞机、车灯是瞬时的，都会被平均稀释；
   - 噪声按 1/√N 下降，所以单帧里埋在噪声中的暖像素也能检出。
3. **判定**：``|z̄| > k / √N``（k = 4.5），且 3×3 邻域（相邻的其他颜色像素）明显更弱，即孤立。
   地面灯光、星点这些真实光源经过镜头总有一定宽度，会同时抬高相邻像素，所以不会被判为热像素。

修复时，用 8 个同色邻居（排除其他坏点）的中值替换坏点，在去马赛克之前进行，
避免热像素被去马赛克扩散成彩色斑点。坐标都是传感器方向、有效区（裁切后）内的 ``(y, x)``。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError

SCORE_SCALE = 25
"""``z`` 的量化倍数：int8 值 = ``round(z × 25)``。"""
SCORE_CLIP = 5.0
"""单帧 ``z`` 的截断值，限制星点、飞机等单帧亮源对平均值的贡献（≤ 5 / N）。"""

_RING = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
_SAME_COLOR_OFFSETS = [(dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2) if (dy, dx) != (0, 0)]


@dataclass(frozen=True)
class HotPixelMap:
    """一台相机传感器的坏点表。"""

    coords: npt.NDArray[np.int32]
    """``(K, 2)`` 坏点坐标 ``(y, x)``，传感器方向、有效区内。"""
    sensor_shape: tuple[int, int]
    """有效区尺寸 ``(H, W)``；只对尺寸一致的帧生效。"""

    def __len__(self) -> int:
        return int(self.coords.shape[0])


def _check_cfa(cfa: npt.NDArray[np.uint16]) -> None:
    if cfa.ndim != 2 or cfa.dtype != np.uint16:
        raise InvalidInputError("CFA 数据应为 (H, W) uint16")
    if cfa.shape[0] < 6 or cfa.shape[1] < 6:
        raise InvalidInputError("CFA 数据太小")


def excess_score(cfa: npt.NDArray[np.uint16], *, noise_window: int = 31) -> npt.NDArray[np.int8]:
    """单帧的同色离群分数。

    Args:
        cfa: ``(H, W)`` uint16，Bayer 原始数据（2×2 颜色排列，传感器方向）。
        noise_window: 估计局部噪声的窗口边长（同色子格像素）。

    Returns:
        ``(H, W)`` int8，``z × SCORE_SCALE``，``z`` 截断到 ±``SCORE_CLIP``。
    """
    _check_cfa(cfa)
    out = np.zeros(cfa.shape, dtype=np.int8)
    for py in (0, 1):
        for px in (0, 1):
            plane = np.ascontiguousarray(cfa[py::2, px::2])
            median = cv2.medianBlur(plane, 3)
            excess = plane.astype(np.float32) - median.astype(np.float32)
            magnitude = np.abs(excess)
            # 全局 σ（MAD）只用于截断离群值，避免热像素、星点抬高局部噪声估计
            global_sigma = max(1.4826 * float(np.median(magnitude[::3, ::3])), 0.5)
            np.minimum(magnitude, np.float32(6.0 * global_sigma), out=magnitude)
            local = np.asarray(cv2.blur(magnitude, (noise_window, noise_window)), np.float32)
            local *= np.float32(np.sqrt(np.pi / 2))  # 高斯分布下 σ = E|x| · √(π/2)
            np.maximum(local, np.float32(max(0.5 * global_sigma, 0.5)), out=local)
            z = excess / local
            np.clip(z, -SCORE_CLIP, SCORE_CLIP, out=z)
            out[py::2, px::2] = np.rint(z * SCORE_SCALE).astype(np.int8)
    return out


def score_threshold(n_frames: int, *, k: float = 4.5) -> float:
    """多帧平均 ``z`` 的判定阈值 ``k / √N``（噪声在平均后约为 1/√N）。

    ``E = v − median`` 的尾部比高斯分布重（合成纯噪声上峰度约 3.5），k 取 4.5 时误检率约 1e-5。
    """
    if n_frames < 1:
        raise InvalidInputError("帧数必须 ≥ 1")
    return k / float(np.sqrt(n_frames))


def find_hot_pixels(
    mean_score: npt.NDArray[np.float32],
    n_frames: int,
    *,
    k: float = 4.5,
    isolation: float = 0.5,
) -> npt.NDArray[np.int32]:
    """从多帧平均分数中找出坏点（热像素与暗点）。

    Args:
        mean_score: ``(H, W)`` float32，多帧 ``z`` 的平均值（已除以 ``SCORE_SCALE``）。
        n_frames: 参与平均的帧数。
        k: 阈值倍数，见 :func:`score_threshold`。
        isolation: 3×3 邻域中最强的相邻像素须低于中心的这个比例，才算孤立。

    Returns:
        ``(K, 2)`` int32 坐标 ``(y, x)``，相对 ``mean_score``。
    """
    if mean_score.ndim != 2:
        raise InvalidInputError("mean_score 应为 (H, W)")
    magnitude = np.abs(np.asarray(mean_score, dtype=np.float32))
    neighbours = cv2.dilate(magnitude, _RING, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    hit = (magnitude > score_threshold(n_frames, k=k)) & (neighbours < isolation * magnitude)
    ys, xs = np.nonzero(hit)
    return np.stack([ys, xs], axis=1).astype(np.int32)


def repair_cfa(cfa: npt.NDArray[np.uint16], coords: npt.NDArray[np.int32]) -> None:
    """原地修复：每个坏点替换为 8 个同色邻居（排除其他坏点与越界）的中值。

    Args:
        cfa: ``(H, W)`` uint16 Bayer 原始数据，原地修改。
        coords: ``(K, 2)`` 坏点 ``(y, x)``。
    """
    _check_cfa(cfa)
    if coords.size == 0:
        return
    h, w = cfa.shape
    ys = coords[:, 0].astype(np.int64)
    xs = coords[:, 1].astype(np.int64)
    if ys.min() < 0 or xs.min() < 0 or ys.max() >= h or xs.max() >= w:
        raise InvalidInputError("坏点坐标超出 CFA 范围")
    bad = np.sort(ys * w + xs)
    values = np.full((len(ys), len(_SAME_COLOR_OFFSETS)), np.nan, dtype=np.float32)
    for j, (dy, dx) in enumerate(_SAME_COLOR_OFFSETS):
        yy, xx = ys + dy, xs + dx
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        yy, xx = np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)
        linear = yy * w + xx
        pos = np.minimum(np.searchsorted(bad, linear), len(bad) - 1)
        usable = inside & (bad[pos] != linear)
        values[usable, j] = cfa[yy[usable], xx[usable]]
    count = np.sum(~np.isnan(values), axis=1)
    ordered = np.sort(values, axis=1)  # NaN 排在最后
    rows = np.arange(len(ys))
    lo = ordered[rows, np.maximum((count - 1) // 2, 0)]
    hi = ordered[rows, np.maximum(count // 2, 0)]
    fixable = count > 0
    median = (lo[fixable] + hi[fixable]) / 2
    cfa[ys[fixable], xs[fixable]] = np.clip(np.rint(median), 0, 65535).astype(np.uint16)
