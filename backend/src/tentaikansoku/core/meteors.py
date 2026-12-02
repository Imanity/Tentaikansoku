"""流星识别（algorithms.md §7）：在对齐后的帧上找出瞬态线状目标，并分为流星 / 飞机 / 卫星 / 其他。

流程（每帧）：

1. **残差**：对齐帧减去时间邻域（前后各 k 帧）的逐像素中值。星空与地景的静止部分相互抵消，
   只剩瞬态目标；
2. **线段**：残差按局部噪声 σ 归一化（地平线附近的光害区散粒噪声大得多），平滑后取阈值，
   连通域按主轴求长度与宽度，保留细长的；
   方向一致、首尾相近的碎段合并，交叉的线拆开；
3. **特征**：沿线的亮度剖面（流星中段亮两端暗；飞机频闪呈周期性亮点；卫星亮度均匀）、
   长度、宽度、信噪比。

跨帧：同一直线在相邻帧首尾相接的线段是持续移动的目标（飞机 / 卫星），流星不到一秒，只出现在一帧。
最后按规则打分分类（v1；M7 换成小型分类模型）。坐标都是对齐后的基准帧坐标（输入图像的像素）。
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError

Float32Array = npt.NDArray[np.float32]
MeteorClass = Literal["meteor", "plane", "satellite", "other"]

_PROFILE_BINS = 32
_SPLIT_FACTOR = 2.0  # 阈值化宽度超过线宽上限的这么多倍：可能是交叉的几条线，尝试拆分
_SPLIT_HALF_WIDTH = 6.0  # 拆分交叉线时每条线带走的像素半宽（覆盖平滑、阈值后的整条线宽）
_ANCHOR_MIN_LENGTH = 8.0
_ANCHOR_ELONGATION = 2.5
_DIPOLE_RATIO = 0.4  # 一侧负残差超过线上平均残差的这个比例 → 视为错位残差
_METEOR_ELONGATION = 6.0  # 流星的长度至少是线宽的这么多倍
_MIN_METEOR_SNR = 1.5  # 沿线平均残差低于此（噪声 σ 倍数）的短暗线多为噪声或星点残留
_NOISE_BLOCK = 32  # 局部噪声估计的块大小（像素）
_HALO_GAP = 4.0  # 侧带离线边缘的距离（像素）
_HALO_HALF = 3.0  # 侧带半宽（像素）
_HALO_RATIO = 0.35  # 两侧残差（中值）超过线上残差的这个比例 → 成片的亮残差（云边、光晕）


@dataclass(frozen=True)
class Streak:
    """一帧中的一条线状候选（输入图像的像素坐标）。"""

    frame: int
    x0: float
    y0: float
    x1: float
    y1: float
    width: float
    """线宽（像素）：垂直截面的半高全宽，与亮度无关。"""
    snr: float
    """沿线平均残差 / 噪声 σ。"""
    peak_snr: float
    profile: tuple[float, ...] = field(default_factory=tuple)
    """沿线（从 (x0, y0) 到 (x1, y1)）等分的平均残差，已按最大值归一化。"""
    coverage: float = 1.0
    """中段连续程度（0–1）：线上（星点排除区以外）残差过半阈值的比例。"""
    halo: float = 0.0
    """线两侧稍远处的残差相对线上残差的比例（两侧取大者，见 :func:`halo_ratio`）。"""

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def angle(self) -> float:
        """方向（弧度，0–π）。"""
        return math.atan2(self.y1 - self.y0, self.x1 - self.x0) % math.pi


@dataclass(frozen=True)
class Classification:
    kind: MeteorClass
    confidence: float
    track: int | None = None
    """属于同一移动目标（跨帧关联）的编号；单帧目标为 None。"""
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class DetectParams:
    k_sigma: float = 4.0
    """平滑后残差的阈值（噪声 σ 的倍数）。"""
    min_length: float = 12.0
    """线段最短长度（像素）。"""
    min_elongation: float = 4.0
    """长度 / 宽度下限。"""
    max_width: float = 9.0
    """线宽（截面半高全宽）上限（像素）；更宽的是云边、光晕等。"""
    smooth_sigma: float = 1.0
    min_coverage: float = 0.6
    """中段连续程度下限（见 :func:`line_coverage`）；低于它的是碎片沿直线拼起来的。"""


# ---------------------------------------------------------------- 残差
def temporal_residual(frames: Sequence[Float32Array], center: int) -> Float32Array:
    """第 ``center`` 帧减去其余帧的逐像素中值。NaN 表示该帧该处无数据（对齐后超出画面）。

    Args:
        frames: 时间邻域内的对齐亮度帧 ``(H, W)`` float32（含中心帧），至少 3 帧。
        center: 中心帧在 ``frames`` 中的序号。

    Returns:
        ``(H, W)`` float32 残差；中心帧或邻域全为 NaN 处为 NaN。
    """
    return np.asarray(frames[center] - temporal_background(frames, center), dtype=np.float32)


def temporal_background(frames: Sequence[Float32Array], center: int) -> Float32Array:
    """除中心帧外各帧的逐像素中值（静止的星空与地景）。"""
    if len(frames) < 3:
        raise InvalidInputError("残差至少需要 3 帧（中心帧 + 2 帧邻域）")
    others = [f for i, f in enumerate(frames) if i != center]
    with warnings.catch_warnings():  # 全为 NaN 的像素（对齐后超出画面）结果为 NaN，不必告警
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.asarray(np.nanmedian(np.stack(others), axis=0), dtype=np.float32)


def star_mask(background: Float32Array, *, k_sigma: float = 5.0) -> npt.NDArray[np.bool_]:
    """背景中的星点（亮的点源）及其周围：对齐误差、视宁度变化在这里留下紧凑的残差斑，不参与检测。

    流星划过星点只会被切出一个小缺口，合并碎段时能连上。
    """
    bg = np.nan_to_num(background, nan=0.0).astype(np.float32)
    hp = bg - np.asarray(cv2.GaussianBlur(bg, (0, 0), 3.0), dtype=np.float32)
    stars = (hp > k_sigma * noise_sigma(hp)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return np.asarray(cv2.dilate(stars, kernel), dtype=bool)


def noise_sigma(residual: Float32Array, region: npt.NDArray[np.bool_] | None = None) -> float:
    values = residual[np.isfinite(residual)] if region is None else residual[region]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 1.0
    sample = values[:: max(1, values.size // 200_000)]
    med = float(np.median(sample))
    return max(1.4826 * float(np.median(np.abs(sample - med))), 1e-9)


def local_noise(
    residual: Float32Array, region: npt.NDArray[np.bool_], *, block: int = _NOISE_BLOCK
) -> Float32Array:
    """逐块的稳健噪声 σ（1.4826 × 块内绝对偏差的中值），平滑插值到整幅图。

    地平线附近的光害、低空天光比高空亮得多，散粒噪声也大；整幅图只用一个 σ 会让这些区域的阈值
    偏低，噪声与天光起伏被当成线。有效样本不足四分之一的块用全图 σ。

    Returns:
        ``(H, W)`` float32，与 ``residual`` 同单位。
    """
    h, w = residual.shape
    gh, gw = -(-h // block), -(-w // block)
    padded = np.full((gh * block, gw * block), np.nan, dtype=np.float32)
    padded[:h, :w] = np.where(region, residual, np.nan)
    tiles = padded.reshape(gh, block, gw, block).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 全是 NaN 的块
        med = np.nanmedian(tiles, axis=2, keepdims=True)
        sigma = 1.4826 * np.nanmedian(np.abs(tiles - med), axis=2)
    counts = np.isfinite(tiles).sum(axis=2)
    fallback = noise_sigma(residual, region)
    usable = (counts >= block * block // 4) & np.isfinite(sigma) & (sigma > 0)
    grid = np.where(usable, sigma, fallback).astype(np.float32)
    if min(gh, gw) >= 3:
        grid = np.asarray(cv2.medianBlur(grid, 3), dtype=np.float32)
    return np.asarray(cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32)


# ---------------------------------------------------------------- 线段
def _pca_segment(
    xs: npt.NDArray[np.float64], ys: npt.NDArray[np.float64], w: npt.NDArray[np.float64]
) -> tuple[float, float, float, float, float, float]:
    """加权主轴：返回 (中心 x, 中心 y, 方向 x, 方向 y, 沿轴长度, 垂直方向的标准差)。"""
    wsum = float(w.sum())
    cx, cy = float((xs * w).sum() / wsum), float((ys * w).sum() / wsum)
    dx, dy = xs - cx, ys - cy
    cov = (
        np.array(
            [[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]]
        )
        / wsum
    )
    evals, evecs = np.linalg.eigh(cov)
    ux, uy = float(evecs[0, 1]), float(evecs[1, 1])
    proj = dx * ux + dy * uy
    length = float(proj.max() - proj.min()) + 1.0
    return (
        cx + ux * float((proj.max() + proj.min()) / 2),
        cy + uy * float((proj.max() + proj.min()) / 2),
        ux,
        uy,
        length,
        math.sqrt(max(float(evals[0]), 0.0)),
    )


@dataclass
class _Piece:
    cx: float
    cy: float
    ux: float
    uy: float
    length: float
    width: float
    xs: npt.NDArray[np.float64]
    ys: npt.NDArray[np.float64]
    w: npt.NDArray[np.float64]


def _piece(
    xs: npt.NDArray[np.float64], ys: npt.NDArray[np.float64], w: npt.NDArray[np.float64]
) -> _Piece:
    cx, cy, ux, uy, length, sd = _pca_segment(xs, ys, w)
    return _Piece(cx, cy, ux, uy, length, max(1.0, 4.0 * sd), xs, ys, w)


def _split_lines(piece: _Piece, params: DetectParams) -> list[_Piece]:
    """把交叉的几条线（如流星划过卫星轨迹）拆开：霍夫变换逐条找最长的线，取其附近的像素。

    每条线须解释剩余像素的 ≥ 25%，且像素沿线足够密集，否则视为成片的云边 / 光晕，不拆。
    """
    x0, y0 = int(piece.xs.min()), int(piece.ys.min())
    remaining = np.ones(piece.xs.size, dtype=bool)
    out: list[_Piece] = []
    for _ in range(3):
        if remaining.sum() < params.min_length:
            break
        xs, ys = piece.xs[remaining], piece.ys[remaining]
        h, w = int(ys.max()) - y0 + 1, int(xs.max()) - x0 + 1
        canvas = np.zeros((h, w), np.uint8)
        canvas[(ys - y0).astype(np.intp), (xs - x0).astype(np.intp)] = 255
        lines = cv2.HoughLinesP(
            canvas,
            1,
            np.pi / 360,
            threshold=int(params.min_length),
            minLineLength=params.min_length,
            maxLineGap=6,
        )
        if lines is None:
            break
        segs = np.asarray(lines).reshape(-1, 4).astype(np.float64)
        if segs.size == 0:
            break
        best = segs[int(np.argmax(np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])))]
        lx0, ly0, lx1, ly1 = (float(v) for v in best)
        length = math.hypot(lx1 - lx0, ly1 - ly0)
        ux, uy = (lx1 - lx0) / length, (ly1 - ly0) / length
        dx, dy = piece.xs - (lx0 + x0), piece.ys - (ly0 + y0)
        perp = np.abs(-dx * uy + dy * ux)
        along = dx * ux + dy * uy
        inliers = remaining & (perp <= _SPLIT_HALF_WIDTH) & (along >= -3) & (along <= length + 3)
        count = int(inliers.sum())
        if count < 0.25 * int(remaining.sum()) or count < 0.6 * length:
            break
        out.append(_piece(piece.xs[inliers], piece.ys[inliers], piece.w[inliers]))
        remaining &= ~inliers
    return out


def _pieces(
    binary: npt.NDArray[np.uint8], smooth: Float32Array, params: DetectParams
) -> list[_Piece]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out: list[_Piece] = []
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < 6:
            continue
        x, y, bw, bh = (int(v) for v in stats[label, :4])
        sub = labels[y : y + bh, x : x + bw] == label
        yy, xx = np.nonzero(sub)
        weights = np.clip(smooth[y : y + bh, x : x + bw][sub].astype(np.float64), 1e-6, None)
        piece = _piece(xx + float(x), yy + float(y), weights)
        if piece.width > _SPLIT_FACTOR * params.max_width and piece.length >= params.min_length:
            out.extend(_split_lines(piece, params) or [piece])
        else:
            out.append(piece)
    return out


def _angle_limit(length: float, width: float, base_degrees: float) -> float:
    """短线的端点定位误差会放大方向误差；长线保留原阈值，最大仅放宽到 12°。"""
    return max(math.radians(base_degrees), min(math.radians(12), math.atan2(1.5 * width, length)))


def _mergeable(a: _Piece, b: _Piece, max_gap: float) -> bool:
    """方向一致、垂直偏移小、沿轴间隙小的两段属于同一条线（流星碎段、飞机频闪点）。"""
    cos = abs(a.ux * b.ux + a.uy * b.uy)
    longer = a if a.length >= b.length else b
    other = b if longer is a else a
    # 只有细长的段能作为「锚」：紧凑的斑点（星点残留）方向随机，彼此串联会拼出假线
    if longer.length < _ANCHOR_MIN_LENGTH or longer.length < _ANCHOR_ELONGATION * longer.width:
        return False
    # 短碎段（如频闪点）方向不可靠，只看它是否落在长段的延长线上
    uncertain = other.length >= 6 and cos < math.cos(math.radians(6))
    if uncertain:
        limit = _angle_limit(other.length, max(a.width, b.width), 6)
        if cos < math.cos(limit):
            return False
        # 仅连接几乎首尾相接的短碎段，不能借放宽角度跨越大缺口。
        endpoint_gap = min(
            math.hypot(
                a.cx + sa * a.length / 2 * a.ux - b.cx - sb * b.length / 2 * b.ux,
                a.cy + sa * a.length / 2 * a.uy - b.cy - sb * b.length / 2 * b.uy,
            )
            for sa in (-1, 1)
            for sb in (-1, 1)
        )
        if endpoint_gap > max(3.0, 0.5 * longer.width):
            return False
    dx, dy = other.cx - longer.cx, other.cy - longer.cy
    perp = abs(-dx * longer.uy + dy * longer.ux)
    if perp > max(3.0, 0.75 * longer.width):
        return False
    along = abs(dx * longer.ux + dy * longer.uy)
    gap = along - (longer.length + other.length) / 2
    if gap > max_gap:
        return False
    if uncertain:
        merged = _piece(
            np.concatenate([a.xs, b.xs]), np.concatenate([a.ys, b.ys]), np.concatenate([a.w, b.w])
        )
        if merged.width > max(1.25 * longer.width, longer.width + 1):
            return False
    return True


def _possible_pairs(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], max_gap: float
) -> npt.NDArray[np.bool_]:
    """批量排除不可能合并的配对；只创建一行候选，内存为 O(碎段数)。"""
    longer_a = a[..., 4] >= b[..., 4]
    length = np.maximum(a[..., 4], b[..., 4])
    width = np.where(longer_a, a[..., 5], b[..., 5])
    ux = np.where(longer_a, a[..., 2], b[..., 2])
    uy = np.where(longer_a, a[..., 3], b[..., 3])
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    # 粗筛略放宽边界，最终仍用原标量判据，避免浮点舍入改变临界配对。
    eps = 1e-10
    angle = np.maximum(
        math.radians(6),
        np.minimum(
            math.radians(12),
            np.arctan2(1.5 * np.maximum(a[..., 5], b[..., 5]), np.minimum(a[..., 4], b[..., 4])),
        ),
    )
    return np.asarray(
        (length >= _ANCHOR_MIN_LENGTH - eps)
        & (length >= _ANCHOR_ELONGATION * width - eps)
        & (
            (np.minimum(a[..., 4], b[..., 4]) < 6 + eps)
            | (np.abs(a[..., 2] * b[..., 2] + a[..., 3] * b[..., 3]) >= np.cos(angle) - eps)
        )
        & (np.abs(-dx * uy + dy * ux) <= np.maximum(3.0, 0.75 * width) + eps)
        & (np.abs(dx * ux + dy * uy) <= (a[..., 4] + b[..., 4]) / 2 + max_gap + eps),
        dtype=bool,
    )


def _merge(
    pieces: list[_Piece], max_gap: float, check_cancelled: Callable[[], None] | None = None
) -> list[_Piece]:
    """保持首次可合并配对的贪心顺序，仅重查合并后发生变化的配对。"""
    pieces = sorted(pieces, key=lambda p: -p.length)
    n = len(pieces)
    if n < 2:
        return pieces
    geometry = np.array([[p.cx, p.cy, p.ux, p.uy, p.length, p.width] for p in pieces])
    ids = np.arange(n)
    active = np.ones(n, dtype=bool)
    first = np.full(n, -1, dtype=np.intp)

    def first_match(i: int) -> int:
        if check_cancelled is not None:
            check_cancelled()
        later = ids[active & (ids > i)]
        possible = later[_possible_pairs(geometry[i], geometry[later], max_gap)]
        return next((int(j) for j in possible if _mergeable(pieces[i], pieces[j], max_gap)), -1)

    for i in range(n):
        first[i] = first_match(i)
    while True:
        rows = ids[active & (first >= 0)]
        if rows.size == 0:
            break
        i = int(rows[0])
        j = int(first[i])
        a, b = pieces[i], pieces[j]
        pieces[i] = p = _piece(
            np.concatenate([a.xs, b.xs]),
            np.concatenate([a.ys, b.ys]),
            np.concatenate([a.w, b.w]),
        )
        geometry[i] = (p.cx, p.cy, p.ux, p.uy, p.length, p.width)
        active[j] = False
        # 删除 j、改变 i 只会使引用它们的首配对失效，其他配对仍可复用。
        for k in ids[active & ((first == j) | (first == i))]:
            first[k] = first_match(int(k))
        # 更早的行也可能新近能与 i 合并，且 i 比它原来的首配对更靠前。
        earlier = ids[active & (ids < i) & ((first < 0) | (first > i))]
        for k in earlier[_possible_pairs(geometry[earlier], geometry[i], max_gap)]:
            if _mergeable(pieces[k], p, max_gap):
                first[k] = i
    return [pieces[i] for i in ids[active]]


def line_profile(
    residual: Float32Array,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    half_width: float,
    bins: int,
    *,
    assume_finite: bool = False,
) -> npt.NDArray[np.float64]:
    """沿线段等分 ``bins`` 段，每段取垂直方向 ±``half_width`` 内残差的平均。"""
    length = math.hypot(x1 - x0, y1 - y0)
    n = max(bins, int(length))
    s = (np.arange(n) + 0.5) / n
    ux, uy = (x1 - x0) / max(length, 1e-9), (y1 - y0) / max(length, 1e-9)
    offsets = np.linspace(-half_width, half_width, max(3, int(2 * half_width) + 1))
    xs = x0 + (x1 - x0) * s[:, None] - uy * offsets[None, :]
    ys = y0 + (y1 - y0) * s[:, None] + ux * offsets[None, :]
    values = cv2.remap(
        residual if assume_finite else np.nan_to_num(residual, nan=0.0),
        xs.astype(np.float32),
        ys.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    along = np.asarray(values, dtype=np.float64).mean(axis=1)
    edges = np.linspace(0, n, bins + 1).astype(int)
    return np.array([along[a:b].mean() if b > a else 0.0 for a, b in itertools.pairwise(edges)])


def cross_fwhm(
    residual: Float32Array, seg: tuple[float, float, float, float], *, assume_finite: bool = False
) -> float | None:
    """线的截面半高全宽（像素）：沿线中间 60% 取垂直截面的平均，与亮度无关。"""
    x0, y0, x1, y1 = seg
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 4:
        return None
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    offsets = np.arange(-10.0, 10.25, 0.5)
    s = np.linspace(0.2, 0.8, max(8, int(length * 0.6)))
    xs = x0 + (x1 - x0) * s[:, None] - uy * offsets[None, :]
    ys = y0 + (y1 - y0) * s[:, None] + ux * offsets[None, :]
    values = cv2.remap(
        residual if assume_finite else np.nan_to_num(residual, nan=0.0),
        xs.astype(np.float32),
        ys.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    section = np.asarray(values, dtype=np.float64).mean(axis=0)
    base = float(np.median(np.concatenate([section[:4], section[-4:]])))
    section = section - base
    peak = float(section.max())
    if peak <= 0:
        return None
    above = np.flatnonzero(section >= peak / 2)
    return float((above[-1] - above[0] + 1) * 0.5)


def line_coverage(
    above: npt.NDArray[np.bool_],
    exclude: npt.NDArray[np.bool_] | None,
    seg: tuple[float, float, float, float],
) -> float:
    """线段中段（去掉两端各 15%）逐像素采样：不在排除区内的样本中，``above`` 为真的比例。

    真实的线（流星、卫星、航灯）在中段连续；星点残差碎片沿直线拼起来的“线”中间有空隙。
    """
    x0, y0, x1, y1 = seg
    n = max(8, int(math.hypot(x1 - x0, y1 - y0) * 0.7))
    s = np.linspace(0.15, 0.85, n)
    h, w = above.shape
    xs = np.clip(np.round(x0 + (x1 - x0) * s).astype(int), 0, w - 1)
    ys = np.clip(np.round(y0 + (y1 - y0) * s).astype(int), 0, h - 1)
    keep = np.ones(n, dtype=bool) if exclude is None else ~exclude[ys, xs]
    if int(keep.sum()) < 4:
        return 0.0
    return float(above[ys, xs][keep].mean())


def _is_dipole(
    residual: Float32Array,
    seg: tuple[float, float, float, float],
    width: float,
    mean: float,
    *,
    assume_finite: bool = False,
) -> bool:
    """对齐误差留下的正负成对残差（亮星错位）：线的一侧紧挨着明显的负残差。真实线状目标两侧是背景。"""
    x0, y0, x1, y1 = seg
    length = max(math.hypot(x1 - x0, y1 - y0), 1e-9)
    nx, ny = -(y1 - y0) / length, (x1 - x0) / length
    offset = width / 2 + 2.5
    sides = []
    for sign in (-1.0, 1.0):
        dx, dy = sign * offset * nx, sign * offset * ny
        band = line_profile(
            residual, x0 + dx, y0 + dy, x1 + dx, y1 + dy, 1.5, 8, assume_finite=assume_finite
        )
        sides.append(float(band.mean()))
    return mean > 0 and min(sides) < -_DIPOLE_RATIO * mean


def halo_ratio(
    residual: Float32Array,
    seg: tuple[float, float, float, float],
    width: float,
    mean: float,
    *,
    assume_finite: bool = False,
) -> float:
    """线两侧稍远处（离线边缘 ``_HALO_GAP`` 像素起、宽 ``2 × _HALO_HALF``）残差的中值相对线上残差的
    比例，取两侧中较大者。

    流星、卫星是细线，两侧接近背景；移动的云边、地平线上起伏的光害是成片的亮残差，阈值化后也可能
    留下一条细长的「线」，但线外同样亮。
    """
    if mean <= 0:
        return 0.0
    x0, y0, x1, y1 = seg
    length = max(math.hypot(x1 - x0, y1 - y0), 1e-9)
    nx, ny = -(y1 - y0) / length, (x1 - x0) / length
    offset = width / 2 + _HALO_GAP + _HALO_HALF
    sides = []
    for sign in (-1.0, 1.0):
        dx, dy = sign * offset * nx, sign * offset * ny
        band = line_profile(
            residual, x0 + dx, y0 + dy, x1 + dx, y1 + dy, _HALO_HALF, 8, assume_finite=assume_finite
        )
        sides.append(float(np.median(band)))
    return max(sides) / mean


def find_streaks(
    residual: Float32Array,
    frame: int,
    *,
    sky: npt.NDArray[np.bool_] | None = None,
    exclude: npt.NDArray[np.bool_] | None = None,
    params: DetectParams = DetectParams(),
    check_cancelled: Callable[[], None] | None = None,
) -> list[Streak]:
    """在一帧残差中找线状候选。

    Args:
        residual: ``(H, W)`` float32，见 :func:`temporal_residual`。
        frame: 帧序号（写入结果）。
        sky: 可选的天空区域；区域外（地景）不检测。
        exclude: 可选的排除区域（如 :func:`star_mask`），不作为线段像素，但仍参与亮度剖面。
        check_cancelled: 可选的取消检查回调，在合并与特征循环中调用。
    """
    if residual.ndim != 2:
        raise InvalidInputError("残差应为 (H, W)")
    valid = np.isfinite(residual)
    region = valid if sky is None else valid & sky
    # 以局部噪声 σ 为单位：之后的阈值、剖面、信噪比都与该处的噪声水平无关
    norm = np.where(region, residual / local_noise(residual, region), 0.0).astype(np.float32)
    smooth = np.asarray(cv2.GaussianBlur(norm, (0, 0), params.smooth_sigma), dtype=np.float32)
    smooth_sigma = noise_sigma(smooth, region)
    candidate = (smooth > params.k_sigma * smooth_sigma) & region
    # 连续性判断用半阈值：检出的线在半阈值以上至少有 3 像素宽，拟合直线的偏差不影响采样
    above = (smooth > 0.5 * params.k_sigma * smooth_sigma) & region
    if exclude is not None:
        candidate &= ~exclude
    binary = candidate.astype(np.uint8)
    # 星点排除区会把线切出缺口（约 5–10 像素），合并的间隙要能跨过
    pieces = _merge(
        _pieces(binary, smooth, params),
        max_gap=max(12.0, 2 * params.min_length),
        check_cancelled=check_cancelled,
    )
    out: list[Streak] = []
    # 所有线特征共用一份有限值图；逐条清理会为每条候选反复复制整幅代理图。
    sampling = np.nan_to_num(norm, nan=0.0)
    for p in pieces:
        if check_cancelled is not None:
            check_cancelled()
        if p.length < params.min_length or p.width > _SPLIT_FACTOR * params.max_width:
            continue
        half = p.length / 2
        x0, y0 = p.cx - p.ux * half, p.cy - p.uy * half
        x1, y1 = p.cx + p.ux * half, p.cy + p.uy * half
        # 阈值化后的线宽随亮度变宽；宽度判断用与亮度无关的截面半高全宽
        width = cross_fwhm(sampling, (x0, y0, x1, y1), assume_finite=True) or p.width
        if width > params.max_width or p.length / max(width, 1.0) < params.min_elongation:
            continue
        prof = line_profile(
            sampling, x0, y0, x1, y1, max(1.0, width / 2), _PROFILE_BINS, assume_finite=True
        )
        mean = float(prof.mean())
        peak = float(prof.max())
        if _is_dipole(sampling, (x0, y0, x1, y1), width, mean, assume_finite=True):
            continue
        coverage = line_coverage(above, exclude, (x0, y0, x1, y1))
        if coverage < params.min_coverage:
            continue
        shape = prof / peak if peak > 0 else prof
        halo = halo_ratio(sampling, (x0, y0, x1, y1), width, mean, assume_finite=True)
        out.append(
            Streak(
                frame=frame,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                width=width,
                snr=mean,
                peak_snr=peak,
                profile=tuple(round(float(v), 4) for v in shape),
                coverage=round(coverage, 3),
                halo=round(halo, 3),
            )
        )
    return out


# ---------------------------------------------------------------- 跨帧关联与分类
def _continues(a: Streak, b: Streak, tolerance: float) -> bool:
    """``b``（后一帧）是否在 ``a`` 的同一直线上、首尾相接（移动目标的下一段轨迹）。"""
    da = abs(a.angle - b.angle)
    if min(da, math.pi - da) > math.radians(4):
        return False
    ux, uy = (a.x1 - a.x0) / max(a.length, 1e-9), (a.y1 - a.y0) / max(a.length, 1e-9)
    for bx, by in ((b.x0, b.y0), (b.x1, b.y1)):
        if abs(-(bx - a.x0) * uy + (by - a.y0) * ux) > tolerance:
            return False
    # 沿 a 的方向投影：两段相邻（间隙不超过较长一段的一半），而不是重合或远离
    pa = sorted((0.0, a.length))
    pb = sorted(((b.x0 - a.x0) * ux + (b.y0 - a.y0) * uy, (b.x1 - a.x0) * ux + (b.y1 - a.y0) * uy))
    gap = max(pb[0] - pa[1], pa[0] - pb[1])
    overlap = min(pa[1], pb[1]) - max(pa[0], pb[0])
    reach = max(a.length, b.length)  # 线段可能被星点排除区截短，允许最多一段长度的间隙
    return -0.25 * min(a.length, b.length) <= gap <= reach or (
        overlap < 0.25 * min(a.length, b.length) and gap <= reach
    )


def associate(
    streaks: Sequence[Streak],
    *,
    tolerance: float = 4.0,
    max_frame_gap: int = 2,
    check_cancelled: Callable[[], None] | None = None,
) -> list[int | None]:
    """把相邻帧中首尾相接的共线线段归为同一移动目标，返回每条线段的轨迹编号（单帧为 None）。"""
    parent = list(range(len(streaks)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(streaks)), key=lambda i: streaks[i].frame)
    for ii, i in enumerate(order):
        if check_cancelled is not None:
            check_cancelled()
        for jj in range(ii + 1, len(order)):
            j = order[jj]
            df = streaks[j].frame - streaks[i].frame
            if df == 0:
                continue
            if df > max_frame_gap:
                break
            if _continues(streaks[i], streaks[j], tolerance) or _continues(
                streaks[j], streaks[i], tolerance
            ):
                parent[find(j)] = find(i)
    _attach_to_tracks(streaks, parent, find, tolerance, max_frame_gap, check_cancelled)
    roots = [find(i) for i in range(len(streaks))]
    counts: dict[int, int] = {}
    for r in roots:
        counts[r] = counts.get(r, 0) + 1
    ids: dict[int, int] = {}
    out: list[int | None] = []
    for r in roots:
        if counts[r] < 2:
            out.append(None)
        else:
            out.append(ids.setdefault(r, len(ids)))
    return out


def _collinear(a: Streak, b: Streak, tolerance: float, *, uncertain: bool = False) -> bool:
    """``b`` 的两个端点都在 ``a`` 所在直线附近，且方向一致。"""
    da = abs(a.angle - b.angle)
    limit = (
        _angle_limit(min(a.length, b.length), max(a.width, b.width), 4)
        if uncertain
        else math.radians(4)
    )
    if min(da, math.pi - da) > limit:
        return False
    ux, uy = (a.x1 - a.x0) / max(a.length, 1e-9), (a.y1 - a.y0) / max(a.length, 1e-9)
    return all(
        abs(-(bx - a.x0) * uy + (by - a.y0) * ux) <= tolerance
        for bx, by in ((b.x0, b.y0), (b.x1, b.y1))
    )


def _attach_to_tracks(
    streaks: Sequence[Streak],
    parent: list[int],
    find: Callable[[int], int],
    tolerance: float,
    max_frame_gap: int,
    check_cancelled: Callable[[], None] | None = None,
) -> None:
    """第二轮：首尾相接判断漏掉的单帧线段（相邻帧的一段没检出、被星点截短等），如果落在某条
    已有轨迹的直线上、位置与轨迹的运动一致（按每帧前进的距离外推），就归入该轨迹。
    卫星、飞机在对齐后的坐标中沿近似直线匀速运动；恰好共线的流星位置对不上。"""
    groups: dict[int, list[int]] = {}
    for i in range(len(streaks)):
        groups.setdefault(find(i), []).append(i)
    tracks = [members for members in groups.values() if len(members) >= 2]
    for members in groups.values():
        if check_cancelled is not None:
            check_cancelled()
        if len(members) != 1:
            continue
        i = members[0]
        s = streaks[i]
        for track in tracks:
            frames = [streaks[m].frame for m in track]
            if not min(frames) - max_frame_gap <= s.frame <= max(frames) + max_frame_gap:
                continue
            nearest = min(track, key=lambda m: abs(streaks[m].frame - s.frame))
            # 至少三帧的既有轨迹才允许短线方向不确定；不从一对模糊候选扩张轨迹。
            if _collinear(
                streaks[nearest], s, 2 * tolerance, uncertain=len(set(frames)) >= 3
            ) and _on_schedule([streaks[m] for m in track], streaks[nearest], s):
                parent[i] = find(track[0])
                break


def _center(s: Streak) -> tuple[float, float]:
    return (s.x0 + s.x1) / 2, (s.y0 + s.y1) / 2


def _on_schedule(track: Sequence[Streak], nearest: Streak, s: Streak) -> bool:
    """``s`` 的位置是否符合轨迹的匀速运动：由最早、最晚两段估计每帧前进的距离，从最近一段外推。"""
    first = min(track, key=lambda t: t.frame)
    last = max(track, key=lambda t: t.frame)
    if last.frame == first.frame:
        return False
    (fx, fy), (lx, ly) = _center(first), _center(last)
    span = math.hypot(lx - fx, ly - fy)
    if span < 1e-6:
        return False
    ux, uy = (lx - fx) / span, (ly - fy) / span
    step = span / (last.frame - first.frame)  # 每帧前进的距离
    nx, ny = _center(nearest)
    sx, sy = _center(s)
    expected = step * (s.frame - nearest.frame)
    actual = (sx - nx) * ux + (sy - ny) * uy
    return abs(actual - expected) <= max(0.75 * step, s.length / 2)


def _blinking(profile: Sequence[float]) -> bool:
    """频闪：剖面上有 ≥ 4 个明显的孤立亮峰，间距规则（航灯定时闪烁），峰间很暗。"""
    p = np.asarray(profile, dtype=np.float64)
    if p.size < 8 or p.max() <= 0:
        return False
    peaks = [i for i in range(1, p.size - 1) if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] > 0.5]
    if len(peaks) < 4:
        return False
    gaps = np.diff(peaks).astype(np.float64)
    if float(gaps.std()) > 0.35 * float(gaps.mean()):
        return False
    valleys = [float(p[a:b].min()) for a, b in itertools.pairwise(peaks) if b > a + 1]
    return bool(valleys) and float(np.median(valleys)) < 0.35


def _taper(profile: Sequence[float]) -> float:
    """两端相对中段的暗度（0–1）：流星两端渐暗为高，卫星均匀为低。"""
    p = np.asarray(profile, dtype=np.float64)
    if p.size < 6 or p.max() <= 0:
        return 0.0
    k = max(2, p.size // 8)
    ends = (float(p[:k].mean()) + float(p[-k:].mean())) / 2
    middle = float(np.percentile(p, 75))
    return float(np.clip(1.0 - ends / max(middle, 1e-9), 0.0, 1.0))


def _flatness(profile: Sequence[float]) -> float:
    """亮度均匀程度：1 − 变异系数（中间 80% 段）。"""
    p = np.asarray(profile, dtype=np.float64)
    if p.size < 6:
        return 0.0
    k = max(1, p.size // 10)
    core = p[k:-k]
    mean = float(core.mean())
    if mean <= 0:
        return 0.0
    return float(np.clip(1.0 - float(core.std()) / mean, 0.0, 1.0))


def classify(
    streaks: Sequence[Streak],
    tracks: Sequence[int | None],
    *,
    image_width: int,
    check_cancelled: Callable[[], None] | None = None,
) -> list[Classification]:
    """规则分类（v1）。

    - 跨帧轨迹：轨迹中任一段频闪 → 飞机，否则卫星；
    - 单帧：频闪 → 飞机；两侧也是成片亮残差 → 其他（云边、光晕）；两端不渐暗、亮度均匀且较长
      → 卫星（可能只拍到一帧）；其余细长线 → 流星。
    """
    blinking_tracks: set[int] = set()
    for s, track in zip(streaks, tracks, strict=True):
        if check_cancelled is not None:
            check_cancelled()
        if track is not None and _blinking(s.profile):
            blinking_tracks.add(track)
    out: list[Classification] = []
    for s, track in zip(streaks, tracks, strict=True):
        if check_cancelled is not None:
            check_cancelled()
        blink = _blinking(s.profile)
        taper = _taper(s.profile)
        flat = _flatness(s.profile)
        if track is not None:
            kind: MeteorClass = "plane" if track in blinking_tracks else "satellite"
            out.append(
                Classification(
                    kind,
                    0.9,
                    track,
                    (
                        "跨帧轨迹",
                        "meteors.reasons.trackBlink"
                        if kind == "plane"
                        else "meteors.reasons.persistentMotion",
                    ),
                )
            )
            continue
        if blink:
            out.append(Classification("plane", 0.75, None, ("频闪",)))
            continue
        if s.snr < _MIN_METEOR_SNR:
            out.append(Classification("other", 0.5, None, ("太暗",)))
            continue
        if s.length < _METEOR_ELONGATION * s.width:  # 星点残留、噪声团：长度只有线宽的几倍
            out.append(Classification("other", 0.5, None, ("太短",)))
            continue
        if s.halo > _HALO_RATIO:  # 移动的云边、起伏的光害：线外也是成片的亮残差
            out.append(Classification("other", 0.5, None, ("两侧也有成片的亮残差（云、光晕）",)))
            continue
        if taper < 0.2 and flat > 0.7:  # 卫星可能只拍到一帧（另一帧被地景遮挡或进入地影）
            out.append(Classification("satellite", 0.6, None, ("亮度均匀", "两端不渐暗")))
            continue
        long_enough = min(s.length / (0.03 * image_width), 1.0)  # 越长越不可能是偶然的残留
        confidence = (
            0.4
            + 0.25 * min(taper / 0.6, 1.0)
            + 0.15 * min(s.peak_snr / 20.0, 1.0)
            + 0.2 * long_enough
        )
        uncertain = (
            s.snr < 5 and s.width > 0.75 * max(6, 0.004 * image_width) and s.length < 12 * s.width
        )
        if uncertain:
            confidence = min(confidence, 0.65)
        out.append(
            Classification(
                "meteor",
                round(min(confidence, 0.99), 3),
                None,
                (
                    "单帧",
                    "两端渐暗" if taper >= 0.3 else "",
                    "meteors.reasons.weakBroad" if uncertain else "",
                ),
            )
        )
    return out
