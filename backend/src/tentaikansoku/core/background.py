"""背景梯度模型（algorithms.md §9.1）：在天空区域网格取样，稳健拟合低阶二维多项式或 RBF。

光污染、天光、残余暗角都是低频的背景变化。做法：

1. 低分辨率图上把天空分成网格，每格取各通道中值（星点对中值几乎没有影响）；
2. 用低阶多项式拟合亮度，**只剔除高于模型的格**（银河、星团、云的亮边）并重复，得到稳健的样本集；
3. 在样本集上逐通道拟合多项式或薄板样条 RBF，得到背景模型。

坐标归一化到 ``[-1, 1]``（长边），多项式阶数与画面尺寸无关。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt
from scipy.interpolate import RBFInterpolator

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.segment import Stroke, rasterize_strokes

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]
BackgroundMethod = Literal["polynomial", "rbf"]

_MIN_SKY_FRACTION = 0.75  # 一格里天空像素至少占这么多才取样
_MIN_SAMPLES = 6
_REJECT_ORDER = 2  # 剔除亮结构时用的多项式阶数（RBF 时）
_MAX_REJECT_ORDER = 3
_LOW_CLIP = 6.0  # 低于模型多少 σ 才剔除


@dataclass(frozen=True)
class BackgroundSamples:
    """网格样本：``x`` / ``y`` 为归一化坐标（长边 ``[-1, 1]``），``values`` 为 ``(N, C)``。"""

    x: Float64Array
    y: Float64Array
    values: Float64Array
    cell: tuple[int, int, int, int]
    """``(行数, 列数, 格高, 格宽)``，低分辨率像素。"""
    rows: npt.NDArray[np.intp]
    cols: npt.NDArray[np.intp]
    horizon: npt.NDArray[np.bool_]
    """紧挨地景（正下方一格不是天空样本）的格：地平线附近的光害穹顶就在这里，不当作亮结构剔除。"""


@dataclass(frozen=True)
class BackgroundModel:
    """拟合结果：可在任意归一化坐标处求值。"""

    method: BackgroundMethod
    used: npt.NDArray[np.bool_]
    """每个样本是否参与了最终拟合（被剔除的是亮结构）。"""
    order: int
    coefficients: Float64Array | None
    """多项式系数 ``(C, 项数)``。"""
    rbf: tuple[RBFInterpolator, ...] | None

    def evaluate(self, x: Float64Array, y: Float64Array) -> Float64Array:
        """在归一化坐标处求值，返回 ``(..., C)``。"""
        shape = np.shape(x)
        xs = np.asarray(x, dtype=np.float64).ravel()
        ys = np.asarray(y, dtype=np.float64).ravel()
        if self.method == "polynomial":
            assert self.coefficients is not None
            out = _design(xs, ys, self.order) @ self.coefficients.T
        else:
            assert self.rbf is not None
            points = np.stack([xs, ys], axis=1)
            out = np.stack([f(points) for f in self.rbf], axis=1)
        return out.reshape(*shape, -1)


def block_mean(image: npt.ArrayLike, factor: int, *, rows_per_chunk: int = 64) -> Float32Array:
    """按 ``factor × factor`` 块求平均缩小（丢弃不足一块的边缘），按行分段读取，适合内存映射的大图。

    Args:
        image: ``(H, W)`` 或 ``(H, W, C)``。

    Returns:
        ``(H // factor, W // factor[, C])`` float32。
    """
    data = np.asarray(image) if not isinstance(image, np.ndarray) else image
    if factor <= 1:
        return np.asarray(data, dtype=np.float32)
    h, w = data.shape[0] // factor, data.shape[1] // factor
    if h == 0 or w == 0:
        raise InvalidInputError("图像比缩小倍数还小")
    tail = data.shape[2:]
    out = np.empty((h, w, *tail), dtype=np.float32)
    step = max(1, rows_per_chunk)
    for r0 in range(0, h, step):
        r1 = min(h, r0 + step)
        chunk = np.asarray(data[r0 * factor : r1 * factor, : w * factor], dtype=np.float32)
        chunk = chunk.reshape(r1 - r0, factor, w, factor, *tail)
        out[r0:r1] = chunk.mean(axis=(1, 3))
    return out


def normalized_grid(height: int, width: int) -> tuple[Float64Array, Float64Array]:
    """``(H, W)`` 像素中心的归一化坐标：长边映射到 ``[-1, 1]``，短边按比例。"""
    scale = 2.0 / max(height, width)
    xs = (np.arange(width, dtype=np.float64) + 0.5 - width / 2) * scale
    ys = (np.arange(height, dtype=np.float64) + 0.5 - height / 2) * scale
    return np.meshgrid(xs, ys)


def grid_samples(
    image: Float32Array,
    sky: npt.NDArray[np.bool_],
    *,
    cells: int = 32,
    exclude: npt.NDArray[np.bool_] | None = None,
) -> BackgroundSamples:
    """把天空分成网格取样。

    Args:
        image: ``(h, w, C)`` float32 线性图（通常是缩小后的结果）。
        sky: ``(h, w)`` 布尔图，可取样的天空区域。
        cells: 长边方向的格数。
        exclude: ``(h, w)`` 布尔图，用户排除的区域（不取样；不影响「紧挨地平线」的判断）。
    """
    if image.ndim != 3 or sky.shape != image.shape[:2]:
        raise InvalidInputError("图像应为 (h, w, C)，天空区域应为 (h, w)")
    if exclude is not None and exclude.shape != sky.shape:
        raise InvalidInputError("排除区域应与天空区域同尺寸")
    h, w, c = image.shape
    size = max(2, math.ceil(max(h, w) / cells))
    n_rows, n_cols = h // size, w // size
    if n_rows < 2 or n_cols < 2:
        raise InvalidInputError("图像太小，无法取样")
    crop = image[: n_rows * size, : n_cols * size].astype(np.float32)
    blocks = crop.reshape(n_rows, size, n_cols, size, c).transpose(0, 2, 1, 3, 4)
    blocks = blocks.reshape(n_rows, n_cols, size * size, c)

    def per_cell(region: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        cut = region[: n_rows * size, : n_cols * size]
        return (
            cut.reshape(n_rows, size, n_cols, size)
            .transpose(0, 2, 1, 3)
            .reshape(n_rows, n_cols, -1)
        )

    in_sky = per_cell(sky)
    usable = in_sky if exclude is None else per_cell(sky & ~exclude)
    rows, cols = np.nonzero(usable.mean(axis=2) >= _MIN_SKY_FRACTION)
    values = np.empty((rows.size, c), dtype=np.float64)
    for k, (r, q) in enumerate(zip(rows, cols, strict=True)):
        values[k] = np.median(blocks[r, q][usable[r, q]], axis=0)
    scale = 2.0 / max(h, w)
    x = ((cols + 0.5) * size - w / 2) * scale
    y = ((rows + 0.5) * size - h / 2) * scale
    sampled = in_sky.mean(axis=2) >= _MIN_SKY_FRACTION  # 按天空判断地平线，与排除区域无关
    below = np.zeros_like(sampled)
    below[:-1] = sampled[1:]
    # 画面最下一行的格也算紧挨地平线（没有地景的画面除外：那时整列都是天空）
    horizon = ~below[rows, cols] & (rows < n_rows - 1) | (rows == n_rows - 1) & ~sky.all()
    return BackgroundSamples(
        x=x.astype(np.float64),
        y=y.astype(np.float64),
        values=values,
        cell=(n_rows, n_cols, size, size),
        rows=rows,
        cols=cols,
        horizon=horizon,
    )


def _design(x: Float64Array, y: Float64Array, order: int) -> Float64Array:
    """多项式设计矩阵：全部 ``x^i · y^j``（``i + j ≤ order``）。"""
    terms = [
        x**i * y**j for total in range(order + 1) for i in range(total + 1) for j in [total - i]
    ]
    return np.stack(terms, axis=1)


def _fit_polynomial(x: Float64Array, y: Float64Array, v: Float64Array, order: int) -> Float64Array:
    """逐通道最小二乘，返回 ``(C, 项数)``。"""
    a = _design(x, y, order)
    coef, *_ = np.linalg.lstsq(a, v, rcond=None)
    return np.asarray(coef.T, dtype=np.float64)


def reject_structures(
    samples: BackgroundSamples,
    *,
    clip_sigma: float = 2.0,
    iterations: int = 6,
    order: int = _REJECT_ORDER,
) -> npt.NDArray[np.bool_]:
    """剔除亮结构：用低阶多项式拟合亮度，反复去掉明显高于模型的格（银河、星团、云的亮边）。

    阶数与最终拟合一致（至多 3）：阶数越高，越能把画面边缘的亮梯度当作背景而不是结构。

    只剔除明显高于模型的格：背景模型应贴着“最暗的天空”走。低于模型的格多是暗角或暗星云，
    只用很宽松的下限处理（误取的地景边缘）。紧挨地平线的格不剔除（光害穹顶就在那里）。
    """
    lum = samples.values.mean(axis=1)
    used = np.ones(lum.size, dtype=bool)
    order = min(order, _MAX_REJECT_ORDER, _max_order(int(used.sum())))
    for _ in range(iterations):
        if used.sum() < _MIN_SAMPLES:
            break
        coef = _fit_polynomial(samples.x[used], samples.y[used], lum[used, None], order)
        model = (_design(samples.x, samples.y, order) @ coef.T)[:, 0]
        residual = lum - model
        # σ 只由低于模型的格估计：银河等亮结构面积大，会把对称的 MAD 撑大，使剔除失效
        below = -residual[used][residual[used] < 0]
        sigma = 1.4826 * float(np.median(below)) if below.size >= 3 else 0.0
        sigma = max(sigma, 1e-9)
        keep = (residual < clip_sigma * sigma) & (residual > -_LOW_CLIP * sigma) | samples.horizon
        if np.array_equal(keep, used):
            break
        if keep.sum() < _MIN_SAMPLES:
            break
        used = keep
    return used


def _max_order(n: int) -> int:
    """样本数能支持的最高阶数（项数不超过样本数的一半）。"""
    order = 0
    while (order + 2) * (order + 3) // 2 <= n // 2:
        order += 1
    return order


def fit_background(
    samples: BackgroundSamples,
    *,
    method: BackgroundMethod = "polynomial",
    order: int = 2,
    smoothness: float = 0.5,
    clip_sigma: float = 2.0,
) -> BackgroundModel:
    """拟合背景模型。

    Args:
        samples: :func:`grid_samples` 的结果。
        method: ``polynomial``（低阶，稳健，适合光污染的大尺度梯度）或 ``rbf``（薄板样条，
            能跟随地平线附近局部的光害穹顶，但更容易把大片银河当成背景）。
        order: 多项式阶数（1–4）。
        smoothness: RBF 的平滑程度（0–1，越大越平滑）。
        clip_sigma: 剔除亮结构的阈值。
    """
    if samples.values.shape[0] < _MIN_SAMPLES:
        raise InvalidInputError("天空样本太少，无法拟合背景")
    used = reject_structures(
        samples, clip_sigma=clip_sigma, order=order if method == "polynomial" else _REJECT_ORDER
    )
    x, y, v = samples.x[used], samples.y[used], samples.values[used]
    if method == "polynomial":
        degree = max(0, min(order, _max_order(int(used.sum()))))
        coef = _fit_polynomial(x, y, v, degree)
        return BackgroundModel("polynomial", used, degree, coef, None)
    # 方程 (K + λI)c = v 对 v 是线性的，λ 只需与核矩阵（归一化坐标下为 O(1)）相比：0–1 → 1e-3–10
    smoothing = 10.0 ** (-3.0 + 4.0 * float(np.clip(smoothness, 0.0, 1.0)))
    points = np.stack([x, y], axis=1)
    rbf = tuple(
        RBFInterpolator(points, v[:, k], kernel="thin_plate_spline", smoothing=smoothing, degree=1)
        for k in range(v.shape[1])
    )
    return BackgroundModel("rbf", used, 1, None, rbf)


def exclusion_mask(strokes: Sequence[Stroke], width: int, height: int) -> npt.NDArray[np.bool_]:
    """把排除区域笔刷（exclude / erase）画成 ``(height, width)`` 布尔图，True = 不取样。"""
    labels = rasterize_strokes(strokes, width, height, values={"exclude": 1, "erase": 0})
    out: npt.NDArray[np.bool_] = labels > 0
    return out


def apply_background_correction(
    image: npt.NDArray[np.float32],
    change: npt.NDArray[np.float32],
    sky_mask: npt.NDArray[np.float32],
    ground_weight: npt.NDArray[np.float32] | None = None,
) -> npt.NDArray[np.float32]:
    """按天空占比连续校正背景，只对额外的地景延伸施加保护上限。

    Args:
        image: (H, W, 3) float32 linear，合成后的条带。
        change: 同尺寸 float32，完整天空所需的加性变化（可由除法校正换算）。
        sky_mask: (H, W) float32，天空权重 0–1。
        ground_weight: 可选 (H, W) float32，向地景延伸的变暗权重，不小于天空蒙版。

    Returns:
        (H, W, 3) float32。纯地景默认保持原值；显式延伸到地景时，额外变暗最多为
        天空校正后像素值的 80%。输入数组不修改。
    """
    if image.ndim != 3 or change.shape != image.shape or sky_mask.shape != image.shape[:2]:
        raise InvalidInputError("背景校正需要同尺寸 RGB 图像、变化量与二维天空蒙版")
    result = image + sky_mask[..., None] * change
    if ground_weight is not None:
        if ground_weight.shape != sky_mask.shape:
            raise InvalidInputError("地景延伸权重必须与天空蒙版同尺寸")
        extra_weight = np.clip(ground_weight - sky_mask, 0.0, 1.0 - sky_mask)[..., None]
        extra_dark = np.maximum(np.minimum(change, 0.0), -0.8 * np.maximum(result, 0.0))
        result += extra_weight * extra_dark
    return np.asarray(result, dtype=np.float32)


@dataclass(frozen=True)
class BoundaryColors:
    """由邻近纯天空 / 纯地景估计的颜色与共同取样支持度（代理分辨率）。"""

    sky: Float32Array
    ground: Float32Array
    support: Float32Array


def boundary_colors(image: Float32Array, sky_mask: Float32Array) -> BoundaryColors:
    """分别从邻近天空 / 地景作归一化高斯取样，避免依赖大尺度背景模型的边缘外推。

    Args:
        image: (H, W, 3) float32 linear，工作图长边建议 ≤1024。
        sky_mask: (H, W) float32，1 为天空。
    """
    if image.ndim != 3 or image.shape[:2] != sky_mask.shape:
        raise InvalidInputError("边界颜色取样需要同尺寸 RGB 图像与天空蒙版")

    def sample(region: npt.NDArray[np.bool_]) -> tuple[Float32Array, Float32Array]:
        weight = region.astype(np.float32)
        support = np.asarray(cv2.GaussianBlur(weight, (0, 0), 3.0), dtype=np.float32)
        values = cv2.GaussianBlur(image * weight[..., None], (0, 0), 3.0)
        colors = np.asarray(values / np.maximum(support[..., None], 1e-6), dtype=np.float32)
        return colors, support

    sky, sky_support = sample(sky_mask >= 0.99)
    ground, ground_support = sample(sky_mask <= 0.01)
    return BoundaryColors(sky, ground, np.minimum(sky_support, ground_support))


def boundary_sky_weight(
    image: Float32Array,
    sky_mask: Float32Array,
    background: Float32Array,
    foreground: Float32Array,
    support: Float32Array,
    change: Float32Array,
) -> Float32Array:
    """在软边界内以颜色混合模型约束天空校正量，避免把暗地景当作天空扣除。

    Args:
        image: (H, W, 3) float32 linear，合成条带。
        sky_mask: (H, W) float32，原天空权重；0 / 1 的硬约束不改变。
        background: 同 image 尺寸，邻近纯天空的颜色估计，不能用大尺度去梯度模型代替。
        foreground: 同 image 尺寸，邻近纯地景的颜色估计。
        support: (H, W) float32，天空与地景颜色估计的共同支持度。
        change: 同 image 尺寸，完整天空校正量。

    Returns:
        (H, W) float32。只在软边界中估计天空权重；低支持 / 低对比时保守限幅，
        不在整张图重新分割。颜色投影是局部近似，不是真实 alpha 的完整求解。
    """
    if (
        image.ndim != 3
        or any(a.shape != image.shape for a in (background, foreground, change))
        or sky_mask.shape != image.shape[:2]
        or support.shape != sky_mask.shape
    ):
        raise InvalidInputError("边界保护需要同尺寸颜色条带与二维权重")
    active = (sky_mask > 0) & (sky_mask < 1)
    if not active.any():
        return sky_mask
    c, b, f, delta = image[active], background[active], foreground[active], change[active]
    prior = sky_mask[active]
    contrast = b - f
    energy = np.sum(contrast**2, axis=1)
    scale = np.maximum(np.sum(b**2 + f**2, axis=1), 1e-12)
    confidence = np.clip((support[active] - 0.001) / 0.019, 0, 1)
    confidence *= np.clip((energy / scale - 0.0025) / 0.0075, 0, 1)
    confidence = confidence * confidence * (3 - 2 * confidence)
    photo = np.clip(np.sum((c - f) * contrast, axis=1) / np.maximum(energy, 1e-12), 0, 1)
    dark = np.maximum(-delta, 1e-12)
    # 共享 RGB 权重，避免逐通道限幅造成边缘偏色；有效模型也不能把软像素扣成负值。
    safe = np.min(np.where(delta < 0, np.maximum(c, 0) / dark, 1.0), axis=1)
    safe = np.nextafter(np.minimum(safe, 1.0), np.float32(0.0))
    # 地景原图和合成最多各混合一次天空，限制上界为 a + (1-a)a，避免仅凭颜色吞掉地景。
    union_limit = prior * (2 - prior)
    bounded = np.minimum(np.minimum(photo, safe), union_limit)
    fallback = prior * np.min(
        np.where(delta < 0, np.minimum(0.8 * np.maximum(c, 0) / dark, 1.0), 1.0), axis=1
    )
    result = sky_mask.copy()
    result[active] = bounded * confidence + fallback * (1 - confidence)
    return result


_SEE_THROUGH_DEAD = 0.1  # 不低于预期天空亮度这一比例时按纯天空处理（模型误差、暗星云）
_SEE_THROUGH_CORE = 0.025  # 天空一侧完全按可见比例的距离（长边比例）
_SEE_THROUGH_BAND = 0.05  # 渐隐到不限制的距离（长边比例）
_SEE_THROUGH_REACH = 0.02  # 邻近地景亮度、稀疏纯天空亮度的平均半径（长边比例）
_OCCLUDER_SHARE = 0.5  # 遮挡物亮度取邻近地景平均亮度的比例（地景平均里也混着透出的天光）
_LEVEL_SIGMA = 2.0  # 纯天空平滑亮度的高斯半径（工作分辨率像素）


def _smoothstep(x: npt.ArrayLike) -> Float32Array:
    v = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.asarray(v * v * (3.0 - 2.0 * v), dtype=np.float32)


def _masked_level(
    image: Float32Array, region: npt.NDArray[np.bool_], sigma: float
) -> tuple[Float32Array, Float32Array]:
    """只用 ``region`` 内像素的归一化高斯平均：``(平均值 (h, w, C), 支持度 (h, w))``。"""
    weight = region.astype(np.float32)
    support = np.asarray(cv2.GaussianBlur(weight, (0, 0), sigma), dtype=np.float32)
    total = cv2.GaussianBlur(image * weight[..., None], (0, 0), sigma)
    return np.asarray(total / np.maximum(support, 1e-6)[..., None], dtype=np.float32), support


def sky_transmission(image: Float32Array, background: Float32Array) -> Float32Array:
    """透光率：像素沿预期天空颜色方向的投影 ``Σ c·b / Σ b²``（遮挡物按不发光处理）。

    Args:
        image: ``(..., 3)`` float32 linear。
        background: 同形状，预期的纯天空背景（背景模型）。

    Returns:
        ``(...)`` float32；纯天空约为 1，被枝叶遮去一半的天空约为 0.5，比天空亮的地景大于 1。
    """
    energy = np.sum(background * background, axis=-1)
    value = np.sum(image * background, axis=-1) / np.maximum(energy, 1e-12)
    return np.asarray(np.where(energy > 0, value, 1.0), dtype=np.float32)


def see_through_scale(
    image: Float32Array,
    sky_mask: Float32Array,
    background: Float32Array,
    target: Float32Array,
) -> Float32Array:
    """地景附近天空权重的系数：被细枝遮暗的“天空”只扣除可见的那部分背景（algorithms.md §9.1）。

    蒙版分辨率有限，镂空树冠外缘、缝隙里的细枝常被判为天空。强梯度下按蒙版整份减背景，
    这些被遮暗的像素会被压得比目标天空暗很多，甚至变成负值（黑块、暗斑）。

    只用纯天空像素求平滑亮度（纯天空稀疏处用更大范围），以邻近地景亮度的一部分
    （``_OCCLUDER_SHARE``）作遮挡物，按 ``(天空亮度 − 遮挡物) / (背景模型 − 遮挡物)`` 得可见
    天空比例 ``T``；邻近地景比这片天空还亮（雪地等，不是遮挡物）时遮挡物按不发光处理。
    距地景 ``_SEE_THROUGH_CORE`` 以内天空权重乘以 ``T / (1 − _SEE_THROUGH_DEAD)``（不超过 1），
    到 ``_SEE_THROUGH_BAND`` 渐隐。被遮暗的天空校正后落在遮挡物与目标天空之间；
    地平线附近背景模型偏高（多项式外推）时也少扣一些，不再压出暗带。

    只在减背景（背景亮于目标）处生效。

    Args:
        image: (h, w, 3) float32 linear，工作分辨率合成图。
        sky_mask: (h, w) float32，1 为天空。
        background: (h, w, 3) float32，背景模型。
        target: (3,) float32，校正目标背景。

    Returns:
        (h, w) float32，0–1；1 为不限制。
    """
    if image.ndim != 3 or image.shape != background.shape or sky_mask.shape != image.shape[:2]:
        raise InvalidInputError("透光估计需要同尺寸 RGB 图像、背景模型与二维天空蒙版")
    length = float(max(sky_mask.shape))
    darkening = np.sum(background, axis=2) > float(np.sum(target))
    sky = (sky_mask >= 0.5).astype(np.uint8)
    to_ground = cv2.distanceTransform(sky, cv2.DIST_L2, 5)
    reach = max(2.0, _SEE_THROUGH_REACH * length)

    # 全景视角外没有数据（全 0）的像素不算纯天空
    pure_sky = (sky_mask >= 0.99) & np.any(image != 0.0, axis=2)
    fine, fine_support = _masked_level(image, pure_sky, _LEVEL_SIGMA)
    wide, wide_support = _masked_level(image, pure_sky, reach)
    blend = _smoothstep(fine_support / 0.3)[..., None]
    sky_level = np.asarray(fine * blend + wide * (1.0 - blend), dtype=np.float32)
    sky_support = np.maximum(fine_support, wide_support)

    # 中值去掉星点与热像素：软边界里透出的星点会让地景亮度偏高
    clean = np.asarray(
        np.stack(
            [cv2.medianBlur(np.ascontiguousarray(image[..., k]), 5) for k in range(image.shape[2])],
            axis=2,
        ),
        dtype=np.float32,
    )
    occluder, occluder_support = _masked_level(clean, sky_mask <= 0.01, reach)
    seen = sky_transmission(sky_level, background)
    use = _smoothstep(
        (1.3 * seen - sky_transmission(occluder, background)) / np.maximum(0.3 * seen, 1e-6)
    )
    use *= _smoothstep(occluder_support / 0.05)
    occluder = np.asarray(occluder * (_OCCLUDER_SHARE * use)[..., None], dtype=np.float32)
    span = background - occluder
    visible = np.sum((sky_level - occluder) * span, axis=2) / np.maximum(
        np.sum(span * span, axis=2), 1e-12
    )
    transmission = np.where(darkening & (sky_support > 0.02), visible, 1.0)
    cap = np.clip(transmission / (1.0 - _SEE_THROUGH_DEAD), 0.0, 1.0)
    core, band = _SEE_THROUGH_CORE * length, _SEE_THROUGH_BAND * length
    near = np.where(sky > 0, _smoothstep((band - to_ground) / max(band - core, 1e-6)), 1.0)
    return np.asarray(1.0 - near * (1.0 - cap), dtype=np.float32)
