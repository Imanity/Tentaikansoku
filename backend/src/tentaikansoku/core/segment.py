"""天地分离：经典方法 v1（algorithms.md §5）。

固定机位下最可靠的线索是**时间活动度**：未对齐的序列里，星点随天球移动，天空像素的高通分量
在帧间变化；地景静止，只剩噪声。流程：

1. 每帧去背景（高斯高通）并按噪声归一化，逐像素求帧间标准差，空间平滑后取对数 → 活动度；
2. 用 Otsu 阈值把活动度转为「像天空」得分，加一点「天空在上方」的先验；
3. 动态规划求每列一个地平线位置（最大化「上方像天空、下方像地景」，约束相邻列跳变）；
4. 在地平线附近的窄带内逐像素按得分精修（处理树木等不规则轮廓），再去掉小碎块；
5. （有用户笔刷时）笔刷为硬约束，在笔刷附近用图割（GrabCut）局部重新分割，边缘自动贴合；
6. 上采样到输入分辨率，用导向滤波（以亮度为引导）得到贴合边缘的软蒙版。

蒙版 1.0 = 天空、0.0 = 地景（AGENTS.md §6）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.display import stretch_params
from tentaikansoku.core.errors import InvalidInputError

Float32Array = npt.NDArray[np.float32]
LabelArray = npt.NDArray[np.uint8]

_MAD_TO_SIGMA = 1.4826
_MIN_FRAMES = 3
_NO_GROUND_FRACTION = 0.005

StrokeLabel = Literal["sky", "ground", "erase", "exclude"]
LABEL_NONE = 0
LABEL_SKY = 1
LABEL_GROUND = 2
_LABEL_VALUES: dict[str, int] = {"sky": LABEL_SKY, "ground": LABEL_GROUND, "erase": LABEL_NONE}
_GRABCUT_ITERATIONS = 3
_GRABCUT_MIN_SAMPLES = 50


@dataclass(frozen=True)
class Stroke:
    """用户笔刷（项目输入 ``project.mask_strokes`` 的一笔），与分辨率无关。

    坐标归一化：``x`` 除以宽度、``y`` 除以高度，以图像左上角为原点（像素 ``i`` 的中心在
    ``(i + 0.5) / 宽``）。``radius`` 是笔刷半径占图像宽度的比例。
    """

    label: StrokeLabel
    """sky：加天空；ground：加地景；erase：擦除此前笔刷的约束。"""
    radius: float
    points: tuple[tuple[float, float], ...]


def rasterize_strokes(
    strokes: Sequence[Stroke],
    width: int,
    height: int,
    *,
    values: Mapping[str, int] | None = None,
) -> LabelArray:
    """按顺序把笔刷画成约束图：后画的覆盖先画的，橡皮恢复为「无约束」。

    Args:
        values: 笔刷类型 → 像素值；缺省为天地分离的 sky / ground / erase。

    Returns:
        ``(height, width)`` uint8：``LABEL_NONE`` / ``LABEL_SKY`` / ``LABEL_GROUND``
        （或 ``values`` 给出的值）。
    """
    mapping = _LABEL_VALUES if values is None else values
    labels = np.zeros((height, width), dtype=np.uint8)
    shift = 4  # 亚像素：坐标放大 16 倍
    for stroke in strokes:
        value = mapping.get(stroke.label)
        if value is None:
            raise InvalidInputError(f"未知笔刷类型：{stroke.label}")
        if stroke.radius <= 0:
            raise InvalidInputError("笔刷半径必须为正")
        if not stroke.points:
            continue
        pts = np.asarray(stroke.points, dtype=np.float64) * (width, height) - 0.5
        fixed = np.round(pts * (1 << shift)).astype(np.int32)
        radius = max(0.5, stroke.radius * width)
        cv2.circle(
            labels,
            tuple(int(v) for v in fixed[0]),
            round(radius * (1 << shift)),
            value,
            -1,
            cv2.LINE_8,
            shift,
        )
        if len(fixed) > 1:
            cv2.polylines(
                labels, [fixed], False, value, max(1, round(2 * radius)), cv2.LINE_8, shift
            )
    return labels


def refine_with_strokes(
    binary: LabelArray, image: npt.NDArray[np.uint8], labels: LabelArray, reach: float
) -> LabelArray:
    """以笔刷为硬约束，在笔刷附近用 GrabCut 重新分割。

    笔刷周围 ``reach`` 像素内的像素设为「可能天空 / 可能地景」（初值取自动结果），笔刷像素为
    「确定」，其余区域保持自动结果不变。GrabCut 按颜色模型与边缘对比度求最小割：与笔刷颜色
    相近、相连的区域随笔刷一起翻转，边界落在明显的明暗边缘上。

    Args:
        binary: ``(h, w)`` uint8，自动分割结果，1 = 天空。
        image: ``(h, w, 3)`` uint8，拉伸后的显示图（颜色与边缘依据）。
        labels: ``(h, w)`` uint8 约束图，见 :func:`rasterize_strokes`。
        reach: 笔刷影响范围（像素，从笔刷边缘算起）。

    Returns:
        ``(h, w)`` uint8，1 = 天空；笔刷像素一定等于笔刷的类别。
    """
    if binary.shape != labels.shape or image.shape[:2] != binary.shape:
        raise InvalidInputError("蒙版、约束图与图像尺寸不一致")
    stroke = labels != LABEL_NONE
    out = binary.copy()
    if not stroke.any():
        return out
    distance = cv2.distanceTransform((~stroke).astype(np.uint8), cv2.DIST_L2, 5)
    editable = distance <= reach
    sky = binary.astype(bool)
    gc = np.where(sky, cv2.GC_FGD, cv2.GC_BGD).astype(np.uint8)
    gc[editable] = np.where(sky[editable], cv2.GC_PR_FGD, cv2.GC_PR_BGD)
    gc[labels == LABEL_SKY] = cv2.GC_FGD
    gc[labels == LABEL_GROUND] = cv2.GC_BGD

    # 只在可编辑区域的外接框（留出建模用的边距）内计算
    ys, xs = np.nonzero(editable)
    margin = math.ceil(reach / 2) + 4
    y0, y1 = max(0, int(ys.min()) - margin), min(binary.shape[0], int(ys.max()) + margin + 1)
    x0, x1 = max(0, int(xs.min()) - margin), min(binary.shape[1], int(xs.max()) + margin + 1)
    sub = np.ascontiguousarray(gc[y0:y1, x0:x1])
    fg = np.isin(sub, (cv2.GC_FGD, cv2.GC_PR_FGD))
    if fg.sum() >= _GRABCUT_MIN_SAMPLES and (~fg).sum() >= _GRABCUT_MIN_SAMPLES:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(
                np.ascontiguousarray(image[y0:y1, x0:x1]),
                sub,
                (0, 0, 0, 0),  # 以蒙版初始化时矩形不使用
                bgd_model,
                fgd_model,
                _GRABCUT_ITERATIONS,
                cv2.GC_INIT_WITH_MASK,
            )
        except cv2.error:  # 颜色模型无法建立（样本退化）：只施加笔刷本身
            sub = np.ascontiguousarray(gc[y0:y1, x0:x1])
        out[y0:y1, x0:x1] = np.isin(sub, (cv2.GC_FGD, cv2.GC_PR_FGD))
    out[labels == LABEL_SKY] = 1
    out[labels == LABEL_GROUND] = 0
    return out


@dataclass(frozen=True)
class SegmentResult:
    mask: Float32Array
    """``(h, w)`` float32 软蒙版，与输入同分辨率；1 = 天空。"""
    horizon: npt.NDArray[np.int32]
    """``(w,)`` 每列地平线所在行（该行起为地景）；等于 ``h`` 表示该列没有地景。

    这是自动求得的地平线（动态规划结果），不含窄带精修与笔刷修正。"""
    confidence: float
    """0–1：天空 / 地景两类得分的可分程度（Otsu 类间方差占比）。"""
    has_ground: bool
    used_motion: bool
    """是否用了时间活动度（帧数不足时只能用亮度，置信度较低）。"""
    edited_fraction: float = 0.0
    """用户笔刷改变了自动结果的像素占比（工作分辨率下）。"""
    model_disagreement: float = 0.0
    """模型与经典二值结果的分歧面积，不代表真实误差率。"""


def _noise(hp: Float32Array) -> float:
    sample = hp[::4, ::4]
    med = float(np.median(sample))
    return max(float(np.median(np.abs(sample - med))) * _MAD_TO_SIGMA, 1e-9)


def activity(frames: Sequence[Float32Array], *, background_sigma: float = 4.0) -> Float32Array:
    """时间活动度：去背景并按噪声归一化后的帧间标准差。静止像素约为 √2 量级，星点经过处更高。

    Args:
        frames: 未对齐的亮度帧 ``(h, w)`` float32，同尺寸，至少 2 帧。
    """
    if len(frames) < 2:
        raise InvalidInputError("活动度至少需要 2 帧")
    hps = []
    for f in frames:
        hp = f - cv2.GaussianBlur(f, (0, 0), background_sigma)
        hps.append((hp / _noise(hp)).astype(np.float32))
    return np.asarray(np.stack(hps).std(axis=0), dtype=np.float32)


def _otsu(values: Float32Array, bins: int = 256) -> tuple[float, float]:
    """Otsu 阈值与可分程度（类间方差 / 总方差）。"""
    lo, hi = float(np.percentile(values, 0.5)), float(np.percentile(values, 99.5))
    if hi - lo < 1e-9:
        return lo, 0.0
    hist, edges = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    centres = (edges[:-1] + edges[1:]) / 2
    p = hist.astype(np.float64) / max(int(hist.sum()), 1)
    w0 = np.cumsum(p)
    m = np.cumsum(p * centres)
    mt = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 - m) ** 2 / (w0 * (1 - w0))
    between = np.nan_to_num(between)
    k = int(np.argmax(between))
    total = float(np.sum(p * (centres - mt) ** 2))
    return float(centres[k]), float(between[k] / total) if total > 0 else 0.0


def _score(feature: Float32Array) -> tuple[Float32Array, float]:
    """以 Otsu 阈值为零点、两类均值之差的一半为单位，把特征转为「像天空」得分（截断到 ±3）。"""
    threshold, separation = _otsu(feature)
    high = feature[feature > threshold]
    low = feature[feature <= threshold]
    spread = (float(high.mean()) if high.size else threshold) - (
        float(low.mean()) if low.size else threshold
    )
    score = np.clip((feature - threshold) / max(spread / 2, 1e-6), -3.0, 3.0)
    return score.astype(np.float32), separation


def _drop_score(log_brightness: Float32Array, *, star_size: int, smooth: float) -> Float32Array:
    """「突然变暗」得分：像素比其正上方一段（约 1/15 画高）内最亮处暗得越多，越像地景剪影。

    夜空的天光从天顶到地平线通常增亮或缓慢变化（暗角、光污染梯度），地景剪影（山、树、建筑）
    则是突变。先用开运算去掉星点等小亮斑并平滑，再与上方窗口内的最大值比较：渐变在窗口内
    累积很小，剪影下方会出现一条明显的负值带；山体内部离开窗口后趋于中性，由地平线 DP
    统一判为地景。
    """
    k = max(3, star_size) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = np.asarray(cv2.morphologyEx(log_brightness, cv2.MORPH_OPEN, kernel))
    background = np.asarray(cv2.GaussianBlur(background, (0, 0), smooth), dtype=np.float32)
    h, w = background.shape
    window = max(4, h // 15)
    padded = np.vstack([np.full((window, w), -np.inf, dtype=np.float32), background])
    above = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)[:h].max(axis=-1)
    drop = background - above
    margin, unit = 0.1, 0.1  # 容忍 10% 的变暗；每再暗 10% 记 −1
    score: Float32Array = np.clip((drop + margin) / unit, -3.0, 3.0).astype(np.float32)
    return score


def horizon_dp(score: Float32Array, *, max_jump: int, smoothness: float) -> npt.NDArray[np.int32]:
    """动态规划求地平线：每列选行 ``r``（``[0, r)`` 为天空），最大化逐列得分减去跳变惩罚。

    Args:
        score: ``(h, w)``，正值像天空、负值像地景。
        max_jump: 相邻列地平线允许的最大跳变（行）。
        smoothness: 每跳一行的惩罚。
    """
    h, w = score.shape
    cum = np.concatenate([np.zeros((1, w)), np.cumsum(score, axis=0, dtype=np.float64)], axis=0)
    gain = 2.0 * cum - cum[-1]  # gain[r, x] = Σ_{y<r} s − Σ_{y≥r} s，形状 (h+1, w)
    value = gain[:, 0].copy()
    back = np.zeros((w, h + 1), dtype=np.int32)
    rows = np.arange(h + 1)
    for x in range(1, w):
        best = np.full(h + 1, -np.inf)
        arg = np.zeros(h + 1, dtype=np.int32)
        for d in range(-max_jump, max_jump + 1):
            src = rows - d
            ok = (src >= 0) & (src <= h)
            cand = np.full(h + 1, -np.inf)
            cand[ok] = value[src[ok]] - smoothness * abs(d)
            better = cand > best
            best[better] = cand[better]
            arg[better] = src[better]
        back[x] = arg
        value = best + gain[:, x]
    horizon = np.empty(w, dtype=np.int32)
    horizon[-1] = int(np.argmax(value))
    for x in range(w - 1, 0, -1):
        horizon[x - 1] = back[x, horizon[x]]
    return horizon


def guided_filter(
    guide: Float32Array, src: Float32Array, radius: int, eps: float = 1e-3
) -> Float32Array:
    """导向滤波（He et al.）：让 ``src`` 的边缘贴合 ``guide`` 的边缘。"""
    size = (2 * radius + 1, 2 * radius + 1)

    def box(a: Float32Array) -> Float32Array:
        return np.asarray(cv2.boxFilter(a, -1, size), dtype=np.float32)

    mean_i, mean_p = box(guide), box(src)
    var_i = box(guide * guide) - mean_i * mean_i
    cov_ip = box(guide * src) - mean_i * mean_p
    a = (cov_ip / (var_i + eps)).astype(np.float32)
    b = (mean_p - a * mean_i).astype(np.float32)
    return box(a) * guide + box(b)


def _remove_specks(binary: npt.NDArray[np.uint8], min_area: int) -> npt.NDArray[np.uint8]:
    """去掉面积小于 ``min_area`` 的天空 / 地景碎块（各自翻转为另一类）。"""
    out = binary.copy()
    for value in (1, 0):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (out == value).astype(np.uint8), connectivity=8
        )
        small = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < min_area) + 1
        if small.size:
            out[np.isin(labels, small)] = 1 - value
    return out


def _guide_image(gray: Float32Array, color: Float32Array | None) -> npt.NDArray[np.uint8]:
    """GrabCut 用的 8 位三通道显示图：有颜色时用颜色，否则把亮度复制成三通道。"""
    params = stretch_params(gray)
    if color is None:
        view = np.repeat(params.apply(gray)[..., None], 3, axis=2)
    else:
        view = params.apply(color)
    return np.asarray(np.clip(view * 255.0 + 0.5, 0, 255), dtype=np.uint8)


def segment_sky(
    frames: Sequence[Float32Array],
    *,
    work_width: int = 768,
    edge_radius: int | None = None,
    strokes: Sequence[Stroke] = (),
    stroke_reach: float = 0.1,
    color: Float32Array | None = None,
    sky_probability: Float32Array | None = None,
) -> SegmentResult:
    """由一组未对齐的亮度帧分割天空与地景。

    Args:
        frames: ``(h, w)`` float32 线性亮度（代理分辨率），固定机位、同尺寸。
        work_width: 计算特征与地平线时缩小到的宽度。
        edge_radius: 导向滤波半径（输入分辨率像素）；默认约为宽度的 1/400。
        strokes: 用户笔刷（硬约束），见 :func:`refine_with_strokes`。
        stroke_reach: 笔刷影响范围，占图像宽度的比例。
        color: ``(h, w, 3)`` float32 线性 RGB（如各帧平均），笔刷精修时作为颜色依据；
            缺省时只用亮度。
        sky_probability: 可选的 ``(H, W)`` float32 模型天空概率，任意代理尺寸。
            模型占 80%，经典结果占 20%；保留模型的非单地平线结构与树缝，笔刷仍为硬约束。

    Returns:
        :class:`SegmentResult`，蒙版与输入同分辨率。
    """
    if not frames:
        raise InvalidInputError("天地分离需要至少一帧")
    h, w = frames[0].shape
    if color is not None and color.shape != (h, w, 3):
        raise InvalidInputError("颜色图应为 (h, w, 3)，且与亮度帧同尺寸")
    if stroke_reach < 0:
        raise InvalidInputError("笔刷影响范围不能为负")
    if sky_probability is not None and (
        sky_probability.ndim != 2
        or not sky_probability.size
        or not np.isfinite(sky_probability).all()
        or float(sky_probability.min()) < 0
        or float(sky_probability.max()) > 1
    ):
        raise InvalidInputError("模型天空概率必须是有限值的二维 0–1 数组")
    scale = min(1.0, work_width / w)
    size = (max(16, round(w * scale)), max(16, round(h * scale)))
    small = [
        np.asarray(cv2.resize(f, size, interpolation=cv2.INTER_AREA), dtype=np.float32)
        for f in frames
    ]
    sh, sw = small[0].shape
    smooth = max(2.0, sw / 120)

    used_motion = len(small) >= _MIN_FRAMES
    median_small = np.median(np.stack(small), axis=0).astype(np.float32)
    brightness = np.log(median_small + 1e-4).astype(np.float32)
    bright_score = _drop_score(brightness, star_size=round(sw / 50), smooth=smooth / 2)
    _, bright_sep = _otsu(brightness)
    if used_motion:
        motion = np.log(activity(small) + 1e-3).astype(np.float32)
        # 星轨之间（尤其天极附近星点几乎不动处）活动度有空隙：灰度闭运算填平空隙，边界基本不动
        k = max(3, round(sw / 40)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        motion = np.asarray(cv2.morphologyEx(motion, cv2.MORPH_CLOSE, kernel), dtype=np.float32)
        motion_score, separation = _score(
            np.asarray(cv2.GaussianBlur(motion, (0, 0), smooth), dtype=np.float32)
        )
        # 有星点移动处必为天空；看不到星的地方（地平线附近的雾、光污染）由亮度判断：
        # 天光越近地平线越亮，碰到地景剪影才突然变暗。两者取大，地景需同时「不动且变暗」。
        score = np.maximum(motion_score, bright_score)
    else:  # 帧数不足：只能用亮度，置信度低
        score, separation = bright_score, bright_sep
    prior = np.linspace(0.3, -0.3, sh, dtype=np.float32)[:, None]  # 天空在上方的弱先验
    score = (score + prior).astype(np.float32)

    horizon_small = horizon_dp(score, max_jump=max(2, sh // 25), smoothness=0.5)
    rows = np.arange(sh)[:, None]
    dp_sky = rows < horizon_small[None, :]
    band = max(3, sh // 30)
    in_band = np.abs(rows - horizon_small[None, :]) < band
    binary = np.where(in_band, score > 0, dp_sky).astype(np.uint8)
    min_area = max(16, (sw * sh) // 2000)
    binary = _remove_specks(binary, min_area=min_area)
    model_disagreement = 0.0
    if sky_probability is not None:
        probability = np.asarray(cv2.resize(sky_probability, size), dtype=np.float32)
        model_disagreement = float(np.mean((probability >= 0.5) != (binary > 0)))
        # 不再强制每列只有一个地平线，也不清除模型给出的树缝 / 天空小孔。
        binary = (0.8 * probability + 0.2 * binary >= 0.5).astype(np.uint8)
        separation = float(np.mean(np.abs(probability - 0.5)) * 2)

    edited_fraction = 0.0
    ground_strokes = False
    if strokes:
        labels_small = rasterize_strokes(strokes, sw, sh)
        ground_strokes = bool((labels_small == LABEL_GROUND).any())
        if (labels_small != LABEL_NONE).any():
            small_color = (
                None
                if color is None
                else np.asarray(cv2.resize(color, size, interpolation=cv2.INTER_AREA), np.float32)
            )
            auto = binary
            binary = refine_with_strokes(
                auto, _guide_image(median_small, small_color), labels_small, stroke_reach * sw
            )
            if sky_probability is None:
                binary = _remove_specks(binary, min_area=min_area)
            binary[labels_small == LABEL_SKY] = 1  # 去碎块不能推翻笔刷
            binary[labels_small == LABEL_GROUND] = 0
            edited_fraction = float(np.mean(binary != auto))

    ground_fraction = 1.0 - float(binary.mean())
    if ground_fraction < _NO_GROUND_FRACTION and not ground_strokes:
        return SegmentResult(
            mask=np.ones((h, w), dtype=np.float32),
            horizon=np.full(w, h, dtype=np.int32),
            confidence=separation,
            has_ground=False,
            used_motion=used_motion,
            edited_fraction=edited_fraction,
            model_disagreement=model_disagreement,
        )

    coarse = np.asarray(
        cv2.resize(binary.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )
    median = np.median(np.stack(frames), axis=0).astype(np.float32)
    guide = stretch_params(median).apply(median)
    radius = edge_radius if edge_radius is not None else max(2, round(w / 400))
    soft = np.clip(guided_filter(guide, coarse, radius), 0.0, 1.0).astype(np.float32)
    if strokes:  # 笔刷是硬约束：软化后仍保持笔刷处的类别
        labels = rasterize_strokes(strokes, w, h)
        soft[labels == LABEL_SKY] = 1.0
        soft[labels == LABEL_GROUND] = 0.0

    xs = np.clip(((np.arange(w) + 0.5) * sw / w - 0.5).round().astype(np.intp), 0, sw - 1)
    horizon = np.minimum(np.round(horizon_small[xs] / scale), h).astype(np.int32)
    return SegmentResult(
        mask=soft,
        horizon=horizon,
        confidence=separation,
        has_ground=True,
        used_motion=used_motion,
        edited_fraction=edited_fraction,
        model_disagreement=model_disagreement,
    )


def mask_rows(
    mask: Float32Array, full_width: int, full_height: int, y0: int, y1: int
) -> Float32Array:
    """把（代理分辨率的）蒙版双线性上采样到全分辨率的 ``[y0, y1)`` 行。

    Returns:
        ``(y1 - y0, full_width)`` float32。
    """
    mh, mw = mask.shape
    xs = ((np.arange(full_width, dtype=np.float32) + 0.5) * (mw / full_width) - 0.5).clip(0, mw - 1)
    ys = ((np.arange(y0, y1, dtype=np.float32) + 0.5) * (mh / full_height) - 0.5).clip(0, mh - 1)
    map_x = np.broadcast_to(xs[None, :], (y1 - y0, full_width)).astype(np.float32)
    map_y = np.broadcast_to(ys[:, None], (y1 - y0, full_width)).astype(np.float32)
    return np.asarray(cv2.remap(mask, map_x, map_y, cv2.INTER_LINEAR), dtype=np.float32)


_REMAP_COLS = 4096


def sample_mask(
    mask: Float32Array,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    full_width: int,
    full_height: int,
    *,
    replicate: bool = False,
) -> Float32Array:
    """在全分辨率坐标 ``(x, y)`` 处双线性采样蒙版；画面外为 0。``x`` / ``y`` 可为任意形状。

    ``replicate=True`` 时画面外按边缘值延伸：调用方已自行判断「是否在画面内」，避免画面边缘
    半个蒙版像素内与 0 插值成一圈假地景。
    """
    mh, mw = mask.shape
    xs = np.asarray(x, dtype=np.float32)
    ys = np.asarray(y, dtype=np.float32)
    shape = xs.shape
    n = xs.size
    # cv2.remap 要求映射的宽、高都小于 32767：把坐标排成宽度不超过 _REMAP_COLS 的二维表
    cols = max(1, min(n, _REMAP_COLS))
    rows = -(-n // cols)
    pad = rows * cols - n

    def grid(v: npt.NDArray[np.float32], scale: float) -> npt.NDArray[np.float32]:
        m = np.nan_to_num((v.ravel() + 0.5) * scale - 0.5, nan=-1e6)
        return np.pad(m, (0, pad), constant_values=-1e6).reshape(rows, cols).astype(np.float32)

    mx, my = grid(xs, mw / full_width), grid(ys, mh / full_height)
    border = cv2.BORDER_REPLICATE if replicate else cv2.BORDER_CONSTANT
    out = cv2.remap(mask, mx, my, cv2.INTER_LINEAR, borderMode=border, borderValue=0)
    return np.asarray(out, dtype=np.float32).ravel()[:n].reshape(shape)


def erode_sky(mask: Float32Array, pixels: float) -> Float32Array:
    """把天空一侧向内收缩约 ``pixels`` 像素（蒙版分辨率），用于合成时防亮边。"""
    k = max(0, math.ceil(pixels))
    if k == 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return np.asarray(cv2.erode(mask, kernel), dtype=np.float32)


def erode_sky_fractional(mask: Float32Array, pixels: float) -> Float32Array:
    """按相邻整数腐蚀结果插值，避免全分辨率内缩量被向上取整为整颗代理像素。

    Args:
        mask: (H, W) float32，1 为天空，0 为地景。
        pixels: 非负有限数，蒙版分辨率的像素数。
    """
    if not math.isfinite(pixels) or pixels < 0:
        raise InvalidInputError("内缩距离必须是非负有限数")
    lower = math.floor(pixels)
    fraction = pixels - lower
    lo = erode_sky(mask, lower)
    if fraction == 0:
        return lo
    hi = erode_sky(mask, lower + 1)
    return np.asarray(lo + np.float32(fraction) * (hi - lo), dtype=np.float32)
