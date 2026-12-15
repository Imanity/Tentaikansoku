"""单源天空的有界图割接缝：只改来源，不混合或修改颜色。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from tentaikansoku.core.errors import InvalidInputError

F32 = npt.NDArray[np.float32]
B8 = npt.NDArray[np.bool_]
I32 = npt.NDArray[np.int32]


@dataclass(frozen=True)
class SeamSource:
    """单源代理：RGB(H,W,3) float32、有效性(H,W) bool与几何质量分数。"""

    image: F32
    valid: B8
    score: F32


@dataclass(frozen=True)
class SeamCut:
    """仅包含单源标签的结果与图割能量诊断。"""

    labels: I32
    changed: int = 0
    before: float = 0
    after: float = 0
    budget_limited: bool = False


def _star_cost(image: F32) -> F32:
    light = np.max(image, axis=2)
    peak = np.maximum(light - cv2.GaussianBlur(light, (0, 0), 1.2), 0)
    return np.asarray(cv2.dilate(peak, np.ones((3, 3), np.uint8)), dtype=np.float32)


def optimize_pair_seam(
    source_a: SeamSource,
    source_b: SeamSource,
    labels: I32,
    ids: tuple[int, int],
    reference_score: F32,
    *,
    check: Callable[[], None],
    band: int = 20,
    quality_margin: float = 0.06,
) -> SeamCut:
    """在两个相邻来源交界的窄带中寻找颜色差小、避开亮星的单源接缝。

    Args:
        source_a: 第一来源的代理图、有效性和分数。
        source_b: 第二来源，数组形状与第一来源相同。
        labels: (H,W) int32现有单源标签，-1为缺失。
        ids: 对应两个来源的不同非负ID。
        reference_score: (H,W) float32几何择优分数上界。
        check: 取消检查。
        band: 搜索现有边界两侧最多多少代理像素。
        quality_margin: 允许相对几何择优分数的最大下降。

    Returns:
        标签和能量。覆盖、其他来源及没有改善的接缝保持原值，不修改RGB。
    """
    shape = labels.shape
    if (
        labels.ndim != 2
        or max(shape) > 1600
        or labels.size > 1_500_000
        or min(shape) < 2
        or ids[0] == ids[1]
        or min(ids) < 0
        or band < 1
        or quality_margin <= 0
        or reference_score.shape != shape
    ):
        raise InvalidInputError("图割接缝的标签、尺寸或质量约束不合法")
    for source in (source_a, source_b):
        if (
            source.image.shape != (*shape, 3)
            or source.valid.shape != shape
            or source.score.shape != shape
            or not np.isfinite(source.image).all()
        ):
            raise InvalidInputError("图割接缝的代理图或有效性不合法")
    check()
    own_a, own_b = labels == ids[0], labels == ids[1]
    if not own_a.any() or not own_b.any():
        return SeamCut(labels.copy())
    domain = own_a | own_b
    boundary = (own_a & (cv2.dilate(own_b.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)) | (
        own_b & (cv2.dilate(own_a.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    )
    if not boundary.any():
        return SeamCut(labels.copy())
    distance = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 3)
    third = cv2.dilate((~domain).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    allowed_a = source_a.valid & (source_a.score >= reference_score - quality_margin)
    allowed_b = source_b.valid & (source_b.score >= reference_score - quality_margin)
    movable = domain & (distance <= band) & ~third & allowed_a & allowed_b
    if int(movable.sum()) < 8:
        return SeamCut(labels.copy())
    region = (cv2.dilate(movable.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & domain
    node = np.full(shape, -1, np.int32)
    count = int(region.sum())
    if count > 100_000:
        return SeamCut(labels.copy(), budget_limited=True)
    node[region] = np.arange(count, dtype=np.int32)
    fixed = region & ~movable
    cost_a, cost_b = (
        np.clip(
            np.subtract(
                reference_score,
                s.score,
                out=np.ones(shape, np.float32),
                where=np.isfinite(reference_score) & np.isfinite(s.score),
            ),
            0,
            1,
        )
        * (0.002 * 640 / max(shape))
        for s in (source_a, source_b)
    )
    # 以严格大于所有相邻边和软一元项的单点代价固定内侧、无效区和三方交点。
    unary_a = np.where((fixed & own_b) | ~allowed_a, 1.0, cost_a)[region]
    unary_b = np.where((fixed & own_a) | ~allowed_b, 1.0, cost_b)[region]
    difference = np.mean(np.abs(source_a.image - source_b.image), axis=2)
    smooth_a = cv2.GaussianBlur(source_a.image, (0, 0), 1.5)
    smooth_b = cv2.GaussianBlur(source_b.image, (0, 0), 1.5)
    difference = 0.5 * difference + 0.5 * np.mean(np.abs(smooth_a - smooth_b), axis=2)
    penalty = difference + 2 * np.maximum(_star_cost(source_a.image), _star_cost(source_b.image))
    starts, ends, weights = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        if dx < 0:
            ys, xs = slice(0, shape[0] - dy), slice(1, shape[1])
            yt, xt = slice(dy, shape[0]), slice(0, shape[1] - 1)
        else:
            ys, xs = slice(0, shape[0] - dy), slice(0, shape[1] - dx)
            yt, xt = slice(dy, shape[0]), slice(dx, shape[1])
        keep = region[ys, xs] & region[yt, xt]
        starts.append(node[ys, xs][keep])
        ends.append(node[yt, xt][keep])
        weights.append(
            np.minimum(0.05, 1e-5 + penalty[ys, xs][keep] + penalty[yt, xt][keep])
            / np.hypot(dy, dx)
        )
    start, end, weight = (np.concatenate(items) for items in (starts, ends, weights))
    indexes = np.arange(count, dtype=np.int32)
    row = np.r_[start, end, np.full(count, count), indexes]
    col = np.r_[end, start, indexes, np.full(count, count + 1)]
    capacity = np.maximum(1, np.rint(np.r_[weight, weight, unary_b, unary_a] * 1_000_000)).astype(
        np.int64
    )
    graph = coo_matrix((capacity, (row, col)), shape=(count + 2, count + 2)).tocsr()
    check()
    flow = maximum_flow(graph, count, count + 1)
    check()
    residual = graph - flow.flow
    residual.data = (residual.data > 0).astype(np.int64)
    residual.eliminate_zeros()
    reached = breadth_first_order(residual, count, directed=True, return_predecessors=False)
    choose_a = np.zeros(count + 2, bool)
    choose_a[reached] = True
    choice = choose_a[:count]
    previous = own_a[region]

    def energy(state: B8) -> float:
        return float(
            np.where(state, unary_a, unary_b).sum() + weight[state[start] != state[end]].sum()
        )

    before, after = energy(previous), energy(choice)
    if after >= before - 1e-7:
        return SeamCut(labels.copy(), 0, before, before)
    result = labels.copy()
    result[region] = np.where(choice, ids[0], ids[1])
    return SeamCut(result, int(np.count_nonzero(result != labels)), before, after)
