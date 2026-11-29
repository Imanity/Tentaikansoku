"""星点匹配：三角形不变量初配 + RANSAC 单应 + 最近邻扩充（algorithms.md §6.1）。

三角形不变量（边长比）对旋转、平移、缩放不变；广角镜头下局部三角形近似相似，容差内仍能匹配。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

Float64Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

_MIN_PAIRS = 6


@dataclass(frozen=True)
class MatchResult:
    """匹配结果：``src[src_idx[k]]`` 对应 ``dst[dst_idx[k]]``。"""

    src_idx: IntArray
    dst_idx: IntArray
    homography: Float64Array
    """src → dst 的单应（初配模型，广角下只是近似）。"""

    def __len__(self) -> int:
        return int(self.src_idx.size)


def _triangles(points: Float64Array, neighbors: int) -> tuple[IntArray, Float64Array]:
    """以每个点及其近邻构造三角形。

    Returns:
        ``(vertices, invariants)``：顶点按「对边由短到长」排序，``(T, 3)``；
        不变量为 ``(L2/L1, L1/L0)``，``(T, 2)``。
    """
    n = len(points)
    k = min(neighbors, n - 1)
    if k < 2:
        return np.empty((0, 3), dtype=np.intp), np.empty((0, 2))
    _, nn = cKDTree(points).query(points, k=k + 1)
    tris = {
        tuple(sorted((i, int(a), int(b)))) for i in range(n) for a, b in combinations(nn[i, 1:], 2)
    }
    tri = np.array(sorted(tris), dtype=np.intp)
    p = points[tri]  # (T, 3, 2)
    # 顶点 v 的对边长度
    opposite = np.stack(
        [
            np.linalg.norm(p[:, 1] - p[:, 2], axis=1),
            np.linalg.norm(p[:, 0] - p[:, 2], axis=1),
            np.linalg.norm(p[:, 0] - p[:, 1], axis=1),
        ],
        axis=1,
    )
    order = np.argsort(opposite, axis=1)
    sides = np.take_along_axis(opposite, order, axis=1)
    vertices = np.take_along_axis(tri, order, axis=1)
    valid = sides[:, 0] > 1e-6
    inv = np.stack(
        [sides[:, 2] / np.maximum(sides[:, 1], 1e-9), sides[:, 1] / np.maximum(sides[:, 0], 1e-9)],
        axis=1,
    )
    return vertices[valid], inv[valid]


def match_stars(
    src: Float64Array,
    dst: Float64Array,
    *,
    n_bright: int = 60,
    neighbors: int = 5,
    tolerance: float = 0.015,
    ransac_px: float = 4.0,
    refine_radius: float = 6.0,
    max_points: int = 1000,
) -> MatchResult | None:
    """在两组星点（按亮度降序）之间建立对应。

    Args:
        src, dst: ``(N, 2)`` 像素坐标 ``(x, y)``，按亮度降序。
        n_bright: 参与三角形初配的最亮星数。
        tolerance: 三角形不变量的匹配容差。
        ransac_px: RANSAC 内点阈值（像素）。
        refine_radius: 用初配单应扩充匹配时的最近邻搜索半径（像素）。
        max_points: 扩充阶段最多使用的星数。

    Returns:
        匹配结果；对应点少于 6 对时返回 ``None``。
    """
    src = np.asarray(src, dtype=np.float64)[:max_points]
    dst = np.asarray(dst, dtype=np.float64)[:max_points]
    if len(src) < 4 or len(dst) < 4:
        return None
    sv, si = _triangles(src[:n_bright], neighbors)
    dv, di = _triangles(dst[:n_bright], neighbors)
    if len(si) == 0 or len(di) == 0:
        return None

    votes = np.zeros((min(n_bright, len(src)), min(n_bright, len(dst))), dtype=np.int32)
    hits = cKDTree(di).query_ball_point(si, r=tolerance)
    t_idx = np.array([t for t, cands in enumerate(hits) for _ in cands], dtype=np.intp)
    c_idx = np.array([c for cands in hits for c in cands], dtype=np.intp)
    if t_idx.size == 0:
        return None
    # 每对相似三角形为 3 组顶点对应各投一票
    np.add.at(votes, (sv[t_idx].ravel(), dv[c_idx].ravel()), 1)
    best_dst = votes.argmax(axis=1)
    best_src = votes.argmax(axis=0)
    a = np.arange(votes.shape[0])
    keep = (votes[a, best_dst] >= 2) & (best_src[best_dst] == a)
    a, b = a[keep], best_dst[keep]
    if a.size < 4:
        return None

    h, mask = cv2.findHomography(src[a], dst[b], cv2.RANSAC, ransac_px)
    if h is None or int(mask.sum()) < 4:
        return None

    # 用初配模型在全部星点中找最近邻（互为最近），再用 RANSAC 重估
    tree = cKDTree(dst)
    for radius in (refine_radius, ransac_px):
        proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), h).reshape(-1, 2)
        dist, idx = tree.query(proj, distance_upper_bound=radius)
        ok = np.isfinite(dist)
        s_idx, d_idx = np.flatnonzero(ok), idx[ok]
        # 一个目标星只保留最近的那个源
        order = np.argsort(dist[ok])
        _, first = np.unique(d_idx[order], return_index=True)
        chosen = order[first]
        s_idx, d_idx = s_idx[chosen], d_idx[chosen]
        if s_idx.size < _MIN_PAIRS:
            return None
        h_new, mask = cv2.findHomography(src[s_idx], dst[d_idx], cv2.RANSAC, ransac_px)
        if h_new is None:
            return None
        h = h_new
    inl = mask.ravel().astype(bool)
    if int(inl.sum()) < _MIN_PAIRS:
        return None
    return MatchResult(
        src_idx=s_idx[inl].astype(np.intp),
        dst_idx=d_idx[inl].astype(np.intp),
        homography=np.asarray(h, dtype=np.float64),
    )
