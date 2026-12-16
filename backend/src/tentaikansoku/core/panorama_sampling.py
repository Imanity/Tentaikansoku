"""不读取RGB误差的宏块均衡取样；每对预算有界，记录未抽足的格。"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError


def background_candidate_grid(
    width: int, height: int, proxy_width: int, proxy_height: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """生成72×56网格及距图边4 / 8 / 16代理像素的补点线。

    Args:
        width: 原生相机宽，像素。
        height: 原生相机高，像素。
        proxy_width: 代理图宽，像素。
        proxy_height: 代理图高，像素。

    Returns:
        两个(Hgrid,Wgrid) float32原生像素中心坐标；单轴最多78 / 62点。
    """
    if min(width, height, proxy_width, proxy_height) < 1:
        raise InvalidInputError("候选网格尺寸必须为正")
    x = np.unique(
        np.clip(
            np.r_[
                np.linspace(0, width - 1, 72),
                (np.r_[4, 8, 16, proxy_width - 5, proxy_width - 9, proxy_width - 17] + 0.5)
                * width
                / proxy_width
                - 0.5,
            ],
            0,
            width - 1,
        )
    )
    y = np.unique(
        np.clip(
            np.r_[
                np.linspace(0, height - 1, 56),
                (np.r_[4, 8, 16, proxy_height - 5, proxy_height - 9, proxy_height - 17] + 0.5)
                * height
                / proxy_height
                - 0.5,
            ],
            0,
            height - 1,
        )
    )
    xx, yy = np.meshgrid(x, y)
    return xx.astype(np.float32), yy.astype(np.float32)


def safe_background_mask(
    sky: npt.NDArray[np.float32], proxy_width: int, proxy_height: int
) -> npt.NDArray[np.float32]:
    """排除中值 / 双线性取样足迹触及非天空或图外的候选中心。

    Args:
        sky: (Hmask,Wmask) float32，1为天空。
        proxy_width: 用于取样的最小代理宽，像素。
        proxy_height: 用于取样的最小代理高，像素。

    Returns:
        (Hmask,Wmask) float32二值安全区域，保守预留至少3代理像素足迹。
    """
    if (
        sky.ndim != 2
        or not sky.size
        or not np.isfinite(sky).all()
        or min(proxy_width, proxy_height) < 1
    ):
        raise InvalidInputError("安全天空蒙版或代理尺寸不合法")
    radius = max(1, int(np.ceil(3 * max(sky.shape[1] / proxy_width, sky.shape[0] / proxy_height))))
    return np.asarray(
        cv2.erode(
            (sky > 0.95).astype(np.float32),
            np.ones((2 * radius + 1, 2 * radius + 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ),
        dtype=np.float32,
    )


@dataclass(frozen=True)
class SamplingCell:
    longitude: int
    latitude: int
    validation: bool
    available: int
    selected: int


@dataclass(frozen=True)
class SamplingBoundary:
    role: int
    side: int
    observed: int
    available: int
    selected: int
    available_blocks: int | None = None


@dataclass(frozen=True)
class BackgroundSamplingReport:
    cells: tuple[SamplingCell, ...]
    boundaries: tuple[SamplingBoundary, ...]
    candidates: int
    selected: int
    training: int
    validation: int


@dataclass(frozen=True)
class BackgroundSamplingSelection:
    indices: npt.NDArray[np.int64]
    report: BackgroundSamplingReport


def _distance(
    points: npt.NDArray[np.float32], point: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    return np.asarray(
        np.minimum(
            np.abs(points[:, :2] - point[:2]).max(axis=1),
            np.abs(points[:, 2:] - point[2:]).max(axis=1),
        ),
        dtype=np.float32,
    )


def _spread_order(
    points: npt.NDArray[np.float32],
    ids: npt.NDArray[np.int64],
    cap: int,
    spacing: float,
    edge: npt.NDArray[np.bool_],
    check: Callable[[], None],
) -> list[int]:
    # 排序与RGB无关，同位置只保留一个；优先边缘种子后逐次选最远点。
    values = points[ids]
    order = np.lexsort((values[:, 3], values[:, 2], values[:, 1], values[:, 0]))
    ids = ids[order]
    first = np.flatnonzero(edge[ids])
    index = int(first[0]) if len(first) else 0
    distance = np.full(len(ids), np.inf, np.float32)
    result = []
    for k in range(min(cap, len(ids))):
        if k % 16 == 0:
            check()
        if k and (distance[index] < spacing or distance[index] <= 0):
            break
        selected = int(ids[index])
        result.append(selected)
        distance = np.minimum(distance, _distance(points[ids], points[selected]))
        distance[index] = -1
        index = int(np.argmax(distance))
    return result


def balanced_background_samples(
    positions: npt.NDArray[np.float32],
    blocks: npt.NDArray[np.int32],
    validation: npt.NDArray[np.bool_],
    *,
    cap: int = 256,
    edge_tags: npt.NDArray[np.uint8] | None = None,
    min_distance: float = 6,
    check: Callable[[], None] = lambda: None,
) -> BackgroundSamplingSelection:
    """按宏块均衡选取候选点，训练 / 留出身份保持不变。

    Args:
        positions: (N,4) float32，源 / 目标代理像素坐标；仅用几何选择。
        blocks: (N,2) int32内部天球格ID，同格须具有同一训练 / 留出身份。
        validation: (N,) bool，预先确定的留出身份。
        cap: 每对总点数预算，1–256。
        edge_tags: 可选(N,2) uint8源 / 目标边缘位标记。
        min_distance: 两个相机中各自的最小Chebyshev距离；代理像素单位。
        check: 有界循环的取消检查。

    Returns:
        至多cap个不重复索引与完整候选格 / 边缘支持清单。留出尽量每格6点，
        训练按格轮转，通常各占一半；预算允许时训练至少30、留出至少8。
    """
    n = len(positions)
    if (
        positions.shape != (n, 4)
        or blocks.shape != (n, 2)
        or validation.shape != (n,)
        or validation.dtype.kind != "b"
        or blocks.dtype.kind not in "iu"
        or not np.isfinite(positions).all()
        or not 1 <= cap <= 256
        or not np.isfinite(min_distance)
        or min_distance < 0
        or (
            edge_tags is not None
            and (edge_tags.shape != (n, 2) or edge_tags.dtype.kind not in "iu")
        )
    ):
        raise InvalidInputError("宏块取样的坐标、身份或预算不合法")
    check()
    keys, groups = np.unique(blocks, axis=0, return_inverse=True)
    near_edge = np.any(edge_tags != 0, axis=1) if edge_tags is not None else np.zeros(n, bool)
    pools: list[list[int]] = []
    kinds = []
    available = []
    for group in range(len(keys)):
        ids = np.flatnonzero(groups == group).astype(np.int64)
        kind = bool(validation[ids[0]])
        if np.any(validation[ids] != kind):
            raise InvalidInputError("同一天球宏块混入训练与留出")
        kinds.append(kind)
        available.append(len(ids))
        pools.append(_spread_order(positions, ids, cap, min_distance, near_edge, check))
    # 宏块间也按最远方向轮转，紧预算下避免只留下行序开头的格。
    group_positions = np.tile(keys.astype(np.float32), (1, 2))
    group_edge = np.array([bool(np.any(near_edge[groups == g])) for g in range(len(keys))])
    ordering = (
        _spread_order(
            group_positions, np.arange(len(keys), dtype=np.int64), len(keys), 0, group_edge, check
        )
        if len(keys)
        else []
    )
    cursor = np.zeros(len(keys), np.int64)
    counts = np.zeros(len(keys), np.int64)
    chosen: list[int] = []
    nearest = np.full(n, np.inf, np.float32)

    def add_index(index: int) -> bool:
        if nearest[index] < max(min_distance, 1e-8):
            return False
        chosen.append(index)
        counts[groups[index]] += 1
        np.minimum(nearest, _distance(positions, positions[index]), out=nearest)
        return True

    def add(group: int) -> bool:
        while cursor[group] < len(pools[group]):
            index = pools[group][int(cursor[group])]
            cursor[group] += 1
            if add_index(index):
                return True
        return False

    training_goal = min(
        int((~validation).sum()), max(30, cap // 2), max(0, cap - min(8, int(validation.sum())))
    )
    held_goal = min(int(validation.sum()), cap - training_goal)
    held_groups = [g for g in ordering if kinds[g]]
    train_groups = [g for g in ordering if not kinds[g]]
    for group in held_groups:
        if len(pools[group]) < 6:
            continue
        while counts[group] < 6 and len(chosen) < held_goal:
            if not add(group):
                break
    for group in held_groups:
        if not counts[group] and len(chosen) < held_goal:
            add(group)
    # 先保住宏块支持，再把剩余留出名额用于有跨格候选的稀疏边缘。
    # 只按几何 / 身份分配，不读取RGB；不足不改成训练点补数。
    if edge_tags is not None:
        edge_targets = []
        for role in (0, 1):
            for side in range(5):
                marked = validation & ((edge_tags[:, role] & (1 << side)) != 0)
                ids = np.flatnonzero(marked).astype(np.int64)
                if len(ids) >= 6 and len(np.unique(groups[ids])) >= 2:
                    values = positions[ids]
                    order = np.lexsort((values[:, 3], values[:, 2], values[:, 1], values[:, 0]))
                    edge_targets.append((len(ids), role, side, ids[order], marked))
        for _, _, _, ids, marked in sorted(edge_targets, key=lambda item: item[:3]):
            while len(chosen) < held_goal:
                check()
                selected = np.asarray(chosen, np.int64)
                current = selected[marked[selected]]
                covered = np.unique(groups[current])
                if len(current) >= 6 and len(covered) >= 2:
                    break
                candidates = ids[nearest[ids] >= max(min_distance, 1e-8)]
                if len(covered) < 2:
                    candidates = candidates[~np.isin(groups[candidates], covered)]
                if not len(candidates):
                    break
                add_index(int(candidates[np.argmax(nearest[candidates])]))
    while len(chosen) < held_goal:
        previous = len(chosen)
        for group in held_groups:
            if len(chosen) < held_goal:
                add(group)
        if previous == len(chosen):
            break
    goal = len(chosen) + training_goal
    while len(chosen) < goal:
        check()
        previous = len(chosen)
        for group in train_groups:
            if len(chosen) < goal:
                add(group)
        if previous == len(chosen):
            break
    while len(chosen) < min(cap, n):
        check()
        previous = len(chosen)
        for group in ordering:
            if len(chosen) < cap:
                add(group)
        if previous == len(chosen):
            break
    take = np.sort(np.asarray(chosen, np.int64))
    cells = tuple(
        SamplingCell(int(key[0]), int(key[1]), kinds[g], available[g], int(counts[g]))
        for g, key in enumerate(keys)
    )
    boundaries = []
    if edge_tags is not None:
        for role in (0, 1):
            for side in range(5):
                marked = (edge_tags[:, role] & (1 << side)) != 0
                boundaries.append(
                    SamplingBoundary(
                        role,
                        side,
                        int(marked.sum()),
                        int(np.count_nonzero(marked & validation)),
                        int(np.count_nonzero(marked[take] & validation[take])),
                        len(np.unique(groups[marked & validation])),
                    )
                )
    held_count = int(validation[take].sum())
    return BackgroundSamplingSelection(
        take,
        BackgroundSamplingReport(
            cells, tuple(boundaries), n, len(take), len(take) - held_count, held_count
        ),
    )
