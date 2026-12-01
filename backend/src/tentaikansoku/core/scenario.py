"""场景识别（PRE-09，algorithms.md §4）：固定机位 / 赤道仪跟踪 / 全景。

线索（代理分辨率与星表，对齐之前就能判断）：

- **星点运动**：相邻帧最亮的一批星做最近邻匹配，位移中位数。固定机位下星随周日运动移动；
  跟踪拍摄时几乎不动；
- **地景运动**：首尾两帧画面下部一带的互相关平移。固定机位下不动；跟踪时地景随相机转动而移动；
- **大幅跳变**：相邻帧整幅画面的平移超过画宽的一定比例（或几乎不相关）→ 全景的不同面板。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

ScenarioKind = Literal["fixed", "tracking", "panorama", "unknown"]

# 相邻帧星点位移中位数：低于「静止」阈值视为星不动，高于「移动」阈值视为星在动。
# 按画宽的比例（固定机位 14mm、30 秒间隔在 7000 宽画面上约 2–6 像素），并有绝对下限（定位噪声）
_STAR_STATIC = (0.5, 0.00015)  # (像素下限, 画宽比例)
_STAR_MOVING = (1.0, 0.0004)
_GROUND_MOVING = 0.004  # 地景平移超过画宽的这个比例视为地景移动
_GROUND_STATIC = 0.001
_PANEL_JUMP = 0.15  # 相邻帧整幅平移超过画宽的这个比例视为换了面板
_MIN_RESPONSE = 0.2


@dataclass(frozen=True)
class ScenarioEvidence:
    """各线索的测量值（全分辨率像素，``None`` 表示无法测量）。"""

    width: int
    star_motion_px: float | None = None
    ground_shift_px: float | None = None
    ground_response: float | None = None
    panel_jumps: int = 0
    pairs: int = 0


@dataclass(frozen=True)
class ScenarioGuess:
    kind: ScenarioKind
    confidence: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


def star_motion(
    a: npt.NDArray[np.floating], b: npt.NDArray[np.floating], *, max_distance: float
) -> float | None:
    """两帧星表（``(N, 2)`` 全分辨率坐标，按亮度排好）最近邻匹配的位移中位数。

    只用双向互为最近邻、距离不超过 ``max_distance`` 的配对；配对太少时返回 ``None``。
    """
    if len(a) < 10 or len(b) < 10:
        return None
    tree_b, tree_a = cKDTree(b), cKDTree(a)
    dist_ab, idx_ab = tree_b.query(a, distance_upper_bound=max_distance)
    _, idx_ba = tree_a.query(b, distance_upper_bound=max_distance)
    mutual = [
        d
        for i, (d, j) in enumerate(zip(dist_ab, idx_ab, strict=True))
        if math.isfinite(d) and j < len(b) and idx_ba[j] == i
    ]
    if len(mutual) < max(8, len(a) // 10):
        return None
    return float(np.median(mutual))


def classify_scenario(e: ScenarioEvidence) -> ScenarioGuess:
    """按规则给出场景与置信度（0–1）。"""
    reasons: list[str] = []
    if e.panel_jumps > 0:
        reasons.append(f"画面跳变 {e.panel_jumps} 次（多个面板）")
        return ScenarioGuess("panorama", min(0.95, 0.6 + 0.1 * e.panel_jumps), tuple(reasons))
    stars = e.star_motion_px
    ground = None if e.ground_shift_px is None else e.ground_shift_px / max(e.width, 1)
    ground_ok = e.ground_response is not None and e.ground_response >= _MIN_RESPONSE
    if stars is not None:
        reasons.append(f"相邻帧星点位移 {stars:.1f} 像素")
    if ground is not None and ground_ok:
        reasons.append(f"首尾两帧地景平移 {e.ground_shift_px:.1f} 像素")
    elif e.ground_response is not None:
        reasons.append("地景首尾差异大（移动或变化）")

    static_px = max(_STAR_STATIC[0], _STAR_STATIC[1] * e.width)
    moving_px = max(_STAR_MOVING[0], _STAR_MOVING[1] * e.width)
    star_static = stars is not None and stars < static_px
    star_moving = stars is not None and stars > moving_px
    ground_static = ground is not None and ground_ok and ground < _GROUND_STATIC
    ground_moving = (ground is not None and ground_ok and ground > _GROUND_MOVING) or (
        e.ground_response is not None and not ground_ok
    )
    if star_static and ground_moving:
        return ScenarioGuess("tracking", 0.9, tuple(reasons))
    if star_moving and ground_static:
        return ScenarioGuess("fixed", 0.9, tuple(reasons))
    if star_static and e.ground_response is None:
        return ScenarioGuess("tracking", 0.6, (*reasons, "没有地景"))
    if star_moving:
        return ScenarioGuess("fixed", 0.6, tuple(reasons))
    if ground_static and not star_static:  # 地景纹理清晰且不动：三脚架固定
        return ScenarioGuess("fixed", 0.7, tuple(reasons))
    if star_static:
        return ScenarioGuess("tracking", 0.6, tuple(reasons))
    return ScenarioGuess("unknown", 0.3, tuple(reasons) or ("线索不足",))


def median_or_none(values: Sequence[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return float(np.median(known)) if known else None
