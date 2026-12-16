"""天球宏块的局部验证预览；只发布诊断，不读取或改写源片。"""

import math
from collections import defaultdict

import cv2
import numpy as np

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.panorama_validation import RegionalBackgroundReport, RegionalCell
from tentaikansoku.pipeline.operator import OpContext


def publish_regional(ctx: OpContext, report: RegionalBackgroundReport) -> None:
    """发布有界的内部天球经纬宏块图与支持 / 退化指标。

    Args:
        ctx: 算子上下文，提供取消、机器指标和uint8 RGB预览发布。
        report: 来源对 / 内部天球格的数值诊断，格索引宽度0.18rad。
    """
    ctx.metric("photometry_regional_supported", report.supported)
    ctx.metric("photometry_regional_unsupported", report.unsupported)
    ctx.metric("photometry_regional_worsened", report.worsened)
    ctx.metric("photometry_boundary_supported", report.boundary_supported)
    ctx.metric("photometry_boundary_unsupported", report.boundary_unsupported)
    ctx.metric("photometry_boundary_worsened", report.boundary_worsened)
    ctx.metric("photometry_boundary_candidate_limited", report.boundary_candidate_limited)
    ctx.metric("photometry_boundary_sampling_limited", report.boundary_sampling_limited)
    ctx.metric("photometry_sampling_candidates", sum(p.report.candidates for p in report.sampling))
    ctx.metric("photometry_sampling_selected", sum(p.report.selected for p in report.sampling))
    if not report.cells:
        return
    cells: dict[tuple[int, int], list[RegionalCell]] = defaultdict(list)
    for cell in report.cells:
        if not (-18 <= cell.longitude <= 17 and -9 <= cell.latitude <= 8):
            raise InvalidInputError("区域预览超出天球宏块范围")
        cells[(cell.longitude, cell.latitude)].append(cell)
    left, right = min(x for x, _ in cells), max(x for x, _ in cells)
    bottom, top = min(y for _, y in cells), max(y for _, y in cells)
    size, margin = 36, 44
    image = np.full(
        ((top - bottom + 1) * size + 48, (right - left + 1) * size + margin + 12, 3),
        (48, 52, 61),
        np.uint8,
    )
    for (x, y), group in cells.items():
        ctx.check_cancelled()
        color = (
            (213, 78, 83)
            if any(c.rgb_worse or c.chroma_worse or c.boundary_worse for c in group)
            else (196, 147, 54)
            if any(not c.supported for c in group)
            else (58, 152, 116)
        )
        px, py = margin + (x - left) * size, 12 + (top - y) * size
        cv2.rectangle(image, (px + 1, py + 1), (px + size - 1, py + size - 1), color, -1)
        label = f"{sum(c.supported for c in group)}/{len(group)}"
        cv2.putText(
            image,
            label,
            (px + 2, py + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.28,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    for x in range(left, right + 1, 2):
        text = str(round((x + 0.5) * 0.18 * 180 / math.pi))
        cv2.putText(
            image,
            text,
            (margin + (x - left) * size, image.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
    for y in range(bottom, top + 1, 2):
        text = str(round((y + 0.5) * 0.18 * 180 / math.pi))
        cv2.putText(
            image,
            text,
            (2, 12 + (top - y) * size + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
    ctx.preview("regional_validation", image)
