"""显示用图像编码（缩略图、查看图）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError


def write_jpeg(path: Path, rgb: npt.NDArray[np.uint8], *, quality: int = 88) -> None:
    """写出 sRGB JPEG（兼容 Windows 非 ASCII 路径）。

    Args:
        path: 目标文件，父目录不存在时自动创建。
        rgb: ``(H, W, 3)`` uint8 RGB 或 ``(H, W)`` 灰度。
        quality: JPEG 质量 1–100。
    """
    if rgb.dtype != np.uint8 or rgb.ndim not in (2, 3):
        raise InvalidInputError(
            f"write_jpeg 需要 uint8 的 2 / 3 维图像，得到 {rgb.dtype} {rgb.shape}"
        )
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise InvalidInputError("JPEG 编码失败")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(path)
