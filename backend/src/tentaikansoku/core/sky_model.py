"""天空模型的纯数组前后处理；模型文件与推理会话由 pipeline 管理。"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.display import auto_stretch_float
from tentaikansoku.core.errors import InvalidInputError

Float32Array = npt.NDArray[np.float32]


def sky_model_tensor(image: Float32Array) -> Float32Array:
    """将 ``(H, W, 3)`` float32 线性 RGB 转成天空 U²-Net 的 ``(1, 3, 320, 320)`` 输入。

    夜景先用共享通道的显示拉伸保留颜色，再按原模型的 RGB / ImageNet 约定归一化。
    此拉伸仅用于模型输入，不改变源图或后续堆栈数据。
    """
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all():
        raise InvalidInputError("天空模型需要有限值的 (H, W, 3) RGB 图像")
    view = auto_stretch_float(image)
    resized = cv2.resize(view, (320, 320), interpolation=cv2.INTER_LINEAR)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(((resized - mean) / std).transpose(2, 0, 1)[None])


def sky_model_probability(output: Float32Array) -> Float32Array:
    """读取模型首个 sigmoid 输出，返回 ``(320, 320)`` float32 天空概率。

    不做逐图 min/max 拉伸，避免把纯天空、纯地景或均匀的不确定输出强行放大成两类。
    """
    values = np.asarray(output, dtype=np.float32)
    if values.shape != (1, 1, 320, 320) or not np.isfinite(values).all():
        raise InvalidInputError("天空模型输出形状或数值无效")
    if float(values.min()) < -0.001 or float(values.max()) > 1.001:
        raise InvalidInputError("天空模型输出不是 0–1 概率")
    return np.asarray(np.clip(values[0, 0], 0, 1), dtype=np.float32)
