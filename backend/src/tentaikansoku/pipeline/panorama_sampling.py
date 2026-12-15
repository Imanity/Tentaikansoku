"""天空全景及代理接缝共用的相机采样与几何质量。"""

from __future__ import annotations

import numpy as np

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.panorama import F32, F64, sample_region
from tentaikansoku.pipeline.alignment import TransformSpec


def close_mapping(array: object) -> None:
    """关闭临时memmap句柄；普通数组不作处理。"""
    mapping = getattr(array, "_mmap", None)
    if mapping is not None:
        mapping.close()


def source_pixels(camera: CameraModel, rays: F64, rotation: TransformSpec) -> tuple[F32, F32]:
    """将(...,3) float64天球射线映回相机，返回两个(...) float32像素坐标。"""
    shape = rays.shape[:-1]
    x, y = camera.ray_to_pixel(rays.reshape(-1, 3) @ np.asarray(rotation.matrix))
    return x.reshape(shape).astype(np.float32), y.reshape(shape).astype(np.float32)


def valid_sky(sky: F32, camera: CameraModel, x: F32, y: F32) -> F32:
    """在(...) float32源坐标采样(H,W)天空蒙版，并排除相机最外3px。"""
    sx = (x + 0.5) * sky.shape[1] / camera.width - 0.5
    sy = (y + 0.5) * sky.shape[0] / camera.height - 0.5
    mask = sample_region(sky, sx, sy)
    mask[(x < 3) | (y < 3) | (x > camera.width - 4) | (y > camera.height - 4)] = 0
    return mask


def source_score(camera: CameraModel, x: F32, y: F32, quality: float) -> F32:
    """返回(...) float32到最近源边缘的归一化距离加整帧质量排名。"""
    return np.asarray(
        np.minimum.reduce(
            [x / camera.width, 1 - x / camera.width, y / camera.height, 1 - y / camera.height]
        )
        + 0.03 * np.float64(quality),
        dtype=np.float32,
    )
