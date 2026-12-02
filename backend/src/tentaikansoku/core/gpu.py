"""可选 CUDA 时间中值与分块堆栈；延迟加载 CuPy，普通安装与 CPU 路径不依赖 CUDA。"""

from __future__ import annotations

import importlib
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import AccelerationUnavailableError, InvalidInputError
from tentaikansoku.core.stack.combine import StackMethod, _combine_backend

Float32Array = npt.NDArray[np.float32]


def cuda_memory() -> tuple[int, int]:
    """获取可选 CUDA 设备的空闲 / 总显存字节；不可用时抛出加速领域异常。"""
    try:
        cp = importlib.import_module("cupy")
        free, total = cp.cuda.runtime.memGetInfo()
        return int(free), int(total)
    except Exception as exc:
        raise AccelerationUnavailableError(str(exc)) from exc


def combine_cuda(
    data: Float32Array,
    method: StackMethod = "auto",
    *,
    kappa: float = 2.5,
    weights: npt.ArrayLike | None = None,
    parallelism: int = 1,
) -> tuple[Float32Array, npt.NDArray[np.uint16]]:
    """在 CUDA 上合并一个 ``(N, h, w, C) float32`` 块，包含主机传输并保留 NaN 语义。

    与 CPU 共用裁剪算法；按并行数分摊显存，最多保留临时数组所需空间。
    返回 ``(h, w, C) float32`` 结果与 ``(h, w) uint16`` 覆盖数，不可用时抛出加速领域异常。
    """
    try:
        cp = importlib.import_module("cupy")
        free, total = cuda_memory()
        if data.nbytes * 8 > min(free * 0.8, total * 0.7 / max(1, parallelism)):
            raise AccelerationUnavailableError("堆栈块超出显存预算")
        device_data = device_result = device_count = None
        try:
            device_data = cp.asarray(data)
            device_result, device_count = _combine_backend(
                device_data, method, kappa=kappa, weights=weights, xp=cp
            )
            return (
                np.asarray(cp.asnumpy(device_result), dtype=np.float32),
                np.asarray(cp.asnumpy(device_count), dtype=np.uint16),
            )
        finally:
            del device_data, device_result, device_count
            cp.get_default_memory_pool().free_all_blocks()
    except AccelerationUnavailableError:
        raise
    except Exception as exc:
        raise AccelerationUnavailableError(str(exc)) from exc


def temporal_background_cuda(
    frames: Sequence[Float32Array], center: int, *, parallelism: int = 1
) -> Float32Array:
    """CUDA 上计算邻域中值，包含上传与下载，返回 ``(H, W) float32``（保留 NaN）。

    按并行数分摊一半显存作保守上限，每次计算后释放数组缓存；安装、驱动或显存不足时抛出
    ``AccelerationUnavailableError``，由算子负责回退与日志。不会一次上传整个序列。

    Args:
        frames: 有限时间邻域内的 ``(H, W) float32`` 亮度帧，含中心帧，NaN 表示无效。
        center: 中心帧在邻域中的序号，不参与中值。
        parallelism: 同时计算的工作进程数，用于分摊显存预算。

    Returns:
        ``(H, W) float32`` 时间中值，整段无有效数据的像素为 NaN。

    Raises:
        InvalidInputError: 邻域不足三帧或中心序号无效。
        AccelerationUnavailableError: 可选依赖、设备或显存不可用。
    """
    if len(frames) < 3 or not 0 <= center < len(frames):
        raise InvalidInputError("残差至少需要中心帧与 2 帧邻域")
    others = [f for i, f in enumerate(frames) if i != center]
    try:
        cp = importlib.import_module("cupy")
        free, total = cp.cuda.runtime.memGetInfo()
        needed = sum(f.nbytes for f in others) * 5 + others[0].nbytes * 2
        if needed > min(free * 0.8, total * 0.5 / max(1, parallelism)):
            raise AccelerationUnavailableError("显存预算不足")
        device_frames = device_result = None
        try:
            device_frames = cp.asarray(np.stack(others))
            device_result = cp.nanmedian(device_frames, axis=0)
            return np.asarray(cp.asnumpy(device_result), dtype=np.float32)
        finally:
            del device_frames, device_result
            cp.get_default_memory_pool().free_all_blocks()
    except AccelerationUnavailableError:
        raise
    except Exception as exc:
        raise AccelerationUnavailableError(str(exc)) from exc
