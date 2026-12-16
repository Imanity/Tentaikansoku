"""可选 MLX / Metal 分块统计；只接收数组，保留 float32、NaN 与原裁剪定义。"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import AccelerationUnavailableError, InvalidInputError
from tentaikansoku.core.stack.combine import (
    _MIN_SIGMA,
    _WINSOR_CORRECTION,
    _WINSOR_LIMIT,
    StackMethod,
    resolve_method,
)

Float32Array = npt.NDArray[np.float32]
_LOCK = threading.RLock()
_DEFAULT_BUDGET = 512 << 20
_HEADROOM = 8  # 合并时为每字节输入预留的数组空间（数据、排序、裁剪的中间结果）


def _mlx() -> Any:
    mx = importlib.import_module("mlx.core")
    if not mx.is_available(mx.gpu):
        raise AccelerationUnavailableError("Metal 设备不可用")
    return mx


def metal_memory() -> tuple[int, int]:
    """返回 Metal 推荐工作集的剩余 / 总字节数；整机可用 RAM 由调用方另行约束。"""
    try:
        with _LOCK:
            mx = _mlx()
            total = int(mx.device_info()["max_recommended_working_set_size"])
            return max(0, total - int(mx.get_active_memory()) - int(mx.get_cache_memory())), total
    except Exception as exc:
        raise AccelerationUnavailableError(str(exc)) from exc


@contextmanager
def _session(budget: int) -> Iterator[Any]:
    """同一进程串行使用 MLX 配额与流；同步求值后清理缓存、恢复调用前的全局配额。"""
    try:
        with _LOCK:
            mx = _mlx()
            previous_cache = mx.set_cache_limit(0)
            try:
                previous_limit = mx.set_memory_limit(budget)
                try:
                    with mx.stream(mx.gpu):
                        yield mx
                finally:
                    try:
                        mx.synchronize()
                    finally:
                        try:
                            mx.clear_cache()
                        finally:
                            mx.set_memory_limit(previous_limit)
            finally:
                mx.set_cache_limit(previous_cache)
    except AccelerationUnavailableError:
        raise
    except Exception as exc:
        raise AccelerationUnavailableError(str(exc)) from exc


def _median(data: Any, mx: Any) -> Any:
    valid = ~mx.isnan(data)
    n = mx.sum(valid, axis=0)
    ordered = mx.sort(mx.where(valid, data, mx.inf), axis=0)
    lo = mx.maximum((n - 1) // 2, 0)[None]
    hi = mx.maximum(n // 2, 0)[None]
    median = 0.5 * (
        mx.take_along_axis(ordered, lo, axis=0)[0] + mx.take_along_axis(ordered, hi, axis=0)[0]
    )
    return mx.where(n > 0, median, mx.nan)


def _std(data: Any, mx: Any) -> Any:
    valid = ~mx.isnan(data)
    n = mx.maximum(mx.sum(valid, axis=0), 1)
    mean = mx.sum(mx.where(valid, data, 0.0), axis=0) / n
    return mx.sqrt(mx.sum(mx.where(valid, mx.square(data - mean), 0.0), axis=0) / n)


def combine_metal(
    data: Float32Array,
    method: StackMethod = "auto",
    *,
    kappa: float = 2.5,
    iterations: int = 3,
    weights: npt.ArrayLike | None = None,
    memory_budget: int = _DEFAULT_BUDGET,
) -> tuple[Float32Array, npt.NDArray[np.uint16]]:
    """Metal 合并 ``(N, h, w, C) float32 linear`` 块，含主机往返和同步求值。

    沿用 CPU 的中值、三轮裁剪与截尾 σ 常数；权重只用于裁剪后的平均。
    输出 ``(h, w, C) float32`` 与 ``(h, w) uint16`` 覆盖数，全无效像素为零。
    单块保守预留八倍输入空间；超预算时按行分段（逐像素合并，结果与整块相同），
    一行都放不下或运行库 / 设备失败时抛出加速异常供算子回退。
    """
    rows = data.shape[1] if data.ndim >= 2 else 1
    row_bytes = max(1, data.nbytes // max(1, rows))
    step = memory_budget // (row_bytes * _HEADROOM)
    if step < 1:
        raise AccelerationUnavailableError("Metal 堆栈块超出数组预算")
    with _session(memory_budget) as mx:
        if step >= rows:
            return _combine_arrays(mx, data, method, kappa, iterations, weights)
        parts = [
            _combine_arrays(mx, data[:, r : r + step], method, kappa, iterations, weights)
            for r in range(0, rows, step)
        ]
    return (
        np.concatenate([p[0] for p in parts], axis=0),
        np.concatenate([p[1] for p in parts], axis=0),
    )


def _combine_arrays(
    mx: Any,
    data: Float32Array,
    method: StackMethod,
    kappa: float,
    iterations: int,
    weights: npt.ArrayLike | None,
) -> tuple[Float32Array, npt.NDArray[np.uint16]]:
    work = mx.array(data)
    resolved = resolve_method(method, len(data))
    if resolved in ("kappa_sigma", "winsorized_sigma"):
        for _ in range(iterations):
            med = _median(work, mx)
            sigma = _std(work, mx)
            if resolved == "winsorized_sigma":
                for _ in range(3):
                    sigma = _WINSOR_CORRECTION * _std(
                        mx.clip(work, med - _WINSOR_LIMIT * sigma, med + _WINSOR_LIMIT * sigma),
                        mx,
                    )
            reject = mx.abs(work - med) > kappa * mx.maximum(sigma, _MIN_SIGMA)
            if not bool(mx.any(reject)):
                break
            work = mx.where(reject, mx.nan, work)
    valid = ~mx.isnan(work)
    if resolved == "median":
        result = _median(work, mx)
    else:
        w = (
            mx.array(np.asarray(weights, dtype=np.float32)).reshape(-1, 1, 1, 1)
            if weights is not None
            else mx.array(1.0)
        )
        total = mx.sum(mx.where(valid, w, 0.0), axis=0)
        summed = mx.sum(mx.where(valid, work * w, 0.0), axis=0)
        result = mx.where(total > 0, summed / mx.maximum(total, 1e-12), 0.0)
    result = mx.nan_to_num(result, nan=0.0)
    count = mx.min(mx.sum(valid, axis=0), axis=-1).astype(mx.uint16)
    mx.eval(result, count)
    output = np.array(result, dtype=np.float32, copy=True)
    coverage = np.array(count, dtype=np.uint16, copy=True)
    del work, valid, result, count
    return output, coverage


def temporal_background_metal(
    frames: Sequence[Float32Array],
    center: int,
    *,
    memory_budget: int = _DEFAULT_BUDGET,
) -> Float32Array:
    """Metal 邻域中值，排除中心；输入 / 输出 ``(H, W) float32``，保留全 NaN 像素。

    根据调用方的数组预算按行分块，不上传整条序列；结果同步复制回 NumPy，不保留设备数组。
    """
    if len(frames) < 3 or not 0 <= center < len(frames):
        raise InvalidInputError("残差至少需要中心帧与 2 帧邻域")
    others = [frame for i, frame in enumerate(frames) if i != center]
    h, w = others[0].shape
    row_bytes = len(others) * w * 4 * 5
    if row_bytes > memory_budget:
        raise AccelerationUnavailableError("Metal 时间背景无法容纳一行")
    rows = min(h, max(1, memory_budget // row_bytes))
    output = np.empty((h, w), np.float32)
    with _session(memory_budget) as mx:
        for y in range(0, h, rows):
            data = mx.array(np.stack([frame[y : y + rows] for frame in others]))
            result = _median(data, mx)
            mx.eval(result)
            output[y : y + rows] = np.asarray(result)
            del data, result
    return output
