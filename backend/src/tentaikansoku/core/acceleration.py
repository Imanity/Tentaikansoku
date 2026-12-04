"""计算设备选择；可选运行库仅在对应后端执行时加载。"""

from __future__ import annotations

import platform
import sys
from typing import Literal

ComputeDevice = Literal["auto", "cpu", "cuda", "metal"]
ResolvedDevice = Literal["cpu", "cuda", "metal"]


def resolve_device(device: ComputeDevice) -> ResolvedDevice:
    """自动模式在 Apple Silicon 选择 Metal，其他平台沿用 CUDA；显式选择不改写。"""
    if device != "auto":
        return device
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "metal"
    return "cuda"
