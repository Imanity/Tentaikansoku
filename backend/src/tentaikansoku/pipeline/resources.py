"""结合整机可用内存与用户预算选工作集；不把数组预算当作进程总 RSS。"""

from __future__ import annotations

import psutil

_MIN_BUDGET = 64 << 20


def available_memory_budget(configured: int) -> int:
    """预留系统与运行库空间，并避免把可用 RAM 全交给数组。"""
    memory = psutil.virtual_memory()
    reserve = min(2 << 30, int(memory.total) // 10)
    available = max(_MIN_BUDGET, int((int(memory.available) - reserve) * 0.7))
    return min(configured, available)
