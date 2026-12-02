"""全局配置：从环境变量（前缀 ``TKS_``）读取。

服务只监听本机回环地址（见 AGENTS.md 架构铁律 9），因此 host 不可配置。
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

HOST = "127.0.0.1"


def _default_data_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "Tentaikansoku"
    return Path.home() / ".tentaikansoku"


class Settings(BaseSettings):
    """应用配置。"""

    model_config = SettingsConfigDict(env_prefix="TKS_", extra="ignore")

    port: int = Field(8765, description="API 端口。")
    token: str | None = Field(
        None, description="会话令牌；未设置时启动随机生成。开发脚本会设置固定值并传给前端。"
    )
    dev: bool = Field(False, description="开发模式：额外允许 Vite 开发服务器来源。")
    dev_frontend_port: int = Field(5173, description="开发模式下前端（Vite）端口。")
    data_dir: Path = Field(
        default_factory=_default_data_dir, description="用户数据目录（最近项目、全局设置等）。"
    )
    max_workers: int = Field(
        0, ge=0, description="计算进程数；0 表示自动（CPU 核数 - 1，至少 1）。"
    )
    log_level: str = Field("INFO", description="控制台日志级别。")
    memory_limit_gb: float = Field(
        8.0,
        gt=0.5,
        description="处理数组的预算（GiB），不是总进程 RSS 硬上限；运行时再按整机可用 RAM 收缩，"
        "用于决定分块大小与同时解码数。",
    )

    def resolved_workers(self) -> int:
        if self.max_workers > 0:
            return self.max_workers
        return max(1, (os.cpu_count() or 2) - 1)
