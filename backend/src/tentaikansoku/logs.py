"""控制台日志配置（structlog）。

注意：面向用户的「任务日志」走事件总线（见 services/event_bus.py），这里只负责
开发者在控制台看到的服务日志。
"""

from __future__ import annotations

import logging
import sys

import structlog


def ensure_safe_stdio() -> None:
    """让 stdout / stderr 遇到无法编码的字符时转义而不是抛异常。

    Windows 控制台可能是 cp1252 / GBK 等非 UTF-8 编码，打印中文会触发
    UnicodeEncodeError 并中断程序。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def configure_logging(level: str = "INFO") -> None:
    """配置 structlog 与标准库 logging，输出到 stderr。"""
    ensure_safe_stdio()
    numeric = logging.getLevelNamesMapping().get(level.upper(), logging.INFO)
    logging.basicConfig(level=numeric, stream=sys.stderr, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="%H:%M:%S"),
            structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty()),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )
