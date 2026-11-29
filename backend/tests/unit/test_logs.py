from __future__ import annotations

import io
import sys

import pytest

from tentaikansoku.logs import ensure_safe_stdio


def test_ensure_safe_stdio_escapes_unencodable_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """非 UTF-8 控制台（如 Windows cp1252）打印中文不应抛 UnicodeEncodeError。"""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    ensure_safe_stdio()

    print("OpenAPI 已写入")
    stream.flush()
    assert raw.getvalue().decode("ascii").startswith("OpenAPI \\u5df2")
