"""VIS-07：步骤失败时按异常类型给出建议。"""

from __future__ import annotations

from tentaikansoku.services.error_hints import error_hint


def test_hints_by_exception_type() -> None:
    decode_hint = error_hint("DecodeError: 截断的 RAW：DSC0001.ARW")
    assert decode_hint is not None
    assert "剔除" in decode_hint
    assert "内存不足" in (error_hint("MemoryError: ") or "")
    assert "磁盘空间不足" in (error_hint("OSError: [Errno 28] No space left on device") or "")
    assert error_hint("ValueError: 没有可用的代理图") is None
    assert error_hint(None) is None
