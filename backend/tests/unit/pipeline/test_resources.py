from types import SimpleNamespace

import pytest

from tentaikansoku.pipeline import resources


def test_available_budget_keeps_configured_limit_and_system_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        resources.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=32 << 30, available=20 << 30),
    )
    assert resources.available_memory_budget(8 << 30) == 8 << 30
    monkeypatch.setattr(
        resources.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=32 << 30, available=4 << 30),
    )
    assert resources.available_memory_budget(8 << 30) == int((2 << 30) * 0.7)
    monkeypatch.setattr(
        resources.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=32 << 30, available=128 << 20),
    )
    assert resources.available_memory_budget(8 << 30) == 64 << 20
