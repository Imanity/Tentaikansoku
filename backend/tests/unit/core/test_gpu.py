from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core import gpu
from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.meteors import temporal_background


def test_cuda_dependency_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_name: str) -> None:
        raise ModuleNotFoundError("CuPy not installed")

    monkeypatch.setattr(gpu.importlib, "import_module", missing)
    with pytest.raises(AccelerationUnavailableError, match="CuPy not installed"):
        gpu.temporal_background_cuda([np.ones((8, 8), np.float32)] * 3, 1)


def test_cuda_median_matches_cpu_with_invalid_pixels() -> None:
    rng = np.random.default_rng(42)
    frames = [rng.random((128, 192), dtype=np.float32) for _ in range(7)]
    for frame in frames:
        frame[:10] = np.nan
    frames[0][:, :20] = np.nan
    try:
        actual = gpu.temporal_background_cuda(frames, 3)
    except AccelerationUnavailableError as exc:
        pytest.skip(f"optional CUDA unavailable: {exc}")
    expected = temporal_background(frames, 3)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7, equal_nan=True)
