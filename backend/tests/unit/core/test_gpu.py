from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core import gpu
from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.meteors import temporal_background
from tentaikansoku.core.stack.combine import combine


def test_cuda_dependency_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_name: str) -> None:
        raise ModuleNotFoundError("CuPy not installed")

    monkeypatch.setattr(gpu.importlib, "import_module", missing)
    with pytest.raises(AccelerationUnavailableError, match="CuPy not installed"):
        gpu.temporal_background_cuda([np.ones((8, 8), np.float32)] * 3, 1)
    with pytest.raises(AccelerationUnavailableError, match="CuPy not installed"):
        gpu.combine_cuda(np.ones((3, 8, 8, 3), np.float32))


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


@pytest.mark.parametrize("method", ["mean", "median", "kappa_sigma", "winsorized_sigma"])
def test_cuda_combine_matches_cpu_with_noise_trails_and_invalid_pixels(method: str) -> None:
    rng = np.random.default_rng(42)
    data = rng.normal(0.1, 0.01, (212, 40, 48, 3)).astype(np.float32)
    data[:20, :10] = np.nan
    data[:, 0, 0] = np.nan
    data[2, 20] = 0.8
    weights = rng.uniform(0.3, 2, len(data))
    expected, count = combine(data, method, weights=weights)
    try:
        actual, actual_count = gpu.combine_cuda(data, method, weights=weights)
    except AccelerationUnavailableError as exc:
        pytest.skip(f"optional CUDA unavailable: {exc}")
    assert actual.dtype == np.float32
    assert actual_count.dtype == np.uint16
    assert not np.isnan(actual).any()
    assert (actual_count == count).mean() > 0.999
    assert np.sqrt(np.mean((actual - expected) ** 2)) < 1e-5
    assert actual[0, 0].tolist() == [0.0, 0.0, 0.0]
