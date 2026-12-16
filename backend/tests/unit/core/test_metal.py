from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tentaikansoku.core import acceleration, metal
from tentaikansoku.core.errors import AccelerationUnavailableError, InvalidInputError
from tentaikansoku.core.meteors import temporal_background
from tentaikansoku.core.stack.combine import StackMethod, combine


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        ("darwin", "arm64", "metal"),
        ("darwin", "x86_64", "cuda"),
        ("win32", "AMD64", "cuda"),
        ("linux", "aarch64", "cuda"),
    ],
)
def test_auto_keeps_cuda_on_other_platforms(
    monkeypatch: pytest.MonkeyPatch, system: str, machine: str, expected: str
) -> None:
    monkeypatch.setattr(acceleration.sys, "platform", system)
    monkeypatch.setattr(acceleration.platform, "machine", lambda: machine)
    assert acceleration.resolve_device("auto") == expected
    for explicit in ("cuda", "cpu", "metal"):
        assert acceleration.resolve_device(explicit) == explicit


def test_metal_is_optional_and_limits_input_before_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = Mock(side_effect=ModuleNotFoundError("MLX not installed"))
    monkeypatch.setattr(metal.importlib, "import_module", missing)
    data = np.ones((3, 8, 8, 3), np.float32)
    with pytest.raises(AccelerationUnavailableError, match="预算"):
        metal.combine_metal(data, memory_budget=1)
    missing.assert_not_called()
    with pytest.raises(AccelerationUnavailableError, match="MLX not installed"):
        metal.combine_metal(data)
    with pytest.raises(AccelerationUnavailableError, match="MLX not installed"):
        metal.temporal_background_metal([data[0, :, :, 0]] * 3, 1)
    with pytest.raises(InvalidInputError):
        metal.temporal_background_metal([data[0, :, :, 0]] * 2, 1)


def _require_metal() -> None:
    try:
        metal.metal_memory()
    except AccelerationUnavailableError as exc:
        pytest.skip(f"optional Metal unavailable: {exc}")


@pytest.mark.parametrize("failure", ["body", "synchronize", "limit"])
def test_metal_failure_restores_process_limits(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    runtime = SimpleNamespace(
        gpu="gpu",
        stream=lambda _device: nullcontext(),
        set_cache_limit=Mock(return_value=123),
        set_memory_limit=Mock(return_value=456),
        synchronize=Mock(),
        clear_cache=Mock(),
    )
    if failure == "synchronize":
        runtime.synchronize.side_effect = RuntimeError("device lost")
    if failure == "limit":
        runtime.set_memory_limit.side_effect = RuntimeError("limit failed")
    monkeypatch.setattr(metal, "_mlx", lambda: runtime)

    def run() -> None:
        with metal._session(1024):
            if failure == "body":
                raise RuntimeError("kernel failed")

    with pytest.raises(AccelerationUnavailableError):
        run()
    assert runtime.set_cache_limit.call_args.args == (123,)
    if failure != "limit":
        assert runtime.set_memory_limit.call_args.args == (456,)
        runtime.clear_cache.assert_called_once()


@pytest.mark.parametrize("method", ["auto", "mean", "median", "kappa_sigma", "winsorized_sigma"])
@pytest.mark.parametrize("n", [3, 8, 16, 64, 212])
def test_metal_combines_noise_trails_weights_and_nan(method: StackMethod, n: int) -> None:
    _require_metal()
    rng = np.random.default_rng(42)
    data = rng.normal(0.1, 0.01, (n, 40, 48, 3)).astype(np.float32)
    data[rng.random(data.shape) < 0.04] = np.nan
    data[:, 0, 0] = np.nan
    data[2, 20] = 0.8
    weights = rng.uniform(0.3, 2, n)
    original = data.copy()
    expected, count = combine(data, method, weights=weights)
    actual, actual_count = metal.combine_metal(data, method, weights=weights)
    assert actual.dtype == np.float32
    assert actual_count.dtype == np.uint16
    assert np.isfinite(actual).all()
    assert np.mean(actual_count == count) > 0.999
    assert np.sqrt(np.mean((actual - expected) ** 2)) < 1e-5
    assert actual[0, 0].tolist() == [0.0, 0.0, 0.0]
    np.testing.assert_array_equal(original, data)


@pytest.mark.parametrize("neighbors", [3, 4, 7, 17])
def test_metal_temporal_median_is_exact_with_partial_rows(neighbors: int) -> None:
    _require_metal()
    rng = np.random.default_rng(5)
    frames = [rng.random((47, 61), dtype=np.float32) for _ in range(neighbors)]
    for frame in frames:
        frame[:5] = np.nan
    frames[0][:, :10] = np.nan
    actual = metal.temporal_background_metal(
        frames, 1, memory_budget=61 * 4 * (neighbors - 1) * 5 * 9
    )
    expected = temporal_background(frames, 1)
    np.testing.assert_array_equal(actual, expected)


def test_metal_splits_rows_when_block_exceeds_budget() -> None:
    _require_metal()
    rng = np.random.default_rng(9)
    data = rng.normal(0.1, 0.01, (24, 37, 20, 3)).astype(np.float32)
    data[rng.random(data.shape) < 0.05] = np.nan
    data[3, 10:12] = 0.9
    weights = rng.uniform(0.5, 1.5, 24)
    whole, whole_count = metal.combine_metal(data, "kappa_sigma", weights=weights)
    row_bytes = data.nbytes // data.shape[1]
    split, split_count = metal.combine_metal(
        data, "kappa_sigma", weights=weights, memory_budget=row_bytes * 8 * 5
    )
    np.testing.assert_allclose(split, whole, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(split_count, whole_count)
    with pytest.raises(AccelerationUnavailableError, match="预算"):
        metal.combine_metal(data, memory_budget=row_bytes * 8 - 1)
