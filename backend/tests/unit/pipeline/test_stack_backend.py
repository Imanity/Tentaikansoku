from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import zarr

from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.stack.combine import combine
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.context import StepContext
from tentaikansoku.pipeline.operator import Cancelled
from tentaikansoku.pipeline.operators import stack

from .helpers import RecordingObserver


def test_missing_cuda_keeps_parallel_cpu_with_bounded_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = Mock(parallelism=15, memory_budget=8 << 30)
    monkeypatch.setattr(
        stack, "cuda_memory", Mock(side_effect=AccelerationUnavailableError("missing"))
    )
    result = stack.merge_settings(ctx, 212, 0, "cuda")
    assert result.device == "cpu"
    assert result.parallelism == 15
    assert 212 * result.tile**2 * 42 * result.parallelism <= ctx.memory_budget


def test_cuda_tiles_fit_host_and_available_device_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = Mock(parallelism=15, memory_budget=8 << 30)
    free = 10 << 30
    monkeypatch.setattr(stack, "cuda_memory", lambda: (free, 16 << 30))
    result = stack.merge_settings(ctx, 212, 0, "cuda")
    assert result.device == "cuda"
    assert result.parallelism <= 2
    assert 212 * result.tile**2 * 42 * result.parallelism <= ctx.memory_budget
    assert 212 * result.tile**2 * 3 * 4 * 8 * result.parallelism <= free * 0.65


@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_windows_auto_keeps_cuda_without_loading_metal(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    monkeypatch.setattr(stack, "resolve_device", lambda _device: "cuda")
    monkeypatch.setattr(stack, "cuda_memory", lambda: (10 << 30, 16 << 30))
    metal = Mock(side_effect=AssertionError("Windows must not load Metal"))
    monkeypatch.setattr(stack, "metal_memory", metal)
    assert (
        stack.merge_settings(Mock(parallelism=4, memory_budget=4 << 30), 64, 0, device).device
        == "cuda"
    )
    metal.assert_not_called()


def test_metal_bounds_unified_memory_and_falls_back_before_reading_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = Mock(parallelism=4, memory_budget=512 << 20)
    monkeypatch.setattr(stack, "metal_memory", lambda: (8 << 30, 12 << 30))
    result = stack.merge_settings(ctx, 64, 0, "metal")
    assert result.device == "metal"
    assert result.parallelism == 1
    assert 64 * result.tile**2 * 3 * 4 * 10 <= ctx.memory_budget
    monkeypatch.setattr(
        stack, "metal_memory", Mock(side_effect=AccelerationUnavailableError("missing"))
    )
    assert stack.merge_settings(ctx, 64, 0, "metal").device == "cpu"


def test_disabled_normalization_does_not_read_proxies() -> None:
    scales, offsets = stack.normalization_terms(Mock(frames=[]), ["a", "b"], "a", "none")
    np.testing.assert_array_equal(scales, [[1, 1, 1], [1, 1, 1]])
    np.testing.assert_array_equal(offsets, np.zeros((2, 3)))


def test_transient_rejection_does_not_depend_on_strip_boundaries() -> None:
    segments = [(81.25, -30.5, 923.2, 552.6, 4.6), (800.7, 38.3, 230.2, 719.8, 7.2)]
    h, w = 800, 1000
    full = stack.reject_band(np.ones((h, w, 3), np.uint16), 0, segments)
    for size in [128, 192, 512]:
        tiled = np.concatenate(
            [
                stack.reject_band(np.ones((min(size, h - y), w, 3), np.uint16), y, segments)
                for y in range(0, h, size)
            ]
        )
        assert np.count_nonzero(tiled != full) == 0


def test_cuda_runtime_failure_falls_back_without_corrupting_ground_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = np.random.default_rng(4).integers(1000, 2000, (12, 8, 8, 3), dtype=np.uint16)
    raw[:3, 0, 0] = 0
    store = tmp_path / "frames.zarr"
    zarr.create_array(store=str(store), data=raw, chunks=(1, 8, 8, 3))
    result = tmp_path / "result.npy"
    coverage = tmp_path / "coverage.npy"
    np.save(result, np.zeros((10, 8, 3), np.float32))
    np.save(coverage, np.zeros((10, 8), np.uint16))
    monkeypatch.setattr(
        stack, "combine_cuda", Mock(side_effect=AccelerationUnavailableError("runtime"))
    )
    device = stack.stack_tile(
        (0, 8, 0, 8),
        store=str(store),
        scales=[[1.0] * 3] * 12,
        offsets=[[0.0] * 3] * 12,
        method="kappa_sigma",
        kappa=2.5,
        result_path=str(result),
        coverage_path=str(coverage),
        row_offset=2,
        device="cuda",
    )
    data = raw.astype(np.float32) / np.float32(65535)
    data[raw == 0] = np.nan
    expected, count = combine(data, "kappa_sigma")
    assert device == "cpu"
    assert not np.load(result)[:2].any()
    np.testing.assert_allclose(np.load(result)[2:], expected)
    np.testing.assert_array_equal(np.load(coverage)[2:], count)


def _cancel_after_first(item: int, *, event: threading.Event) -> int:
    workers.log("info", "本进程块日志", block=item)
    event.set()
    return item


def test_in_process_blocks_keep_logs_and_cancel_before_the_next_block(tmp_path: Path) -> None:
    event = threading.Event()
    pool = Mock()
    observer = RecordingObserver()
    ctx = StepContext(
        job_id="j",
        step_id="stack",
        cache_key="key",
        scale="full",
        workdir=tmp_path,
        previews_dir=tmp_path,
        observer=observer,
        cancel_event=event,
        pool=pool,
        parallelism=2,
    )
    with pytest.raises(Cancelled):
        ctx.map(_cancel_after_first, [1, 2], label="合并", in_process=True, event=event)
    assert len(observer.logs) == 1
    assert observer.logs[0][2] == "本进程块日志"
    pool.submit.assert_not_called()
