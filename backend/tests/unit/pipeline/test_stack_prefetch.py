"""有界预取的数值、取消与失败清理，不需要真实 GPU。"""

from pathlib import Path
from threading import Event
from threading import enumerate as threads
from unittest.mock import Mock

import numpy as np
import pytest
import zarr

from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.stack.combine import combine
from tentaikansoku.pipeline.operator import Cancelled
from tentaikansoku.pipeline.operators import stack


@pytest.mark.parametrize("budget", [32 << 10, 8 << 30])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("device", ["cuda", "metal"])
def test_prefetch_preserves_normalization_coverage_and_ground_offset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    budget: int,
    fallback: bool,
    device: str,
) -> None:
    rng = np.random.default_rng(4)
    raw = rng.integers(0, 65535, (12, 16, 16, 3), dtype=np.uint16)
    raw[:4, 3, 3] = 0
    scales = rng.uniform(0.5, 2, (12, 3)).astype(np.float32)
    offsets = rng.uniform(-0.1, 0.1, (12, 3)).astype(np.float32)
    store = tmp_path / "raw.zarr"
    zarr.create_array(store=str(store), data=raw, chunks=(1, 8, 8, 3))
    result = tmp_path / "result.npy"
    coverage = tmp_path / "coverage.npy"
    np.save(result, np.zeros((18, 16, 3), np.float32))
    np.save(coverage, np.zeros((18, 16), np.uint16))
    data = raw.astype(np.float32) / np.float32(65535)
    data = data * scales[:, None, None, :] + offsets[:, None, None, :]
    data[raw == 0] = np.nan
    weights = rng.uniform(0.5, 2, 12).tolist()
    expected, count = combine(data, "kappa_sigma", weights=weights)
    read = stack.read_stack_tile(
        (0, 16, 0, 16), store=str(store), scales=scales.tolist(), offsets=offsets.tolist()
    )
    np.testing.assert_array_equal(read.data, data)
    prepared = completed = 0
    original_read = stack.read_stack_tile

    def tracked_read(*args: object, **kwargs: object) -> stack.PreparedTile:
        nonlocal prepared
        prepared += 1
        assert prepared - completed <= 2
        return original_read(*args, **kwargs)

    def accelerated(a: np.ndarray, method: str, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        nonlocal completed
        completed += 1
        if fallback:
            raise AccelerationUnavailableError("runtime")
        return combine(a, method, **{k: v for k, v in kwargs.items() if k != "memory_budget"})

    monkeypatch.setattr(stack, "read_stack_tile", tracked_read)
    monkeypatch.setattr(stack, f"combine_{device}", accelerated)
    ctx = Mock(memory_budget=budget)
    devices = stack.merge_tiles(
        ctx,
        [(y, y + 8, x, x + 8) for y in (0, 8) for x in (0, 8)],
        merge=stack.MergeSettings(8, 1, device),
        n_frames=12,
        label="merge",
        progress_range=(0.35, 0.96),
        store=str(store),
        scales=scales.tolist(),
        offsets=offsets.tolist(),
        method="kappa_sigma",
        kappa=2.5,
        result_path=str(result),
        coverage_path=str(coverage),
        row_offset=2,
        weights=weights,
    )
    assert devices == ["cpu" if fallback else device] * 4
    np.testing.assert_array_equal(np.load(result)[2:], expected)
    np.testing.assert_array_equal(np.load(coverage)[2:], count)
    assert not np.load(result)[:2].any()
    assert ctx.log.warning.call_count == int(fallback)
    assert not any(t.name.startswith("stack-prefetch") for t in threads())


@pytest.mark.parametrize(
    ("cancel", "error"), [(False, OSError), (False, TimeoutError), (True, Cancelled)]
)
def test_reader_is_joined_on_cancellation_or_read_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
    error: type[Exception],
) -> None:
    result = tmp_path / "r.npy"
    coverage = tmp_path / "c.npy"
    np.save(result, np.zeros((8, 16, 3), np.float32))
    np.save(coverage, np.zeros((8, 16), np.uint16))
    event = Event()
    ctx = Mock(memory_budget=8 << 30)

    def check() -> None:
        if event.is_set():
            raise Cancelled

    ctx.check_cancelled.side_effect = check

    def read(tile: tuple[int, int, int, int], **kwargs: object) -> stack.PreparedTile:
        if not cancel and tile[2] == 8:
            raise error("read failed")
        return stack.PreparedTile(np.ones((3, 8, 8, 3), np.float32), 0)

    def cuda(data: np.ndarray, *args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        if cancel:
            event.set()
        return data.mean(axis=0), np.full((8, 8), 3, np.uint16)

    monkeypatch.setattr(stack, "read_stack_tile", read)
    monkeypatch.setattr(stack, "combine_cuda", cuda)
    with pytest.raises(error):
        stack.merge_tiles(
            ctx,
            [(0, 8, 0, 8), (0, 8, 8, 16)],
            merge=stack.MergeSettings(8, 1, "cuda"),
            n_frames=3,
            label="merge",
            progress_range=(0.3, 0.9),
            store="unused",
            scales=[[1.0] * 3] * 3,
            offsets=[[0.0] * 3] * 3,
            method="mean",
            kappa=2.5,
            result_path=str(result),
            coverage_path=str(coverage),
        )
    assert not any(t.name.startswith("stack-prefetch") for t in threads())


def test_read_finishing_just_after_poll_timeout_is_not_reported_as_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = tmp_path / "result.npy"
    coverage = tmp_path / "coverage.npy"
    np.save(result, np.zeros((8, 8, 3), np.float32))
    np.save(coverage, np.zeros((8, 8), np.uint16))
    prepared = stack.PreparedTile(np.ones((3, 8, 8, 3), np.float32), 0.01)
    future = Mock()
    future.result.side_effect = [TimeoutError(), prepared]
    future.done.return_value = True
    reader = Mock()
    reader.submit.return_value = future
    monkeypatch.setattr(stack, "ThreadPoolExecutor", Mock(return_value=reader))
    monkeypatch.setattr(
        stack,
        "combine_cuda",
        lambda data, *args, **kwargs: (data.mean(axis=0), np.full((8, 8), 3, np.uint16)),
    )
    devices = stack.merge_tiles(
        Mock(memory_budget=8 << 30),
        [(0, 8, 0, 8)],
        merge=stack.MergeSettings(8, 1, "cuda"),
        n_frames=3,
        label="merge",
        progress_range=(0.3, 0.9),
        store="unused",
        scales=[[1.0] * 3] * 3,
        offsets=[[0.0] * 3] * 3,
        method="mean",
        kappa=2.5,
        result_path=str(result),
        coverage_path=str(coverage),
    )
    assert devices == ["cuda"]
    np.testing.assert_array_equal(np.load(result), 1)
    reader.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
