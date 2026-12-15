"""PANO-06：几何均衡取样不使用RGB误差选择留出点。"""

import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.panorama_sampling import (
    background_candidate_grid,
    balanced_background_samples,
    safe_background_mask,
)


def _candidates() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 一个大中央格与10个小边缘格；原行序取样会饿死部分小格。
    groups = np.repeat(np.arange(11), [2000, *([30] * 10)])
    blocks = np.column_stack((groups - 5, np.zeros(len(groups)))).astype(np.int32)
    rng = np.random.default_rng(117)
    source = rng.uniform(10, 990, (len(groups), 2)).astype(np.float32)
    target = source * 0.9 + 5
    points = np.column_stack((source, target))
    held = groups != 0
    edges = np.zeros((len(groups), 2), np.uint8)
    edges[groups != 0] = 1
    return points, blocks, held, edges


def test_balances_small_validation_cells_within_existing_budget() -> None:
    points, blocks, held, edges = _candidates()
    result = balanced_background_samples(points, blocks, held, cap=256, edge_tags=edges)
    assert len(result.indices) <= 256
    assert len(np.unique(result.indices)) == len(result.indices)
    assert (~held[result.indices]).sum() >= 30
    assert all(c.selected >= 6 for c in result.report.cells if c.validation)
    assert result.report.validation == int(held[result.indices].sum())


def test_records_unsampled_cells_when_budget_cannot_support_every_cell() -> None:
    points, blocks, held, edges = _candidates()
    result = balanced_background_samples(points, blocks, held, cap=48, edge_tags=edges)
    assert len(result.indices) <= 48
    assert (~held[result.indices]).sum() >= 30
    assert len([c for c in result.report.cells if c.validation]) == 10
    assert any(c.selected < 6 for c in result.report.cells if c.validation)
    assert sum(c.selected for c in result.report.cells) == len(result.indices)


def test_near_duplicate_points_cannot_inflate_independent_support() -> None:
    points, blocks, held, edges = _candidates()
    points[2000:2030] = points[2000]
    result = balanced_background_samples(points, blocks, held, cap=256, edge_tags=edges)
    cell = next(c for c in result.report.cells if c.longitude == -4)
    assert cell.available == 30
    assert cell.selected == 1
    selected = points[result.indices]
    for i, point in enumerate(selected):
        distances = np.minimum(
            np.max(np.abs(selected[:i, :2] - point[:2]), axis=1),
            np.max(np.abs(selected[:i, 2:] - point[2:]), axis=1),
        )
        assert np.all(distances >= 6)


def test_edge_grid_covers_safe_outer_lines_at_native_resolution() -> None:
    x, y = background_candidate_grid(7008, 4672, 1600, 1067)
    px, py = (x + 0.5) * 1600 / 7008 - 0.5, (y + 0.5) * 1067 / 4672 - 0.5
    assert x.size <= 78 * 62
    assert np.min(np.abs(px - 4)) < 0.001
    assert np.min(np.abs(px - (1600 - 5))) < 0.001
    assert np.min(np.abs(py - 4)) < 0.001
    assert np.min(np.abs(py - (1067 - 5))) < 0.001
    assert x.min() >= 0
    assert x.max() <= 7007


def test_safe_mask_excludes_thin_sky_slits_and_border_footprints() -> None:
    sky = np.zeros((75, 100), np.float32)
    sky[:50] = 1
    sky[50:65, 49] = 1
    safe = safe_background_mask(sky, 100, 75)
    assert not np.any(safe[50:65, 49])
    assert not np.any(safe[:3])
    assert not np.any(safe[:, :3])
    assert safe[:50].sum() / sky[:50].sum() > 0.8


def test_balances_unequal_validation_cells_with_equal_partition_budgets() -> None:
    sizes = [2000, 2000, *([30] * 10)]
    groups = np.repeat(np.arange(12), sizes)
    blocks = np.column_stack((groups - 6, np.zeros(len(groups)))).astype(np.int32)
    held = groups != 0
    rng = np.random.default_rng(82)
    source = rng.uniform(0, 1600, (len(groups), 2)).astype(np.float32)
    points = np.column_stack((source, source * 0.8 + 10))
    selected = balanced_background_samples(points, blocks, held, cap=256)
    held_cells = [c for c in selected.report.cells if c.validation]
    assert all(c.selected >= 6 for c in held_cells)
    # 同样128个留出名额，按行序均匀截取只支持大格。
    available = np.flatnonzero(held)
    uniform = available[np.linspace(0, len(available) - 1, 128).astype(int)]
    assert np.count_nonzero(np.bincount(groups[uniform], minlength=12) >= 6) == 1
    assert selected.report.validation == 128


def test_selection_is_geometrically_repeatable_and_validates_inputs_and_cancellation() -> None:
    points, blocks, held, edges = _candidates()
    first = balanced_background_samples(points, blocks, held, edge_tags=edges)
    order = np.random.default_rng(61).permutation(len(points))
    second = balanced_background_samples(
        points[order], blocks[order], held[order], edge_tags=edges[order]
    )
    assert set(map(tuple, points[first.indices])) == set(map(tuple, points[order][second.indices]))
    with pytest.raises(InvalidInputError):
        balanced_background_samples(points, blocks[:2], held)
    calls = 0

    def cancel() -> None:
        nonlocal calls
        calls += 1
        if calls == 5:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        balanced_background_samples(points, blocks, held, check=cancel)
