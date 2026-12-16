"""PANO-06：少量局部云区不能被全局中位数和P95掩盖。"""

import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.panorama_sampling import (
    BackgroundSamplingReport,
    SamplingBoundary,
    SamplingCell,
)
from tentaikansoku.core.panorama_validation import (
    RegionalResiduals,
    background_errors,
    background_rejection,
    regional_background_check,
)


def _samples() -> RegionalResiduals:
    index = np.arange(1000) // 10
    blocks = np.column_stack((index % 20 - 10, index // 20 - 2)).astype(np.int32)
    before = np.full((1000, 3), 0.01, np.float32)
    after = before * 0.3
    return RegionalResiduals(0, 1, blocks, after, (before,))


def test_detects_small_consistent_region_regression_hidden_by_global_metrics() -> None:
    data = _samples()
    data.candidate[:10] = 0.02
    assert (
        background_rejection(
            background_errors([data.candidate]), [background_errors(data.references)]
        )
        is None
    )
    result = regional_background_check([data])
    assert result.supported == 100
    assert result.worsened == 1
    assert result.reason == "regional_validation_failed"
    assert result.cells[0].rgb_worse


def test_rejects_local_chromatic_regression_despite_luminance_improvement() -> None:
    data = _samples()
    data.candidate[:10, 0] += 0.001
    result = regional_background_check([data])
    assert result.worsened == 1
    assert result.cells[0].chroma_worse
    assert not result.cells[0].rgb_worse


def test_requires_consistent_points_and_reports_unsupported_regions() -> None:
    data = _samples()
    data.candidate[:4] = 0.03
    # 单个格内只有4/10点退化，不据此判为整个区域系统性退化。
    assert regional_background_check([data]).reason is None
    tiny = RegionalResiduals(1, 2, data.blocks[:4], data.candidate[:4], (data.references[0][:4],))
    result = regional_background_check([data, tiny])
    assert result.unsupported == 1
    assert result.reason == "regional_support_insufficient"


def test_requires_labels_validates_shapes_and_checks_cancellation_inside_regions() -> None:
    data = _samples()
    missing = RegionalResiduals(0, 1, None, data.candidate, data.references)
    assert regional_background_check([missing]).reason == "regional_support_missing"
    malformed = RegionalResiduals(0, 1, np.zeros((2, 2), np.int32), data.candidate, data.references)
    with pytest.raises(InvalidInputError):
        regional_background_check([malformed])
    calls = 0

    def cancel() -> None:
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError("cancelled in region")

    with pytest.raises(RuntimeError, match="cancelled in region"):
        regional_background_check([data], check=cancel)


def test_unsampled_validation_cells_remain_visible() -> None:
    data = _samples()
    sampling = BackgroundSamplingReport(
        (SamplingCell(17, 8, True, 12, 0),), (), 1012, 1000, 0, 1000
    )
    result = regional_background_check(
        [RegionalResiduals(0, 1, data.blocks, data.candidate, data.references, sampling=sampling)]
    )
    absent = next(c for c in result.cells if c.longitude == 17 and c.latitude == 8)
    assert not absent.supported
    assert absent.samples == 0
    assert absent.after is None
    assert result.unsupported == 1


def test_detects_consistent_edge_error_spread_across_different_cells() -> None:
    data = _samples()
    edge = np.array([0, 1, 10, 11, 20, 21])
    data.candidate[edge] = 0.02
    tags = np.zeros((1000, 2), np.uint8)
    tags[edge, 0] = 1
    result = regional_background_check(
        [RegionalResiduals(0, 1, data.blocks, data.candidate, data.references, tags)]
    )
    assert result.worsened == 0
    assert result.boundary_supported == 1
    assert result.boundary_worsened == 1
    assert result.reason == "boundary_validation_failed"
    assert any(c.boundary_worse for c in result.cells)


def test_edge_without_holdout_evidence_is_marked_insufficient() -> None:
    data = _samples()
    sampling = BackgroundSamplingReport(
        (), (SamplingBoundary(0, 0, 40, 0, 0),), 1000, 1000, 0, 1000
    )
    result = regional_background_check(
        [RegionalResiduals(0, 1, data.blocks, data.candidate, data.references, sampling=sampling)]
    )
    assert result.boundary_supported == 0
    assert result.boundary_unsupported == 1
    assert result.boundaries[0].after is None
    assert result.reason is None


@pytest.mark.parametrize(
    ("observed", "available", "blocks", "reason", "candidate_limited", "sampling_limited"),
    [
        (0, 0, 0, "no_overlap", 0, 0),
        (20, 0, 0, "no_holdout", 1, 0),
        (20, 5, 2, "too_few_candidates", 1, 0),
        (20, 20, 1, "single_block", 1, 0),
        (20, 20, 3, "sampling_insufficient", 0, 1),
        (20, 20, None, "candidate_support_unknown", 0, 0),
    ],
)
def test_explains_why_an_edge_cannot_be_validated(
    observed: int,
    available: int,
    blocks: int | None,
    reason: str,
    candidate_limited: int,
    sampling_limited: int,
) -> None:
    data = _samples()
    sampling = BackgroundSamplingReport(
        (), (SamplingBoundary(0, 0, observed, available, 0, blocks),), 1000, 1000, 0, 1000
    )
    result = regional_background_check(
        [RegionalResiduals(0, 1, data.blocks, data.candidate, data.references, sampling=sampling)]
    )
    assert result.boundaries[0].support_reason == reason
    assert result.boundaries[0].available_blocks == blocks
    assert result.boundaries[0].after is None
    assert result.boundary_candidate_limited == candidate_limited
    assert result.boundary_sampling_limited == sampling_limited
    assert result.boundary_unsupported == int(observed > 0)
