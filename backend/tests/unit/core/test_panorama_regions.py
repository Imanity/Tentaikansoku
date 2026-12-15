"""PANO-06：少量局部云区不能被全局中位数和P95掩盖。"""

import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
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
