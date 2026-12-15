"""PANO-06：不能用RGB平均误差改善掩盖色差 / 某通道退化。"""

import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.panorama_validation import background_errors, background_rejection


def test_detects_chromatic_regression_despite_large_achromatic_improvement() -> None:
    reference = background_errors([np.full((100, 3), 0.01, np.float32)])
    candidate = np.full((100, 3), 0.001, np.float32)
    candidate[:, 0] += 0.001
    error = background_errors([candidate])
    assert error.median < reference.median * 0.2
    assert error.chroma_median == pytest.approx(0.0005)
    assert background_rejection(error, [reference]) == "color_validation_failed"


def test_each_channel_and_each_pair_must_preserve_independent_quality() -> None:
    reference = np.tile(np.array([0.001, 0.01, 0.01], np.float32), (100, 1))
    candidate = np.tile(np.array([0.002, 0.002, 0.002], np.float32), (100, 1))
    assert (
        background_rejection(background_errors([candidate]), [background_errors([reference])])
        == "color_validation_failed"
    )
    first, second = np.full((100, 3), 0.01, np.float32), np.full((100, 3), 0.001, np.float32)
    bad_pair = background_errors([first * 0.1, second * 2])
    assert (
        background_rejection(bad_pair, [background_errors([first, second])]) == "validation_failed"
    )
    assert (
        background_rejection(background_errors([first * 0.5]), [background_errors([first])]) is None
    )


def test_rejects_invalid_or_incompatible_validation_samples() -> None:
    with pytest.raises(InvalidInputError):
        background_errors([])
    with pytest.raises(InvalidInputError):
        background_errors([np.full((5, 3), np.nan, np.float32)])
    data = background_errors([np.zeros((5, 3), np.float32)])
    with pytest.raises(InvalidInputError):
        background_rejection(data, [])
