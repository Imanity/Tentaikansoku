from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.segment import (
    LABEL_GROUND,
    LABEL_SKY,
    Stroke,
    rasterize_strokes,
    segment_sky,
)
from tentaikansoku.core.sky_model import sky_model_probability, sky_model_tensor
from tentaikansoku.testing.synthetic import sky_mask_truth

from .test_segment import CLOUD_SPEC, _cloud_frames, _iou


def test_model_input_uses_rgb_imagenet_normalization_without_mutating_linear_data() -> None:
    image = np.zeros((20, 40, 3), np.float32)
    image[..., 0] = 1
    before = image.copy()
    tensor = sky_model_tensor(image)
    assert tensor.shape == (1, 3, 320, 320)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    assert tensor[0, 0].mean() > tensor[0, 2].mean()
    np.testing.assert_array_equal(image, before)
    with pytest.raises(InvalidInputError):
        sky_model_tensor(image[..., 0])


def test_uniform_model_output_is_not_stretched_into_false_classes() -> None:
    for level in (0.0, 0.03, 0.5, 0.99, 1.0):
        probability = sky_model_probability(np.full((1, 1, 320, 320), level, np.float32))
        assert probability.shape == (320, 320)
        np.testing.assert_allclose(probability, level)
    for invalid in (
        np.full((1, 1, 320, 320), np.nan),
        np.ones((32, 32)),
        np.full((1, 1, 320, 320), 2.0),
    ):
        with pytest.raises(InvalidInputError):
            sky_model_probability(invalid)


def test_probability_fusion_repairs_cloud_but_keeps_ground_and_brush_constraints() -> None:
    truth = sky_mask_truth(CLOUD_SPEC)
    probability = np.where(truth, 0.96, 0.04).astype(np.float32)
    frames = list(_cloud_frames())
    classic = segment_sky(frames)
    fused = segment_sky(frames, sky_probability=probability)
    assert _iou(fused.mask >= 0.5, truth) > _iou(classic.mask >= 0.5, truth) + 0.01
    assert _iou(fused.mask >= 0.5, truth) >= 0.99
    assert _iou(fused.mask < 0.5, ~truth) >= 0.98
    assert fused.model_disagreement > 0.01
    strokes = [Stroke("ground", 0.01, ((0.5, 0.1),)), Stroke("sky", 0.01, ((0.5, 0.95),))]
    labels = rasterize_strokes(strokes, truth.shape[1], truth.shape[0])
    edited = segment_sky(frames, sky_probability=probability, strokes=strokes)
    assert (edited.mask[labels == LABEL_GROUND] == 0).all()
    assert (edited.mask[labels == LABEL_SKY] == 1).all()


def test_uncertain_model_preserves_classic_decision_and_invalid_probabilities_fail() -> None:
    frames = list(_cloud_frames())
    classic = segment_sky(frames)
    uncertain = segment_sky(frames, sky_probability=np.full((320, 320), 0.5, np.float32))
    assert _iou(uncertain.mask >= 0.5, classic.mask >= 0.5) >= 0.999
    for invalid in (np.full((5, 5), np.nan), np.full((5, 5), -0.1), np.ones((5, 5, 3))):
        with pytest.raises(InvalidInputError):
            segment_sky(frames, sky_probability=invalid)
