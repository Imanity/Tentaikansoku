"""几何修正随 TransformSpec 持久化；旧产物和非法网格的边界。"""

import numpy as np
import pytest
from pydantic import ValidationError

from tentaikansoku.pipeline.alignment import ResidualGridSpec, TransformSpec


def test_transform_roundtrip_preserves_grid_and_reads_legacy_spec() -> None:
    old = TransformSpec(model="homography", matrix=np.eye(3).tolist())
    assert old.residual_grid is None
    grid = ResidualGridSpec(width=100, height=80, offsets=[[(0.4, 0.2)] * 3] * 3)
    spec = old.model_copy(update={"residual_grid": grid})
    restored = TransformSpec.model_validate_json(spec.model_dump_json())
    x, y = restored.to_core(None).to_reference(np.array([30.0]), np.array([40.0]))
    assert x[0] == pytest.approx(30.4)
    assert y[0] == pytest.approx(40.2)


@pytest.mark.parametrize(
    "offsets",
    [
        [[(0.0, 0.0)]],
        [[(0.0, 0.0)] * 2, [(0.0, 0.0)]],
        [[(float("nan"), 0.0)] * 2] * 2,
        [[(4.0, 0.0)] * 2] * 2,
    ],
)
def test_invalid_grid_is_rejected(offsets: list[list[tuple[float, float]]]) -> None:
    with pytest.raises(ValidationError):
        ResidualGridSpec(width=100, height=80, offsets=offsets)


def test_noninvertible_grid_is_rejected_at_model_boundary() -> None:
    with pytest.raises(ValidationError):
        ResidualGridSpec(width=10, height=10, offsets=[[(3.0, 0.0), (-3.0, 0.0)]] * 2)
