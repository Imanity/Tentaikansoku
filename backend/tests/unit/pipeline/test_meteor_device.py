from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.meteors import DetectParams
from tentaikansoku.pipeline.alignment import TransformSpec
from tentaikansoku.pipeline.operators import meteor_detect


def test_gpu_is_default_and_cpu_can_be_selected_explicitly() -> None:
    assert meteor_detect.MeteorParams().background_device == "auto"
    assert meteor_detect.MeteorParams(background_device="cpu").background_device == "cpu"


@pytest.mark.parametrize("device", ["cuda", "metal"])
def test_unavailable_accelerator_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    proxy = tmp_path / "frame.npy"
    sky = tmp_path / "sky.npy"
    np.save(proxy, np.full((64, 96, 3), 2000, np.uint16))
    np.save(sky, np.ones((64, 96), dtype=bool))
    transform = TransformSpec(model="homography", matrix=np.eye(3).tolist())

    attempts = 0

    def unavailable(*args: object, **kwargs: object) -> np.ndarray:
        nonlocal attempts
        attempts += 1
        raise AccelerationUnavailableError("test device unavailable")

    monkeypatch.setattr(meteor_detect, f"temporal_background_{device}", unavailable)
    result = meteor_detect.detect_frame(
        1,
        sources=[(str(proxy), transform)] * 3,
        camera=None,
        width=96,
        height=64,
        scale=1.0,
        mask_path=None,
        sky_path=str(sky),
        window=1,
        params=DetectParams(),
        background_device=device,
    )
    assert result == []
    assert attempts == 1
