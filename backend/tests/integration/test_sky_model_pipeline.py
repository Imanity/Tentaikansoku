from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tentaikansoku.pipeline.models import SkyModelInput
from tentaikansoku.pipeline.operators import segment
from tentaikansoku.services import project_service
from tentaikansoku.testing.synthetic import sky_mask_truth

from .api_helpers import run_and_wait
from .test_review_api import SPEC, _project


def test_default_auto_uses_installed_model_on_gpu_and_brush_rerun_keeps_upstream_cache(
    client: TestClient, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        project_service, "sky_model_input", lambda _root: SkyModelInput(availability="ready")
    )
    predictions: list[str] = []

    class Predictor:
        device = "cuda"
        fallback_reason = None

        def predict(self, image: np.ndarray) -> np.ndarray:
            predictions.append("predict")
            return cv2.resize(sky_mask_truth(SPEC).astype(np.float32), (320, 320))

    @contextmanager
    def open_model(asset: SkyModelInput, device: str, check: Any) -> Iterator[Predictor]:
        assert device == "cuda"
        check()
        yield Predictor()

    monkeypatch.setattr(segment, "open_sky_predictor", open_model)
    pid = _project(client, workspace, frames=5)
    assert run_and_wait(client, pid, target="segment")["status"] == "done"
    assert len(predictions) == 3
    events = client.get(f"/api/projects/{pid}/events").json()
    metrics = {
        e["payload"]["name"]: e["payload"]["value"]
        for e in events
        if e["type"] == "metric" and e["step"] == "segment"
    }
    assert metrics["model_used"] == 1
    assert metrics["model_cuda"] == 1

    response = client.put(
        f"/api/projects/{pid}/inputs/mask-strokes",
        json={"strokes": [{"label": "sky", "radius": 0.01, "points": [[0.5, 0.5]]}]},
    )
    assert response.status_code == 200
    job = run_and_wait(client, pid, target="segment")
    assert job["status"] == "done"
    events = client.get(f"/api/projects/{pid}/events").json()
    statuses = {
        e["step"]: e["payload"]["status"]
        for e in events
        if e["type"] == "step.status" and e.get("job_id") == job["id"]
    }
    assert statuses["ingest"] == "cached"
    assert statuses["decode"] == "cached"
    assert statuses["segment"] == "done"


def test_explicit_ai_without_model_does_not_silently_cache_classic_result(
    client: TestClient, workspace: Path
) -> None:
    pid = _project(client, workspace, frames=2)
    response = client.put(f"/api/projects/{pid}/steps/segment/params", json={"method": "ai"})
    assert response.status_code == 200
    job = run_and_wait(client, pid, target="segment")
    assert job["status"] == "failed"
    assert "天空模型未就绪" in job["error"]
