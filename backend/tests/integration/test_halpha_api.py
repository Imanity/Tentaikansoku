"""Hα 输入、快照隔离、缓存依赖与恢复；使用自有合成数据，无网络。"""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.pipeline.alignment import CameraSpec, TransformSet
from tentaikansoku.pipeline.operator import get_input, get_optional_input
from tentaikansoku.pipeline.operators.halpha import HalphaProject, HalphaSolve
from tentaikansoku.pipeline.operators.halpha_prototype import HalphaProjection, SkySolution
from tentaikansoku.pipeline.panorama import PanoramaView

from .api_helpers import create_project, run_and_wait, wait_job
from .test_sky_enhance_pipeline import _write_sequence


def _steps(client: TestClient, pid: str):
    return {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}


def _statuses(client: TestClient, pid: str, jid: str):
    return {
        e["step"]: e["payload"]["status"]
        for e in client.get(f"/api/projects/{pid}/events", params={"job_id": jid}).json()
        if e["type"] == "step.status"
    }


def test_halpha_enable_draft_reuse_export_disable_and_reopen(
    client: TestClient, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photos = workspace / "photos"
    _write_sequence(photos)
    p = create_project(client, workspace, template="fixed")
    pid = p["id"]
    root = Path(p["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    assert run_and_wait(client, pid, timeout=120)["status"] == "done"
    baseline = _steps(client, pid)
    baseline_pixels = np.load(
        root / "cache/artifacts" / baseline["paste"]["cache_key"] / "result.npy"
    ).copy()
    directory = workspace / "survey"
    directory.mkdir()
    for name in ["Halpha_map.fits", "Halpha_error.fits", "Halpha_mask.fits"]:
        (directory / name).write_bytes(b"test")
    monkeypatch.setattr(
        "tentaikansoku.services.halpha_service.importlib.util.find_spec", lambda _: object()
    )

    def solve(self, ctx, inputs, params):
        transforms = get_input(inputs, "transforms", TransformSet)
        w, h = transforms.width, transforms.height
        return {
            "solution": SkySolution(
                camera=CameraSpec.from_core(CameraModel.from_focal_35mm(w, h, 14)),
                rotation=np.eye(3).tolist(),
                matches=80,
                validation_rms_px=0.2,
                validation_p95_px=0.4,
                support=[(8, 8), (w - 9, 8), (w - 9, h * 0.8), (8, h * 0.8)],
            )
        }

    def project(self, ctx, inputs, params):
        solution = get_input(inputs, "solution", SkySolution)
        view = get_optional_input(inputs, "view", PanoramaView)
        panorama = view is not None and not view.native
        w, h = (
            (view.width, view.height)
            if panorama
            else (solution.camera.width, solution.camera.height)
        )
        y, x = np.mgrid[:h, :w]
        data = np.zeros((h, w, 3), np.float32)
        data[..., 0] = 10 + 40 * np.exp(
            -((x - w * 0.55) ** 2 + (y - h * 0.3) ** 2) / (w * 0.1) ** 2
        )
        data[..., 1] = 0.1
        data[..., 2] = 1
        np.save(ctx.workdir / "projection.npy", data)
        np.save(ctx.workdir / "statistics.npy", data)
        return {
            "projection": HalphaProjection(
                file="projection.npy",
                stats_file="statistics.npy",
                width=w,
                height=h,
                hashes={"test": "recorded"},
                panorama=panorama,
            )
        }

    monkeypatch.setattr(HalphaSolve, "run", solve)
    monkeypatch.setattr(HalphaProject, "run", project)
    settings = {
        "enabled": True,
        "strength": 0.35,
        "directory": str(directory),
        "clear_above": 0.65,
        "exclusions": [],
    }
    info = client.get(f"/api/projects/{pid}/inputs/halpha").json()
    assert not info["settings"]["enabled"]
    draft = client.post(
        f"/api/projects/{pid}/halpha-previews",
        json={"settings": settings, "expected_key": baseline["paste"]["cache_key"]},
    )
    assert draft.status_code == 202, draft.text
    preview = wait_job(client, pid, draft.json()["job"]["id"])
    assert preview["status"] == "done", preview
    assert not client.get(f"/api/projects/{pid}/inputs/halpha").json()["settings"]["enabled"]
    assert _steps(client, pid)["paste"]["cache_key"] == baseline["paste"]["cache_key"]
    before = client.get(f"/api/projects/{pid}/halpha-previews/{draft.json()['cache_key']}").json()
    assert client.get(before["result_url"]).status_code == 200
    assert client.put(f"/api/projects/{pid}/inputs/halpha", json=settings).status_code == 200
    enabled = run_and_wait(client, pid, timeout=120)
    assert enabled["status"] == "done", enabled
    first = _steps(client, pid)
    assert all(
        first[s]["cache_key"] == baseline[s]["cache_key"]
        for s in ["decode", "stack", "ground", "stars", "extract"]
    )
    results = client.get(f"/api/projects/{pid}/results").json()
    assert any(x["layer"] == "halpha" for x in results["layers"])
    assert any(x["format"] == "metadata" for x in results["exports"])
    for export in results["exports"]:
        assert client.get(export["url"]).status_code == 200
    assert client.get(f"/api/projects/{pid}/inputs/halpha").json()["source_hashes"] == {
        "test": "recorded"
    }
    stale = client.post(
        f"/api/projects/{pid}/halpha-previews",
        json={"settings": settings, "expected_key": baseline["paste"]["cache_key"]},
    )
    assert stale.status_code == 409
    settings["strength"] = 0.6
    client.put(f"/api/projects/{pid}/inputs/halpha", json=settings)
    again = run_and_wait(client, pid, timeout=120)
    assert again["status"] == "done", again
    statuses = _statuses(client, pid, again["id"])
    assert all(statuses[s] == "cached" for s in ["ha_solve", "ha_project", "ha_layer", "stack"])
    assert statuses["ha_apply"] == "done"
    # 区域只使增强层失效，定位 / 科学投影继续命中。
    settings["exclusions"] = [{"label": "exclude", "radius": 0.04, "points": [[0.5, 0.25]]}]
    client.put(f"/api/projects/{pid}/inputs/halpha", json=settings)
    changed = run_and_wait(client, pid, timeout=120)
    statuses = _statuses(client, pid, changed["id"])
    assert statuses["ha_project"] == "cached"
    assert statuses["ha_layer"] == "done"
    settings["enabled"] = False
    client.put(f"/api/projects/{pid}/inputs/halpha", json=settings)
    restored = run_and_wait(client, pid)
    assert restored["status"] == "done"
    final = _steps(client, pid)
    assert len(final) == 18
    assert {s: v["cache_key"] for s, v in final.items()} == {
        s: v["cache_key"] for s, v in baseline.items()
    }
    np.testing.assert_array_equal(
        np.load(root / "cache/artifacts" / final["paste"]["cache_key"] / "result.npy"),
        baseline_pixels,
    )
    client.post("/api/projects/open", json={"path": str(root)})
    saved = client.get(f"/api/projects/{pid}/inputs/halpha").json()["settings"]
    assert not saved["enabled"]
    assert saved["exclusions"] == settings["exclusions"]


def test_halpha_rejects_missing_source_and_keeps_disabled_legacy_graph(
    client: TestClient, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = create_project(client, workspace, template="fixed")
    pid = p["id"]
    keys = {s: v["cache_key"] for s, v in _steps(client, pid).items()}
    monkeypatch.setattr(
        "tentaikansoku.services.halpha_service.importlib.util.find_spec", lambda _: object()
    )
    response = client.put(
        f"/api/projects/{pid}/inputs/halpha", json={"enabled": True, "directory": str(workspace)}
    )
    assert response.status_code == 400
    assert response.json()["error"]["message_key"] == "errors.halpha_source"
    client.put(f"/api/projects/{pid}/inputs/halpha", json={"enabled": True, "strength": 0})
    assert {s: v["cache_key"] for s, v in _steps(client, pid).items()} == keys
    monkeypatch.setattr(
        "tentaikansoku.services.halpha_service.importlib.util.find_spec", lambda _: None
    )
    assert (
        client.put(f"/api/projects/{pid}/inputs/halpha", json={"enabled": True}).json()["error"][
            "message_key"
        ]
        == "errors.halpha_dependencies"
    )


def test_zero_halpha_region_is_an_exact_legacy_bypass_without_optional_dependencies(
    client: TestClient, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = create_project(client, workspace, template="fixed")["id"]
    before = {s: v["cache_key"] for s, v in _steps(client, pid).items()}
    monkeypatch.setattr(
        "tentaikansoku.services.halpha_service.importlib.util.find_spec", lambda _: None
    )
    response = client.put(
        f"/api/projects/{pid}/inputs/halpha",
        json={"enabled": True, "strength": 0.35, "clear_above": 0},
    )
    assert response.status_code == 200
    assert {s: v["cache_key"] for s, v in _steps(client, pid).items()} == before
