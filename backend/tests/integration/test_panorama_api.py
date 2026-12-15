"""天空全景：真实算子、局部数量、时间轴、透明导出与缓存隔离。"""

from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import RenderOptions, SkySpec, sky_frame

from .api_helpers import create_project, run_and_wait, wait_job


def _sequence(path: Path, *, background_drift: bool = False, spatial_drift: bool = False) -> None:
    path.mkdir()
    spec = SkySpec(
        width=640,
        height=426,
        n_stars=2500,
        interval_s=600,
        seed=17,
        render=RenderOptions(background=0.02, gradient=0, read_noise=0.0002, shot_noise=0.0002),
    )
    start = datetime(2026, 8, 12, 20)
    for i in range(7):
        image, _ = sky_frame(i, spec)
        if background_drift:
            image = np.repeat(image[..., None], 3, axis=2)
            image += np.array([0.0015, 0.0008, 0.002], np.float32) * (i - 3)
        if spatial_drift:
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=2)
            y, x = np.mgrid[-1 : 1 : complex(426), -1 : 1 : complex(640)].astype(np.float32)
            field = (x * 0.002 + y * 0.001 + x * y * 0.001) * (i - 3)
            image += field[..., None] * np.array([1, 0.7, 1.2], np.float32)
        write_synthetic_jpeg(
            path / f"sky_{i:02}.jpg",
            image,
            exif=SyntheticExif(
                datetime_original=(start + timedelta(seconds=i * 600)).strftime("%Y:%m:%d %H:%M:%S")
            ),
        )


def _job(client: TestClient, pid: str, endpoint: str, payload: dict) -> dict:
    response = client.post(f"/api/projects/{pid}/panorama/{endpoint}", json=payload)
    assert response.status_code == 202, response.text
    result = response.json()
    finished = wait_job(client, pid, result["job"]["id"], timeout=120)
    assert finished["status"] == "done", finished.get("error")
    return result


def test_panorama_build_timeline_export_and_invalidation(
    client: TestClient, workspace: Path
) -> None:
    photos = workspace / "photos"
    _sequence(photos)
    project = create_project(client, workspace, template="fixed")
    pid, root = project["id"], Path(project["path"])
    assert not client.get(f"/api/projects/{pid}/panorama").json()["ready"]

    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    assert run_and_wait(client, pid, target="scenario")["status"] == "done"
    assert run_and_wait(client, pid, target="segment")["status"] == "done"
    built = _job(client, pid, "build", {})
    info = client.get(f"/api/projects/{pid}/panorama").json()
    assert info["atlas_key"] == built["cache_key"]
    assert len(info["frames"]) >= 6
    atlas_dir = root / "cache/artifacts" / info["atlas_key"]
    coverage = np.load(atlas_dir / "coverage.npy")
    sources = np.load(atlas_dir / "source.npy")
    assert coverage.max() == 1
    assert len(np.unique(sources[sources >= 0])) > 1
    assert (coverage == 0).any()
    assert not list(atlas_dir.glob("_*.npy"))
    baseline = {s["id"]: s["cache_key"] for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    diagnostic = _job(client, pid, "gain-diagnostics", {})
    diagnostic_output = client.get(
        f"/api/projects/{pid}/panorama/outputs/{diagnostic['cache_key']}"
    ).json()
    assert diagnostic_output["gain_diagnostic"]["applied"] is False
    assert diagnostic_output["gain_diagnostic"]["growth_filter"] == "noise_chi2"
    assert (
        diagnostic_output["gain_diagnostic"]["photometry_method"]
        == "background_plane_correlated_noise"
    )
    measurements = next(f for f in diagnostic_output["exports"] if f["name"] == "measurements.npz")
    with np.load(BytesIO(client.get(measurements["url"]).content), allow_pickle=False) as data:
        assert data["growth_error"].dtype == np.float64
        assert data["growth_error"].shape == data["growth"].shape
    assert diagnostic_output["gain_diagnostic"]["fit"]["reason"] != "passed"
    report_file = next(
        f for f in diagnostic_output["exports"] if f["name"] == "gain-diagnostic.json"
    )
    report = client.get(report_file["url"])
    assert report.status_code == 200
    assert "source" not in report.text
    assert str(workspace) not in report.text
    latest_info = client.get(f"/api/projects/{pid}/panorama").json()
    assert latest_info["gain_diagnostic_key"] == diagnostic["cache_key"]
    assert latest_info["atlas_key"] == built["cache_key"]
    assert _job(client, pid, "gain-diagnostics", {})["cache_key"] == diagnostic["cache_key"]
    assert np.array_equal(sources, np.load(atlas_dir / "source.npy"))
    view = {"width": 512, "height": 342, "fov_degrees": 100, "time_seconds": info["time_min"]}
    first = _job(client, pid, "views", {"atlas_key": info["atlas_key"], "view": view})
    first_pixels = np.load(root / "cache/artifacts" / first["cache_key"] / "view.npy")
    view["time_seconds"] = info["time_max"]
    second = _job(client, pid, "views", {"atlas_key": info["atlas_key"], "view": view})
    second_pixels = np.load(root / "cache/artifacts" / second["cache_key"] / "view.npy")
    assert np.mean(np.abs(second_pixels - first_pixels)) > 1e-5
    assert client.get(f"/api/projects/{pid}/panorama").json()["atlas_key"] == info["atlas_key"]
    assert baseline == {
        s["id"]: s["cache_key"] for s in client.get(f"/api/projects/{pid}").json()["steps"]
    }
    view["ground_frame"] = info["frames"][2]["id"]
    for fmt in ("png16", "tiff16"):
        exported = _job(
            client,
            pid,
            "views",
            {"atlas_key": info["atlas_key"], "view": view, "export": True, "format": fmt},
        )
        files = client.get(f"/api/projects/{pid}/panorama/outputs/{exported['cache_key']}").json()[
            "exports"
        ]
        photo = next(f for f in files if f["format"] == fmt)
        response = client.get(photo["url"])
        assert response.status_code == 200
        pixels = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_UNCHANGED)
        assert pixels.shape == (342, 512, 4)
        assert pixels.dtype == np.uint16
        assert (pixels[..., 3] > 0).mean() > 0.5
    bad = {**view, "time_seconds": info["time_max"] + 1}
    assert (
        client.post(
            f"/api/projects/{pid}/panorama/views",
            json={"atlas_key": info["atlas_key"], "view": bad},
        ).status_code
        == 400
    )
    multi = _job(client, pid, "build", {"max_frames": 3, "view": view})
    multi_coverage = np.load(root / "cache/artifacts" / multi["cache_key"] / "coverage.npy")
    assert multi_coverage.max() == 3
    assert (multi_coverage == 1).any()
    assert (
        client.post(
            f"/api/projects/{pid}/panorama/views",
            json={"atlas_key": info["atlas_key"], "view": view},
        ).status_code
        == 409
    )
    current = client.get(f"/api/projects/{pid}/panorama").json()
    assert current["settings"]["max_frames"] == 3
    assert current["settings"]["view"]["ground_frame"] == view["ground_frame"]
    # 清理不用的缓存不应删除当前天空；重新打开项目也保留选源与取景。
    cleaned = client.post(f"/api/projects/{pid}/cache/clean", json={"scope": "unused"})
    assert cleaned.status_code == 200, cleaned.text
    reopened = client.post("/api/projects/open", json={"path": str(root)})
    assert reopened.status_code == 200
    assert client.get(f"/api/projects/{pid}/panorama").json()["atlas_key"] == multi["cache_key"]
    assert (
        client.get(f"/api/projects/{pid}/panorama").json()["gain_diagnostic_key"]
        == diagnostic["cache_key"]
    )
    for projection in ("cylindrical", "equirectangular"):
        changed = {**view, "projection": projection, "fov_degrees": 150}
        _job(client, pid, "views", {"atlas_key": multi["cache_key"], "view": changed})
    full = {**view, "mode": "panorama"}
    full_job = _job(client, pid, "views", {"atlas_key": multi["cache_key"], "view": full})
    alpha = np.load(root / "cache/artifacts" / full_job["cache_key"] / "alpha.npy")
    assert (alpha == 0).any()
    feather = _job(client, pid, "build", {"max_frames": 1, "fusion": "feather"})
    feather_coverage = np.load(root / "cache/artifacts" / feather["cache_key"] / "coverage.npy")
    assert feather_coverage.max() == 2
    invalid = client.post(
        f"/api/projects/{pid}/panorama/views",
        json={
            "atlas_key": feather["cache_key"],
            "view": {"projection": "rectilinear", "fov_degrees": 200},
        },
    )
    assert invalid.status_code == 422
    # 上游结构化输入变化后旧全景不可继续导出。
    client.put(f"/api/projects/{pid}/sources", json={"paths": []})
    invalidated = client.get(f"/api/projects/{pid}/panorama").json()
    assert not invalidated["ready"]
    assert invalidated["gain_diagnostic_key"] is None


def test_panorama_background_matching_reduces_real_operator_seams(
    client: TestClient, workspace: Path
) -> None:
    photos = workspace / "photos"
    _sequence(photos, background_drift=True)
    project = create_project(client, workspace, template="fixed")
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    assert run_and_wait(client, pid, target="scenario")["status"] == "done"
    assert run_and_wait(client, pid, target="segment")["status"] == "done"
    original = _job(client, pid, "build", {"photometric": "none"})
    before_dir = root / "cache/artifacts" / original["cache_key"]
    before = np.load(before_dir / "sky.npy")
    labels = np.load(before_dir / "source.npy")
    corrected = _job(client, pid, "build", {"photometric": "offset"})
    after_dir = root / "cache/artifacts" / corrected["cache_key"]
    after = np.load(after_dir / "sky.npy")
    info = client.get(f"/api/projects/{pid}/panorama").json()
    assert info["photometry_applied"]
    assert info["photometry_after"] < info["photometry_before"] * 0.4
    # 只匹配颜色，不改变覆盖或单源来源；比较来源接缝的背景连续性。
    assert np.array_equal(labels, np.load(after_dir / "source.npy"))
    assert np.load(after_dir / "coverage.npy").max() == 1
    for source_id in np.unique(labels[labels >= 0]):
        difference = (after - before)[labels == source_id]
        # 同一来源内部只有常量偏移，星点 / 银河相对局部背景的对比度不被缩放。
        assert float(np.std(difference.astype(np.float64), axis=0).max()) < 1e-6
    seams = (labels[:, 1:] != labels[:, :-1]) & (labels[:, 1:] >= 0) & (labels[:, :-1] >= 0)
    faint = (before[:, 1:].max(axis=2) < 0.05) & (before[:, :-1].max(axis=2) < 0.05)
    before_error = float(np.median(np.abs(np.diff(before, axis=1))[seams & faint]))
    after_error = float(np.median(np.abs(np.diff(after, axis=1))[seams & faint]))
    assert after_error < before_error * 0.5, (before_error, after_error)
    events = client.get(
        f"/api/projects/{pid}/events", params={"job_id": corrected["job"]["id"]}
    ).json()
    assert any(
        e["step"] == "pano_geometry"
        and e["type"] == "step.status"
        and e["payload"]["status"] == "cached"
        for e in events
    )


def test_spatial_background_keeps_single_source_detail_and_improves_over_constant(
    client: TestClient,
    workspace: Path,
) -> None:
    photos = workspace / "photos"
    _sequence(photos, spatial_drift=True)
    project = create_project(client, workspace, template="fixed")
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    assert run_and_wait(client, pid, target="scenario")["status"] == "done"
    assert run_and_wait(client, pid, target="segment")["status"] == "done"
    constant = _job(client, pid, "build", {"photometric": "offset"})
    original = root / "cache/artifacts" / constant["cache_key"]
    spatial = _job(client, pid, "build", {"photometric": "quadratic"})
    corrected = root / "cache/artifacts" / spatial["cache_key"]
    info = client.get(f"/api/projects/{pid}/panorama").json()
    assert info["settings"]["photometric"] == "quadratic"
    assert info["photometry_model"] == "quadratic"
    assert not info["photometry_spatial_fallback"]
    labels = np.load(original / "source.npy")
    assert np.array_equal(labels, np.load(corrected / "source.npy"))
    assert np.array_equal(np.load(original / "coverage.npy"), np.load(corrected / "coverage.npy"))
    assert np.load(corrected / "coverage.npy").max() == 1
    before, after = np.load(original / "sky.npy"), np.load(corrected / "sky.npy")
    valid = (labels >= 0) & (
        cv2.erode(labels.astype(np.float32), np.ones((5, 5), np.uint8)) == labels
    )
    valid &= cv2.dilate(labels.astype(np.float32), np.ones((5, 5), np.uint8)) == labels
    # 跨来源边界以外只增加低频场，单源星点的高频结构不被平滑或混入别帧。
    high_frequency_change = cv2.Laplacian(after - before, cv2.CV_32F)
    assert np.quantile(np.abs(high_frequency_change[valid]), 0.95) < 1e-5
    events = client.get(
        f"/api/projects/{pid}/events", params={"job_id": spatial["job"]["id"]}
    ).json()
    metrics = {e["payload"]["name"]: e["payload"]["value"] for e in events if e["type"] == "metric"}
    assert metrics["photometry_spatial_validation"] < metrics["photometry_spatial_baseline"] * 0.9
    assert metrics["photometry_spatial_worsened_pairs"] == 0


def test_spatial_background_falls_back_when_only_two_sources_are_available(
    client: TestClient,
    workspace: Path,
) -> None:
    photos = workspace / "photos"
    _sequence(photos)
    project = create_project(client, workspace, template="fixed")
    pid = project["id"]
    paths = [str(p) for p in sorted(photos.glob("*.jpg"))[:2]]
    client.put(f"/api/projects/{pid}/sources", json={"paths": paths})
    assert run_and_wait(client, pid, target="scenario")["status"] == "done"
    assert run_and_wait(client, pid, target="segment")["status"] == "done"
    _job(client, pid, "build", {"photometric": "quadratic"})
    info = client.get(f"/api/projects/{pid}/panorama").json()
    assert info["photometry_spatial_fallback"]
    assert info["photometry_model"] in ("offset", "none")


def test_graph_cut_moves_single_source_seams_without_changing_coverage(
    client: TestClient,
    workspace: Path,
) -> None:
    photos = workspace / "photos"
    _sequence(photos, spatial_drift=True)
    project = create_project(client, workspace, template="fixed")
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    assert run_and_wait(client, pid, target="scenario")["status"] == "done"
    assert run_and_wait(client, pid, target="segment")["status"] == "done"
    quality = _job(client, pid, "build", {"fusion": "select"})
    graph = _job(client, pid, "build", {"fusion": "graph_cut"})
    old = root / "cache/artifacts" / quality["cache_key"]
    new = root / "cache/artifacts" / graph["cache_key"]
    before_labels = np.load(old / "source.npy")
    after_labels = np.load(new / "source.npy")
    assert np.any(before_labels != after_labels)
    assert np.array_equal(np.load(old / "coverage.npy"), np.load(new / "coverage.npy"))
    assert np.load(new / "coverage.npy").max() == 1
    same = before_labels == after_labels
    assert np.max(np.abs(np.load(new / "sky.npy")[same] - np.load(old / "sky.npy")[same])) == 0
    info = client.get(f"/api/projects/{pid}/panorama").json()
    assert info["seam_changed_fraction"] > 0
    assert info["settings"]["max_frames"] == 1
    assert (
        client.post(
            f"/api/projects/{pid}/panorama/build", json={"fusion": "graph_cut", "max_frames": 2}
        ).status_code
        == 422
    )
    events = client.get(f"/api/projects/{pid}/events", params={"job_id": graph["job"]["id"]}).json()
    metrics = {e["payload"]["name"]: e["payload"]["value"] for e in events if e["type"] == "metric"}
    assert metrics["seam_energy_after"] < metrics["seam_energy_before"]
    fractions = [
        e["payload"]["fraction"]
        for e in events
        if e["type"] == "step.progress"
        and e["step"] == "pano_atlas"
        and e["payload"].get("fraction") is not None
    ]
    assert fractions == sorted(fractions)
