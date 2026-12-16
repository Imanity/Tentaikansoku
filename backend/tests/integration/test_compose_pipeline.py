"""M3：带地平线的合成广角序列跑完整管线——天地分离、天空 / 地景分别堆栈、合成、导出。"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import (
    RenderOptions,
    SkySpec,
    ground_truth,
    sky_frame,
    sky_mask_truth,
)

from .api_helpers import create_project, run_and_wait, use_camera_frame

SPEC = SkySpec(
    640,
    420,
    focal_35mm=14.0,
    k1=-0.02,
    interval_s=30.0,
    n_stars=1800,
    seed=4,
    trees=3,
    render=RenderOptions(psf_sigma=1.3, gradient=0.0, read_noise=0.004),
)
N, STEP = 7, 6


def _write_sequence(folder: Path) -> None:
    folder.mkdir()
    for i in range(N):
        frame, _ = sky_frame(i * STEP, SPEC)
        seconds = 12 + i * STEP * 30
        stamp = f"2026:08:12 20:{seconds // 60:02d}:{seconds % 60:02d}"
        exif = SyntheticExif(datetime_original=stamp, focal_35mm=14)
        write_synthetic_jpeg(folder / f"SKY_{i:03d}.jpg", frame, exif=exif)


def _artifact(project_dir: Path, key: str, filename: str) -> Path:
    path = project_dir / "cache" / "artifacts" / key / filename
    assert path.is_file(), path
    return path


def test_sky_ground_pipeline(client: TestClient, workspace: Path) -> None:
    photos = workspace / "photos"
    _write_sequence(photos)
    project = create_project(client, workspace, template=None)
    pid = project["id"]
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    use_camera_frame(client, pid)  # 本用例在相机坐标中验证地景与蒙版

    job = run_and_wait(client, pid, timeout=180)
    assert job["status"] == "done", job

    summary = client.get(f"/api/projects/{pid}").json()
    steps = {s["id"]: s for s in summary["steps"]}
    assert {p["name"] for p in steps["segment"]["previews"]} == {"mask"}
    # 默认天空用全部帧（逐帧校正背景后合成）、地景用单帧；完整序列仍用于分析、对齐与流星检测。
    assert "progress" in {p["name"] for p in steps["stack"]["previews"]}
    events = client.get(f"/api/projects/{pid}/events").json()
    progress = [
        e["payload"]["value"]
        for e in events
        if e["type"] == "metric"
        and e["step"] == "stack"
        and e["payload"]["name"] == "progress_frames"
    ]
    assert progress[-1] == N
    for step, default in (("stack", 0), ("ground", 1)):
        assert (
            client.get(f"/api/projects/{pid}/steps/{step}/params").json()["values"]["max_frames"]
            == default
        )
        assert any(
            e["type"] == "metric"
            and e["step"] == step
            and e["payload"]["name"] == "frames_stacked"
            and e["payload"]["value"] == (default or N)
            for e in events
        )
    assert client.get(f"/api/projects/{pid}/meteors").json()["frames_checked"] == N
    assert {"result", "corners", "horizon"} <= {p["name"] for p in steps["compose"]["previews"]}

    # 蒙版（代理分辨率）与真值比较
    root = Path(project["path"])
    mask = np.load(_artifact(root, steps["segment"]["cache_key"], "mask.npy")) / 255
    truth = sky_mask_truth(SPEC)
    small_truth = cv2.resize(
        truth.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    pred = mask >= 0.5
    iou_ground = (~pred & ~small_truth).sum() / (~pred | ~small_truth).sum()
    assert iou_ground > 0.85

    frames = client.get(f"/api/projects/{pid}/frames").json()
    statuses = [f["alignment"]["status"] for f in frames["frames"]]
    assert statuses.count("reference") == 1
    assert statuses.count("ok") == N - 1
    assert frames["mask_overlay_url"]
    overlay = client.get(frames["mask_overlay_url"])
    assert overlay.headers["content-type"] == "image/png"

    results = client.get(f"/api/projects/{pid}/results").json()
    assert results["image"]["layer"] == "compose"
    assert [layer["layer"] for layer in results["layers"]] == ["compose", "sky", "ground"]
    assert {f["name"] for f in results["exports"]} == {"result.jpg", "result_linear_16bit.tif"}

    # 合成结果：地景处取地景堆栈（静止、清晰），天空处取天空堆栈
    composed = np.load(_artifact(root, steps["compose"]["cache_key"], "result.npy"), mmap_mode="r")
    assert composed.shape == (420, 640, 3)
    ground_rows = np.flatnonzero(~truth[:, 320])
    deep_ground = composed[ground_rows[-1] - 5, 300:340].mean()
    assert 0.005 < float(deep_ground) < 0.2
    assert not np.isnan(np.asarray(composed)).any()

    # 择优数量是独立步骤参数；不影响完整流星检测，也不重算分析 / 分割 / 对齐。
    for step, limit in (("stack", 3), ("ground", 2)):
        response = client.put(
            f"/api/projects/{pid}/steps/{step}/params", json={"max_frames": limit}
        )
        assert response.status_code == 200
    limited = run_and_wait(client, pid, timeout=180)
    assert limited["status"] == "done"
    limited_summary = client.get(f"/api/projects/{pid}").json()
    limited_steps = {s["id"]: s for s in limited_summary["steps"]}
    limited_events = [
        e for e in client.get(f"/api/projects/{pid}/events").json() if e["job_id"] == limited["id"]
    ]
    for step in ("analyze", "segment", "align", "meteors"):
        assert limited_steps[step]["cache_key"] == steps[step]["cache_key"]
        assert any(
            e["type"] == "step.status" and e["step"] == step and e["payload"]["status"] == "cached"
            for e in limited_events
        )
    for step, limit in (("stack", 3), ("ground", 2)):
        assert any(
            e["type"] == "metric"
            and e["step"] == step
            and e["payload"]["name"] == "frames_stacked"
            and e["payload"]["value"] == limit
            for e in limited_events
        )
    assert client.get(f"/api/projects/{pid}/meteors").json()["frames_checked"] == N
    assert client.get(f"/api/projects/{pid}/results").json()["image"]["fresh"]
    fractions = [
        e["payload"]["fraction"]
        for e in limited_events
        if e["type"] == "step.progress"
        and e["step"] == "ground"
        and e["payload"].get("fraction") is not None
    ]
    assert all(right >= left - 1e-8 for left, right in pairwise(fractions))

    # 0 为不限量，超过可用帧数时用尽所有可用帧，不补重复帧。
    for step in ("stack", "ground"):
        assert (
            client.put(
                f"/api/projects/{pid}/steps/{step}/params", json={"max_frames": 0}
            ).status_code
            == 200
        )
    unlimited = run_and_wait(client, pid, timeout=180)
    assert unlimited["status"] == "done"
    unlimited_events = [
        e
        for e in client.get(f"/api/projects/{pid}/events").json()
        if e["job_id"] == unlimited["id"]
    ]
    # 天空 0 即默认值，与第一次运行同一缓存（已在上面验证用满 N 帧）
    assert any(
        e["type"] == "metric"
        and e["step"] == "ground"
        and e["payload"]["name"] == "frames_stacked"
        and e["payload"]["value"] == N
        for e in unlimited_events
    )

    # 保留多帧降噪后的精度门槛；不要求有噪声的默认单帧达到同一降噪指标。
    unlimited_steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    ground = np.load(
        _artifact(root, unlimited_steps["ground"]["cache_key"], "result.npy"), mmap_mode="r"
    )
    inner = cv2.erode((~truth).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    lum = np.asarray(ground, dtype=np.float32).mean(axis=2)
    texture = np.nan_to_num(ground_truth(SPEC), nan=0.0)
    assert np.corrcoef(lum[inner], texture[inner])[0, 1] > 0.9
