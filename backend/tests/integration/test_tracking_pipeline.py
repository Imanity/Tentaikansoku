"""STK-10 / STK-11：赤道仪跟踪拍摄——天空来自跟踪帧，地景与天地分离来自未跟踪的地景帧。"""

from __future__ import annotations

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
    tracked_frame,
)

from .api_helpers import create_project, run_and_wait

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
N, STEP = 6, 8  # 跟踪帧之间相隔 8 × 30 秒：地景每帧转动约 1°


def _stamp(index: int) -> SyntheticExif:
    seconds = 12 + index * int(SPEC.interval_s)
    return SyntheticExif(
        datetime_original=f"2026:08:12 20:{seconds // 60:02d}:{seconds % 60:02d}", focal_35mm=14
    )


def _write(folder: Path) -> None:
    folder.mkdir()
    # 地景帧：跟踪开始前未跟踪拍摄（与第 0 帧的相机姿态相同）
    write_synthetic_jpeg(folder / "A_ground.jpg", sky_frame(0, SPEC)[0], exif=_stamp(0))
    for i in range(1, N + 1):
        frame = tracked_frame(i * STEP, SPEC, start=0)
        write_synthetic_jpeg(folder / f"B_track_{i:02d}.jpg", frame, exif=_stamp(i * STEP))


def _image(root: Path, key: str) -> np.ndarray:
    return np.asarray(np.load(root / "cache" / "artifacts" / key / "result.npy"))


def test_tracked_sky_with_a_separate_ground_frame(client: TestClient, workspace: Path) -> None:
    photos = workspace / "photos"
    _write(photos)
    project = create_project(client, workspace, template=None)
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    summary = client.put(f"/api/projects/{pid}/template", json={"template": "tracking"}).json()
    assert (summary["template"]["id"], summary["preset"]) == ("tracking", "tracking")
    # 显式测试多帧天空，确认指定地景帧不会进入天空堆栈。
    client.put(f"/api/projects/{pid}/steps/stack/params", json={"max_frames": 0})
    client.put(f"/api/projects/{pid}/review-policy", json={"policy": "never"})
    assert run_and_wait(client, pid, target="ingest")["status"] == "done"
    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    ground_id = next(f["id"] for f in frames if f["name"] == "A_ground.jpg")
    resp = client.put(f"/api/projects/{pid}/inputs/ground-frames", json={"frames": [ground_id]})
    assert resp.json() == {"frames": [ground_id]}
    assert client.get(f"/api/projects/{pid}/frames").json()["ground_frames"] == [ground_id]
    assert run_and_wait(client, pid, timeout=300)["status"] == "done"
    scenario = client.get(f"/api/projects/{pid}/scenario").json()
    assert (scenario["scene"], scenario["recommended_template"]) == ("tracking", "tracking")

    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    events = client.get(f"/api/projects/{pid}/events").json()
    metrics = {
        (e["step"], e["payload"]["name"]): e["payload"]["value"]
        for e in events
        if e["type"] == "metric" and not e["payload"].get("frame_id")
    }
    assert metrics[("stack", "frames_stacked")] == N  # 地景帧不进入天空堆栈
    assert metrics[("stack", "ground_motion_max_px")] > 5  # 地景在跟踪帧中明显移动

    # 天地分离来自地景帧：与地景帧的真值蒙版一致
    small = np.load(root / "cache" / "artifacts" / steps["segment"]["cache_key"] / "mask.npy")
    truth = sky_mask_truth(SPEC)
    sky = cv2.resize(small, (SPEC.width, SPEC.height), interpolation=cv2.INTER_LINEAR) > 127
    iou = (sky & truth).sum() / (sky | truth).sum()
    assert iou > 0.93  # 只有一张地景帧：没有星点移动的线索，靠地平线剪影

    # 合成结果：地景是地景帧的地景（清晰、位置不变）；地平线上方的天空没有混进移动的地景
    composed = _image(root, steps["compose"]["cache_key"]).mean(axis=2)
    ground = ground_truth(SPEC)
    inner_ground = cv2.erode((~truth).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    corr = np.corrcoef(composed[inner_ground], ground[inner_ground])[0, 1]
    assert corr > 0.75  # 只有一张地景帧，没有堆栈降噪：受单帧噪声限制（实测 0.84）
    sky_stack = _image(root, steps["stack"]["cache_key"]).mean(axis=2)
    above = cv2.dilate((~truth).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & truth
    # 地平线上方一带：天空背景（中值）与远处天空一致，不会被移动的暗地景拉低
    far_sky = truth & ~cv2.dilate((~truth).astype(np.uint8), np.ones((81, 81), np.uint8)).astype(
        bool
    )
    assert abs(np.median(sky_stack[above]) - np.median(sky_stack[far_sky])) < 0.01
