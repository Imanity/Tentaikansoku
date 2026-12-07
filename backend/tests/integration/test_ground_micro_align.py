"""M3：地景平移微对齐——三脚架缓慢下沉 / 蠕动时整幅画面逐帧平移，地景合并前先对齐，细节更清晰。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from tentaikansoku.core.align.translation import highpass
from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import (
    RenderOptions,
    SkySpec,
    ground_truth,
    sky_frame,
    sky_mask_truth,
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
N, STEP = 7, 6
REF_INDEX = 1  # 故意不取中间帧，验证地景跟随用户指定的天空几何基准。
DRIFT = (0.8, 0.5)  # 每帧相对上一帧的平移；原始中间帧不动，手工基准故意取第 2 帧。


def _write_sequence(folder: Path) -> None:
    folder.mkdir()
    for i in range(N):
        frame, _ = sky_frame(i * STEP, SPEC)
        k = i - N // 2
        if k:
            m = np.array([[1.0, 0.0, k * DRIFT[0]], [0.0, 1.0, k * DRIFT[1]]])
            frame = cv2.warpAffine(
                frame, m, frame.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
            )
        seconds = 12 + i * STEP * 30
        exif = SyntheticExif(
            datetime_original=f"2026:08:12 20:{seconds // 60:02d}:{seconds % 60:02d}",
            focal_35mm=14,
        )
        write_synthetic_jpeg(folder / f"SKY_{i:03d}.jpg", frame, exif=exif)


def _truth_ground() -> np.ndarray:
    """无噪声地景真值，平移到手工指定的基准帧坐标。"""
    truth = np.nan_to_num(ground_truth(SPEC), nan=0.0).astype(np.float32)
    k = REF_INDEX - N // 2
    return cv2.warpAffine(
        truth,
        np.float32([[1, 0, k * DRIFT[0]], [0, 1, k * DRIFT[1]]]),
        (SPEC.width, SPEC.height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )


def _ground_match(root: Path, key: str) -> float:
    """地景堆栈与真值细节（带通）的相关系数：只看地景深处，去掉平移后的边缘。"""
    result = np.load(root / "cache" / "artifacts" / key / "result.npy", mmap_mode="r")
    ground = cv2.erode((~sky_mask_truth(SPEC)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ground[:, :10] = ground[:, -10:] = False
    ground[-10:] = False
    lum = highpass(np.asarray(result, dtype=np.float32).mean(axis=2), sigma=2.0)
    truth = highpass(_truth_ground(), sigma=2.0)
    return float(np.corrcoef(lum[ground], truth[ground])[0, 1])


def _metrics(client: TestClient, pid: str, step: str) -> dict[str, float]:
    events = client.get(f"/api/projects/{pid}/events").json()
    out: dict[str, float] = {}
    for e in events:
        if e["type"] == "metric" and e["step"] == step and e["payload"]["frame_id"] is None:
            out[e["payload"]["name"]] = e["payload"]["value"]
    return out


def test_micro_align_sharpens_shifted_ground(client: TestClient, workspace: Path) -> None:
    photos = workspace / "photos"
    _write_sequence(photos)
    project = create_project(client, workspace, template=None)
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    # 此用例比较多帧微对齐后的细节，显式使用窗口内全部地景帧。
    client.put(f"/api/projects/{pid}/steps/ground/params", json={"max_frames": 0})
    assert run_and_wait(client, pid, target="ingest")["status"] == "done"
    reference = client.get(f"/api/projects/{pid}/frames").json()["frames"][REF_INDEX]["id"]
    assert (
        client.put(
            f"/api/projects/{pid}/selection", json={"excluded": [], "reference": reference}
        ).status_code
        == 200
    )
    assert run_and_wait(client, pid, timeout=240)["status"] == "done"

    metrics = _metrics(client, pid, "ground")
    assert metrics["ground_shifted_frames"] == N - 1  # 除参考帧外都有平移
    expected = max(REF_INDEX, N - REF_INDEX - 1) * float(np.hypot(*DRIFT))
    assert abs(metrics["ground_shift_max_px"] - expected) < 0.4
    steps: dict[str, Any] = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    import json

    coverage = json.loads(
        (root / "cache" / "artifacts" / steps["ground"]["cache_key"] / "manifest.json").read_text(
            encoding="utf-8"
        )
    )["outputs"]["coverage"]["data"]
    assert coverage["reference"] == reference
    aligned = _ground_match(root, steps["ground"]["cache_key"])

    params = client.get(f"/api/projects/{pid}/steps/ground/params").json()["values"]
    client.put(f"/api/projects/{pid}/steps/ground/params", json={**params, "micro_align": False})
    assert run_and_wait(client, pid, timeout=240)["status"] == "done"
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    unaligned = _ground_match(root, steps["ground"]["cache_key"])
    # 细节残差（1 − 相关系数）：实测对齐后 0.029、不对齐 0.049
    assert 1.0 - aligned < 0.75 * (1.0 - unaligned)
