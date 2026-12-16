"""M5：合成之后去除背景梯度、缩星——只作用于天空，地景不变；改缩星参数只重算缩星及下游。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import RenderOptions, SkySpec, sky_frame

from .api_helpers import create_project, run_and_wait

# 背景从上到下线性变亮（地平线附近的光污染）
SPEC = SkySpec(
    640,
    420,
    focal_35mm=14.0,
    k1=-0.02,
    interval_s=30.0,
    n_stars=1800,
    seed=4,
    trees=3,
    render=RenderOptions(psf_sigma=1.3, gradient=0.06, read_noise=0.004),
)
N, STEP = 6, 6


def _write_sequence(folder: Path) -> None:
    folder.mkdir()
    for i in range(N):
        frame, _ = sky_frame(i * STEP, SPEC)
        seconds = 12 + i * STEP * 30
        exif = SyntheticExif(
            datetime_original=f"2026:08:12 20:{seconds // 60:02d}:{seconds % 60:02d}",
            focal_35mm=14,
        )
        write_synthetic_jpeg(folder / f"SKY_{i:03d}.jpg", frame, exif=exif)


def _image(root: Path, key: str) -> np.ndarray:
    return np.asarray(np.load(root / "cache" / "artifacts" / key / "result.npy"))


def _sky_rows(image: np.ndarray, sky: np.ndarray, rows: slice) -> float:
    lum = image.mean(axis=2)[rows]
    return float(np.median(lum[sky[rows]]))


def test_gradient_and_star_reduction_only_touch_the_sky(
    client: TestClient, workspace: Path
) -> None:
    photos = workspace / "photos"
    _write_sequence(photos)
    project = create_project(client, workspace, template=None)
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    client.put(f"/api/projects/{pid}/review-policy", json={"policy": "never"})
    assert run_and_wait(client, pid, timeout=240)["status"] == "done"
    scenario = client.get(f"/api/projects/{pid}/scenario").json()
    assert (scenario["scene"], scenario["current_template"]) == ("fixed", "fixed")

    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    assert {"result", "background", "samples"} <= {p["name"] for p in steps["gradient"]["previews"]}
    assert {"result", "detail"} <= {p["name"] for p in steps["stars"]["previews"]}
    composed = _image(root, steps["compose"]["cache_key"])
    flattened = _image(root, steps["gradient"]["cache_key"])
    reduced = _image(root, steps["stars"]["cache_key"])
    h, w = composed.shape[:2]
    # 视角坐标的天空蒙版（相机画面外、无覆盖处为 0）
    small = np.load(root / "cache" / "artifacts" / steps["view"]["cache_key"] / "mask.npy")
    mask = cv2.resize(small.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR)
    sky = mask > 0.99
    # 地景：离天空超过地平线过渡带（画面高度的 2%）再留一个蒙版像素的余量
    distance = cv2.distanceTransform((small < 128).astype(np.uint8), cv2.DIST_L2, 5)
    no_sky = cv2.erode((small == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    far = ((distance > 0.02 * small.shape[0] + 2) & no_sky).astype(np.uint8)
    ground = cv2.resize(far, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

    # 去除梯度：天空上部与地平线附近的背景差大幅缩小；地平线过渡带以下的地景不变
    top, low = slice(0, h // 8), slice(h // 2, int(h * 0.6))
    before = _sky_rows(composed, sky, low) - _sky_rows(composed, sky, top)
    after = _sky_rows(flattened, sky, low) - _sky_rows(flattened, sky, top)
    assert before > 0.01
    assert abs(after) < 0.25 * before
    np.testing.assert_array_equal(flattened[ground], composed[ground])

    # 缩星（「固定机位·广角」预设默认 0.4）：亮星变暗，地景不变
    lum_before = flattened.mean(axis=2)[sky]
    lum_after = reduced.mean(axis=2)[sky]
    bright = lum_before > np.percentile(lum_before, 99.8)
    assert float(lum_after[bright].mean()) < 0.95 * float(lum_before[bright].mean())
    np.testing.assert_array_equal(reduced[ground], flattened[ground])
    events = client.get(f"/api/projects/{pid}/events").json()
    metrics = {
        e["payload"]["name"]
        for e in events
        if e["type"] == "metric" and e["step"] in ("gradient", "stars")
    }
    assert {"samples_used", "samples_rejected", "gradient_amplitude", "star_fraction"} <= metrics

    # 改缩星强度：只有缩星、流星贴回、导出过期
    params = client.get(f"/api/projects/{pid}/steps/stars/params").json()["values"]
    client.put(f"/api/projects/{pid}/steps/stars/params", json={**params, "strength": 0.8})
    stale = [
        s["id"] for s in client.get(f"/api/projects/{pid}").json()["steps"] if s["status"] != "done"
    ]
    assert stale == ["stars", "paste", "export"]

    # 排除区域：画在合成结果上，只有梯度去除及下游过期；重算后取样格变少
    used_before = _last_metric(events, "gradient", "samples_used")
    strokes = [{"label": "exclude", "radius": 0.1, "points": [[0.3, 0.3], [0.7, 0.3]]}]
    info = client.put(f"/api/projects/{pid}/inputs/gradient-exclusions", json={"strokes": strokes})
    assert info.status_code == 200
    assert (
        client.get(f"/api/projects/{pid}/inputs/gradient-exclusions").json()["strokes"][0]["label"]
        == "exclude"
    )
    stale = [
        s["id"] for s in client.get(f"/api/projects/{pid}").json()["steps"] if s["status"] != "done"
    ]
    assert stale == ["gradient", "stars", "paste", "export"]
    assert run_and_wait(client, pid, target="gradient", timeout=120)["status"] == "done"
    events = client.get(f"/api/projects/{pid}/events").json()
    assert _last_metric(events, "gradient", "samples_used") < used_before - 10
    logs = [e["payload"]["msg"] for e in events if e["type"] == "log" and e["step"] == "gradient"]
    assert "排除区域不参与取样" in logs
    bad = [{"label": "sky", "radius": 0.1, "points": [[0.3, 0.3]]}]
    assert (
        client.put(
            f"/api/projects/{pid}/inputs/gradient-exclusions", json={"strokes": bad}
        ).status_code
        == 422
    )


def _last_metric(events: list[dict], step: str, name: str) -> float:
    values = [
        e["payload"]["value"]
        for e in events
        if e["type"] == "metric" and e["step"] == step and e["payload"]["name"] == name
    ]
    return float(values[-1])
