"""整夜序列：长间隔对齐（按时间预测）、天空 / 地景堆栈时间窗口、各帧自身坐标中的流星识别、
按星空 / 按地景对齐贴回流星。

合成序列分三簇：基准时刻前 3 小时、基准时刻、基准时刻后 3 小时，每簇 5 帧（间隔 30 秒），
簇间每隔一段时间有一帧（真实的整夜序列是连续的，这里稀疏取样以节省时间）。
星空在三簇之间转过约 45°，三角形不变量直接匹配不了远处的两簇。
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.transform import RotationTransform
from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import (
    RenderOptions,
    SkySpec,
    Transient,
    sky_frame,
    sky_mask_truth,
    sky_truth,
    transient_layer,
)

from .api_helpers import create_project, run_and_wait

SPEC = SkySpec(
    1280,
    840,
    focal_35mm=14.0,
    k1=-0.02,
    interval_s=30.0,
    n_stars=4000,
    seed=9,
    trees=3,
    render=RenderOptions(psf_sigma=1.3, gradient=0.0, read_noise=0.004),
)
CLUSTERS = (20, 380, 740)  # 帧号 × 30 秒：相差 3 小时
STONES = (60, 140, 220, 300, 340, 360, 404, 424, 460, 540, 620, 700)  # 簇间的零星帧
FRAMES = sorted([c + k for c in CLUSTERS for k in range(5)] + list(STONES))
REF = 382
FAR_FRAME, NEAR_FRAME = 742, 22
Segment = tuple[float, float, float, float]
START = datetime(2026, 8, 12, 20, 0, 0)


def _to_reference(seg: tuple[float, float, float, float], frame: int) -> np.ndarray:
    r = sky_truth(SPEC, frame, reference=REF).rotation
    x, y = RotationTransform(SPEC.camera, r).to_reference(np.array(seg[0::2]), np.array(seg[1::2]))
    return np.array([x[0], y[0], x[1], y[1]])


def _inside(xy: np.ndarray) -> bool:
    return bool(0 <= xy[0] < SPEC.width and 0 <= xy[1] < SPEC.height)


def _in_sky(seg: tuple[float, float, float, float], sky: np.ndarray) -> bool:
    xs = np.linspace(seg[0], seg[2], 20).round().astype(int)
    ys = np.linspace(seg[1], seg[3], 20).round().astype(int)
    ok = (xs >= 8) & (xs < SPEC.width - 8) & (ys >= 8) & (ys < SPEC.height - 8)
    return bool(ok.all() and sky[ys, xs].all())


def _meteors() -> tuple[Transient, Transient]:
    """后一簇中一颗按星空对齐落在基准帧画面外的流星，前一簇中一颗落在画面内的流星。"""
    sky = sky_mask_truth(SPEC)
    outside = inside = None
    shapes = ((140.0, 60.0), (40.0, 130.0))  # 斜向与陡峭的线段
    for x in range(20, SPEC.width - 200, 20):
        for y in range(40, 360, 20):
            for dx, dy in shapes:
                seg = (float(x), float(y), float(x) + dx, float(y) + dy)
                if _in_sky(seg, sky):
                    outside, inside = _pick(seg, outside, inside)
    assert outside is not None
    assert inside is not None
    return (
        Transient("meteor", (FAR_FRAME,), (outside,), 0.2),
        Transient("meteor", (NEAR_FRAME,), (inside,), 0.2),
    )


def _pick(
    seg: Segment, outside: Segment | None, inside: Segment | None
) -> tuple[Segment | None, Segment | None]:
    """后一簇：按星空对齐整段都在基准帧画面外；前一簇：中点在画面中部。"""
    far_ref = _to_reference(seg, FAR_FRAME)
    points = (far_ref[:2], far_ref[2:], (far_ref[:2] + far_ref[2:]) / 2)
    if outside is None and not any(_inside(p) for p in points):
        outside = seg
    near_ref = _to_reference(seg, NEAR_FRAME)
    mid_in = (near_ref[:2] + near_ref[2:]) / 2
    if inside is None and _inside(mid_in) and 300 < mid_in[0] < SPEC.width - 300:
        inside = seg
    return outside, inside


FAR, NEAR = _meteors()


def _write(folder: Path) -> None:
    folder.mkdir()
    for f in FRAMES:
        image = sky_frame(f, SPEC)[0] + transient_layer(SPEC, f, [FAR, NEAR])
        moment = START + timedelta(seconds=f * SPEC.interval_s)
        exif = SyntheticExif(datetime_original=moment.strftime("%Y:%m:%d %H:%M:%S"))
        write_synthetic_jpeg(folder / f"N_{f:03d}.jpg", image, exif=exif)


def _metrics(client: TestClient, pid: str) -> dict[tuple[str, str], float]:
    events = client.get(f"/api/projects/{pid}/events", params={"limit": 5000}).json()
    return {
        (e["step"], e["payload"]["name"]): e["payload"]["value"]
        for e in events
        if e["type"] == "metric" and not e["payload"].get("frame_id")
    }


def _hit(c: dict[str, Any], seg: tuple[float, float, float, float]) -> bool:
    cx, cy = (c["fx0"] + c["fx1"]) / 2, (c["fy0"] + c["fy1"]) / 2
    x0, y0, x1, y1 = seg
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    perp = abs(-(cx - x0) * uy + (cy - y0) * ux)
    along = (cx - x0) * ux + (cy - y0) * uy
    return perp < 12 and -20 < along < length + 20


def _image(root: Path, key: str) -> np.ndarray:
    return np.asarray(np.load(root / "cache" / "artifacts" / key / "result.npy"))


def _band(image: np.ndarray, seg: tuple[float, float, float, float]) -> float:
    xs = np.linspace(seg[0], seg[2], 40).round().astype(int)
    ys = np.linspace(seg[1], seg[3], 40).round().astype(int)
    return float(image.mean(axis=2)[ys, xs].mean())


def test_whole_night_meteor_composite(client: TestClient, workspace: Path) -> None:
    photos = workspace / "photos"
    _write(photos)
    project = create_project(client, workspace, template=None)
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    client.put(f"/api/projects/{pid}/review-policy", json={"policy": "never"})
    # 此用例验证时间窗口过滤，取消数量上限以独立覆盖窗口行为。
    for step in ("stack", "ground"):
        client.put(f"/api/projects/{pid}/steps/{step}/params", json={"max_frames": 0})
    assert run_and_wait(client, pid, target="ingest")["status"] == "done"
    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    ref_id = next(f["id"] for f in frames if f["name"] == f"N_{REF:03d}.jpg")
    client.put(f"/api/projects/{pid}/selection", json={"excluded": [], "reference": ref_id})
    assert run_and_wait(client, pid, timeout=600)["status"] == "done"

    # 对齐：远处两簇按时间预测对齐，旋转与真值一致
    metrics = _metrics(client, pid)
    assert metrics[("align", "failed_count")] == 0
    assert metrics[("align", "aligned_by_time")] >= 10
    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    manifest = json.loads(
        (root / "cache" / "artifacts" / steps["align"]["cache_key"] / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    data = manifest["outputs"]["transforms"]["data"]
    by_name = {f["id"]: int(f["name"][2:5]) for f in frames}
    for entry in data["frames"]:
        truth = sky_truth(SPEC, by_name[entry["id"]], reference=REF).rotation
        fitted = np.asarray(entry["transform"]["matrix"])
        angle = np.linalg.norm(Rotation.from_matrix(fitted @ truth.T).as_rotvec())
        assert math.degrees(float(angle)) < 0.05, entry["id"]

    # 堆栈时间窗口：天空与地景只用基准时刻那一簇
    assert metrics[("stack", "frames_stacked")] == 9  # 基准帧前后 30 分钟：一簇 + 4 帧零星帧
    assert metrics[("stack", "frames_outside_window")] == len(FRAMES) - 9

    # 流星在各帧自己的坐标中检出；后一簇那颗按星空对齐落在基准帧画面外
    meteors = client.get(f"/api/projects/{pid}/meteors").json()["candidates"]
    found_far = [c for c in meteors if c["kind"] == "meteor" and _hit(c, FAR.segments[0])]
    found_near = [c for c in meteors if c["kind"] == "meteor" and _hit(c, NEAR.segments[0])]
    assert found_far
    assert found_near
    assert not found_far[0]["in_view"]
    assert found_near[0]["in_view"]
    assert metrics[("extract", "meteors_outside_view")] >= 1

    composed = _image(root, steps["compose"]["cache_key"])
    stars_mode = _image(root, steps["paste"]["cache_key"])
    near_ref = _to_reference(NEAR.segments[0], NEAR_FRAME)
    assert _band(stars_mode, tuple(near_ref)) > _band(composed, tuple(near_ref)) + 0.02

    # 改为按地景对齐：远处那颗也贴回，位置就是它在原片中的位置
    params = client.get(f"/api/projects/{pid}/steps/extract/params").json()["values"]
    client.put(f"/api/projects/{pid}/steps/extract/params", json={**params, "placement": "ground"})
    assert run_and_wait(client, pid, target="paste", timeout=300)["status"] == "done"
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    ground_mode = _image(root, steps["paste"]["cache_key"])
    for seg in (FAR.segments[0], NEAR.segments[0]):
        assert _band(ground_mode, seg) > _band(composed, seg) + 0.02
