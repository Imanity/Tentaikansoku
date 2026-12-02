"""只读已有项目的少量代理图，对比经典与 AI 融合分割，不改项目或审核状态。

python scripts/benchmark_sky.py --project <项目目录> --output <报告目录> [--device cpu]
需先 uv sync --extra ai，再 uv run tks models install skyseg-u2net。
报告不含源路径、用户名或令牌；真实图无完整标注时不声称测得准确率。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from tentaikansoku.config import Settings
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.segment import segment_sky
from tentaikansoku.pipeline.frames import ProxyFrames
from tentaikansoku.pipeline.models import SKY_MODEL, open_sky_predictor, sky_model_input


def _overlay(view: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weight = (0.45 * (1 - mask))[..., None]
    return np.clip(view * (1 - weight) + np.array([255, 120, 40]) * weight, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--max-frames", type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.max_frames <= 24:
        parser.error("--max-frames must be in [1, 24]")
    root = args.project.resolve()
    with closing(sqlite3.connect((root / "project.db").as_uri() + "?mode=ro", uri=True)) as conn:
        row = conn.execute("SELECT last_key FROM step_state WHERE step_id='decode'").fetchone()
    if row is None:
        parser.error("project has no decoded proxies")
    folder = root / "cache" / "artifacts" / row[0]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    proxies = ProxyFrames.model_validate(manifest["outputs"]["proxies"]["data"]).bind(folder)
    count = min(args.max_frames, len(proxies.frames))
    picks = sorted({round(i * (len(proxies.frames) - 1) / max(1, count - 1)) for i in range(count)})
    cv2.setNumThreads(1)
    grays = []
    colors = []
    for k, index in enumerate(picks):
        rgb = np.load(proxies.path(proxies.frames[index].file)).astype(np.float32) / 65535
        grays.append(rgb.mean(axis=2).astype(np.float32))
        if k in {0, len(picks) // 2, len(picks) - 1}:
            colors.append(rgb)
    started = time.perf_counter()
    classic = segment_sky(grays)
    classic_s = time.perf_counter() - started
    asset = sky_model_input(Settings().data_dir / "models")
    started = time.perf_counter()
    times = []
    probabilities = []
    with open_sky_predictor(asset, args.device, lambda: None) as predictor:
        load_s = time.perf_counter() - started
        for image in colors:
            started = time.perf_counter()
            probabilities.append(predictor.predict(image))
            times.append(time.perf_counter() - started)
        device = predictor.device
        fallback = predictor.fallback_reason
    probability = np.median(np.stack(probabilities), axis=0).astype(np.float32)
    started = time.perf_counter()
    fused = segment_sky(grays, sky_probability=probability)
    fusion_s = time.perf_counter() - started
    report = {
        "model": SKY_MODEL.id,
        "revision": SKY_MODEL.revision,
        "sha256": SKY_MODEL.sha256,
        "model_bytes": SKY_MODEL.size,
        "device": device,
        "fallback": fallback,
        "sampled_frames": len(picks),
        "model_frames": len(colors),
        "model_load_s": load_s,
        "inference_with_preprocessing_s": times,
        "classic_s": classic_s,
        "fusion_s": fusion_s,
        "ai_total_s": load_s + sum(times) + fusion_s,
        "classic_ground_fraction": float(1 - classic.mask.mean()),
        "ai_ground_fraction": float(1 - fused.mask.mean()),
        "model_classic_disagreement": fused.model_disagreement,
        "note": "One sequence, no independently annotated ground truth; not an accuracy benchmark.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"benchmark_{args.device}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    view = auto_stretch(colors[0])
    delta = view.copy()
    delta[(fused.mask >= 0.5) & (classic.mask < 0.5)] = [30, 170, 255]
    delta[(fused.mask < 0.5) & (classic.mask >= 0.5)] = [255, 60, 60]
    panels = [view, _overlay(view, classic.mask), _overlay(view, fused.mask), delta]
    titles = ["Original", "Classic", "AI + temporal", "Blue: added sky / red: removed sky"]
    for panel, title in zip(panels, titles, strict=True):
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 65), (25, 25, 25), -1)
        cv2.putText(panel, title, (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    ratio = 1600 / max(grid.shape[:2])
    grid = cv2.resize(grid, (round(grid.shape[1] * ratio), round(grid.shape[0] * ratio)))
    cv2.imencode(".jpg", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[
        1
    ].tofile(args.output / f"comparison_{args.device}.jpg")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
