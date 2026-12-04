"""只读已有项目缓存，剖析少量代理帧；不导入 RAW、不改项目、不跑整条管线。

用法：python scripts/benchmark_meteors.py --project <项目目录> [--frame -1] [--cuda]
CUDA 对照需先 uv sync --extra cuda。报告仅包含指标，不写入本机路径或令牌。
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import sqlite3
import tempfile
import time
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.gpu import temporal_background_cuda
from tentaikansoku.core.metal import temporal_background_metal
from tentaikansoku.core.meteors import DetectParams, associate, classify
from tentaikansoku.pipeline.alignment import TransformSet
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames
from tentaikansoku.pipeline.meteors import MeteorCandidates, MeteorFeatures
from tentaikansoku.pipeline.operators.meteor_detect import detect_frame
from tentaikansoku.pipeline.segmentation import SkyMask


def _artifact[A: Artifact](root: Path, conn: sqlite3.Connection, step: str, cls: type[A]) -> A:
    row = conn.execute("SELECT last_key FROM step_state WHERE step_id=?", (step,)).fetchone()
    if row is None:
        raise ValueError(f"step cache missing: {step}")
    folder = root / "cache" / "artifacts" / row[0]
    outputs = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["outputs"]
    artifact = cls.model_validate(next(iter(outputs.values()))["data"])
    artifact.bind(folder)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--frame", type=int, default=-1, help="可用帧中的序号，默认末帧")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument(
        "--replay", action="store_true", help="仅复测已缓存数值特征的关联 / 分类，不重新检测图像"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    root = args.project.resolve()
    if args.replay:
        replay(root, args.repeat)
        return
    with closing(sqlite3.connect((root / "project.db").as_uri() + "?mode=ro", uri=True)) as conn:
        index = _artifact(root, conn, "ingest", FrameIndex)
        proxies = _artifact(root, conn, "decode", ProxyFrames)
        transforms = _artifact(root, conn, "align", TransformSet)
        mask = _artifact(root, conn, "segment", SkyMask)
    by_id = {p.id: p for p in proxies.frames}
    order = {f.id: i for i, f in enumerate(index.frames)}
    usable = sorted(
        (f for f in transforms.usable() if f.transform is not None and f.id in by_id),
        key=lambda f: order[f.id],
    )
    position = args.frame if args.frame >= 0 else len(usable) + args.frame
    if not 0 <= position < len(usable):
        parser.error("--frame is outside usable frames")
    ref = by_id.get(transforms.reference) or by_id[usable[0].id]
    sources = [
        (str(proxies.path(by_id[f.id].file)), f.transform)
        for f in usable
        if f.transform is not None
    ]
    cv2.setNumThreads(1)
    devices = ["cpu"]
    if args.metal:
        try:
            temporal_background_metal([np.ones((4, 4), np.float32)] * 3, 1)
            devices.append("metal")
        except AccelerationUnavailableError as exc:
            print(json.dumps({"metal_unavailable": str(exc)}))
    if args.cuda:
        try:
            temporal_background_cuda([np.ones((4, 4), np.float32)] * 3, 1)
            devices.append("cuda")
        except AccelerationUnavailableError as exc:
            print(json.dumps({"cuda_unavailable": str(exc)}))
    with tempfile.TemporaryDirectory(prefix="tks-meteor-bench-") as tmp:
        sky = mask.load()
        if sky.shape != (ref.height, ref.width):
            sky = cv2.resize(sky, (ref.width, ref.height), interpolation=cv2.INTER_LINEAR)
        sky_path = Path(tmp) / "sky.npy"
        np.save(
            sky_path,
            cv2.erode((sky >= 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool),
        )
        for device in devices:
            for repeat in range(args.repeat):
                cv2.setRNGSeed(0)
                profiler = cProfile.Profile()
                started = time.perf_counter()
                streaks = profiler.runcall(
                    detect_frame,
                    position,
                    sources=sources,
                    camera=transforms.camera,
                    width=ref.width,
                    height=ref.height,
                    scale=ref.scale,
                    mask_path=str(mask.path(mask.file)) if mask.has_ground else None,
                    sky_path=str(sky_path),
                    window=3,
                    params=DetectParams(
                        min_length=max(10.0, 0.006 * ref.width),
                        max_width=max(6.0, 0.004 * ref.width),
                    ),
                    background_device=device,
                )
                elapsed = time.perf_counter() - started
                merge_time = sum(
                    entry.totaltime
                    for entry in profiler.getstats()
                    if not isinstance(entry.code, str) and entry.code.co_name == "_merge"
                )
                print(
                    json.dumps(
                        {
                            "device": device,
                            "repeat": repeat,
                            "frame_index": order[usable[position].id],
                            "proxy": [ref.width, ref.height],
                            "elapsed_s": round(elapsed, 4),
                            "merge_s": round(merge_time, 4),
                            "candidates": len(streaks),
                            "signature": hashlib.sha256(
                                json.dumps([asdict(s) for s in streaks], sort_keys=True).encode()
                            ).hexdigest()[:16],
                        }
                    ),
                    flush=True,
                )


def replay(root: Path, repeats: int) -> None:
    """只读新版本中间特征，单独计时关联 / 分类；不把它当作完整识别耗时。"""
    with closing(sqlite3.connect((root / "project.db").as_uri() + "?mode=ro", uri=True)) as conn:
        candidates = _artifact(root, conn, "meteors", MeteorCandidates)
    if candidates.features_file is None:
        raise ValueError("旧缓存没有中间特征，请先使用新版流星识别计算一次")
    features = MeteorFeatures.model_validate_json(
        candidates.path(candidates.features_file).read_text(encoding="utf-8")
    )
    for repeat in range(repeats):
        start = time.perf_counter()
        tracks = associate(features.streaks, tolerance=features.association_tolerance)
        classes = classify(features.streaks, tracks, image_width=features.proxy_width)
        print(
            json.dumps(
                {
                    "mode": "association_classification_replay",
                    "repeat": repeat,
                    "elapsed_s": time.perf_counter() - start,
                    "candidates": len(classes),
                    "classes": dict(Counter(c.kind for c in classes)),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
