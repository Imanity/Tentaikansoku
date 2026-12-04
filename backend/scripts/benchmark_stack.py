"""只使用一个合成块，对照 CPU / CUDA 或 Metal，包含主机传输，不外推整步耗时。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.gpu import combine_cuda
from tentaikansoku.core.metal import combine_metal
from tentaikansoku.core.stack.combine import combine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=212)
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cuda", "metal"], default="cuda")
    args = parser.parse_args()
    if not (1 <= args.frames <= 1000 and 8 <= args.tile <= 512 and 2 <= args.repeats <= 10):
        parser.error("frames 需为 1–1000、tile 为 8–512、repeats 为 2–10")
    if args.frames * args.tile**2 * 3 * 4 > 1 << 30:
        parser.error("单块输入最多 1 GiB；请减少 frames 或 tile")
    rng = np.random.default_rng(42)
    data = rng.normal(0.1, 0.01, (args.frames, args.tile, args.tile, 3)).astype(np.float32)
    data[rng.random(data.shape) < 0.02] = np.nan
    data[:, 0, 0] = np.nan
    data[0, args.tile // 2] = 0.8
    weights = rng.uniform(0.5, 2, args.frames)
    cpu_s: list[float] = []
    cuda_s: list[float] = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        reference, counts = combine(data, "winsorized_sigma", weights=weights)
        cpu_s.append(time.perf_counter() - start)
    report: dict[str, object] = {
        "frames": args.frames,
        "tile": args.tile,
        "method": "winsorized_sigma",
        "cpu_s": cpu_s,
        f"{args.device}_s": cuda_s,
    }
    try:
        for _ in range(args.repeats):
            start = time.perf_counter()
            if args.device == "metal":
                actual, actual_counts = combine_metal(
                    data, "winsorized_sigma", weights=weights, memory_budget=2 << 30
                )
            else:
                actual, actual_counts = combine_cuda(data, "winsorized_sigma", weights=weights)
            cuda_s.append(time.perf_counter() - start)
        report.update(
            warm_speedup=float(np.median(cpu_s) / np.median(cuda_s[1:])),
            rmse=float(np.sqrt(np.mean((actual - reference) ** 2))),
            max_error=float(np.max(np.abs(actual - reference))),
            coverage_mismatch_pixels=int(np.sum(actual_counts != counts)),
            pixel_count=int(counts.size),
        )
    except AccelerationUnavailableError as exc:
        report[f"{args.device}_unavailable"] = str(exc)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
