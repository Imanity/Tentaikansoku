"""验收脚本的天空背景对照：共同显示拉伸、分块核对覆盖与来源。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from tentaikansoku.core.display import stretch_params


def capture_background_comparison(
    client: httpx.Client,
    pid: str,
    out: Path,
    root: Path,
    wait: Callable[[httpx.Client, str, str, float], dict[str, Any]],
    timeout: float,
) -> None:
    """两种设置各生成天空，图像按共同拉伸保存，原片与原项目只读。"""
    matched_info = client.get(f"/api/projects/{pid}/panorama").json()
    matched_key = matched_info["atlas_key"]
    response = client.post(f"/api/projects/{pid}/panorama/build", json={"photometric": "none"})
    response.raise_for_status()
    submitted = response.json()
    job = wait(client, pid, submitted["job"]["id"], timeout)
    if job["status"] != "done":
        raise RuntimeError(f"背景对照失败：{job.get('error')}")
    before_dir = root / "cache/artifacts" / submitted["cache_key"]
    after_dir = root / "cache/artifacts" / matched_key
    before = np.load(before_dir / "sky.npy", mmap_mode="r")
    after = np.load(after_dir / "sky.npy", mmap_mode="r")
    labels = np.load(before_dir / "source.npy", mmap_mode="r")
    labels_after = np.load(after_dir / "source.npy", mmap_mode="r")
    coverage = np.load(before_dir / "coverage.npy", mmap_mode="r")
    coverage_after = np.load(after_dir / "coverage.npy", mmap_mode="r")
    try:
        stride = max(1, int(np.ceil(max(before.shape[:2]) / 1200)))
        first, second = (
            np.asarray(before[::stride, ::stride]),
            np.asarray(after[::stride, ::stride]),
        )
        source = np.asarray(labels[::stride, ::stride])
        valid = source >= 0
        seams = (source[:, 1:] != source[:, :-1]) & valid[:, 1:] & valid[:, :-1]
        limit = float(np.quantile(first.max(axis=2)[valid], 0.65))
        faint = (first[:, 1:].max(axis=2) <= limit) & (first[:, :-1].max(axis=2) <= limit)
        seam_mask = seams & faint
        before_error = (
            float(np.median(np.abs(np.diff(first, axis=1))[seam_mask])) if seam_mask.any() else None
        )
        after_error = (
            float(np.median(np.abs(np.diff(second, axis=1))[seam_mask]))
            if seam_mask.any()
            else None
        )
        display = stretch_params(second, ignore_zero=True)
        for name, image in (
            ("20_background_original.jpg", first),
            ("21_background_matched.jpg", second),
        ):
            rgb = np.asarray(display.apply(image) * 255 + 0.5, dtype=np.uint8)
            ok, data = cv2.imencode(
                ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
            )
            if not ok:
                raise RuntimeError("背景对照JPEG编码失败")
            (out / name).write_bytes(data.tobytes())
        changed_sources = changed_coverage = max_count = negative_pixels = valid_pixels = 0
        for y in range(0, before.shape[0], 128):
            changed_sources += int(
                np.count_nonzero(labels[y : y + 128] != labels_after[y : y + 128])
            )
            changed_coverage += int(
                np.count_nonzero(coverage[y : y + 128] != coverage_after[y : y + 128])
            )
            max_count = max(max_count, int(coverage_after[y : y + 128].max()))
            valid_block = coverage_after[y : y + 128] > 0
            negative_pixels += int(
                np.count_nonzero((after[y : y + 128].min(axis=2) < 0) & valid_block)
            )
            valid_pixels += int(np.count_nonzero(valid_block))
        report = {
            "sample_stride": stride,
            "seam_background_before": before_error,
            "seam_background_after": after_error,
            "changed_source_pixels": changed_sources,
            "changed_coverage_pixels": changed_coverage,
            "maximum_count": max_count,
            "photometry_applied": matched_info["photometry_applied"],
            "shadow_limited_frames": matched_info["photometry_shadow_limited"],
            "negative_valid_pixels": negative_pixels,
            "negative_valid_fraction": negative_pixels / max(1, valid_pixels),
            "validation_before": matched_info["photometry_before"],
            "validation_after": matched_info["photometry_after"],
        }
        (out / "background-summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        for array in (before, after, labels, labels_after, coverage, coverage_after):
            array._mmap.close()
        client.put(
            f"/api/projects/{pid}/panorama", json={"photometric": "offset"}
        ).raise_for_status()
