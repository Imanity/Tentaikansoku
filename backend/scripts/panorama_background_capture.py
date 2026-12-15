"""验收脚本的天空背景对照：共同显示拉伸、分块核对覆盖与来源。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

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
    reference_mode: Literal["none", "offset"] = "none",
    reference_fusion: Literal["select"] | None = None,
) -> None:
    """两种设置各生成天空，图像按共同拉伸保存，原片与原项目只读。"""
    matched_info = client.get(f"/api/projects/{pid}/panorama").json()
    matched_key = matched_info["atlas_key"]
    reference_settings = dict(matched_info["settings"])
    if reference_fusion is not None:
        reference_settings["fusion"] = reference_fusion
    else:
        reference_settings["photometric"] = reference_mode
    response = client.post(f"/api/projects/{pid}/panorama/build", json=reference_settings)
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
    photometry = (
        json.loads((after_dir / "manifest.json").read_text(encoding="utf-8"))["outputs"]["atlas"][
            "data"
        ].get("photometry")
        or {}
    )
    pedestal = photometry.get("pedestal", 0.0)
    output_scale = photometry.get("output_scale", 1.0)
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
        after_mask = seam_mask
        if reference_fusion is not None:
            following = np.asarray(labels_after[::stride, ::stride])
            shared_brightness = np.maximum(first.max(axis=2), second.max(axis=2))
            shared_faint = (shared_brightness[:, :-1] <= limit) & (
                shared_brightness[:, 1:] <= limit
            )
            seam_mask = seams & shared_faint
            after_mask = (
                (following[:, :-1] != following[:, 1:])
                & (following[:, :-1] >= 0)
                & (following[:, 1:] >= 0)
                & shared_faint
            )
        before_error = (
            float(np.median(np.abs(np.diff(first, axis=1))[seam_mask])) if seam_mask.any() else None
        )
        after_error = (
            float(np.median(np.abs(np.diff(second, axis=1))[after_mask]))
            if after_mask.any()
            else None
        )
        before_samples = np.abs(np.diff(first, axis=1))[seam_mask]
        after_samples = np.abs(np.diff(second, axis=1))[after_mask]
        if reference_fusion is not None or matched_info["settings"]["photometric"] == "shared":
            # 背景方法的对照固定使用参考图暗部，保持不同候选间完全相同的边界样本。
            jointly_faint = (
                first.max(axis=2) <= limit
                if reference_fusion is None
                else np.maximum(first.max(axis=2), second.max(axis=2)) <= limit
            )
            following = np.asarray(labels_after[::stride, ::stride])

            def collect_edges(image: np.ndarray, provenance: np.ndarray) -> np.ndarray:
                values = []
                for axis in (0, 1):
                    if axis == 0:
                        left, right = provenance[:-1], provenance[1:]
                        low = jointly_faint[:-1] & jointly_faint[1:]
                    else:
                        left, right = provenance[:, :-1], provenance[:, 1:]
                        low = jointly_faint[:, :-1] & jointly_faint[:, 1:]
                    edge = (left != right) & (left >= 0) & (right >= 0) & low
                    values.append(np.abs(np.diff(image, axis=axis))[edge])
                return np.concatenate(values)

            before_samples = collect_edges(first, source)
            after_samples = collect_edges(second, following)
            before_error = float(np.median(before_samples)) if len(before_samples) else None
            after_error = float(np.median(after_samples)) if len(after_samples) else None
        # 两边使用同一仿射变换与STF，接缝指标仍比较未缩放缓存，避免曝光缩放假改善。
        first_display, second_display = (
            (first + pedestal) * output_scale,
            (second + pedestal) * output_scale,
        )
        first_display[~valid] = 0
        second_display[np.asarray(coverage_after[::stride, ::stride]) <= 0] = 0
        display = stretch_params(second_display, ignore_zero=True)
        for name, image in (
            (
                "20_background_original.jpg"
                if reference_fusion is None and reference_mode == "none"
                else "23_seam_geometric.jpg"
                if reference_fusion is not None
                else "22_background_constant.jpg",
                first_display,
            ),
            (
                "24_seam_graphcut.jpg"
                if reference_fusion is not None
                else "21_background_matched.jpg",
                second_display,
            ),
        ):
            rgb = np.asarray(display.apply(image) * 255 + 0.5, dtype=np.uint8)
            ok, data = cv2.imencode(
                ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
            )
            if not ok:
                raise RuntimeError("背景对照JPEG编码失败")
            (out / name).write_bytes(data.tobytes())
        changed_sources = changed_coverage = max_count = negative_pixels = valid_pixels = 0
        negative_reference = 0
        effective_negative = effective_overflow = 0
        changed_color = 0
        maximum_color_change = 0.0
        same_source_color_change = 0.0
        for y in range(0, before.shape[0], 128):
            color_change = np.abs(after[y : y + 128] - before[y : y + 128])
            changed_color += int(np.count_nonzero(np.any(color_change > 0, axis=2)))
            maximum_color_change = max(maximum_color_change, float(color_change.max()))
            same_source = labels[y : y + 128] == labels_after[y : y + 128]
            if same_source.any():
                same_source_color_change = max(
                    same_source_color_change, float(color_change[same_source].max())
                )
            changed_sources += int(
                np.count_nonzero(labels[y : y + 128] != labels_after[y : y + 128])
            )
            changed_coverage += int(
                np.count_nonzero(coverage[y : y + 128] != coverage_after[y : y + 128])
            )
            max_count = max(max_count, int(coverage_after[y : y + 128].max()))
            valid_block = coverage_after[y : y + 128] > 0
            effective = (after[y : y + 128] + pedestal) * output_scale
            effective_negative += int(np.count_nonzero((effective.min(axis=2) < 0) & valid_block))
            effective_overflow += int(np.count_nonzero((effective.max(axis=2) > 1) & valid_block))
            negative_pixels += int(
                np.count_nonzero((after[y : y + 128].min(axis=2) < 0) & valid_block)
            )
            negative_reference += int(
                np.count_nonzero((before[y : y + 128].min(axis=2) < 0) & valid_block)
            )
            valid_pixels += int(np.count_nonzero(valid_block))
        report = {
            "reference_mode": reference_mode,
            "reference_fusion": reference_settings["fusion"],
            "requested_fusion": matched_info["settings"]["fusion"],
            "requested_mode": matched_info["settings"]["photometric"],
            "applied_model": matched_info["photometry_model"],
            "sample_stride": stride,
            "seam_background_before": before_error,
            "seam_background_after": after_error,
            "seam_samples_before": len(before_samples),
            "seam_samples_after": len(after_samples),
            "seam_metric_axes": "horizontal_vertical"
            if reference_fusion is not None or matched_info["settings"]["photometric"] == "shared"
            else "horizontal",
            "seam_background_p95_before": float(np.quantile(before_samples, 0.95))
            if len(before_samples)
            else None,
            "seam_background_p95_after": float(np.quantile(after_samples, 0.95))
            if len(after_samples)
            else None,
            "changed_source_pixels": changed_sources,
            "changed_coverage_pixels": changed_coverage,
            "changed_color_pixels": changed_color,
            "maximum_abs_color_change": maximum_color_change,
            "unchanged_source_max_abs_color_change": same_source_color_change,
            "maximum_count": max_count,
            "photometry_applied": matched_info["photometry_applied"],
            "shadow_limited_frames": matched_info["photometry_shadow_limited"],
            "negative_valid_pixels": negative_pixels,
            "negative_valid_fraction": negative_pixels / max(1, valid_pixels),
            "negative_reference_fraction": negative_reference / max(1, valid_pixels),
            "pedestal": pedestal,
            "output_scale": output_scale,
            "effective_negative_fraction": effective_negative / max(1, valid_pixels),
            "effective_overflow_fraction": effective_overflow / max(1, valid_pixels),
            "shared_fallback": matched_info.get("photometry_shared_fallback", False),
            "shared_reason": matched_info.get("photometry_shared_reason"),
            "shared_validation": photometry.get("shared_validation"),
            "validation_before": matched_info["photometry_before"],
            "validation_after": matched_info["photometry_after"],
        }
        report_name = (
            "seam-summary.json"
            if reference_fusion is not None
            else "background-summary.json"
            if reference_mode == "none"
            else "shared-summary.json"
            if matched_info["settings"]["photometric"] == "shared"
            else "spatial-summary.json"
        )
        (out / report_name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        for array in (before, after, labels, labels_after, coverage, coverage_after):
            array._mmap.close()
        client.put(
            f"/api/projects/{pid}/panorama", json=matched_info["settings"]
        ).raise_for_status()
