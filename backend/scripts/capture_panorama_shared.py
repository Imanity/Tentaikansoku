"""共享背景原生同源ROI对照；产出不含路径的小型JSON与原像素裁切。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tentaikansoku.core.display import stretch_params


def capture(root: Path, before_key: str, after_key: str, out: Path) -> None:
    """按块找同源内区的孤立峰，用独立二阶背景检查通量 / 噪声。

    这是同一星点修改前后的重复性检查，不代表天文绝对测光真值。
    """
    before_dir, after_dir = (root / "cache/artifacts" / key for key in (before_key, after_key))
    before = np.load(before_dir / "sky.npy", mmap_mode="r")
    after = np.load(after_dir / "sky.npy", mmap_mode="r")
    labels = np.load(before_dir / "source.npy", mmap_mode="r")
    photometry = json.loads((after_dir / "manifest.json").read_text(encoding="utf-8"))["outputs"][
        "atlas"
    ]["data"]["photometry"]
    yy, xx = np.mgrid[-21:22, -21:22]
    radius = np.hypot(xx, yy)
    ring, aperture = (radius >= 14) & (radius <= 20), radius <= 8
    x, y = xx.astype(np.float64) / 21, yy.astype(np.float64) / 21
    basis = np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)

    def measure(image: np.ndarray) -> tuple[np.ndarray, float]:
        design, data = basis[ring], image[ring].astype(np.float64)
        keep = np.ones(len(data), bool)
        for _ in range(5):
            coefficient = np.linalg.lstsq(design[keep], data[keep], rcond=None)[0]
            residual = np.mean(data - design @ coefficient, axis=1)
            sigma = max(
                1e-7, float(np.median(np.abs(residual[keep] - np.median(residual[keep])))) * 1.4826
            )
            keep = np.abs(residual - np.median(residual[keep])) < 3 * sigma
        field = basis @ coefficient
        flux = np.sum((image - field)[aperture], axis=0)
        return flux, sigma

    changes, noises, locations = [], [], []
    try:
        for y0 in range(0, before.shape[0] - 255, 256):
            for x0 in range(0, before.shape[1] - 255, 256):
                patch = np.asarray(before[y0 : y0 + 256, x0 : x0 + 256])
                grey = patch.mean(axis=2)
                high = cv2.GaussianBlur(grey, (0, 0), 1) - cv2.GaussianBlur(grey, (0, 0), 6)
                peaks = (high == cv2.dilate(high, np.ones((23, 23), np.uint8))) & (high > 0.001)
                peaks[:22] = peaks[-22:] = False
                peaks[:, :22] = peaks[:, -22:] = False
                py, px = np.where(peaks)
                if not len(px):
                    continue
                order = np.argsort(high[py, px])
                # 每块至多一个中等亮度峰，避免由少量最亮恒星支配统计。
                for item in order[len(order) // 2 :]:
                    cx, cy = x0 + int(px[item]), y0 + int(py[item])
                    region = np.s_[cy - 21 : cy + 22, cx - 21 : cx + 22]
                    source = labels[region]
                    if source.min() < 0 or source.min() != source.max():
                        continue
                    first, second = np.asarray(before[region]), np.asarray(after[region])
                    if first.max() > 0.9:
                        continue
                    initial, sigma = measure(first)
                    final, following_sigma = measure(second)
                    if np.min(initial) <= sigma * np.sqrt(aperture.sum()) * 20:
                        continue
                    changes.append(final / initial - 1)
                    noises.append(following_sigma / sigma - 1)
                    locations.append((cx, cy))
                    break
        if not changes:
            raise RuntimeError("没有满足同源 / 信噪比约束的星点ROI")
        values = np.asarray(changes)
        noise = np.asarray(noises)
        report = {
            "applied_model": photometry["model"],
            "photometry": photometry,
            "star_rois": len(values),
            "measurement": (
                "native same-source 43px ROI, robust quadratic annulus14-20px, "
                "aperture8px; global exposure normalized"
            ),
            "median_abs_rgb_flux_fraction": np.median(np.abs(values), axis=0).tolist(),
            "p95_abs_rgb_flux_fraction": np.quantile(np.abs(values), 0.95, axis=0).tolist(),
            "max_abs_rgb_flux_fraction": np.max(np.abs(values), axis=0).tolist(),
            "median_noise_fraction_change": float(np.median(noise)),
            "p95_abs_noise_fraction_change": float(np.quantile(np.abs(noise), 0.95)),
        }
        out.mkdir(parents=True, exist_ok=True)
        (out / "shared-native-validation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        # 同一显示变换、同一STF，拼成256px原像素对照；不缩放原像素。
        rows = []
        interior = [
            (cx, cy)
            for cx, cy in locations
            if cx >= 128
            and cy >= 128
            and cx + 128 <= labels.shape[1]
            and cy + 128 <= labels.shape[0]
            and np.min(labels[cy - 128 : cy + 128, cx - 128 : cx + 128]) >= 0
        ]
        for cx, cy in interior[:: max(1, len(interior) // 3)][:3]:
            region = np.s_[cy - 128 : cy + 128, cx - 128 : cx + 128]
            a, b = np.asarray(before[region]), np.asarray(after[region])
            if a.shape != (256, 256, 3):
                continue
            a, b = ((v + photometry["pedestal"]) * photometry["output_scale"] for v in (a, b))
            display = stretch_params(b, ignore_zero=True)
            rows.append(np.concatenate([display.apply(a), display.apply(b)], axis=1))
        rgb = np.asarray(np.concatenate(rows, axis=0) * 255 + 0.5, np.uint8)
        ok, data = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92]
        )
        if not ok:
            raise RuntimeError("原像素对照编码失败")
        (out / "native-stars.jpg").write_bytes(data.tobytes())
    finally:
        for array in (before, after, labels):
            array._mmap.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    capture(args.root, args.before, args.after, args.out)
