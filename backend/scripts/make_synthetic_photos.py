"""生成一组合成的固定机位星空照片（JPEG，带拍摄时间与 14mm 等效焦距 EXIF），供端到端测试使用。

用法（在 backend/ 下）::

    uv run python scripts/make_synthetic_photos.py --out <文件夹> [--frames 7]

画面：广角星空（周日旋转、轻微畸变）+ 带树的地平线 + 地面灯光，与集成测试 test_compose_pipeline
使用同一组参数，处理结果有已知的真值。另在一张照片里放一颗明亮的流星（``--meteors`` 调整数量）。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import (
    RenderOptions,
    SkySpec,
    Transient,
    TransientSpec,
    plan_transients,
    sky_frame,
    transient_layer,
)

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
STEP = 6  # 相邻照片之间相隔的帧数（每帧 30 秒）
METEOR_SEED = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="输出文件夹（会先清空）")
    parser.add_argument("--frames", type=int, default=7)
    parser.add_argument("--meteors", type=int, default=1)
    args = parser.parse_args()
    out: Path = args.out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    planned = plan_transients(
        SPEC,
        args.frames,
        TransientSpec(
            meteors=args.meteors, planes=0, satellites=0, seed=METEOR_SEED, meteor_peak=(0.25, 0.3)
        ),
    )
    for i in range(args.frames):
        frame, _ = sky_frame(i * STEP, SPEC)
        # sky_frame 的帧号是照片序号 × STEP
        here = [
            Transient(t.kind, (i * STEP,), t.segments, t.peak) for t in planned if i in t.frames
        ]
        frame = frame + transient_layer(SPEC, i * STEP, here)
        seconds = 12 + i * STEP * int(SPEC.interval_s)
        exif = SyntheticExif(
            datetime_original=f"2026:08:12 20:{seconds // 60:02d}:{seconds % 60:02d}",
            focal_35mm=14,
        )
        write_synthetic_jpeg(out / f"SKY_{i:03d}.jpg", frame, exif=exif)
    print(f"已写出 {args.frames} 张照片到 {out}")


if __name__ == "__main__":
    main()
