from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from tentaikansoku.pipeline.alignment import FrameAlignment
from tentaikansoku.pipeline.frames import FrameAnalysis, FrameInfo, FrameMetadata, FrameQuality
from tentaikansoku.pipeline.stacking import nearby_frames, select_ground_frames, select_sky_frames


def frames(count: int) -> list[FrameInfo]:
    return [
        FrameInfo(
            id=str(i),
            index=i,
            source=f"{i}.jpg",
            kind="raster",
            width=100,
            height=80,
            metadata=FrameMetadata(
                captured_utc=(
                    datetime(2026, 12, 3, tzinfo=UTC) + timedelta(seconds=i * 30)
                ).isoformat()
            ),
        )
        for i in range(count)
    ]


def test_neighborhood_is_local_deterministic_and_falls_back_to_frame_order() -> None:
    sequence = frames(30)
    nearby = nearby_frames(sequence, "15", 4)
    assert len(nearby) == 8
    assert all(abs(f.index - 15) <= 4 for f in nearby)
    untimed = [f.model_copy(update={"metadata": FrameMetadata()}) for f in sequence]
    assert [f.id for f in nearby_frames(untimed, "15", 4)] == [f.id for f in nearby]
    assert nearby_frames(sequence, "15", 0) == sequence


def test_sky_selection_keeps_reference_avoids_bad_local_frames_and_preserves_order() -> None:
    sequence = frames(20)
    quality = FrameAnalysis(
        frames=[
            FrameQuality(
                id=f.id,
                star_count=100,
                fwhm=2.0,
                background=0.1,
                noise=0.01,
                score=100 if f.index == 0 else float(f.index),
                flags=["blurry"] if f.index in (11, 12, 13) else [],
            )
            for f in sequence
        ]
    )
    alignment = [FrameAlignment(id=f.id, status="ok", rms_px=0.2) for f in sequence]
    selected = select_sky_frames(Mock(), sequence, alignment, quality, "10", 4)
    ids = [f.id for f in selected]
    assert len(ids) == 4
    assert "10" in ids
    assert "0" not in ids
    assert not {"11", "12", "13"} & set(ids)
    assert ids == sorted(ids, key=int)
    assert select_sky_frames(Mock(), sequence, alignment, quality, "10", 0) == alignment


def test_limited_stack_coverage_prevents_unnecessary_reference_fill(tmp_path: Path) -> None:
    # 250 张已对齐但实际只堆 16 张；8 次覆盖超过 16 × 30%，不能按 250 张回填。
    from tentaikansoku.pipeline.alignment import TransformSet
    from tentaikansoku.pipeline.artifacts import ImageLayer
    from tentaikansoku.pipeline.frames import DecodeSettings, FrameIndex, ProxyFrames
    from tentaikansoku.pipeline.operators.compose import ComposeOperator, ComposeParams
    from tentaikansoku.pipeline.segmentation import SkyMask
    from tentaikansoku.pipeline.stacking import StackCoverage

    h, w = 80, 100
    np.save(tmp_path / "sky.npy", np.full((h, w, 3), 0.2, np.float32))
    np.save(tmp_path / "ground.npy", np.full((h, w, 3), 0.03, np.float32))
    np.save(tmp_path / "coverage.npy", np.full((h, w), 8, np.uint16))
    mask = np.full((h, w), 255, np.uint8)
    mask[60:] = 0
    np.save(tmp_path / "mask.npy", mask)
    ctx = Mock(workdir=tmp_path)
    inputs = {
        "sky": ImageLayer(file="sky.npy", width=w, height=h, channels=3).bind(tmp_path),
        "ground": ImageLayer(file="ground.npy", width=w, height=h, channels=3).bind(tmp_path),
        "sky_coverage": StackCoverage(
            file="coverage.npy",
            width=w,
            height=h,
            channels=1,
            frames=[str(i) for i in range(16)],
            reference="0",
        ).bind(tmp_path),
        "mask": SkyMask(
            file="mask.npy",
            width=w,
            height=h,
            mask_width=w,
            mask_height=h,
            has_ground=True,
            confidence=1.0,
        ).bind(tmp_path),
        "transforms": TransformSet(
            reference="0",
            model="homography",
            width=w,
            height=h,
            frames=[FrameAlignment(id=str(i), status="ok") for i in range(250)],
        ),
        "frames": FrameIndex(frames=frames(250)),
        "proxies": ProxyFrames(settings=DecodeSettings(), frames=[]),
    }
    ComposeOperator().run(ctx, inputs, ComposeParams())
    image = np.load(tmp_path / "result.npy")
    assert abs(float(image[:50].mean()) - 0.2) < 1e-6
    ctx.metric.assert_any_call("sky_frames_stacked", 16)


def test_ground_selection_uses_local_ground_detail_and_handles_missing_proxies(
    tmp_path: Path,
) -> None:
    from tentaikansoku.pipeline.frames import DecodeSettings, ProxyFrame, ProxyFrames
    from tentaikansoku.pipeline.segmentation import SkyMask

    h, w = 128, 192
    rng = np.random.default_rng(42)
    image = 0.1 + 0.03 * cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 1.0)
    image = np.repeat(image[..., None], 3, axis=2)
    sequence = frames(9)
    proxies = []
    for f in sequence:
        rgb = image if f.id == "4" else cv2.GaussianBlur(image, (0, 0), 3.0)
        np.save(tmp_path / f"{f.id}.npy", (rgb * 65535).astype(np.uint16))
        proxies.append(
            ProxyFrame(id=f.id, file=f"{f.id}.npy", view="", width=w, height=h, scale=1.0)
        )
    np.save(tmp_path / "mask.npy", np.zeros((h, w), np.uint8))
    mask = SkyMask(
        file="mask.npy",
        width=w,
        height=h,
        mask_width=w,
        mask_height=h,
        has_ground=True,
        confidence=1.0,
    ).bind(tmp_path)
    proxy = ProxyFrames(settings=DecodeSettings(), frames=proxies).bind(tmp_path)
    assert [f.id for f in select_ground_frames(Mock(), sequence, proxy, mask, "4", 1)] == ["4"]
    assert select_ground_frames(Mock(), sequence, proxy, mask, "4", 0) == sequence
    assert select_ground_frames(Mock(), sequence, proxy, mask, "4", 20) == sequence
    missing = ProxyFrames(settings=DecodeSettings(), frames=[])
    assert [f.id for f in select_ground_frames(Mock(), sequence, missing, mask, "4", 1)] == ["4"]
