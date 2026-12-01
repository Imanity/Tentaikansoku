"""calibrate 的镜头校正部分：按 EXIF 匹配镜头、生成暗角增益图与畸变初值，有平场时不重复校正暗角。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from tentaikansoku.pipeline.calibration import MasterFrames, MasterInfo
from tentaikansoku.pipeline.frames import FrameInfo, FrameMetadata
from tentaikansoku.pipeline.operators.calibrate import CalibrateOperator, CalibrateParams


@dataclass
class _Log:
    messages: list[str] = field(default_factory=list)

    def info(self, msg: str, **_: Any) -> None:
        self.messages.append(msg)

    def warning(self, msg: str, **_: Any) -> None:
        self.messages.append(msg)


@dataclass
class _Ctx:
    workdir: Path
    log: _Log = field(default_factory=_Log)
    metrics: dict[str, float] = field(default_factory=dict)
    previews: dict[str, npt.NDArray[np.uint8]] = field(default_factory=dict)

    def metric(self, name: str, value: float) -> None:
        self.metrics[name] = value

    def preview(self, name: str, image: npt.NDArray[np.uint8]) -> None:
        self.previews[name] = image


def _frame(lens: str = "FE 14mm F1.8 GM", f_number: float | None = 2.8) -> FrameInfo:
    return FrameInfo(
        id="a" * 16,
        index=0,
        source="DSC0001.ARW",
        kind="raw",
        width=6000,
        height=4000,
        metadata=FrameMetadata(
            make="SONY",
            model="ILCE-7M5",
            lens=lens,
            focal_length_mm=14.0,
            focal_length_35mm=14.0,
            f_number=f_number,
        ),
    )


def test_lens_profile_from_exif(tmp_path: Path) -> None:
    ctx = _Ctx(tmp_path)
    result = MasterFrames().bind(tmp_path)
    CalibrateOperator._lens(ctx, [_frame()], result, CalibrateParams())  # type: ignore[arg-type]
    assert result.lens is not None
    assert "14mm" in result.lens.lens
    assert result.vignetting == "vignetting.npy"
    gain = np.load(tmp_path / "vignetting.npy")
    assert gain[0, 0] > 1.5
    assert ctx.metrics["vignetting_corner_gain"] > 1.5
    assert set(ctx.previews) == {"vignetting"}
    assert result.distortion is not None
    assert "lens_k1" in ctx.metrics
    frames = result.frames()
    assert frames is not None
    assert frames.vignetting is not None
    assert not frames.has_cfa


def test_flat_takes_over_vignetting(tmp_path: Path) -> None:
    ctx = _Ctx(tmp_path)
    result = MasterFrames(flat=MasterInfo(file="master_flat.npy", frames=3)).bind(tmp_path)
    CalibrateOperator._lens(ctx, [_frame()], result, CalibrateParams())  # type: ignore[arg-type]
    assert result.lens is not None
    assert result.vignetting is None
    assert "已有平场（含暗角），不再做镜头暗角校正" in ctx.log.messages


def test_unknown_lens_or_disabled(tmp_path: Path) -> None:
    ctx = _Ctx(tmp_path)
    result = MasterFrames().bind(tmp_path)
    CalibrateOperator._lens(ctx, [_frame(lens="Mystery 9mm")], result, CalibrateParams())  # type: ignore[arg-type]
    assert result.lens is None
    assert result.vignetting is None
    assert result.distortion is None
    assert result.frames() is None

    off = CalibrateParams(lens_vignetting="off", lens_distortion=False)
    result = MasterFrames().bind(tmp_path)
    CalibrateOperator._lens(_Ctx(tmp_path), [_frame()], result, off)  # type: ignore[arg-type]
    assert result.lens is not None  # 只记录匹配结果
    assert result.vignetting is None
    assert result.distortion is None


def test_auto_skips_when_the_camera_already_corrected(tmp_path: Path) -> None:
    """Sony 周边光量补偿 = 自动时 ARW 已做过部分暗角补偿：auto 不按 lensfun 校正，on 照常。"""
    ctx = _Ctx(tmp_path)
    result = MasterFrames().bind(tmp_path)
    CalibrateOperator._lens(  # type: ignore[arg-type]
        ctx, [_frame()], result, CalibrateParams(), camera_corrected=True
    )
    assert result.lens is not None
    assert result.vignetting is None
    assert result.distortion is not None  # 畸变初值不受影响
    assert any(m.startswith("相机已在 RAW 中做了暗角补偿") for m in ctx.log.messages)

    forced = MasterFrames().bind(tmp_path)
    CalibrateOperator._lens(  # type: ignore[arg-type]
        _Ctx(tmp_path),
        [_frame()],
        forced,
        CalibrateParams(lens_vignetting="on"),
        camera_corrected=True,
    )
    assert forced.vignetting == "vignetting.npy"
