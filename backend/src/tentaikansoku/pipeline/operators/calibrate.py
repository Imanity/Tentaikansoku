"""calibrate：主校准帧（IMP-07，algorithms.md §2.2）与 lensfun 镜头校正（IMP-08，§2.3）。

- 由暗场 / 平场 / 偏置生成主校准帧。没有提供校准帧时跳过，下游照常解码。校准帧须是与照片同一相机
  （有效区尺寸一致）的 Bayer RAW；只对 Bayer RAW 照片生效（JPEG / FITS 不校准）；
- 按首帧 RAW 的 EXIF 在 lensfun 数据库中找镜头：生成暗角校正增益图（有平场时不做，平场已含暗角），
  并把畸变标定换算为对齐相机模型的 ``(k1, k2)`` 交给对齐作初值。JPEG 通常已在机内校正，不处理。
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.calibration import (
    combine_masters,
    dark_hot_pixels,
    normalize_flat,
)
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.errors import TentaikansokuError
from tentaikansoku.core.io.metadata import camera_vignetting_correction, read_metadata
from tentaikansoku.core.io.raw import raw_geometry, read_cfa_black
from tentaikansoku.core.lens import distortion_coefficients, find_lens, vignetting_gain
from tentaikansoku.core.stack.combine import StackMethod
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.calibration import (
    CalibrationInput,
    LensInfo,
    MasterFrames,
    MasterInfo,
)
from tentaikansoku.pipeline.frames import FrameIndex, FrameInfo, SourceFile
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input

_PREVIEW_LONG_EDGE = 1024
LensVignetting = Literal["auto", "on", "off"]
_VIGNETTING_FILE = "vignetting.npy"
_EXPOSURE_TOLERANCE = 0.1


class CalibrateParams(BaseModel):
    method: StackMethod = Field(
        "auto",
        title="合并方式",
        description="多帧暗场 / 平场 / 偏置的合并方式。auto 按帧数选择"
        "（帧多时用 σ 裁剪去掉宇宙线等异常）。",
        json_schema_extra={"x-ui": {"widget": "select"}},
    )
    dark_hot_pixels: bool = Field(
        True,
        title="暗场热像素",
        description="把主暗场中明显偏高的像素加入坏点表，在去马赛克前与序列检测到的坏点一起修复。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    hot_sigma: float = Field(
        8.0,
        ge=4.0,
        le=20.0,
        title="暗场热像素阈值（σ）",
        description="主暗场中高于中值多少倍噪声的像素算热像素。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.5}},
    )
    lens_vignetting: LensVignetting = Field(
        "auto",
        title="镜头暗角校正",
        description="按 EXIF 的镜头型号、焦距与光圈，用 lensfun 数据库校正 RAW 的暗角。"
        "auto：相机已在 RAW 中做了暗角补偿（如 Sony 周边光量补偿 = 自动）时不再校正，"
        "残余暗角交给去除背景梯度；on：总是校正；off：不校正。"
        "有平场时由平场校正；数据库中没有该镜头时跳过。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    lens_distortion: bool = Field(
        True,
        title="镜头畸变初值",
        description="把 lensfun 的畸变标定作为星点对齐的畸变初值"
        "（对齐关闭「联合估计畸变」时直接使用）。",
    )


def read_calibration_frame(
    item: tuple[int, str], *, out_dir: str
) -> tuple[tuple[int, int], list[list[float]], float | None, int | None] | None:
    """计算进程中执行：读取一个校准帧的 CFA（存为 ``<序号>.npy``），返回尺寸、黑电平与拍摄信息。"""
    index, source = item
    path = Path(source)
    try:
        found = read_cfa_black(path)
        meta = read_metadata(path)
    except TentaikansokuError as exc:
        workers.log("warning", "校准帧无法读取，已跳过", frame=path.name, reason=str(exc))
        return None
    if found is None:
        workers.log("warning", "校准帧不是 Bayer RAW，已跳过", frame=path.name)
        return None
    cfa, black = found
    np.save(Path(out_dir) / f"{index}.npy", cfa)
    return (
        (int(cfa.shape[0]), int(cfa.shape[1])),
        black.tolist(),
        meta.exposure_s,
        meta.iso,
    )


class CalibrateOperator(Operator[CalibrateParams]):
    id: ClassVar[str] = "calibrate"
    version: ClassVar[int] = 2  # M5：lensfun 镜头校正
    title: ClassVar[str] = "校准"
    description: ClassVar[str] = (
        "由暗场、平场、偏置生成主校准帧，在 RAW 去马赛克之前校准每张照片："
        "减去暗场（热噪声与偏置），除以平场（暗角与灰尘）。主暗场中的热像素一并修复。"
        "并按 EXIF 在 lensfun 数据库中查找镜头，校正 RAW 的暗角，给对齐提供畸变初值。"
    )
    params_model = CalibrateParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "calibration": CalibrationInput,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"masters": MasterFrames}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: CalibrateParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        calibration = get_input(inputs, "calibration", CalibrationInput)
        raws = [f for f in index.frames if f.kind == "raw"]
        result = MasterFrames()
        if calibration.empty:
            ctx.log.info("没有校准帧")
        elif not raws:
            ctx.log.warning("照片中没有 RAW，校准帧不会生效")
        else:
            result = self._masters(ctx, calibration, raws, params)
        if raws and (params.lens_vignetting != "off" or params.lens_distortion):
            corrected = (
                camera_vignetting_correction(Path(raws[0].source))
                if params.lens_vignetting == "auto"
                else None
            )
            self._lens(ctx, raws, result, params, camera_corrected=corrected)
        return {"masters": result}

    def _masters(
        self,
        ctx: OpContext,
        calibration: CalibrationInput,
        raws: list[FrameInfo],
        params: CalibrateParams,
    ) -> MasterFrames:
        crop = raw_geometry(Path(raws[0].source)).crop
        shape = (crop.height, crop.width)
        exposures = [f.metadata.exposure_s for f in raws if f.metadata.exposure_s]
        light_exposure = float(np.median(exposures)) if exposures else None
        isos = [f.metadata.iso for f in raws if f.metadata.iso]
        light_iso = int(np.median(isos)) if isos else None

        result = MasterFrames(sensor_width=shape[1], sensor_height=shape[0])
        black: npt.NDArray[np.float32] | None = None
        masters: dict[str, npt.NDArray[np.float32]] = {}
        for kind, files in (
            ("bias", calibration.biases),
            ("dark", calibration.darks),
            ("flat", calibration.flats),
        ):
            if not files:
                continue
            ctx.check_cancelled()
            master, info, kind_black = self._combine(ctx, kind, files, shape, params.method)
            if master is None or info is None:
                continue
            black = kind_black if black is None else black
            masters[kind] = master
            if kind == "flat":
                offset: npt.NDArray[np.float32] | float
                if "bias" in masters:
                    offset = masters["bias"]
                else:
                    assert kind_black is not None
                    offset = np.tile(kind_black, (shape[0] // 2 + 1, shape[1] // 2 + 1))[
                        : shape[0], : shape[1]
                    ]
                master = normalize_flat(master, offset)
                masters[kind] = master
            np.save(ctx.workdir / info.file, master.astype(np.float32))
            setattr(result, kind, info)
            self._check_match(ctx, kind, info, light_exposure, light_iso)

        if result.dark is not None and params.dark_hot_pixels:
            coords = dark_hot_pixels(masters["dark"], k_sigma=params.hot_sigma)
            np.save(ctx.workdir / "hot_pixels.npy", coords)
            result.hot_pixels = "hot_pixels.npy"
            result.hot_pixel_count = len(coords)
            ctx.metric("dark_hot_pixels", len(coords))
        for kind in ("dark", "flat"):
            if kind in masters:
                ctx.preview(kind, _preview(masters[kind]))
        if "flat" in masters:
            flat = masters["flat"]
            ctx.metric("flat_min", float(np.percentile(flat, 1)))
        ctx.log.info(
            "主校准帧完成",
            darks=result.dark.frames if result.dark else 0,
            flats=result.flat.frames if result.flat else 0,
            biases=result.bias.frames if result.bias else 0,
            hot_pixels=result.hot_pixel_count,
        )
        return result

    @staticmethod
    def _lens(
        ctx: OpContext,
        raws: list[FrameInfo],
        result: MasterFrames,
        params: CalibrateParams,
        *,
        camera_corrected: bool | None = None,
    ) -> None:
        """按首帧 RAW 的 EXIF 查 lensfun：暗角增益图与畸变初值写入 ``result``。

        Args:
            camera_corrected: 相机是否已在 RAW 中做了暗角补偿（``auto`` 时据此跳过）。
        """
        ref = raws[0]
        meta = ref.metadata
        focal = meta.focal_length_mm
        if not focal:
            ctx.log.info("缺少焦距，跳过镜头校正")
            return
        lenses = sorted({f.metadata.lens for f in raws if f.metadata.lens})
        if len(lenses) > 1:
            ctx.log.warning("序列中有多支镜头，按第一帧的镜头校正", lenses=lenses)
        f35 = meta.focal_length_35mm
        crop = f35 / focal if f35 else None
        match = find_lens(meta.make, meta.model, meta.lens, crop_factor=crop)
        if match is None:
            ctx.log.info("lensfun 数据库中没有该镜头，跳过镜头校正", lens=meta.lens)
            return
        result.lens = LensInfo(
            camera=match.camera_name,
            lens=match.lens_name,
            exact_camera=match.exact_camera,
            focal_mm=focal,
            aperture=meta.f_number,
        )
        ctx.log.info(
            "匹配到镜头",
            camera=match.camera_name,
            lens=match.lens_name,
            exact_camera=match.exact_camera,
        )
        if params.lens_vignetting != "off":
            if result.flat is not None:
                ctx.log.info("已有平场（含暗角），不再做镜头暗角校正")
            elif params.lens_vignetting == "auto" and camera_corrected:
                ctx.log.info(
                    "相机已在 RAW 中做了暗角补偿，不再按 lensfun 校正（残余暗角由去除背景梯度处理）"
                )
            elif not meta.f_number:
                ctx.log.info("缺少光圈值，跳过暗角校正")
            else:
                gain = vignetting_gain(
                    match,
                    focal_mm=focal,
                    aperture=meta.f_number,
                    width=ref.width,
                    height=ref.height,
                )
                if gain is None:
                    ctx.log.info("该镜头没有暗角标定")
                else:
                    np.save(ctx.workdir / _VIGNETTING_FILE, gain)
                    result.vignetting = _VIGNETTING_FILE
                    ctx.metric("vignetting_corner_gain", _corner_gain(gain))
                    ctx.preview("vignetting", _gain_preview(gain))
        if params.lens_distortion and f35:
            camera = CameraModel.from_focal_35mm(ref.width, ref.height, f35)
            k = distortion_coefficients(
                match, focal_mm=focal, width=ref.width, height=ref.height, focal_px=camera.focal_px
            )
            if k is not None:
                result.distortion = k
                ctx.metric("lens_k1", k[0])
                ctx.metric("lens_k2", k[1])

    def _combine(
        self,
        ctx: OpContext,
        kind: str,
        files: list[SourceFile],
        shape: tuple[int, int],
        method: StackMethod,
    ) -> tuple[npt.NDArray[np.float32] | None, MasterInfo | None, npt.NDArray[np.float32] | None]:
        temp = ctx.workdir / f"_{kind}"
        temp.mkdir(exist_ok=True)
        label = {"dark": "读取暗场", "flat": "读取平场", "bias": "读取偏置"}[kind]
        try:
            results = ctx.map(
                read_calibration_frame,
                [(i, f.path) for i, f in enumerate(files)],
                label=label,
                max_parallel=max(1, int(ctx.memory_budget // (shape[0] * shape[1] * 8))),
                out_dir=str(temp),
            )
            usable = [(i, r) for i, r in enumerate(results) if r is not None and r[0] == shape]
            mismatched = sum(1 for r in results if r is not None and r[0] != shape)
            if mismatched:
                ctx.log.warning(
                    "部分校准帧的传感器尺寸与照片不同（不是同一相机？），已跳过",
                    kind=kind,
                    frames=mismatched,
                )
            if not usable:
                ctx.log.warning("没有可用的校准帧", kind=kind)
                return None, None, None
            stack = [np.load(temp / f"{i}.npy", mmap_mode="r") for i, _ in usable]
            master = combine_masters(stack, method=method)
        finally:
            shutil.rmtree(temp, ignore_errors=True)
        black = np.asarray(usable[0][1][1], dtype=np.float32)
        exposures = [r[2] for _, r in usable if r[2]]
        isos = [r[3] for _, r in usable if r[3]]
        info = MasterInfo(
            file=f"master_{kind}.npy",
            frames=len(usable),
            exposure_s=float(np.median(exposures)) if exposures else None,
            iso=int(np.median(isos)) if isos else None,
        )
        ctx.metric(f"{kind}_frames", len(usable))
        return master, info, black

    @staticmethod
    def _check_match(
        ctx: OpContext,
        kind: str,
        info: MasterInfo,
        light_exposure: float | None,
        light_iso: int | None,
    ) -> None:
        if kind != "dark":
            return
        if (
            light_exposure
            and info.exposure_s
            and abs(info.exposure_s - light_exposure) > _EXPOSURE_TOLERANCE * light_exposure
        ):
            ctx.log.warning(
                "暗场的曝光时间与照片不同，热噪声对不上",
                dark_exposure_s=info.exposure_s,
                light_exposure_s=light_exposure,
            )
        if light_iso and info.iso and info.iso != light_iso:
            ctx.log.warning("暗场的 ISO 与照片不同", dark_iso=info.iso, light_iso=light_iso)


def _preview(master: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
    """主校准帧的预览：2×2 合并成灰度、缩小、自动拉伸（平场可看到暗角与灰尘）。"""
    h, w = master.shape[0] // 2 * 2, master.shape[1] // 2 * 2
    binned = master[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)).astype(np.float32)
    scale = min(1.0, _PREVIEW_LONG_EDGE / max(binned.shape))
    if scale < 1.0:
        size = (max(1, round(binned.shape[1] * scale)), max(1, round(binned.shape[0] * scale)))
        binned = np.asarray(cv2.resize(binned, size, interpolation=cv2.INTER_AREA), np.float32)
    lo, hi = np.percentile(binned, [0.5, 99.5])
    norm = np.clip((binned - lo) / max(float(hi - lo), 1e-9), 0.0, 1.0).astype(np.float32)
    return auto_stretch(np.repeat(norm[..., None], 3, axis=2))


def _corner_gain(gain: npt.NDArray[np.float32]) -> float:
    """四角增益的平均（暗角程度：2 表示角落亮度只有中心的一半）。"""
    return float(np.mean([gain[0, 0], gain[0, -1], gain[-1, 0], gain[-1, -1]]))


def _gain_preview(gain: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
    """暗角预览：镜头的相对照度（增益的倒数，中心为白）。"""
    falloff = np.clip(1.0 / np.maximum(gain, 1e-6), 0.0, 1.0)
    grey = np.round(falloff * 255.0).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)
