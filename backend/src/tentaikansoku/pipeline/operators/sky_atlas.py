"""sky_atlas：全序列天空（algorithms.md §12.7）。

在代理分辨率上，用全部对齐成功的帧估计：

1. 每帧相机坐标中的平滑背景（光害、气辉梯度随时间变化，与星空相对运动）；
2. 每帧的云蒙版（星点透明度下降，或扣除共识天空与静止残差后异常亮 / 暗的区域）；
3. 天空转动时钟（显示时刻 → 天空旋转），供结果页在任意时刻查看全景；
4. 扣除背景后的共识天空图与静止地景，供结果页即时预览视角。

全分辨率天空堆栈按这里的背景逐帧扣除、按云蒙版剔除样本；本步骤只读代理图，不解码原片。
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.transform import RotationTransform
from tentaikansoku.core.align.view import (
    SkyClock,
    SkyViewTransform,
    SourceScaledTransform,
    ViewGeometry,
    frame_outline_rays,
)
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.sky_background import (
    BackgroundField,
    SkyBackgroundFit,
    Vignetting,
    bandpass,
    cloud_candidates,
    collect_pairs,
    fit_sky_background,
    fit_static_vignetting,
    grow,
    persistent,
    scaled_camera,
    smooth_median,
    static_residual,
    transparency,
)
from tentaikansoku.core.stack.warp import InverseMap
from tentaikansoku.pipeline.alignment import TransformSet
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames, capture_seconds
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.panorama import SkyAtlas, SkyFrameModel, ViewSpec
from tentaikansoku.pipeline.segmentation import SkyMask

Float32Array = npt.NDArray[np.float32]
BoolArray = npt.NDArray[np.bool_]

_CONSENSUS_FRAMES = 31  # 共识天空（时间中值）使用的帧数上限
_GROUND_FRAMES = 15  # 预览用静止地景的时间中值帧数
_MAX_ATLAS_PIXELS = 12_000_000  # 预览天空图的像素上限
_HORIZON_BAND = 0.12  # 拟合暗角时排除的地平线以上一带（画面高度的比例）


class SkyAtlasParams(BaseModel):
    model_size: int = Field(
        640,
        ge=256,
        le=1600,
        title="模型分辨率",
        description="估计背景与云时的长边像素。越大云边界越精细，耗时与内存也越多。",
    )
    background_order: int = Field(
        2,
        ge=0,
        le=3,
        title="背景阶数",
        description="逐帧平滑背景的多项式阶数：0 只校正整体亮度，1 加线性梯度，2 可描述光害穹顶；"
        "阶数过高会把银河等真实结构当成背景。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "number"}},
    )
    vignetting: bool = Field(
        True,
        title="估计暗角",
        description="由全序列时间中值的天空背景（天空自平场）估计镜头径向暗角，堆栈、合成与预览"
        "统一校正。没有平场、镜头库也没有暗角数据时，不校正会让全景边缘的星点与银河偏暗。"
        "已用平场或镜头库校正时估计结果接近 0 或判为不可信而不校正。",
    )
    clouds: bool = Field(
        True,
        title="识别云",
        description="逐帧识别云：被云遮挡或照亮的区域不进入天空堆栈，由其他时刻的晴空帧补上。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    cloud_transparency: float = Field(
        0.6,
        ge=0.1,
        le=0.95,
        title="云：透明度下限",
        description="星点亮度低于同一位置通常水平的这个比例时判为云。越高剔除越多。",
    )
    cloud_sigma: float = Field(
        5.0,
        ge=2.0,
        le=20.0,
        title="云：亮度偏离阈值",
        description="扣除背景与共识天空后，局部平滑残差偏离超过多少倍噪声判为云（被灯光照亮的云，"
        "或遮住银河的云）。越小剔除越多。",
    )
    static_residual: bool = Field(
        True,
        title="扣除相机静止残差",
        description="估计扣除逐帧背景后仍固定在相机里的光（地平线上方迅速变亮的光害、镜头角落"
        "色偏），堆栈时逐帧扣除、合成时按地景位置加回：光害跟着地景，不随星空转动抹成沿地景轮廓"
        "的亮带。",
    )
    preview_size: int = Field(
        1600,
        ge=512,
        le=4096,
        title="预览分辨率",
        description="结果页即时预览所用天空图的分辨率（相机画幅长边对应的像素数）。",
    )


def _resize(image: Float32Array, width: int, height: int) -> Float32Array:
    return np.asarray(
        cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), dtype=np.float32
    )


def _warp_float(
    image: Float32Array,
    transform: SkyViewTransform | SourceScaledTransform,
    width: int,
    height: int,
    step: int = 8,
) -> Float32Array:
    """把 ``image`` 按 ``transform``（输出像素 → 源像素）重采样；源外为 NaN。"""
    mx, my = InverseMap(transform, width, height, step=step).rows(0, height)
    out = cv2.remap(
        image,
        np.nan_to_num(mx, nan=-1e6),
        np.nan_to_num(my, nan=-1e6),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(np.nan, np.nan, np.nan, np.nan),
    )
    return np.asarray(out, dtype=np.float32)


def atlas_view(
    camera: CameraModel, rotations: list[npt.NDArray[np.float64]], focal: float
) -> ViewGeometry:
    """覆盖全部帧的等距柱状视角（锚点相机坐标，光轴为中心）。"""
    outline = frame_outline_rays(camera)
    base = ViewGeometry("equirectangular", 2, 2, focal, 0.0, 0.0, camera)
    rays = np.concatenate([outline @ np.asarray(r).T for r in rotations])
    bounds = base.plane_bounds(rays)
    assert bounds is not None
    x0, y0, x1, y1 = bounds
    pad = 2.0 / focal
    width = math.ceil((x1 - x0 + 2 * pad) * focal) + 1
    height = math.ceil((y1 - y0 + 2 * pad) * focal) + 1
    return ViewGeometry(
        "equirectangular",
        width,
        height,
        focal,
        (pad - x0) * focal,
        (pad - y0) * focal,
        camera,
    )


def _sky_valid(mask: SkyMask, width: int, height: int) -> BoolArray:
    """模型分辨率的天空（保守：边界向天空收一圈，并去掉画面边缘）。"""
    if mask.has_ground:
        sky = _resize(mask.load(), width, height) >= 0.95
    else:
        sky = np.ones((height, width), dtype=bool)
    sky = cv2.erode(sky.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    sky[:2], sky[-2:], sky[:, :2], sky[:, -2:] = False, False, False, False
    return sky


def _static_vignetting(
    model: npt.NDArray[np.float32], sky: BoolArray, cam_m: CameraModel, camera: CameraModel
) -> Vignetting | None:
    """全序列时间中值的平滑背景上拟合暗角；排除地平线以上一带（光害穹顶不对称）。"""
    n, mh = model.shape[:2]
    picks = np.unique(np.linspace(0, n - 1, min(n, _CONSENSUS_FRAMES)).round().astype(int))
    lum = np.median(
        np.stack([smooth_median(np.asarray(model[i])).mean(axis=2) for i in picks]), axis=0
    ).astype(np.float32)
    ground = ~sky
    ground[:3] = False  # 画面上边缘不是地景（_sky_valid 去掉了边缘）
    top = np.where(ground.any(axis=0), np.argmax(ground, axis=0), mh)
    rows = np.arange(mh)[:, None]
    use = sky & (rows < top[None, :] - _HORIZON_BAND * mh)
    return fit_static_vignetting(lum, use, cam_m, camera)


class SkyAtlasOperator(Operator[SkyAtlasParams]):
    id: ClassVar[str] = "sky_atlas"
    version: ClassVar[int] = 3  # 相机静止残差（地平线光晕、角落色偏）：去星点、网格 + 阻尼共轭梯度
    title: ClassVar[str] = "全序列天空"
    description: ClassVar[str] = (
        "用全部对齐成功的帧（代理分辨率）估计逐帧光害背景与云，生成天空转动时钟与共识天空图。"
        "堆栈据此扣除各帧背景、剔除云，结果页据此即时预览任意时刻与投影的全景。"
    )
    params_model = SkyAtlasParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "transforms": TransformSet,
        "mask": SkyMask,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"atlas": SkyAtlas}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: SkyAtlasParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        transforms = get_input(inputs, "transforms", TransformSet)
        mask = get_input(inputs, "mask", SkyMask)
        by_proxy = {p.id: p for p in proxies.frames}
        infos = {f.id: f for f in index.frames}
        usable = [
            f
            for f in transforms.usable()
            if f.transform is not None and f.id in by_proxy and f.id in infos
        ]
        if not usable:
            raise ValueError("没有对齐成功的帧")
        times: dict[str, float] = {}
        for f in usable:
            t = capture_seconds(infos[f.id])
            times[f.id] = float(infos[f.id].index) if t is None else t
        usable.sort(key=lambda f: (times[f.id], infos[f.id].index))
        anchor_time = times.get(transforms.reference, times[usable[len(usable) // 2].id])
        width, height = transforms.width, transforms.height
        long_edge = max(width, height)
        mw = max(16, round(width * params.model_size / long_edge))
        mh = max(16, round(height * params.model_size / long_edge))
        frames = [SkyFrameModel(id=f.id, time_s=times[f.id]) for f in usable]

        if transforms.model != "rotation3d" or transforms.camera is None:
            ctx.log.warning("对齐模型不是 rotation3d，不能改变视角与显示时刻，也不估计逐帧背景")
            return {
                "atlas": SkyAtlas(
                    anchor=transforms.reference,
                    anchor_time_s=anchor_time,
                    width=width,
                    height=height,
                    model_width=mw,
                    model_height=mh,
                    frames=frames,
                )
            }

        camera = transforms.camera.to_core()
        rotations = [
            np.asarray(f.transform.matrix, dtype=np.float64) for f in usable if f.transform
        ]
        for frame_model, r in zip(frames, rotations, strict=True):
            frame_model.rotation = r.tolist()
        clock = SkyClock.fit([m.time_s for m in frames], rotations, anchor_time)
        ctx.metric("frames", len(usable))
        ctx.metric("rotation_deg", math.degrees(clock.rate * (clock.span[1] - clock.span[0])))
        cam_m = scaled_camera(camera, mw, mh)
        sky = _sky_valid(mask, mw, mh)
        n = len(usable)

        model_path = ctx.workdir / "_model.npy"
        resid_path = ctx.workdir / "_residual.npy"
        tau_path = ctx.workdir / "_tau.npy"
        try:
            model = np.lib.format.open_memmap(
                model_path, mode="w+", dtype=np.float32, shape=(n, mh, mw, 3)
            )
            for i, f in enumerate(usable):
                ctx.check_cancelled()
                raw = np.load(proxies.path(by_proxy[f.id].file))
                model[i] = _resize(raw.astype(np.float32) / np.float32(65535.0), mw, mh)
                ctx.progress(i + 1, n, "读取代理图", fraction=0.15 * (i + 1) / n)
            model.flush()

            def load(i: int) -> Float32Array:
                return np.asarray(model[i])

            vignetting = (
                _static_vignetting(model, sky, cam_m, camera) if params.vignetting else None
            )
            if vignetting is not None:
                ctx.log.info("暗角（天空自平场）", corner_stops=round(vignetting.corner_stops, 3))
            elif params.vignetting:
                ctx.log.info("未检出可信的暗角，不做暗角校正")

            def fit(valid: Callable[[int], BoolArray]) -> SkyBackgroundFit:
                pairs = collect_pairs(
                    load, valid, rotations, cam_m, (width, height), check=ctx.check_cancelled
                )
                return fit_sky_background(
                    pairs, n, (width, height), vignetting, order=params.background_order
                )

            result = fit(lambda _i: sky)
            ctx.progress(0, 1, "估计逐帧背景与暗角", fraction=0.3)
            ctx.log.info(
                "逐帧背景与暗角（初估）",
                pairs=result.equations,
                rms_before=round(result.rms_before, 6),
                rms_after=round(result.rms_after, 6),
            )
            clear = np.full((n, mh, mw), 255, dtype=np.uint8)
            view_m = atlas_view(cam_m, rotations, cam_m.focal_px)
            if params.clouds:
                clear = self._clouds(
                    ctx,
                    model,
                    result,
                    rotations,
                    cam_m,
                    sky,
                    view_m,
                    (width, height),
                    params,
                    resid_path,
                    tau_path,
                )
                masks = clear > 0

                def valid(i: int) -> BoolArray:
                    out: BoolArray = sky & masks[i]
                    return out

                result = fit(valid)
                ctx.progress(0, 1, "复估逐帧背景与暗角", fraction=0.72)
            coefficients = result.coefficients
            static = self._static(
                ctx, model, result, rotations, cam_m, sky, clear, view_m, (width, height), params
            )
            ctx.progress(0, 1, "相机静止残差", fraction=0.75)
            ctx.metric("background_rms_before", result.rms_before)
            ctx.metric("background_rms_after", result.rms_after)
            ctx.metric(
                "vignetting_corner_stops", 0.0 if vignetting is None else vignetting.corner_stops
            )
            model._mmap.close()  # type: ignore[attr-defined]  # Windows 删除前须先关闭映射
        finally:
            for path in (model_path, resid_path, tau_path):
                path.unlink(missing_ok=True)

        for model_frame, c in zip(frames, coefficients, strict=True):
            model_frame.background = np.round(c, 9).tolist()
        sky_pixels = max(1, int(sky.sum()))
        for i, model_frame in enumerate(frames):
            model_frame.cloud_fraction = round(float((sky & (clear[i] == 0)).sum()) / sky_pixels, 4)
        cloudy = [m.cloud_fraction for m in frames]
        ctx.metric("cloud_fraction_mean", float(np.mean(cloudy)))
        ctx.metric("cloud_fraction_max", float(np.max(cloudy)))
        ctx.metric("cloudy_frames", sum(c > 0.2 for c in cloudy))
        np.save(ctx.workdir / "clear.npy", clear)
        np.save(ctx.workdir / "static.npy", static)

        atlas = SkyAtlas(
            anchor=transforms.reference,
            anchor_time_s=anchor_time,
            width=width,
            height=height,
            camera=transforms.camera,
            order=params.background_order,
            model_width=mw,
            model_height=mh,
            omega=(float(clock.omega[0]), float(clock.omega[1]), float(clock.omega[2])),
            vignetting=(0.0, 0.0) if vignetting is None else (vignetting.a, vignetting.b),
            frames=frames,
            valid="clear.npy",
            static="static.npy",
        )
        self._display_atlas(
            ctx,
            atlas,
            usable_ids=[f.id for f in usable],
            proxies=proxies,
            mask=mask,
            camera=camera,
            rotations=rotations,
            clear=clear,
            static=static,
            params=params,
        )
        ctx.log.info(
            "全序列天空完成",
            frames=n,
            rotation_deg=round(math.degrees(clock.rate * (clock.span[1] - clock.span[0])), 2),
            cloudy_frames=sum(c > 0.2 for c in cloudy),
        )
        return {"atlas": atlas}

    @staticmethod
    def _static(
        ctx: OpContext,
        model: npt.NDArray[np.float32],
        fit: SkyBackgroundFit,
        rotations: list[npt.NDArray[np.float64]],
        cam_m: CameraModel,
        sky: BoolArray,
        clear: npt.NDArray[np.uint8],
        view_m: ViewGeometry,
        full: tuple[int, int],
        params: SkyAtlasParams,
    ) -> Float32Array:
        """相机静止残差：最终背景与云蒙版下，交替估计共识天空与固定在相机里的残余光。"""
        mh, mw = model.shape[1:3]
        if not params.static_residual:
            return np.zeros((mh, mw, 3), dtype=np.float32)
        width, height = full
        gain = (
            np.ones((mh, mw, 1), dtype=np.float32)
            if fit.vignetting is None
            else fit.vignetting.gain_image(mw, mh, full)[..., None]
        )

        def corrected(i: int) -> Float32Array:
            background = BackgroundField(
                params.background_order, width, height, fit.coefficients[i]
            ).image(mw, mh)
            ok = sky & (clear[i] > 0)
            out: Float32Array = np.where(
                ok[..., None], np.asarray(model[i]) * gain - background, np.nan
            ).astype(np.float32)
            return out

        static = static_residual(corrected, rotations, cam_m, view_m, check=ctx.check_cancelled)
        lum = static.mean(axis=2)[sky]
        ctx.metric("static_p95", float(np.percentile(np.abs(lum), 95)) if lum.size else 0.0)
        ctx.log.info(
            "相机静止残差",
            p95=round(float(np.percentile(np.abs(lum), 95)) if lum.size else 0.0, 5),
        )
        ctx.preview("static", auto_stretch(static - float(np.min(static))))
        return static

    @staticmethod
    def _clouds(
        ctx: OpContext,
        model: npt.NDArray[np.float32],
        fit: SkyBackgroundFit,
        rotations: list[npt.NDArray[np.float64]],
        cam_m: CameraModel,
        sky: BoolArray,
        view_m: ViewGeometry,
        full: tuple[int, int],
        params: SkyAtlasParams,
        resid_path: Path,
        tau_path: Path,
    ) -> npt.NDArray[np.uint8]:
        """逐帧云蒙版（255 = 晴空可用）：透明度与平滑残差都相对同一相机位置的时间中值判断。"""
        n, mh, mw = model.shape[:3]
        width, height = full
        backgrounds = [
            BackgroundField(params.background_order, width, height, fit.coefficients[i]).image(
                mw, mh
            )
            for i in range(n)
        ]
        gain = (
            np.ones((mh, mw, 1), dtype=np.float32)
            if fit.vignetting is None
            else fit.vignetting.gain_image(mw, mh, full)[..., None]
        )
        # 共识天空：均匀抽取的帧，扣除背景后在天球坐标取时间中值（云占少数时被中值去掉）
        picks = np.unique(np.linspace(0, n - 1, min(n, _CONSENSUS_FRAMES)).round().astype(int))
        stack = np.full((len(picks), view_m.height, view_m.width, 3), np.nan, dtype=np.float32)
        for k, i in enumerate(picks):
            ctx.check_cancelled()
            corrected = np.where(sky[..., None], model[i] * gain - backgrounds[i], np.nan)
            transform = SkyViewTransform(view_m, RotationTransform(cam_m, rotations[i]))
            stack[k] = _warp_float(
                corrected.astype(np.float32), transform, view_m.width, view_m.height
            )
            ctx.progress(k + 1, len(picks), "共识天空", fraction=0.3 + 0.1 * (k + 1) / len(picks))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            consensus = np.nanmedian(stack, axis=0).astype(np.float32)
        del stack
        ys, xs = np.mgrid[0:mh, 0:mw].astype(np.float64)
        rays = cam_m.pixel_to_ray(xs.ravel(), ys.ravel())
        residual = np.lib.format.open_memmap(
            resid_path,
            mode="w+",
            dtype=np.float32,
            shape=(n, mh, mw),
        )
        taus = np.lib.format.open_memmap(
            tau_path,
            mode="w+",
            dtype=np.float16,
            shape=(n, 2, mh, mw),
        )
        for i in range(n):
            ctx.check_cancelled()
            qx, qy = view_m.ray_to_pixel(rays @ rotations[i].T)
            seen = cv2.remap(
                consensus,
                np.nan_to_num(qx, nan=-1e6).reshape(mh, mw).astype(np.float32),
                np.nan_to_num(qy, nan=-1e6).reshape(mh, mw).astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(np.nan, np.nan, np.nan, np.nan),
            )
            known = sky & np.isfinite(seen).all(axis=2)
            frame = np.asarray(model[i]) * gain
            r = (frame - backgrounds[i] - np.nan_to_num(seen)).mean(axis=2)
            residual[i] = np.where(known, r, np.nan)
            tau = transparency(bandpass(frame), bandpass(np.nan_to_num(seen)), known)
            taus[i, 0] = np.where(known, tau.value, np.nan)
            taus[i, 1] = np.where(known, np.minimum(tau.error, 60000.0), np.nan)
            ctx.progress(i + 1, n, "逐帧对比", fraction=0.4 + 0.15 * (i + 1) / n)
        static_r = np.empty((mh, mw), dtype=np.float32)
        static_t = np.empty((mh, mw), dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for y in range(0, mh, 32):
                ctx.check_cancelled()
                static_r[y : y + 32] = np.nanmedian(residual[:, y : y + 32], axis=0)
                static_t[y : y + 32] = np.nanmedian(
                    taus[:, 0, y : y + 32].astype(np.float32), axis=0
                )
        static_r = np.nan_to_num(static_r)
        static_t = np.where(np.isfinite(static_t), np.maximum(static_t, 0.05), 1.0)
        candidates = np.zeros((n, mh, mw), dtype=bool)
        for i in range(n):
            ctx.check_cancelled()
            r = np.asarray(residual[i])
            known = np.isfinite(r)
            value = np.asarray(taus[i, 0], dtype=np.float32)
            error = np.asarray(taus[i, 1], dtype=np.float32)
            candidates[i] = cloud_candidates(
                np.where(known, r - static_r, 0.0).astype(np.float32),
                np.where(known, value / static_t, 1.0).astype(np.float32),
                np.where(known, error / static_t, np.inf).astype(np.float32),
                known,
                tau_min=params.cloud_transparency,
                k_sigma=params.cloud_sigma,
            )
            ctx.progress(i + 1, n, "识别云", fraction=0.55 + 0.08 * (i + 1) / n)
        clear = np.full((n, mh, mw), 255, dtype=np.uint8)
        for i in range(n):
            bad = persistent(
                candidates[i - 1] if i > 0 else None,
                candidates[i],
                candidates[i + 1] if i + 1 < n else None,
            )
            clear[i][grow(bad, 2)] = 0
        ctx.progress(0, 1, "识别云", fraction=0.65)
        residual._mmap.close()  # type: ignore[attr-defined]
        taus._mmap.close()  # type: ignore[attr-defined]
        return clear

    @staticmethod
    def _display_atlas(
        ctx: OpContext,
        atlas: SkyAtlas,
        *,
        usable_ids: list[str],
        proxies: ProxyFrames,
        mask: SkyMask,
        camera: CameraModel,
        rotations: list[npt.NDArray[np.float64]],
        clear: npt.NDArray[np.uint8],
        static: Float32Array,
        params: SkyAtlasParams,
    ) -> None:
        """预览用共识天空（锚点时刻、等距柱状，已扣除相机静止残差）与静止地景（相机坐标）。"""
        by_proxy = {p.id: p for p in proxies.frames}
        k = params.preview_size / max(camera.width, camera.height)
        view = atlas_view(camera, rotations, camera.focal_px * k)
        if view.width * view.height > _MAX_ATLAS_PIXELS:
            f = math.sqrt(_MAX_ATLAS_PIXELS / (view.width * view.height))
            view = atlas_view(camera, rotations, camera.focal_px * k * f)
        total = np.zeros((view.height, view.width, 3), dtype=np.float64)
        count = np.zeros((view.height, view.width), dtype=np.uint16)
        sky_full = mask.load() if mask.has_ground else None
        n = len(usable_ids)
        ground_picks = set(
            np.unique(np.linspace(0, n - 1, min(n, _GROUND_FRAMES)).round().astype(int)).tolist()
        )
        ground_stack: list[Float32Array] = []
        static_px: Float32Array | None = None
        for i, fid in enumerate(usable_ids):
            ctx.check_cancelled()
            proxy = by_proxy[fid]
            image = np.load(proxies.path(proxy.file)).astype(np.float32) / np.float32(65535.0)
            ph, pw = image.shape[:2]
            gain = atlas.gain_image(pw, ph)
            if gain is not None:
                image *= gain[..., None]
            if i in ground_picks:
                ground_stack.append(image)
            background = atlas.background(i)
            if background is not None:
                image = image - background.image(pw, ph)
            if static_px is None or static_px.shape[:2] != (ph, pw):
                static_px = np.asarray(
                    cv2.resize(static, (pw, ph), interpolation=cv2.INTER_LINEAR), np.float32
                )
            image = image - static_px
            ok = cv2.resize(clear[i], (pw, ph), interpolation=cv2.INTER_NEAREST) > 0
            if sky_full is not None:
                ok &= cv2.resize(sky_full, (pw, ph), interpolation=cv2.INTER_LINEAR) >= 0.5
            image[~ok] = np.nan
            transform = SourceScaledTransform(
                SkyViewTransform(view, RotationTransform(camera, rotations[i])), proxy.scale
            )
            warped = _warp_float(image, transform, view.width, view.height)
            good = np.isfinite(warped).all(axis=2)
            total[good] += warped[good]
            count[good] += 1
            ctx.progress(i + 1, n, "生成预览天空图", fraction=0.75 + 0.22 * (i + 1) / n)
        mean = (total / np.maximum(count, 1)[..., None]).astype(np.float32)
        mean[count == 0] = np.nan
        np.save(ctx.workdir / "atlas.npy", mean)
        np.save(ctx.workdir / "atlas_coverage.npy", count)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ground = np.nanmedian(np.stack(ground_stack), axis=0).astype(np.float32)
        np.save(ctx.workdir / "ground.npy", ground)
        atlas.atlas = "atlas.npy"
        atlas.atlas_coverage = "atlas_coverage.npy"
        atlas.ground = "ground.npy"
        atlas.atlas_view = ViewSpec.from_core(view)
        ctx.metric("atlas_width", view.width)
        ctx.metric("atlas_height", view.height)
        ctx.preview("atlas", auto_stretch(np.nan_to_num(mean)))
        cov = (np.clip(count / max(1, n), 0, 1) * 255).astype(np.uint8)
        ctx.preview("coverage", cov)
        ctx.preview("clouds", _cloud_strip(clear, atlas))


def _cloud_strip(clear: npt.NDArray[np.uint8], atlas: SkyAtlas) -> npt.NDArray[np.uint8]:
    """云量概览：每帧一列，列内为各行被判为云的比例（亮 = 云多），按时间从左到右。"""
    n, mh, _ = clear.shape
    cloud = 1.0 - clear.astype(np.float32).mean(axis=2) / 255.0  # (n, mh)
    image = (np.clip(cloud.T * 4.0, 0, 1) * 255).astype(np.uint8)
    width = max(n, 256)
    return np.asarray(
        cv2.resize(image, (width, mh), interpolation=cv2.INTER_NEAREST), dtype=np.uint8
    )
