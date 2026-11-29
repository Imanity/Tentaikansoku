"""decode：生成代理图与显示图（algorithms.md §2，ADR-0006）。

M1 只生成代理分辨率的线性数据；全分辨率由下游算子按 :class:`DecodeSettings` 直接从源文件解码。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.io import load_linear
from tentaikansoku.core.io.encode import write_jpeg
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import (
    DecodeSettings,
    FrameIndex,
    FrameInfo,
    ProxyFrame,
    ProxyFrames,
    WhiteBalance,
)
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input


class DecodeParams(BaseModel):
    white_balance: WhiteBalance = Field(
        "camera",
        title="白平衡",
        description="camera：使用相机记录的白平衡；daylight：固定日光白平衡（整段序列颜色一致）。"
        "仅对 RAW 生效。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    proxy_size: int = Field(
        2048,
        ge=1024,
        le=4096,
        title="代理图长边",
        description="代理图（用于预览、交互与快速检测）的长边像素数。越大越清晰，占用磁盘越多。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 256}},
    )


def _decode_one(
    frame: FrameInfo, *, out_dir: str, white_balance: WhiteBalance, proxy_size: int
) -> ProxyFrame:
    """计算进程中执行：半尺寸解码 → 缩放到代理尺寸 → 保存线性 uint16 与拉伸后的 JPEG。"""
    rgb = load_linear(Path(frame.source), white_balance=white_balance, half_size=True)
    h, w = rgb.shape[:2]
    scale = min(1.0, proxy_size / max(h, w))
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = np.asarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), dtype=np.float32)
    ph, pw = rgb.shape[:2]
    out = Path(out_dir)
    file, view = f"proxy/{frame.id}.npy", f"view/{frame.id}.jpg"
    (out / "proxy").mkdir(exist_ok=True)
    np.save(out / file, (np.clip(rgb, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16))
    write_jpeg(out / view, auto_stretch(rgb), quality=90)
    workers.log("debug", "代理图已生成", frame_id=frame.id, size=f"{pw}x{ph}")
    return ProxyFrame(
        id=frame.id, file=file, view=view, width=pw, height=ph, scale=pw / frame.width
    )


class DecodeOperator(Operator[DecodeParams]):
    id: ClassVar[str] = "decode"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "解码"
    description: ClassVar[str] = (
        "把每帧解码为线性数据并生成代理图（RAW 跳过去马赛克的半尺寸快速解码）与显示用的拉伸图。"
        "全分辨率在后续步骤中按同样的解码选项直接从源文件解码，不占用缓存。"
    )
    params_model = DecodeParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"frames": FrameIndex}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"proxies": ProxyFrames}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: DecodeParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        ctx.log.info(
            "开始解码",
            frames=len(index.frames),
            white_balance=params.white_balance,
            proxy_size=params.proxy_size,
        )
        proxies = ctx.map(
            _decode_one,
            index.frames,
            label="解码",
            out_dir=str(ctx.workdir),
            white_balance=params.white_balance,
            proxy_size=params.proxy_size,
        )
        ctx.log.info("解码完成", frames=len(proxies))
        settings = DecodeSettings(white_balance=params.white_balance)
        return {"proxies": ProxyFrames(settings=settings, frames=proxies)}
