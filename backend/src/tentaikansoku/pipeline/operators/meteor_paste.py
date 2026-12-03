"""从独立流星块合成最终结果；修改底图、显隐或亮度不再解码源片。"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from typing import ClassVar

import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.meteors import MeteorLayer, MeteorRefinementInput
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.stack import downscale


class PasteParams(BaseModel):
    gain: float = Field(
        1.0,
        ge=0.0,
        le=3.0,
        title="流星亮度",
        description="全部流星的亮度倍数；与结果页的单颗亮度相乘。1 为原始亮度，0 隐藏全部流星。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.1}},
    )


class MeteorPasteOperator(Operator[PasteParams]):
    id: ClassVar[str] = "meteor_paste"
    version: ClassVar[int] = 6  # 独立提取缓存与持久化逐颗精修
    title: ClassVar[str] = "流星贴回"
    description: ClassVar[str] = (
        "将已提取的流星按逐颗显隐和亮度贴回底图；可反复精修而无需重新解码原片。"
    )
    params_model = PasteParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "meteors": MeteorLayer,
        "refinement": MeteorRefinementInput,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer, "layer": MeteorLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: PasteParams
    ) -> Mapping[str, Artifact]:
        base = get_input(inputs, "image", ImageLayer)
        layer = get_input(inputs, "meteors", MeteorLayer)
        refinement = get_input(inputs, "refinement", MeteorRefinementInput)
        if (base.width, base.height) != (layer.width, layer.height):
            raise ValueError("流星图层与底图尺寸不一致，请重新提取流星")
        ctx.check_cancelled()
        result_path = ctx.workdir / "result.npy"
        shutil.copyfile(base.path(base.file), result_path)
        result = np.load(result_path, mmap_mode="r+")
        patches = []
        folder = ctx.workdir / "patches"
        folder.mkdir()
        for i, patch in enumerate(layer.patches):
            ctx.check_cancelled()
            edit = refinement.edits.get(patch.candidate)
            gain = patch.gain * (edit.gain if edit is not None else 1.0)
            if (edit is None or edit.enabled) and gain > 0 and params.gain > 0:
                data = np.load(layer.path(patch.file), mmap_mode="r")
                try:
                    for row in range(0, patch.height, 128):
                        ctx.check_cancelled()
                        end = min(row + 128, patch.height)
                        region = result[
                            patch.y + row : patch.y + end, patch.x : patch.x + patch.width
                        ]
                        region += np.float32(params.gain * gain) * data[row:end]
                finally:
                    data._mmap.close()
                # 产物自包含；缓存清理后，最终结果与流星单独导出仍然可用。
                file = f"patches/{patch.candidate}.npy"
                shutil.copyfile(layer.path(patch.file), ctx.workdir / file)
                patches.append(patch.model_copy(update={"file": file, "gain": gain}))
            ctx.progress(
                i + 1, len(layer.patches), "合成流星", fraction=0.9 * (i + 1) / len(layer.patches)
            )
        result.flush()
        ctx.metric("meteors_pasted", len(patches))
        ctx.metric("meteors_available", len(layer.patches))
        ctx.preview("result", auto_stretch(downscale(np.asarray(result), 2048)))
        del result
        ctx.log.info("流星合成完成", meteors=len(patches), gain=params.gain)
        return {
            "image": ImageLayer(
                file="result.npy", width=base.width, height=base.height, channels=3
            ),
            "layer": MeteorLayer(
                width=base.width, height=base.height, gain=params.gain, patches=patches
            ),
        }
