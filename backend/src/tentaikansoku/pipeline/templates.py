"""内置管线模板。M2 起继续扩展 fixed，并加入 tracking / panorama / startrail。"""

from __future__ import annotations

from tentaikansoku.pipeline.graph import PipelineTemplate, StepSpec

FIXED = PipelineTemplate(
    id="fixed",
    title="固定机位",
    description="三脚架固定拍摄的星空风光序列：导入、质量分析、天地分离、星点对齐、流星识别、"
    "全序列天空（逐帧背景与云）、全量天空按所选视角堆栈成全景、地景堆栈、合成、去除背景梯度、"
    "缩星、流星贴回与导出。",
    steps=[
        StepSpec(id="ingest", operator="ingest", inputs={"sources": "project.sources"}),
        StepSpec(
            id="calibrate",
            operator="calibrate",
            inputs={"frames": "ingest.frames", "calibration": "project.calibration"},
        ),
        StepSpec(
            id="decode",
            operator="decode",
            inputs={"frames": "ingest.frames", "masters": "calibrate.masters"},
        ),
        StepSpec(id="analyze", operator="analyze", inputs={"frames": "ingest.frames"}),
        StepSpec(
            id="scenario",
            operator="scenario",
            inputs={
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "analysis": "analyze.analysis",
                "selection": "project.selection",
            },
        ),
        StepSpec(
            id="segment",
            operator="segment",
            inputs={
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "strokes": "project.mask_strokes",
                "model": "project.sky_model",
            },
        ),
        StepSpec(
            id="align",
            operator="align",
            inputs={
                "frames": "ingest.frames",
                "analysis": "analyze.analysis",
                "selection": "project.selection",
                "mask": "segment.mask",
                "masters": "calibrate.masters",
            },
        ),
        StepSpec(
            id="meteors",
            operator="meteor_detect",
            inputs={
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "transforms": "align.transforms",
                "mask": "segment.mask",
            },
        ),
        StepSpec(
            id="atlas",
            operator="sky_atlas",
            inputs={
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "transforms": "align.transforms",
                "mask": "segment.mask",
            },
        ),
        StepSpec(
            id="view",
            operator="panorama_view",
            inputs={
                "transforms": "align.transforms",
                "atlas": "atlas.atlas",
                "mask": "segment.mask",
                "panorama": "project.panorama",
            },
        ),
        StepSpec(
            id="stack",
            operator="stack_sky",
            inputs={
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "transforms": "align.transforms",
                "mask": "segment.mask",
                "meteors": "meteors.candidates",
                "analysis": "analyze.analysis",
                "atlas": "atlas.atlas",
                "view": "view.view",
            },
        ),
        StepSpec(
            id="ground",
            operator="stack_ground",
            inputs={
                "transforms": "align.transforms",
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "mask": "segment.mask",
                "selection": "project.selection",
                "ground_frames": "project.ground_frames",
            },
        ),
        StepSpec(
            id="compose",
            operator="compose",
            inputs={
                "sky": "stack.image",
                "sky_coverage": "stack.coverage",
                "ground": "ground.image",
                "mask": "view.mask",
                "transforms": "align.transforms",
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "view": "view.view",
                "atlas": "atlas.atlas",
                "output": "project.panorama_output",
            },
        ),
        StepSpec(
            id="gradient",
            operator="gradient_remove",
            inputs={
                "image": "compose.image",
                "mask": "view.mask",
                "exclusions": "project.gradient_exclusions",
                "alpha": "compose.alpha",
            },
        ),
        StepSpec(
            id="stars",
            operator="star_reduce",
            inputs={"image": "gradient.image", "mask": "view.mask"},
        ),
        StepSpec(
            id="extract",
            operator="meteor_extract",
            inputs={
                "mask": "view.mask",
                "source_mask": "segment.mask",
                "view": "view.view",
                "transforms": "align.transforms",
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "meteors": "meteors.candidates",
                "review": "project.meteor_review",
            },
        ),
        StepSpec(
            id="paste",
            operator="meteor_paste",
            inputs={
                "image": "stars.image",
                "meteors": "extract.layer",
                "refinement": "project.meteor_refinement",
            },
        ),
        StepSpec(
            id="export",
            operator="export",
            inputs={
                "image": "paste.image",
                "meteors": "paste.layer",
                "alpha": "compose.alpha",
                "ground": "compose.ground_layer",
            },
        ),
    ],
)


def _tracking_steps() -> list[StepSpec]:
    """跟踪模板：步骤与固定机位相同，地景帧另外接到天地分离、天空堆栈与合成。

    跟踪拍摄时地景在各帧中移动，按静止相机建立的全序列天空（逐帧背景、云、暗角）与帧坐标的
    天空蒙版都不适用：天空堆栈与合成不接全序列天空，流星提取不接帧坐标蒙版，输出固定为原相机视角。
    """
    extra = {"segment", "stack", "compose", "view"}
    camera_static = {"stack": "atlas", "compose": "atlas", "extract": "source_mask"}
    steps = []
    for spec in FIXED.steps:
        inputs = dict(spec.inputs)
        if spec.id in extra:
            inputs["ground_frames"] = "project.ground_frames"
        inputs.pop(camera_static.get(spec.id, ""), None)
        steps.append(StepSpec(id=spec.id, operator=spec.operator, inputs=inputs))
    return steps


TRACKING = PipelineTemplate(
    id="tracking",
    title="赤道仪跟踪",
    description="赤道仪跟踪拍摄的星空（星点静止、地景移动）加上一两张未跟踪拍摄的地景帧："
    "天空来自跟踪帧，地景与天地分离来自指定的地景帧。",
    steps=_tracking_steps(),
)

DEMO = PipelineTemplate(
    id="demo",
    title="演示管线",
    description="M0 基础设施演示：生成合成星场序列并叠加。",
    steps=[
        StepSpec(id="generate", operator="demo_generate"),
        StepSpec(id="stack", operator="demo_stack", inputs={"frames": "generate.frames"}),
    ],
)

TEMPLATES: dict[str, PipelineTemplate] = {t.id: t for t in (FIXED, TRACKING, DEMO)}
DEFAULT_TEMPLATE = FIXED.id


def get_template(template_id: str) -> PipelineTemplate:
    try:
        return TEMPLATES[template_id]
    except KeyError:
        raise KeyError(f"未知模板：{template_id}") from None


def with_halpha(template: PipelineTemplate) -> PipelineTemplate:
    """启用外部观测时才扩展图，关闭的旧项目保持原有缓存身份。"""
    extra = [
        StepSpec(
            id="ha_solve",
            operator="halpha_solve",
            inputs={
                "analysis": "analyze.analysis",
                "transforms": "align.transforms",
                "mask": "segment.mask",
            },
        ),
        StepSpec(
            id="ha_project",
            operator="halpha_project",
            inputs={
                "survey": "project.halpha_survey",
                "solution": "ha_solve.solution",
                "view": "view.view",
            },
        ),
        StepSpec(
            id="ha_layer",
            operator="halpha_layer",
            inputs={
                "image": "gradient.image",
                "mask": "view.mask",
                "projection": "ha_project.projection",
                "solution": "ha_solve.solution",
                "regions": "project.halpha_regions",
            },
        ),
        StepSpec(
            id="ha_apply",
            operator="halpha_apply",
            inputs={"image": "stars.image", "enhancement": "ha_layer.enhancement"},
        ),
    ]
    steps = []
    for step in template.steps:
        if step.operator == "meteor_paste":
            steps.extend(extra)
            step = step.model_copy(update={"inputs": {**step.inputs, "image": "ha_apply.image"}})
        if step.operator == "export":
            step = step.model_copy(
                update={
                    "operator": "halpha_export",
                    "inputs": {**step.inputs, "halpha": "ha_apply.layer"},
                }
            )
        steps.append(step)
    return template.model_copy(update={"steps": steps})
