"""内置管线模板。M2 起继续扩展 fixed，并加入 tracking / panorama / startrail。"""

from __future__ import annotations

from tentaikansoku.pipeline.graph import PipelineTemplate, StepSpec

FIXED = PipelineTemplate(
    id="fixed",
    title="固定机位",
    description="三脚架固定拍摄的星空风光序列：导入、质量分析、天地分离、星点对齐、流星识别、"
    "天空与地景分别堆栈、合成、流星贴回与导出。",
    steps=[
        StepSpec(id="ingest", operator="ingest", inputs={"sources": "project.sources"}),
        StepSpec(id="decode", operator="decode", inputs={"frames": "ingest.frames"}),
        StepSpec(id="analyze", operator="analyze", inputs={"frames": "ingest.frames"}),
        StepSpec(
            id="segment",
            operator="segment",
            inputs={
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "strokes": "project.mask_strokes",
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
            id="stack",
            operator="stack_sky",
            inputs={
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "transforms": "align.transforms",
                "mask": "segment.mask",
                "meteors": "meteors.candidates",
            },
        ),
        StepSpec(
            id="ground",
            operator="stack_ground",
            inputs={
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "mask": "segment.mask",
                "selection": "project.selection",
            },
        ),
        StepSpec(
            id="compose",
            operator="compose",
            inputs={
                "sky": "stack.image",
                "sky_coverage": "stack.coverage",
                "ground": "ground.image",
                "mask": "segment.mask",
                "transforms": "align.transforms",
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
            },
        ),
        StepSpec(
            id="paste",
            operator="meteor_paste",
            inputs={
                "image": "compose.image",
                "sky": "stack.image",
                "mask": "segment.mask",
                "transforms": "align.transforms",
                "frames": "ingest.frames",
                "proxies": "decode.proxies",
                "meteors": "meteors.candidates",
                "review": "project.meteor_review",
            },
        ),
        StepSpec(
            id="export",
            operator="export",
            inputs={"image": "paste.image", "meteors": "paste.layer"},
        ),
    ],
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

TEMPLATES: dict[str, PipelineTemplate] = {t.id: t for t in (FIXED, DEMO)}
DEFAULT_TEMPLATE = FIXED.id


def get_template(template_id: str) -> PipelineTemplate:
    try:
        return TEMPLATES[template_id]
    except KeyError:
        raise KeyError(f"未知模板：{template_id}") from None
