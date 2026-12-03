"""内置预设（CFG-01）：一组跨步骤的参数覆盖，绑定到某个管线模板。

生效参数的层次：算子默认值 ← 预设 ← 用户覆盖项。切换预设会清空用户覆盖项（预设覆盖全部步骤参数）。
预设是数据而不是代码：新增预设只需在这里加一项，并保证参数能通过各算子的参数模型校验
（tests/unit/pipeline/test_presets.py 会检查）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from tentaikansoku.storage.project_file import migrate_meteor_params

StepOverrides = Mapping[str, Mapping[str, Any]]
"""步骤 ID → 参数名 → 值。"""


@dataclass(frozen=True)
class Preset:
    id: str
    template: str
    title: str
    description: str
    params: StepOverrides = field(default_factory=dict)
    max_focal_35mm: float | None = None
    """推荐条件：35mm 等效焦距不超过此值时推荐（None 表示不限，作为兜底）。"""
    auto: bool = True
    """是否参与按焦距自动推荐（流星雨等场景预设由用户手动选择）。"""


FIXED_WIDE = Preset(
    id="fixed_wide",
    template="fixed",
    title="固定机位·广角",
    description="35mm 等效焦距 ≤ 28mm 的超广角 / 广角星空风光。对齐时联合估计焦距与镜头畸变，"
    "四角星点也能对准；轻度缩星，突出银河。",
    params={"align": {"model": "auto", "fit_distortion": True}, "stars": {"strength": 0.4}},
    max_focal_35mm=28.0,
)

FIXED_STANDARD = Preset(
    id="fixed_standard",
    template="fixed",
    title="固定机位·标准",
    description="35mm 等效焦距 > 28mm 的标准 / 中焦星空风光。畸变很小，对齐时不估计畸变"
    "（固定为 0），视场里的星更少时拟合也更稳。",
    params={"align": {"model": "auto", "fit_distortion": False}},
)

METEOR_SHOWER = Preset(
    id="meteor_shower",
    template="fixed",
    title="流星雨",
    description="流星雨等数百张的连续拍摄：流星识别更灵敏、自动贴回的门槛更低，并另存单独的流星图层，"
    "方便在后期软件中调整。对齐同「固定机位·广角」。",
    params={
        "align": {"model": "auto", "fit_distortion": True},
        "meteors": {"sensitivity": 3.5, "accept_confidence": 0.6},
        "extract": {"auto_accept": True},
        "export": {"meteor_layer": True},
    },
    auto=False,
)

METEOR_NIGHT = Preset(
    id="meteor_night",
    template="fixed",
    title="整夜流星合成",
    description="固定机位整夜（数小时）连续拍摄的流星合成：全部帧按拍摄时间预测对齐，流星在各帧中识别；"
    "天空与地景只用基准帧前后 30 分钟的帧堆栈（星空转动大，光害会被抹开）；流星按地景对齐贴回，"
    "整夜的流星都留在画面内。",
    params={
        "align": {"model": "auto", "fit_distortion": True, "long_range": True},
        "meteors": {"sensitivity": 3.5, "accept_confidence": 0.6},
        "stack": {"window_minutes": 60},
        "ground": {"window_minutes": 60},
        "extract": {"auto_accept": True, "placement": "ground"},
        "export": {"meteor_layer": True},
    },
    auto=False,
)

TRACKING = Preset(
    id="tracking",
    template="tracking",
    title="赤道仪跟踪",
    description="天空来自跟踪帧、地景来自未跟踪的地景帧（在帧视图中按 G 指定）：按地景帧分割天地，"
    "天空堆栈排除地景帧并逐帧跟随地景的移动，地平线附近覆盖不足处用地景帧补齐。",
    params={
        "align": {"model": "auto", "fit_distortion": True},
        "segment": {"source": "ground_frames"},
        "stack": {"ground_motion": "tracked"},
        "compose": {"fill_source": "ground_frame"},
    },
)

PRESETS: dict[str, Preset] = {
    p.id: p for p in (FIXED_WIDE, FIXED_STANDARD, METEOR_SHOWER, METEOR_NIGHT, TRACKING)
}
DEFAULT_PRESETS: dict[str, str] = {"fixed": FIXED_WIDE.id, "tracking": TRACKING.id}
"""模板 → 没有焦距信息时使用的预设。没有列出的模板不使用预设。"""


def presets_for(template: str) -> list[Preset]:
    return [p for p in PRESETS.values() if p.template == template]


def get_preset(preset_id: str) -> Preset:
    try:
        return PRESETS[preset_id]
    except KeyError:
        raise KeyError(f"未知预设：{preset_id}") from None


def recommend_preset(template: str, focal_35mm: float | None) -> Preset | None:
    """按 35mm 等效焦距推荐预设：取满足 ``max_focal_35mm`` 的最小档；没有焦距时用模板默认。"""
    default = DEFAULT_PRESETS.get(template)
    if default is None:
        return None
    if focal_35mm is None or focal_35mm <= 0:
        return PRESETS[default]
    ranked = sorted(
        (p for p in presets_for(template) if p.auto),
        key=lambda p: float("inf") if p.max_focal_35mm is None else p.max_focal_35mm,
    )
    for preset in ranked:
        if preset.max_focal_35mm is None or focal_35mm <= preset.max_focal_35mm:
            return preset
    return PRESETS[default]


def merge_params(base: StepOverrides, overrides: StepOverrides) -> dict[str, dict[str, Any]]:
    """逐步骤合并参数覆盖：``overrides`` 中的值优先。"""
    merged = migrate_meteor_params(base)
    for step, values in migrate_meteor_params(overrides).items():
        merged.setdefault(step, {}).update(values)
    return merged
