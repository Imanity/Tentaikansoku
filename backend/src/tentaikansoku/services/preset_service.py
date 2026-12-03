"""自定义预设（CFG-04）：把项目当前的参数存为预设、删除、导出为 JSON、从 JSON 导入。

参数一律按模板中各步骤的算子参数模型校验：未知步骤、未知参数名、类型或范围不对都拒绝，
避免把错误的预设带进项目。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from tentaikansoku.pipeline.presets import PRESETS, merge_params
from tentaikansoku.pipeline.templates import TEMPLATES
from tentaikansoku.services.errors import InvalidRequestError, NotFoundError
from tentaikansoku.services.models import PresetInfo
from tentaikansoku.services.project_service import (
    OpenProject,
    ProjectService,
    preset_params,
)
from tentaikansoku.storage.project_file import migrate_meteor_params
from tentaikansoku.storage.user_presets import is_user_preset

PRESET_FORMAT: Literal["tentaikansoku.preset"] = "tentaikansoku.preset"
PRESET_VERSION = 1
_MAX_STEPS = 64
_MAX_PARAMS_PER_STEP = 64


class PresetExport(BaseModel):
    """导出文件的格式（JSON）。"""

    format: Literal["tentaikansoku.preset"] = PRESET_FORMAT
    version: int = Field(PRESET_VERSION, ge=1, description="文件格式版本")
    template: str
    title: str = Field(min_length=1, max_length=60)
    description: str = Field("", max_length=500)
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PresetService:
    def __init__(self, projects: ProjectService) -> None:
        self._projects = projects

    def save_from_project(self, project: OpenProject, title: str, description: str) -> PresetInfo:
        """把项目当前生效的参数（所选预设 + 用户修改）存为新的自定义预设。"""
        params = merge_params(preset_params(project.file), project.file.params)
        return self._add(project.file.template, title, description, params)

    def delete(self, preset_id: str) -> None:
        if preset_id in PRESETS:
            raise InvalidRequestError(
                f"内置预设不能删除：{preset_id}",
                message_key="errors.preset_builtin",
                params={"preset": preset_id},
            )
        if not is_user_preset(preset_id) or not self._projects.user_presets.remove(preset_id):
            raise NotFoundError(
                f"未知预设：{preset_id}",
                message_key="errors.unknown_preset",
                params={"preset": preset_id},
            )

    def export(self, preset_id: str) -> PresetExport:
        info = next((p for p in self._projects.presets() if p.id == preset_id), None)
        if info is None:
            raise NotFoundError(
                f"未知预设：{preset_id}",
                message_key="errors.unknown_preset",
                params={"preset": preset_id},
            )
        return PresetExport(
            template=info.template,
            title=info.title,
            description=info.description,
            params=info.params,
        )

    def import_preset(self, data: PresetExport) -> PresetInfo:
        if data.version > PRESET_VERSION:
            raise InvalidRequestError(
                f"预设文件版本过新：{data.version}",
                message_key="errors.invalid_preset_file",
                params={"reason": f"version {data.version}"},
            )
        return self._add(data.template, data.title, data.description, data.params)

    # ---------------------------------------------------------------- 内部
    def _add(
        self, template: str, title: str, description: str, params: dict[str, dict[str, Any]]
    ) -> PresetInfo:
        title = title.strip()
        if not title:
            raise InvalidRequestError("预设名不能为空", message_key="errors.invalid_preset_file")
        clean = self.validate(template, params)
        try:
            entry = self._projects.user_presets.add(template, title, description.strip(), clean)
        except ValueError as exc:
            raise InvalidRequestError(
                str(exc), message_key="errors.too_many_presets", params={"max": 200}
            ) from exc
        return next(p for p in self._projects.presets() if p.id == entry.id)

    def validate(
        self, template_id: str, params: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """按模板中各步骤的参数模型校验，返回规范化（JSON 序列化后）的参数。"""
        template = TEMPLATES.get(template_id)
        if template is None:
            raise InvalidRequestError(
                f"未知模板：{template_id}",
                message_key="errors.unknown_template",
                params={"template": template_id},
            )
        if len(params) > _MAX_STEPS:
            raise InvalidRequestError("预设的步骤太多", message_key="errors.invalid_preset_file")
        params = migrate_meteor_params(params)
        operators = {s.id: s.operator for s in template.steps}
        clean: dict[str, dict[str, Any]] = {}
        for step, values in params.items():
            if step not in operators:
                raise InvalidRequestError(
                    f"模板 {template_id} 没有步骤 {step}",
                    message_key="errors.unknown_step",
                    params={"step": step},
                )
            op = self._projects.registry.get(operators[step])
            fields = op.params_model.model_fields
            unknown = [k for k in values if k not in fields]
            if unknown or len(values) > _MAX_PARAMS_PER_STEP:
                raise InvalidRequestError(
                    f"步骤 {step} 没有参数 {unknown[:1]}",
                    message_key="errors.invalid_params",
                    params={"step": step},
                )
            try:
                parsed = op.parse_params(values).model_dump(mode="json")
            except ValidationError as exc:
                raise InvalidRequestError(
                    f"步骤 {step} 的参数不合法：{exc.errors()[0]['msg']}",
                    message_key="errors.invalid_params",
                    params={"step": step},
                ) from exc
            if values:
                clean[step] = {k: parsed[k] for k in values}
        return clean
