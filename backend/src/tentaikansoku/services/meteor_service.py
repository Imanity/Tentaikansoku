"""流星候选与审核：列出候选（含裁剪图与生效的接受状态）、保存人工审核（项目输入）。"""

from __future__ import annotations

import re
from pathlib import Path

from tentaikansoku.pipeline.meteors import MeteorCandidates
from tentaikansoku.services.artifact_reader import ArtifactReader
from tentaikansoku.services.errors import InvalidRequestError, NotFoundError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import UserInputPayload
from tentaikansoku.services.models import (
    MeteorEntry,
    MeteorList,
    MeteorRefinementInfo,
    MeteorReviewInfo,
)
from tentaikansoku.services.project_service import OpenProject, ProjectService
from tentaikansoku.storage.project_file import MeteorDecision, MeteorEdit

CANDIDATE_ID = re.compile(r"^[0-9a-f]{12}$")
MAX_DECISIONS = 20_000


class MeteorService:
    def __init__(self, reader: ArtifactReader, bus: EventBus, projects: ProjectService) -> None:
        self._reader = reader
        self._bus = bus
        self._projects = projects

    def meteors(self, project: OpenProject) -> MeteorList:
        snap = self._reader.snapshot(project)
        resolved = snap.resolve("meteor_detect", "candidates")
        decisions = dict(project.file.meteor_review)
        auto_accept = self._auto_accept(project)
        result = MeteorList(auto_accept=auto_accept, decisions_count=len(decisions))
        found = resolved.artifact
        if not isinstance(found, MeteorCandidates) or resolved.key is None:
            return result
        frames = snap.resolve("ingest", "frames").artifact
        names: dict[str, str] = {}
        if frames is not None:
            names = {f.id: Path(f.source).name for f in getattr(frames, "frames", [])}
        accepted = {c.id for c in found.accepted(decisions, auto_accept=auto_accept)}
        base = f"/api/projects/{project.id}/meteors/{resolved.key}/crops"
        result.fresh = resolved.fresh
        result.frames_checked = found.frames_checked
        result.candidates = [
            MeteorEntry(
                **c.model_dump(exclude={"crop"}),
                frame_name=names.get(c.frame_id, c.frame_id),
                decision=decisions.get(c.id),
                accepted=c.id in accepted,
                crop_url=f"{base}/{c.id}.jpg" if c.crop else None,
            )
            for c in found.candidates
        ]
        return result

    def crop_file(self, project: OpenProject, key: str, candidate: str) -> Path:
        if not CANDIDATE_ID.match(candidate):
            raise NotFoundError("候选不存在", message_key="errors.meteor_not_found")
        path = project.cache.dir_of(key) / "crops" / f"{candidate}.jpg"
        if not path.is_file():
            raise NotFoundError("候选不存在", message_key="errors.meteor_not_found")
        return path

    def review(self, project: OpenProject) -> MeteorReviewInfo:
        return MeteorReviewInfo(decisions=dict(project.file.meteor_review))

    def refinement(self, project: OpenProject) -> MeteorRefinementInfo:
        return MeteorRefinementInfo(edits=dict(project.file.meteor_refinement))

    def set_refinement(
        self, project: OpenProject, edits: dict[str, MeteorEdit]
    ) -> MeteorRefinementInfo:
        """保存结果页精修；不改识别审核，只令最终合成与导出过期。"""
        bad = next((key for key in edits if not CANDIDATE_ID.fullmatch(key)), None)
        if bad is not None:
            raise InvalidRequestError(
                "流星精修 ID 不合法", message_key="errors.invalid_meteor_id", params={"id": bad}
            )
        if len(edits) > MAX_DECISIONS:
            raise InvalidRequestError(
                "流星精修记录太多",
                message_key="errors.too_many_decisions",
                params={"count": len(edits), "max": MAX_DECISIONS},
            )
        clean = {k: v for k, v in edits.items() if not v.enabled or v.gain != 1.0}
        with project.lock:
            project.file.meteor_refinement = dict(clean)
            project.file.save(project.layout.project_file)
        self._bus.publish(
            project.id,
            UserInputPayload(kind="meteor_refinement", summary={"edited": len(clean)}),
            actor="user",
        )
        return MeteorRefinementInfo(edits=clean)

    def set_review(
        self, project: OpenProject, decisions: dict[str, MeteorDecision]
    ) -> MeteorReviewInfo:
        """整体替换审核结果。"""
        bad = [k for k in decisions if not CANDIDATE_ID.match(k)]
        if bad:
            raise InvalidRequestError(
                f"候选 ID 不合法：{bad[0]}",
                message_key="errors.invalid_meteor_id",
                params={"id": bad[0]},
            )
        if len(decisions) > MAX_DECISIONS:
            raise InvalidRequestError(
                "审核记录太多",
                message_key="errors.too_many_decisions",
                params={"count": len(decisions), "max": MAX_DECISIONS},
            )
        with project.lock:
            project.file.meteor_review = dict(decisions)
            project.file.save(project.layout.project_file)
        summary = {
            "accepted": sum(v == "accept" for v in decisions.values()),
            "rejected": sum(v == "reject" for v in decisions.values()),
        }
        self._bus.publish(
            project.id, UserInputPayload(kind="meteor_review", summary=summary), actor="user"
        )
        return MeteorReviewInfo(decisions=dict(decisions))

    def _auto_accept(self, project: OpenProject) -> bool:
        graph = self._projects.graph(project)
        for step in graph.order:
            node = graph.nodes[step]
            if node.operator.id == "meteor_extract":
                return bool(getattr(node.params, "auto_accept", True))
        return True
