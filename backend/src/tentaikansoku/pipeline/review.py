"""审核检查点（product.md §6）：算子在结果不可靠时请求人工审核，一键处理按暂停策略决定是否停下。

审核请求写在步骤产物目录的 ``review.json`` 中，与产物一起缓存：同样的输入与参数，命中缓存时
也能知道这份结果需要审核。用户「看起来没问题，继续」时，批准的是这一份结果（缓存键）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tentaikansoku.pipeline.cache import ArtifactCache

REVIEW_FILE = "review.json"
ReviewPolicy = Literal["smart", "always", "never"]
"""smart：只在算子请求审核时暂停；always：每个可审核步骤都暂停；never：从不暂停。"""


@dataclass(frozen=True)
class ReviewRequest:
    reason: str


def write_review(workdir: Path, reason: str) -> None:
    (workdir / REVIEW_FILE).write_text(
        json.dumps({"reason": reason}, ensure_ascii=False), encoding="utf-8"
    )


def read_review(cache: ArtifactCache, key: str) -> ReviewRequest | None:
    path = cache.dir_of(key) / REVIEW_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return ReviewRequest(reason=str(data.get("reason", "")))


def needs_review(
    *, reviewable: bool, policy: ReviewPolicy, approved: bool, request: ReviewRequest | None
) -> bool:
    """这份结果是否需要用户审核后才能继续。"""
    if not reviewable or policy == "never" or approved:
        return False
    return policy == "always" or request is not None
