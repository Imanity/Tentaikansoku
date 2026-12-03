from __future__ import annotations

import json
from pathlib import Path

import pytest

from tentaikansoku.storage.project_file import ProjectFile


@pytest.mark.parametrize(
    ("policy", "expected"), [("smart", "always"), ("never", "never"), ("always", "always")]
)
def test_legacy_workflow_migrates_smart_default_once(
    tmp_path: Path, policy: str, expected: str
) -> None:
    data = {
        "id": "p",
        "name": "test",
        "created_at": "2026-12-02T00:00:00Z",
        "template": "fixed",
        "review_policy": policy,
    }
    path = tmp_path / "project.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    project = ProjectFile.load(path)
    assert project.review_policy == expected
    project.review_policy = "smart"
    project.save(path)
    assert ProjectFile.load(path).review_policy == "smart"  # 新版手动选的策略保留


def test_legacy_meteor_params_and_refinement_survive_save_and_reopen(tmp_path: Path) -> None:
    data = {
        "id": "p",
        "name": "test",
        "created_at": "2026-12-03T00:00:00Z",
        "template": "fixed",
        "params": {"paste": {"placement": "ground", "feather": 3, "gain": 0.8}},
        "preset_params": {"paste": {"auto_accept": False, "placement": "stars"}},
        "meteor_refinement": {"0123456789ab": {"enabled": False, "gain": 0.5}},
    }
    path = tmp_path / "project.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    project = ProjectFile.load(path)
    assert project.params == {
        "paste": {"gain": 0.8},
        "extract": {"placement": "ground", "feather": 3},
    }
    assert project.preset_params == {
        "paste": {},
        "extract": {"auto_accept": False, "placement": "stars"},
    }
    assert project.meteor_refinement["0123456789ab"].enabled is False
    project.save(path)
    assert ProjectFile.load(path) == project
