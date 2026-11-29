from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tentaikansoku.api.app import create_app
from tentaikansoku.config import Settings

TEST_TOKEN = "test-token"

# 演示算子的快速参数：小尺寸、无人为延迟
FAST_GENERATE = {"frames": 4, "width": 256, "height": 256, "stars": 50, "delay_ms": 0}
FAST_STACK = {"delay_ms": 0}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(token=TEST_TOKEN, data_dir=tmp_path / "data", port=8765)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings, allowed_hosts={"testserver"}, use_processes=False)
    with TestClient(app, headers={"X-TKS-Token": TEST_TOKEN}) as c:
        yield c


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path
