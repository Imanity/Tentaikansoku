from __future__ import annotations

import hashlib
import io
import ssl
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tentaikansoku.pipeline import models
from tentaikansoku.pipeline.graph import Graph
from tentaikansoku.pipeline.operator import Cancelled
from tentaikansoku.pipeline.registry import build_default_registry
from tentaikansoku.pipeline.templates import FIXED

from .test_graph import _sources


def test_model_install_checks_hash_and_reuses_only_valid_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = b"fixed model bytes" * 100_000
    spec = models.ModelSpec(
        "test",
        "fixed-revision",
        hashlib.sha256(content).hexdigest(),
        len(content),
        "https://example.invalid/model.onnx",
    )
    calls: list[str] = []

    def download(url: str, timeout: int, context: ssl.SSLContext) -> io.BytesIO:
        # 证书照常校验，信任库里有 certifi 的 CA（macOS 上 python.org 版 Python 没有系统 CA）
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname
        assert len(context.get_ca_certs()) > 50
        calls.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(models.urllib.request, "urlopen", download)
    path = models.install_model(tmp_path, spec=spec)
    assert path.read_bytes() == content
    models.install_model(tmp_path, spec=spec)
    assert len(calls) == 1
    path.write_bytes(b"x" * len(content))
    models.install_model(tmp_path, spec=spec)
    assert len(calls) == 2
    assert path.read_bytes() == content


def test_failed_or_cancelled_download_does_not_publish_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = models.ModelSpec("test", "fixed", "0" * 64, 3, "https://example.invalid/model")
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"bad"))
    with pytest.raises(models.ModelUnavailableError, match="校验失败"):
        models.install_model(tmp_path, spec=spec)
    assert not list(tmp_path.rglob("*.onnx"))
    assert not list(tmp_path.rglob("*.part"))

    def cancel() -> None:
        raise Cancelled

    with pytest.raises(Cancelled):
        models.install_model(tmp_path, spec=spec, check_cancelled=cancel)
    assert not list(tmp_path.rglob("*.part"))
    with pytest.raises(Cancelled):
        models.install_model(tmp_path, spec=spec, progress=lambda _a, _b: cancel())
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("failure", ["load", "run", "provider"])
def test_cuda_load_or_inference_failure_retries_cpu_model(failure: str) -> None:
    used: list[str] = []

    class Session:
        def __init__(self, device: str) -> None:
            self.device = device

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="input")]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="output")]

        def run(self, *args: Any) -> list[np.ndarray]:
            if self.device == "cuda" and failure == "run":
                raise RuntimeError("out of memory")
            return [np.full((1, 1, 320, 320), 0.8, np.float32)]

    def load(path: str, *, sess_options: Any, providers: list[Any]) -> Session:
        device = "cuda" if isinstance(providers[0], tuple) else "cpu"
        used.append(device)
        if device == "cuda" and failure == "load":
            raise RuntimeError("CUDA unavailable")
        return Session("cpu" if failure == "provider" else device)

    runtime = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=load)
    predictor = models.SkyPredictor(runtime, Path("unused.onnx"), "cuda")
    result = predictor.predict(np.full((32, 48, 3), 0.1, np.float32))
    assert predictor.device == "cpu"
    assert predictor.fallback_reason
    np.testing.assert_allclose(result, 0.8)
    assert used[0] == "cuda"
    if failure != "provider":
        assert used == ["cuda", "cpu"]


def test_model_availability_changes_only_segmentation_and_downstream_cache() -> None:
    registry = build_default_registry()
    inputs = _sources("a.ARW")
    classic = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    inputs["sky_model"] = models.SkyModelInput(availability="ready")
    ai = Graph.build(FIXED, {}, registry, project_inputs=inputs).cache_keys("full")
    for step in ("ingest", "calibrate", "decode", "analyze", "scenario"):
        assert classic[step] == ai[step]
    for step in ("segment", "align", "meteors", "stack", "compose", "export"):
        assert classic[step] != ai[step]
