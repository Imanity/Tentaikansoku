"""固定版本的本地模型资产、校验下载与有界 ONNX 推理（AI-02，ADR-0013）。"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import ssl
import threading
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import uuid4

import certifi
import numpy as np

from tentaikansoku.core.sky_model import Float32Array, sky_model_probability, sky_model_tensor
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact


class ModelUnavailableError(RuntimeError):
    """模型依赖、权重或推理不可用；可以显式改用经典分割。"""


@dataclass(frozen=True)
class ModelSpec:
    id: str
    revision: str
    sha256: str
    size: int
    url: str

    @property
    def file(self) -> str:
        return f"{self.id}/{self.sha256}.onnx"


SKY_MODEL = ModelSpec(
    id="skyseg-u2net",
    revision="3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f",
    sha256="ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39",
    size=175997079,
    url="https://huggingface.co/JianyuanWang/skyseg/resolve/"
    "3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f/skyseg.onnx",
)
_INFERENCE_LOCK = threading.Lock()


@register_artifact
class SkyModelInput(Artifact):
    """运行环境输入，内容参与分割缓存键；不持久化本机模型路径。"""

    kind: ClassVar[str] = "sky_model_input"
    model_id: str = SKY_MODEL.id
    sha256: str = SKY_MODEL.sha256
    file: str = SKY_MODEL.file
    availability: Literal["ready", "missing_weights", "missing_runtime"] = "missing_weights"


def sky_model_input(models_dir: Path | None) -> SkyModelInput:
    """只检查本地安装状态，不导入 GPU 库、不联网；安装后缓存键自动变化。"""
    asset = SkyModelInput()
    if models_dir is not None:
        path = models_dir / asset.file
        if path.is_file() and path.stat().st_size == SKY_MODEL.size:
            asset.availability = (
                "ready" if importlib.util.find_spec("onnxruntime") else "missing_runtime"
            )
        asset.bind(models_dir)
    return asset


def verify_model(path: Path, spec: ModelSpec = SKY_MODEL) -> None:
    """校验固定版本的大小与 SHA-256，损坏文件不能进入推理。"""
    if not path.is_file() or path.stat().st_size != spec.size:
        raise ModelUnavailableError("天空模型未安装或大小不符，请重新安装模型")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec.sha256:
        raise ModelUnavailableError("天空模型校验失败，请重新安装模型")


def tls_context() -> ssl.SSLContext:
    """下载用的 HTTPS 证书验证：系统信任库之外再加 certifi 的 CA 包（D9）。

    macOS 上 python.org 版 Python 不带系统 CA，只靠默认上下文会报 ``CERTIFICATE_VERIFY_FAILED``；
    两者合并后仍完整校验证书与主机名，不放宽验证。
    """
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context


def install_model(
    models_dir: Path,
    *,
    spec: ModelSpec = SKY_MODEL,
    progress: Callable[[int, int], None] = lambda _current, _total: None,
    check_cancelled: Callable[[], None] = lambda: None,
) -> Path:
    """流式下载固定权重，校验成功后原子替换；不读取或上传照片。"""
    path = models_dir / spec.file
    if path.is_file():
        try:
            verify_model(path, spec)
            return path
        except ModelUnavailableError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.part")
    try:
        check_cancelled()
        request = urllib.request.urlopen(spec.url, timeout=15, context=tls_context())
        with request as response, temporary.open("wb") as out:
            current = 0
            while chunk := response.read(1 << 20):
                check_cancelled()
                current += len(chunk)
                if current > spec.size:
                    raise ModelUnavailableError("模型下载大小超过预期")
                out.write(chunk)
                progress(current, spec.size)
        verify_model(temporary, spec)
        check_cancelled()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


class SkyPredictor:
    """单个步骤内复用会话；CUDA 失败后仅重试 CPU 模型，结果不退回其他算法。"""

    def __init__(self, runtime: Any, path: Path, device: str) -> None:
        self._runtime = runtime
        self._path = path
        self.device = device
        self.fallback_reason: str | None = None
        self._session: Any = None
        self._load()

    def _load(self) -> None:
        options = self._runtime.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        providers: list[Any] = ["CPUExecutionProvider"]
        if self.device == "cuda":
            providers.insert(
                0,
                (
                    "CUDAExecutionProvider",
                    {"gpu_mem_limit": 2 << 30, "cudnn_conv_algo_search": "HEURISTIC"},
                ),
            )
        try:
            self._session = self._runtime.InferenceSession(
                str(self._path), sess_options=options, providers=providers
            )
            if (
                self.device == "cuda"
                and "CUDAExecutionProvider" not in self._session.get_providers()
            ):
                self.fallback_reason = "CUDA 执行器不可用"
                self.device = "cpu"
        except Exception as exc:
            if self.device == "cpu":
                raise ModelUnavailableError("天空模型 CPU 会话创建失败") from exc
            self.fallback_reason = type(exc).__name__
            self.device = "cpu"
            self._session = None
            self._load()

    def predict(self, image: Float32Array) -> Float32Array:
        """对一张代理 RGB 图推理，返回 ``(320, 320)`` 天空概率。"""
        tensor = sky_model_tensor(image)
        try:
            output = self._session.run(
                [self._session.get_outputs()[0].name], {self._session.get_inputs()[0].name: tensor}
            )[0]
        except Exception as exc:
            if self.device == "cpu":
                raise ModelUnavailableError("天空模型 CPU 推理失败") from exc
            self.fallback_reason = type(exc).__name__
            self.device = "cpu"
            self._session = None
            self._load()
            return self.predict(image)
        return sky_model_probability(np.asarray(output, dtype=np.float32))

    def close(self) -> None:
        self._session = None


@contextmanager
def open_sky_predictor(
    asset: SkyModelInput, device: str, check_cancelled: Callable[[], None]
) -> Iterator[SkyPredictor]:
    """进程内最多一个模型会话，等待资源时响应取消，不给每个 CPU worker 载模型。"""
    if asset.availability != "ready":
        raise ModelUnavailableError("天空模型未就绪，请安装 AI 依赖和权重，或选择经典分割")
    while not _INFERENCE_LOCK.acquire(timeout=0.1):
        check_cancelled()
    predictor: SkyPredictor | None = None
    try:
        check_cancelled()
        path = asset.path(asset.file)
        verify_model(path)
        try:
            runtime = importlib.import_module("onnxruntime")
        except (ImportError, OSError) as exc:
            raise ModelUnavailableError(
                "ONNX 运行库加载失败，请检查 AI 依赖或选择经典分割"
            ) from exc
        preload_failure = None
        if device == "cuda" and hasattr(runtime, "preload_dlls"):
            try:
                runtime.preload_dlls()
            except (ImportError, OSError) as exc:
                preload_failure = type(exc).__name__
                device = "cpu"
        predictor = SkyPredictor(runtime, path, device)
        if preload_failure:
            predictor.fallback_reason = preload_failure
        check_cancelled()
        yield predictor
    finally:
        if predictor is not None:
            predictor.close()
        _INFERENCE_LOCK.release()
