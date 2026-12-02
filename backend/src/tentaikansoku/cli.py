"""命令行入口：``tks serve`` / ``tks export-openapi``。"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from tentaikansoku.config import HOST
from tentaikansoku.logs import ensure_safe_stdio


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    if args.port is not None:
        os.environ["TKS_PORT"] = str(args.port)
    from tentaikansoku.config import Settings

    settings = Settings()
    uvicorn.run(
        "tentaikansoku.api.app:create_app",
        factory=True,
        host=HOST,
        port=settings.port,
        reload=args.reload,
        reload_dirs=[str(Path(__file__).parent)] if args.reload else None,
        log_level="info",
    )


def _export_openapi(args: argparse.Namespace) -> None:
    from tentaikansoku.api.app import create_app
    from tentaikansoku.config import Settings

    app = create_app(Settings(token="export"), use_processes=False)
    output: Path = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",  # 与 .gitattributes 一致，Windows 上也写 LF
    )
    print(f"OpenAPI 已写入 {output}")


def _install_model(args: argparse.Namespace) -> None:
    from tentaikansoku.config import Settings
    from tentaikansoku.pipeline.models import SKY_MODEL, install_model

    last_percent = -10

    def progress(current: int, total: int) -> None:
        nonlocal last_percent
        percent = current * 100 // total
        if percent >= last_percent + 10 or current == total:
            print(f"下载天空分割模型：{percent}%", flush=True)
            last_percent = percent

    install_model(Settings().data_dir / "models", progress=progress)
    print(f"天空分割模型已安装并通过 SHA-256 校验：{SKY_MODEL.id}")


def main(argv: Sequence[str] | None = None) -> None:
    ensure_safe_stdio()
    parser = argparse.ArgumentParser(prog="tks", description="Tentaikansoku 处理引擎")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="启动本地 API 服务")
    serve.add_argument("--reload", action="store_true", help="代码变更时自动重启（开发用）")
    serve.add_argument("--port", type=int, default=None, help="端口（默认 8765 或 TKS_PORT）")
    serve.set_defaults(func=_serve)

    export = sub.add_parser("export-openapi", help="导出 OpenAPI JSON（供前端生成类型）")
    export.add_argument("output", type=Path)
    export.set_defaults(func=_export_openapi)

    models = sub.add_parser("models", help="管理本地模型（不上传照片）")
    model_commands = models.add_subparsers(dest="model_command", required=True)
    install = model_commands.add_parser("install", help="下载并校验固定版本的模型")
    install.add_argument("model", choices=["skyseg-u2net"])
    install.set_defaults(func=_install_model)

    args = parser.parse_args(argv)
    args.func(args)
