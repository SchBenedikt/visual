"""Local administrative CLI; no token needed for explicit local model download."""

import argparse
import json
import os
import secrets
from pathlib import Path

from visual_core.config import Settings
from visual_core.model_registry import (
    DEFAULT_MODELS,
    MODELS,
    REQUIRED_MODELS,
    download,
    ensure,
    verify,
)


def main():
    parser = argparse.ArgumentParser(prog="visual")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8080, type=int)
    fetch = commands.add_parser("download-models")
    fetch.add_argument("--model", choices=MODELS)
    check = commands.add_parser("verify-models")
    check.add_argument("--model", choices=MODELS)
    ensure_parser = commands.add_parser(
        "ensure-models", help="Download missing pinned models; verify installed models."
    )
    ensure_parser.add_argument("--model", choices=MODELS)
    for p in (fetch, check, ensure_parser):
        p.add_argument(
            "--base-only", action="store_true", help="Only the core detector and semantic model."
        )
        p.add_argument(
            "--dir", type=Path, default=Path(os.environ.get("VISUAL_MODEL_DIR", "models"))
        )
    commands.add_parser("token")
    commands.add_parser("doctor")
    for name in ("index", "job", "cancel", "stats"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--url", default="http://127.0.0.1:8080")
        if name == "index":
            cmd.add_argument("path", type=Path)
            cmd.add_argument(
                "--force-reindex",
                action="store_true",
                help="Re-upload identical originals and bypass cached results.",
            )
            cmd.add_argument(
                "--profile",
                choices=["automatic", "fast", "balanced", "accurate", "maximum"],
                default="automatic",
                help=argparse.SUPPRESS,
            )
        elif name in ("job", "cancel"):
            cmd.add_argument("id")

    commands.add_parser("integrity")
    ann = commands.add_parser("build-index")
    ann.add_argument("--tenant", required=True)
    ann.add_argument("--nlist", type=int, default=128)
    ann.add_argument("--nprobe", type=int, default=128)
    backup = commands.add_parser("backup")
    backup.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "token":
        print(secrets.token_urlsafe(48))
        return
    if args.command in ("download-models", "verify-models", "ensure-models"):
        func = {"download-models": download, "verify-models": verify, "ensure-models": ensure}[
            args.command
        ]
        for key in (
            [args.model] if args.model else REQUIRED_MODELS if args.base_only else DEFAULT_MODELS
        ):
            print(key, func(args.dir, key))
        return
    if args.command == "doctor":
        import platform
        import shutil

        report = {
            "platform": platform.platform(),
            "cpu": os.cpu_count(),
            "ffmpeg": bool(shutil.which("ffmpeg")),
            "ocr": bool(shutil.which("tesseract")),
            "models": {},
        }
        try:
            import torch

            report.update(
                torch=torch.__version__,
                cuda=torch.cuda.is_available(),
                mps=torch.backends.mps.is_available(),
            )
        except ImportError:
            report["torch"] = "not installed"
        root = Path(os.environ.get("VISUAL_MODEL_DIR", "models"))
        for key in DEFAULT_MODELS:
            try:
                verify(root, key)
                report["models"][key] = "verified"
            except (OSError, RuntimeError, ValueError, KeyError):
                report["models"][key] = (
                    "missing or invalid; run visual download-models --model " + key
                )
        print(json.dumps(report, indent=2))
        return
    if args.command in ("index", "job", "cancel", "stats"):
        from .client import index, open_client

        with open_client(args.url) as client:
            if args.command == "index":
                index(client, args.path, args.profile, force_reindex=args.force_reindex)
            else:
                from visual_core.store import valid_id

                if args.command == "stats":
                    response = client.get("/api/v1/stats")
                elif args.command == "job":
                    response = client.get("/api/v1/jobs/" + valid_id(args.id))
                else:
                    response = client.post("/api/v1/jobs/" + valid_id(args.id) + "/cancel")
                response.raise_for_status()
                print(json.dumps(response.json(), indent=2))
        return
    if args.command == "serve":
        import uvicorn

        from .http_api import create_app

        uvicorn.run(
            create_app(Settings.from_env()),
            host=args.host,
            port=args.port,
            workers=1,
            access_log=False,
        )
        return
    from visual_core.store import Store

    store = Store(Path(os.environ.get("VISUAL_DATA_DIR", "data")) / "visual.sqlite")
    if args.command == "integrity":
        result = store.integrity()
        print(result)
        raise SystemExit(0 if result == ["ok"] else 1)
    if args.command == "build-index":
        from visual_core.ann import build
        from visual_core.engine import EMBEDDING_VERSION

        settings = Settings.from_env()
        if args.tenant not in settings.tokens:
            raise SystemExit("Unknown tenant")
        print(
            json.dumps(
                build(
                    store,
                    settings.data / "ann",
                    args.tenant,
                    EMBEDDING_VERSION,
                    nlist=args.nlist,
                    nprobe=args.nprobe,
                ),
                indent=2,
            )
        )
    if args.command == "backup":
        if args.destination.exists():
            raise SystemExit("Destination already exists")
        store.backup(args.destination)
        print("Backup completed")


if __name__ == "__main__":
    main()
