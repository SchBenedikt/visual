"""Runtime configuration. All credentials are local and mandatory."""

import json
import os
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data: Path = Path("data")
    models: Path = Path("models")
    tokens: dict[str, str] = field(default_factory=dict)  # tenant -> token
    device: str = "auto"
    threads: int = 4
    max_upload: int = 64 * 1024**2
    max_pixels: int = 50_000_000
    max_queue: int = 128
    max_batch: int = 16
    max_frames: int = 12
    video_seconds: int = 3600
    ocr_languages: str = "eng+deu"
    poll: float = 0.2
    max_attempts: int = 3
    admin_token: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if not self.tokens or len(set(self.tokens.values())) != len(self.tokens):
            raise ValueError("Configure distinct VISUAL_TOKENS_JSON tenant credentials")
        if any(
            not isinstance(k, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", k)
            or not isinstance(v, str)
            or len(v) < 32
            for k, v in self.tokens.items()
        ):
            raise ValueError(
                "Each tenant needs a valid identifier and token of at least 32 characters"
            )
        if self.admin_token is not None and (
            not isinstance(self.admin_token, str)
            or len(self.admin_token) < 32
            or self.admin_token in self.tokens.values()
        ):
            raise ValueError("Configure a separate administrator token of at least 32 characters")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("Unsupported device")
        if (
            min(
                self.threads,
                self.max_upload,
                self.max_pixels,
                self.max_queue,
                self.max_batch,
                self.max_frames,
                self.video_seconds,
                self.max_attempts,
            )
            <= 0
            or self.poll <= 0
        ):
            raise ValueError("Resource limits must be positive")
        if self.max_batch > self.max_queue or self.max_batch > 64 or self.max_frames > 64:
            raise ValueError("Batch and frame limits exceed safety bounds")

    @classmethod
    def from_env(cls):
        def number(name, default):
            return int(os.environ.get("VISUAL_" + name, default))

        return cls(
            data=Path(os.environ.get("VISUAL_DATA_DIR", "data")),
            models=Path(os.environ.get("VISUAL_MODEL_DIR", "models")),
            tokens=json.loads(os.environ.get("VISUAL_TOKENS_JSON", "{}")),
            device=os.environ.get("VISUAL_DEVICE", "auto"),
            threads=number("THREADS", 4),
            max_upload=number("MAX_UPLOAD_BYTES", 64 * 1024**2),
            max_pixels=number("MAX_PIXELS", 50_000_000),
            max_queue=number("MAX_QUEUE", 128),
            max_batch=number("MAX_BATCH", 16),
            max_frames=number("MAX_FRAMES", 12),
            video_seconds=number("MAX_VIDEO_SECONDS", 3600),
            ocr_languages=os.environ.get("VISUAL_OCR_LANGUAGES", "eng+deu"),
            admin_token=os.environ.get("VISUAL_ADMIN_TOKEN") or None,
        )

    def tenant(self, token: str):
        result = None
        for tenant, expected in self.tokens.items():
            if secrets.compare_digest(expected.encode(), token.encode()):
                result = tenant
        return result

    def model_admin(self, token: str):
        return bool(self.admin_token) and secrets.compare_digest(
            self.admin_token.encode(), token.encode()
        )
