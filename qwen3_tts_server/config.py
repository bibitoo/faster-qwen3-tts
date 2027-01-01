"""Runtime settings for the Qwen3-TTS service.

All values can be supplied by environment variables so the service can also be
started from a process manager without CLI flags. CLI flags override env vars.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VOICE_DIR = ROOT_DIR / "voice_samples"
DEFAULT_QWEN_SRC = ROOT_DIR / "repos" / "Qwen3-TTS"
DEFAULT_FASTER_SRC = ROOT_DIR / "repos" / "faster-qwen3-tts"


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value is not None and value.strip() else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _env_csv(name: str, default: List[str]) -> List[str]:
    raw = os.environ.get(name)
    if raw is None:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class Settings:
    """Service configuration (resolved from env defaults, then CLI overrides)."""

    model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    # auto | base | custom_voice | voice_design
    model_type: str = "auto"
    device: str = ""
    dtype: str = "auto"
    attn_implementation: str = "auto"
    # auto | torch | ggml (faster-qwen3-tts backend)
    backend: str = "auto"

    host: str = "0.0.0.0"
    port: int = 9880
    log_level: str = "info"

    # Folder holding reference wavs (Base mode). Kept at the project root so
    # voices survive restarts and can be backed up easily.
    voice_dir: str = str(DEFAULT_VOICE_DIR)
    # Base mode: existing reference voice ids that are protected from deletion.
    builtin_voices: List[str] = field(default_factory=list)

    # Streaming granularity: sentences longer than this are cut at commas or
    # hard-wrapped, which directly controls first-chunk latency.
    split_max_len: int = 80
    preload_voices: bool = False
    # Warm up the backend (capture CUDA graphs) before serving traffic.
    warmup: bool = False

    max_upload_bytes: int = 50 * 1024 * 1024
    max_api_text_length: int = 300

    qwen_src: str = str(DEFAULT_QWEN_SRC)
    faster_src: str = str(DEFAULT_FASTER_SRC)

    @classmethod
    def from_env(cls) -> "Settings":
        upload_mb = _env_int("QWEN_TTS_MAX_UPLOAD_MB", 50)
        return cls(
            model=_env_str("QWEN_TTS_MODEL", cls.model),
            model_type=_env_str("QWEN_TTS_MODEL_TYPE", cls.model_type).lower(),
            device=_env_str("QWEN_TTS_DEVICE", cls.device),
            dtype=_env_str("QWEN_TTS_DTYPE", cls.dtype).lower(),
            attn_implementation=_env_str("QWEN_TTS_ATTN", cls.attn_implementation).lower(),
            backend=_env_str("QWEN_TTS_BACKEND", cls.backend).lower(),
            host=_env_str("QWEN_TTS_HOST", cls.host),
            port=_env_int("QWEN_TTS_PORT", cls.port),
            log_level=_env_str("QWEN_TTS_LOG_LEVEL", cls.log_level).lower(),
            voice_dir=_env_str("QWEN_TTS_VOICE_DIR", cls.voice_dir),
            builtin_voices=_env_csv("QWEN_TTS_BUILTIN_VOICES", []),
            split_max_len=max(8, _env_int("QWEN_TTS_SPLIT_MAX_LEN", cls.split_max_len)),
            preload_voices=_env_bool("QWEN_TTS_PRELOAD_VOICES", cls.preload_voices),
            warmup=_env_bool("QWEN_TTS_WARMUP", cls.warmup),
            max_upload_bytes=max(1, upload_mb) * 1024 * 1024,
            max_api_text_length=max(1, _env_int("QWEN_TTS_MAX_API_TEXT_LENGTH", cls.max_api_text_length)),
            qwen_src=_env_str("QWEN_TTS_SRC", cls.qwen_src),
            faster_src=_env_str("QWEN_TTS_FASTER_SRC", cls.faster_src),
        )
