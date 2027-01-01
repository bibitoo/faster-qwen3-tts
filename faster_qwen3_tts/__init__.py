"""
faster-qwen3-tts: Real-time Qwen3-TTS inference with CUDA graphs or GGML
"""
__version__ = "0.5.4"
__all__ = ["FasterQwen3TTS", "GGMLQwen3TTS"]


# Lazy exports: importing ``faster_qwen3_tts`` (e.g. the ``server`` subpackage
# or tests) must not pull in torch at import time; the backends are loaded on
# first attribute access.
def __getattr__(name: str):
    if name == "FasterQwen3TTS":
        from .model import FasterQwen3TTS

        return FasterQwen3TTS
    if name == "GGMLQwen3TTS":
        from .ggml_backend import GGMLQwen3TTS

        return GGMLQwen3TTS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
