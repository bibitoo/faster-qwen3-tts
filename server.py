#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""faster-qwen3-tts HTTP service: voice management + streaming TTS.

GPT-SoVITS ``server.py``-compatible interface, powered by the
``faster_qwen3_tts`` inference backends (torch/CUDA-graph or ggml/qwentts.cpp)
with chunk-level native streaming.

  GET  /                web console (voice preview / add / delete / TTS)
  GET  /ui              same as /
  GET  /health          engine status, model, sample rate
  GET  /voices          voice list
  POST /tts             (form) tts_text, voice, stream=1|0, speed, lang, instruct
  POST /synthesize      (JSON, OpenTalking contract) -> streaming PCM
  POST /voice/add       (form) name, prompt_text, prompt_wav, prompt_lang, model
  POST /voice/delete    (form) name
  GET  /api/health  GET /api/voices  POST /api/tts  (JSON helpers for agents)

Usage:
    python server.py --port 9880 --model Qwen/Qwen3-TTS-12Hz-1.7B-Base
    python server.py --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --model-type custom_voice
    python server.py --backend ggml --model Qwen/Qwen3-TTS-12Hz-1.7B-Base   # no CUDA graphs
    QWEN_TTS_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-Base QWEN_TTS_DEVICE=cuda:0 python server.py
"""

import sys
from pathlib import Path

# Allow running from a checkout without ``pip install -e .``: put the repo root
# on sys.path so ``faster_qwen3_tts`` (and its server subpackage) resolve.
_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from faster_qwen3_tts.server.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
