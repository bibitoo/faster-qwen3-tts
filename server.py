#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-TTS local TTS service (API + web voice console).

Powered by `faster-qwen3-tts` (torch/CUDA-graph or ggml backend), with
chunk-level native streaming. Interface-compatible with
``repos/GPT-SoVITS/server.py``:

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
    QWEN_TTS_MODEL=repos/models/Qwen3-TTS-12Hz-1.7B-Base QWEN_TTS_DEVICE=cuda:0 python server.py
"""

import sys

from qwen3_tts_server.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
