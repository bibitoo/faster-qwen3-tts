"""Shared test helpers: deterministic fake Qwen engine and WAV generators."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from faster_qwen3_tts.server.audio import pcm16_to_wav_bytes, to_float32, to_pcm16
from faster_qwen3_tts.server.engine import BaseTTSEngine, InvalidReferenceError, preset_voice_records
from faster_qwen3_tts.server.voices import Fingerprint, VoiceRecord, file_fingerprint


@dataclass
class SynthCall:
    text: str
    voice: Optional[str]
    language: str
    instruct: Optional[str]


class FakeTTSEngine(BaseTTSEngine):
    """In-process engine with real validation of uploaded WAVs and deterministic audio."""

    def __init__(
        self,
        model_type: str = "base",
        model_name: str = "fake/qwen3-tts",
        sample_rate: int = 24000,
        speakers: Optional[List[str]] = None,
        supports_instruct: bool = True,
        chunks_per_segment: int = 1,
        fail_text: Optional[str] = None,
        fail_synth: Optional[Exception] = None,
        fail_prompt: Optional[Exception] = None,
        seconds_per_char: float = 0.01,
        min_seconds: float = 0.15,
    ) -> None:
        self.model_name = model_name
        self.model_type = model_type
        self.sample_rate = sample_rate
        self.can_clone = model_type == "base"
        self.supports_instruct = bool(supports_instruct) and model_type == "custom_voice"
        self.preset_voices = preset_voice_records(speakers) if model_type == "custom_voice" else []
        self.chunks_per_segment = max(1, int(chunks_per_segment))
        self.fail_text = fail_text
        self.fail_synth = fail_synth
        self.fail_prompt = fail_prompt
        self.seconds_per_char = seconds_per_char
        self.min_seconds = min_seconds

        self.calls: List[SynthCall] = []
        self.prompt_calls: List[Dict[str, Any]] = []
        self.prompt_cache: Dict[str, Tuple[Fingerprint, Any]] = {}
        self.invalidated: List[str] = []
        self.closed = False

    def capabilities(self) -> Dict[str, Any]:
        caps = super().capabilities()
        caps["streaming"] = "sentence"
        return caps

    # ---- prompts
    def build_clone_prompt(self, audio_path: str, prompt_text: str, x_vector_only: bool) -> Any:
        if self.fail_prompt is not None:
            raise self.fail_prompt
        path = Path(audio_path)
        if not path.is_file():
            raise InvalidReferenceError(f"参考音频不存在: {path}")
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception as exc:
            raise InvalidReferenceError(f"无法解码参考音频: {exc}") from exc
        if np.asarray(data).size == 0 or sr <= 0:
            raise InvalidReferenceError("参考音频为空")
        text = (prompt_text or "").strip()
        xvec = bool(x_vector_only) or not text
        if not xvec and not text:
            raise InvalidReferenceError("ICL 模式需要参考文本")
        self.prompt_calls.append(
            {"path": str(path), "prompt_text": text, "x_vector_only": xvec}
        )
        return {"text": text, "x_vector_only": xvec, "samples": int(np.asarray(data).size), "sr": int(sr)}

    def store_prompt(self, voice_id: str, fingerprint: Fingerprint, prompt: Any) -> None:
        self.prompt_cache[voice_id] = (fingerprint, prompt)

    def invalidate_voice(self, voice_id: str) -> None:
        self.invalidated.append(voice_id)
        self.prompt_cache.pop(voice_id, None)

    # ---- synthesis
    def _segment(self, sr: int, seconds: float, seed: int) -> np.ndarray:
        n = max(1, int(round(sr * seconds)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        freq = 180.0 + (seed % 7) * 35.0
        # amplitude-modulated sine keeps RMS well above zero and gives WSOLA
        # enough periodic structure to align frames.
        return (0.35 * np.sin(2 * np.pi * freq * t) * (0.85 + 0.15 * np.sin(2 * np.pi * 3.0 * t))).astype(
            np.float32
        )

    def synthesize(
        self,
        text: str,
        voice: Optional[VoiceRecord],
        language: str = "Auto",
        instruct: Optional[str] = None,
    ):
        self.calls.append(SynthCall(text=text, voice=voice.id if voice else None, language=language, instruct=instruct))
        if self.fail_synth is not None:
            raise self.fail_synth
        if self.fail_text and self.fail_text in text:
            raise RuntimeError(f"fake synthesis failure for {text!r}")
        if self.model_type == "base":
            if voice is None or not voice.file_path:
                raise InvalidReferenceError("Base 模式需要音色")
            if not Path(voice.file_path).is_file():
                raise InvalidReferenceError(f"参考音频已不存在: {voice.file_path}")
            fp = voice.fingerprint or file_fingerprint(voice.file_path)
            cached = self.prompt_cache.get(voice.id)
            if cached is None or cached[0] != fp:
                prompt = self.build_clone_prompt(voice.file_path, voice.prompt_text, voice.x_vector_only)
                self.prompt_cache[voice.id] = (fp, prompt)
        elif self.model_type == "voice_design":
            if not (instruct or "").strip():
                raise InvalidReferenceError("VoiceDesign 需要 instruct")
        elif self.model_type == "custom_voice":
            if voice is None:
                raise InvalidReferenceError("CustomVoice 需要音色")

        seed = sum(ord(c) for c in (voice.id if voice else "design")) + sum(ord(c) for c in text)
        seconds = max(self.min_seconds, self.seconds_per_char * max(1, len(text)))
        full = self._segment(int(self.sample_rate), seconds, seed)
        parts = np.array_split(full, self.chunks_per_segment)
        for part in parts:
            if part.size:
                yield int(self.sample_rate), part.astype(np.float32)

    def close(self) -> None:
        self.closed = True


def make_wav_bytes(seconds: float = 0.25, sr: int = 24000, freq: float = 440.0, channels: int = 1) -> bytes:
    n = max(1, int(round(seconds * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    tone = (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if channels > 1:
        tone = np.stack([tone] * channels, axis=-1)
    return pcm16_to_wav_bytes(to_pcm16(tone), sr)


def write_wav(path: Path, seconds: float = 0.25, sr: int = 24000, freq: float = 440.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), to_float32(make_wav_array(seconds, sr, freq)), sr)
    return path


def make_wav_array(seconds: float = 0.25, sr: int = 24000, freq: float = 440.0) -> np.ndarray:
    n = max(1, int(round(seconds * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
