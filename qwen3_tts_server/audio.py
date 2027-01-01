"""Audio helpers: sentence splitting, PCM/WAV packing and speed adjustment."""

from __future__ import annotations

import io
import re
import wave
from typing import Iterator, List

import numpy as np

# Same sentence boundaries as the GPT-SoVITS reference server. English full
# stops are intentionally not boundaries (decimals / abbreviations); long
# Latin text is still bounded by ``max_len`` below.
_SENT_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?|\n")


def split_sentences(text: str, max_len: int = 80) -> List[str]:
    """Split text into synthesis chunks (GPT-SoVITS ``split_sentences`` logic).

    Sentences are packed up to ``max_len`` characters for natural prosody;
    longer sentences are cut at the last comma within the window, or
    hard-wrapped when no comma exists. Each returned chunk yields audio as
    soon as it is synthesized, which is what makes HTTP streaming work.
    """
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_RE.findall(text)]
    parts = [p for p in parts if p]
    out: List[str] = []
    buf = ""
    for part in parts:
        if len(buf) + len(part) <= max_len:
            buf += part
            continue
        if buf:
            out.append(buf)
            buf = ""
        while len(part) > max_len:
            cut = max(part.rfind("，", 0, max_len), part.rfind(",", 0, max_len))
            if cut <= 0:
                cut = max_len - 1
            out.append(part[: cut + 1])
            part = part[cut + 1 :]
        buf = part
    if buf:
        out.append(buf)
    return out or [text]


def to_float32(audio) -> np.ndarray:
    """Convert model output (float or int PCM) to mono float32 in [-1, 1]."""
    x = np.asarray(audio)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    x = x.reshape(-1)
    if x.size == 0:
        return np.zeros(0, dtype=np.float32)
    if np.issubdtype(x.dtype, np.floating):
        y = np.nan_to_num(x.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(y, -1.0, 1.0)
    if np.issubdtype(x.dtype, np.integer):
        if x.dtype == np.int16:
            return (x.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
        info = np.iinfo(x.dtype)
        scale = float(max(abs(info.min), info.max))
        return (x.astype(np.float32) / scale).clip(-1.0, 1.0)
    raise TypeError(f"unsupported audio dtype: {x.dtype}")


def to_pcm16(audio) -> np.ndarray:
    """Convert waveform to mono signed 16-bit little-endian samples."""
    x = np.asarray(audio)
    if x.size == 0:
        return np.zeros(0, dtype=np.int16)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    x = x.reshape(-1)
    if x.dtype == np.int16:
        return np.ascontiguousarray(x)
    if np.issubdtype(x.dtype, np.floating):
        y = np.nan_to_num(x.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        return np.rint(np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        if info.min < 0:
            # Signed integers wider than 16 bit -> scale down.
            y = x.astype(np.float64) / float(max(abs(info.min), info.max))
        else:
            midpoint = (info.max + 1) / 2.0
            y = (x.astype(np.float64) - midpoint) / midpoint
        return np.rint(np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
    raise TypeError(f"unsupported audio dtype: {x.dtype}")


def pcm16_to_wav_bytes(pcm16, sample_rate: int) -> bytes:
    """Wrap mono s16le PCM into a standard RIFF/WAVE container."""
    pcm = np.ascontiguousarray(pcm16, dtype="<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _wsola(x: np.ndarray, speed: float, sample_rate: int) -> np.ndarray:
    """Pitch-preserving time stretch (WSOLA) implemented with NumPy only.

    ``speed > 1`` shortens audio (faster speech), ``speed < 1`` lengthens it.
    This is the fallback used when librosa is unavailable; the output length is
    exactly ``round(len(x) / speed)``.
    """
    n = int(x.size)
    target_len = max(1, int(round(n / speed)))
    frame = 1024 if sample_rate <= 24000 else 2048
    if n < frame * 2:
        # Too short for windowed overlap-add: interpolate (pitch shift is
        # negligible for tiny fragments and only affects extreme speed values).
        if n == 1:
            return np.repeat(x, target_len).astype(np.float32)
        src = np.linspace(0.0, n - 1.0, target_len)
        return np.interp(src, np.arange(n), x).astype(np.float32)

    hs = frame // 2
    ha = hs * speed
    delta = max(1, min(int(0.008 * sample_rate), hs // 2))
    forward = max(0, int(round(max(0.0, hs - ha))))
    window = np.hanning(frame).astype(np.float32)
    # Extra padding lets the final frame and correlation window read past EOF.
    xp = np.concatenate([x, np.zeros(frame + delta + hs, dtype=np.float32)])
    out = np.zeros(target_len + frame, dtype=np.float32)
    weight = np.zeros(target_len + frame, dtype=np.float32)

    prev = 0
    k = 0
    while k * hs < target_len:
        ideal = int(round(k * ha))
        if ideal >= n:
            break
        if k == 0:
            start = 0
        else:
            natural = prev + hs
            ref = xp[natural : natural + hs]
            ref_norm = float(np.linalg.norm(ref))
            lo = max(0, ideal - delta)
            hi = min(n - 1, ideal + delta + forward)
            if hi < lo:
                hi = lo
            region = xp[lo : hi + hs + hs]
            windows = np.lib.stride_tricks.sliding_window_view(region, hs)[: hi - lo + 1]
            cand_norms = np.linalg.norm(windows, axis=1)
            if ref_norm > 1e-6:
                scores = (windows @ ref) / np.maximum(cand_norms * ref_norm, 1e-9)
                start = int(lo + int(np.argmax(scores)))
            else:
                start = ideal
        pos = k * hs
        out[pos : pos + frame] += xp[start : start + frame] * window
        weight[pos : pos + frame] += window
        prev = start
        k += 1

    y = out / np.maximum(weight, 1e-6)
    if y.size < target_len:
        y = np.pad(y, (0, target_len - y.size))
    return y[:target_len].astype(np.float32)


def apply_speed(audio, speed: float, sample_rate: int) -> np.ndarray:
    """Adjust speech rate without changing pitch.

    Returns float32 audio. A speed of 1.0 returns the input unchanged (as
    float32), so normal synthesis has zero extra processing cost. The factor is
    clamped to [0.5, 2.0] to avoid extreme artifacts.
    """
    x = to_float32(audio)
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        return x
    if not np.isfinite(speed) or speed <= 0:
        return x
    if abs(speed - 1.0) < 1e-3 or x.size == 0:
        return x
    speed = float(min(2.0, max(0.5, speed)))
    if abs(speed - 1.0) < 1e-3:
        return x
    if sample_rate <= 0:
        return x

    # librosa ships with qwen-tts; prefer its higher quality phase vocoder when
    # available. Fall back to the pure-NumPy WSOLA implementation otherwise.
    try:
        import librosa  # type: ignore

        if x.size >= 2048:
            y = librosa.effects.time_stretch(x, rate=speed)
            if isinstance(y, tuple):
                y = y[0]
            y = np.asarray(y, dtype=np.float32).reshape(-1)
            if y.size:
                return y
    except Exception:
        pass
    return _wsola(x, speed, int(sample_rate))


def iter_sentence_chunks(text: str, max_len: int = 80) -> Iterator[str]:
    for chunk in split_sentences(text, max_len=max_len):
        yield chunk
