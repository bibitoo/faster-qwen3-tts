import io
import wave

import numpy as np
import pytest

from faster_qwen3_tts.server.audio import (
    _wsola,
    apply_speed,
    pcm16_to_wav_bytes,
    split_sentences,
    to_float32,
    to_pcm16,
)


def test_split_sentences_empty():
    assert split_sentences("") == []
    assert split_sentences("   \n ") == []


def test_split_sentences_merges_short_sentences_like_reference():
    # GPT-SoVITS packs consecutive short sentences into one chunk up to max_len.
    assert split_sentences("你好。今天天气不错！", max_len=80) == ["你好。今天天气不错！"]
    assert split_sentences("第一句。第二句！第三句？", max_len=5) == ["第一句。", "第二句！", "第三句？"]


def test_split_sentences_newlines_and_semicolons():
    assert split_sentences("第一行\n第二行", max_len=3) == ["第一行", "第二行"]
    assert split_sentences("甲；乙", max_len=2) == ["甲；", "乙"]


def test_split_sentences_cuts_long_text_at_comma_window():
    text = "一二三四五六，七八九十"
    assert split_sentences(text, max_len=8) == ["一二三四五六，", "七八九十"]
    # comma lies outside the window -> hard cut, remainder keeps the comma
    assert split_sentences(text, max_len=6) == ["一二三四五六", "，七八九十"]


def test_split_sentences_hard_wraps_text_without_punctuation():
    assert split_sentences("a" * 25, max_len=10) == ["a" * 10, "a" * 10, "a" * 5]


def test_split_sentences_keeps_all_text():
    text = "这是第一句。这里是第二句，稍微长一点点；还有第三句！\n最后一行?"
    chunks = split_sentences(text, max_len=12)
    assert all(len(c) <= 12 for c in chunks)
    assert "".join(chunks).replace("\n", "") == text.replace("\n", "")


def test_to_pcm16_float_clipping_and_nan():
    x = np.array([0.0, 1.0, -1.0, 0.5, -0.5, np.nan, np.inf, -np.inf], dtype=np.float32)
    pcm = to_pcm16(x)
    assert pcm.dtype == np.int16
    assert pcm.tolist() == [0, 32767, -32767, 16384, -16384, 0, 32767, -32767]


def test_to_pcm16_accepts_int16_and_stereo():
    i16 = np.array([100, -100, 32767], dtype=np.int16)
    assert to_pcm16(i16).tolist() == [100, -100, 32767]
    stereo = np.array([[0.5, 0.5], [-0.5, -0.5]], dtype=np.float32)
    assert to_pcm16(stereo).tolist() == [16384, -16384]
    assert to_pcm16([]).dtype == np.int16


def test_to_float32_handles_dtypes_and_empty():
    assert to_float32(np.array([0, 32767, -32768], dtype=np.int16)).tolist() == pytest.approx(
        [0.0, 32767 / 32768, -1.0]
    )
    assert to_float32(np.array([], dtype=np.float32)).size == 0
    assert to_float32(np.array([[1.0, 0.0]], dtype=np.float32)).tolist() == pytest.approx([0.5])


def test_pcm16_to_wav_bytes_header_and_payload():
    pcm = to_pcm16(np.array([0.0, 0.25, -0.25], dtype=np.float32))
    data = pcm16_to_wav_bytes(pcm, 24000)
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    with wave.open(io.BytesIO(data), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 24000
        assert w.getnframes() == 3
        raw = w.readframes(3)
    assert np.frombuffer(raw, dtype="<i2").tolist() == pcm.tolist()


@pytest.mark.parametrize("speed", [1.0, 1.0005, 0.0, -1.0, float("nan"), "bad"])
def test_speed_neutral_values_return_original_audio(speed):
    x = np.linspace(-0.4, 0.4, 500, dtype=np.float32)
    y = apply_speed(x, speed, 24000)
    assert np.array_equal(y, x)


@pytest.mark.parametrize("speed", [0.5, 0.75, 1.25, 1.5, 2.0])
def test_apply_speed_changes_duration_and_preserves_signal(speed):
    sr = 24000
    t = np.arange(sr * 2, dtype=np.float64) / sr  # 2 seconds
    x = (0.35 * np.sin(2 * np.pi * 220.0 * t) + 0.1 * np.sin(2 * np.pi * 660.0 * t)).astype(np.float32)
    y = apply_speed(x, speed, sr)
    expected = len(x) / speed
    assert abs(len(y) - expected) <= max(64, expected * 0.01), (speed, len(y), expected)
    assert np.isfinite(y).all()
    assert float(np.max(np.abs(y))) <= 1.0
    assert float(np.sqrt(np.mean(y * y))) > 0.15  # not silent
    # pitch-preserving: dominant frequency stays near 220 Hz, not 220*speed
    spectrum = np.abs(np.fft.rfft(y[: min(len(y), sr)] * np.hanning(min(len(y), sr))))
    freqs = np.fft.rfftfreq(min(len(y), sr), 1.0 / sr)
    dominant = float(freqs[int(np.argmax(spectrum))])
    assert abs(dominant - 220.0) < 15.0, (speed, dominant)


def test_apply_speed_extreme_values_are_clamped():
    sr = 16000
    x = np.sin(2 * np.pi * 200 * np.arange(sr // 2) / sr).astype(np.float32)
    y_fast = apply_speed(x, 10.0, sr)
    y_fast_clamped = apply_speed(x, 2.0, sr)
    assert len(y_fast) == len(y_fast_clamped)
    y_slow = apply_speed(x, 0.1, sr)
    y_slow_clamped = apply_speed(x, 0.5, sr)
    assert len(y_slow) == len(y_slow_clamped)


def test_wsola_exact_output_length_and_short_input_fallback():
    sr = 24000
    x = np.sin(2 * np.pi * 300 * np.arange(sr) / sr).astype(np.float32)
    y = _wsola(x, 1.5, sr)
    assert len(y) == int(round(len(x) / 1.5))
    short = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    stretched = apply_speed(short, 2.0, sr)
    assert len(stretched) == int(round(len(short) / 2.0))
    assert np.isfinite(stretched).all()
