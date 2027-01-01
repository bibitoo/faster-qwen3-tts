import base64
import http.client
import io
import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import uvicorn
from fastapi.testclient import TestClient

from faster_qwen3_tts.server.app import create_app, preload_voice_prompts
from faster_qwen3_tts.server.config import Settings
from faster_qwen3_tts.server.engine import InvalidReferenceError
from faster_qwen3_tts.server.voices import VoiceStore
from tests.fakes import FakeTTSEngine, SynthCall, make_wav_bytes


def build_app(tmp_path, engine=None, **overrides):
    engine = engine if engine is not None else FakeTTSEngine()
    params = dict(voice_dir=str(tmp_path / "voices"), split_max_len=8, preload_voices=False)
    params.update(overrides)
    app = create_app(Settings(**params), engine)
    return app, engine


@pytest.fixture
def base_app(tmp_path):
    app, engine = build_app(tmp_path)
    with TestClient(app) as client:
        yield client, engine, app


def upload_voice(client, name="alice", prompt_text="你好。", wav_bytes=None, **extra):
    data = {"name": name, "prompt_text": prompt_text, **extra}
    files = {"prompt_wav": ("ref.wav", wav_bytes if wav_bytes is not None else make_wav_bytes(0.1), "audio/wav")}
    return client.post("/voice/add", data=data, files=files)


class BlockingSecondEngine(FakeTTSEngine):
    """Blocks while synthesizing any segment containing 第二 (for live streaming test)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.release_second = threading.Event()
        self.second_entered = threading.Event()

    def synthesize(self, text, voice, language="Auto", instruct=None):
        if "第二" in text:
            self.second_entered.set()
            if not self.release_second.wait(15):
                raise RuntimeError("test never released the second segment")
        yield from super().synthesize(text, voice, language, instruct)


class EmptyTTSEngine(FakeTTSEngine):
    def synthesize(self, text, voice, language="Auto", instruct=None):
        self.calls.append(SynthCall(text=text, voice=voice.id if voice else None, language=language, instruct=instruct))
        if False:  # pragma: no cover - makes this function a generator
            yield 24000, np.zeros(1, dtype=np.float32)


# --------------------------------------------------------------------- health/voices
def test_health_voices_and_capabilities(base_app):
    client, engine, app = base_app
    health = client.get("/health").json()
    assert health["ok"] is True
    assert health["model"] == "fake/qwen3-tts"
    assert health["models"] == ["fake/qwen3-tts"]
    assert health["sampleRate"] == 24000
    assert health["modelType"] == "base"
    assert health["capabilities"]["voiceClone"] is True
    assert health["capabilities"]["instruct"] is False
    assert health["capabilities"]["streaming"] == "sentence"

    api_health = client.get("/api/health").json()
    assert api_health["ok"] is True
    assert api_health["service"] == "qwen3-tts"
    assert api_health["models"] == ["fake/qwen3-tts"]
    assert api_health["defaultModel"] == "fake/qwen3-tts"
    assert api_health["modelType"] == "base"

    for path in ("/voices", "/api/voices"):
        payload = client.get(path).json()
        assert payload["model"] == "fake/qwen3-tts"
        assert payload["models"] == ["fake/qwen3-tts"]
        assert payload["defaultModel"] == "fake/qwen3-tts"
        assert payload["sampleRate"] == 24000
        assert payload["voices"] == []
        assert payload["modelType"] == "base"
        assert payload["capabilities"]["voiceClone"] is True


# ------------------------------------------------------------------ voice lifecycle
def test_voice_add_list_tts_delete_flow(base_app):
    client, engine, app = base_app
    vdir = app.state.voice_store.voice_dir

    r = upload_voice(client, "测试/音色", "你好，这是参考文本。", prompt_lang="")
    expected_wav = make_wav_bytes(0.1)
    r = upload_voice(client, "测试/音色", "你好，这是参考文本。", wav_bytes=expected_wav, prompt_lang="")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "id": "测试音色", "model": "fake/qwen3-tts", "prompt_lang": "zh"}
    assert engine.prompt_calls[-1]["prompt_text"] == "你好，这是参考文本。"
    assert engine.prompt_calls[-1]["x_vector_only"] is False
    assert Path(engine.prompt_calls[-1]["path"]).parent.name == ".pending"
    assert (vdir / "测试音色.wav").read_bytes() == expected_wav
    assert (vdir / "测试音色.txt").read_text(encoding="utf-8") == "你好，这是参考文本。"
    meta = json.loads((vdir / "测试音色.json").read_text(encoding="utf-8"))
    assert meta["prompt_lang"] == "zh" and meta["x_vector_only"] is False
    assert "测试音色" in engine.prompt_cache
    assert list((vdir / ".pending").iterdir()) == []

    # Empty transcript -> embedding-only clone, auto prompt_lang zh
    r = upload_voice(client, "bob", "")
    assert r.status_code == 200
    assert r.json()["prompt_lang"] == "zh"
    assert engine.prompt_calls[-1]["prompt_text"] == ""
    assert engine.prompt_calls[-1]["x_vector_only"] is True
    assert json.loads((vdir / "bob.json").read_text(encoding="utf-8"))["x_vector_only"] is True

    voices = client.get("/voices").json()["voices"]
    assert voices == [
        {"id": "bob", "type": "user", "deletable": True},
        {"id": "测试音色", "type": "user", "deletable": True},
    ]

    # /tts non-streaming with an explicit voice
    r = client.post(
        "/tts",
        data={"tts_text": "你好。", "voice": "测试音色", "stream": "0", "speed": "1.0"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/octet-stream")
    assert r.headers["x-sample-rate"] == "24000"
    assert r.headers["x-model"] == "fake/qwen3-tts"
    assert len(r.content) == int(0.15 * 24000) * 2  # min_seconds=0.15
    last = engine.calls[-1]
    assert (last.text, last.voice, last.language) == ("你好。", "测试音色", "Chinese")

    # unknown / empty voice falls back to the first listed voice ("bob")
    for requested in ("missing-voice", ""):
        r = client.post("/tts", data={"tts_text": "你好。", "voice": requested, "stream": "0"})
        assert r.status_code == 200
        assert engine.calls[-1].voice == "bob"

    # delete bob
    r = client.post("/voice/delete", data={"name": "bob"})
    assert r.status_code == 200 and r.json() == {"ok": True, "model": "fake/qwen3-tts"}
    assert "bob" in engine.invalidated and "bob" not in engine.prompt_cache
    assert not (vdir / "bob.wav").exists()
    assert [v["id"] for v in client.get("/voices").json()["voices"]] == ["测试音色"]
    # deleting again is idempotent (reference behaviour)
    assert client.post("/voice/delete", data={"name": "bob"}).status_code == 200

    # delete the last voice -> synthesis without voices returns 503
    assert client.post("/voice/delete", data={"name": "测试音色"}).status_code == 200
    assert client.get("/voices").json()["voices"] == []
    r = client.post("/tts", data={"tts_text": "你好。", "stream": "0"})
    assert r.status_code == 503
    assert "没有任何音色" in r.json()["detail"]


def test_builtin_voice_is_sorted_first_and_cannot_be_deleted(tmp_path):
    app, engine = build_app(tmp_path, builtin_voices=["zeta"])
    with TestClient(app) as client:
        assert upload_voice(client, "zeta", "内置参考").status_code == 200
        assert upload_voice(client, "alice", "hello").status_code == 200
        assert upload_voice(client, "bob", "hi").status_code == 200
        voices = client.get("/voices").json()["voices"]
        assert [v["id"] for v in voices] == ["zeta", "alice", "bob"]
        assert voices[0] == {"id": "zeta", "type": "builtin", "deletable": False}
        assert voices[1] == {"id": "alice", "type": "user", "deletable": True}

        # empty voice resolves to the built-in first voice
        r = client.post("/tts", data={"tts_text": "你好。", "stream": "0"})
        assert r.status_code == 200 and engine.calls[-1].voice == "zeta"

        r = client.post("/voice/delete", data={"name": "zeta"})
        assert r.status_code == 400
        assert "内置音色不能删除" in r.json()["detail"]
        assert [v["id"] for v in client.get("/voices").json()["voices"]] == ["zeta", "alice", "bob"]
        assert engine.invalidated == []

        # sanitized name hits the same built-in voice
        r = client.post("/voice/delete", data={"name": "ze/ta"})
        assert r.status_code == 400
        assert "内置音色不能删除" in r.json()["detail"]
        assert [v["id"] for v in client.get("/voices").json()["voices"]] == ["zeta", "alice", "bob"]

        assert client.post("/voice/delete", data={"name": "alice"}).status_code == 200
        assert [v["id"] for v in client.get("/voices").json()["voices"]] == ["zeta", "bob"]


def test_voice_add_validation_and_transactional_overwrite(base_app):
    client, engine, app = base_app
    vdir = app.state.voice_store.voice_dir

    r = upload_voice(client, "empty", "x", wav_bytes=b"")
    assert r.status_code == 400
    assert "prompt_wav 为空" in r.json()["detail"]

    r = upload_voice(client, "bad", "x", wav_bytes=b"this is definitely not audio")
    assert r.status_code == 400
    assert "注册音色失败" in r.json()["detail"]
    assert client.get("/voices").json()["voices"] == []
    pending_dir = vdir / ".pending"
    assert not pending_dir.exists() or not any(pending_dir.iterdir())
    assert engine.prompt_cache == {}

    r = upload_voice(client, "badflag", "x", x_vector_only="maybe")
    assert r.status_code == 400 and "x_vector_only" in r.json()["detail"]

    r = upload_voice(client, "notext", "", x_vector_only="false")
    assert r.status_code == 400 and "prompt_text" in r.json()["detail"]
    assert client.get("/voices").json()["voices"] == []

    # explicit x_vector_only=true ignores the transcript for cloning
    r = upload_voice(client, "xvec", "some transcript", x_vector_only="true", prompt_lang="en")
    assert r.status_code == 200
    assert r.json()["prompt_lang"] == "en"
    assert engine.prompt_calls[-1]["x_vector_only"] is True

    # failed overwrite must leave the existing voice intact
    good = make_wav_bytes(0.12)
    assert upload_voice(client, "keepme", "原来的文本", wav_bytes=good).status_code == 200
    original_meta = (vdir / "keepme.json").read_text(encoding="utf-8")
    engine.fail_prompt = InvalidReferenceError("nope")
    r = upload_voice(client, "keepme", "新的文本", wav_bytes=make_wav_bytes(0.2, freq=880.0))
    assert r.status_code == 400
    assert "原来的文本" in (vdir / "keepme.txt").read_text(encoding="utf-8")
    assert (vdir / "keepme.wav").read_bytes() == good
    assert (vdir / "keepme.json").read_text(encoding="utf-8") == original_meta
    engine.fail_prompt = None
    voices = client.get("/voices").json()["voices"]
    assert [v["id"] for v in voices] == ["keepme", "xvec"]
    # cached prompt still corresponds to the old, valid voice
    assert "keepme" in engine.prompt_cache


def test_voice_add_rejected_for_custom_voice_and_upload_limit(tmp_path):
    engine = FakeTTSEngine(model_type="custom_voice", speakers=["Vivian"])
    app, _ = build_app(tmp_path / "c", engine=engine)
    with TestClient(app) as client:
        r = upload_voice(client, "clone", "x")
        assert r.status_code == 400
        assert "不支持上传参考音频" in r.json()["detail"]
        assert not (tmp_path / "c" / "voices").exists()

    engine2 = FakeTTSEngine()
    app2, _ = build_app(tmp_path / "b", engine=engine2, max_upload_bytes=100)
    with TestClient(app2) as client2:
        r = upload_voice(client2, "big", "x", wav_bytes=make_wav_bytes(0.1))  # > 100 bytes
        assert r.status_code == 400 and "过大" in r.json()["detail"]
        assert client2.get("/voices").json()["voices"] == []


# ------------------------------------------------------------------------- streaming
def test_tts_stream_and_non_stream_produce_same_audio_per_segment(base_app):
    client, engine, app = base_app
    assert upload_voice(client, "alice", "你好。").status_code == 200
    text = "第一句话。第二句话！第三句话？"

    r_stream = client.post("/tts", data={"tts_text": text, "voice": "alice", "stream": "1", "speed": "1"})
    assert r_stream.status_code == 200
    stream_calls = list(engine.calls)
    assert [c.text for c in stream_calls] == ["第一句话。", "第二句话！", "第三句话？"]
    assert all(c.voice == "alice" and c.language == "Chinese" for c in stream_calls)
    assert len(r_stream.content) == sum(int(0.15 * 24000) * 2 for _ in range(3))

    r_full = client.post("/tts", data={"tts_text": text, "voice": "alice", "stream": "0", "speed": "1"})
    assert r_full.status_code == 200
    assert [c.text for c in engine.calls[3:]] == ["第一句话。", "第二句话！", "第三句话？"]
    assert r_full.content == r_stream.content
    assert r_stream.headers["x-sample-rate"] == "24000"

    # any non-zero stream value behaves like streaming (reference uses `if stream`)
    r_two = client.post("/tts", data={"tts_text": text, "voice": "alice", "stream": "2", "speed": "1"})
    assert r_two.status_code == 200 and r_two.content == r_stream.content


def test_tts_language_selection_and_unsupported_language(base_app):
    client, engine, app = base_app
    assert upload_voice(client, "alice", "你好。").status_code == 200

    cases = [
        ("你好。", "", "Chinese"),
        ("Hello there.", "", "English"),
        ("こんにちは。", "", "Japanese"),
        ("안녕하세요.", "", "Korean"),
        ("Привет.", "", "Russian"),
        ("12345", "", "Auto"),
        ("你好。", "en", "English"),
        ("Hello.", "zh", "Chinese"),
        ("你好。", "auto", "Auto"),
        ("你好。", "ja", "Japanese"),
        ("你好。", "all_zh", "Chinese"),
    ]
    for text, lang, expected in cases:
        r = client.post("/tts", data={"tts_text": text, "voice": "alice", "stream": "0", "lang": lang})
        assert r.status_code == 200, (text, lang, r.text)
        assert engine.calls[-1].language == expected, (text, lang)

    before = len(engine.calls)
    r = client.post("/tts", data={"tts_text": "你好。", "stream": "0", "lang": "xx"})
    assert r.status_code == 400
    assert "不支持的语言" in r.json()["detail"]
    assert len(engine.calls) == before


def test_tts_speed_changes_duration_without_changing_sample_rate(tmp_path):
    engine = FakeTTSEngine(seconds_per_char=0.1, min_seconds=0.5)
    app, _ = build_app(tmp_path, engine=engine, split_max_len=80)
    with TestClient(app) as client:
        assert upload_voice(client, "alice", "你好。").status_code == 200
        text = "一二三四五六七八"  # one segment, 0.8 s at speed 1.0
        bodies = {}
        for speed in ("1.0", "1.5", "0.75", "2.0", "10", "0.1", "0", "-3"):
            r = client.post("/tts", data={"tts_text": text, "voice": "alice", "stream": "0", "speed": speed})
            assert r.status_code == 200, (speed, r.text)
            assert r.headers["x-sample-rate"] == "24000"
            bodies[speed] = r.content
        base_len = len(bodies["1.0"])
        assert base_len == int(0.8 * 24000) * 2
        assert abs(len(bodies["1.5"]) - base_len / 1.5) <= 64
        assert abs(len(bodies["0.75"]) - base_len / 0.75) <= 64
        assert abs(len(bodies["2.0"]) - base_len / 2.0) <= 64
        # out-of-range speeds: <=0 -> 1.0, >2 -> clamped to 2.0, <0.5 -> clamped to 0.5
        assert bodies["0"] == bodies["1.0"]
        assert bodies["-3"] == bodies["1.0"]
        assert bodies["10"] == bodies["2.0"]
        assert abs(len(bodies["0.1"]) - base_len / 0.5) <= 64


def test_tts_streaming_parameter_validation_and_instruct(base_app):
    client, engine, app = base_app
    assert upload_voice(client, "alice", "你好。").status_code == 200

    for text in ("", "   "):
        r = client.post("/tts", data={"tts_text": text, "stream": "1"})
        assert r.status_code == 400 and "tts_text 不能为空" in r.json()["detail"]
        r = client.post("/tts", data={"tts_text": text, "stream": "0"})
        assert r.status_code == 400

    r = client.post("/tts", data={"tts_text": "你好。", "voice": "alice", "stream": "0", "instruct": "  温柔一点  "})
    assert r.status_code == 200
    assert engine.calls[-1].instruct == "温柔一点"
    r = client.post("/tts", data={"tts_text": "你好。", "voice": "alice", "stream": "0", "instruct": "   "})
    assert r.status_code == 200 and engine.calls[-1].instruct is None

    # missing form field is treated like empty text -> clear 400
    r = client.post("/tts", data={"voice": "alice"})
    assert r.status_code == 400 and "tts_text 不能为空" in r.json()["detail"]


def test_tts_errors_return_json_503_instead_of_broken_stream(base_app):
    client, engine, app = base_app
    assert upload_voice(client, "alice", "你好。").status_code == 200

    # First segment failing happens during prefetch -> clean JSON 503 (not a
    # 200 stream that breaks halfway).
    engine.fail_text = "第一"
    for stream in ("1", "0"):
        r = client.post("/tts", data={"tts_text": "第一句话。第二句话！", "voice": "alice", "stream": stream})
        assert r.status_code == 503
        assert r.headers["content-type"].startswith("application/json")
        detail = r.json()["detail"]
        assert "合成失败" in detail and "fake synthesis failure" in detail


# ------------------------------------------------------------------------- json endpoints
def test_api_tts_json_form_query_and_validation(base_app):
    client, engine, app = base_app
    assert upload_voice(client, "alice", "你好。").status_code == 200

    r = client.post("/api/tts", json={"text": "你好。", "voice": "alice", "speed": 1.0})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"model", "sampleRate", "voice", "text", "pcmBytes", "durationSeconds", "wavBase64"}
    assert body["model"] == "fake/qwen3-tts"
    assert body["sampleRate"] == 24000
    assert body["voice"] == "alice"
    assert body["text"] == "你好。"
    assert body["pcmBytes"] == int(0.15 * 24000) * 2
    assert body["durationSeconds"] == 0.15
    wav_bytes = base64.b64decode(body["wavBase64"])
    with sf.SoundFile(io.BytesIO(wav_bytes)) as f:
        assert f.samplerate == 24000 and f.channels == 1 and f.frames == int(0.15 * 24000)
        samples = f.read(dtype="float32")
        assert np.isfinite(samples).all() and np.max(np.abs(samples)) > 0.05
    assert engine.calls[-1].text == "你好。" and engine.calls[-1].language == "Chinese"

    # form payload using tts_text alias + instruction alias
    r = client.post(
        "/api/tts",
        data={"tts_text": "第一句。第二句！", "voice": "alice", "speed": "1.0", "instruct": "开心一点", "lang": "zh"},
    )
    assert r.status_code == 200, r.text
    # Two 4-char sentences fit in max_len=8, so they are merged into one segment.
    assert r.json()["pcmBytes"] == int(0.15 * 24000) * 2
    assert engine.calls[-1].text == "第一句。第二句！"
    assert engine.calls[-1].instruct == "开心一点"

    # query parameters (no content-type -> falls back to query params)
    r = client.post("/api/tts?text=Hello&voice=alice&lang=en")
    assert r.status_code == 200
    assert r.json()["text"] == "Hello" and engine.calls[-1].language == "English"

    # unknown voice falls back to first voice
    r = client.post("/api/tts", json={"text": "你好。", "voice": "ghost"})
    assert r.status_code == 200 and r.json()["voice"] == "alice"

    # validation
    r = client.post("/api/tts", json={"text": "   "})
    assert r.status_code == 400 and "text 不能为空" in r.json()["detail"]
    r = client.post("/api/tts", json={"text": "字" * 301})
    assert r.status_code == 400 and "300" in r.json()["detail"]
    r = client.post("/api/tts", json={"text": "字" * 300, "voice": "alice"})
    assert r.status_code == 200
    r = client.post("/api/tts", json={"text": "你好。", "lang": "xx"})
    assert r.status_code == 400
    r = client.post("/api/tts", content="[]", headers={"content-type": "application/json"})
    assert r.status_code == 400
    # malformed JSON falls back to empty data -> missing text, not a 500
    r = client.post("/api/tts", content="{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400

    r = client.post("/api/tts", json={"text": "你好。", "voice": "alice"}, headers={"Origin": "http://example.com"})
    assert r.status_code == 200
    assert "x-sample-rate" in r.headers.get("access-control-expose-headers", "").lower()


def test_api_tts_failures_and_no_voices(tmp_path):
    app, engine = build_app(tmp_path / "novoice")
    with TestClient(app) as client:
        r = client.post("/api/tts", json={"text": "你好。"})
        assert r.status_code == 503 and "没有任何音色" in r.json()["detail"]

    # empty engine outputs -> 503 with distinct messages
    app2, engine2 = build_app(tmp_path / "empty2", engine=EmptyTTSEngine())
    with TestClient(app2) as client:
        assert upload_voice(client, "alice", "你好。").status_code == 200
        r = client.post("/api/tts", json={"text": "你好。"})
        assert r.status_code == 503 and r.json()["detail"] == "模型没有产出音频"
        r = client.post("/tts", data={"tts_text": "你好。", "stream": "1"})
        assert r.status_code == 503 and "没有产出音频" in r.json()["detail"]
        r = client.post("/tts", data={"tts_text": "你好。", "stream": "0"})
        assert r.status_code == 503 and "没有产出音频" in r.json()["detail"]
        r = client.post("/synthesize", json={"text": "你好。", "voice": "alice"})
        assert r.status_code == 503 and r.json()["detail"] == "TTS returned no audio"

    # engine raising errors -> 503 for all three generation endpoints
    app3, engine3 = build_app(tmp_path / "boom", engine=FakeTTSEngine())
    with TestClient(app3) as client:
        assert upload_voice(client, "alice", "你好。").status_code == 200
        engine3.fail_synth = RuntimeError("boom-synth")
        for call in (
            lambda: client.post("/tts", data={"tts_text": "你好。", "voice": "alice", "stream": "1"}),
            lambda: client.post("/tts", data={"tts_text": "你好。", "voice": "alice", "stream": "0"}),
            lambda: client.post("/api/tts", json={"text": "你好。", "voice": "alice"}),
            lambda: client.post("/synthesize", json={"text": "你好。", "voice": "alice"}),
        ):
            r = call()
            assert r.status_code == 503
            assert "boom-synth" in r.json()["detail"]


# ------------------------------------------------------------------------- /synthesize
def test_synthesize_opentalking_contract(base_app):
    client, engine, app = base_app
    assert upload_voice(client, "alice", "你好。").status_code == 200

    r = client.post(
        "/synthesize",
        json={
            "text": "第一句话。第二句话！",
            "zero_shot_spk_id": "cosy13-alice",
            "instruction": " 温柔一点 ",
            "model": "ignored-model",
            "sample_rate": 16000,
            "mode": "stream",
        },
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/L16; rate=24000; channels=1")
    assert r.headers["x-audio-sample-rate"] == "24000"
    assert r.headers["x-sample-rate"] == "24000"
    assert r.headers["x-model"] == "fake/qwen3-tts"
    assert [c.text for c in engine.calls] == ["第一句话。", "第二句话！"]
    assert all(c.voice == "alice" and c.language == "Chinese" and c.instruct == "温柔一点" for c in engine.calls)
    assert len(r.content) == 2 * int(0.15 * 24000) * 2

    # voice field works, unknown speaker falls back to first voice, no instruction -> None
    r = client.post("/synthesize", json={"text": "Hello.", "voice": "unknown"})
    assert r.status_code == 200
    assert engine.calls[-1].voice == "alice" and engine.calls[-1].language == "English"
    assert engine.calls[-1].instruct is None

    # extension: speed is honoured
    r_slow = client.post("/synthesize", json={"text": "Hello.", "voice": "alice", "speed": 0.5})
    r_fast = client.post("/synthesize", json={"text": "Hello.", "voice": "alice", "speed": 2.0})
    assert len(r_slow.content) > len(r.content) > len(r_fast.content)

    r = client.post("/synthesize", json={"text": "  "})
    assert r.status_code == 400 and r.json()["detail"] == "text is required"
    r = client.post("/synthesize", json={"text": "Hello.", "lang": "xx"})
    assert r.status_code == 400 and "不支持的语言" in r.json()["detail"]


def test_synthesize_without_voices_returns_400(tmp_path):
    app, engine = build_app(tmp_path)
    with TestClient(app) as client:
        r = client.post("/synthesize", json={"text": "你好。"})
        assert r.status_code == 400 and r.json()["detail"] == "no voice available"


# ---------------------------------------------------------------------- CustomVoice mode
def test_custom_voice_mode_endpoints(tmp_path):
    engine = FakeTTSEngine(
        model_type="custom_voice",
        model_name="fake/qwen3-tts-custom",
        speakers=["sohee", "ryan", "vivian"],
        supports_instruct=True,
    )
    app, _ = build_app(tmp_path, engine=engine)
    with TestClient(app) as client:
        payload = client.get("/voices").json()
        assert payload["modelType"] == "custom_voice"
        assert payload["capabilities"] == {
            "voiceClone": False,
            "instruct": True,
            "voiceDesign": False,
            "streaming": "sentence",
        }
        assert payload["voices"] == [
            {"id": "Vivian", "type": "builtin", "deletable": False},
            {"id": "Ryan", "type": "builtin", "deletable": False},
            {"id": "Sohee", "type": "builtin", "deletable": False},
        ]

        r = upload_voice(client, "clone", "x")
        assert r.status_code == 400 and "不支持上传参考音频" in r.json()["detail"]

        r = client.post("/voice/delete", data={"name": "Vivian"})
        assert r.status_code == 400 and "内置音色不能删除" in r.json()["detail"]
        r = client.post("/voice/delete", data={"name": "unknown"})
        assert r.status_code == 200 and r.json()["ok"] is True

        r = client.post(
            "/tts",
            data={"tts_text": "Hello.", "voice": "Ryan", "stream": "0", "instruct": "Cheerful"},
        )
        assert r.status_code == 200
        assert engine.calls[-1].voice == "Ryan" and engine.calls[-1].instruct == "Cheerful"
        assert engine.calls[-1].language == "English"

        # empty or unknown voice -> first built-in
        for requested in ("", "nobody"):
            r = client.post("/tts", data={"tts_text": "你好。", "voice": requested, "stream": "0"})
            assert r.status_code == 200
            assert engine.calls[-1].voice == "Vivian"
            assert engine.calls[-1].language == "Chinese"

        # JSON helper passes instruction through
        r = client.post("/api/tts", json={"text": "Hello.", "voice": "Sohee", "instruction": "Warm and slow"})
        assert r.status_code == 200
        assert r.json()["voice"] == "Sohee"
        assert engine.calls[-1].voice == "Sohee" and engine.calls[-1].instruct == "Warm and slow"

        # OpenTalking contract passes instruction through too
        r = client.post(
            "/synthesize",
            json={"text": "Hello.", "voice": "Ryan", "instruction": "Excited"},
        )
        assert r.status_code == 200
        assert engine.calls[-1].voice == "Ryan" and engine.calls[-1].instruct == "Excited"


# ---------------------------------------------------------------------- VoiceDesign mode
def test_voice_design_mode_has_no_registry_and_requires_instruct(tmp_path):
    engine = FakeTTSEngine(model_type="voice_design", model_name="fake/qwen3-tts-design")
    app, _ = build_app(tmp_path, engine=engine)
    with TestClient(app) as client:
        payload = client.get("/voices").json()
        assert payload["voices"] == []
        assert payload["modelType"] == "voice_design"
        assert payload["capabilities"]["voiceDesign"] is True
        assert payload["capabilities"]["voiceClone"] is False
        assert payload["capabilities"]["instruct"] is False

        r = upload_voice(client, "anything", "x")
        assert r.status_code == 400

        r = client.post("/tts", data={"tts_text": "你好。", "stream": "1"})
        assert r.status_code == 400 and "VoiceDesign" in r.json()["detail"]

        r = client.post("/tts", data={"tts_text": "你好。", "stream": "0", "instruct": "低沉温和的男声"})
        assert r.status_code == 200
        assert engine.calls[-1].voice is None and engine.calls[-1].instruct == "低沉温和的男声"

        r = client.post("/api/tts", json={"text": "你好。", "instruct": "活泼的女声"})
        assert r.status_code == 200
        assert r.json()["voice"] == ""
        assert engine.calls[-1].instruct == "活泼的女声"

        r = client.post("/api/tts", json={"text": "你好。"})
        assert r.status_code == 400

        r = client.post("/synthesize", json={"text": "你好。"})
        assert r.status_code == 400 and "VoiceDesign" in r.json()["detail"]
        r = client.post("/synthesize", json={"text": "你好。", "instruction": "活泼的女声"})
        assert r.status_code == 200
        assert engine.calls[-1].instruct == "活泼的女声"
        assert r.headers["x-sample-rate"] == "24000"


# ------------------------------------------------------------------------------- misc
def test_ui_is_served_and_cors_headers_present(base_app):
    client, engine, app = base_app
    for path in ("/", "/ui"):
        r = client.get(path)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/html")
        assert "Qwen3-TTS 音色试音台" in r.text
        assert 'id="instructRow"' in r.text
        assert "Adapted from bibitoo/GPT-SoVITS" in r.text

    r = client.options(
        "/tts",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") in {"*", "http://localhost:3000"}
    assert "POST" in r.headers.get("access-control-allow-methods", "")


def test_preload_voice_prompts_warms_cache_and_skips_bad_files(tmp_path):
    engine = FakeTTSEngine()
    store = VoiceStore(tmp_path / "voices")
    store.save_user_voice("good", make_wav_bytes(0.1), prompt_text="你好。")
    store.save_user_voice("bad", b"not-a-wav", prompt_text="坏文件")
    loaded = preload_voice_prompts(engine, store)
    assert loaded == 1
    assert "good" in engine.prompt_cache and "bad" not in engine.prompt_cache
    # non-cloning engines are a no-op
    custom = FakeTTSEngine(model_type="custom_voice", speakers=["Vivian"])
    assert preload_voice_prompts(custom, store) == 0


def test_tts_actually_streams_before_second_segment_finishes(tmp_path):
    """Live HTTP test: first audio bytes arrive while the second segment is blocked."""
    engine = BlockingSecondEngine(seconds_per_char=0.1, min_seconds=0.3)
    app, _ = build_app(tmp_path, engine=engine, split_max_len=8)
    app.state.voice_store.save_user_voice("alice", make_wav_bytes(0.1), prompt_text="你好。")

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    conn = None
    try:
        deadline = time.time() + 10
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("uvicorn server thread exited before startup")
            if time.time() > deadline:
                raise RuntimeError("uvicorn server did not start in time")
            time.sleep(0.02)

        boundary = "----qwen3ttsStreamTest"
        fields = {
            "tts_text": "第一句话。第二句话！",
            "voice": "alice",
            "stream": "1",
            "speed": "1.0",
        }
        chunks = []
        for key, value in fields.items():
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode("utf-8")
            )
        chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(chunks)

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/tts",
            body=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200, resp.read()
        assert resp.getheader("X-Sample-Rate") == "24000"
        # The second segment blocks until release_second is set. Reading the
        # first byte must succeed BEFORE that, otherwise this read times out.
        first = resp.read(1)
        assert len(first) == 1
        assert engine.second_entered.wait(3), "server never moved on to the second segment"
        assert not engine.release_second.is_set()
        engine.release_second.set()
        rest = resp.read()
        data = first + rest
        # Each 5-char segment -> max(0.3, 0.1*5)=0.5 s of PCM at 24 kHz, 16-bit mono
        assert len(data) == 2 * int(0.5 * 24000) * 2
        assert [c.text for c in engine.calls] == ["第一句话。", "第二句话！"]
    finally:
        engine.release_second.set()
        if conn is not None:
            conn.close()
        server.should_exit = True
        thread.join(timeout=5)
