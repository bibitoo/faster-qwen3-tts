from pathlib import Path

import numpy as np
import pytest

from faster_qwen3_tts.server.engine import (
    EngineError,
    InvalidReferenceError,
    FasterQwenTTSEngine,
    preset_voice_records,
)
from faster_qwen3_tts.server.voices import VoiceStore, safe_voice_name
from tests.fakes import make_wav_bytes


class _Tokenizer:
    def __init__(self, sr=24000, fail=False):
        self._sr = sr
        self._fail = fail

    def get_output_sample_rate(self):
        if self._fail:
            raise RuntimeError("unknown sample rate")
        return self._sr


class _TalkerConfig:
    def __init__(self, spk_id=None):
        self.spk_id = spk_id


class _Config:
    def __init__(self, spk_id=None):
        self.talker_config = _TalkerConfig(spk_id)


class _Inner:
    def __init__(self, model_type, size, sr, speakers, fail_sr=False):
        self.tts_model_type = model_type
        self.tts_model_size = size
        self.speech_tokenizer = _Tokenizer(sr=sr, fail=fail_sr)
        self.config = _Config({s.lower(): i for i, s in enumerate(speakers or [])})


class _BaseModel:
    """Mimics the base qwen_tts.Qwen3TTSModel exposed by the faster wrapper."""

    def __init__(self, model_type, size, sr, speakers, supported_speakers, fail_sr=False):
        self.model = _Inner(model_type, size, sr, speakers, fail_sr=fail_sr)
        self._supported_speakers = supported_speakers
        self._spk_registry = {s.lower(): i for i, s in enumerate(speakers or [])}

    def get_supported_speakers(self):
        return list(self._supported_speakers) if self._supported_speakers is not None else None

    def create_voice_clone_prompt(self, ref_audio=None, ref_text=None, x_vector_only_mode=False):
        self.prompt_calls.append(
            {"ref_audio": ref_audio, "ref_text": ref_text, "x_vector_only_mode": x_vector_only_mode}
        )
        if self.fail_prompt:
            raise RuntimeError("cannot decode reference")
        return [
            {
                "ref_audio": str(ref_audio),
                "ref_text": ref_text,
                "x_vector_only_mode": bool(x_vector_only_mode),
                "ref_code": None if x_vector_only_mode else "codes",
                "ref_spk_embedding": "emb",
            }
        ]

    def _prompt_items_to_voice_clone_prompt(self, items):
        return dict(
            ref_code=[it["ref_code"] for it in items],
            ref_spk_embedding=[it["ref_spk_embedding"] for it in items],
            x_vector_only_mode=[it["x_vector_only_mode"] for it in items],
            icl_mode=[not it["x_vector_only_mode"] for it in items],
        )


class FakeQwenWrapper:
    """Mimics the subset of FasterQwen3TTS (torch backend) the engine relies on."""

    def __init__(
        self,
        model_type="base",
        size="1b7",
        sr=24000,
        speakers=None,
        supported_speakers=None,
        fail_sr=False,
        fail_generate=False,
        fail_prompt=False,
        expose_sample_rate=True,
    ):
        self.model = _BaseModel(model_type, size, sr, speakers, supported_speakers, fail_sr=fail_sr)
        self.model.fail_prompt = fail_prompt
        self.model.prompt_calls = []
        self.fail_generate = fail_generate
        self.prompt_calls = self.model.prompt_calls
        self.clone_calls = []
        self.custom_calls = []
        self.design_calls = []
        self.wav = np.full(32, 0.125, dtype=np.float32)
        if expose_sample_rate:
            self.sample_rate = sr

    def generate_voice_clone_streaming(self, *, text, language, voice_clone_prompt=None, ref_text="", **kw):
        self.clone_calls.append(
            dict(text=text, language=language, voice_clone_prompt=voice_clone_prompt, ref_text=ref_text, **kw)
        )
        if self.fail_generate:
            raise RuntimeError("CUDA out of memory (fake)")
        yield self.wav, self.sample_rate, {"steps": 12}

    def generate_custom_voice_streaming(self, *, text, speaker, language, instruct=None, **kw):
        self.custom_calls.append(dict(text=text, speaker=speaker, language=language, instruct=instruct, **kw))
        if self.fail_generate:
            raise RuntimeError("generation exploded")
        yield self.wav, self.sample_rate, {"steps": 12}

    def generate_voice_design_streaming(self, *, text, instruct, language, **kw):
        self.design_calls.append(dict(text=text, instruct=instruct, language=language, **kw))
        if self.fail_generate:
            raise RuntimeError("design exploded")
        yield self.wav, self.sample_rate, {"steps": 12}


class FakeGGMLWrapper:
    """Mimics GGMLQwen3TTS: no checkpoint type, ref passed per call."""

    sample_rate = 24000

    def __init__(self, speakers=(), fail_generate=False):
        self.runtime = object()
        self._speakers = list(speakers)
        self.fail_generate = fail_generate
        self.clone_calls = []

    def get_supported_speakers(self):
        return list(self._speakers)

    def generate_voice_clone_streaming(self, *, text, language, ref_audio=None, ref_text="", xvec_only=False, **kw):
        self.clone_calls.append(
            dict(text=text, language=language, ref_audio=ref_audio, ref_text=ref_text, xvec_only=xvec_only)
        )
        if self.fail_generate:
            raise RuntimeError("ggml exploded")
        yield np.full(16, 0.2, dtype=np.float32), self.sample_rate, {}


def _voice_in_store(tmp_path, name="alice", prompt_text="你好。", xvo=False):
    store = VoiceStore(tmp_path / "voices")
    rec = store.save_user_voice(name, make_wav_bytes(0.1), prompt_text=prompt_text, x_vector_only=xvo)
    return store, rec


def test_base_engine_detection_capabilities_and_prompt_building(tmp_path):
    wrapper = FakeQwenWrapper(model_type="base")
    engine = FasterQwenTTSEngine.from_loaded("fake/base", wrapper)
    assert engine.model_type == "base"
    assert engine.model_name == "fake/base"
    assert engine.sample_rate == 24000
    assert engine.backend == "torch"
    assert engine.can_clone is True
    assert engine.supports_instruct is False
    assert engine.preset_voices == []
    assert engine.capabilities()["voiceClone"] is True
    assert engine.capabilities()["instruct"] is False
    assert engine.capabilities()["streaming"] == "chunk"
    assert engine.capabilities()["backend"] == "torch"

    wav_path = tmp_path / "ref.wav"
    wav_path.write_bytes(make_wav_bytes(0.1))

    prompt = engine.build_clone_prompt(str(wav_path), " 你好。 ", False)
    assert prompt["ref_text"] == "你好。"
    vcp = prompt["voice_clone_prompt"]
    assert vcp["ref_code"] == ["codes"]
    assert vcp["ref_spk_embedding"] == ["emb"]
    assert vcp["x_vector_only_mode"] == [False]
    assert vcp["icl_mode"] == [True]
    assert wrapper.prompt_calls[-1] == {
        "ref_audio": str(wav_path),
        "ref_text": "你好。",
        "x_vector_only_mode": False,
    }

    # empty transcript -> embedding-only mode, no ref_text sent
    prompt_xvo = engine.build_clone_prompt(str(wav_path), "   ", False)
    assert wrapper.prompt_calls[-1] == {
        "ref_audio": str(wav_path),
        "ref_text": "",
        "x_vector_only_mode": True,
    }
    assert prompt_xvo["ref_text"] == ""
    assert prompt_xvo["voice_clone_prompt"]["x_vector_only_mode"] == [True]
    assert prompt_xvo["voice_clone_prompt"]["ref_code"] == [None]
    assert prompt_xvo["voice_clone_prompt"]["icl_mode"] == [False]

    # explicit x_vector_only ignores provided transcript
    engine.build_clone_prompt(str(wav_path), "你好。", True)
    assert wrapper.prompt_calls[-1]["ref_text"] == ""
    assert wrapper.prompt_calls[-1]["x_vector_only_mode"] is True

    with pytest.raises(InvalidReferenceError):
        engine.build_clone_prompt(str(tmp_path / "missing.wav"), "x", False)

    wrapper.fail_prompt = True
    wrapper.model.fail_prompt = True
    with pytest.raises(InvalidReferenceError) as excinfo:
        engine.build_clone_prompt(str(wav_path), "x", False)
    assert "cannot decode reference" in str(excinfo.value)


def test_base_synthesis_caches_prompt_and_rebuilds_after_invalidate_or_overwrite(tmp_path):
    wrapper = FakeQwenWrapper(model_type="base")
    engine = FasterQwenTTSEngine.from_loaded("fake/base", wrapper)
    store, rec = _voice_in_store(tmp_path, "alice", "你好。", False)

    # first synthesis builds and caches the prompt
    chunks = list(engine.synthesize("早上好。", rec, "Chinese", "ignored instruction"))
    assert len(chunks) == 1
    sr, wav = chunks[0]
    assert sr == 24000 and isinstance(wav, np.ndarray) and wav.dtype == np.float32
    assert len(wrapper.prompt_calls) == 1
    assert wrapper.prompt_calls[0]["ref_audio"] == rec.file_path
    assert wrapper.prompt_calls[0]["ref_text"] == "你好。"
    call = wrapper.clone_calls[-1]
    assert call["text"] == "早上好。"
    assert call["language"] == "Chinese"
    assert call["voice_clone_prompt"]["ref_spk_embedding"] == ["emb"]
    assert call["ref_text"] == "你好。"

    # cache hit for the same fingerprint, even with a freshly read record
    rec_again = store.get_record("alice")
    list(engine.synthesize("晚上好。", rec_again, "Chinese"))
    assert len(wrapper.prompt_calls) == 1
    assert len(wrapper.clone_calls) == 2

    # invalidate -> next synthesis rebuilds
    engine.invalidate_voice("alice")
    list(engine.synthesize("再来一句。", rec_again, "Chinese"))
    assert len(wrapper.prompt_calls) == 2

    # overwrite with new audio/text and a different fingerprint -> rebuild
    rec_new = store.save_user_voice(
        "alice", make_wav_bytes(0.2, freq=660.0), prompt_text="新的参考文本", x_vector_only=False
    )
    assert rec_new.fingerprint != rec.fingerprint
    list(engine.synthesize("第三句。", rec_new, "Chinese"))
    assert len(wrapper.prompt_calls) == 3
    assert wrapper.prompt_calls[-1]["ref_text"] == "新的参考文本"
    assert wrapper.prompt_calls[-1]["ref_audio"] == rec_new.file_path

    # prime_voice fills the cache so the next call does not rebuild
    rec_prime = store.save_user_voice("bob", make_wav_bytes(0.1), prompt_text="", x_vector_only=True)
    prompt = engine.prime_voice(rec_prime)
    assert prompt["voice_clone_prompt"]["x_vector_only_mode"] == [True]
    assert prompt["ref_text"] == ""
    count_before = len(wrapper.prompt_calls)
    list(engine.synthesize("Hi", rec_prime, "English"))
    assert len(wrapper.prompt_calls) == count_before
    assert wrapper.clone_calls[-1]["language"] == "English"


def test_base_synthesis_errors_are_wrapped_and_empty_text_is_noop(tmp_path):
    wrapper = FakeQwenWrapper(model_type="base")
    engine = FasterQwenTTSEngine.from_loaded("fake/base", wrapper)
    _store, rec = _voice_in_store(tmp_path)

    assert list(engine.synthesize("   ", rec, "Chinese")) == []
    assert wrapper.clone_calls == []

    wrapper.fail_generate = True
    with pytest.raises(EngineError) as excinfo:
        list(engine.synthesize("你好", rec, "Chinese"))
    assert "CUDA out of memory" in str(excinfo.value)

    # a voice whose reference file disappeared fails cleanly
    Path(rec.file_path).unlink()
    engine.invalidate_voice(rec.id)
    with pytest.raises(InvalidReferenceError):
        list(engine.synthesize("你好", rec, "Chinese"))


def test_custom_voice_engine_presets_instruct_and_06b_behavior():
    wrapper = FakeQwenWrapper(
        model_type="custom_voice",
        size="1b7",
        supported_speakers=["sohee", "aiden", "vivian"],
    )
    engine = FasterQwenTTSEngine.from_loaded("fake/custom", wrapper, model_type="custom_voice")
    assert engine.model_type == "custom_voice"
    assert engine.can_clone is False
    assert engine.supports_instruct is True
    assert [v.id for v in engine.preset_voices] == ["Vivian", "Aiden", "Sohee"]
    assert engine.preset_voices[0].speaker == "Vivian"
    assert engine.preset_voices[0].description.startswith("Bright")
    assert all(v.type == "builtin" and not v.deletable for v in engine.preset_voices)
    assert engine.capabilities()["voiceClone"] is False
    assert engine.capabilities()["instruct"] is True

    with pytest.raises(InvalidReferenceError):
        engine.build_clone_prompt("x.wav", "text", False)

    voice = engine.preset_voices[0]
    list(engine.synthesize("Hello", voice, "English", "  Very happy.  "))
    call = wrapper.custom_calls[-1]
    assert call["text"] == "Hello"
    assert call["language"] == "English"
    assert call["speaker"] == "Vivian"
    assert call["instruct"] == "Very happy."

    list(engine.synthesize("Hello again", voice, "English", ""))
    assert wrapper.custom_calls[-1]["instruct"] is None
    list(engine.synthesize("Hello third", voice, "English", None))
    assert wrapper.custom_calls[-1]["instruct"] is None

    # 0.6B CustomVoice has no instruction control: drop instruct entirely
    wrapper06 = FakeQwenWrapper(model_type="custom_voice", size="0b6", supported_speakers=["vivian"])
    engine06 = FasterQwenTTSEngine.from_loaded("fake/custom-0.6b", wrapper06)
    assert engine06.model_type == "custom_voice"
    assert engine06.supports_instruct is False
    assert engine06.capabilities()["instruct"] is False
    list(engine06.synthesize("Hi", engine06.preset_voices[0], "English", "Make it sad"))
    assert wrapper06.custom_calls[-1]["instruct"] is None

    wrapper_no_list = FakeQwenWrapper(model_type="custom_voice", speakers=["Ryan", "Vivian"])
    engine_no_list = FasterQwenTTSEngine.from_loaded("fake/custom2", wrapper_no_list)
    # get_supported_speakers() -> None so config.talker_config.spk_id is used
    # (real checkpoints key spk_id by lowercase speaker name)
    assert [v.id for v in engine_no_list.preset_voices] == ["Vivian", "Ryan"]


def test_voice_design_engine_requires_instruction_and_passes_it():
    wrapper = FakeQwenWrapper(model_type="voice_design")
    engine = FasterQwenTTSEngine.from_loaded("fake/design", wrapper, model_type="voice_design")
    assert engine.model_type == "voice_design"
    assert engine.can_clone is False
    assert engine.preset_voices == []
    caps = engine.capabilities()
    assert caps["voiceDesign"] is True and caps["voiceClone"] is False

    with pytest.raises(InvalidReferenceError):
        list(engine.synthesize("你好", None, "Chinese", "  "))
    assert wrapper.design_calls == []

    chunks = list(engine.synthesize("你好", None, "Chinese", "低沉温柔的男声"))
    assert len(chunks) == 1 and chunks[0][0] == 24000
    assert wrapper.design_calls[-1] == {
        "text": "你好",
        "instruct": "低沉温柔的男声",
        "language": "Chinese",
    }


def test_ggml_backend_detection_prompt_and_synthesis(tmp_path):
    store, rec = _voice_in_store(tmp_path, "alice", "你好。", False)

    # base GGML wrapper exposes no speakers and no checkpoint type: explicit type needed
    wrapper = FakeGGMLWrapper(speakers=[])
    with pytest.raises(EngineError):
        FasterQwenTTSEngine.from_loaded("fake/ggml", wrapper)

    engine = FasterQwenTTSEngine.from_loaded("fake/ggml", wrapper, model_type="base")
    assert engine.backend == "ggml"
    assert engine.model_type == "base"
    assert engine.sample_rate == 24000
    assert engine.capabilities()["backend"] == "ggml"

    prompt = engine.build_clone_prompt(rec.file_path, "你好。", False)
    assert prompt == {"ref_audio": rec.file_path, "ref_text": "你好。", "xvec": False}

    chunks = list(engine.synthesize("早上好。", rec, "Chinese"))
    assert chunks and chunks[0][0] == 24000
    call = wrapper.clone_calls[-1]
    assert call["text"] == "早上好。"
    assert call["ref_audio"] == rec.file_path
    assert call["ref_text"] == "你好。"
    assert call["xvec_only"] is False

    # custom_voice is inferred from the speaker registry
    custom_wrapper = FakeGGMLWrapper(speakers=["Vivian", "Ryan"])
    custom_engine = FasterQwenTTSEngine.from_loaded("fake/ggml-custom", custom_wrapper)
    assert custom_engine.model_type == "custom_voice"
    assert [v.id for v in custom_engine.preset_voices] == ["Vivian", "Ryan"]

    custom_wrapper.fail_generate = True
    voice = custom_engine.preset_voices[0]
    with pytest.raises(EngineError):
        list(custom_engine.synthesize("Hi", voice, "English"))


def test_backend_alias_resolution():
    assert FasterQwenTTSEngine._resolve_backend("torch") == "torch"
    assert FasterQwenTTSEngine._resolve_backend("cuda_graph") == "torch"
    assert FasterQwenTTSEngine._resolve_backend("ggml") == "ggml"
    assert FasterQwenTTSEngine._resolve_backend("qwentts") == "ggml"
    with pytest.raises(EngineError):
        FasterQwenTTSEngine._resolve_backend("bogus")


def test_from_loaded_type_validation_and_fallbacks():
    base_wrapper = FakeQwenWrapper(model_type="base")
    with pytest.raises(EngineError):
        FasterQwenTTSEngine.from_loaded("m", base_wrapper, model_type="custom_voice")
    with pytest.raises(EngineError):
        FasterQwenTTSEngine.from_loaded("m", base_wrapper, model_type="bogus")

    # unknown/absent tts_model_type: explicit type is trusted
    unknown_wrapper = FakeQwenWrapper(model_type="something_else", supported_speakers=["Serena"])
    with pytest.raises(EngineError):
        FasterQwenTTSEngine.from_loaded("m", unknown_wrapper, model_type="auto")
    engine = FasterQwenTTSEngine.from_loaded("m", unknown_wrapper, model_type="custom_voice")
    assert engine.model_type == "custom_voice" and [v.id for v in engine.preset_voices] == ["Serena"]

    # sample rate: direct attribute first, tokenizer getter as fallback
    assert FasterQwenTTSEngine.from_loaded("m", base_wrapper).sample_rate == 24000
    sr_wrapper = FakeQwenWrapper(model_type="base", sr=22050)
    assert FasterQwenTTSEngine.from_loaded("m", sr_wrapper).sample_rate == 22050
    fallback_wrapper = FakeQwenWrapper(model_type="base", sr=16000, expose_sample_rate=False)
    assert FasterQwenTTSEngine.from_loaded("m", fallback_wrapper).sample_rate == 16000
    # a failing tokenizer getter falls back to 24000
    failing_wrapper = FakeQwenWrapper(model_type="base", sr=16000, fail_sr=True, expose_sample_rate=False)
    assert FasterQwenTTSEngine.from_loaded("m", failing_wrapper).sample_rate == 24000

    # close drops cached prompts and releases the wrapper
    engine = FasterQwenTTSEngine.from_loaded("m", base_wrapper)
    engine.close()
    assert engine._tts is None


def test_engine_warmup_delegates_to_wrapper():
    class Warmable:
        warmed = False

        def warmup(self, prefill_len=100):
            self.warmed = True
            self.prefill = prefill_len

    wrapper = FakeQwenWrapper(model_type="base")
    engine = FasterQwenTTSEngine.from_loaded("m", wrapper)
    engine.warmup()  # fake has no warmup -> ignored
    warmable = Warmable()
    engine2 = FasterQwenTTSEngine.from_loaded("m", warmable, model_type="base")
    engine2.warmup(prefill_len=64)
    assert warmable.warmed is True and warmable.prefill == 64


def test_preset_voice_records_order_and_deduplication():
    records = preset_voice_records(["sohee", "VIVIAN", "aiden", "Vivian", "Zed"])
    assert [r.id for r in records] == ["Vivian", "Aiden", "Sohee", "Zed"]
    assert len({r.id for r in records}) == 4
    assert all(r.type == "builtin" and r.deletable is False for r in records)
    assert [r.id for r in preset_voice_records()] == [
        "Vivian",
        "Serena",
        "Uncle_Fu",
        "Dylan",
        "Eric",
        "Ryan",
        "Aiden",
        "Ono_Anna",
        "Sohee",
    ]
