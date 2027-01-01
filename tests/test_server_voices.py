import json
import os

import pytest

from faster_qwen3_tts.server.voices import (
    BuiltinVoiceError,
    VoiceRecord,
    VoiceStore,
    VoiceStoreError,
    file_fingerprint,
    safe_voice_name,
)


def test_safe_voice_name_rules():
    assert safe_voice_name("alice-01_A") == "alice-01_A"
    assert safe_voice_name("我 的/音色!") == "我的音色"
    assert safe_voice_name("../../etc/passwd") == "etcpasswd"
    assert safe_voice_name("") == "voice"
    assert safe_voice_name("!!!") == "voice"
    assert safe_voice_name("CON") == "_CON"
    assert safe_voice_name("com1") == "_com1"
    assert len(safe_voice_name("x" * 200)) == 64
    assert safe_voice_name("a.b") == "ab"


def test_file_backed_store_crud_and_ordering(tmp_path):
    vdir = tmp_path / "voices"
    store = VoiceStore(vdir, builtin_ids=["zeta", "not_there"])
    assert store.list_records() == []
    assert store.get_record("alice") is None

    store.save_user_voice("bob", b"bob-audio", prompt_text="你好。", prompt_lang="", x_vector_only=False)
    store.save_user_voice("alice", b"alice-audio", prompt_text="Hello.", prompt_lang="", x_vector_only=False)
    store.save_user_voice("zeta", b"zeta-audio", prompt_text="内置", prompt_lang="zh", x_vector_only=False)

    recs = store.list_records()
    # existing built-in first, then remaining user voices alphabetically
    assert [r.id for r in recs] == ["zeta", "alice", "bob"]
    zeta, alice, bob = recs
    assert (zeta.type, zeta.deletable, zeta.file_path.endswith("zeta.wav")) == ("builtin", False, True)
    assert (alice.type, alice.deletable, alice.prompt_lang) == ("user", True, "en")
    assert alice.prompt_text == "Hello."
    assert alice.x_vector_only is False
    assert bob.prompt_lang == "zh"
    assert alice.to_public() == {"id": "alice", "type": "user", "deletable": True}

    # files mirror the reference layout: wav + txt + json
    base = vdir / "alice"
    assert (vdir / "alice.wav").read_bytes() == b"alice-audio"
    assert (vdir / "alice.txt").read_text(encoding="utf-8") == "Hello."
    meta = json.loads((vdir / "alice.json").read_text(encoding="utf-8"))
    assert meta["prompt_lang"] == "en"
    assert meta["x_vector_only"] is False
    assert meta["engine"] == "qwen3-tts"
    assert (vdir / "zeta.wav").is_file()

    # overwrite keeps id, replaces metadata and changes fingerprint
    old_fp = alice.fingerprint
    rec2 = store.save_user_voice("alice", b"alice-audio-v2-longer", prompt_text="", prompt_lang="zh", x_vector_only=True)
    assert rec2.prompt_text == ""
    assert rec2.prompt_lang == "zh"
    assert rec2.x_vector_only is True
    assert rec2.fingerprint != old_fp
    assert store.get_record("alice").prompt_text == ""

    # delete user voice removes all files; repeating returns False
    assert store.delete_user_voice("alice") is True
    assert not (vdir / "alice.wav").exists()
    assert not (vdir / "alice.txt").exists()
    assert not (vdir / "alice.json").exists()
    assert store.delete_user_voice("alice") is False
    assert [r.id for r in store.list_records()] == ["zeta", "bob"]

    # built-in voice cannot be deleted
    with pytest.raises(BuiltinVoiceError):
        store.delete_user_voice("zeta")
    assert (vdir / "zeta.wav").is_file()

    # names are sanitized consistently on write and delete
    assert store.save_user_voice("../bad name!", b"x", prompt_text="hi").id == "badname"
    assert store.delete_user_voice("../bad name!") is True

    # pending uploads do not appear as voices and can be cleaned up
    pending = store.write_pending(b"pending-bytes")
    assert pending.parent.name == ".pending" and pending.read_bytes() == b"pending-bytes"
    assert sorted(r.id for r in store.list_records()) == ["bob", "zeta"]
    store.cleanup_pending(pending)
    assert not pending.exists()


def test_legacy_reference_files_without_new_metadata(tmp_path):
    vdir = tmp_path / "voices"
    vdir.mkdir()
    (vdir / "legacy.wav").write_bytes(b"wav")
    (vdir / "legacy.txt").write_text("你好世界", encoding="utf-8")
    # old GPT-SoVITS server.py only stored {"prompt_lang": lang}
    (vdir / "legacy.json").write_text('{"prompt_lang":"zh"}', encoding="utf-8")
    store = VoiceStore(vdir)
    rec = store.get_record("legacy")
    assert rec is not None
    assert rec.prompt_text == "你好世界"
    assert rec.prompt_lang == "zh"
    assert rec.x_vector_only is False  # inferred from non-empty transcript

    # no transcript -> embedding-only clone
    (vdir / "notxt.wav").write_bytes(b"wav2")
    (vdir / "notxt.json").write_text("{broken json", encoding="utf-8")
    rec2 = store.get_record("notxt")
    assert rec2 is not None and rec2.prompt_text == "" and rec2.x_vector_only is True
    assert rec2.prompt_lang == "zh"

    # json prompt_text is used when the txt sidecar is absent
    (vdir / "jsononly.wav").write_bytes(b"wav3")
    (vdir / "jsononly.json").write_text(
        json.dumps({"prompt_text": "こんにちは", "prompt_lang": "", "x_vector_only": False}),
        encoding="utf-8",
    )
    rec3 = store.get_record("jsononly")
    assert rec3.prompt_text == "こんにちは"
    assert rec3.prompt_lang == "ja"


def test_non_wav_files_and_unsafe_names_are_ignored(tmp_path):
    vdir = tmp_path / "voices"
    vdir.mkdir()
    (vdir / "readme.md").write_text("x")
    (vdir / "a.b.wav").write_bytes(b"x")  # stem does not round-trip safe_voice_name
    (vdir / "good.wav").write_bytes(b"x")
    (vdir / "directory.wav").mkdir()
    store = VoiceStore(vdir)
    assert [r.id for r in store.list_records()] == ["good"]


def test_preset_mode_store(tmp_path):
    presets = [
        VoiceRecord(id="Vivian", type="builtin", deletable=False, speaker="Vivian", description="bright"),
        VoiceRecord(id="Ryan", type="builtin", deletable=False, speaker="Ryan"),
    ]
    store = VoiceStore(tmp_path / "voices", preset_voices=presets)
    assert [r.id for r in store.list_records()] == ["Vivian", "Ryan"]
    assert store.get_record("Vivian").description == "bright"
    assert store.get_record("nope") is None
    with pytest.raises(BuiltinVoiceError):
        store.delete_user_voice("Vivian")
    assert store.delete_user_voice("unknown") is False
    with pytest.raises(VoiceStoreError):
        store.save_user_voice("custom", b"data", prompt_text="hi")
    assert [r.id for r in store.list_records()] == ["Vivian", "Ryan"]


def test_fingerprint_tracks_mtime_and_size(tmp_path):
    p = tmp_path / "a.wav"
    p.write_bytes(b"123")
    fp1 = file_fingerprint(p)
    assert isinstance(fp1, tuple) and len(fp1) == 2
    p.write_bytes(b"123456")
    fp2 = file_fingerprint(p)
    assert fp2 != fp1
    assert fp2[1] == 6
    with pytest.raises(OSError):
        file_fingerprint(tmp_path / "missing.wav")
