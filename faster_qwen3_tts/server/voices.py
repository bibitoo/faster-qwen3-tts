"""Persistent voice registry.

Two modes share one API:

* **File-backed (Base / voice cloning)** — a voice is a reference audio file
  plus its transcript. Files live in ``voice_dir`` as ``<id>.wav``,
  ``<id>.txt`` and ``<id>.json`` (the same layout as the GPT-SoVITS reference
  server, so existing voice folders can be reused).
* **Preset (CustomVoice)** — voices are the model's built-in speakers. They
  cannot be deleted or created from uploads.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

from .languages import detect_prompt_lang, normalize_prompt_lang

Fingerprint = Tuple[int, int]

_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_NAME_MAX_LEN = 64


class VoiceStoreError(RuntimeError):
    """Base error for voice persistence."""


class BuiltinVoiceError(VoiceStoreError):
    """Raised when attempting to delete a built-in voice."""


def safe_voice_name(name: str) -> str:
    """Sanitize a voice name to letters/digits/CJK plus ``-`` and ``_``.

    Mirrors the GPT-SoVITS reference rule (other characters are dropped, an
    empty result becomes ``voice``) and additionally avoids Windows reserved
    device names and overly long file names.
    """
    safe = "".join(c for c in (name or "") if c.isalnum() or c in "-_")
    safe = safe[:_NAME_MAX_LEN] or "voice"
    if safe.upper() in _WINDOWS_RESERVED:
        safe = "_" + safe
    return safe


def file_fingerprint(path: str | os.PathLike) -> Fingerprint:
    stat = os.stat(path)
    return (int(stat.st_mtime_ns), int(stat.st_size))


@dataclass
class VoiceRecord:
    """Metadata for one voice."""

    id: str
    type: str  # "builtin" | "user"
    deletable: bool
    prompt_text: str = ""
    prompt_lang: str = ""
    x_vector_only: bool = False
    file_path: Optional[str] = None
    fingerprint: Optional[Fingerprint] = None
    description: str = ""
    speaker: str = ""
    locale: str = ""

    def to_public(self) -> dict:
        """Shape returned inside ``/voices`` (compatible with GPT-SoVITS)."""
        return {"id": self.id, "type": self.type, "deletable": self.deletable}


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class VoiceStore:
    """Thread-safe voice metadata store backed by a directory of reference audio."""

    def __init__(
        self,
        voice_dir: str | os.PathLike,
        builtin_ids: Iterable[str] = (),
        preset_voices: Optional[Iterable[VoiceRecord]] = None,
    ) -> None:
        self.voice_dir = Path(voice_dir)
        self.preset_mode = preset_voices is not None
        self._lock = threading.RLock()
        self._preset_voices: List[VoiceRecord] = [replace(v) for v in (preset_voices or [])]
        # File-backed built-ins keep insertion order and must not be deleted.
        ordered: List[str] = []
        seen = set()
        for raw in builtin_ids:
            vid = safe_voice_name(raw)
            if vid not in seen:
                seen.add(vid)
                ordered.append(vid)
        self._builtin_file_ids = ordered
        self._builtin_file_set = set(ordered)

    # ------------------------------------------------------------------ paths
    def _paths(self, voice_id: str) -> Tuple[Path, Path, Path]:
        base = self.voice_dir / voice_id
        return (
            Path(f"{base}.wav"),
            Path(f"{base}.txt"),
            Path(f"{base}.json"),
        )

    @property
    def pending_dir(self) -> Path:
        return self.voice_dir / ".pending"

    # ---------------------------------------------------------------- reading
    def _scan_files(self) -> List[str]:
        if not self.voice_dir.is_dir():
            return []
        ids = []
        for entry in os.scandir(self.voice_dir):
            if entry.is_file() and entry.name.endswith(".wav"):
                stem = entry.name[:-4]
                if stem and safe_voice_name(stem) == stem:
                    ids.append(stem)
        return sorted(ids)

    def _read_file_record(self, voice_id: str) -> Optional[VoiceRecord]:
        wav_path, txt_path, meta_path = self._paths(voice_id)
        if not wav_path.is_file():
            return None
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}
        prompt_text = ""
        if txt_path.is_file():
            try:
                prompt_text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                prompt_text = ""
        if not prompt_text:
            prompt_text = str(meta.get("prompt_text") or "").strip()
        prompt_lang = str(meta.get("prompt_lang") or "").strip()
        if not prompt_lang:
            prompt_lang = detect_prompt_lang(prompt_text) if prompt_text else "zh"
        if "x_vector_only" in meta:
            x_vector_only = bool(meta.get("x_vector_only"))
        else:
            # Voices created by the GPT-SoVITS reference server have no flag.
            x_vector_only = not bool(prompt_text)
        try:
            fp: Optional[Fingerprint] = file_fingerprint(wav_path)
        except OSError:
            return None
        is_builtin = voice_id in self._builtin_file_set
        return VoiceRecord(
            id=voice_id,
            type="builtin" if is_builtin else "user",
            deletable=not is_builtin,
            prompt_text=prompt_text,
            prompt_lang=prompt_lang,
            x_vector_only=x_vector_only,
            file_path=str(wav_path.resolve()),
            fingerprint=fp,
            description=str(meta.get("description") or ""),
            speaker=str(meta.get("speaker") or ""),
            locale=str(meta.get("locale") or ""),
        )

    def list_records(self) -> List[VoiceRecord]:
        """All usable voices, built-ins first (preset order for CustomVoice)."""
        if self.preset_mode:
            return [replace(v) for v in self._preset_voices]
        with self._lock:
            files = set(self._scan_files())
            ordered = [vid for vid in self._builtin_file_ids if vid in files]
            ordered += sorted(files - self._builtin_file_set)
            records: List[VoiceRecord] = []
            for vid in ordered:
                rec = self._read_file_record(vid)
                if rec is not None:
                    records.append(rec)
            return records

    def get_record(self, voice_id: str) -> Optional[VoiceRecord]:
        """Return one record by exact id, or ``None``."""
        if self.preset_mode:
            for rec in self._preset_voices:
                if rec.id == voice_id:
                    return replace(rec)
            return None
        if not voice_id or safe_voice_name(voice_id) != voice_id:
            return None
        with self._lock:
            return self._read_file_record(voice_id)

    # ---------------------------------------------------------------- writing
    def save_user_voice(
        self,
        name: str,
        wav_bytes: bytes,
        prompt_text: str = "",
        prompt_lang: str = "",
        x_vector_only: bool = False,
        original_filename: str = "",
    ) -> VoiceRecord:
        """Create or overwrite a user voice; returns its fresh metadata."""
        if self.preset_mode:
            raise VoiceStoreError("当前模型使用内置音色，不支持上传参考音频")
        safe = safe_voice_name(name)
        prompt_text = (prompt_text or "").strip()
        xvo = bool(x_vector_only) or not prompt_text
        lang = normalize_prompt_lang(prompt_lang, prompt_text)
        wav_path, txt_path, meta_path = self._paths(safe)
        meta = {
            "version": 1,
            "id": safe,
            "prompt_text": prompt_text,
            "prompt_lang": lang,
            "x_vector_only": xvo,
            "source_filename": original_filename or "",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "engine": "qwen3-tts",
        }
        with self._lock:
            self.voice_dir.mkdir(parents=True, exist_ok=True)
            # wav first: a listing never sees metadata without audio.
            _atomic_write(wav_path, wav_bytes)
            _atomic_write(txt_path, prompt_text.encode("utf-8"))
            _atomic_write(meta_path, json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))
            rec = self._read_file_record(safe)
            if rec is None:  # pragma: no cover - defensive
                raise VoiceStoreError(f"音色写入后无法读取: {safe}")
            return rec

    def delete_user_voice(self, name: str) -> bool:
        """Delete a user voice and its files. Returns whether a wav existed.

        Raises :class:`BuiltinVoiceError` for built-in voices.
        """
        safe = safe_voice_name(name)
        if self.preset_mode:
            if any(rec.id == safe for rec in self._preset_voices):
                raise BuiltinVoiceError(f"内置音色不能删除: {safe}")
            return False
        if safe in self._builtin_file_set:
            raise BuiltinVoiceError(f"内置音色不能删除: {safe}")
        with self._lock:
            wav_path, txt_path, meta_path = self._paths(safe)
            existed = wav_path.exists()
            for path in (wav_path, txt_path, meta_path):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            return existed

    # ----------------------------------------------------------- temp uploads
    def write_pending(self, data: bytes, suffix: str = ".wav") -> Path:
        """Write uploaded bytes into ``<voice_dir>/.pending`` for validation."""
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix="upload-", suffix=suffix, dir=str(self.pending_dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except BaseException:
            try:
                os.unlink(name)
            except OSError:
                pass
            raise
        return Path(name)

    def cleanup_pending(self, path: str | os.PathLike) -> None:
        try:
            Path(path).unlink()
        except OSError:
            pass
