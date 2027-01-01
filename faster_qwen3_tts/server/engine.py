"""Qwen3-TTS engine adapter and engine interfaces used by the HTTP layer."""

from __future__ import annotations

import gc
import logging
import os
import threading
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .voices import Fingerprint, VoiceRecord, file_fingerprint

logger = logging.getLogger(__name__)

# Official Qwen3-TTS preset speakers (README "Custom Voice Generate" table).
PRESET_SPEAKERS: Tuple[Dict[str, str], ...] = (
    {
        "id": "Vivian",
        "description": "Bright, slightly edgy young female voice.",
        "locale": "Chinese",
    },
    {
        "id": "Serena",
        "description": "Warm, gentle young female voice.",
        "locale": "Chinese",
    },
    {
        "id": "Uncle_Fu",
        "description": "Seasoned male voice with a low, mellow timbre.",
        "locale": "Chinese",
    },
    {
        "id": "Dylan",
        "description": "Youthful Beijing male voice with a clear, natural timbre.",
        "locale": "Chinese (Beijing Dialect)",
    },
    {
        "id": "Eric",
        "description": "Lively Chengdu male voice with a slightly husky brightness.",
        "locale": "Chinese (Sichuan Dialect)",
    },
    {
        "id": "Ryan",
        "description": "Dynamic male voice with strong rhythmic drive.",
        "locale": "English",
    },
    {
        "id": "Aiden",
        "description": "Sunny American male voice with a clear midrange.",
        "locale": "English",
    },
    {
        "id": "Ono_Anna",
        "description": "Playful Japanese female voice with a light, nimble timbre.",
        "locale": "Japanese",
    },
    {
        "id": "Sohee",
        "description": "Warm Korean female voice with rich emotion.",
        "locale": "Korean",
    },
)
_PRESET_BY_LOWER: Dict[str, Dict[str, str]] = {p["id"].lower(): p for p in PRESET_SPEAKERS}
_MODEL_TYPES = {"base", "custom_voice", "voice_design"}
_SENTINEL = object()


class EngineError(RuntimeError):
    """Unexpected engine failure (model load, generation, missing dependency)."""


class InvalidReferenceError(ValueError):
    """The supplied reference audio/transcript cannot be used to build a voice."""


def canonical_speaker(name: str) -> str:
    """Map a speaker name to the official display spelling when known."""
    raw = str(name or "").strip()
    preset = _PRESET_BY_LOWER.get(raw.lower())
    return preset["id"] if preset else raw


def preset_voice_records(names: Optional[Sequence[str]] = None) -> List[VoiceRecord]:
    """Build the built-in voice records for a CustomVoice model.

    Known speakers are returned in the official README order, followed by any
    model-specific speakers in their original order.
    """
    if names is None:
        found = [canonical_speaker(p["id"]) for p in PRESET_SPEAKERS]
    else:
        found = []
        seen = set()
        for raw in names:
            disp = canonical_speaker(raw)
            if disp and disp.lower() not in seen:
                seen.add(disp.lower())
                found.append(disp)
    present = {n.lower() for n in found}
    ordered = [p["id"] for p in PRESET_SPEAKERS if p["id"].lower() in present]
    known = {n.lower() for n in ordered}
    ordered += [n for n in found if n.lower() not in known]

    records: List[VoiceRecord] = []
    for speaker in ordered:
        preset = _PRESET_BY_LOWER.get(speaker.lower(), {})
        records.append(
            VoiceRecord(
                id=speaker,
                type="builtin",
                deletable=False,
                description=preset.get("description", ""),
                speaker=speaker,
                locale=preset.get("locale", ""),
            )
        )
    return records


class BaseTTSEngine:
    """Interface implemented by the Qwen3-TTS engine and test doubles."""

    model_name: str = ""
    model_type: str = "base"
    sample_rate: int = 24000
    can_clone: bool = False
    supports_instruct: bool = False
    preset_voices: List[VoiceRecord] = []

    def capabilities(self) -> Dict[str, Any]:
        return {
            "voiceClone": bool(self.can_clone),
            "instruct": bool(self.supports_instruct),
            "voiceDesign": self.model_type == "voice_design",
            "streaming": "sentence",
        }

    # Voice prompt hooks (only meaningful for Base cloning models).
    def build_clone_prompt(self, audio_path: str, prompt_text: str, x_vector_only: bool) -> Any:
        raise EngineError("当前模型不支持参考音频克隆")

    def store_prompt(self, voice_id: str, fingerprint: Fingerprint, prompt: Any) -> None:
        return None

    def invalidate_voice(self, voice_id: str) -> None:
        return None

    def prime_voice(self, record: VoiceRecord) -> Any:
        if not self.can_clone:
            return None
        if record is None or not record.file_path:
            raise InvalidReferenceError("音色缺少参考音频文件")
        prompt = self.build_clone_prompt(record.file_path, record.prompt_text, record.x_vector_only)
        fp = record.fingerprint or file_fingerprint(record.file_path)
        self.store_prompt(record.id, fp, prompt)
        return prompt

    def synthesize(
        self,
        text: str,
        voice: Optional[VoiceRecord],
        language: str = "Auto",
        instruct: Optional[str] = None,
    ) -> Iterator[Tuple[int, np.ndarray]]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class FasterQwenTTSEngine(BaseTTSEngine):
    """Wraps ``faster_qwen3_tts`` behind the service's engine interface.

    Two runtime backends are supported via ``backend``:

    * ``torch`` — :class:`FasterQwen3TTS` (CUDA graphs, requires a CUDA GPU
      and PyTorch 2.5.1+). ``qwen_tts`` (installed as ``qwen-tts-hf``) is used
      underneath for model loading and reference prompt extraction.
    * ``ggml``  — :class:`GGMLQwen3TTS` (qwentts.cpp runtime; CUDA/Metal/HIP
      wheels). Reference audio is passed per call; the backend caches the
      extracted voice latents internally.

    Supported model types (detected from the checkpoint unless overridden):

    * ``base``          — voice cloning from reference audio + transcript.
    * ``custom_voice``  — nine built-in speakers, optional style instruction
                          (1.7B model only; 0.6B ignores the instruction).
    * ``voice_design``  — free-form voice description supplied per request via
                          ``instruct`` (no voice registry entries).

    All generation goes through the backend's ``*_streaming`` methods, which
    yield codec-chunk audio (~chunk_size/12 seconds per chunk) as soon as it
    is decoded, so the HTTP layer can forward real chunk-level streaming.
    """

    def __init__(
        self,
        model: str,
        model_type: str = "auto",
        device: str = "",
        dtype: str = "auto",
        attn_implementation: str = "auto",
        backend: str = "auto",
    ) -> None:
        self._tts = None
        self._prompt_cache: Dict[str, Tuple[Fingerprint, Any]] = {}
        self._cache_lock = threading.Lock()
        self._gen_lock = threading.Lock()

        requested = (model_type or "auto").strip().lower()
        if requested not in _MODEL_TYPES | {"auto"}:
            raise EngineError(f"未知模型类型: {model_type!r}；可用: auto, base, custom_voice, voice_design")
        resolved_backend = self._resolve_backend(backend)

        try:
            from faster_qwen3_tts import GGMLQwen3TTS, FasterQwen3TTS  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on GPU environment
            raise EngineError(
                "无法导入 faster_qwen3_tts。请先安装推理后端依赖：\n"
                "  pip install faster-qwen3-tts          # Torch 后端（需要 NVIDIA/AMD GPU）\n"
                "  pip install 'faster-qwen3-tts[ggml]'  # GGML 后端（CUDA/Metal）\n"
                f"原始错误: {type(exc).__name__}: {exc}"
            ) from exc

        wrapper: Any
        if resolved_backend == "torch":
            try:
                import torch  # type: ignore
            except Exception as exc:  # pragma: no cover
                raise EngineError(
                    "Torch 后端需要 PyTorch 2.5.1+。请先安装 PyTorch（CUDA 构建）。"
                    f"原始错误: {type(exc).__name__}: {exc}"
                ) from exc

            resolved_device = self._resolve_device(torch, device)
            if not str(resolved_device).startswith("cuda"):
                raise EngineError(
                    "Torch 后端（CUDA graph）只能在 CUDA GPU 上运行；"
                    f"当前设备解析为 {resolved_device!r}。请在有 NVIDIA/AMD GPU 的机器上启动，"
                    "或改用 --backend ggml（qwentts.cpp 支持 CUDA/Metal/HIP）。"
                )
            torch_dtype = self._resolve_dtype(torch, dtype, resolved_device)
            resolved_attn = self._resolve_attn(attn_implementation, resolved_device)
            logger.info(
                "加载 faster-qwen3-tts (torch/CUDA graph): %s (device=%s dtype=%s attn=%s)",
                model,
                resolved_device,
                torch_dtype,
                resolved_attn,
            )
            try:
                wrapper = FasterQwen3TTS.from_pretrained(
                    model,
                    device=resolved_device,
                    dtype=torch_dtype,
                    attn_implementation=resolved_attn,
                    backend="torch",
                )
            except Exception as exc:
                raise EngineError(
                    f"加载 faster-qwen3-tts 模型 {model!r} 失败: {type(exc).__name__}: {exc}"
                ) from exc
            self.device = resolved_device
            self.dtype = str(torch_dtype)
            self.attn_implementation = resolved_attn
        else:  # ggml
            logger.info("加载 faster-qwen3-tts (ggml/qwentts.cpp): %s", model)
            try:
                wrapper = GGMLQwen3TTS.from_pretrained(model)
            except Exception as exc:
                raise EngineError(
                    f"加载 faster-qwen3-tts(ggml) 模型 {model!r} 失败: {type(exc).__name__}: {exc}"
                ) from exc
            self.device = "ggml"
            self.dtype = "ggml"
            self.attn_implementation = ""

        self._setup(model, wrapper, requested, resolved_backend)

    # ----------------------------------------------------------- construction
    @classmethod
    def from_loaded(cls, model: str, tts: Any, model_type: str = "auto", backend: str = "auto") -> "FasterQwenTTSEngine":
        """Build an engine around an already constructed wrapper (tests/embedding)."""
        self = cls.__new__(cls)
        self._tts = None
        self._prompt_cache = {}
        self._cache_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self.device = getattr(tts, "device", "")
        self.dtype = ""
        self.attn_implementation = ""
        requested = (model_type or "auto").strip().lower()
        if requested not in _MODEL_TYPES | {"auto"}:
            raise EngineError(f"未知模型类型: {model_type!r}")
        if str(backend or "auto").strip().lower() == "auto":
            resolved_backend = "ggml" if hasattr(tts, "runtime") else "torch"
        else:
            resolved_backend = self._resolve_backend(backend)
        self._setup(model, tts, requested, resolved_backend)
        return self

    @staticmethod
    def _resolve_backend(backend: str) -> str:
        key = (backend or "auto").strip().lower()
        if key in ("torch", "cuda_graph", "cuda-graph"):
            return "torch"
        if key in ("ggml", "qwentts", "cpp"):
            return "ggml"
        if key != "auto":
            raise EngineError(f"不支持的推理后端: {backend!r}；可用: auto, torch, ggml")
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "torch"
        except Exception:
            pass
        return "ggml"

    def _setup(self, model: str, tts: Any, requested_type: str, backend: str) -> None:
        self.backend = backend
        base = getattr(tts, "model", None)  # torch wrapper: base Qwen3TTSModel; ggml: None
        inner = getattr(base, "model", None)  # torch: inner HF model
        raw_type = ""
        for holder in (inner, base):
            raw_type = str(getattr(holder, "tts_model_type", "") or "").strip().lower()
            if raw_type:
                break
        actual = raw_type
        if actual not in _MODEL_TYPES and backend == "ggml" and requested_type == "auto":
            # qwentts.cpp wrappers do not expose the checkpoint type; infer it
            # from the speaker registry (custom_voice models list speakers).
            actual = "custom_voice" if self._discover_speakers(tts, fallback=None) else ""
        if actual not in _MODEL_TYPES:
            actual = requested_type if requested_type in _MODEL_TYPES else ""
        if actual not in _MODEL_TYPES:
            raise EngineError(
                "无法识别 faster-qwen3-tts 模型类型（tts_model_type）。"
                "请确认加载的是 Base / CustomVoice / VoiceDesign 模型，或用 --model-type 指定。"
            )
        if requested_type != "auto" and requested_type != actual:
            raise EngineError(
                f"--model-type={requested_type} 与模型实际类型 {actual!r} 不一致（模型: {model}）"
            )

        self.model_name = model
        self.model_type = actual
        self._tts = tts
        self.can_clone = actual == "base"

        size = str(getattr(inner, "tts_model_size", "") or "").lower()
        self.model_size = size
        # 0.6B CustomVoice ignores instructions; for GGML the size is unknown,
        # so instruction support follows the custom_voice model type itself.
        if size:
            self.supports_instruct = actual == "custom_voice" and not ("0b6" in size or "0.6b" in size)
        else:
            self.supports_instruct = actual == "custom_voice"

        self.sample_rate = self._resolve_sample_rate(tts)

        self.preset_voices = preset_voice_records(self._discover_speakers()) if actual == "custom_voice" else []

    @staticmethod
    def _resolve_sample_rate(tts: Any) -> int:
        direct = getattr(tts, "sample_rate", None)
        if isinstance(direct, int) and direct > 0:
            return direct
        base = getattr(tts, "model", None)
        tokenizer = getattr(base, "speech_tokenizer", None) or getattr(getattr(base, "model", None), "speech_tokenizer", None)
        for getter in (
            getattr(tokenizer, "get_output_sample_rate", None),
            getattr(getattr(tokenizer, "model", None), "get_output_sample_rate", None),
        ):
            if callable(getter):
                try:
                    sr = int(getter())
                    if sr > 0:
                        return sr
                except Exception:
                    pass
        return 24000

    def _discover_speakers(self, tts: Optional[Any] = None, fallback: Any = _SENTINEL) -> List[str]:
        tts = tts if tts is not None else self._tts
        names = None
        for holder in (tts, getattr(tts, "model", None)):
            getter = getattr(holder, "get_supported_speakers", None)
            if callable(getter):
                try:
                    found = getter()
                except Exception:
                    found = None
                if found:
                    names = found
                    break
        if not names:
            base = getattr(tts, "model", None)
            for holder in (base, getattr(base, "model", None)):
                talker = getattr(getattr(holder, "config", None), "talker_config", None)
                spk_id = getattr(talker, "spk_id", None)
                if isinstance(spk_id, dict) and spk_id:
                    names = list(spk_id.keys())
                    break
        if not names:
            names = [p["id"] for p in PRESET_SPEAKERS] if fallback is _SENTINEL else []
        return [str(n) for n in names if str(n).strip()]

    @staticmethod
    def _resolve_device(torch: Any, device: str) -> str:
        dev = (device or "").strip()
        if dev:
            return dev
        try:
            if torch.cuda.is_available():
                return "cuda:0"
        except Exception:
            pass
        try:
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    @staticmethod
    def _resolve_dtype(torch: Any, dtype: str, device: str) -> Any:
        key = (dtype or "auto").strip().lower()
        is_cuda = str(device).startswith("cuda")
        if key in ("", "auto"):
            if is_cuda:
                try:
                    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                except Exception:
                    return torch.bfloat16
            return torch.float32
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if key not in mapping:
            raise EngineError(f"不支持的 dtype: {dtype!r}；可用: auto, bfloat16, float16, float32")
        resolved = mapping[key]
        if str(device) == "cpu" and resolved == torch.float16:
            logger.warning("CPU 不支持 float16 推理，已改用 float32")
            return torch.float32
        return resolved

    @staticmethod
    def _resolve_attn(attn_implementation: str, device: str) -> str:
        key = (attn_implementation or "auto").strip().lower()
        aliases = {"flash_attn": "flash_attention_2", "flash_attention": "flash_attention_2"}
        key = aliases.get(key, key)
        if key in {"eager", "sdpa", "flash_attention_2"}:
            return key
        if key not in ("", "auto"):
            raise EngineError(f"不支持的注意力实现: {attn_implementation!r}；可用: auto, sdpa, eager, flash_attention_2")
        if str(device).startswith("cuda"):
            try:
                import flash_attn  # type: ignore  # noqa: F401

                return "flash_attention_2"
            except Exception:
                pass
        return "sdpa"

    # ----------------------------------------------------------- voice prompts
    def build_clone_prompt(self, audio_path: str, prompt_text: str, x_vector_only: bool) -> Any:
        """Extract a reusable voice-clone prompt from reference audio.

        Torch backend: returns ``{"voice_clone_prompt": dict, "ref_text": str}``
        where the dict matches what ``generate_voice_clone(_streaming)`` expects.
        GGML backend: returns ``{"ref_audio": str, "ref_text": str, "xvec": bool}``;
        the runtime caches the extracted latents internally.

        Raises :class:`InvalidReferenceError` when the audio/transcript cannot
        be used, so the HTTP layer can turn it into a 400 response on upload.
        """
        if self.model_type != "base":
            raise InvalidReferenceError("当前模型不是 Base 克隆模型，不支持从参考音频构建音色")
        if not audio_path or not os.path.isfile(audio_path):
            raise InvalidReferenceError(f"参考音频不存在: {audio_path}")
        text = (prompt_text or "").strip()
        xvec = bool(x_vector_only) or not text
        try:
            if self.backend == "ggml":
                return self._build_clone_prompt_ggml(audio_path, text, xvec)
            return self._build_clone_prompt_torch(audio_path, text, xvec)
        except InvalidReferenceError:
            raise
        except Exception as exc:
            raise InvalidReferenceError(f"参考音频无法用于克隆: {type(exc).__name__}: {exc}") from exc

    def _build_clone_prompt_torch(self, audio_path: str, text: str, xvec: bool) -> Any:
        tts_model = getattr(self._tts, "model", None)
        creator = getattr(tts_model, "create_voice_clone_prompt", None)
        if not callable(creator):
            raise EngineError("当前 faster-qwen3-tts wrapper 未暴露 create_voice_clone_prompt")
        if xvec:
            items = creator(ref_audio=str(audio_path), ref_text="", x_vector_only_mode=True)
            if not items:
                raise InvalidReferenceError("参考音频无法用于克隆: 模型未返回音色特征")
            spk_emb = getattr(items[0], "ref_spk_embedding", None)
            prompt = dict(
                ref_code=[None],
                ref_spk_embedding=[spk_emb],
                x_vector_only_mode=[True],
                icl_mode=[False],
            )
            return {"voice_clone_prompt": prompt, "ref_text": ""}
        # Appending ~0.5s of trailing silence (same as faster-qwen3-tts) keeps
        # the last reference phoneme from bleeding into generated speech.
        loader = getattr(self._tts, "_load_ref_audio_with_silence", None)
        ref_input: Any = str(audio_path)
        if callable(loader):
            ref_input = loader(str(audio_path), silence_secs=0.5)
        items = creator(ref_audio=ref_input, ref_text=text, x_vector_only_mode=False)
        if not items:
            raise InvalidReferenceError("参考音频无法用于克隆: 模型未返回音色特征")
        converter = getattr(tts_model, "_prompt_items_to_voice_clone_prompt", None)
        if callable(converter):
            prompt = converter(items)
        else:
            first = items[0] if isinstance(items, (list, tuple)) else items
            prompt = first  # e.g. upstream VoiceClonePromptItem accepted directly
        return {"voice_clone_prompt": prompt, "ref_text": text}

    def _build_clone_prompt_ggml(self, audio_path: str, text: str, xvec: bool) -> Any:
        try:
            import soundfile as sf  # type: ignore

            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        except Exception as exc:
            raise InvalidReferenceError(f"无法解码参考音频: {type(exc).__name__}: {exc}") from exc
        if np.asarray(data).size == 0 or int(sr) <= 0:
            raise InvalidReferenceError("参考音频为空")
        return {"ref_audio": str(audio_path), "ref_text": "" if xvec else text, "xvec": bool(xvec)}

    def store_prompt(self, voice_id: str, fingerprint: Fingerprint, prompt: Any) -> None:
        with self._cache_lock:
            self._prompt_cache[voice_id] = (fingerprint, prompt)

    def invalidate_voice(self, voice_id: str) -> None:
        with self._cache_lock:
            self._prompt_cache.pop(voice_id, None)

    def _ensure_prompt(self, voice: Optional[VoiceRecord]) -> Any:
        if voice is None or not voice.file_path:
            raise InvalidReferenceError("音色不存在或缺少参考音频")
        try:
            fp = voice.fingerprint or file_fingerprint(voice.file_path)
        except OSError as exc:
            raise InvalidReferenceError(f"参考音频已不存在: {voice.file_path}") from exc
        with self._cache_lock:
            entry = self._prompt_cache.get(voice.id)
            if entry is not None and entry[0] == fp:
                return entry[1]

        prompt = self.build_clone_prompt(voice.file_path, voice.prompt_text, voice.x_vector_only)
        with self._cache_lock:
            current = self._prompt_cache.get(voice.id)
            if current is None or current[0] == fp:
                self._prompt_cache[voice.id] = (fp, prompt)
        return prompt

    # -------------------------------------------------------------- synthesis
    def capabilities(self) -> Dict[str, Any]:
        caps = super().capabilities()
        caps["streaming"] = "chunk"
        caps["streamingGranularity"] = "codec chunk (~chunk_size/12 s of audio)"
        caps["backend"] = self.backend
        return caps

    def synthesize(
        self,
        text: str,
        voice: Optional[VoiceRecord],
        language: str = "Auto",
        instruct: Optional[str] = None,
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """Synthesize one text segment and yield ``(sample_rate, float32 wav)`` chunks.

        Uses the backend's native ``*_streaming`` generation: audio chunks
        (~1 s at chunk_size=12) are yielded as soon as they are decoded. The
        model lock is held for the whole segment stream (CUDA graphs are not
        safe to run concurrently), so concurrent requests are serialized per
        segment while chunk-level streaming is preserved within each segment.
        """
        text = (text or "").strip()
        if not text:
            return

        if self.model_type == "base":
            prompt = self._ensure_prompt(voice)
            try:
                with self._gen_lock:
                    if self.backend == "ggml":
                        stream = self._tts.generate_voice_clone_streaming(
                            text=text,
                            language=language,
                            ref_audio=prompt.get("ref_audio") or (voice.file_path if voice else None),
                            ref_text=prompt.get("ref_text", ""),
                            xvec_only=bool(prompt.get("xvec")),
                        )
                    else:
                        stream = self._tts.generate_voice_clone_streaming(
                            text=text,
                            language=language,
                            voice_clone_prompt=prompt.get("voice_clone_prompt"),
                            ref_text=prompt.get("ref_text", ""),
                        )
                    yield from self._drain_stream(stream)
            except EngineError:
                raise
            except Exception as exc:
                raise EngineError(f"faster-qwen3-tts 合成失败: {type(exc).__name__}: {exc}") from exc
        elif self.model_type == "custom_voice":
            if voice is None:
                raise EngineError("CustomVoice 模式需要指定音色")
            speaker = voice.speaker or voice.id
            want_instruct = (instruct or "").strip()
            kwargs: Dict[str, Any] = {}
            if want_instruct and self.supports_instruct:
                kwargs["instruct"] = want_instruct
            try:
                with self._gen_lock:
                    stream = self._tts.generate_custom_voice_streaming(
                        text=text,
                        speaker=speaker,
                        language=language,
                        **kwargs,
                    )
                    yield from self._drain_stream(stream)
            except EngineError:
                raise
            except Exception as exc:
                raise EngineError(f"faster-qwen3-tts 合成失败: {type(exc).__name__}: {exc}") from exc
        elif self.model_type == "voice_design":
            description = (instruct or "").strip()
            if not description:
                raise InvalidReferenceError("VoiceDesign 模型需要在 instruct/instruction 中提供音色描述")
            try:
                with self._gen_lock:
                    stream = self._tts.generate_voice_design_streaming(
                        text=text,
                        instruct=description,
                        language=language,
                    )
                    yield from self._drain_stream(stream)
            except EngineError:
                raise
            except Exception as exc:
                raise EngineError(f"faster-qwen3-tts 合成失败: {type(exc).__name__}: {exc}") from exc
        else:  # pragma: no cover - guarded in _setup
            raise EngineError(f"不支持的模型类型: {self.model_type}")

    @staticmethod
    def _drain_stream(stream: Any) -> Iterator[Tuple[int, np.ndarray]]:
        """Normalize a ``*_streaming`` generator into ``(sr, float32 wav)`` chunks."""
        for item in stream:
            if not isinstance(item, tuple) or len(item) < 2:
                continue
            wav, sr = item[0], item[1]
            arr = np.asarray(wav, dtype=np.float32).reshape(-1)
            if arr.size:
                yield int(sr) if sr else 24000, arr

    def warmup(self, prefill_len: int = 100) -> None:
        """Warm up the backend (capture CUDA graphs / no-op for GGML)."""
        warm = getattr(self._tts, "warmup", None)
        if callable(warm):
            try:
                warm(prefill_len=prefill_len)
            except Exception as exc:
                logger.warning("后端预热失败（忽略）: %s: %s", type(exc).__name__, exc)

    def close(self) -> None:
        with self._cache_lock:
            self._prompt_cache.clear()
        self._tts = None
        gc.collect()
