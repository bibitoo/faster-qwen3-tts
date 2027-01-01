"""FastAPI application: GPT-SoVITS-compatible endpoints backed by Qwen3-TTS.

Endpoint parity with ``repos/GPT-SoVITS/server.py``:

  GET  /                web console (voice preview / add / delete / TTS)
  GET  /ui              same as /
  GET  /health          engine status, model, sample rate
  GET  /voices          voice list (id, type, deletable, ...)
  POST /tts             (form) tts_text, voice, stream=1|0, speed, lang, instruct
                        -> raw PCM s16le mono; stream=1 sends audio segment by segment
  POST /synthesize      (JSON, OpenTalking contract) -> streaming raw PCM s16le mono
  POST /voice/add       (form) name, prompt_text, prompt_wav, prompt_lang, model
                        -> register/overwrite a voice (Base models only)
  POST /voice/delete    (form) name -> delete a user voice
  GET  /api/health      JSON health for agents
  GET  /api/voices      JSON voice list
  POST /api/tts         JSON/form/query -> base64 WAV + timing info
"""

from __future__ import annotations

import base64
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from .audio import apply_speed, pcm16_to_wav_bytes, split_sentences, to_pcm16
from .config import Settings
from .engine import BaseTTSEngine, InvalidReferenceError
from .languages import UnsupportedLanguageError, normalize_prompt_lang, resolve_language
from .voices import (
    BuiltinVoiceError,
    VoiceRecord,
    VoiceStore,
    VoiceStoreError,
    safe_voice_name,
)

logger = logging.getLogger("faster_qwen3_tts.server")

_WEB_HTML = Path(__file__).resolve().parent / "web" / "tts-console.html"
_STREAM_END = object()


# --------------------------------------------------------------------------- helpers
def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _normalize_speed(speed: Any) -> float:
    try:
        value = float(speed)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(value) or value <= 0:
        return 1.0
    return value


def _parse_bool_flag(raw: Any, default: bool, field_name: str) -> bool:
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text == "":
        return default
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise HTTPException(status_code=400, detail=f"{field_name} 必须是 true/false 或 1/0")


def _resolve_language_or_400(text: str, override: str) -> str:
    try:
        return resolve_language(text, override or "")
    except UnsupportedLanguageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_instruct_for_mode(engine: BaseTTSEngine, instruct: str) -> None:
    if engine.model_type == "voice_design" and not (instruct or "").strip():
        raise HTTPException(status_code=400, detail="VoiceDesign 模型需要在 instruct/instruction 中提供音色描述")


def _resolve_voice(
    records: list[VoiceRecord],
    voice: str,
    *,
    missing_status: int = 503,
    missing_detail: str = "没有任何音色（voice_samples 为空）",
) -> Optional[VoiceRecord]:
    """Resolve a requested voice, falling back to the first one like GPT-SoVITS."""
    if not records:
        raise HTTPException(status_code=missing_status, detail=missing_detail)
    by_id = {rec.id: rec for rec in records}
    wanted = (voice or "").strip()
    if wanted and wanted in by_id:
        return by_id[wanted]
    if wanted:
        logger.info("voice %r not found, fallback to %r", wanted, records[0].id)
    return records[0]


def _select_voice(
    engine: BaseTTSEngine,
    store: VoiceStore,
    voice: str,
    *,
    missing_status: int = 503,
    missing_detail: str = "没有任何音色（voice_samples 为空）",
) -> Optional[VoiceRecord]:
    """Resolve the voice for an engine; VoiceDesign has no registry voices."""
    if engine.model_type == "voice_design":
        return None
    return _resolve_voice(
        store.list_records(),
        voice,
        missing_status=missing_status,
        missing_detail=missing_detail,
    )


def _voices_payload(engine: BaseTTSEngine, store: VoiceStore) -> Dict[str, Any]:
    records = store.list_records()
    model_ok = bool(engine and engine.model_name)
    return {
        "model": engine.model_name if engine else "",
        "models": [engine.model_name] if model_ok else [],
        "defaultModel": engine.model_name if engine else "",
        "sampleRate": int(engine.sample_rate) if engine else 0,
        "voices": [rec.to_public() for rec in records],
        "modelType": engine.model_type if engine else "",
        "capabilities": engine.capabilities() if engine else {},
    }


def _pcm_stream(
    engine: BaseTTSEngine,
    text: str,
    voice: Optional[VoiceRecord],
    speed: float,
    qwen_language: str,
    instruct: str,
    max_len: int,
):
    """Yield raw PCM s16le mono bytes, one text segment at a time.

    This is the streaming core: each segment is synthesized, converted and
    yielded before the next segment starts, so HTTP clients receive playable
    audio as soon as the first sentence is ready.
    """
    instruction = (instruct or "").strip() or None
    for sentence in split_sentences(text, max_len=max_len):
        chunks = engine.synthesize(sentence, voice, qwen_language, instruction)
        if abs(speed - 1.0) < 1e-3:
            for _sr, wav in chunks:
                pcm = to_pcm16(wav)
                if pcm.size:
                    yield pcm.tobytes()
        else:
            # Native multi-chunk streams cannot be time-stretched piecemeal
            # without boundary artifacts; collect this sentence, stretch, emit.
            sr = int(engine.sample_rate or 0)
            pieces = []
            for chunk_sr, wav in chunks:
                sr = int(chunk_sr or sr)
                arr = np.asarray(wav, dtype=np.float32).reshape(-1)
                if arr.size:
                    pieces.append(arr)
            if pieces:
                audio = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
                pcm = to_pcm16(apply_speed(audio, speed, sr))
                if pcm.size:
                    yield pcm.tobytes()


def _prefetch_first(gen):
    try:
        return True, next(gen)
    except StopIteration:
        return False, b""


def _next_or_end(gen):
    try:
        return next(gen)
    except StopIteration:
        return _STREAM_END


def _collect_all(gen) -> bytes:
    return b"".join(gen)


def _close_quietly(gen) -> None:
    close = getattr(gen, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _streaming_pcm_response(first: bytes, gen, media_type: str, headers: Dict[str, str]) -> StreamingResponse:
    async def body():
        try:
            yield first
            while True:
                chunk = await run_in_threadpool(_next_or_end, gen)
                if chunk is _STREAM_END:
                    break
                if chunk:
                    yield chunk
        finally:
            await run_in_threadpool(_close_quietly, gen)

    return StreamingResponse(body(), media_type=media_type, headers=headers)


def build_voice_store(settings: Settings, engine: BaseTTSEngine) -> VoiceStore:
    """Pick file-backed voice storage for Base, preset voices for CustomVoice."""
    if engine.model_type == "custom_voice":
        return VoiceStore(settings.voice_dir, preset_voices=engine.preset_voices)
    if engine.model_type == "voice_design":
        return VoiceStore(settings.voice_dir, preset_voices=[])
    return VoiceStore(settings.voice_dir, builtin_ids=settings.builtin_voices)


def preload_voice_prompts(engine: BaseTTSEngine, store: VoiceStore) -> int:
    """Warm the clone-prompt cache at startup (Base models only)."""
    if not engine.can_clone:
        return 0
    loaded = 0
    for record in store.list_records():
        try:
            engine.prime_voice(record)
            loaded += 1
        except Exception as exc:
            logger.warning("预加载音色 %r 失败，将在使用时重试: %s", record.id, exc)
    logger.info("已预加载 %d 个音色的克隆 prompt", loaded)
    return loaded


# ------------------------------------------------------------------------- schemas
class OpenTalkSynthesizeRequest(BaseModel):
    """JSON body for ``POST /synthesize`` (OpenTalking / CosyVoice contract)."""

    text: str = ""
    voice: Optional[str] = None
    zero_shot_spk_id: Optional[str] = None
    model: Optional[str] = None
    sample_rate: Optional[int] = None
    prompt_audio: Optional[str] = None
    prompt_text: Optional[str] = None
    mode: Optional[str] = None
    instruction: Optional[str] = None
    # Optional extensions (ignored by the reference contract if omitted).
    speed: Optional[float] = None
    lang: Optional[str] = None


# ---------------------------------------------------------------------------- app
def create_app(settings: Settings, engine: BaseTTSEngine) -> FastAPI:
    """Create the FastAPI application for ``engine`` and ``settings``."""
    store = build_voice_store(settings, engine)
    app = FastAPI(title="Qwen3-TTS TTS", version="1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Sample-Rate", "X-Model", "X-Audio-Sample-Rate"],
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.voice_store = store
    app.state.voice_lock = threading.Lock()

    def current_engine() -> BaseTTSEngine:
        return app.state.engine

    def current_store() -> VoiceStore:
        return app.state.voice_store

    # -------------------------------------------------------------- health/info
    @app.get("/health")
    async def health():
        eng = current_engine()
        ok = bool(eng)
        return {
            "ok": ok,
            "model": eng.model_name if ok else "",
            "models": [eng.model_name] if ok else [],
            "sampleRate": int(eng.sample_rate) if ok else 0,
            "modelType": eng.model_type if ok else "",
            "capabilities": eng.capabilities() if ok else {},
        }

    @app.get("/voices")
    async def voices():
        return _voices_payload(current_engine(), current_store())

    @app.get("/api/health")
    async def api_health():
        eng = current_engine()
        ok = bool(eng)
        return {
            "ok": ok,
            "service": "qwen3-tts",
            "models": [eng.model_name] if ok else [],
            "defaultModel": eng.model_name if ok else "",
            "modelType": eng.model_type if ok else "",
            "sampleRate": int(eng.sample_rate) if ok else 0,
            "capabilities": eng.capabilities() if ok else {},
        }

    @app.get("/api/voices")
    async def api_voices():
        return _voices_payload(current_engine(), current_store())

    # ------------------------------------------------------------------- voices
    @app.post("/voice/add")
    async def voice_add(
        name: str = Form(...),
        prompt_text: str = Form(""),
        prompt_wav: UploadFile = File(...),
        prompt_lang: str = Form(""),
        model: str = Form(""),
        x_vector_only: str = Form(""),
    ):
        eng = current_engine()
        if not eng:
            raise HTTPException(status_code=503, detail="模型未加载")
        if not eng.can_clone:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"当前模型 {eng.model_name}（{eng.model_type}）不支持上传参考音频注册音色；"
                    "请使用 Base 克隆模型，或直接使用内置音色"
                ),
            )

        safe = safe_voice_name(name)
        prompt_text = (prompt_text or "").strip()
        xvo = _parse_bool_flag(x_vector_only, default=not bool(prompt_text), field_name="x_vector_only")
        if not xvo and not prompt_text:
            raise HTTPException(
                status_code=400,
                detail="ICL 克隆模式需要 prompt_text（参考音频对应文本）；没有文本时请设置 x_vector_only=true",
            )

        data = await prompt_wav.read()
        if not data:
            raise HTTPException(status_code=400, detail="prompt_wav 为空")
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"prompt_wav 过大（{len(data)} 字节，上限 {settings.max_upload_bytes} 字节）",
            )
        lang = normalize_prompt_lang(prompt_lang, prompt_text)
        original_filename = prompt_wav.filename or ""
        try:
            await prompt_wav.close()
        except Exception:
            pass

        pending = store.write_pending(data)

        def _register() -> VoiceRecord:
            with app.state.voice_lock:
                # 1) Validate the reference and extract the clone prompt BEFORE
                #    touching an existing voice with the same name.
                prompt = eng.build_clone_prompt(str(pending), prompt_text, xvo)
                # 2) Commit files atomically, then prime the prompt cache.
                rec = store.save_user_voice(
                    safe,
                    data,
                    prompt_text=prompt_text,
                    prompt_lang=lang,
                    x_vector_only=xvo,
                    original_filename=original_filename,
                )
                fp = rec.fingerprint
                if fp is not None:
                    eng.store_prompt(rec.id, fp, prompt)
                return rec

        try:
            record = await run_in_threadpool(_register)
        except InvalidReferenceError as exc:
            raise HTTPException(status_code=400, detail=f"注册音色失败: {exc}") from exc
        except VoiceStoreError as exc:
            raise HTTPException(status_code=400, detail=f"注册音色失败: {exc}") from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("voice add failed for %r", safe)
            raise HTTPException(status_code=400, detail=f"注册音色失败: {type(exc).__name__}: {exc}") from exc
        finally:
            store.cleanup_pending(pending)

        logger.info("voice %r saved (%d bytes, lang=%s, x_vector_only=%s)", record.id, len(data), lang, xvo)
        return {
            "ok": True,
            "id": record.id,
            "model": eng.model_name,
            "prompt_lang": record.prompt_lang,
        }

    @app.post("/voice/delete")
    async def voice_delete(name: str = Form(...), model: str = Form("")):
        eng = current_engine()
        if not eng:
            raise HTTPException(status_code=503, detail="模型未加载")
        safe = safe_voice_name(name)

        def _delete() -> bool:
            with app.state.voice_lock:
                removed = store.delete_user_voice(safe)
                eng.invalidate_voice(safe)
                return removed

        try:
            await run_in_threadpool(_delete)
        except BuiltinVoiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("voice delete failed for %r", safe)
            raise HTTPException(status_code=400, detail=f"删除音色失败: {type(exc).__name__}: {exc}") from exc
        return {"ok": True, "model": eng.model_name}

    # --------------------------------------------------------------- streaming TTS
    @app.post("/tts")
    async def tts(
        tts_text: str = Form(""),
        voice: str = Form(""),
        stream: int = Form(1),
        speed: float = Form(1.0),
        model: str = Form(""),
        lang: str = Form(""),
        instruct: str = Form(""),
    ):
        """Synthesize text -> raw PCM (s16le, mono).

        ``stream=1`` (default): audio is sent segment by segment as each one is
        synthesized. ``stream=0``: wait for the whole utterance, then send once.
        ``voice`` falls back to the first available voice if empty/unknown.
        """
        eng = current_engine()
        text = (tts_text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="tts_text 不能为空")
        if not eng:
            raise HTTPException(status_code=503, detail="模型未加载")

        voice_rec = _select_voice(eng, current_store(), voice)
        qwen_lang = _resolve_language_or_400(text, lang)
        _validate_instruct_for_mode(eng, instruct)
        speed = _normalize_speed(speed)
        sr = int(eng.sample_rate)
        headers = {"X-Sample-Rate": str(sr), "X-Model": eng.model_name}

        gen = _pcm_stream(eng, text, voice_rec, speed, qwen_lang, instruct, settings.split_max_len)

        if stream:
            try:
                ok, first = await run_in_threadpool(_prefetch_first, gen)
            except Exception as exc:
                _close_quietly(gen)
                logger.exception("合成失败(流式)")
                raise HTTPException(
                    status_code=503,
                    detail=f"合成失败: {type(exc).__name__}: {exc}",
                ) from exc
            if not ok:
                _close_quietly(gen)
                raise HTTPException(status_code=503, detail=f"模型 {eng.model_name} 没有产出音频")
            return _streaming_pcm_response(first, gen, "application/octet-stream", headers)

        try:
            data = await run_in_threadpool(_collect_all, gen)
        except Exception as exc:
            logger.exception("合成失败")
            raise HTTPException(status_code=503, detail=f"合成失败: {type(exc).__name__}: {exc}") from exc
        if not data:
            raise HTTPException(status_code=503, detail=f"模型 {eng.model_name} 没有产出音频")
        return Response(content=data, media_type="application/octet-stream", headers=headers)

    @app.post("/synthesize")
    async def opentalk_synthesize(req: OpenTalkSynthesizeRequest):
        """OpenTalking contract: JSON in -> streaming raw PCM (s16le, mono)."""
        eng = current_engine()
        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text is required")
        if not eng:
            raise HTTPException(status_code=503, detail="模型未加载")

        raw = (req.zero_shot_spk_id or req.voice or "").strip()
        if raw.startswith("cosy13-"):
            raw = raw[len("cosy13-") :]
        voice_rec = _select_voice(
            eng,
            current_store(),
            raw,
            missing_status=400,
            missing_detail="no voice available",
        )
        qwen_lang = _resolve_language_or_400(text, req.lang or "")
        instruct = (req.instruction or "").strip()
        _validate_instruct_for_mode(eng, instruct)
        speed = _normalize_speed(req.speed)
        sr = int(eng.sample_rate)
        gen = _pcm_stream(eng, text, voice_rec, speed, qwen_lang, instruct, settings.split_max_len)

        try:
            ok, first = await run_in_threadpool(_prefetch_first, gen)
        except Exception as exc:
            _close_quietly(gen)
            logger.exception("synthesize 失败")
            raise HTTPException(status_code=503, detail=f"synth failed: {type(exc).__name__}: {exc}") from exc
        if not ok:
            _close_quietly(gen)
            raise HTTPException(status_code=503, detail="TTS returned no audio")

        headers = {
            "X-Audio-Sample-Rate": str(sr),
            "X-Sample-Rate": str(sr),
            "X-Model": eng.model_name,
        }
        return _streaming_pcm_response(
            first,
            gen,
            f"audio/L16; rate={sr}; channels=1",
            headers,
        )

    # --------------------------------------------------------------- JSON /api/tts
    @app.post("/api/tts")
    async def api_tts(request: Request):
        """Synthesize one utterance -> JSON with base64 WAV (non-streaming)."""
        eng = current_engine()
        data: Dict[str, Any] = {}
        ctype = (request.headers.get("content-type") or "").lower()
        try:
            if "application/json" in ctype:
                try:
                    parsed = await request.json()
                except Exception:
                    parsed = {}
                if isinstance(parsed, dict):
                    data = parsed
                else:
                    raise HTTPException(status_code=400, detail="JSON body 必须是对象")
            elif "form" in ctype:
                data = dict(await request.form())
            else:
                data = dict(request.query_params)
        except HTTPException:
            raise
        except Exception:
            data = dict(request.query_params)

        text = _as_text(data.get("text") or data.get("tts_text"))
        voice = _as_text(data.get("voice"))
        speed = _normalize_speed(data.get("speed"))
        lang = _as_text(data.get("lang") or data.get("text_lang"))
        instruct = _as_text(data.get("instruct") or data.get("instruction"))

        if not text:
            raise HTTPException(status_code=400, detail="text 不能为空")
        if len(text) > settings.max_api_text_length:
            raise HTTPException(
                status_code=400,
                detail=f"单次最多 {settings.max_api_text_length} 字，请分段合成",
            )
        if not eng:
            raise HTTPException(status_code=503, detail="模型未加载")

        voice_rec = _select_voice(eng, current_store(), voice)
        qwen_lang = _resolve_language_or_400(text, lang)
        _validate_instruct_for_mode(eng, instruct)
        sr = int(eng.sample_rate)
        gen = _pcm_stream(eng, text, voice_rec, speed, qwen_lang, instruct, settings.split_max_len)

        try:
            pcm = await run_in_threadpool(_collect_all, gen)
        except Exception as exc:
            logger.exception("api/tts 合成失败")
            raise HTTPException(status_code=503, detail=f"合成失败: {type(exc).__name__}: {exc}") from exc
        if not pcm:
            raise HTTPException(status_code=503, detail="模型没有产出音频")

        wav = pcm16_to_wav_bytes(np.frombuffer(pcm, dtype="<i2"), sr)
        return {
            "model": eng.model_name,
            "sampleRate": sr,
            "voice": voice_rec.id if voice_rec else "",
            "text": text,
            "pcmBytes": len(pcm),
            "durationSeconds": round(len(pcm) / 2 / sr, 2) if sr else 0,
            "wavBase64": base64.b64encode(wav).decode("ascii"),
        }

    # ---------------------------------------------------------------------- web UI
    @app.get("/")
    @app.get("/ui")
    async def web_index():
        if not _WEB_HTML.is_file():
            return JSONResponse(
                status_code=404,
                content={"error": "web/tts-console.html 不存在", "path": str(_WEB_HTML)},
            )
        return FileResponse(_WEB_HTML, media_type="text/html; charset=utf-8")

    return app
