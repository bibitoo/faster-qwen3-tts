"""Command line entry point for the Qwen3-TTS service."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .app import create_app, preload_voice_prompts
from .config import Settings
from .engine import EngineError, QwenTTSEngine

logger = logging.getLogger("qwen3_tts_server")


def prepare_qwen_import_path(qwen_src: str) -> Optional[str]:
    """Put the downloaded Qwen3-TTS source on ``sys.path`` when available.

    This lets ``python server.py`` work from a checkout without ``pip install -e``
    as long as qwen-tts' third-party dependencies (torch, transformers, ...) are
    installed in the active interpreter.
    """
    src = Path(qwen_src).expanduser()
    if not (src / "qwen_tts" / "__init__.py").is_file():
        return None
    resolved = str(src.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
    return resolved


def prepare_faster_import_path(faster_src: str) -> Optional[str]:
    """Put the downloaded faster-qwen3-tts source on ``sys.path`` when available."""
    src = Path(faster_src).expanduser()
    if not (src / "faster_qwen3_tts" / "__init__.py").is_file():
        return None
    resolved = str(src.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
    return resolved


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen3-tts-server",
        description="Qwen3-TTS 音色管理与流式语音合成服务（接口兼容 GPT-SoVITS server.py）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python server.py --port 9880 --model Qwen/Qwen3-TTS-12Hz-1.7B-Base\n"
            "  python server.py --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --model-type custom_voice\n"
            "  QWEN_TTS_MODEL=repos/models/Qwen3-TTS-12Hz-1.7B-Base python server.py --device cuda:0\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"qwen3-tts-server {__version__}")
    parser.add_argument("--host", default=settings.host, help="监听地址（默认 %(default)s）")
    parser.add_argument("--port", type=int, default=settings.port, help="监听端口（默认 %(default)s）")
    parser.add_argument(
        "--model",
        default=settings.model,
        help="Qwen3-TTS 模型 ID 或本地目录（默认 %(default)s）",
    )
    parser.add_argument(
        "--model-type",
        default=settings.model_type,
        choices=["auto", "base", "custom_voice", "voice_design"],
        help="模型类型；auto 从 checkpoint 配置自动识别（默认 %(default)s）",
    )
    parser.add_argument("--device", default=settings.device, help="推理设备，如 cuda:0 / cpu（默认自动选择）")
    parser.add_argument(
        "--backend",
        default=settings.backend,
        choices=["auto", "torch", "ggml"],
        help="faster-qwen3-tts 推理后端；auto 有 CUDA 用 torch(CUDA graph)，否则 ggml（默认 %(default)s）",
    )
    parser.add_argument(
        "--dtype",
        default=settings.dtype,
        choices=["auto", "bfloat16", "float16", "float32"],
        help="推理精度（默认 auto：GPU bfloat16/float16，CPU float32）",
    )
    parser.add_argument(
        "--attn-implementation",
        default=settings.attn_implementation,
        choices=["auto", "sdpa", "eager", "flash_attention_2"],
        help="注意力实现（默认 auto：CUDA 且有 flash-attn 时优先 flash_attention_2）",
    )
    parser.add_argument("--voice-dir", default=settings.voice_dir, help="参考音频音色目录（默认 %(default)s）")
    parser.add_argument(
        "--builtin-voices",
        default=",".join(settings.builtin_voices),
        help="Base 模式下不可删除的内置音色 id，逗号分隔（默认空）",
    )
    parser.add_argument(
        "--split-max-len",
        type=int,
        default=settings.split_max_len,
        help="流式切句的最大字符数，越小首块越快（默认 %(default)s）",
    )
    parser.add_argument(
        "--preload-voices",
        action=argparse.BooleanOptionalAction,
        default=settings.preload_voices,
        help="启动时预提取所有参考音频的克隆 prompt（默认关闭）",
    )
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=settings.warmup,
        help="启动时预热后端（Torch 后端即捕获 CUDA graph，默认关闭）",
    )
    parser.add_argument(
        "--qwen-src",
        default=settings.qwen_src,
        help="下载的 Qwen3-TTS 源码目录，自动加入 sys.path（默认 %(default)s）",
    )
    parser.add_argument(
        "--faster-src",
        default=settings.faster_src,
        help="下载的 faster-qwen3-tts 源码目录，自动加入 sys.path（默认 %(default)s）",
    )
    parser.add_argument(
        "--log-level",
        default=settings.log_level,
        choices=["debug", "info", "warning", "error"],
        help="日志级别（默认 %(default)s）",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    env_settings = Settings.from_env()
    parser = build_parser(env_settings)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    settings = Settings(
        model=args.model,
        model_type=args.model_type.lower(),
        device=args.device,
        dtype=args.dtype.lower(),
        attn_implementation=args.attn_implementation.lower(),
        backend=str(args.backend).lower(),
        host=args.host,
        port=int(args.port),
        log_level=args.log_level.lower(),
        voice_dir=args.voice_dir,
        builtin_voices=[v.strip() for v in str(args.builtin_voices or "").split(",") if v.strip()],
        split_max_len=max(8, int(args.split_max_len)),
        preload_voices=bool(args.preload_voices),
        warmup=bool(args.warmup),
        max_upload_bytes=env_settings.max_upload_bytes,
        max_api_text_length=env_settings.max_api_text_length,
        qwen_src=args.qwen_src,
        faster_src=args.faster_src,
    )

    source = prepare_qwen_import_path(settings.qwen_src)
    if source:
        logger.info("使用源码目录中的 qwen_tts: %s", source)
    else:
        logger.info("未在 %s 找到 qwen_tts 源码，使用当前环境已安装的 qwen-tts", settings.qwen_src)
    faster_source = prepare_faster_import_path(settings.faster_src)
    if faster_source:
        logger.info("使用源码目录中的 faster_qwen3_tts: %s", faster_source)
    else:
        logger.info("未在 %s 找到 faster_qwen3_tts 源码，使用当前环境已安装的 faster-qwen3-tts", settings.faster_src)

    try:
        engine = QwenTTSEngine(
            model=settings.model,
            model_type=settings.model_type,
            device=settings.device,
            dtype=settings.dtype,
            attn_implementation=settings.attn_implementation,
            backend=settings.backend,
        )
    except EngineError as exc:
        print(f"启动失败: {exc}", file=sys.stderr)
        return 1

    app = create_app(settings, engine)
    if settings.preload_voices:
        preload_voice_prompts(engine, app.state.voice_store)
    if settings.warmup:
        engine.warmup()

    logger.info(
        "Qwen3-TTS 服务启动: http://%s:%d  (模型=%s, 类型=%s, 后端=%s, 采样率=%d, 试音台=/, 文档=/docs)",
        settings.host,
        settings.port,
        engine.model_name,
        engine.model_type,
        engine.backend,
        engine.sample_rate,
    )

    try:
        import uvicorn

        uvicorn.run(
            app,
            host=settings.host,
            port=settings.port,
            log_level=settings.log_level,
            workers=1,
        )
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
    return 0
