"""Language helpers: GPT-SoVITS-style language codes -> Qwen3-TTS language names.

GPT-SoVITS callers commonly send ``zh``, ``all_zh``, ``en``, ``ja``, ``ko`` or
``auto``. Qwen3-TTS expects English language names (``Chinese``, ``English``,
``Japanese``...). The service accepts both spellings and, when no override is
given, guesses from the text like the GPT-SoVITS reference server does.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

SUPPORTED_QWEN_LANGUAGES = (
    "Auto",
    "Chinese",
    "English",
    "German",
    "Italian",
    "Portuguese",
    "Spanish",
    "Japanese",
    "Korean",
    "French",
    "Russian",
)

_ALIASES: Dict[str, str] = {
    "auto": "Auto",
    # Chinese (Cantonese callers fall back to Chinese; dialect voices may still
    # produce a Cantonese colour through the reference audio).
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh_cn": "Chinese",
    "zh-tw": "Chinese",
    "zh_tw": "Chinese",
    "zh-hk": "Chinese",
    "zh_hk": "Chinese",
    "cmn": "Chinese",
    "chinese": "Chinese",
    "all_zh": "Chinese",
    "yue": "Chinese",
    "cantonese": "Chinese",
    # English
    "en": "English",
    "en-us": "English",
    "en_us": "English",
    "en-gb": "English",
    "en_gb": "English",
    "english": "English",
    "all_en": "English",
    # Japanese
    "ja": "Japanese",
    "jp": "Japanese",
    "japanese": "Japanese",
    "all_ja": "Japanese",
    # Korean
    "ko": "Korean",
    "kr": "Korean",
    "korean": "Korean",
    "all_ko": "Korean",
    # Other languages supported by Qwen3-TTS
    "de": "German",
    "german": "German",
    "deutsch": "German",
    "fr": "French",
    "french": "French",
    "francais": "French",
    "français": "French",
    "ru": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
}


class UnsupportedLanguageError(ValueError):
    """Raised when a caller explicitly requests an unknown language."""


def normalize_language(value: Optional[str]) -> Optional[str]:
    """Return the canonical Qwen3-TTS language name, or ``None`` if unknown."""
    key = (value or "").strip().lower()
    if not key:
        return None
    return _ALIASES.get(key)


def resolve_language(text: str, override: str = "") -> str:
    """Resolve the Qwen3-TTS ``language`` argument for ``text``.

    Priority: explicit request override > script-based detection. ``auto`` is
    passed through to Qwen3-TTS. Unknown explicit values raise
    :class:`UnsupportedLanguageError` instead of silently mispronouncing text.
    """
    forced = (override or "").strip()
    if forced:
        lang = normalize_language(forced)
        if lang is None:
            raise UnsupportedLanguageError(
                f"不支持的语言: {override!r}；可用: {', '.join(SUPPORTED_QWEN_LANGUAGES)}"
            )
        return lang
    return detect_qwen_language(text)


def detect_qwen_language(text: str) -> str:
    """Guess a Qwen3-TTS language from the script used in ``text``.

    Kana wins over Han characters because Japanese mixes both; Hangul, Han,
    Cyrillic and Latin are checked next. Digits/punctuation only -> ``Auto``.
    """
    t = text or ""
    if re.search(r"[\u3040-\u30ff\u31f0-\u31ff]", t):
        return "Japanese"
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]", t):
        return "Korean"
    if re.search(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]", t):
        return "Chinese"
    if re.search(r"[\u0400-\u04ff]", t):
        return "Russian"
    if re.search(r"[A-Za-z\u00c0-\u024f]", t):
        return "English"
    return "Auto"


def detect_prompt_lang(text: str) -> str:
    """Return a short GPT-SoVITS-style language tag for voice metadata.

    This is informational for Qwen3-TTS (reference text is tokenized directly)
    but keeps the ``prompt_lang`` contract of the GPT-SoVITS service.
    """
    t = text or ""
    if re.search(r"[\u3040-\u30ff\u31f0-\u31ff]", t):
        return "ja"
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]", t):
        return "ko"
    if re.search(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]", t):
        return "zh"
    if re.search(r"[\u0400-\u04ff]", t):
        return "ru"
    return "en"


def normalize_prompt_lang(prompt_lang: Optional[str], prompt_text: str) -> str:
    """Pick the stored ``prompt_lang`` for a registered voice."""
    lang = (prompt_lang or "").strip()
    if lang:
        return lang
    if (prompt_text or "").strip():
        return detect_prompt_lang(prompt_text)
    return "zh"
