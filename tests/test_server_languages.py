import pytest

from faster_qwen3_tts.server.languages import (
    UnsupportedLanguageError,
    detect_prompt_lang,
    detect_qwen_language,
    normalize_language,
    normalize_prompt_lang,
    resolve_language,
)


@pytest.mark.parametrize(
    "alias, expected",
    [
        ("zh", "Chinese"),
        ("all_zh", "Chinese"),
        ("Chinese", "Chinese"),
        ("zh-CN", "Chinese"),
        ("yue", "Chinese"),
        ("en", "English"),
        ("all_en", "English"),
        ("English", "English"),
        ("ja", "Japanese"),
        ("all_ja", "Japanese"),
        ("jp", "Japanese"),
        ("ko", "Korean"),
        ("all_ko", "Korean"),
        ("kr", "Korean"),
        ("de", "German"),
        ("fr", "French"),
        ("ru", "Russian"),
        ("pt", "Portuguese"),
        ("es", "Spanish"),
        ("it", "Italian"),
        ("auto", "Auto"),
        ("AUTO", "Auto"),
        ("  zh  ", "Chinese"),
    ],
)
def test_gpt_sovits_style_aliases_map_to_qwen_language_names(alias, expected):
    assert normalize_language(alias) == expected
    assert resolve_language("ignored", alias) == expected


def test_empty_and_unknown_aliases_are_none():
    assert normalize_language("") is None
    assert normalize_language(None) is None
    assert normalize_language("klingon") is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("你好，世界", "Chinese"),
        ("Hello world", "English"),
        ("こんにちは世界", "Japanese"),  # kana wins over Han characters
        ("안녕하세요", "Korean"),
        ("Привет мир", "Russian"),
        ("你好 Hello 123", "Chinese"),
        ("12345 !!!", "Auto"),
        ("", "Auto"),
        ("Café déjà vu", "English"),
    ],
)
def test_script_based_qwen_language_detection(text, expected):
    assert detect_qwen_language(text) == expected
    assert resolve_language(text) == expected


def test_explicit_override_wins_over_detection():
    assert resolve_language("你好", "en") == "English"
    assert resolve_language("Hello", "zh") == "Chinese"
    assert resolve_language("随便什么文本", "auto") == "Auto"


def test_unknown_explicit_language_raises_with_supported_list():
    with pytest.raises(UnsupportedLanguageError) as excinfo:
        resolve_language("你好", "xx")
    message = str(excinfo.value)
    assert "xx" in message
    assert "Chinese" in message


@pytest.mark.parametrize(
    "text, expected",
    [
        ("你好", "zh"),
        ("こんにちは", "ja"),
        ("안녕하세요", "ko"),
        ("Привет", "ru"),
        ("Hello", "en"),
        ("", "en"),
    ],
)
def test_prompt_lang_detection(text, expected):
    assert detect_prompt_lang(text) == expected


def test_normalize_prompt_lang_keeps_explicit_and_defaults_to_zh_without_text():
    assert normalize_prompt_lang("ZH", "hello") == "ZH"
    assert normalize_prompt_lang("", "你好") == "zh"
    assert normalize_prompt_lang("", "Hello") == "en"
    assert normalize_prompt_lang("", "") == "zh"
    assert normalize_prompt_lang(None, "こんにちは") == "ja"
