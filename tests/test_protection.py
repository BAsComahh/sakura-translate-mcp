import re
from unittest.mock import AsyncMock

import httpx
import pytest

from sakura_translate_mcp.client import OutputLengthError
from sakura_translate_mcp.protection import (
    check_translation_quality,
    extract_placeholders,
    protect_with_sentinels,
    restore_sentinels,
    strip_thinking,
    strip_xml_wrapper,
)


@pytest.mark.parametrize(
    ("profile", "codes"),
    [
        ("rpgmaker", r"\N[1] \C[1] \! \{ \} \c[add8e6] \n \t \V[12] \G"),
        ("printf", "%s %03d %% %1$s %.2f %@ %1$@"),
        ("braces", "{0} {player} {{name}} {hp:d}"),
        (
            "richtext",
            r"<color=#ff4444> </color> <c.yellow> <00:01:02.345> {\an8} {\pos(10,20)} <br/> [b] [/b]",
        ),
    ],
)
def test_profiles(profile, codes):
    expected = codes.split()
    assert extract_placeholders(codes, profile) == expected
    assert extract_placeholders(codes) == expected
    assert extract_placeholders(codes, "none") == []
    protected, mapping = protect_with_sentinels(codes)
    assert protected.startswith("⟦P0⟧")
    assert restore_sentinels(protected, mapping) == (codes, [])


def test_custom():
    assert extract_placeholders("a #42 %s", "none", [r"#\d+"]) == ["#42"]
    with pytest.raises(re.error):
        extract_placeholders("val", "auto", ["("])
    with pytest.raises(ValueError):
        extract_placeholders("val", "auto", [".*"])
    assert protect_with_sentinels("⟦P0⟧{var}")[0] == "⟦P0⟧⟦P1⟧"


@pytest.mark.parametrize(
    ("source", "dst", "issue"),
    [
        ("hi", " ", "empty_translation"),
        ("hi%s", "%s", "empty_translation"),
        ("a\nb", "a b", "line_count_mismatch"),
        ("a", "hello" * 6, "repetition_degradation"),
        ("こんにちは", "こんにちは", "residual_japanese_kana"),
        (r"\N[1]a", r"\N[2]b", "missing_placeholders"),
        ("{a}{b}", "{b}{a}", "placeholder_order_changed"),
        ("a", "⟦P0⟧", "unrestored_sentinel_token"),
        ("%d%d", "%d", "missing_placeholders"),
        ("abcdefghijkl", "a", "length_too_short"),
    ],
)
def test_quality(source, dst, issue):
    q = check_translation_quality(source, dst, check_line_count=True)
    assert not q.ok and any(issue in i for i in q.issues)


def test_glossary_ratio():
    term = "アリスお姉ちゃんとミカちゃん"
    q = check_translation_quality(term, term, allowed_target_terms=[term])
    assert q.ok and q.length_ratio == 1 and q.kana_ratio == 0


def test_thinking():
    assert strip_thinking("<think>secret</think>\n翻译") == ("翻译", True)
    assert strip_thinking("<think>hidden") == ("", True)
    assert strip_xml_wrapper("<translation>&lt;b&gt;正文&lt;/b&gt;</translation>") == "<b>正文</b>"


@pytest.mark.parametrize("text", ["", " \n", r"\c[add8e6]？", r"\N[1]\!", "……", "<b>?</b>", "%s"])
async def test_skip(engine, monkeypatch, text):
    chat = AsyncMock()
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    result = await engine.translate_one(text)
    assert result.translated == text and result.attempts == 0
    chat.assert_not_called()


async def test_retry_and_cache(engine, monkeypatch):
    chat = AsyncMock(side_effect=["欢迎", "⟦P0⟧欢迎", "欢迎"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    text = r"\N[1]ようこそ"
    r = await engine.translate_one(text)
    assert r.status == "repaired" and r.used_sentinels and r.translated == r"\N[1]欢迎"
    assert "⟦P0⟧" in chat.await_args.args[0][-1]["content"]
    assert (await engine.translate_one(text)).from_cache
    assert not (await engine.translate_one(text, placeholder_profile="none")).from_cache


@pytest.mark.parametrize("invalid", ["中文", "你好\n%s早上好"])
async def test_packed_fallback(engine, monkeypatch, invalid):
    chat = AsyncMock(side_effect=[invalid, "%s你好", "早上好"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    items = [
        {"id": 1, "text": "%sこんにちは"},
        {"id": 2, "text": "おはよう"},
        {"id": 3, "text": "？"},
    ]
    results = await engine.translate_batch(items, mode="packed")
    assert [r["translated"] for r in results] == ["%s你好", "早上好", "？"]
    assert chat.await_count == 3


async def test_pack_success(engine, monkeypatch):
    chat = AsyncMock(return_value="你好\n早上好")
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    items = [{"id": "a", "text": "こんにちは"}, {"id": "b", "text": "おはよう"}]
    for cached in (False, True):
        results = await engine.translate_batch(items, mode="packed")
        assert [(r["id"], r["translated"], r["from_cache"]) for r in results] == [
            ("a", "你好", cached),
            ("b", "早上好", cached),
        ]
    chat.assert_awaited_once()


@pytest.mark.parametrize("source_lang", ["en", "en-US", "en_GB"])
def test_unchanged_english_validation(source_lang):
    english = "%s Press the button to open the quest book."
    quality = check_translation_quality(
        english, f" {english} ", source_lang=source_lang, target_lang="zh-CN"
    )
    assert not quality.ok and "unchanged_english" in quality.issues

    assert check_translation_quality(
        english, english, source_lang=source_lang, target_lang="en-GB"
    ).ok
    assert check_translation_quality(
        "Minecraft",
        "Minecraft",
        source_lang=source_lang,
        target_lang="zh-CN",
        allowed_target_terms=["Minecraft"],
    ).ok


@pytest.mark.parametrize("text,target_lang", [
    ("Minecraft", "zh-CN"),
    ("FPS", "zh-CN"),
    ("USB-C", "zh-CN"),
    ("Microsoft Visual Studio", "zh-CN"),
    ("The Lord of the Rings", "zh-CN"),
    ("OK", "fr"),
    ("Open the quest book.", "en-GB"),
    ("Open the quest book.", "fr"),
])
def test_unchanged_english_keeps_possible_intentional_text(text, target_lang):
    assert check_translation_quality(text, text, source_lang="en", target_lang=target_lang).ok


@pytest.mark.parametrize("text,target_lang", [
    ("Open the quest book", "zh-CN"),
    ("Welcome to your island!", "zh-Hans"),
    ("Press the button now.", "zh-TW"),
])
def test_unchanged_english_flags_clear_prose(text, target_lang):
    result = check_translation_quality(text, text, source_lang="en", target_lang=target_lang)
    assert not result.ok and "unchanged_english" in result.issues


async def test_unchanged_english_is_not_cached(engine, monkeypatch):
    source = "Welcome to your island!"
    chat = AsyncMock(side_effect=[source, "欢迎来到你的岛屿！"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    monkeypatch.setattr(engine.store, "make_cache_key", lambda **kwargs: "english")
    options = {"source_lang": "en", "target_lang": "zh-CN", "prompt_profile": "generic", "max_retries": 0}

    rejected = await engine.translate_one(source, **options)
    assert rejected.status == "needs_review"
    assert "unchanged_english" in rejected.quality.issues
    assert engine.store.get_translation("english") is None

    updated = await engine.translate_one(source, **options)
    assert updated.status == "ok" and not updated.from_cache
    assert (await engine.translate_one(source, **options)).from_cache
    assert chat.await_count == 2


async def test_packed_cache_ignores_an_unchanged_english_line(engine, monkeypatch):
    source = "Welcome to your island!"
    other_source = "Open the quest book."
    joined_source = f"{source}\n{other_source}"
    copied_pack = f"{source}\n打开任务书。"
    corrected_pack = "欢迎来到你的岛屿！\n打开任务书。"
    chat = AsyncMock(return_value=corrected_pack)
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    monkeypatch.setattr(engine.store, "make_cache_key", lambda **kwargs: "legacy-pack")
    engine.store.put_translation(
        cache_key="legacy-pack",
        source_text=joined_source,
        translated_text=copied_pack,
        status="ok",
        issues=[],
        model_alias=engine.config.model_alias,
    )
    items = [{"id": 1, "text": source}, {"id": 2, "text": other_source}]
    options = {"mode": "packed", "source_lang": "en", "target_lang": "zh-CN", "prompt_profile": "generic"}

    results = await engine.translate_batch(items, **options)
    assert [r["translated"] for r in results] == corrected_pack.splitlines()
    assert not any(r["from_cache"] for r in results)
    assert all(r["from_cache"] for r in await engine.translate_batch(items, **options))
    chat.assert_awaited_once()


async def test_cache_options(engine, monkeypatch):
    from sakura_translate_mcp.prompts import ContextPair

    chat = AsyncMock(return_value="hello")
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    for options in [
        {},
        {"style_note": "formal"},
        {"prompt_profile": "generic"},
        {"context_pairs": [ContextPair(src="ab", dst="cd")]},
        {"custom_placeholder_patterns": ["ABC"]},
        {"check_line_count": False},
    ]:
        assert not (await engine.translate_one("hi", **options)).from_cache
        assert (await engine.translate_one("hi", **options)).from_cache
    engine.config.model_alias = "changed"
    assert not (await engine.translate_one("hi")).from_cache


def test_short_repetition():
    assert not check_translation_quality("hi", "哈" * 16).ok


async def test_packed_length_fallback_and_cache(engine, monkeypatch):
    chat = AsyncMock(side_effect=[OutputLengthError("length"), "你好", "再见"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    items = [{"id": 1, "text": "hello"}, {"id": 2, "text": "bye"}]
    results = await engine.translate_batch(items, mode="packed")
    assert [r["translated"] for r in results] == ["你好", "再见"]
    assert chat.await_count == 3
    result = await engine.translate_one("hello")
    assert result.translated == "你好" and result.from_cache
    assert chat.await_count == 3


@pytest.mark.parametrize(("statuses", "expected_calls", "raises"), [
    ([503, 429, 200], 3, False),
    ([503, 503, 503], 3, True),
    ([401], 1, True),
    ([400], 1, True),
])
async def test_transport_retry_bounded(engine, monkeypatch, statuses, expected_calls, raises):
    requests = []

    def handler(request):
        status = statuses[len(requests)]
        requests.append(request)
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(200, json={"choices": [{"message": {"content": "你好"}}]})

    engine._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("sakura_translate_mcp.client.asyncio.sleep", AsyncMock())
    if raises:
        with pytest.raises(httpx.HTTPStatusError):
            await engine.translate_one("hello")
    else:
        assert (await engine.translate_one("hello")).translated == "你好"
    assert len(requests) == expected_calls


async def test_transport_timeout_and_finish_length(engine, monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            raise httpx.ReadTimeout("test timeout", request=request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "partial"}, "finish_reason": "length"}]},
        )

    engine._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("sakura_translate_mcp.client.asyncio.sleep", AsyncMock())
    with pytest.raises(OutputLengthError):
        await engine.translate_one("long")
    assert len(requests) == 2


async def test_native_language_validation_before_cache_and_model(engine, monkeypatch):
    chat = AsyncMock(return_value="你好")
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    with pytest.raises(ValueError, match="generic"):
        await engine.translate_one("hello", source_lang="en")
    with pytest.raises(ValueError, match="generic"):
        await engine.translate_one("…", target_lang="zh-TW")
    chat.assert_not_called()
    assert (await engine.translate_one("hello", source_lang="en", prompt_profile="generic")).status == "ok"
    assert (await engine.translate_one("こんにちは", source_lang="ja_JP", target_lang="zh_Hans_CN")).status == "ok"
    assert (await engine.translate_one("こんにちは", source_lang="jpn")).from_cache
    chat.return_value = "カタカナ"
    result = await engine.translate_one("おはよう", source_lang="jpn", max_retries=0)
    assert result.status == "needs_review"
    assert any("residual_japanese_kana" in issue for issue in result.quality.issues)
