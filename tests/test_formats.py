"""Tests for Tier-1 lossless subtitle, Markdown, and localization text formats."""

from unittest.mock import AsyncMock

import pytest

from sakura_translate_mcp.files import translate_structured_file


async def run(engine, path, out=None, **options):
    return await translate_structured_file(
        engine=engine, store=engine.store, input_path=path, output_path=out, **options
    )


@pytest.mark.parametrize("suffix", [".ass", ".ssa"])
async def test_ass_and_ssa(engine, tmp_path, monkeypatch, suffix):
    src = tmp_path / f"sub{suffix}"
    out = tmp_path / f"sub_zh{suffix}"
    content = (
        "[Script Info]\r\n"
        "Title: Demo\r\n"
        "\r\n"
        "[Events]\r\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n"
        "Comment: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,コメント行\r\n"
        r"Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\an8}こんにちは、世界\N元気？"
        "\r\n"
        r"Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,{\p1}m 0 0 l 100 0 100 100{\p0}"
        "\r\n"
        "Dialogue: 0,0:00:04.00,0:00:06.00,Default,,0,0,0,,猫, 犬\r\n"
    )
    src.write_bytes(content.encode("utf-8-sig"))

    # First call drops {\an8} to verify sentinel retry restores both {\an8} and \N
    chat = AsyncMock(side_effect=["你好世界", "⟦P0⟧你好，世界⟦P1⟧还好吗？", "猫，狗"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)

    result = await run(engine, src, out, concurrency=1)
    assert result["total_items"] == 2
    assert result["completed_items"] == 2
    raw_out = out.read_bytes()
    assert raw_out.startswith(b"\xef\xbb\xbf")
    text_out = raw_out.decode("utf-8-sig")
    assert "Comment: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,コメント行\r\n" in text_out
    assert r"{\an8}你好，世界\N还好吗？" in text_out
    assert r"{\p1}m 0 0 l 100 0 100 100{\p0}" in text_out
    assert "Dialogue: 0,0:00:04.00,0:00:06.00,Default,,0,0,0,,猫，狗\r\n" in text_out


async def test_vtt(engine, tmp_path, monkeypatch):
    src = tmp_path / "demo.vtt"
    out = tmp_path / "demo_zh.vtt"
    content = (
        "WEBVTT - Demo Track\r\n"
        "\r\n"
        "NOTE\r\n"
        "これはコメント\r\n"
        "\r\n"
        "STYLE\r\n"
        "::cue { color: yellow; }\r\n"
        "\r\n"
        "REGION\r\n"
        "id:top\r\n"
        "\r\n"
        "cue-1\r\n"
        "00:01.000 --> 00:03.500 align:start\r\n"
        "<c.yellow>猫</c>と<00:02.000>犬\r\n"
        "\r\n"
        "00:00:04.000 --> 00:00:06.000\r\n"
        "一行目\r\n"
        "二行目\r\n"
    )
    src.write_bytes(content.encode("utf-8"))
    chat = AsyncMock(side_effect=["<c.yellow>猫</c>和<00:02.000>狗", "第一行\n第二行"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)

    result = await run(engine, src, out, concurrency=1)
    assert result["total_items"] == 2
    assert result["flagged_items"] == 0
    out_text = out.read_bytes().decode("utf-8")
    assert "これはコメント" in out_text
    assert "::cue { color: yellow; }" in out_text
    assert "id:top" in out_text
    assert "<c.yellow>猫</c>和<00:02.000>狗\r\n" in out_text
    assert "第一行\r\n第二行\r\n" in out_text


async def test_markdown(engine, tmp_path, monkeypatch):
    src = tmp_path / "guide.md"
    out = tmp_path / "guide_zh.md"
    content = (
        "---\n"
        "title: Keep Frontmatter\n"
        "---\n"
        "\n"
        "# ようこそ `Sakura` へ\n"
        "\n"
        "> 引用文です\n"
        "\n"
        "- [x] [公式サイト](https://example.com/docs) を確認\n"
        "1. [詳細][ref] と <https://example.org>\n"
        "\n"
        "| 項目 | 説明 |\n"
        "| --- | :---: |\n"
        "| 攻撃力 | 敵へのダメージ |\n"
        "\n"
        "<!-- 翻訳しないコメント\n"
        "二行目 -->\n"
        "\n"
        "```python\n"
        'print("こんにちは")\n'
        "```\n"
        "\n"
        "---\n"
        "[ref]: https://example.com/ref\n"
    )
    src.write_text(content, encoding="utf-8")

    translations = {
        "ようこそ `Sakura` へ": "欢迎来到 `Sakura`",
        "引用文です": "这是引用文本",
        "[公式サイト](https://example.com/docs) を確認": "确认[官方网站](https://example.com/docs)",
        "[詳細][ref] と <https://example.org>": "[详情][ref] 与 <https://example.org>",
        "項目": "项目",
        "説明": "说明",
        "攻撃力": "攻击力",
        "敵へのダメージ": "对敌人的伤害",
    }

    async def fake_chat(messages, **_kwargs):
        user_msg = messages[-1]["content"]
        for src_text, dst_text in translations.items():
            if user_msg.endswith(src_text):
                return dst_text
        raise AssertionError(f"Unexpected prompt: {user_msg}")

    monkeypatch.setattr(engine, "_call_chat_completion", AsyncMock(side_effect=fake_chat))
    dry = await run(engine, src, dry_run=True)
    assert dry["file_format"] == "markdown"
    assert dry["total_items"] == len(translations)

    result = await run(engine, src, out, concurrency=1)
    assert result["flagged_items"] == 0
    out_text = out.read_text(encoding="utf-8")
    assert "title: Keep Frontmatter\n" in out_text
    assert "# 欢迎来到 `Sakura`\n" in out_text
    assert "> 这是引用文本\n" in out_text
    assert "- [x] 确认[官方网站](https://example.com/docs)\n" in out_text
    assert "1. [详情][ref] 与 <https://example.org>\n" in out_text
    assert "| 项目 | 说明 |\n| --- | :---: |\n| 攻击力 | 对敌人的伤害 |\n" in out_text
    assert 'print("こんにちは")' in out_text
    assert "<!-- 翻訳しないコメント\n二行目 -->" in out_text
    assert "[ref]: https://example.com/ref\n" in out_text


async def test_po(engine, tmp_path, monkeypatch):
    src = tmp_path / "messages.po"
    out = tmp_path / "messages_zh.po"
    content = (
        'msgid ""\n'
        'msgstr ""\n'
        '"Content-Type: text/plain; charset=UTF-8\\n"\n'
        "\n"
        "#: ui.c:10\n"
        'msgctxt "menu"\n'
        'msgid "設定\\"画面\\""\n'
        'msgstr ""\n'
        "\n"
        'msgid "一行目\\n"\n'
        '"二行目"\n'
        'msgstr ""\n'
        "\n"
        'msgid "%d個のアイテム"\n'
        'msgid_plural "%d個のアイテム群"\n'
        'msgstr[0] ""\n'
        'msgstr[1] ""\n'
        "\n"
        'msgid "壊れる%s"\n'
        'msgstr ""\n'
        "\n"
        '#~ msgid "古い文"\n'
        '#~ msgstr "旧文"\n'
    )
    src.write_text(content, encoding="utf-8")

    chat = AsyncMock(
        side_effect=[
            '设置"界面"',
            "第一行\n第二行",
            "%d个道具",
            "%d组道具",
            "缺失占位符",  # fails validation -> needs_review, keep msgstr "" intact
        ]
    )
    monkeypatch.setattr(engine, "_call_chat_completion", chat)

    result = await run(engine, src, out, concurrency=1, max_retries=0)
    assert result["total_items"] == 5
    assert result["flagged_items"] == 1
    out_text = out.read_text(encoding="utf-8")
    assert '"Content-Type: text/plain; charset=UTF-8\\n"' in out_text
    assert 'msgstr "设置\\"界面\\""\n' in out_text
    assert 'msgstr ""\n"第一行\\n"\n"第二行"\n' in out_text
    assert 'msgstr[0] "%d个道具"\n' in out_text
    assert 'msgstr[1] "%d组道具"\n' in out_text
    assert 'msgid "壊れる%s"\nmsgstr ""\n' in out_text
    assert '#~ msgid "古い文"\n' in out_text


async def test_ini(engine, tmp_path, monkeypatch):
    src = tmp_path / "game.ini"
    out = tmp_path / "game_zh.ini"
    content = (
        "; Top comment\n"
        "[Meta]\n"
        "version = 1.0\n"
        "\n"
        "[UI]\n"
        "# Button label\n"
        "title = 冒険の始まり\n"
        'quote = "ようこそ"\n'
        "multi = 猫;犬\n"
        'expr = "A" + "B"\n'
    )
    src.write_text(content, encoding="utf-8")
    chat = AsyncMock(side_effect=["冒险的开始", "欢迎", "猫;狗", '"A" + "B"'])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)

    result = await run(engine, src, out, exclude_keys=["Meta"], concurrency=1)
    assert result["total_items"] == 4
    out_text = out.read_text(encoding="utf-8")
    assert "version = 1.0\n" in out_text
    assert "title = 冒险的开始\n" in out_text
    assert 'quote = "欢迎"\n' in out_text
    assert "multi = 猫;狗\n" in out_text
    assert 'expr = "A" + "B"\n' in out_text
    assert "; Top comment\n" in out_text


async def test_ini_preserves_inline_comments(engine, tmp_path, monkeypatch):
    src = tmp_path / "game.ini"
    out = tmp_path / "game_zh.ini"
    content = (
        "[UI]\r\n"
        'title = "ようこそ; 桜"  ; タイトル注釈\r\n'
        "hint = 開ける;閉じる\t# ボタン一覧\r\n"
        "empty = ; 未使用\r\n"
    )
    src.write_bytes(content.encode("utf-8"))
    chat = AsyncMock(side_effect=["欢迎; 小樱", "打开;关闭", "不应翻译"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)

    result = await run(engine, src, out, concurrency=1)

    assert result["total_items"] == 2
    prompts = [call.args[0][-1]["content"] for call in chat.await_args_list]
    assert prompts[0].endswith("ようこそ; 桜")
    assert prompts[1].endswith("開ける;閉じる")
    assert out.read_bytes().decode("utf-8") == (
        "[UI]\r\n"
        'title = "欢迎; 小樱"  ; タイトル注釈\r\n'
        "hint = 打开;关闭\t# ボタン一覧\r\n"
        "empty = ; 未使用\r\n"
    )


async def test_properties(engine, tmp_path, monkeypatch):
    src = tmp_path / "messages.properties"
    out = tmp_path / "messages_zh.properties"
    content = (
        "# Comment line\n"
        "! Bang comment\n"
        "app.id = skip_me\n"
        "greeting = \\u732b\n"
        "multiline: こんにちは\\\n"
        "    世界\n"
        "spaced = 前の空白\n"
    )
    src.write_text(content, encoding="utf-8")
    chat = AsyncMock(side_effect=["猫咪", "你好世界", " 带前导空格"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)

    result = await run(engine, src, out, exclude_keys=["app.id"], concurrency=1)
    assert result["total_items"] == 3
    out_text = out.read_text(encoding="utf-8")
    assert "app.id = skip_me\n" in out_text
    assert "greeting = 猫咪\n" in out_text
    assert "multiline: 你好世界\n" in out_text
    assert r"spaced = \ 带前导空格" in out_text
    assert "# Comment line\n! Bang comment\n" in out_text

    # Re-run with overwrite=True hits SQLite cache for all 3 items
    cached_result = await run(
        engine, src, out, overwrite=True, exclude_keys=["app.id"], concurrency=1
    )
    assert cached_result["cached_items"] == 3


async def test_strings(engine, tmp_path, monkeypatch):
    src = tmp_path / "Localizable.strings"
    out = tmp_path / "Localizable_zh.strings"
    content = (
        "/* Multi-line\n"
        "   header comment */\n"
        "// Single-line comment\n"
        '"welcome" = "ようこそ、%1$@さん\\n\\U732b";\n'
        'bare_key = "設定\\"メニュー\\"";\n'
        '"skip_key" = "触らない";\n'
        '"shorthand";\n'
    )
    src.write_text(content, encoding="utf-8")
    chat = AsyncMock(side_effect=["欢迎，%1$@先生\n猫咪", '设置"菜单"'])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)

    result = await run(engine, src, out, exclude_keys=["skip_key"], concurrency=1)
    assert result["total_items"] == 2
    out_text = out.read_text(encoding="utf-8")
    assert "/* Multi-line\n   header comment */" in out_text
    assert '"welcome" = "欢迎，%1$@先生\\n猫咪";\n' in out_text
    assert 'bare_key = "设置\\"菜单\\"";\n' in out_text
    assert '"skip_key" = "触らない";\n' in out_text
    assert '"shorthand";\n' in out_text


@pytest.mark.parametrize(
    ("suffix", "content"),
    [
        (".vtt", "00:01.000 --> 00:02.000\nMissing header\n"),
        (".po", 'msgid "ok"\nmsgstr "unclosed\n'),
        (".strings", "/* unclosed comment"),
        (".strings", '"key" = "unclosed;\n'),
        (".strings", '"key" = "missing_semicolon"\n'),
    ],
)
async def test_malformed_tier1_formats(engine, tmp_path, suffix, content):
    src = tmp_path / f"bad{suffix}"
    src.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        await run(engine, src, dry_run=True)
