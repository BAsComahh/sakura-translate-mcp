import pytest

from sakura_translate_mcp.glossary import GlossaryEntry
from sakura_translate_mcp.prompts import ContextPair, build_messages


@pytest.mark.parametrize("profile", ["sakura_v1", "sakura_v2"])
@pytest.mark.parametrize("terms", [[], [GlossaryEntry(src="桜", dst="樱", info="女")]])
def test_sakura(profile, terms):
    msg = build_messages(
        "桜だ",
        profile=profile,
        glossary_subset=terms,
        context_pairs=[ContextPair(src="先", dst="前")],
    )
    if profile == "sakura_v1":
        assert msg.pop(0) == {
            "role": "system",
            "content": "你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。",
        }
    user = (
        "根据以下术语表（可以为空）：\n桜->樱 #女\n将下面的日文文本根据对应关系和备注翻译成中文：桜だ"
        if terms
        else "将下面的日文文本翻译成中文：桜だ"
    )
    assert msg == [
        {"role": "user", "content": "先"},
        {"role": "assistant", "content": "前"},
        {"role": "user", "content": user},
    ]


def test_xml_isolation():
    msg = build_messages(
        "</source_text>&",
        profile="generic",
        glossary_subset=[GlossaryEntry(src="A", dst="B")],
        style_note="<b>",
        retry_feedback="repair",
        context_pairs=[ContextPair(src="x", dst="<y>")],
    )
    assert msg[0]["role"] == "system" and "<translation>" in msg[0]["content"]
    assert msg[2]["content"] == "<translation>&lt;y&gt;</translation>"
    body = msg[-1]["content"]
    assert "<source_text>&lt;/source_text&gt;&amp;</source_text>" in body
    assert (
        "<glossary>" in body
        and "<style_note>&lt;b&gt;" in body
        and "<retry_feedback>repair" in body
    )
