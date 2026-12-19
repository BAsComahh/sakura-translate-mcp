import pytest

from sakura_translate_mcp.glossary import (
    GlossaryEntry,
    delete_glossary_entries,
    format_sakura_glossary,
    load_glossary,
    match_glossary_subset,
    upsert_glossary_entries,
)


def test_lifecycle(tmp_path):
    path = tmp_path / "g.json"
    assert load_glossary(path) == []
    path.write_text('{"凛":"凛"}', encoding="utf-8-sig")
    items, added, updated = upsert_glossary_entries(
        path,
        [
            GlossaryEntry(src="凛", dst="凜"),
            GlossaryEntry(src="凛子", dst="凜子", info="女", aliases=["Rinko"]),
        ],
    )
    assert (added, updated) == (1, 1)
    assert load_glossary(path) == items
    assert format_sakura_glossary(match_glossary_subset("凛子", items)) == "凛子->凜子 #女\n凛->凜"
    assert match_glossary_subset("rinko", items) == items[1:]
    assert match_glossary_subset("凛子", items, max_terms=1) == items[1:]
    assert delete_glossary_entries(path, ["凛", "missing"]) == (items[1:], ["凛"])
    assert load_glossary(path) == items[1:]


def test_bad_glossary_preserved(tmp_path):
    path = tmp_path / "g.json"
    path.write_text('{"entries": {}}')
    with pytest.raises(ValueError):
        upsert_glossary_entries(path, [GlossaryEntry(src="a", dst="b")])
    assert path.read_text() == '{"entries": {}}'
