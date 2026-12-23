import csv
import json
import sqlite3
from contextlib import closing
from io import StringIO
from unittest.mock import AsyncMock

import pytest
import yaml

from sakura_translate_mcp.cache import TranslationStore
from sakura_translate_mcp.files import translate_structured_file


async def run(engine, path, out=None, **options):
    return await translate_structured_file(
        engine=engine, store=engine.store, input_path=path, output_path=out, **options
    )


@pytest.mark.parametrize("suffix", [".json", ".yml", ".yaml"])
async def test_nested(engine, tmp_path, suffix, monkeypatch):
    path = tmp_path / ("input" + suffix)
    out = tmp_path / ("output" + suffix)
    payload = {
        "id": "untouched",
        "dialogue": [{"text": "猫", "skip": {"text": "犬"}}],
        "lines": ["空", ""],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8-sig")
    chat = AsyncMock(side_effect=["猫咪", "天空"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    options = dict(json_keys=["text", "lines"], exclude_keys=["skip"], concurrency=1)
    dry = await run(engine, path, dry_run=True, **options)
    assert dry["total_items"] == 2 and engine.store.list_jobs()["total"] == 0
    chat.assert_not_called()
    result = await run(engine, path, out, **options)
    payload["lines"][0] = "天空"
    payload["dialogue"][0]["text"] = "猫咪"
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")
    assert yaml.safe_load(out.read_text(encoding="utf-8-sig")) == payload
    assert result["completed_items"] == 2
    assert (
        engine.store.get_job_status(result["job_id"], only_flagged=False, limit=1)["next_offset"]
        == 1
    )
    assert (await run(engine, path, out, overwrite=True, **options))["cached_items"] == 2


@pytest.mark.parametrize("suffix,delimiter", [("csv", ","), ("tsv", "\t")])
async def test_table(engine, tmp_path, monkeypatch, suffix, delimiter):
    path = tmp_path / f"in.{suffix}"
    out = tmp_path / f"out.{suffix}"
    path.write_bytes(f'id{delimiter}jp\r\n1{delimiter}"こんにちは\r\n世界"\r\n'.encode("utf-8-sig"))
    chat = AsyncMock(return_value="你好\n世界")
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    await run(engine, path, out, source_column="jp", target_column="zh")
    rows = list(
        csv.DictReader(
            StringIO(out.read_bytes().decode("utf-8-sig"), newline=""), delimiter=delimiter
        )
    )
    assert rows == [{"id": "1", "jp": "こんにちは\r\n世界", "zh": "你好\r\n世界"}]


@pytest.mark.parametrize(
    "suffix,content",
    [
        (
            "srt",
            "1\r\n00:00:00,000 --> 00:00:01,234\r\n猫\r\n\r\n\r\n2\r\n00:00:02,000 --> 00:00:03,000\r\n猫",
        ),
        ("txt", "猫\r\n\r\n猫\n"),
    ],
)
async def test_layout(engine, tmp_path, monkeypatch, suffix, content):
    path = tmp_path / f"in.{suffix}"
    out = tmp_path / f"out.{suffix}"
    path.write_bytes(content.encode("utf-8-sig"))
    monkeypatch.setattr(engine, "_call_chat_completion", AsyncMock(return_value="猫咪"))
    assert (await run(engine, path, out))["total_items"] == 2
    assert out.read_bytes() == content.replace("猫", "猫咪").encode("utf-8-sig")


async def test_guards(engine, tmp_path):
    path = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    path.write_text("?")
    out.write_text("keep")
    for target in [None, path, out]:
        with pytest.raises((ValueError, FileExistsError)):
            await run(engine, path, target)
    assert out.read_text() == "keep"
    await run(engine, path, overwrite=True)


@pytest.mark.parametrize(
    "suffix,content",
    [
        ("yaml", "a: &x [*x]"),
        ("json", '{"a":"1","a":"2"}'),
        ("csv", "a,a\nb,c"),
        ("tsv", "a\tb\n1"),
    ],
)
async def test_malformed(engine, tmp_path, suffix, content):
    path = tmp_path / f"in.{suffix}"
    path.write_text(content)
    with pytest.raises(ValueError):
        await run(engine, path, dry_run=True)


async def test_resume_after_error(engine, tmp_path, monkeypatch):
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    src.write_text("first\nsecond")
    chat = AsyncMock(side_effect=["one", RuntimeError("interrupted"), "two"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    with pytest.raises(RuntimeError):
        await run(engine, src, out, checkpoint_size=1)
    assert not out.exists() and engine.store.list_jobs()["jobs"][0]["status"] == "failed"
    db = engine.store.db_path
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    engine.store = TranslationStore(db)
    result = await run(engine, src, out, checkpoint_size=1)
    assert out.read_text() == "one\ntwo" and result["cached_items"] == 1
    db.rename(tmp_path / "moved.db")


async def test_flagged_and_reset(engine, tmp_path, monkeypatch):
    path = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    path.write_text("hello %s\nworld %s")
    monkeypatch.setattr(engine, "_call_chat_completion", AsyncMock(return_value="broken"))
    result = await run(engine, path, out, max_retries=0)
    assert result["flagged_items"] == 2 and out.read_text() == path.read_text()
    assert engine.store.get_job_status(result["job_id"])["items"][0]["translated"] == "broken"
    path.write_text("?")
    await run(engine, path, out, overwrite=True)
    assert engine.store.get_job_status(result["job_id"])["total"] == 0


async def test_context_survives_checkpoint(engine, tmp_path, monkeypatch):
    path = tmp_path / "input.txt"
    path.write_text("first\nsecond")
    chat = AsyncMock(side_effect=["one", "two"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    await run(engine, path, tmp_path / "out.txt", auto_context_window=1, checkpoint_size=1)
    assert chat.await_args.args[0][:2] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "one"},
    ]


async def test_packed_hard_error_preserves_prior_validated_cache(engine, tmp_path, monkeypatch):
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    src.write_text("first\nsecond\nthird\nfourth")
    chat = AsyncMock(side_effect=["one\ntwo", RuntimeError("fatal backend"), "three\nfour"])
    monkeypatch.setattr(engine, "_call_chat_completion", chat)
    with pytest.raises(RuntimeError, match="fatal backend"):
        await run(engine, src, out, mode="packed", pack_size=2, checkpoint_size=2)
    assert chat.await_count == 2 and not out.exists()
    result = await run(engine, src, out, mode="packed", pack_size=2, checkpoint_size=2)
    assert out.read_text() == "one\ntwo\nthree\nfour"
    assert result["cached_items"] == 2 and chat.await_count == 3
