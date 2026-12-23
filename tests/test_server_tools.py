import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest

from sakura_translate_mcp import server as s
from sakura_translate_mcp.config import ModelProfile, ServerConfig


@pytest.fixture
def ctx(engine):
    state = s.AppState(engine.config, engine.lifecycle, engine.store, engine)
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


async def test_registration():
    assert s.mcp.name == "sakura_translate_mcp"
    tools = {t.name.removeprefix("translate_"): t for t in await s.mcp.list_tools()}
    assert set(tools) == {
        "list_models",
        "health",
        "server_start",
        "server_stop",
        "text",
        "batch",
        "file",
        "job_status",
        "glossary_get",
        "glossary_upsert",
        "glossary_delete",
    }
    for name, t in tools.items():
        assert t.annotations.read_only_hint == (
            name in {"list_models", "health", "glossary_get", "job_status"}
        )
        assert t.annotations.destructive_hint == (
            name in {"file", "glossary_delete", "glossary_upsert"}
        )
        assert t.annotations.open_world_hint == (
            name in {"health", "server_start", "text", "batch", "file"}
        )
        assert t.annotations.idempotent_hint == (name not in {"text", "batch", "file"})
        assert list(t.input_schema["properties"]) == ["params"]


async def test_tool_calls(ctx):
    models = json.loads(await s.translate_list_models(s.ListModelsInput(), ctx))
    assert models["count"] == 1 and models["models"][0]["active"] is True
    assert (
        await s.translate_text(s.TranslateTextInput(text="?", response_format="markdown"), ctx)
    ).startswith("# Translation")
    result = json.loads(
        await s.translate_batch(s.TranslateBatchInput(items=[{"id": "x", "text": "…"}]), ctx)
    )
    assert result["items"][0]["id"] == "x" and result["flagged_items"] == []
    opts = {"glossary_path": "test.json"}
    await s.translate_glossary_upsert(
        s.GlossaryUpsertInput(**opts, entries=[{"src": "a", "dst": "x"}, {"src": "b", "dst": "y"}]),
        ctx,
    )
    page = json.loads(await s.translate_glossary_get(s.GlossaryGetInput(**opts, limit=1), ctx))
    assert page["total"] == 2 and page["next_offset"] == 1
    assert json.loads(
        await s.translate_glossary_delete(s.GlossaryDeleteInput(**opts, sources=["b"]), ctx)
    )["removed"] == ["b"]
    with pytest.raises(ValueError, match="not found"):
        await s.translate_job_status(s.JobStatusInput(job_id="absent"), ctx)


async def test_stdio(tmp_path):
    config = tmp_path / "stdio.toml"
    config.write_text("[backend]\nauto_start=false\n")
    requests = [
        {
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {
            "id": 3,
            "method": "tools/call",
            "params": {"name": "translate_text", "arguments": {"params": {"text": "?"}}},
        },
    ]
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "sakura_translate_mcp.cli",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "SAKURA_TRANSLATE_CONFIG": str(config)},
        limit=1024 * 1024,
    )
    results = {}
    try:
        async with asyncio.timeout(30):
            for request in requests:
                proc.stdin.write((json.dumps({"jsonrpc": "2.0", **request}) + "\n").encode())
                await proc.stdin.drain()
                if "id" in request:
                    response = json.loads(await proc.stdout.readline())
                    assert response["id"] == request["id"] and response["jsonrpc"] == "2.0"
                    results[response["id"]] = response["result"]
            proc.stdin.close()
            await proc.wait()
            assert proc.returncode == 0, await proc.stderr.read()
            assert not await proc.stdout.read()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    assert results[1]["serverInfo"]["name"] == "sakura_translate_mcp"
    assert len(results[2]["tools"]) == 11
    assert json.loads(results[3]["content"][0]["text"])["translated"] == "?"


@pytest.mark.parametrize("cancel_first", [False, True])
async def test_model_jobs_stop_and_cancel_are_serialized(ctx, monkeypatch, cancel_first):
    state = s._get_state(ctx)
    engine = state.engine
    cfg = ServerConfig(
        base_url="http://base.example.test/v1",
        models={
            "a": ModelProfile(base_url="http://a.example.test/v1", model_alias="a"),
            "b": ModelProfile(base_url="http://b.example.test/v1", model_alias="b"),
        },
    )
    engine._base_config = engine.config = state.lifecycle.config = state.config = cfg
    entered = 0
    both_entered = asyncio.Event()
    release = asyncio.Event()
    stop_calls = []

    async def fake_chat(messages, **kwargs):
        nonlocal entered
        if engine.config.model_alias == "a":
            entered += 1
            if entered == 2:
                both_entered.set()
            await release.wait()
            assert engine.config.model_alias == "a"
        else:
            assert engine.config.model_alias == "b"
        return "你好"

    async def fake_stop():
        stop_calls.append(engine.config.model_alias)
        return {"stopped": True}

    monkeypatch.setattr(engine, "_call_chat_completion", fake_chat)
    monkeypatch.setattr(state.lifecycle, "stop", fake_stop)
    async with asyncio.timeout(5):
        first = asyncio.create_task(s.translate_batch(
            s.TranslateBatchInput(
                items=[{"id": 1, "text": "first"}, {"id": 2, "text": "second"}],
                model="a",
                concurrency=2,
            ), ctx,
        ))
        await both_entered.wait()  # within-job batching is still concurrent
        stop_task = asyncio.create_task(s.translate_server_stop(s.ServerStopInput(), ctx))
        second = asyncio.create_task(s.translate_text(s.TranslateTextInput(text="third", model="b"), ctx))
        await asyncio.sleep(0)
        assert not stop_task.done() and not second.done()
        assert engine.config.model_alias == "a"
        if cancel_first:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            release.set()
            result = json.loads(await first)
            assert result["ok_count"] == 2
        await stop_task
        assert stop_calls == ["a"]
        result = json.loads(await second)
        assert result["translated"] == "你好"
        assert engine.config.model_alias == "b"
        # Restore patched stop for fixture teardown is handled by monkeypatch.
