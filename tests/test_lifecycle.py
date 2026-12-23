import asyncio
import json
import socket
import subprocess
import sys
import threading
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from sakura_translate_mcp.config import ServerConfig
from sakura_translate_mcp.lifecycle import LlamaServerManager, ServerLifecycleError


@pytest.fixture
def managed(tmp_path, monkeypatch):
    binary = tmp_path / "server"
    model = tmp_path / "model"
    binary.touch()
    model.touch()
    manager = LlamaServerManager(
        ServerConfig(
            llama_server_path=binary,
            model_path=model,
            log_dir=tmp_path,
            conflict_check_ports=[8123],
        )
    )
    monkeypatch.setattr(manager, "port_busy", lambda p: False)
    monkeypatch.setattr(manager, "_llm_port_active", AsyncMock(return_value=False))
    monkeypatch.setattr(manager, "_process_ids", lambda: [])
    monkeypatch.setattr(manager, "probe_health", AsyncMock(return_value={"healthy": True}))
    proc = Mock(pid=42)
    proc.poll.return_value = None
    proc.terminate.side_effect = lambda: setattr(proc.poll, "return_value", 0)
    popen = Mock(return_value=proc)
    monkeypatch.setattr(subprocess, "Popen", popen)
    return manager, popen


def test_launch_options(managed):
    manager, _ = managed
    manager.config.disable_reasoning = False
    cmd = manager._build_launch_command()
    assert "--device" not in cmd and "--reasoning" not in cmd
    manager.config.device = "CUDA0"
    manager.config.disable_reasoning = True
    manager.config.extra_args = ["--foo", "bar"]
    cmd = manager._build_launch_command()
    assert cmd[cmd.index("--device") + 1] == "CUDA0"
    assert cmd[cmd.index("--reasoning") + 1] == "off"
    assert cmd[-2:] == ["--foo", "bar"]


async def test_start_stop(managed):
    manager, popen = managed
    manager.config.auto_start = False
    with pytest.raises(ServerLifecycleError, match="Auto-start"):
        await manager.ensure_running()
    popen.assert_not_called()
    await manager.start()
    await manager.start()
    popen.assert_called_once()
    assert manager.managed_pid == 42
    await manager.shutdown()
    assert not manager.is_managed_running and not (await manager.stop())["was_running"]
    popen.return_value.terminate.assert_called_once()


async def test_lazy_idle(managed):
    manager, popen = managed
    manager.config.idle_timeout_seconds = 0.04
    async with manager.request_guard():
        await asyncio.gather(manager.ensure_running(), manager.ensure_running())
        await asyncio.sleep(0.15)
        assert manager.is_managed_running
    async with asyncio.timeout(3):
        while manager.is_managed_running:
            await asyncio.sleep(0.05)
    await manager.shutdown()
    popen.assert_called_once()
    popen.return_value.terminate.assert_called_once()


async def test_conflict(managed, monkeypatch):
    manager, popen = managed
    monkeypatch.setattr(manager, "_process_ids", lambda: [123])
    monkeypatch.setattr(manager, "_llm_port_active", AsyncMock(side_effect=lambda p: p == 8123))
    with pytest.raises(ServerLifecycleError, match="123.*8123"):
        await manager.start()
    monkeypatch.setattr(manager, "port_busy", lambda p: True)
    with pytest.raises(ServerLifecycleError, match="in use"):
        await manager.start(ignore_vram_conflict=True)
    popen.assert_not_called()
    await manager.shutdown()


async def test_non_llm_port_not_flagged_as_vram_conflict(tmp_path, monkeypatch):
    manager = LlamaServerManager(ServerConfig(log_dir=tmp_path, conflict_check_ports=[8080]))
    monkeypatch.setattr(manager, "port_busy", lambda p: p == 8080)
    monkeypatch.setattr(manager, "_process_ids", lambda: [])

    def non_llm_handler(request):
        return httpx.Response(404, text="not found")

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(**kw, transport=httpx.MockTransport(non_llm_handler)),
    )
    conflict = await manager._detect_other_llama_servers()
    assert not conflict.has_conflict
    assert conflict.busy_ports == []

    def llm_handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(**kw, transport=httpx.MockTransport(llm_handler)),
    )
    conflict2 = await manager._detect_other_llama_servers()
    assert conflict2.has_conflict
    assert conflict2.busy_ports == [8080]


async def test_start_timeout(managed, monkeypatch):
    manager, popen = managed
    manager.config.startup_timeout_seconds = 0.05
    monkeypatch.setattr(manager, "probe_health", AsyncMock(return_value={"healthy": False}))
    with pytest.raises(ServerLifecycleError, match="timed out"):
        await manager.start()
    popen.return_value.terminate.assert_called_once()
    assert not manager.is_managed_running


@pytest.mark.parametrize(
    "platform,stdout",
    [("win32", '"llama-server.exe","101","Console"'), ("linux", "101\n"), ("darwin", "101\n")],
)
def test_process_commands(platform, stdout, monkeypatch):
    monkeypatch.setattr("sys.platform", platform)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    run = Mock(return_value=Mock(stdout=stdout))
    monkeypatch.setattr(subprocess, "run", run)
    assert LlamaServerManager._process_ids() == [101]
    assert run.call_args.args[0][0] == ("tasklist" if platform == "win32" else "pgrep")


def test_ps_fallback(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(
        subprocess,
        "run",
        Mock(side_effect=[FileNotFoundError(), Mock(stdout="  12 /bin/llama-server\n13 vim")]),
    )
    assert LlamaServerManager._process_ids() == [12]


async def test_external(monkeypatch, engine):
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer fake-key"
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "model"}]})
        assert json.loads(request.content)["messages"][0]["role"] == "system"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "<think>secret</think><translation>你好</translation>"}}
                ]
            },
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(**kw, transport=httpx.MockTransport(handler))
    )
    engine.config.default_prompt_profile = "generic"
    manager = engine.lifecycle
    assert (await manager.start())["models"] == ["model"]
    assert (await engine.translate_one("こんにちは")).translated == "你好"
    assert [r.url.path for r in requests] == ["/v1/models", "/v1/chat/completions"]
    assert not (await manager.stop())["stopped"]


async def test_real_child_shutdown(tmp_path, monkeypatch):
    """Exercise actual OS handles and readiness without a model or GPU."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    # A Windows venv executable is a launcher that may spawn a second interpreter.
    # Exercise the actual server executable directly, as with llama-server.
    executable = (
        getattr(sys, "_base_executable", sys.executable)
        if sys.platform == "win32"
        else sys.executable
    )
    model = tmp_path / "dummy.gguf"
    model.touch()
    config = ServerConfig(
        llama_server_path=executable,
        model_path=model,
        log_dir=tmp_path,
        port=port,
        conflict_check_ports=[],
        startup_timeout_seconds=12,
    )
    manager = LlamaServerManager(config)
    dummy = tmp_path / "fake_backend.py"
    dummy.write_text(
        """
from http.server import BaseHTTPRequestHandler,HTTPServer
import sys,json
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = {"/health":{"status":"ok"},"/v1/models":{"data":[{"id":"mock"}]},"/slots":[{"n_ctx":2048}]}[self.path]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())
with HTTPServer(("127.0.0.1",int(sys.argv[1])),Handler) as server:
    server.timeout=15
    for _ in range(4):
        server.handle_request()
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        manager, "_build_launch_command", lambda: [executable, str(dummy), str(port)]
    )
    monkeypatch.setattr(manager, "_process_ids", lambda: [])
    try:
        health = await manager.start()
        child = manager._process
        assert child is not None and child.poll() is None
        assert health["healthy"] and health["models"] == ["mock"]
        assert health["slots_count"] == 1 and health["n_ctx"] == 2048
    finally:
        await manager.shutdown()
    assert child.poll() is not None
    assert not await asyncio.to_thread(manager.port_busy, port)
    (tmp_path / "llama-server.log").rename(tmp_path / "closed.log")


async def test_cancelled_stop_waits_for_owned_child_cleanup(managed, monkeypatch):
    manager, _ = managed
    await manager.start()
    original = manager._sync_cleanup
    entered = threading.Event()
    release = threading.Event()

    def delayed_cleanup():
        entered.set()
        assert release.wait(timeout=3)
        original()

    monkeypatch.setattr(manager, "_sync_cleanup", delayed_cleanup)
    stop_task = asyncio.create_task(manager.stop())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        stop_task.cancel()
        await asyncio.sleep(0)
        assert not stop_task.done() and manager._lock.locked()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await stop_task
        assert not manager.is_managed_running and not manager._lock.locked()
    finally:
        release.set()
        await manager.shutdown()
