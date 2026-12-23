"""Managed lifecycle for local llama-server (auto-start, conflict check, idle shutdown)."""

from __future__ import annotations

import asyncio
import atexit
import csv
import logging
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from sakura_translate_mcp.config import ServerConfig

logger = logging.getLogger("sakura_translate_mcp.lifecycle")


class ServerLifecycleError(RuntimeError):
    """Actionable error raised during llama-server startup or health verification."""


@dataclass(slots=True)
class ConflictInfo:
    """Information about another llama-server process potentially using GPU VRAM."""

    has_conflict: bool
    pids: list[int]
    busy_ports: list[int]
    detail: str


class LlamaServerManager:
    """Owns a single local llama-server subprocess with idle auto-shutdown."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = asyncio.Lock()
        self._active_requests = 0
        self._last_activity = time.monotonic()
        self._idle_task: asyncio.Task[None] | None = None

    @property
    def is_managed_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def managed_pid(self) -> int | None:
        return self._process.pid if self.is_managed_running and self._process else None

    @property
    def idle_seconds(self) -> float | None:
        if not self.is_managed_running:
            return None
        return max(0.0, time.monotonic() - self._last_activity)

    def touch(self) -> None:
        self._last_activity = time.monotonic()

    @asynccontextmanager
    async def request_guard(self) -> AsyncIterator[None]:
        """Track in-flight requests so the idle watchdog never kills active jobs."""
        self._active_requests += 1
        self.touch()
        try:
            yield
        finally:
            self._active_requests = max(0, self._active_requests - 1)
            self.touch()

    def start_watchdog(self) -> None:
        """Start background idle-timeout monitor inside the active event loop."""
        if not self.config.managed_mode or self.config.idle_timeout_seconds <= 0:
            return
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._idle_watchdog_loop())

    async def shutdown(self) -> None:
        """Stop watchdog and terminate any managed llama-server process."""
        if self._idle_task is not None and not self._idle_task.done():
            self._idle_task.cancel()
            try:
                await self._idle_task
            except asyncio.CancelledError:
                pass
        try:
            await self.stop()
        finally:
            self._sync_cleanup()

    async def _idle_watchdog_loop(self) -> None:
        check_interval = min(30.0, max(0.1, self.config.idle_timeout_seconds / 4))
        while True:
            await asyncio.sleep(check_interval)
            async with self._lock:
                if (
                    self.is_managed_running
                    and not self._active_requests
                    and (self.idle_seconds or 0) >= self.config.idle_timeout_seconds
                ):
                    logger.info("Idle timeout reached, releasing managed server.")
                    await self._terminate_locked()

    @staticmethod
    def _process_ids() -> list[int]:
        def run(*args: str) -> str:
            return subprocess.run(
                args,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=5,
                check=True,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            ).stdout

        if sys.platform == "win32":
            rows = csv.reader(
                run(
                    "tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"
                ).splitlines()
            )
            return [
                int(row[1])
                for row in rows
                if len(row) > 1 and row[0].lower() == "llama-server.exe" and row[1].isdigit()
            ]
        try:
            return [int(pid) for pid in run("pgrep", "-x", "llama-server").split()]
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 1:
                return []
        except FileNotFoundError:
            pass
        pids = []
        for line in run("ps", "-A", "-o", "pid=,comm=").splitlines():
            fields = line.split(None, 1)
            if len(fields) == 2 and Path(fields[1]).name == "llama-server":
                pids.append(int(fields[0]))
        return pids

    def port_busy(self, port: int) -> bool:
        try:
            with socket.create_connection((self.config.host, port), timeout=1):
                return True
        except OSError:
            return False

    async def _llm_port_active(self, port: int) -> bool:
        """Return True only when `port` appears to host an active local LLM server."""
        if not await asyncio.to_thread(self.port_busy, port):
            return False
        host = f"[{self.config.host}]" if ":" in self.config.host else self.config.host
        base = f"http://{host}:{port}"
        async with httpx.AsyncClient(timeout=1.5, trust_env=False) as http:
            try:
                health = await http.get(f"{base}/health")
                if health.status_code in {200, 503}:
                    payload = health.json()
                    if isinstance(payload, dict) and (
                        "status" in payload or "error" in payload
                    ):
                        return True
            except (ValueError, httpx.HTTPError):
                pass
            try:
                models = await http.get(f"{base}/v1/models")
                if models.is_success:
                    payload = models.json()
                    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                        return True
            except (ValueError, httpx.HTTPError):
                pass
        return False

    async def _detect_other_llama_servers(self) -> ConflictInfo:
        try:
            pids = [
                pid for pid in await asyncio.to_thread(self._process_ids) if pid != self.managed_pid
            ]
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("Cannot inspect local processes: %s", exc)
            pids = []
        ports = [
            p
            for p in self.config.conflict_check_ports
            if p != self.config.port and await self._llm_port_active(p)
        ]
        detail = f"Other llama-server PIDs {pids}, busy ports {ports}"
        return ConflictInfo(bool(ports or pids), pids, ports, detail)

    async def probe_health(self, *, check_conflicts: bool = True) -> dict[str, Any]:
        c = self.config
        result: dict[str, Any] = {
            "managed_mode": c.managed_mode,
            "active_model": c.active_model,
            "available_models": [m["name"] for m in c.available_models()],
            "managed_process_running": self.is_managed_running,
            "managed_pid": self.managed_pid,
            "base_url": c.base_url,
            "openai_base_url": c.openai_base_url,
            "model_alias": c.model_alias,
            "model_path": str(c.model_path),
            "model_exists": c.model_path.is_file(),
            "llama_server_path": str(c.llama_server_path),
            "llama_server_exists": c.llama_server_path.is_absolute()
            and c.llama_server_path.is_file(),
            "idle_timeout_seconds": c.idle_timeout_seconds,
            "idle_seconds": self.idle_seconds,
            "active_requests": self._active_requests,
            "healthy": False,
            "status": "unreachable",
            "models": [],
            "slots_count": None,
            "n_ctx": None,
            "latency_ms": None,
        }
        if check_conflicts and c.managed_mode:
            conflict = await self._detect_other_llama_servers()
            result["vram_conflict"] = {
                "has_conflict": conflict.has_conflict,
                "other_llama_pids": conflict.pids,
                "busy_ports": conflict.busy_ports,
                "detail": conflict.detail,
            }
            result["port_busy"] = await asyncio.to_thread(self.port_busy, c.port)

        start = time.perf_counter()
        models_url = f"{c.openai_base_url}/models"
        async with httpx.AsyncClient(timeout=3, headers=c.headers, trust_env=False) as http:
            try:
                resp = await http.get(f"{c.base_url}/health" if c.managed_mode else models_url)
                result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
                if not resp.is_success:
                    result["status"] = f"http_{resp.status_code}"
                    return result
                data = resp.json()
                if not isinstance(data, dict):
                    raise ValueError()
                result["healthy"] = (
                    data.get("status") == "ok"
                    if c.managed_mode
                    else isinstance(data.get("data"), list)
                )
                result["status"] = "ok" if result["healthy"] else "unexpected_response"
                if not result["healthy"]:
                    return result
                if c.managed_mode:
                    data = (await http.get(models_url)).json()
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    result["models"] = [m.get("id") for m in data["data"] if isinstance(m, dict)]
                if c.managed_mode:
                    slots = (await http.get(f"{c.base_url}/slots")).json()
                    if isinstance(slots, list) and slots and isinstance(slots[0], dict):
                        result.update(slots_count=len(slots), n_ctx=slots[0].get("n_ctx"))
            except (ValueError, httpx.HTTPError):
                if not result["healthy"] and self.is_managed_running:
                    result["status"] = "starting"
        return result

    def _build_launch_command(self) -> list[str]:
        return [
            str(self.config.llama_server_path),
            "-m",
            str(self.config.model_path),
            "--host",
            self.config.host,
            "--port",
            str(self.config.port),
            "--alias",
            self.config.model_alias,
            *(["--device", self.config.device] if self.config.device.strip() else []),
            "--fit",
            "off",
            "--gpu-layers",
            "all",
            "--ctx-size",
            str(self.config.ctx_size),
            "--parallel",
            str(self.config.parallel_slots),
            "--flash-attn",
            "on",
            "--cache-type-k",
            self.config.kv_cache_type,
            "--cache-type-v",
            self.config.kv_cache_type,
            "--batch-size",
            str(self.config.batch_size),
            "--ubatch-size",
            str(self.config.ubatch_size),
            "--threads",
            str(self.config.threads),
            "--cache-prompt",
            *(["--reasoning", "off"] if self.config.disable_reasoning else []),
            "--no-context-shift",
            "--no-mmproj",
            "--no-warmup",
            *self.config.extra_args,
        ]

    async def start(self, *, ignore_vram_conflict: bool = False) -> dict[str, Any]:
        async with self._lock:
            c = self.config
            if not c.managed_mode or self.is_managed_running:
                health = await self.probe_health(check_conflicts=False)
                if not health["healthy"]:
                    raise ServerLifecycleError(
                        f"Endpoint {c.openai_base_url} reports {health['status']}. Check the server, /models, and API key."
                    )
                self.touch()
                return health

            if not c.llama_server_path.is_absolute() or not c.llama_server_path.is_file():
                raise ServerLifecycleError(
                    "Set SAKURA_TRANSLATE_LLAMA_SERVER to an executable or put llama-server on PATH."
                )
            if not c.model_path.is_file():
                raise ServerLifecycleError(
                    f"Missing {c.model_path}. Run sakura-translate-mcp download or set SAKURA_TRANSLATE_MODEL_PATH."
                )
            if await asyncio.to_thread(self.port_busy, c.port):
                raise ServerLifecycleError(
                    f"Port {c.port} is in use. Change port or configure base_url for an existing endpoint."
                )
            if not ignore_vram_conflict:
                conflict = await self._detect_other_llama_servers()
                if conflict.has_conflict:
                    raise ServerLifecycleError(
                        f"Possible VRAM conflict. {conflict.detail}. Free GPU memory or use ignore_vram_conflict=true after checking capacity."
                    )

            self._sync_cleanup()
            c.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = c.log_dir / "llama-server.log"
            with log_path.open("ab") as log:
                self._process = subprocess.Popen(
                    self._build_launch_command(),
                    cwd=c.llama_server_path.parent,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                )
            atexit.register(self._sync_cleanup)
            started = time.monotonic()
            ready = False
            try:
                async with asyncio.timeout(c.startup_timeout_seconds):
                    while self.is_managed_running:
                        health = await self.probe_health(check_conflicts=False)
                        if health["healthy"] and self.is_managed_running:
                            self.touch()
                            self.start_watchdog()
                            health["startup_seconds"] = round(time.monotonic() - started, 2)
                            ready = True
                            return health
                        await asyncio.sleep(0.5)
                    raise ServerLifecycleError(
                        f"llama-server exited during startup. Check {log_path}."
                    )
            except TimeoutError as exc:
                raise ServerLifecycleError(
                    f"Startup timed out after {c.startup_timeout_seconds}s. Check {log_path}."
                ) from exc
            finally:
                if not ready:
                    self._sync_cleanup()

    async def ensure_running(self) -> None:
        if not self.config.managed_mode:
            return
        async with self._lock:
            if self.is_managed_running:
                self.touch()
                return
        if not self.config.auto_start:
            raise ServerLifecycleError("Auto-start disabled. Call translate_server_start first.")
        await self.start()

    @staticmethod
    def _backend_signature(c: ServerConfig) -> tuple[Any, ...]:
        return (
            c.managed_mode,
            c.external_base_url,
            c.api_key,
            str(c.model_path) if c.managed_mode else None,
            c.model_alias,
            c.host,
            c.port,
            c.device,
            c.ctx_size,
            c.parallel_slots,
            c.threads,
            c.batch_size,
            c.ubatch_size,
            c.kv_cache_type,
            c.disable_reasoning,
            tuple(c.extra_args),
        )

    async def switch_config(self, new_config: ServerConfig) -> bool:
        """Switch to a new model/backend config, stopping any old managed server if changed.

        Returns True when the underlying server backend changed (and the old managed
        subprocess was stopped if running).
        """
        async with self._lock:
            changed = self._backend_signature(self.config) != self._backend_signature(new_config)
            if changed and self.is_managed_running:
                logger.info(
                    "Stopping managed server %r before switching to %r.",
                    self.config.active_model or self.config.model_alias,
                    new_config.active_model or new_config.model_alias,
                )
                await self._terminate_locked()
            self.config = new_config
            if new_config.managed_mode and new_config.idle_timeout_seconds > 0:
                self.start_watchdog()
            return changed

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            if not self.config.managed_mode:
                return {"stopped": False, "reason": "External server is owned by the user."}
            pid = self.managed_pid
            await self._terminate_locked()
            return {"stopped": True, "was_running": pid is not None, "pid": pid}

    async def _terminate_locked(self) -> None:
        if self._process is not None:
            # Cancellation must not release the lock while the cleanup thread still
            # owns the process; it could otherwise clear a newly started child.
            cleanup = asyncio.create_task(asyncio.to_thread(self._sync_cleanup))
            cancelled = False
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    cancelled = True
            cleanup.result()
            if cancelled:
                raise asyncio.CancelledError

    def _sync_cleanup(self) -> None:
        proc = self._process
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
        self._process = None
        atexit.unregister(self._sync_cleanup)
