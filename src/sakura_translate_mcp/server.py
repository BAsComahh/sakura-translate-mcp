"""MCP stdio server for local Japanese/game translation backed by llama.cpp."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import Context, MCPServer
from mcp_types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from sakura_translate_mcp.cache import TranslationStore
from sakura_translate_mcp.client import TranslationEngine
from sakura_translate_mcp.config import ServerConfig, load_config
from sakura_translate_mcp.files import translate_structured_file
from sakura_translate_mcp.glossary import (
    GlossaryEntry,
    delete_glossary_entries,
    load_glossary,
    upsert_glossary_entries,
)
from sakura_translate_mcp.lifecycle import LlamaServerManager, ServerLifecycleError
from sakura_translate_mcp.prompts import ContextPair, PromptProfile
from sakura_translate_mcp.protection import PlaceholderProfile

# IMPORTANT: stdio MCP servers MUST NEVER log to stdout.
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("sakura_translate_mcp.server")


class ResponseFormat(StrEnum):
    """Output format for tool responses."""

    JSON = "json"
    MARKDOWN = "markdown"


class BatchMode(StrEnum):
    """Execution mode for batch / file translation."""

    PARALLEL = "parallel"
    PACKED = "packed"


@dataclass
class AppState:
    """Shared server state initialized in MCP lifespan."""

    config: ServerConfig
    lifecycle: LlamaServerManager
    store: TranslationStore
    engine: TranslationEngine
    operation_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@asynccontextmanager
async def app_lifespan(_server: MCPServer[Any]) -> AsyncIterator[AppState]:
    """Initialize shared stores/managers and guarantee llama-server cleanup on exit."""
    config = load_config()
    lifecycle = LlamaServerManager(config)
    store = TranslationStore(config.cache_db_path)
    engine = TranslationEngine(config, lifecycle, store)
    lifecycle.start_watchdog()
    try:
        yield AppState(
            config=config,
            lifecycle=lifecycle,
            store=store,
            engine=engine,
        )
    finally:
        try:
            await engine.close()
        finally:
            await lifecycle.shutdown()


mcp = MCPServer("sakura_translate_mcp", lifespan=app_lifespan)


def _get_state(ctx: Context) -> AppState:
    state = ctx.request_context.lifespan_context
    assert isinstance(state, AppState)
    return state


def _format_error(exc: Exception) -> str:
    if isinstance(exc, ServerLifecycleError):
        return f"Error: {exc}"
    if isinstance(exc, httpx.HTTPStatusError):
        return (
            f"Error: Local LLM endpoint returned HTTP {exc.response.status_code}. "
            "Check translate_health, the configured model_alias, API key and backend logs."
        )
    if isinstance(exc, httpx.TimeoutException):
        return (
            "Error: Local LLM request timed out. Try smaller batch/pack sizes, "
            "check translate_health, or increase SAKURA_TRANSLATE_REQUEST_TIMEOUT."
        )
    if isinstance(exc, httpx.ConnectError):
        return (
            "Error: Cannot connect to local llama-server. "
            "Call translate_server_start or verify SAKURA_TRANSLATE_BASE_URL."
        )
    if isinstance(exc, (FileNotFoundError, ValueError)):
        return f"Error: {exc}"
    return f"Error ({type(exc).__name__}): {exc}"


def _resolve_glossary_entries(
    inline_entries: list[GlossaryEntry] | None,
    glossary_path: str | None,
) -> list[GlossaryEntry]:
    merged: dict[str, GlossaryEntry] = {}
    if glossary_path:
        if not Path(glossary_path).is_file():
            raise FileNotFoundError(
                f"Missing glossary {glossary_path}. Create it with translate_glossary_upsert or omit glossary_path."
            )
        for entry in load_glossary(Path(glossary_path)):
            merged[entry.src] = entry
    if inline_entries:
        for entry in inline_entries:
            merged[entry.src] = entry
    return list(merged.values())


def _render_output(payload: dict[str, Any], fmt: ResponseFormat, title: str) -> str:
    if fmt == ResponseFormat.JSON:
        return json.dumps(payload, ensure_ascii=False, indent=2)
    lines = [f"# {title}", ""]
    for key, val in payload.items():
        if isinstance(val, (dict, list)):
            rendered = json.dumps(val, ensure_ascii=False, indent=2)
            lines.append(f"## {key}")
            lines.append(f"```json\n{rendered}\n```")
        else:
            lines.append(f"- **{key}**: `{val}`")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Input Schemas (Pydantic v2)
# ---------------------------------------------------------------------------


async def _select_model(state: AppState, model: str | None) -> None:
    if model is not None:
        try:
            await state.engine.select_model(model)
        finally:
            state.config = state.engine.config


class ListModelsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response_format: ResponseFormat = Field(
        default=ResponseFormat.JSON,
        description="Output format: 'json' (default) or 'markdown'",
    )


class HealthInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response_format: ResponseFormat = Field(
        default=ResponseFormat.JSON,
        description="Output format: 'json' (default) or 'markdown'",
    )


class ServerStartInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(
        default=None,
        description="Optional named model profile from [models.<name>] to activate before starting",
    )
    ignore_vram_conflict: bool = Field(
        default=False,
        description=(
            "Set true only if you explicitly want to launch despite another "
            "llama-server (e.g. port 8080 chat) already running."
        ),
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.JSON,
        description="Output format: 'json' (default) or 'markdown'",
    )


class ServerStopInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response_format: ResponseFormat = Field(
        default=ResponseFormat.JSON,
        description="Output format: 'json' (default) or 'markdown'",
    )


class TranslateTextInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., description="Source text to translate")
    model: str | None = Field(
        default=None,
        description="Optional named model profile from [models.<name>] to switch to before translating",
    )
    source_lang: str | None = Field(
        default=None, description="Override the configured source language"
    )
    target_lang: str | None = Field(
        default=None, description="Override the configured target language"
    )
    glossary: list[GlossaryEntry] | None = Field(
        default=None,
        description="Optional inline glossary entries; only terms appearing in text are injected",
    )
    glossary_path: str | None = Field(
        default=None,
        description="Optional path to a glossary.json file (merged with inline glossary)",
    )
    context_pairs: list[ContextPair] | None = Field(
        default=None,
        max_length=12,
        description="Optional preceding (src, dst) dialogue pairs for sliding-window context",
    )
    style_note: str | None = Field(
        default=None,
        max_length=400,
        description="Optional character voice / tone hint",
    )
    placeholder_profile: PlaceholderProfile = Field(
        default=PlaceholderProfile.AUTO,
        description="Control-code protection profile: auto, rpgmaker, printf, braces, richtext, or none",
    )
    custom_placeholder_patterns: list[str] | None = Field(
        default=None,
        description="Optional extra regex patterns for game-specific control codes",
    )
    prompt_profile: PromptProfile | None = Field(
        default=None,
        description="Override the configured profile with sakura_v2, sakura_v1 or generic",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Max deterministic retry attempts on placeholder/quality failure",
    )
    use_cache: bool = Field(
        default=True,
        description="Whether to read/write the local SQLite translation cache",
    )
    force_retranslate: bool = Field(
        default=False,
        description="Bypass cache lookup and force a fresh model call",
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.JSON,
        description="Output format: 'json' (default) or 'markdown'",
    )


class BatchItemInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | int = Field(..., description="Caller-defined identifier echoed back in results")
    text: str = Field(..., description="Source text for this entry")
    context_pairs: list[ContextPair] | None = Field(
        default=None,
        max_length=12,
        description="Optional per-item preceding (src, dst) pairs",
    )
    style_note: str | None = Field(
        default=None,
        max_length=400,
        description="Optional per-item character voice / tone note",
    )


class TranslateBatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[BatchItemInput] = Field(
        ...,
        min_length=1,
        max_length=200,
        description="List of items to translate (1-200 items per call)",
    )
    model: str | None = Field(
        default=None,
        description="Optional named model profile from [models.<name>] to switch to before translating",
    )
    source_lang: str | None = Field(default=None, description="Source language code")
    target_lang: str | None = Field(default=None, description="Target language code")
    glossary: list[GlossaryEntry] | None = Field(
        default=None,
        description="Optional inline glossary; dynamically filtered per item/pack",
    )
    glossary_path: str | None = Field(
        default=None,
        description="Optional path to glossary.json",
    )
    style_note: str | None = Field(
        default=None,
        max_length=400,
        description="Default style/tone note applied to items without a per-item override",
    )
    placeholder_profile: PlaceholderProfile = Field(
        default=PlaceholderProfile.AUTO,
        description="Control-code protection profile",
    )
    custom_placeholder_patterns: list[str] | None = Field(
        default=None,
        description="Optional extra regex patterns for game control codes",
    )
    prompt_profile: PromptProfile | None = Field(
        default=None,
        description="Override the configured profile with sakura_v2, sakura_v1 or generic",
    )
    mode: BatchMode = Field(
        default=BatchMode.PARALLEL,
        description="'parallel' uses multi-slot concurrency; 'packed' packs consecutive single lines for speed & flow",
    )
    pack_size: int = Field(
        default=8,
        ge=1,
        le=32,
        description="Number of consecutive single-line entries packed per call when mode='packed'",
    )
    concurrency: int | None = Field(
        default=None,
        ge=1,
        le=16,
        description="Max concurrent requests in 'parallel' mode (defaults to server parallel_slots)",
    )
    auto_context_window: int = Field(
        default=0,
        ge=0,
        le=8,
        description="If >0, automatically feed the previous N translated pairs as sliding-window context",
    )
    max_retries: int = Field(default=2, ge=0, le=5)
    use_cache: bool = Field(default=True)
    force_retranslate: bool = Field(default=False)
    response_format: ResponseFormat = Field(default=ResponseFormat.JSON)


class TranslateFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_path: str = Field(
        ...,
        min_length=1,
        description=(
            "Absolute path to input file (.json, .csv, .tsv, .yaml, .yml, .txt, "
            ".srt, .ass, .ssa, .vtt, .md, .markdown, .po, .ini, .properties, .strings)"
        ),
    )
    output_path: str | None = Field(
        default=None,
        description="Absolute path for translated output (required unless overwrite=true or dry_run=true)",
    )
    overwrite: bool = Field(
        default=False,
        description="Required to replace any existing file, including the input",
    )
    source_column: str | None = Field(
        default=None,
        description="CSV/TSV source text column name (defaults to first column)",
    )
    target_column: str | None = Field(
        default=None,
        description="CSV/TSV output column name (defaults to source_column; created if absent)",
    )
    json_keys: list[str] | None = Field(
        default=None,
        description=(
            "Optional whitelist of keys to translate for JSON/YAML/INI/properties/strings/PO "
            "(default: all non-empty translatable entries)"
        ),
    )
    exclude_keys: list[str] | None = Field(
        default=None,
        description=(
            "Optional blacklist of keys (or INI sections) to skip "
            "(e.g. ['id', 'key', 'audio_file'])"
        ),
    )
    glossary_path: str | None = Field(
        default=None,
        description="Optional path to glossary.json",
    )
    model: str | None = Field(
        default=None,
        description="Optional named model profile from [models.<name>] to switch to before translating",
    )
    source_lang: str | None = Field(default=None)
    target_lang: str | None = Field(default=None)
    style_note: str | None = Field(default=None, max_length=400)
    placeholder_profile: PlaceholderProfile = Field(default=PlaceholderProfile.AUTO)
    custom_placeholder_patterns: list[str] | None = Field(default=None)
    prompt_profile: PromptProfile | None = Field(default=None)
    mode: BatchMode = Field(default=BatchMode.PARALLEL)
    pack_size: int = Field(default=8, ge=1, le=32)
    concurrency: int | None = Field(default=None, ge=1, le=16)
    auto_context_window: int = Field(default=0, ge=0, le=8)
    max_retries: int = Field(default=2, ge=0, le=5)
    force_retranslate: bool = Field(default=False)
    dry_run: bool = Field(
        default=False,
        description="When true, extract and count units without invoking the LLM or writing files",
    )
    job_id: str | None = Field(
        default=None,
        description="Optional custom job_id for tracking/resuming in translate_job_status",
    )
    response_format: ResponseFormat = Field(default=ResponseFormat.JSON)


class JobStatusInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str | None = Field(
        default=None,
        description="Job ID to inspect; omit to list recent file translation jobs",
    )
    only_flagged: bool = Field(
        default=True,
        description="When inspecting a job_id, return only needs_review/repaired items (default true)",
    )
    limit: int = Field(default=20, ge=1, le=100, description="Max items to return")
    offset: int = Field(default=0, ge=0, description="Pagination offset")
    response_format: ResponseFormat = Field(default=ResponseFormat.JSON)


class GlossaryGetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    glossary_path: str = Field(..., min_length=1, description="Path to glossary.json")
    query: str | None = Field(
        default=None,
        description="Optional substring filter matching src, dst, info, or aliases",
    )
    category: str | None = Field(
        default=None,
        description="Optional exact category filter",
    )
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)
    response_format: ResponseFormat = Field(default=ResponseFormat.JSON)


class GlossaryUpsertInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    glossary_path: str = Field(..., min_length=1, description="Path to glossary.json")
    entries: list[GlossaryEntry] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Glossary entries to add or update (keyed by src)",
    )
    response_format: ResponseFormat = Field(default=ResponseFormat.JSON)


class GlossaryDeleteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    glossary_path: str = Field(..., min_length=1, description="Path to glossary.json")
    sources: list[str] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Exact `src` keys to delete from glossary.json",
    )
    response_format: ResponseFormat = Field(default=ResponseFormat.JSON)


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------


@mcp.tool(
    name="translate_list_models",
    annotations=ToolAnnotations(
        title="List Configured Translation Model Profiles",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def translate_list_models(params: ListModelsInput, ctx: Context) -> str:
    """List available named model profiles configured under `[models.<name>]`.

    Shows which profile is currently active, its prompt profile, default language pair,
    and whether it uses managed llama-server or an external OpenAI-compatible endpoint.
    """
    state = _get_state(ctx)
    try:
        models = state.config.available_models()
        payload = {
            "active_model": state.config.active_model or "default",
            "default_model": state.config.default_model or "default",
            "count": len(models),
            "models": models,
        }
        return _render_output(payload, params.response_format, "Configured Translation Models")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_health",
    annotations=ToolAnnotations(
        title="Check Local Translation Server Health",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
async def translate_health(params: HealthInput, ctx: Context) -> str:
    """Inspect managed llama-server status, GPU conflict state, active slots, and model paths.

    Returns JSON (or Markdown) with health status, loaded model IDs, parallel slots,
    idle time and potential port or process conflicts. External mode checks /v1/models.
    """
    state = _get_state(ctx)
    try:
        health = await state.lifecycle.probe_health()
        return _render_output(health, params.response_format, "Translation Server Health")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_server_start",
    annotations=ToolAnnotations(
        title="Start Local Translation Model Server",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
async def translate_server_start(params: ServerStartInput, ctx: Context) -> str:
    """Start managed llama-server or probe an external OpenAI-compatible service.

    Checks for GPU VRAM conflicts (such as another llama-server on port 8080) before
    starting, waits until /health is ready, and arms the automatic idle-shutdown watchdog.
    Safe to call when already running (returns current health immediately).
    """
    state = _get_state(ctx)
    try:
        async with state.operation_lock:
            await _select_model(state, params.model)
            health = await state.lifecycle.start(ignore_vram_conflict=params.ignore_vram_conflict)
            return _render_output(health, params.response_format, "Translation Server Started")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_server_stop",
    annotations=ToolAnnotations(
        title="Stop Local Translation Model Server",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def translate_server_stop(params: ServerStopInput, ctx: Context) -> str:
    """Shut down the managed llama-server subprocess to immediately release GPU VRAM.

    Call this once your translation workflow finishes. Idempotent if already stopped.
    """
    state = _get_state(ctx)
    try:
        async with state.operation_lock:
            result = await state.lifecycle.stop()
            return _render_output(result, params.response_format, "Translation Server Stopped")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_text",
    annotations=ToolAnnotations(
        title="Translate Single Text String",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def translate_text(params: TranslateTextInput, ctx: Context) -> str:
    """Translate a single game/dialogue/document string using the configured backend.

    Automatically filters the glossary to terms appearing in `text`, injects optional
    sliding-window `(src, dst)` context pairs per Sakura v2.0beta1's official template,
    validates control codes & quality deterministically, and retries with sentinel
    protection (`⟦P0⟧`) or frequency_penalty escalation if issues are detected.
    Auto-starts the managed llama-server if stopped.
    """
    state = _get_state(ctx)
    try:
        async with state.operation_lock:
            await _select_model(state, params.model)
            entries = _resolve_glossary_entries(params.glossary, params.glossary_path)
            result = await state.engine.translate_one(
                params.text,
                glossary_entries=entries,
                context_pairs=params.context_pairs,
                source_lang=params.source_lang,
                target_lang=params.target_lang,
                style_note=params.style_note,
                placeholder_profile=params.placeholder_profile,
                custom_placeholder_patterns=params.custom_placeholder_patterns,
                prompt_profile=params.prompt_profile,
                max_retries=params.max_retries,
                use_cache=params.use_cache,
                force_retranslate=params.force_retranslate,
            )
            return _render_output(result.to_dict(), params.response_format, "Translation Result")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_batch",
    annotations=ToolAnnotations(
        title="Batch Translate Multiple Strings",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def translate_batch(params: TranslateBatchInput, ctx: Context) -> str:
    """Translate up to 200 `{id, text}` items with dynamic glossary filtering and quality triage.

    Supports `mode='parallel'` (multi-slot concurrent throughput across llama-server slots)
    and `mode='packed'` (packs consecutive single-line dialogue with line-count alignment
    and automatic per-line fallback on mismatch). Returns all results plus a dedicated
    `flagged_items` list for outer-agent review.
    """
    state = _get_state(ctx)
    try:
        async with state.operation_lock:
            await _select_model(state, params.model)
            entries = _resolve_glossary_entries(params.glossary, params.glossary_path)
            raw_items = [item.model_dump() for item in params.items]
            results = await state.engine.translate_batch(
                raw_items,
                glossary_entries=entries,
                source_lang=params.source_lang,
                target_lang=params.target_lang,
                style_note=params.style_note,
                placeholder_profile=params.placeholder_profile,
                custom_placeholder_patterns=params.custom_placeholder_patterns,
                prompt_profile=params.prompt_profile,
                mode=params.mode.value,
                pack_size=params.pack_size,
                concurrency=params.concurrency,
                auto_context_window=params.auto_context_window,
                max_retries=params.max_retries,
                use_cache=params.use_cache,
                force_retranslate=params.force_retranslate,
            )
            flagged = [r for r in results if r["status"] != "ok"]
            cached_count = sum(1 for r in results if r["from_cache"])
            payload = {
                "total": len(results),
                "ok_count": len(results) - len(flagged),
                "flagged_count": len(flagged),
                "cached_count": cached_count,
                "items": results,
                "flagged_items": flagged,
            }
            return _render_output(payload, params.response_format, "Batch Translation Results")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_file",
    annotations=ToolAnnotations(
        title="Translate Structured File With Resume Cache",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def translate_file(params: TranslateFileInput, ctx: Context) -> str:
    """Translate a structured text, subtitle, Markdown, or localization file with SQLite resume.

    Supports .json, .csv, .tsv, .yaml/.yml, .txt, .srt, .ass/.ssa, .vtt, .md/.markdown,
    .po, .ini, .properties, and .strings. Protects the source file by refusing in-place
    overwrites unless `overwrite=true`. Checkpoints progress in the SQLite cache.
    Failed validation keeps the source in the output. Use `dry_run=true` to estimate
    item/character counts first.
    """
    state = _get_state(ctx)
    try:
        async with state.operation_lock:
            if not params.dry_run:
                await _select_model(state, params.model)
            entries = _resolve_glossary_entries(None, params.glossary_path)
            summary = await translate_structured_file(
                engine=state.engine,
                store=state.store,
                input_path=Path(params.input_path),
                output_path=Path(params.output_path) if params.output_path else None,
                overwrite=params.overwrite,
                source_column=params.source_column,
                target_column=params.target_column,
                json_keys=params.json_keys,
                exclude_keys=params.exclude_keys,
                glossary_entries=entries,
                source_lang=params.source_lang,
                target_lang=params.target_lang,
                style_note=params.style_note,
                placeholder_profile=params.placeholder_profile,
                custom_placeholder_patterns=params.custom_placeholder_patterns,
                prompt_profile=params.prompt_profile,
                mode=params.mode.value,
                pack_size=params.pack_size,
                concurrency=params.concurrency,
                auto_context_window=params.auto_context_window,
                max_retries=params.max_retries,
                force_retranslate=params.force_retranslate,
                dry_run=params.dry_run,
                job_id=params.job_id,
            )
            return _render_output(summary, params.response_format, "File Translation Summary")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_job_status",
    annotations=ToolAnnotations(
        title="Inspect File Translation Job Status & Flagged Items",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def translate_job_status(params: JobStatusInput, ctx: Context) -> str:
    """List recent file translation jobs or paginate through a job's flagged items for review."""
    state = _get_state(ctx)
    try:
        if not params.job_id:
            listing = state.store.list_jobs(limit=params.limit, offset=params.offset)
            return _render_output(listing, params.response_format, "Translation Jobs")

        detail = state.store.get_job_status(
            params.job_id,
            only_flagged=params.only_flagged,
            limit=params.limit,
            offset=params.offset,
        )
        if detail is None:
            raise ValueError(
                f"Job '{params.job_id}' not found. "
                "Call translate_job_status without job_id to list recent jobs."
            )
        return _render_output(detail, params.response_format, f"Job Status: {params.job_id}")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_glossary_get",
    annotations=ToolAnnotations(
        title="Read or Search Glossary File",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def translate_glossary_get(params: GlossaryGetInput, ctx: Context) -> str:
    """Read, search, and paginate entries in a persistent glossary.json file."""
    _ = _get_state(ctx)
    try:
        entries = load_glossary(Path(params.glossary_path))
        filtered = entries
        if params.category:
            filtered = [e for e in filtered if e.category == params.category]
        if params.query:
            q = params.query.lower()
            filtered = [
                e
                for e in filtered
                if q in e.src.lower()
                or q in e.dst.lower()
                or (e.info and q in e.info.lower())
                or any(q in a.lower() for a in e.aliases)
            ]
        total = len(filtered)
        page = filtered[params.offset : params.offset + params.limit]
        has_more = total > params.offset + len(page)
        payload = {
            "glossary_path": str(Path(params.glossary_path)),
            "total": total,
            "count": len(page),
            "offset": params.offset,
            "has_more": has_more,
            "next_offset": (params.offset + len(page)) if has_more else None,
            "entries": [e.model_dump(exclude_none=True) for e in page],
        }
        return _render_output(payload, params.response_format, "Glossary Entries")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_glossary_upsert",
    annotations=ToolAnnotations(
        title="Add or Update Glossary Entries",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def translate_glossary_upsert(params: GlossaryUpsertInput, ctx: Context) -> str:
    """Atomically insert or update terminology / character entries in glossary.json."""
    _ = _get_state(ctx)
    try:
        all_entries, added, updated = upsert_glossary_entries(
            Path(params.glossary_path), params.entries
        )
        payload = {
            "glossary_path": str(Path(params.glossary_path)),
            "added": added,
            "updated": updated,
            "total_entries": len(all_entries),
        }
        return _render_output(payload, params.response_format, "Glossary Updated")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc


@mcp.tool(
    name="translate_glossary_delete",
    annotations=ToolAnnotations(
        title="Delete Glossary Entries",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def translate_glossary_delete(params: GlossaryDeleteInput, ctx: Context) -> str:
    """Delete entries by exact `src` key from glossary.json."""
    _ = _get_state(ctx)
    try:
        remaining, removed = delete_glossary_entries(Path(params.glossary_path), params.sources)
        payload = {
            "glossary_path": str(Path(params.glossary_path)),
            "removed": removed,
            "removed_count": len(removed),
            "remaining_entries": len(remaining),
        }
        return _render_output(payload, params.response_format, "Glossary Entries Deleted")
    except Exception as exc:
        raise ValueError(_format_error(exc)) from exc
