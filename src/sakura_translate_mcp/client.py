"""Async OpenAI-compatible translation engine with retries, sentinel protection, and batching."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from sakura_translate_mcp.cache import TranslationStore
from sakura_translate_mcp.config import ServerConfig
from sakura_translate_mcp.glossary import (
    GlossaryEntry,
    format_sakura_glossary,
    match_glossary_subset,
)
from sakura_translate_mcp.lifecycle import LlamaServerManager
from sakura_translate_mcp.prompts import (
    ContextPair,
    PromptProfile,
    build_messages,
    validate_language_pair,
)
from sakura_translate_mcp.protection import (
    PlaceholderProfile,
    QualityReport,
    check_translation_quality,
    extract_placeholders,
    needs_translation,
    protect_with_sentinels,
    restore_sentinels,
    strip_thinking,
    strip_xml_wrapper,
)

logger = logging.getLogger("sakura_translate_mcp.client")


class OutputLengthError(RuntimeError):
    """Backend ended generation before a complete translation was produced."""


_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
_TRANSPORT_ATTEMPTS = 3


@dataclass(slots=True)
class TranslationResult:
    """Structured outcome of translating a single text item."""

    source: str
    translated: str
    status: str  # "ok" | "repaired" | "needs_review"
    attempts: int
    from_cache: bool
    matched_glossary: list[dict[str, Any]] = field(default_factory=list)
    quality: QualityReport | None = None
    elapsed_ms: float = 0.0
    used_sentinels: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "translated": self.translated,
            "status": self.status,
            "attempts": self.attempts,
            "from_cache": self.from_cache,
            "used_sentinels": self.used_sentinels,
            "matched_glossary": self.matched_glossary,
            "issues": list(self.quality.issues) if self.quality else [],
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


class TranslationEngine:
    """High-reliability local LLM translation orchestrator."""

    def __init__(
        self,
        config: ServerConfig,
        lifecycle: LlamaServerManager,
        store: TranslationStore,
    ) -> None:
        self._base_config = config
        self.config = config
        self.lifecycle = lifecycle
        self.store = store
        self._http: httpx.AsyncClient | None = None
        self._switch_lock = asyncio.Lock()

    async def select_model(self, model_name: str | None) -> bool:
        """Switch the active model profile if `model_name` is provided and differs."""
        if model_name is None:
            return False
        async with self._switch_lock:
            if model_name == self.config.active_model:
                return False
            if not self._base_config.models and model_name == "default":
                return False
            target = self._base_config.with_model_profile(model_name)
            changed = await self.lifecycle.switch_config(target)
            old_http_key = (
                self.config.openai_base_url,
                self.config.headers,
                self.config.parallel_slots,
            )
            self.config = target
            new_http_key = (
                target.openai_base_url,
                target.headers,
                target.parallel_slots,
            )
            if old_http_key != new_http_key:
                await self.close()
            return changed

    async def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            limits = httpx.Limits(
                max_connections=max(16, self.config.parallel_slots * 4),
                max_keepalive_connections=max(8, self.config.parallel_slots * 2),
            )
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(self.config.request_timeout_seconds, connect=10.0),
                limits=limits,
                headers=self.config.headers,
                trust_env=False,
            )
        return self._http

    async def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            http, self._http = self._http, None
            await http.aclose()

    async def _call_chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        top_p: float = 0.3,
        frequency_penalty: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        http = await self._get_http()
        payload: dict[str, Any] = {
            "model": self.config.model_alias,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "max_tokens": max_tokens,
            "stream": False,
        }
        async with self.lifecycle.request_guard():
            for attempt in range(_TRANSPORT_ATTEMPTS):
                try:
                    await self.lifecycle.ensure_running()
                    resp = await http.post(
                        f"{self.config.openai_base_url}/chat/completions",
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code not in _TRANSIENT_STATUS:
                        raise
                    if attempt + 1 == _TRANSPORT_ATTEMPTS:
                        raise
                except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                    if attempt + 1 == _TRANSPORT_ATTEMPTS:
                        raise
                await asyncio.sleep(0.25 * (2 ** attempt))
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise OutputLengthError(
                    "Model reached its token limit. Split the input or reduce pack_size."
                )
            content = choice["message"]["content"]
            if isinstance(content, str):
                return content
        except (KeyError, TypeError, IndexError):
            pass
        raise RuntimeError(
            "Expected choices[0].message.content from /chat/completions. Check the model and endpoint."
        )

    @staticmethod
    def _estimate_max_tokens(text: str) -> int:
        # Generous upper bound for CJK translation without risking runaway loops
        return max(256, min(3072, int(len(text) * 2.5) + 192))

    async def translate_one(
        self,
        text: str,
        *,
        glossary_entries: list[GlossaryEntry] | None = None,
        context_pairs: list[ContextPair] | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        style_note: str | None = None,
        placeholder_profile: PlaceholderProfile | str = PlaceholderProfile.AUTO,
        custom_placeholder_patterns: list[str] | None = None,
        prompt_profile: PromptProfile | str | None = None,
        max_retries: int = 2,
        use_cache: bool = True,
        force_retranslate: bool = False,
        check_line_count: bool = True,
        packed: bool = False,
    ) -> TranslationResult:
        """Translate a single string with dynamic glossary filtering and deterministic safeguards."""
        t0 = time.perf_counter()

        # Short-circuit empty / whitespace-only / pure-placeholder strings safely
        source_lang = source_lang or self.config.default_source_lang
        target_lang = target_lang or self.config.default_target_lang
        prof = PromptProfile(prompt_profile or self.config.default_prompt_profile)
        source_lang, target_lang = validate_language_pair(prof, source_lang, target_lang)
        if not needs_translation(text, placeholder_profile, custom_placeholder_patterns):
            return TranslationResult(
                source=text,
                translated=text,
                status="ok",
                attempts=0,
                from_cache=False,
                quality=QualityReport(ok=True),
                elapsed_ms=0.0,
            )

        matched = match_glossary_subset(text, glossary_entries or [])
        matched_dicts = [e.model_dump(exclude_none=True) for e in matched]
        glossary_sig = format_sakura_glossary(matched)
        context_sig = json.dumps([(p.src, p.dst) for p in context_pairs or []], ensure_ascii=False)
        backend = self.config.openai_base_url
        if self.config.managed_mode:
            backend = str(self.config.model_path)
            try:
                stat = self.config.model_path.stat()
                backend += f":{stat.st_size}:{stat.st_mtime_ns}"
            except OSError:
                pass

        cache_key = self.store.make_cache_key(
            source_text=text,
            model_alias=self.config.model_alias,
            prompt_profile=prof.value,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary_sig=glossary_sig,
            style_note=style_note,
            context_sig=context_sig,
            options=(
                backend,
                PlaceholderProfile(placeholder_profile).value,
                custom_placeholder_patterns or [],
                check_line_count,
                packed,
                self.config.disable_reasoning,
            ),
        )

        allowed_target_terms = [e.dst for e in matched]

        def validate_output(candidate: str, *, had_thinking: bool = False) -> QualityReport:
            report = check_translation_quality(
                text,
                candidate,
                profile=placeholder_profile,
                custom_patterns=custom_placeholder_patterns,
                source_lang=source_lang,
                allowed_target_terms=allowed_target_terms,
                target_lang=target_lang,
                check_line_count=check_line_count,
                had_thinking=had_thinking,
            )

            # Validate each position before accepting an aligned pack.
            if packed and report.ok:
                for src, dst in zip(text.split("\n"), candidate.split("\n"), strict=True):
                    line_report = check_translation_quality(
                        src,
                        dst,
                        profile=placeholder_profile,
                        custom_patterns=custom_placeholder_patterns,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        allowed_target_terms=[e.dst for e in match_glossary_subset(src, matched)],
                    )
                    if not line_report.ok:
                        report = line_report
                        break
            return report

        if use_cache and not force_retranslate:
            cached = self.store.get_translation(cache_key)
            if cached is not None and cached.status in {"ok", "repaired"}:
                cached_report = validate_output(cached.translated_text)
                if cached_report.ok:
                    return TranslationResult(
                        source=text,
                        translated=cached.translated_text,
                        status=cached.status,
                        attempts=0,
                        from_cache=True,
                        matched_glossary=matched_dicts,
                        quality=cached_report,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )

        has_placeholders = bool(
            extract_placeholders(text, placeholder_profile, custom_placeholder_patterns)
        )

        best_text = ""
        best_report: QualityReport | None = None
        used_sentinels = False
        retry_feedback: str | None = None
        total_attempts = 0
        max_tokens = self._estimate_max_tokens(text)

        report = QualityReport(ok=True)
        for attempt in range(max_retries + 1):
            total_attempts = attempt + 1
            # On retry after placeholder corruption, automatically engage sentinel substitution
            use_sentinels_now = (
                attempt > 0
                and has_placeholders
                and (used_sentinels or any("placeholder" in issue for issue in report.issues))
            )
            if use_sentinels_now:
                input_text, sentinel_map = protect_with_sentinels(
                    text, placeholder_profile, custom_placeholder_patterns
                )
                used_sentinels = True
            else:
                input_text = text
                sentinel_map = {}

            # Sakura-recommended sampling escalation against degradation / loops
            temperature = 0.1 + (0.1 * attempt)
            frequency_penalty = 0.0 if attempt == 0 else min(0.4, 0.15 * attempt)

            messages = build_messages(
                input_text,
                profile=prof,
                glossary_subset=matched,
                context_pairs=context_pairs,
                source_lang=source_lang,
                target_lang=target_lang,
                style_note=style_note,
                retry_feedback=retry_feedback,
            )

            raw_output = await self._call_chat_completion(
                messages,
                temperature=temperature,
                top_p=0.3 if attempt == 0 else 0.5,
                frequency_penalty=frequency_penalty,
                max_tokens=max_tokens,
            )
            cleaned, had_thinking = strip_thinking(raw_output)
            if prof == PromptProfile.GENERIC:
                cleaned = strip_xml_wrapper(cleaned, "translation")
            cleaned = cleaned.strip("\r\n") if "\n" not in text else cleaned.strip("\r")

            cleaned = cleaned.replace("\r\n", "\n")
            if "\r\n" in text:
                cleaned = cleaned.replace("\n", "\r\n")
            missing_sentinels = []
            if sentinel_map:
                cleaned, missing_sentinels = restore_sentinels(cleaned, sentinel_map)
                if missing_sentinels:
                    logger.debug(
                        "Missing sentinels on attempt %d: %s", total_attempts, missing_sentinels
                    )

            report = validate_output(cleaned, had_thinking=had_thinking)
            if missing_sentinels:
                report.issues.append("missing_sentinels")
                report.ok = False
            if best_report is None or (
                bool(report.missing_placeholders or report.extra_placeholders),
                len(report.issues),
            ) < (
                bool(best_report.missing_placeholders or best_report.extra_placeholders),
                len(best_report.issues),
            ):
                best_text = cleaned
                best_report = report

            if report.ok:
                status = "ok" if attempt == 0 else "repaired"
                if use_cache:
                    self.store.put_translation(
                        cache_key=cache_key,
                        source_text=text,
                        translated_text=cleaned,
                        status=status,
                        issues=[],
                        model_alias=self.config.model_alias,
                    )
                return TranslationResult(
                    source=text,
                    translated=cleaned,
                    status=status,
                    attempts=total_attempts,
                    from_cache=False,
                    matched_glossary=matched_dicts,
                    quality=report,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    used_sentinels=used_sentinels,
                )

            retry_feedback = (
                "Previous translation failed validation: "
                + "; ".join(report.issues)
                + ". Fix all issues strictly while keeping every placeholder intact."
            )

        assert best_report is not None
        return TranslationResult(
            source=text,
            translated=best_text,
            status="needs_review",
            attempts=total_attempts,
            from_cache=False,
            matched_glossary=matched_dicts,
            quality=best_report,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            used_sentinels=used_sentinels,
        )

    async def translate_batch(
        self,
        items: list[dict[str, Any]],
        *,
        glossary_entries: list[GlossaryEntry] | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        style_note: str | None = None,
        placeholder_profile: PlaceholderProfile | str = PlaceholderProfile.AUTO,
        custom_placeholder_patterns: list[str] | None = None,
        prompt_profile: PromptProfile | str | None = None,
        mode: str = "parallel",
        pack_size: int = 8,
        concurrency: int | None = None,
        auto_context_window: int = 0,
        initial_context: list[ContextPair] | None = None,
        max_retries: int = 2,
        use_cache: bool = True,
        force_retranslate: bool = False,
    ) -> list[dict[str, Any]]:
        """Translate a batch of `{id, text, context_pairs?, style_note?}` records."""
        source_lang = source_lang or self.config.default_source_lang
        target_lang = target_lang or self.config.default_target_lang
        if not items:
            return []

        eff_concurrency = max(1, min(concurrency or self.config.parallel_slots, 16))
        glossary = glossary_entries or []

        # Mode 1: Packed multi-line mode (fast for contiguous single-line dialogue)
        if mode == "packed":
            return await self._translate_batch_packed(
                items,
                glossary=glossary,
                source_lang=source_lang,
                target_lang=target_lang,
                style_note=style_note,
                placeholder_profile=placeholder_profile,
                custom_placeholder_patterns=custom_placeholder_patterns,
                prompt_profile=prompt_profile,
                pack_size=max(1, pack_size),
                auto_context_window=auto_context_window,
                initial_context=initial_context,
                max_retries=max_retries,
                use_cache=use_cache,
                force_retranslate=force_retranslate,
            )

        # Mode 2: Sequential sliding window when auto_context_window > 0
        if auto_context_window > 0:
            results: list[dict[str, Any]] = []
            rolling_context = list(initial_context or [])
            for item in items:
                item_ctx = item.get("context_pairs")
                ctx_pairs = (
                    [ContextPair.model_validate(c) for c in item_ctx]
                    if item_ctx
                    else list(rolling_context[-auto_context_window:])
                )
                res = await self.translate_one(
                    str(item["text"]),
                    glossary_entries=glossary,
                    context_pairs=ctx_pairs,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    style_note=item.get("style_note") or style_note,
                    placeholder_profile=placeholder_profile,
                    custom_placeholder_patterns=custom_placeholder_patterns,
                    prompt_profile=prompt_profile,
                    max_retries=max_retries,
                    use_cache=use_cache,
                    force_retranslate=force_retranslate,
                )
                out = res.to_dict()
                out["id"] = item["id"]
                results.append(out)
                if (
                    res.status in {"ok", "repaired"}
                    and res.source.strip()
                    and res.translated.strip()
                ):
                    rolling_context.append(ContextPair(src=res.source, dst=res.translated))
            return results

        # Mode 3: Parallel across llama-server slots
        sem = asyncio.Semaphore(eff_concurrency)

        async def _worker(item: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                raw_ctx = item.get("context_pairs")
                ctx_pairs = [ContextPair.model_validate(c) for c in raw_ctx] if raw_ctx else None
                res = await self.translate_one(
                    str(item["text"]),
                    glossary_entries=glossary,
                    context_pairs=ctx_pairs,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    style_note=item.get("style_note") or style_note,
                    placeholder_profile=placeholder_profile,
                    custom_placeholder_patterns=custom_placeholder_patterns,
                    prompt_profile=prompt_profile,
                    max_retries=max_retries,
                    use_cache=use_cache,
                    force_retranslate=force_retranslate,
                )
                out = res.to_dict()
                out["id"] = item["id"]
                return out

        tasks = [asyncio.create_task(_worker(it)) for it in items]
        try:
            return list(await asyncio.gather(*tasks))
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _translate_batch_packed(
        self,
        items: list[dict[str, Any]],
        *,
        glossary: list[GlossaryEntry],
        source_lang: str,
        target_lang: str,
        style_note: str | None,
        placeholder_profile: PlaceholderProfile | str,
        custom_placeholder_patterns: list[str] | None,
        prompt_profile: PromptProfile | str | None,
        pack_size: int,
        auto_context_window: int,
        initial_context: list[ContextPair] | None,
        max_retries: int,
        use_cache: bool,
        force_retranslate: bool,
    ) -> list[dict[str, Any]]:
        """Pack consecutive single-line texts with newline alignment; auto-fallback per line on mismatch."""
        results: list[dict[str, Any]] = []
        rolling_context = list(initial_context or [])
        idx = 0
        while idx < len(items):
            # Only pack single-line items without custom per-item context/style overrides
            chunk: list[dict[str, Any]] = []
            while idx < len(items) and len(chunk) < pack_size:
                cand = items[idx]
                cand_text = str(cand["text"])
                if (
                    "\n" in cand_text
                    or "\r" in cand_text
                    or not needs_translation(
                        cand_text, placeholder_profile, custom_placeholder_patterns
                    )
                    or cand.get("context_pairs")
                    or cand.get("style_note")
                ):
                    if chunk:
                        break
                    chunk.append(cand)
                    idx += 1
                    break
                chunk.append(cand)
                idx += 1

            if len(chunk) == 1:
                ctx = (
                    list(rolling_context[-auto_context_window:])
                    if auto_context_window > 0
                    else None
                )
                raw_ctx = chunk[0].get("context_pairs")
                if raw_ctx:
                    ctx = [ContextPair.model_validate(c) for c in raw_ctx]
                res = await self.translate_one(
                    str(chunk[0]["text"]),
                    glossary_entries=glossary,
                    context_pairs=ctx,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    style_note=chunk[0].get("style_note") or style_note,
                    placeholder_profile=placeholder_profile,
                    custom_placeholder_patterns=custom_placeholder_patterns,
                    prompt_profile=prompt_profile,
                    max_retries=max_retries,
                    use_cache=use_cache,
                    force_retranslate=force_retranslate,
                )
                out = res.to_dict()
                out["id"] = chunk[0]["id"]
                results.append(out)
                if (
                    res.status in {"ok", "repaired"}
                    and res.source.strip()
                    and res.translated.strip()
                ):
                    rolling_context.append(ContextPair(src=res.source, dst=res.translated))
                continue

            packed_src = "\n".join(str(c["text"]) for c in chunk)
            ctx = list(rolling_context[-auto_context_window:]) if auto_context_window > 0 else None
            try:
                packed_res = await self.translate_one(
                    packed_src,
                    glossary_entries=glossary,
                    context_pairs=ctx,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    style_note=style_note,
                    placeholder_profile=placeholder_profile,
                    custom_placeholder_patterns=custom_placeholder_patterns,
                    prompt_profile=prompt_profile,
                    max_retries=0,  # fast try; fallback per-line if alignment/quality fails
                    use_cache=use_cache,
                    force_retranslate=force_retranslate,
                    check_line_count=True,
                    packed=True,
                )
            except OutputLengthError:
                # A long pack can still fit as individual items. Hard backend
                # failures are intentionally not swallowed or retried per line.
                packed_res = None

            split_lines = packed_res.translated.split("\n") if packed_res is not None else []
            pack_valid = (
                packed_res is not None
                and packed_res.status in {"ok", "repaired"}
                and len(split_lines) == len(chunk)
            )

            if pack_valid:
                assert packed_res is not None
                for c, line_dst in zip(chunk, split_lines, strict=True):
                    results.append(
                        {
                            "id": c["id"],
                            "source": str(c["text"]),
                            "translated": line_dst,
                            "status": "ok",
                            "attempts": packed_res.attempts,
                            "from_cache": packed_res.from_cache,
                            "used_sentinels": packed_res.used_sentinels,
                            "matched_glossary": [
                                e.model_dump(exclude_none=True)
                                for e in match_glossary_subset(c["text"], glossary)
                            ],
                            "issues": [],
                            "elapsed_ms": round(packed_res.elapsed_ms / len(chunk), 1),
                        }
                    )
                    rolling_context.append(ContextPair(src=str(c["text"]), dst=line_dst))
                continue

            # Fallback: translate lines in this chunk individually with full retry protection
            for c in chunk:
                ctx_single = (
                    list(rolling_context[-auto_context_window:])
                    if auto_context_window > 0
                    else None
                )
                res = await self.translate_one(
                    str(c["text"]),
                    glossary_entries=glossary,
                    context_pairs=ctx_single,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    style_note=style_note,
                    placeholder_profile=placeholder_profile,
                    custom_placeholder_patterns=custom_placeholder_patterns,
                    prompt_profile=prompt_profile,
                    max_retries=max_retries,
                    use_cache=use_cache,
                    force_retranslate=force_retranslate,
                )
                out = res.to_dict()
                out["id"] = c["id"]
                results.append(out)
                if (
                    res.status in {"ok", "repaired"}
                    and res.source.strip()
                    and res.translated.strip()
                ):
                    rolling_context.append(ContextPair(src=res.source, dst=res.translated))

        return results
