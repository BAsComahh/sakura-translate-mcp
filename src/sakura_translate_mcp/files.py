"""Generic structured file translator with resume cache and lossless span formats."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import yaml

from sakura_translate_mcp.cache import TranslationStore
from sakura_translate_mcp.client import TranslationEngine
from sakura_translate_mcp.formats import (
    SpanUnit,
    apply_span_replacements,
    extract_ass_spans,
    extract_ini_spans,
    extract_markdown_spans,
    extract_po_spans,
    extract_properties_spans,
    extract_strings_spans,
    extract_vtt_spans,
    format_placeholder_patterns,
)
from sakura_translate_mcp.glossary import GlossaryEntry
from sakura_translate_mcp.prompts import ContextPair, PromptProfile
from sakura_translate_mcp.protection import PlaceholderProfile

_SRT_BODY = re.compile(
    r"(?m)^[ \t]*\d{1,}:\d{2}:\d{2}[,.]\d{3}[ \t]*-->[ \t]*\d+:\d{2}:\d{2}[,.]\d{3}[^\r\n]*\r?\n"
    r"(?P<body>[^\r\n]+(?:\r?\n(?![ \t]*\r?$)[^\r\n]+)*)"
)


def _unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate map key {key!r}. Resolve duplicates before translating.")
        result[key] = value
    return result


class _SafeLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        return _unique_mapping(self.construct_pairs(node, deep=deep))

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("Expand YAML aliases before translating to avoid editing shared data.")
        return super().compose_node(parent, index)


@dataclass(slots=True)
class ExtractedUnit:
    """One translatable text slot extracted from a structured file."""

    index: int
    key: str
    text: str
    locator: Any


def _atomic_write_text(path: Path, content: str, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".trans_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        if overwrite:
            os.replace(tmp_name, path)
        elif os.name == "nt":
            # Windows rename refuses existing destinations, even on volumes without hard links.
            os.rename(tmp_name, path)
        else:
            # Atomic create-if-absent, even if another job finished during inference.
            os.link(tmp_name, path)
            os.unlink(tmp_name)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _walk_nested(
    node: Any,
    path_parts: list[str | int],
    *,
    include_keys: set[str] | None,
    exclude_keys: set[str],
    out: list[tuple[list[str | int], str]],
) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            key_str = str(k)
            if key_str in exclude_keys:
                continue
            if isinstance(v, str):
                if include_keys is None or key_str in include_keys:
                    if v.strip():
                        out.append(([*path_parts, k], v))
            elif isinstance(v, (dict, list)):
                _walk_nested(
                    v,
                    [*path_parts, k],
                    include_keys=include_keys,
                    exclude_keys=exclude_keys,
                    out=out,
                )
    elif isinstance(node, list):
        for i, item in enumerate(node):
            if isinstance(item, str):
                parent_key = str(path_parts[-1]) if path_parts else ""
                if include_keys is None or parent_key in include_keys:
                    if item.strip():
                        out.append(([*path_parts, i], item))
            elif isinstance(item, (dict, list)):
                _walk_nested(
                    item,
                    [*path_parts, i],
                    include_keys=include_keys,
                    exclude_keys=exclude_keys,
                    out=out,
                )


def _set_nested(root: Any, path_parts: list[str | int], value: str) -> None:
    cur = root
    for part in path_parts[:-1]:
        cur = cur[part]
    cur[path_parts[-1]] = value


_SPAN_FORMATS = {"ass", "vtt", "markdown", "po", "ini", "properties", "strings"}


def detect_file_format(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".json":
        return "json"
    if ext == ".csv":
        return "csv"
    if ext == ".tsv":
        return "tsv"
    if ext in {".yaml", ".yml"}:
        return "yaml"
    if ext == ".srt":
        return "srt"
    if ext in {".ass", ".ssa"}:
        return "ass"
    if ext == ".vtt":
        return "vtt"
    if ext in {".md", ".markdown"}:
        return "markdown"
    if ext == ".po":
        return "po"
    if ext == ".ini":
        return "ini"
    if ext == ".properties":
        return "properties"
    if ext == ".strings":
        return "strings"
    if ext == ".txt":
        return "txt"
    raise ValueError(
        f"Unsupported file extension '{ext}'. Supported: "
        ".json, .csv, .tsv, .yaml, .yml, .txt, .srt, .ass, .ssa, .vtt, "
        ".md, .markdown, .po, .ini, .properties, .strings"
    )


def make_default_job_id(input_path: Path, output_path: Path) -> str:
    sig = f"{input_path.resolve()}->{output_path.resolve()}"
    short_hash = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:10]
    return f"{input_path.stem}-{short_hash}"


async def translate_structured_file(
    *,
    engine: TranslationEngine,
    store: TranslationStore,
    input_path: Path,
    output_path: Path | None,
    overwrite: bool = False,
    source_column: str | None = None,
    target_column: str | None = None,
    json_keys: list[str] | None = None,
    exclude_keys: list[str] | None = None,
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
    max_retries: int = 2,
    force_retranslate: bool = False,
    dry_run: bool = False,
    job_id: str | None = None,
    checkpoint_size: int = 32,
) -> dict[str, Any]:
    """Translate a generic structured file with SQLite resume cache and overwrite guard."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    resolved_in = input_path.resolve()
    if output_path is None:
        if dry_run:
            resolved_out = resolved_in
        elif overwrite:
            resolved_out = resolved_in
        else:
            raise ValueError(
                "output_path is required unless overwrite=true or dry_run=true "
                "(source files are protected from accidental overwrite by default)."
            )
    else:
        resolved_out = output_path.resolve()
        if resolved_out == resolved_in and not overwrite and not dry_run:
            raise ValueError(
                "output_path matches input_path while overwrite=false. "
                "Provide a distinct output_path or set overwrite=true."
            )

    if not dry_run and not overwrite and resolved_out.exists():
        raise FileExistsError(
            f"{resolved_out} already exists. Choose another output or set overwrite=true."
        )
    file_format = detect_file_format(resolved_in)
    raw_text = resolved_in.read_bytes().decode("utf-8")
    bom = "\ufeff" if raw_text.startswith("\ufeff") else ""
    raw_text = raw_text.removeprefix(bom)
    newline = "\r\n" if "\r\n" in raw_text else "\n"

    include_set = set(json_keys) if json_keys else None
    exclude_set = set(exclude_keys or [])

    units: list[ExtractedUnit] = []
    container: Any = None
    csv_fieldnames: list[str] = []
    csv_delimiter = "\t" if file_format == "tsv" else ","
    resolved_src_col = source_column
    resolved_dst_col = target_column

    if file_format in {"json", "yaml"}:
        container = (
            json.loads(raw_text, object_pairs_hook=_unique_mapping)
            if file_format == "json"
            else yaml.load(raw_text, Loader=_SafeLoader)
        )
        pairs: list[tuple[list[str | int], str]] = []
        if isinstance(container, str) and container.strip() and include_set is None:
            pairs.append(([], container))
        _walk_nested(
            container,
            [],
            include_keys=include_set,
            exclude_keys=exclude_set,
            out=pairs,
        )
        for idx, (loc, txt) in enumerate(pairs):
            key_label = ".".join(str(p) for p in loc)
            units.append(ExtractedUnit(index=idx, key=key_label, text=txt, locator=loc))

    elif file_format in {"csv", "tsv"}:
        reader = csv.DictReader(
            StringIO(raw_text, newline=""), delimiter=csv_delimiter, strict=True
        )
        if not reader.fieldnames:
            raise ValueError(f"No header columns found in {resolved_in}")
        csv_fieldnames = list(reader.fieldnames)
        if len(set(csv_fieldnames)) != len(csv_fieldnames):
            raise ValueError("Duplicate CSV/TSV column names")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("CSV/TSV row width differs from the header")
        if resolved_src_col is None:
            resolved_src_col = csv_fieldnames[0]
        if resolved_src_col not in csv_fieldnames:
            raise ValueError(
                f"source_column '{resolved_src_col}' not found in columns {csv_fieldnames}"
            )
        if resolved_dst_col is None:
            resolved_dst_col = resolved_src_col
        if resolved_dst_col not in csv_fieldnames:
            csv_fieldnames.append(resolved_dst_col)
        container = rows
        for row_idx, row in enumerate(rows):
            val = row.get(resolved_src_col) or ""
            if val.strip():
                units.append(
                    ExtractedUnit(
                        index=len(units),
                        key=f"row:{row_idx}:{resolved_src_col}",
                        text=val,
                        locator=row_idx,
                    )
                )

    elif file_format == "txt":
        lines = re.split(r"(\r\n|\n|\r)", raw_text)
        container = lines
        for line_idx, line in enumerate(lines):
            if line.strip():
                units.append(
                    ExtractedUnit(
                        index=len(units),
                        key=f"line:{line_idx // 2 + 1}",
                        text=line,
                        locator=line_idx,
                    )
                )

    elif file_format == "srt":
        for idx, match in enumerate(_SRT_BODY.finditer(raw_text)):
            units.append(ExtractedUnit(idx, f"cue:{idx + 1}", match["body"], match.span("body")))

    elif file_format in _SPAN_FORMATS:
        if file_format == "ass":
            span_units = extract_ass_spans(raw_text)
        elif file_format == "vtt":
            span_units = extract_vtt_spans(raw_text, newline=newline)
        elif file_format == "markdown":
            span_units = extract_markdown_spans(raw_text)
        elif file_format == "po":
            span_units = extract_po_spans(
                raw_text, newline=newline, include_keys=include_set, exclude_keys=exclude_set
            )
        elif file_format == "ini":
            span_units = extract_ini_spans(
                raw_text, include_keys=include_set, exclude_keys=exclude_set
            )
        elif file_format == "properties":
            span_units = extract_properties_spans(
                raw_text, include_keys=include_set, exclude_keys=exclude_set
            )
        elif file_format == "strings":
            span_units = extract_strings_spans(
                raw_text, include_keys=include_set, exclude_keys=exclude_set
            )
        else:  # pragma: no cover
            span_units = []
        for idx, span_unit in enumerate(span_units):
            units.append(
                ExtractedUnit(index=idx, key=span_unit.key, text=span_unit.text, locator=span_unit)
            )

    total_chars = sum(len(u.text) for u in units)
    effective_job_id = job_id or make_default_job_id(resolved_in, resolved_out)

    if dry_run:
        return {
            "dry_run": True,
            "job_id": effective_job_id,
            "input_path": str(resolved_in),
            "output_path": str(resolved_out),
            "file_format": file_format,
            "total_items": len(units),
            "total_characters": total_chars,
            "sample_keys": [u.key for u in units[:5]],
        }

    store.upsert_job(
        job_id=effective_job_id,
        input_path=str(resolved_in),
        output_path=str(resolved_out),
        file_format=file_format,
        total_items=len(units),
        completed_items=0,
        cached_items=0,
        flagged_items=0,
        status="running",
    )

    try:
        completed = 0
        cached_count = 0
        flagged_count = 0
        translated_by_locator: dict[Any, str] = {}
        span_replacements: list[tuple[int, int, str]] = []
        flagged_preview: list[dict[str, Any]] = []
        effective_patterns = format_placeholder_patterns(
            file_format, placeholder_profile, custom_placeholder_patterns
        )

        context: list[ContextPair] = []
        step = max(1, checkpoint_size)
        for start_idx in range(0, len(units), step):
            chunk_units = units[start_idx : start_idx + step]
            batch_input = [{"id": u.index, "text": u.text} for u in chunk_units]
            batch_results = await engine.translate_batch(
                batch_input,
                glossary_entries=glossary_entries,
                source_lang=source_lang,
                target_lang=target_lang,
                style_note=style_note,
                placeholder_profile=placeholder_profile,
                custom_placeholder_patterns=effective_patterns,
                prompt_profile=prompt_profile,
                mode=mode,
                pack_size=pack_size,
                concurrency=concurrency,
                auto_context_window=auto_context_window,
                initial_context=context,
                max_retries=max_retries,
                use_cache=True,
                force_retranslate=force_retranslate,
            )

            job_item_records: list[dict[str, Any]] = []
            for unit, res in zip(chunk_units, batch_results, strict=True):
                completed += 1
                if (
                    auto_context_window
                    and res["status"] != "needs_review"
                    and res["translated"].strip()
                ):
                    context.append(ContextPair(src=unit.text, dst=res["translated"]))
                    context = context[-auto_context_window:]
                if res["from_cache"]:
                    cached_count += 1
                if res["status"] != "ok":
                    flagged_count += 1
                    if len(flagged_preview) < 10:
                        flagged_preview.append(
                            {
                                "index": unit.index,
                                "key": unit.key,
                                "status": res["status"],
                                "issues": res["issues"],
                                "source": unit.text,
                                "translated": res["translated"],
                            }
                        )

                # Keep the source intact on failed validation. Candidates remain in the job report.
                value = unit.text if res["status"] == "needs_review" else res["translated"]
                if file_format in {"json", "yaml"}:
                    if unit.locator:
                        _set_nested(container, unit.locator, value)
                    else:
                        container = value
                elif file_format in {"csv", "tsv"}:
                    assert resolved_dst_col is not None
                    container[unit.locator][resolved_dst_col] = value
                elif file_format == "txt":
                    container[unit.locator] = value
                elif file_format == "srt":
                    translated_by_locator[unit.locator] = value
                elif file_format in _SPAN_FORMATS:
                    if res["status"] != "needs_review":
                        assert isinstance(unit.locator, SpanUnit)
                        span_replacements.append(
                            (unit.locator.start, unit.locator.end, unit.locator.encode(value))
                        )

                job_item_records.append(
                    {
                        "index": unit.index,
                        "key": unit.key,
                        "source": unit.text,
                        "translated": res["translated"],
                        "status": res["status"],
                        "issues": res["issues"],
                        "from_cache": res["from_cache"],
                    }
                )

            store.save_job_items(effective_job_id, job_item_records)
            store.upsert_job(
                job_id=effective_job_id,
                input_path=str(resolved_in),
                output_path=str(resolved_out),
                file_format=file_format,
                total_items=len(units),
                completed_items=completed,
                cached_items=cached_count,
                flagged_items=flagged_count,
                status="running",
            )

        # Serialize output atomically
        if file_format == "json":
            output_text = json.dumps(container, ensure_ascii=False, indent=2) + "\n"
        elif file_format == "yaml":
            output_text = yaml.safe_dump(container, allow_unicode=True, sort_keys=False)
        elif file_format in {"csv", "tsv"}:
            buf = StringIO()
            writer = csv.DictWriter(
                buf,
                fieldnames=csv_fieldnames,
                delimiter=csv_delimiter,
                lineterminator=newline,
            )
            writer.writeheader()
            writer.writerows(container)
            output_text = buf.getvalue()
        elif file_format == "txt":
            output_text = "".join(container)
        elif file_format == "srt":
            pieces = []
            cursor = 0
            for (start, end), body in translated_by_locator.items():
                pieces.extend((raw_text[cursor:start], body))
                cursor = end
            output_text = "".join(pieces) + raw_text[cursor:]
        elif file_format in _SPAN_FORMATS:
            output_text = apply_span_replacements(raw_text, span_replacements)
        else:  # pragma: no cover
            raise ValueError(f"Unhandled format {file_format}")

        if file_format in {"json", "yaml"}:
            output_text = output_text.replace("\n", newline)
        _atomic_write_text(resolved_out, bom + output_text, overwrite=overwrite)

    except BaseException:
        store.fail_job(effective_job_id)
        raise

    final_status = "completed_with_warnings" if flagged_count > 0 else "completed"
    store.upsert_job(
        job_id=effective_job_id,
        input_path=str(resolved_in),
        output_path=str(resolved_out),
        file_format=file_format,
        total_items=len(units),
        completed_items=completed,
        cached_items=cached_count,
        flagged_items=flagged_count,
        status=final_status,
    )

    return {
        "dry_run": False,
        "job_id": effective_job_id,
        "status": final_status,
        "input_path": str(resolved_in),
        "output_path": str(resolved_out),
        "file_format": file_format,
        "total_items": len(units),
        "completed_items": completed,
        "cached_items": cached_count,
        "flagged_items": flagged_count,
        "flagged_preview": flagged_preview,
    }
