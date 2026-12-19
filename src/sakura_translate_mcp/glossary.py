"""Glossary persistence, dynamic subset matching, and Sakura dictionary formatting."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GlossaryEntry(BaseModel):
    """Single terminology / character / tone entry in glossary.json."""

    model_config = ConfigDict(str_strip_whitespace=True)

    src: str = Field(..., min_length=1, description="Source term to match in original text")
    dst: str = Field(..., min_length=1, description="Target translation")
    info: str | None = Field(
        default=None,
        description="Optional note (character gender, tone, speech quirk, context)",
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Optional alternative source spellings that also map to dst",
    )
    category: str | None = Field(
        default=None,
        description="Optional category (e.g., character, place, skill, ui, tone)",
    )


def load_glossary(path: Path) -> list[GlossaryEntry]:
    """Load glossary entries from a JSON file. Returns empty list if file does not exist."""
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        if "entries" in raw and isinstance(raw["entries"], list):
            items = raw["entries"]
        else:
            if not all(isinstance(v, str) for v in raw.values()):
                raise ValueError(f"Expected glossary entries or a string-to-string map in {path}")
            # Also accept simple {"src": "dst"} shorthand maps
            items = [{"src": str(k), "dst": str(v)} for k, v in raw.items()]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported glossary JSON structure in {path}")
    return [GlossaryEntry.model_validate(item) for item in items]


def save_glossary(path: Path, entries: list[GlossaryEntry]) -> None:
    """Atomically write glossary entries to disk in canonical JSON format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": 1,
        "entries": [entry.model_dump(exclude_none=True) for entry in entries],
    }
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".glossary_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def upsert_glossary_entries(
    path: Path, new_entries: list[GlossaryEntry]
) -> tuple[list[GlossaryEntry], int, int]:
    """Insert or update entries keyed by `src`. Returns (all_entries, added, updated)."""
    existing = load_glossary(path)
    index_by_src = {entry.src: idx for idx, entry in enumerate(existing)}
    added = 0
    updated = 0
    for item in new_entries:
        if item.src in index_by_src:
            existing[index_by_src[item.src]] = item
            updated += 1
        else:
            index_by_src[item.src] = len(existing)
            existing.append(item)
            added += 1
    save_glossary(path, existing)
    return existing, added, updated


def delete_glossary_entries(
    path: Path, sources: list[str]
) -> tuple[list[GlossaryEntry], list[str]]:
    """Remove entries whose `src` is in `sources`. Returns (remaining, removed_srcs)."""
    existing = load_glossary(path)
    target_set = set(sources)
    remaining: list[GlossaryEntry] = []
    removed: list[str] = []
    for entry in existing:
        if entry.src in target_set:
            removed.append(entry.src)
        else:
            remaining.append(entry)
    if removed:
        save_glossary(path, remaining)
    return remaining, removed


def match_glossary_subset(
    text: str,
    entries: list[GlossaryEntry],
    *,
    max_terms: int = 40,
) -> list[GlossaryEntry]:
    """Return only glossary entries whose `src` or `aliases` appear in `text`.

    Sorted longest-source-first for determinism and higher match specificity.
    """
    if not text or not entries or max_terms <= 0:
        return []
    text_lower = text.lower()
    matched: list[GlossaryEntry] = []
    seen_src: set[str] = set()

    # Check longer terms first so compound names take precedence within max_terms cap
    ordered = sorted(entries, key=lambda e: len(e.src), reverse=True)
    for entry in ordered:
        if entry.src in seen_src:
            continue
        candidates = [entry.src, *entry.aliases]
        hit = False
        for cand in candidates:
            if not cand:
                continue
            if cand in text or (cand.isascii() and cand.lower() in text_lower):
                hit = True
                break
        if hit:
            matched.append(entry)
            seen_src.add(entry.src)
            if len(matched) >= max_terms:
                break
    return matched


def format_sakura_glossary(entries: list[GlossaryEntry]) -> str:
    """Format entries using SakuraLLM's official `src->dst #info` syntax."""
    lines: list[str] = []
    for entry in entries:
        if entry.info:
            lines.append(f"{entry.src}->{entry.dst} #{entry.info}")
        else:
            lines.append(f"{entry.src}->{entry.dst}")
    return "\n".join(lines)
