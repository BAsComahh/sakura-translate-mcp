"""Deterministic control-character protection and translation quality checks."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from unicodedata import name
from xml.sax.saxutils import unescape


class PlaceholderProfile(StrEnum):
    """Built-in placeholder and control-code extraction profiles."""

    AUTO = "auto"
    RPGMAKER = "rpgmaker"
    PRINTF = "printf"
    BRACES = "braces"
    RICHTEXT = "richtext"
    NONE = "none"


# Ordered carefully so longer / compound patterns match before shorter ones.
_PROFILE_PATTERNS: dict[str, list[str]] = {
    "rpgmaker": [
        r"\\[A-Za-z]+\[[^\]\r\n]+\]",  # \N[1], \C[1], \V[10], \P[1], \I[5], \FS[20]
        r"\\[.$|!><^G{}\\]",  # \., \|, \!, \G, \$, \>, \<, \^, \{, \}, \\
    ],
    "printf": [
        r"%%",
        r"%(?:\d+\$)?[+#0 -]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlLqjzt]*[sdifouxXeEgGcp@]",
    ],
    "braces": [
        r"\{\{[^{}\r\n]+\}\}",  # {{player_name}}
        r"\{[A-Za-z0-9_.:,-]+\}",  # {0}, {name}, {hp:d}
    ],
    "richtext": [
        r"</?[A-Za-z][A-Za-z0-9_.-]*(?:[\s=][^<>\r\n]*)?/?>",  # <color=#fff>, <c.yellow>, <br/>, </span>
        r"<\d{2}:\d{2}(?::\d{2})?\.\d{3}>",  # WebVTT inline cue timestamps <00:01:02.345>
        r"\{\\[^}\r\n]+\}",  # ASS/SSA override tag blocks {\an8}, {\pos(320,240)}
        r"\[/?(?:b|i|u|s|color|size|ruby|font|shake|wave|wait|speed|img|center|left|right)(?:=[^\]\r\n]*)?\]",
    ],
    "escapes": [
        r"\\r\\n",
        r"\\[nrt]",  # literal \n, \r, \t in JSON/game strings
    ],
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
_KANA_RUN_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]{5,}")
_SENTINEL_RE = re.compile(r"⟦P(\d+)⟧")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{14,}")
_REPEATED_PHRASE_RE = re.compile(r"(.{4,40}?)\1{4,}", re.DOTALL)


def compile_placeholder_regex(
    profile: PlaceholderProfile | str = PlaceholderProfile.AUTO,
    custom_patterns: list[str] | None = None,
) -> re.Pattern[str] | None:
    """Compile the combined placeholder regex for the requested profile."""
    prof = profile if isinstance(profile, PlaceholderProfile) else PlaceholderProfile(profile)
    parts: list[str] = []
    if prof == PlaceholderProfile.AUTO:
        for key in ("rpgmaker", "richtext", "braces", "printf", "escapes"):
            parts.extend(_PROFILE_PATTERNS[key])
    elif prof == PlaceholderProfile.RPGMAKER:
        parts.extend(_PROFILE_PATTERNS["rpgmaker"])
        parts.extend(_PROFILE_PATTERNS["escapes"])
    elif prof == PlaceholderProfile.PRINTF:
        parts.extend(_PROFILE_PATTERNS["printf"])
        parts.extend(_PROFILE_PATTERNS["escapes"])
    elif prof == PlaceholderProfile.BRACES:
        parts.extend(_PROFILE_PATTERNS["braces"])
        parts.extend(_PROFILE_PATTERNS["escapes"])
    elif prof == PlaceholderProfile.RICHTEXT:
        parts.extend(_PROFILE_PATTERNS["richtext"])
        parts.extend(_PROFILE_PATTERNS["escapes"])
    elif prof == PlaceholderProfile.NONE:
        pass

    if custom_patterns:
        for pat in custom_patterns:
            if re.compile(pat).search(""):
                raise ValueError("Placeholder patterns must not match the empty string")
            parts.append(f"(?:{pat})")

    if not parts:
        return None
    return re.compile("|".join(parts))


def extract_placeholders(
    text: str,
    profile: PlaceholderProfile | str = PlaceholderProfile.AUTO,
    custom_patterns: list[str] | None = None,
) -> list[str]:
    """Return all control codes / variables in order of appearance."""
    regex = compile_placeholder_regex(profile, custom_patterns)
    if regex is None:
        return []
    return [m.group(0) for m in regex.finditer(text) if m.group(0)]


def protect_with_sentinels(
    text: str,
    profile: PlaceholderProfile | str = PlaceholderProfile.AUTO,
    custom_patterns: list[str] | None = None,
) -> tuple[str, dict[str, str]]:
    """Replace placeholders with unambiguous sentinel tokens ⟦P0⟧, ⟦P1⟧, ..."""
    regex = compile_placeholder_regex(profile, custom_patterns)
    if regex is None:
        return text, {}

    mapping: dict[str, str] = {}
    counter = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal counter
        if not match.group():
            return ""
        while f"⟦P{counter}⟧" in text:
            counter += 1
        token = f"⟦P{counter}⟧"
        mapping[token] = match.group(0)
        counter += 1
        return token

    protected = regex.sub(_replace, text)
    return protected, mapping


def restore_sentinels(text: str, mapping: dict[str, str]) -> tuple[str, list[str]]:
    """Restore sentinel tokens back to original control codes.

    Returns (restored_text, missing_sentinels).
    """
    if not mapping:
        return text, []
    missing = [token for token in mapping if token not in text]
    restored = text
    for token, original in mapping.items():
        restored = restored.replace(token, original)
    return restored, missing


def strip_thinking(text: str) -> tuple[str, bool]:
    """Strip any leaked <think>...</think> blocks from Qwen3-family models."""
    had_think = bool(_THINK_BLOCK_RE.search(text))
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned:
        had_think = True
        cleaned = cleaned.split("</think>", 1)[1]
    if "<think>" in cleaned:
        return cleaned.partition("<think>")[0].rstrip(), True
    return cleaned.strip("\r\n") if had_think else cleaned, had_think


def strip_xml_wrapper(text: str, tag: str = "translation") -> str:
    """Extract inner text if wrapped in <tag>...</tag>."""
    pattern = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL)
    match = pattern.search(text)
    if match:
        return unescape(match.group(1))
    return text


def has_repetition_degradation(text: str) -> bool:
    """Detect classic local-LLM repetition / degenerate loop outputs."""
    if _REPEATED_CHAR_RE.search(text):
        return True
    if _REPEATED_PHRASE_RE.search(text):
        return True
    return False


@dataclass(slots=True)
class QualityReport:
    """Deterministic post-translation validation result."""

    ok: bool
    issues: list[str] = field(default_factory=list)
    missing_placeholders: list[str] = field(default_factory=list)
    extra_placeholders: list[str] = field(default_factory=list)
    had_thinking: bool = False
    kana_ratio: float = 0.0
    length_ratio: float = 1.0

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "issues": list(self.issues),
            "missing_placeholders": list(self.missing_placeholders),
            "extra_placeholders": list(self.extra_placeholders),
            "had_thinking": self.had_thinking,
            "kana_ratio": round(self.kana_ratio, 4),
            "length_ratio": round(self.length_ratio, 3),
        }


def _strip_for_text_metrics(
    text: str,
    profile: PlaceholderProfile | str,
    custom_patterns: list[str] | None,
    allowed_terms: list[str] | None = None,
) -> str:
    regex = compile_placeholder_regex(profile, custom_patterns)
    cleaned = regex.sub("", text) if regex else text
    if allowed_terms:
        for term in sorted(allowed_terms, key=len, reverse=True):
            if term:
                cleaned = cleaned.replace(term, "")
    return cleaned


def needs_translation(
    text: str,
    profile: PlaceholderProfile | str = PlaceholderProfile.AUTO,
    custom_patterns: list[str] | None = None,
) -> bool:
    """Keep punctuation, whitespace and isolated controls byte-for-byte."""
    core = _strip_for_text_metrics(text, profile, custom_patterns)
    return any(ch.isalnum() for ch in core)


def check_translation_quality(
    source: str,
    translated: str,
    *,
    profile: PlaceholderProfile | str = PlaceholderProfile.AUTO,
    custom_patterns: list[str] | None = None,
    source_lang: str = "ja",
    target_lang: str = "zh-CN",
    allowed_target_terms: list[str] | None = None,
    check_line_count: bool = False,
    had_thinking: bool = False,
) -> QualityReport:
    """Run deterministic safety and quality checks on a translated string."""
    issues: list[str] = []

    # 1. Placeholder multiset validation
    source_tokens = extract_placeholders(source, profile, custom_patterns)
    target_tokens = extract_placeholders(translated, profile, custom_patterns)
    src_ph = Counter(source_tokens)
    dst_ph = Counter(target_tokens)
    missing_counter = src_ph - dst_ph
    extra_counter = dst_ph - src_ph
    missing_ph = list(missing_counter.elements())
    extra_ph = list(extra_counter.elements())

    if missing_ph:
        issues.append(f"missing_placeholders: {missing_ph}")
    if extra_ph:
        issues.append(f"extra_placeholders: {extra_ph}")

    if not missing_ph and not extra_ph and source_tokens != target_tokens:
        issues.append("placeholder_order_changed")
    # Leftover sentinel token check
    if Counter(_SENTINEL_RE.findall(translated)) != Counter(_SENTINEL_RE.findall(source)):
        issues.append("unrestored_sentinel_token")

    # 2. Empty translation check & placeholder-only text metrics
    src_core = _strip_for_text_metrics(source, profile, custom_patterns)
    dst_core = _strip_for_text_metrics(translated, profile, custom_patterns)
    dst_core_for_kana = _strip_for_text_metrics(
        translated, profile, custom_patterns, allowed_target_terms
    )
    if src_core.strip() and not dst_core.strip():
        issues.append("empty_translation")

    # Only flag clear English prose copied into Chinese. Short labels,
    # acronyms and names may legitimately stay unchanged.
    source_language = source_lang.strip().lower().replace("_", "-").split("-", 1)[0]
    target_language = target_lang.strip().lower().replace("_", "-").split("-", 1)[0]
    if (
        source_language in {"en", "english"}
        and target_language in {"zh", "chinese"}
        and src_core.split() == dst_core.split()
    ):
        untranslated = _strip_for_text_metrics(source, profile, custom_patterns, allowed_target_terms)
        letters = [ch for ch in untranslated if ch.isalpha()]
        words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", untranslated)
        # Require a grammatical cue and sentence punctuation or several lowercase words.
        cues = {"a", "an", "the", "you", "your", "is", "are", "to", "and", "of", "in", "for", "with", "please", "this", "that", "not", "can", "will"}
        looks_like_prose = (
            len(words) >= 3
            and any(word.lower() in cues for word in words)
            and (untranslated.rstrip().endswith((".", "!", "?")) or sum(word.islower() for word in words) >= 3)
        )
        if looks_like_prose and letters and all(name(ch, "").startswith("LATIN ") for ch in letters):
            issues.append("unchanged_english")

    # 3. Line count check (when preserving multiline layout)
    if check_line_count and source.count("\n") != translated.count("\n"):
        issues.append(
            f"line_count_mismatch: expected {source.count(chr(10)) + 1}, got {translated.count(chr(10)) + 1}"
        )

    # 4. Repetition / loop degradation
    if has_repetition_degradation(dst_core) and not has_repetition_degradation(src_core):
        issues.append("repetition_degradation")

    # 5. Residual Japanese kana check (for ja -> zh)
    kana_ratio = 0.0
    if source_lang.lower().startswith("ja") and not target_lang.lower().startswith("ja"):
        src_kana = len(_HIRAGANA_KATAKANA_RE.findall(src_core))
        dst_non_space = re.sub(r"\s+", "", dst_core_for_kana)
        dst_kana = len(_HIRAGANA_KATAKANA_RE.findall(dst_non_space))
        if dst_non_space:
            kana_ratio = dst_kana / len(dst_non_space)
        if src_kana >= 1 and (kana_ratio > 0.25 or bool(_KANA_RUN_RE.search(dst_non_space))):
            issues.append(f"residual_japanese_kana: ratio={kana_ratio:.2f}")

    # 6. Length ratio sanity check (ignore very short strings like "はい" -> "好的。")
    src_len = len(re.sub(r"\s+", "", src_core))
    dst_len = len(re.sub(r"\s+", "", dst_core))
    length_ratio = (dst_len / src_len) if src_len > 0 else 1.0
    if src_len >= 12:
        if length_ratio > 3.2:
            issues.append(f"length_too_long: ratio={length_ratio:.2f}")
        elif length_ratio < 0.22:
            issues.append(f"length_too_short: ratio={length_ratio:.2f}")

    return QualityReport(
        ok=len(issues) == 0,
        issues=issues,
        missing_placeholders=missing_ph,
        extra_placeholders=extra_ph,
        had_thinking=had_thinking,
        kana_ratio=kana_ratio,
        length_ratio=length_ratio,
    )
