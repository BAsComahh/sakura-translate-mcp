"""Lossless span-based parsers for subtitle, Markdown, and localization text formats."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from sakura_translate_mcp.protection import PlaceholderProfile


@dataclass(slots=True)
class SpanUnit:
    """One translatable text span with a format-aware write-back encoder."""

    key: str
    text: str
    start: int
    end: int
    encode: Callable[[str], str]


_FORMAT_PLACEHOLDER_PATTERNS: dict[str, list[str]] = {
    "ass": [r"\\[Nh](?!\[)"],
    "markdown": [
        r"`[^`\r\n]+`",
        r"\]\([^)\r\n]+\)",
        r"\]\[[^\]\r\n]+\]",
        r"<https?://[^>\s]+>",
    ],
}


def format_placeholder_patterns(
    file_format: str,
    profile: PlaceholderProfile | str,
    custom_patterns: list[str] | None,
) -> list[str] | None:
    """Merge format-specific default placeholder patterns with caller-supplied ones."""
    prof = profile if isinstance(profile, PlaceholderProfile) else PlaceholderProfile(profile)
    merged: list[str] = []
    if prof != PlaceholderProfile.NONE:
        merged.extend(_FORMAT_PLACEHOLDER_PATTERNS.get(file_format, ()))
    if custom_patterns:
        merged.extend(custom_patterns)
    return merged or None


def apply_span_replacements(
    raw_text: str,
    replacements: list[tuple[int, int, str]],
) -> str:
    """Apply non-overlapping character-span replacements to `raw_text`."""
    pieces: list[str] = []
    cursor = 0
    for start, end, replacement in sorted(replacements, key=lambda item: item[0]):
        if start < cursor:
            raise ValueError(f"Overlapping span replacement at offset {start} < {cursor}")
        pieces.append(raw_text[cursor:start])
        pieces.append(replacement)
        cursor = end
    pieces.append(raw_text[cursor:])
    return "".join(pieces)


def _iter_lines_with_offsets(raw_text: str) -> list[tuple[int, int, int, str, str]]:
    """Return `(line_no, start, content_end, content, line_ending)` tuples (1-based line_no)."""
    result: list[tuple[int, int, int, str, str]] = []
    pos = 0
    for line_no, full_line in enumerate(raw_text.splitlines(keepends=True), start=1):
        if full_line.endswith("\r\n"):
            ending = "\r\n"
            content = full_line[:-2]
        elif full_line.endswith("\n"):
            ending = "\n"
            content = full_line[:-1]
        elif full_line.endswith("\r"):
            ending = "\r"
            content = full_line[:-1]
        else:
            ending = ""
            content = full_line
        result.append((line_no, pos, pos + len(content), content, ending))
        pos += len(full_line)
    return result


# ---------------------------------------------------------------------------
# ASS / SSA Subtitles
# ---------------------------------------------------------------------------

_ASS_SECTION_RE = re.compile(r"^[ \t]*\[([^\]]+)\][ \t]*$")
_ASS_FORMAT_RE = re.compile(r"^[ \t]*Format[ \t]*:(.*)$", re.IGNORECASE)
_ASS_DIALOGUE_RE = re.compile(r"^[ \t]*Dialogue[ \t]*:", re.IGNORECASE)
_ASS_DRAWING_RE = re.compile(r"\{\\[^}\r\n]*\\?p[1-9]")


def _encode_ass_text(text: str) -> str:
    return re.sub(r"\r\n|\r|\n", r"\\N", text)


def extract_ass_spans(raw_text: str) -> list[SpanUnit]:
    """Extract Dialogue text spans from `.ass` / `.ssa` subtitle files."""
    units: list[SpanUnit] = []
    in_events = False
    text_field_idx = 9  # Default ASS/SSA v4+ layout has 9 commas before Text

    for line_no, start, content_end, content, _ending in _iter_lines_with_offsets(raw_text):
        sec_match = _ASS_SECTION_RE.match(content)
        if sec_match:
            in_events = sec_match.group(1).strip().lower() == "events"
            continue
        if not in_events:
            continue

        fmt_match = _ASS_FORMAT_RE.match(content)
        if fmt_match:
            cols = [c.strip().lower() for c in fmt_match.group(1).split(",")]
            if "text" in cols:
                text_field_idx = cols.index("text")
            elif cols:
                text_field_idx = len(cols) - 1
            continue

        dlg_match = _ASS_DIALOGUE_RE.match(content)
        if not dlg_match:
            continue

        # Locate the text_field_idx-th comma after "Dialogue:"
        scan_pos = dlg_match.end()
        commas_found = 0
        while commas_found < text_field_idx:
            comma_pos = content.find(",", scan_pos)
            if comma_pos == -1:
                break
            commas_found += 1
            scan_pos = comma_pos + 1
        if commas_found < text_field_idx:
            continue

        text = content[scan_pos:]
        if not text.strip():
            continue
        if _ASS_DRAWING_RE.search(text):
            continue

        units.append(
            SpanUnit(
                key=f"dialogue:{len(units) + 1}:line:{line_no}",
                text=text,
                start=start + scan_pos,
                end=content_end,
                encode=_encode_ass_text,
            )
        )
    return units


# ---------------------------------------------------------------------------
# WebVTT Subtitles
# ---------------------------------------------------------------------------

_VTT_TIMING_RE = re.compile(
    r"^[ \t]*(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}[ \t]+-->[ \t]+(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}(?:[ \t]+[^\r\n]*)?[ \t]*$"
)


def _make_vtt_encoder(newline: str) -> Callable[[str], str]:
    def _encode(text: str) -> str:
        lines = [line for line in re.split(r"\r\n|\r|\n", text) if line.strip()]
        return newline.join(lines) if lines else text.replace("\r\n", "\n").replace("\n", newline)

    return _encode


def extract_vtt_spans(raw_text: str, *, newline: str) -> list[SpanUnit]:
    """Extract cue payload spans from WebVTT `.vtt` subtitle files."""
    lines = _iter_lines_with_offsets(raw_text)
    if not lines or not re.match(r"^WEBVTT(?:[ \t]|$)", lines[0][3]):
        raise ValueError("Invalid WebVTT file: missing WEBVTT header.")

    units: list[SpanUnit] = []
    encode = _make_vtt_encoder(newline)

    # Group non-blank lines into blocks
    blocks: list[list[tuple[int, int, int, str, str]]] = []
    current: list[tuple[int, int, int, str, str]] = []
    for entry in lines:
        if entry[3].strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(entry)
    if current:
        blocks.append(current)

    for block_idx, block in enumerate(blocks):
        if block_idx == 0:
            # WEBVTT header block
            continue
        first_stripped = block[0][3].strip()
        if re.match(r"^(?:NOTE|STYLE|REGION)(?:[ \t]|$)", first_stripped):
            continue

        timing_idx: int | None = None
        for idx, entry in enumerate(block):
            if _VTT_TIMING_RE.match(entry[3]):
                timing_idx = idx
                break
        if timing_idx is None or timing_idx + 1 >= len(block):
            continue

        payload_lines = block[timing_idx + 1 :]
        body_start = payload_lines[0][1]
        body_end = payload_lines[-1][2]
        body_text = raw_text[body_start:body_end]
        if not body_text.strip():
            continue

        units.append(
            SpanUnit(
                key=f"cue:{len(units) + 1}",
                text=body_text,
                start=body_start,
                end=body_end,
                encode=encode,
            )
        )
    return units


# ---------------------------------------------------------------------------
# Markdown (.md / .markdown)
# ---------------------------------------------------------------------------

_MD_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
_MD_HR_RE = re.compile(r"^[ \t]{0,3}(?:[-*_][ \t]*){3,}$")
_MD_SETEXT_RE = re.compile(r"^[ \t]{0,3}(?:=+|-+)[ \t]*$")
_MD_HTML_LINE_RE = re.compile(r"^[ \t]*</?[A-Za-z][^>\r\n]*>[ \t]*$")
_MD_LINK_DEF_RE = re.compile(r"^[ \t]{0,3}\[[^\]\r\n]+\]:[ \t]+\S+")
_MD_TABLE_SEP_RE = re.compile(
    r"^[ \t]*\|?(?:[ \t]*:?-+:?[ \t]*\|)+[ \t]*:?-+:?[ \t]*\|?[ \t]*$"
)
_MD_BLOCKQUOTE_RE = re.compile(r"^(?:[ \t]{0,3}>[ \t]?)+")
_MD_HEADING_RE = re.compile(r"^(#{1,6}[ \t]+)")
_MD_HEADING_TRAIL_RE = re.compile(r"[ \t]+#+[ \t]*$")
_MD_LIST_RE = re.compile(r"^([ \t]*(?:[-*+]|\d+[.)])[ \t]+(?:\[[ xX]\][ \t]+)?)")


def _find_unescaped_pipes(line: str) -> list[int]:
    """Locate unescaped `|` indices outside inline code spans."""
    positions: list[int] = []
    in_code = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and not in_code and i + 1 < n:
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
        elif ch == "|" and not in_code:
            positions.append(i)
        i += 1
    return positions


def _encode_md_single_line(text: str) -> str:
    return re.sub(r"\r\n|\r|\n", " ", text).strip()


def _encode_md_table_cell(text: str) -> str:
    cleaned = re.sub(r"\r\n|\r|\n", "<br>", text).strip()
    return re.sub(r"(?<!\\)\|", r"\\|", cleaned)


def extract_markdown_spans(raw_text: str) -> list[SpanUnit]:
    """Extract translatable prose, headings, list items, and table cells from Markdown."""
    lines = _iter_lines_with_offsets(raw_text)
    if not lines:
        return []

    units: list[SpanUnit] = []
    i = 0
    n = len(lines)

    # Skip optional YAML frontmatter at top of file
    if lines[0][3].strip() == "---":
        for j in range(1, n):
            if lines[j][3].strip() in {"---", "..."}:
                i = j + 1
                break

    in_fence_char: str | None = None
    in_fence_len = 0
    in_html_comment = False

    while i < n:
        line_no, start, _content_end, content, _ending = lines[i]
        i += 1

        if in_fence_char is not None:
            close_pat = rf"^[ \t]{{0,3}}{re.escape(in_fence_char)}{{{in_fence_len},}}[ \t]*$"
            if re.match(close_pat, content):
                in_fence_char = None
                in_fence_len = 0
            continue

        if in_html_comment:
            if "-->" in content:
                in_html_comment = False
            continue

        fence_match = _MD_FENCE_OPEN_RE.match(content)
        if fence_match:
            marker = fence_match.group(1)
            in_fence_char = marker[0]
            in_fence_len = len(marker)
            continue

        if re.match(r"^[ \t]*<!--", content):
            if "-->" not in content:
                in_html_comment = True
            continue

        if (
            not content.strip()
            or _MD_HR_RE.match(content)
            or _MD_SETEXT_RE.match(content)
            or _MD_HTML_LINE_RE.match(content)
            or _MD_LINK_DEF_RE.match(content)
            or _MD_TABLE_SEP_RE.match(content)
        ):
            continue

        # Detect pipe table row
        stripped = content.strip()
        is_bordered_table = stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1
        next_is_sep = i < n and bool(_MD_TABLE_SEP_RE.match(lines[i][3]))
        prev_is_sep = i >= 2 and bool(_MD_TABLE_SEP_RE.match(lines[i - 2][3]))
        pipes = _find_unescaped_pipes(content)
        if pipes and (is_bordered_table or next_is_sep or prev_is_sep):
            boundaries = [-1, *pipes, len(content)]
            for cell_idx in range(len(boundaries) - 1):
                seg_start = boundaries[cell_idx] + 1
                seg_end = boundaries[cell_idx + 1]
                # Skip leading/trailing empty segments outside outer pipes
                if cell_idx == 0 and boundaries[1] == content.find("|") and not content[: boundaries[1]].strip():
                    continue
                if (
                    cell_idx == len(boundaries) - 2
                    and not content[boundaries[-2] + 1 :].strip()
                ):
                    continue
                raw_cell = content[seg_start:seg_end]
                trimmed = raw_cell.strip()
                if not trimmed:
                    continue
                lead_ws = len(raw_cell) - len(raw_cell.lstrip(" \t"))
                trail_ws = len(raw_cell) - len(raw_cell.rstrip(" \t"))
                c_start = start + seg_start + lead_ws
                c_end = start + seg_end - trail_ws
                units.append(
                    SpanUnit(
                        key=f"md:line:{line_no}:cell:{cell_idx + 1}",
                        text=raw_text[c_start:c_end],
                        start=c_start,
                        end=c_end,
                        encode=_encode_md_table_cell,
                    )
                )
            continue

        # Strip structural prefixes (blockquote, heading, list item, leading spaces)
        rel_start = 0
        rel_end = len(content)

        bq_match = _MD_BLOCKQUOTE_RE.match(content)
        if bq_match:
            rel_start = bq_match.end()

        rest = content[rel_start:rel_end]
        heading_match = _MD_HEADING_RE.match(rest)
        if heading_match:
            rel_start += heading_match.end()
            trail_hash = _MD_HEADING_TRAIL_RE.search(content[rel_start:rel_end])
            if trail_hash:
                rel_end = rel_start + trail_hash.start()
        else:
            list_match = _MD_LIST_RE.match(rest)
            if list_match:
                rel_start += list_match.end()
            else:
                # Preserve leading indentation on normal lines
                rel_start += len(rest) - len(rest.lstrip(" \t"))

        # Trim trailing whitespace from span
        while rel_end > rel_start and content[rel_end - 1] in {" ", "\t"}:
            rel_end -= 1

        segment = content[rel_start:rel_end]
        if not segment.strip():
            continue

        units.append(
            SpanUnit(
                key=f"md:line:{line_no}",
                text=segment,
                start=start + rel_start,
                end=start + rel_end,
                encode=_encode_md_single_line,
            )
        )

    return units


# ---------------------------------------------------------------------------
# GNU Gettext PO (.po)
# ---------------------------------------------------------------------------

_PO_DIRECTIVE_RE = re.compile(
    r'^[ \t]*(msgctxt|msgid_plural|msgid|msgstr(?:\[(\d+)\])?)[ \t]+(".*")[ \t]*$'
)
_PO_CONT_RE = re.compile(r'^[ \t]*(".*")[ \t]*$')


def _unescape_po_literal(literal: str) -> str:
    """Decode one double-quoted PO string literal."""
    if len(literal) < 2 or not (literal.startswith('"') and literal.endswith('"')):
        raise ValueError(f"Malformed PO string literal: {literal!r}")
    inner = literal[1:-1]
    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == '"':
            raise ValueError(f"Unescaped quote inside PO string literal: {literal!r}")
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError(f"Dangling backslash in PO string literal: {literal!r}")
            nxt = inner[i + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == "r":
                out.append("\r")
            elif nxt == "t":
                out.append("\t")
            elif nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\")
            else:
                out.append("\\" + nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _escape_po_fragment(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def _make_po_encoder(newline: str) -> Callable[[str], str]:
    def _encode(text: str) -> str:
        if "\n" not in text:
            return f'"{_escape_po_fragment(text)}"'
        parts = text.splitlines(keepends=True)
        quoted = [f'"{_escape_po_fragment(part)}"' for part in parts]
        return '""' + newline + newline.join(quoted)

    return _encode


def extract_po_spans(
    raw_text: str,
    *,
    newline: str,
    include_keys: set[str] | None = None,
    exclude_keys: set[str] | None = None,
) -> list[SpanUnit]:
    """Extract `msgid` -> `msgstr` (including plural `msgstr[N]`) spans from `.po` files."""
    lines = _iter_lines_with_offsets(raw_text)
    units: list[SpanUnit] = []
    encode = _make_po_encoder(newline)
    excluded = exclude_keys or set()

    msgctxt: str | None = None
    msgid: str | None = None
    msgid_plural: str | None = None
    msgstr_span: tuple[int, int] | None = None
    msgstr_plurals: dict[int, tuple[int, int]] = {}
    active_field: str | None = None
    active_plural_idx: int | None = None

    def _flush() -> None:
        nonlocal msgctxt, msgid, msgid_plural, msgstr_span, msgstr_plurals
        nonlocal active_field, active_plural_idx
        if msgid is not None and msgid != "":
            # Optional filtering by msgctxt or msgid
            key_candidates = {msgid}
            if msgctxt:
                key_candidates.add(msgctxt)
            allowed = not (key_candidates & excluded)
            if include_keys is not None and not (key_candidates & include_keys):
                allowed = False

            if allowed:
                label_prefix = f"{msgctxt}:" if msgctxt else ""
                if msgstr_span is not None and msgid.strip():
                    units.append(
                        SpanUnit(
                            key=f"po:{len(units) + 1}:{label_prefix}{msgid[:40]}",
                            text=msgid,
                            start=msgstr_span[0],
                            end=msgstr_span[1],
                            encode=encode,
                        )
                    )
                for p_idx in sorted(msgstr_plurals):
                    src_text = msgid if p_idx == 0 else (msgid_plural or msgid)
                    if src_text.strip():
                        p_start, p_end = msgstr_plurals[p_idx]
                        units.append(
                            SpanUnit(
                                key=f"po:{len(units) + 1}:{label_prefix}{src_text[:36]}[{p_idx}]",
                                text=src_text,
                                start=p_start,
                                end=p_end,
                                encode=encode,
                            )
                        )
        msgctxt = None
        msgid = None
        msgid_plural = None
        msgstr_span = None
        msgstr_plurals = {}
        active_field = None
        active_plural_idx = None

    for line_no, start, _content_end, content, _ending in lines:
        stripped = content.strip()
        if not stripped:
            _flush()
            continue
        if stripped.startswith("#"):
            # Comment or obsolete entry (`#~`)
            if msgstr_span is not None or msgstr_plurals:
                _flush()
            continue

        dir_match = _PO_DIRECTIVE_RE.match(content)
        if dir_match:
            field_name = dir_match.group(1)
            plural_str = dir_match.group(2)
            literal = dir_match.group(3)
            lit_start = start + dir_match.start(3)
            lit_end = start + dir_match.end(3)

            if field_name in {"msgctxt", "msgid"} and (msgstr_span is not None or msgstr_plurals):
                _flush()

            decoded = _unescape_po_literal(literal)
            if field_name == "msgctxt":
                msgctxt = decoded
                active_field = "msgctxt"
                active_plural_idx = None
            elif field_name == "msgid":
                msgid = decoded
                active_field = "msgid"
                active_plural_idx = None
            elif field_name == "msgid_plural":
                msgid_plural = decoded
                active_field = "msgid_plural"
                active_plural_idx = None
            elif plural_str is not None:
                idx = int(plural_str)
                msgstr_plurals[idx] = (lit_start, lit_end)
                active_field = "msgstr_plural"
                active_plural_idx = idx
            else:
                msgstr_span = (lit_start, lit_end)
                active_field = "msgstr"
                active_plural_idx = None
            continue

        cont_match = _PO_CONT_RE.match(content)
        if cont_match and active_field is not None:
            literal = cont_match.group(1)
            lit_end = start + cont_match.end(1)
            decoded = _unescape_po_literal(literal)
            if active_field == "msgctxt":
                msgctxt = (msgctxt or "") + decoded
            elif active_field == "msgid":
                msgid = (msgid or "") + decoded
            elif active_field == "msgid_plural":
                msgid_plural = (msgid_plural or "") + decoded
            elif active_field == "msgstr" and msgstr_span is not None:
                msgstr_span = (msgstr_span[0], lit_end)
            elif active_field == "msgstr_plural" and active_plural_idx is not None:
                prev_start, _prev_end = msgstr_plurals[active_plural_idx]
                msgstr_plurals[active_plural_idx] = (prev_start, lit_end)
            continue

        raise ValueError(f"Malformed PO syntax on line {line_no}: {content!r}")

    _flush()
    return units


# ---------------------------------------------------------------------------
# INI Localization Files (.ini)
# ---------------------------------------------------------------------------

_INI_SECTION_RE = re.compile(r"^[ \t]*\[([^\[\]\r\n]+)\][ \t]*(?:[;#].*)?$")
_INI_KV_RE = re.compile(r"^([ \t]*)([^=\r\n;#][^=\r\n]*?)([ \t]*=[ \t]*)(.*)$")
_INI_QUOTED_VALUE = r'"(?:[^"\\]|\\.)*"'
_INI_VALUE_PART_RE = re.compile(rf"{_INI_QUOTED_VALUE}|(?P<comment>[ \t]+[;#])")


def _encode_ini_unquoted(text: str) -> str:
    return re.sub(r"\r\n|\r|\n", r"\\n", text)


def _encode_ini_quoted(text: str) -> str:
    escaped = re.sub(r"\r\n|\r|\n", r"\\n", text).replace('"', '\\"')
    return f'"{escaped}"'


def extract_ini_spans(
    raw_text: str,
    *,
    include_keys: set[str] | None = None,
    exclude_keys: set[str] | None = None,
) -> list[SpanUnit]:
    """Extract value spans from `.ini` files while preserving sections and comments."""
    units: list[SpanUnit] = []
    excluded = exclude_keys or set()
    section: str | None = None

    for _line_no, start, _content_end, content, _ending in _iter_lines_with_offsets(raw_text):
        stripped = content.strip()
        if not stripped or stripped[0] in {";", "#"}:
            continue

        sec_match = _INI_SECTION_RE.match(content)
        if sec_match:
            section = sec_match.group(1).strip()
            continue

        kv_match = _INI_KV_RE.match(content)
        if not kv_match:
            continue

        key_name = kv_match.group(2).strip()
        full_key = f"{section}.{key_name}" if section else key_name
        candidates = {key_name, full_key}
        if section:
            candidates.add(section)
        if candidates & excluded:
            continue
        if include_keys is not None and not (candidates & include_keys):
            continue

        val_rel_start = kv_match.start(4)
        raw_val = kv_match.group(4)
        if raw_val.startswith((";", "#")) and kv_match.group(3).endswith((" ", "\t")):
            continue
        # A whitespace-delimited comment is structural only outside quoted text.
        for part in _INI_VALUE_PART_RE.finditer(raw_val):
            if part["comment"]:
                raw_val = raw_val[:part.start()]
                break
        trimmed = raw_val.rstrip(" \t")
        if not trimmed:
            continue
        val_rel_end = val_rel_start + len(trimmed)

        if re.fullmatch(_INI_QUOTED_VALUE, trimmed):
            inner = trimmed[1:-1].replace('\\"', '"')
            if not inner.strip():
                continue
            units.append(
                SpanUnit(
                    key=full_key,
                    text=inner,
                    start=start + val_rel_start,
                    end=start + val_rel_end,
                    encode=_encode_ini_quoted,
                )
            )
        else:
            units.append(
                SpanUnit(
                    key=full_key,
                    text=trimmed,
                    start=start + val_rel_start,
                    end=start + val_rel_end,
                    encode=_encode_ini_unquoted,
                )
            )

    return units


# ---------------------------------------------------------------------------
# Java / JVM Properties Files (.properties)
# ---------------------------------------------------------------------------


def _ends_with_odd_backslashes(text: str) -> bool:
    count = 0
    for ch in reversed(text):
        if ch == "\\":
            count += 1
        else:
            break
    return (count % 2) == 1


def _unescape_properties(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
            elif nxt == "r":
                out.append("\r")
                i += 2
            elif nxt == "t":
                out.append("\t")
                i += 2
            elif nxt == "f":
                out.append("\f")
                i += 2
            elif nxt == "u" and i + 6 <= n:
                hex_part = text[i + 2 : i + 6]
                if all(c in "0123456789abcdefABCDEF" for c in hex_part):
                    out.append(chr(int(hex_part, 16)))
                    i += 6
                    continue
                out.append("u")
                i += 2
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _encode_properties_value(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\f", "\\f")
    )
    # Preserve leading spaces per Java .properties load rules
    lead = len(escaped) - len(escaped.lstrip(" "))
    if lead:
        escaped = ("\\ " * lead) + escaped[lead:]
    return escaped


def extract_properties_spans(
    raw_text: str,
    *,
    include_keys: set[str] | None = None,
    exclude_keys: set[str] | None = None,
) -> list[SpanUnit]:
    """Extract value spans from Java `.properties` files (including multiline continuations)."""
    lines = _iter_lines_with_offsets(raw_text)
    units: list[SpanUnit] = []
    excluded = exclude_keys or set()

    i = 0
    n = len(lines)
    while i < n:
        _line_no, start, content_end, content, _ending = lines[i]
        stripped_left = content.lstrip(" \t\f")
        if not stripped_left or stripped_left[0] in {"#", "!"}:
            i += 1
            continue

        # Assemble logical line across trailing-backslash continuations
        logical_chunks: list[tuple[int, str]] = []
        lead_ws = len(content) - len(stripped_left)
        cur_start = start + lead_ws
        cur_text = stripped_left
        last_end = content_end

        while True:
            if _ends_with_odd_backslashes(cur_text) and i + 1 < n:
                logical_chunks.append((cur_start, cur_text[:-1]))
                i += 1
                _, next_start, next_end, next_content, _ = lines[i]
                next_trimmed = next_content.lstrip(" \t\f")
                cur_start = next_start + (len(next_content) - len(next_trimmed))
                cur_text = next_trimmed
                last_end = next_end
            else:
                logical_chunks.append((cur_start, cur_text))
                i += 1
                break

        logical_line = "".join(chunk for _, chunk in logical_chunks)

        # Find key-value separator (first unescaped '=', ':', or whitespace)
        j = 0
        ln = len(logical_line)
        key_end = ln
        while j < ln:
            ch = logical_line[j]
            if ch == "\\" and j + 1 < ln:
                j += 2
                continue
            if ch in {"=", ":", " ", "\t", "\f"}:
                key_end = j
                break
            j += 1

        raw_key = logical_line[:key_end]
        key = _unescape_properties(raw_key)
        if not key:
            continue

        # Advance past separator whitespace and at most one '=' or ':' plus following whitespace
        val_logical_idx = key_end
        while val_logical_idx < ln and logical_line[val_logical_idx] in {" ", "\t", "\f"}:
            val_logical_idx += 1
        if val_logical_idx < ln and logical_line[val_logical_idx] in {"=", ":"}:
            val_logical_idx += 1
            while val_logical_idx < ln and logical_line[val_logical_idx] in {" ", "\t", "\f"}:
                val_logical_idx += 1

        if key in excluded:
            continue
        if include_keys is not None and key not in include_keys:
            continue

        raw_val_logical = logical_line[val_logical_idx:]
        decoded_val = _unescape_properties(raw_val_logical)
        if not decoded_val.strip():
            continue

        # Map logical value start back to raw_text character offset
        remaining = val_logical_idx
        raw_val_start = last_end
        for chunk_raw_start, chunk_text in logical_chunks:
            if remaining < len(chunk_text):
                raw_val_start = chunk_raw_start + remaining
                break
            remaining -= len(chunk_text)

        units.append(
            SpanUnit(
                key=key,
                text=decoded_val,
                start=raw_val_start,
                end=last_end,
                encode=_encode_properties_value,
            )
        )

    return units


# ---------------------------------------------------------------------------
# Apple / iOS / macOS Localization Files (.strings)
# ---------------------------------------------------------------------------


def _unescape_strings_literal(inner: str) -> str:
    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
            elif nxt == "r":
                out.append("\r")
                i += 2
            elif nxt == "t":
                out.append("\t")
                i += 2
            elif nxt == '"':
                out.append('"')
                i += 2
            elif nxt == "\\":
                out.append("\\")
                i += 2
            elif nxt in {"U", "u"} and i + 6 <= n:
                hex_part = inner[i + 2 : i + 6]
                if all(c in "0123456789abcdefABCDEF" for c in hex_part):
                    out.append(chr(int(hex_part, 16)))
                    i += 6
                    continue
                out.append(nxt)
                i += 2
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _encode_strings_literal(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )
    return f'"{escaped}"'


def extract_strings_spans(
    raw_text: str,
    *,
    include_keys: set[str] | None = None,
    exclude_keys: set[str] | None = None,
) -> list[SpanUnit]:
    """Extract value spans from Apple `.strings` files while preserving comments and keys."""
    units: list[SpanUnit] = []
    excluded = exclude_keys or set()
    i = 0
    n = len(raw_text)

    def _skip_ws_and_comments() -> None:
        nonlocal i
        while i < n:
            ch = raw_text[i]
            if ch in {" ", "\t", "\r", "\n"}:
                i += 1
            elif raw_text.startswith("/*", i):
                end_idx = raw_text.find("*/", i + 2)
                if end_idx == -1:
                    raise ValueError("Malformed .strings file: unclosed /* ... */ comment.")
                i = end_idx + 2
            elif raw_text.startswith("//", i):
                nl_idx = raw_text.find("\n", i + 2)
                i = n if nl_idx == -1 else nl_idx + 1
            else:
                break

    def _read_quoted() -> tuple[int, int, str]:
        nonlocal i
        start_pos = i
        assert raw_text[i] == '"'
        i += 1
        while i < n:
            ch = raw_text[i]
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                end_pos = i + 1
                i = end_pos
                return start_pos, end_pos, _unescape_strings_literal(
                    raw_text[start_pos + 1 : end_pos - 1]
                )
            i += 1
        raise ValueError(f"Malformed .strings file: unclosed string literal at offset {start_pos}.")

    def _read_bare_token() -> str:
        nonlocal i
        start_pos = i
        while i < n and raw_text[i] not in {" ", "\t", "\r", "\n", "=", ";", '"', "/"}:
            i += 1
        if i == start_pos:
            raise ValueError(f"Malformed .strings file: unexpected character at offset {i}.")
        return raw_text[start_pos:i]

    while True:
        _skip_ws_and_comments()
        if i >= n:
            break

        if raw_text[i] == '"':
            _, _, key = _read_quoted()
        else:
            key = _read_bare_token()

        _skip_ws_and_comments()
        if i >= n:
            raise ValueError(f"Malformed .strings file: unexpected EOF after key {key!r}.")

        if raw_text[i] == ";":
            # Shorthand `"key";` entry with no explicit `= "value"`
            i += 1
            continue

        if raw_text[i] != "=":
            raise ValueError(
                f"Malformed .strings file: expected '=' after key {key!r} at offset {i}."
            )
        i += 1
        _skip_ws_and_comments()
        if i >= n or raw_text[i] != '"':
            raise ValueError(
                f"Malformed .strings file: expected quoted value for key {key!r} at offset {i}."
            )

        val_start, val_end, val = _read_quoted()
        _skip_ws_and_comments()
        if i >= n or raw_text[i] != ";":
            raise ValueError(
                f"Malformed .strings file: missing ';' after value for key {key!r} at offset {i}."
            )
        i += 1

        if key in excluded:
            continue
        if include_keys is not None and key not in include_keys:
            continue
        if not val.strip():
            continue

        units.append(
            SpanUnit(
                key=key,
                text=val,
                start=val_start,
                end=val_end,
                encode=_encode_strings_literal,
            )
        )

    return units
