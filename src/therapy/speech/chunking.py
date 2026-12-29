"""Paragraph-aware smart text chunking for ElevenLabs TTS.

Short and medium replies (`<= 300` chars) are sent as one single HTTP request
so ElevenLabs synthesizes natural multi-sentence prosody without micro-chunk
trailing sighs or inter-request splice gaps. Longer replies split primarily on
paragraph boundaries (`\\n\\n`), coalescing short edge or transitional paragraphs
(`< 120` chars) with an adjacent paragraph up to `~420` chars, and fall back to
sentence-boundary splitting only when a single paragraph exceeds `420` chars.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Final

SINGLE_CHUNK_MAX_CHARS: Final = 300
MIN_PARAGRAPH_CHARS: Final = 120
MAX_CHUNK_CHARS: Final = 420
FALLBACK_TARGET_CHARS: Final = 285
MIN_TAIL_CHARS: Final = 100
HARD_CAP_CHARS: Final = 900
TTS_TAIL_COALESCE_ENV: Final = "THERAPY_TTS_TAIL_COALESCE"
_TRUTHY_ENV: Final = frozenset({"1", "true", "yes", "on"})


def tts_tail_coalesce_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when post-S1 TTS tail coalescing is explicitly enabled."""
    source = os.environ if env is None else env
    return source.get(TTS_TAIL_COALESCE_ENV, "").strip().lower() in _TRUTHY_ENV

_PARAGRAPH_BREAK: Final = re.compile(r"\n[ \t]*\n+")
_TERMINAL_PUNCT: Final = frozenset(".?!…")
_MULTI_DOT_ABBREV: Final = re.compile(r"(?:[A-Za-zÀ-ÖØ-öø-ÿ]{1,3}\.){2,}")
_TOKEN_BOUNDARY_CHARS: Final = frozenset(" \t\n\r\"'“”‘’«»()[]{}¿¡—–-/")
_DQ_OPEN_BEFORE: Final = frozenset(" \t\n\r([{—–-¿¡/:'")
_DQ_CLOSE_AFTER: Final = frozenset(" \t\n\r.,!?;:…)]}—–-/'")
_DQ_OPEN_FORBID_AFTER: Final = frozenset(".,!?;:…)]}")
_DQ_CLOSE_FORBID_BEFORE: Final = frozenset("([{¿¡")

#: Common EN/PT/ES abbreviations whose trailing period must not end a sentence.
_ABBREVIATIONS: Final = frozenset(
    {
        "dr",
        "dra",
        "sr",
        "sra",
        "srta",
        "mr",
        "mrs",
        "ms",
        "mx",
        "prof",
        "profa",
        "rev",
        "st",
        "gen",
        "col",
        "lt",
        "sgt",
        "capt",
        "gov",
        "sen",
        "rep",
        "pres",
        "hon",
        "jr",
        "etc",
        "vs",
        "ex",
        "eg",
        "ie",
        "e.g",
        "i.e",
        "p.ex",
        "aprox",
        "fig",
        "vol",
        "no",
        "num",
        "tel",
        "av",
        "pag",
        "pág",
        "cap",
        "art",
        "min",
        "max",
        "máx",
        "seg",
        "inc",
        "ltd",
        "co",
        "corp",
        "dept",
        "est",
        "obs",
        "ref",
        "jan",
        "feb",
        "fev",
        "mar",
        "abr",
        "apr",
        "jun",
        "jul",
        "ago",
        "aug",
        "set",
        "sep",
        "sept",
        "out",
        "oct",
        "nov",
        "dez",
        "dec",
        "a.m",
        "p.m",
        "u.s",
        "u.s.a",
        "u.k",
        "e.u.a",
        "ph.d",
    }
)


def _match_paired_delimiters(
    text: str,
) -> tuple[
    set[int],
    set[int],
    set[int],
    set[int],
    set[int],
    set[int],
    set[int],
    set[int],
]:
    """Identify balanced opener/closer positions for `(...)`, `“...”`, `«...»`, `"..."`.

    Unmatched stray delimiters (such as an unclosed quote or an inch mark like `5"`)
    are omitted so they never suppress sentence splitting for the rest of a paragraph.
    """
    paren_open: set[int] = set()
    paren_close: set[int] = set()
    curly_open: set[int] = set()
    curly_close: set[int] = set()
    guil_open: set[int] = set()
    guil_close: set[int] = set()

    paren_stack: list[int] = []
    curly_stack: list[int] = []
    guil_stack: list[int] = []
    dq_open: set[int] = set()
    dq_close: set[int] = set()
    dq_stack: list[int] = []
    length = len(text)

    for idx, ch in enumerate(text):
        if ch == "(":
            paren_stack.append(idx)
        elif ch == ")" and paren_stack:
            paren_open.add(paren_stack.pop())
            paren_close.add(idx)
        elif ch == "“":
            curly_stack.append(idx)
        elif ch == "”" and curly_stack:
            curly_open.add(curly_stack.pop())
            curly_close.add(idx)
        elif ch == "«":
            guil_stack.append(idx)
        elif ch == "»" and guil_stack:
            guil_open.add(guil_stack.pop())
            guil_close.add(idx)
        elif ch == '"':
            prev_ch = text[idx - 1] if idx > 0 else ""
            next_ch = text[idx + 1] if idx + 1 < length else ""
            can_open = (
                (idx == 0 or prev_ch in _DQ_OPEN_BEFORE)
                and idx + 1 < length
                and not next_ch.isspace()
                and next_ch not in _DQ_OPEN_FORBID_AFTER
            )
            can_close = (
                idx > 0
                and not prev_ch.isspace()
                and prev_ch not in _DQ_CLOSE_FORBID_BEFORE
                and (idx + 1 == length or next_ch in _DQ_CLOSE_AFTER)
            )
            if can_open and not can_close:
                dq_stack.append(idx)
            elif can_close and not can_open:
                if dq_stack:
                    dq_open.add(dq_stack.pop())
                    dq_close.add(idx)
            elif can_open and can_close:
                if dq_stack:
                    dq_open.add(dq_stack.pop())
                    dq_close.add(idx)
                else:
                    dq_stack.append(idx)

    return (
        paren_open,
        paren_close,
        curly_open,
        curly_close,
        guil_open,
        guil_close,
        dq_open,
        dq_close,
    )


def _is_abbreviation(text: str, dot_index: int) -> bool:
    """Whether the single `.` at `dot_index` terminates an abbreviation or initial."""
    start = dot_index
    while start > 0 and text[start - 1] not in _TOKEN_BOUNDARY_CHARS:
        start -= 1
    token = text[start : dot_index + 1]
    core = token[:-1]
    if not core:
        return False
    if core.lower() in _ABBREVIATIONS:
        return True
    if "." in core and _MULTI_DOT_ABBREV.fullmatch(token) is not None:
        return True
    return len(core) == 1 and core.isalpha()


def _find_sentence_boundaries(text: str) -> list[int]:
    """Return split indices right after sentence-ending punctuation outside quotes/parens."""
    (
        paren_open,
        paren_close,
        curly_open,
        curly_close,
        guil_open,
        guil_close,
        dq_open,
        dq_close,
    ) = _match_paired_delimiters(text)

    boundaries: list[int] = []
    paren = 0
    curly = 0
    guil = 0
    dquote = 0
    idx = 0
    length = len(text)

    while idx < length:
        if idx in paren_open:
            paren += 1
            idx += 1
            continue
        if idx in paren_close:
            paren -= 1
            idx += 1
            continue
        if idx in curly_open:
            curly += 1
            idx += 1
            continue
        if idx in curly_close:
            curly -= 1
            idx += 1
            continue
        if idx in guil_open:
            guil += 1
            idx += 1
            continue
        if idx in guil_close:
            guil -= 1
            idx += 1
            continue
        if idx in dq_open:
            dquote += 1
            idx += 1
            continue
        if idx in dq_close:
            dquote -= 1
            idx += 1
            continue

        if text[idx] not in _TERMINAL_PUNCT:
            idx += 1
            continue

        end = idx
        while end < length and text[end] in _TERMINAL_PUNCT:
            end += 1
        punct = text[idx:end]

        if punct == ".":
            if (
                end < length
                and not text[end].isspace()
                and end not in paren_close
                and end not in curly_close
                and end not in guil_close
                and end not in dq_close
            ):
                # Decimal (3.14), URL, or mid-abbreviation dot (e.g.) — not a sentence end.
                idx = end
                continue
            if _is_abbreviation(text, idx):
                idx = end
                continue

        was_enclosed = (paren + curly + guil + dquote) > 0
        closed_any = False
        cursor = end
        while cursor < length:
            if cursor in paren_close:
                paren -= 1
                closed_any = True
                cursor += 1
            elif cursor in curly_close:
                curly -= 1
                closed_any = True
                cursor += 1
            elif cursor in guil_close:
                guil -= 1
                closed_any = True
                cursor += 1
            elif cursor in dq_close:
                dquote -= 1
                closed_any = True
                cursor += 1
            else:
                break

        now_enclosed = (paren + curly + guil + dquote) > 0
        if not now_enclosed and cursor < length and text[cursor].isspace():
            next_word = cursor
            while next_word < length and text[next_word].isspace():
                next_word += 1
            if next_word < length:
                is_ellipsis = punct == "…" or (len(punct) >= 2 and set(punct) == {"."})
                if is_ellipsis and text[next_word].islower():
                    idx = cursor
                    continue
                if not (was_enclosed and closed_any and text[next_word].islower()):
                    boundaries.append(cursor)

        idx = cursor

    return boundaries


def _hard_cap_split(text: str, *, hard_cap_chars: int, min_tail_chars: int) -> tuple[str, str]:
    """Gracefully split an unpunctuated run longer than `hard_cap_chars` without data loss."""
    target = hard_cap_chars
    if len(text) - target < min_tail_chars and len(text) >= 2 * min_tail_chars:
        target = len(text) // 2

    # Prefer a whitespace boundary at or before `target` that keeps both sides healthy.
    space_left = text.rfind(" ", 0, target + 1)
    if space_left >= min_tail_chars and len(text) - space_left - 1 >= min_tail_chars:
        return text[:space_left].strip(), text[space_left:].strip()

    # Accept a whitespace boundary to the right of `target` only when it stays
    # within `hard_cap_chars` and keeps both sides at least `min_tail_chars`.
    space_right = text.find(" ", target)
    if (
        0 < space_right <= hard_cap_chars
        and space_right >= min_tail_chars
        and len(text) - space_right - 1 >= min_tail_chars
    ):
        return text[:space_right].strip(), text[space_right:].strip()

    # Single unbroken token with no usable space inside `hard_cap_chars`:
    # hard slice without dropping chars so no chunk exceeds `hard_cap_chars`.
    head = text[:target].rstrip()
    tail = text[target:].lstrip()
    if head and tail:
        return head, tail
    return text[:target], text[target:]


def _split_long_paragraph(
    paragraph: str,
    *,
    max_chunk_chars: int,
    fallback_target_chars: int,
    min_tail_chars: int,
    hard_cap_chars: int,
) -> list[str]:
    """Split a single paragraph exceeding `max_chunk_chars` at sentence boundaries."""
    chunks: list[str] = []
    remaining = paragraph

    while len(remaining) > max_chunk_chars:
        boundaries = _find_sentence_boundaries(remaining)
        valid = [
            pos
            for pos in boundaries
            if len(remaining[:pos].strip()) >= min_tail_chars
            and len(remaining[pos:].strip()) >= min_tail_chars
        ]
        in_cap = [pos for pos in valid if len(remaining[:pos].strip()) <= max_chunk_chars]

        cut: int | None = None
        if in_cap:
            cut = min(
                in_cap,
                key=lambda pos: (abs(len(remaining[:pos].strip()) - fallback_target_chars), pos),
            )
        else:
            within_hard = [
                pos for pos in valid if len(remaining[:pos].strip()) <= hard_cap_chars
            ]
            if within_hard:
                cut = within_hard[0]

        if cut is not None:
            chunks.append(remaining[:cut].strip())
            remaining = remaining[cut:].strip()
            continue

        if len(remaining) <= hard_cap_chars:
            break

        head, tail = _hard_cap_split(
            remaining, hard_cap_chars=hard_cap_chars, min_tail_chars=min_tail_chars
        )
        chunks.append(head)
        remaining = tail

    if remaining:
        chunks.append(remaining)
    return chunks


def _coalesce_segments(
    segments: list[str],
    separators: list[str],
    *,
    threshold_chars: int,
    max_combined_chars: int | None,
) -> None:
    """In-place merge of segments shorter than `threshold_chars` into their best neighbor."""
    while len(segments) > 1:
        short_indices = [
            idx for idx, seg in enumerate(segments) if len(seg) < threshold_chars
        ]
        if not short_indices:
            return

        # Always merge the shortest eligible segment first so adjacent tiny paragraphs
        # coalesce with each other before attaching to a large neighbor.
        short_indices.sort(key=lambda idx: (len(segments[idx]), idx))
        merged_any = False

        for idx in short_indices:
            candidates: list[tuple[int, int, str]] = []  # (combined_len, merge_idx, side)
            if idx > 0:
                left_len = len(segments[idx - 1]) + len(separators[idx - 1]) + len(segments[idx])
                if max_combined_chars is None or left_len <= max_combined_chars:
                    candidates.append((left_len, idx - 1, "left"))
            if idx + 1 < len(segments):
                right_len = len(segments[idx]) + len(separators[idx]) + len(segments[idx + 1])
                if max_combined_chars is None or right_len <= max_combined_chars:
                    candidates.append((right_len, idx, "right"))
            if not candidates:
                continue

            if len(candidates) == 2 and candidates[0][0] == candidates[1][0]:
                # Tie-break: colons introduce the next paragraph; otherwise prefer preceding.
                chosen = candidates[1] if segments[idx].endswith(":") else candidates[0]
            else:
                chosen = min(candidates, key=lambda item: item[0])

            merge_at = chosen[1]
            segments[merge_at] = (
                segments[merge_at] + separators[merge_at] + segments[merge_at + 1]
            )
            del segments[merge_at + 1]
            del separators[merge_at]
            merged_any = True
            break

        if not merged_any:
            return


def chunk_elevenlabs_text(
    text: str,
    *,
    single_chunk_max_chars: int = SINGLE_CHUNK_MAX_CHARS,
    min_paragraph_chars: int = MIN_PARAGRAPH_CHARS,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
    fallback_target_chars: int = FALLBACK_TARGET_CHARS,
    min_tail_chars: int = MIN_TAIL_CHARS,
    hard_cap_chars: int = HARD_CAP_CHARS,
) -> list[str]:
    """Split reply text into prosody-safe ElevenLabs synthesis chunks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [
        " ".join(para.split())
        for para in _PARAGRAPH_BREAK.split(normalized)
    ]
    paragraphs = [para for para in paragraphs if para]
    if not paragraphs:
        return []

    whole = "\n\n".join(paragraphs)
    if len(whole) <= single_chunk_max_chars:
        return [whole]

    segments: list[str] = []
    separators: list[str] = []
    for para_idx, para in enumerate(paragraphs):
        pieces = (
            _split_long_paragraph(
                para,
                max_chunk_chars=max_chunk_chars,
                fallback_target_chars=fallback_target_chars,
                min_tail_chars=min_tail_chars,
                hard_cap_chars=hard_cap_chars,
            )
            if len(para) > max_chunk_chars
            else [para]
        )
        for piece_idx, piece in enumerate(pieces):
            if segments:
                separators.append("\n\n" if piece_idx == 0 and para_idx > 0 else " ")
            segments.append(piece)

    # Pass 1: coalesce short paragraphs (< 120 chars) with neighbors up to ~420 chars.
    _coalesce_segments(
        segments,
        separators,
        threshold_chars=min_paragraph_chars,
        max_combined_chars=max_chunk_chars,
    )
    # Pass 2: coalesce remaining micro-chunks / orphan tails (< 100 chars)
    # with neighbors while strictly respecting `hard_cap_chars`.
    _coalesce_segments(
        segments,
        separators,
        threshold_chars=min_tail_chars,
        max_combined_chars=hard_cap_chars,
    )
    return segments
