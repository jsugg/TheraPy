"""Bounded, fully local extraction and OCR for owner-curated research sources."""

from __future__ import annotations

import io
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

from therapy.observability import clock

if TYPE_CHECKING:
    from PIL.Image import Image

MAX_SOURCE_BYTES = 25 * 1024 * 1024
MAX_SOURCE_PAGES = 300
MAX_SOURCE_CHARS = 5_000_000
MAX_IMAGE_PIXELS = 40_000_000
OCR_REVIEW_THRESHOLD = 0.75
OCR_TIMEOUT_SECONDS = 30

SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".tif": "image",
    ".tiff": "image",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
}
_IGNORED_HTML: frozenset[str] = frozenset(
    {
        "script", "style", "noscript", "template", "nav", "header", "footer",
        "form", "svg", "datalist", "iframe", "canvas", "noframes", "noembed",
    }
)
_NON_VISIBLE_HTML: frozenset[str] = frozenset(
    {
        "script", "style", "noscript", "template", "svg",
        "datalist", "iframe", "canvas", "noframes", "noembed",
    }
)
_KNOWN_INPUT_TYPES: frozenset[str] = frozenset(
    {
        "hidden", "text", "search", "tel", "url", "email", "password",
        "date", "month", "week", "time", "datetime-local", "number",
        "range", "color", "checkbox", "radio", "file", "submit",
        "image", "reset", "button",
    }
)
_NON_VISIBLE_INPUT_TYPES: frozenset[str] = frozenset(
    {"hidden", "checkbox", "radio", "file", "range", "color", "password", "image"}
)
_PLACEHOLDER_INPUT_TYPES: frozenset[str] = frozenset(
    {"text", "search", "url", "tel", "email", "number", "password"}
)
_HTML_VOID_TAGS: frozenset[str] = frozenset(
    {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }
)
_HTML_P_CLOSING_TAGS: frozenset[str] = frozenset(
    {
        "address", "article", "aside", "blockquote", "dd", "details", "dialog",
        "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form",
        "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "li",
        "main", "menu", "nav", "ol", "optgroup", "option", "p", "pre", "search",
        "section", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
    }
)
# Map each start tag to (open ancestor tags it implicitly closes, scope barrier tags).
_IMPLICIT_CLOSE_RULES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "li": (frozenset({"li"}), frozenset({"ul", "ol", "menu", "template"})),
    "dt": (frozenset({"dt", "dd"}), frozenset({"dl", "template"})),
    "dd": (frozenset({"dt", "dd"}), frozenset({"dl", "template"})),
    "option": (frozenset({"option"}), frozenset({"select", "datalist", "optgroup", "template"})),
    "optgroup": (frozenset({"optgroup", "option"}), frozenset({"select", "template"})),
    "tr": (frozenset({"tr", "td", "th"}), frozenset({"table", "template"})),
    "td": (frozenset({"td", "th"}), frozenset({"tr", "table", "template"})),
    "th": (frozenset({"td", "th"}), frozenset({"tr", "table", "template"})),
    "thead": (frozenset({"thead", "tbody", "tfoot", "tr", "td", "th"}), frozenset({"table", "template"})),
    "tbody": (frozenset({"thead", "tbody", "tfoot", "tr", "td", "th"}), frozenset({"table", "template"})),
    "tfoot": (frozenset({"thead", "tbody", "tfoot", "tr", "td", "th"}), frozenset({"table", "template"})),
}
_VALID_CSS_DISPLAY_VALUES: frozenset[str] = frozenset(
    {
        "none", "block", "inline", "inline-block", "flex", "inline-flex",
        "grid", "inline-grid", "table", "inline-table", "table-row",
        "table-cell", "table-caption", "table-column", "table-column-group",
        "table-row-group", "table-header-group", "table-footer-group",
        "list-item", "contents", "flow-root", "ruby", "ruby-base", "ruby-text",
        "ruby-base-container", "ruby-text-container", "run-in",
        "initial", "inherit", "unset", "revert", "revert-layer",
    }
)
_VALID_CSS_VISIBILITY_VALUES: frozenset[str] = frozenset(
    {
        "visible", "hidden", "collapse",
        "initial", "inherit", "unset", "revert", "revert-layer",
    }
)
_CSS_IMPORTANT_RE = re.compile(r"\s*!\s*important\s*\Z")
_HTML_NUMBER_RE = re.compile(
    r"^-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?\Z", re.ASCII
)
_HTML_DATE_RE = re.compile(r"^(\d{4,})-(\d{2})-(\d{2})\Z", re.ASCII)
_HTML_MONTH_RE = re.compile(r"^(\d{4,})-(\d{2})\Z", re.ASCII)
_HTML_WEEK_RE = re.compile(r"^(\d{4,})-W(\d{2})\Z", re.ASCII)
_HTML_TIME_RE = re.compile(
    r"^(\d{2}):(\d{2})(?::(\d{2})(?:\.\d{1,3})?)?\Z", re.ASCII
)
_HTML_DATETIME_RE = re.compile(
    r"^(\d{4,})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.\d{1,3})?)?\Z",
    re.ASCII,
)
_ATTR_SEL_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*([~|^$*]?=)\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\]]+)))?$"
)


def _strip_css_comments(css: str) -> str:
    """Strip CSS `/* ... */` comments outside quoted strings."""
    out: list[str] = []
    i = 0
    n = len(css)
    quote: str | None = None
    while i < n:
        ch = css[i]
        if quote is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(css[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and css[i + 1] == "*":
            end = css.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_css_declarations(block: str) -> list[tuple[str, str, bool]]:
    """Split a CSS declaration list respecting quoted strings and parentheses."""
    cleaned = _strip_css_comments(block)
    chunks: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    paren = 0
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(cleaned[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            paren += 1
            buf.append(ch)
        elif ch == ")":
            paren = max(0, paren - 1)
            buf.append(ch)
        elif ch == ";" and paren == 0:
            chunks.append("".join(buf))
            buf.clear()
        else:
            buf.append(ch)
        i += 1
    if buf:
        chunks.append("".join(buf))
    decls: list[tuple[str, str, bool]] = []
    for chunk in chunks:
        # Split on first ':' outside quotes/parens.
        q2: str | None = None
        p2 = 0
        colon = -1
        for idx, ch in enumerate(chunk):
            if q2 is not None:
                if ch == q2 and (idx == 0 or chunk[idx - 1] != "\\"):
                    q2 = None
                continue
            if ch in ("'", '"'):
                q2 = ch
            elif ch == "(":
                p2 += 1
            elif ch == ")":
                p2 = max(0, p2 - 1)
            elif ch == ":" and p2 == 0:
                colon = idx
                break
        if colon <= 0:
            continue
        raw_prop = chunk[:colon].strip()
        raw_val = chunk[colon + 1 :].strip()
        if not raw_prop or not raw_val:
            continue
        prop = raw_prop if raw_prop.startswith("--") else raw_prop.lower()
        important = bool(_CSS_IMPORTANT_RE.search(raw_val))
        val = _CSS_IMPORTANT_RE.sub("", raw_val).strip() if important else raw_val
        decls.append((prop, val, important))
    return decls


def _resolve_css_vars(
    value: str, custom_props: Mapping[str, str], depth: int = 0
) -> str | None:
    """Resolve CSS `var(--name[, fallback])` references up to bounded recursion depth."""
    if "var(" not in value.lower():
        return value
    if depth >= 8:
        return None
    low = value.lower()
    pos = low.find("var(")
    if pos < 0:
        return value
    # Find matching closing parenthesis.
    i = pos + 4
    n = len(value)
    paren = 1
    quote: str | None = None
    comma = -1
    while i < n and paren > 0:
        ch = value[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
            if paren == 0:
                break
        elif ch == "," and paren == 1 and comma < 0:
            comma = i
        i += 1
    if paren != 0:
        return None
    inner_end = i
    if comma >= 0:
        var_name = value[pos + 4 : comma].strip()
        fallback: str | None = value[comma + 1 : inner_end].strip()
    else:
        var_name = value[pos + 4 : inner_end].strip()
        fallback = None
    if not var_name.startswith("--"):
        return None
    replacement = custom_props.get(var_name)
    if replacement is None:
        if fallback is None:
            return None
        replacement = fallback
    resolved_rep = _resolve_css_vars(replacement, custom_props, depth + 1)
    if resolved_rep is None:
        return None
    combined = value[:pos] + resolved_rep + value[inner_end + 1 :]
    return _resolve_css_vars(combined, custom_props, depth + 1)


@dataclass(frozen=True, slots=True)
class _CompoundSelector:
    tag: str | None
    elem_id: str | None
    classes: tuple[str, ...]
    attrs: tuple[tuple[str, str | None, str | None], ...]
    root_only: bool
    specificity: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _CSSRule:
    # Sequence of (combinator, compound) from right to left; combinator is "" | " " | ">".
    parts: tuple[tuple[str, _CompoundSelector], ...]
    specificity: tuple[int, int, int]
    order: int
    declarations: tuple[tuple[str, str, bool], ...]


def _parse_compound_selector(token: str) -> _CompoundSelector | None:
    s = token.strip()
    if not s:
        return None
    tag: str | None = None
    elem_id: str | None = None
    classes: list[str] = []
    attrs: list[tuple[str, str | None, str | None]] = []
    root_only = False
    i = 0
    n = len(s)
    if s[0] == "*":
        i = 1
    elif s[0].isalpha():
        j = i
        while j < n and (s[j].isalnum() or s[j] in ("-", "_")):
            j += 1
        tag = s[i:j].lower()
        i = j
    while i < n:
        ch = s[i]
        if ch == "#":
            j = i + 1
            while j < n and (s[j].isalnum() or s[j] in ("-", "_")):
                j += 1
            if j == i + 1:
                return None
            elem_id = s[i + 1 : j]
            i = j
        elif ch == ".":
            j = i + 1
            while j < n and (s[j].isalnum() or s[j] in ("-", "_")):
                j += 1
            if j == i + 1:
                return None
            classes.append(s[i + 1 : j])
            i = j
        elif ch == "[":
            end = s.find("]", i + 1)
            if end < 0:
                return None
            m = _ATTR_SEL_RE.match(s[i + 1 : end].strip())
            if m is None:
                return None
            attr_name = m.group(1).lower()
            op = m.group(2)
            val = (
                m.group(3)
                if m.group(3) is not None
                else (m.group(4) if m.group(4) is not None else m.group(5))
            )
            attrs.append((attr_name, op, val))
            i = end + 1
        elif ch == ":":
            if s[i:].lower().startswith(":root"):
                root_only = True
                i += 5
            else:
                # Dynamic/unsupported pseudo-classes (:hover, :focus, etc.) do not apply statically.
                return None
        else:
            return None
    spec = (
        1 if elem_id is not None else 0,
        len(classes) + len(attrs) + (1 if root_only else 0),
        1 if tag is not None else 0,
    )
    return _CompoundSelector(
        tag=tag,
        elem_id=elem_id,
        classes=tuple(classes),
        attrs=tuple(attrs),
        root_only=root_only,
        specificity=spec,
    )


def _parse_selector(raw_sel: str) -> tuple[tuple[tuple[str, _CompoundSelector], ...], tuple[int, int, int]] | None:
    s = raw_sel.strip()
    if not s or "+" in s or "~" in s:
        return None
    tokens: list[str] = []
    buf: list[str] = []
    bracket = 0
    quote: str | None = None
    for ch in s:
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "[":
            bracket += 1
            buf.append(ch)
        elif ch == "]":
            bracket = max(0, bracket - 1)
            buf.append(ch)
        elif bracket == 0 and ch == ">":
            if buf:
                tokens.append("".join(buf).strip())
                buf.clear()
            tokens.append(">")
        elif bracket == 0 and ch.isspace():
            if buf:
                tokens.append("".join(buf).strip())
                buf.clear()
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf).strip())
    if not tokens:
        return None
    parsed: list[tuple[str, _CompoundSelector]] = []
    pending_comb = ""
    spec_a = spec_b = spec_c = 0
    for tok in tokens:
        if tok == ">":
            pending_comb = ">"
            continue
        comp = _parse_compound_selector(tok)
        if comp is None:
            return None
        comb = pending_comb if pending_comb else (" " if parsed else "")
        parsed.append((comb, comp))
        spec_a += comp.specificity[0]
        spec_b += comp.specificity[1]
        spec_c += comp.specificity[2]
        pending_comb = ""
    if not parsed:
        return None
    return tuple(parsed), (spec_a, spec_b, spec_c)


def _parse_stylesheet(css: str, start_order: int = 0) -> list[_CSSRule]:
    """Parse `<style>` rules relevant to visibility/display/custom properties."""
    cleaned = _strip_css_comments(css)
    rules: list[_CSSRule] = []
    order = start_order
    i = 0
    n = len(cleaned)

    def _scan_block(pos: int) -> tuple[str, int]:
        depth = 1
        j = pos
        quote: str | None = None
        while j < n and depth > 0:
            ch = cleaned[j]
            if quote is not None:
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == quote:
                    quote = None
                j += 1
                continue
            if ch in ("'", '"'):
                quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[pos:j], j + 1
            j += 1
        return cleaned[pos:n], n

    while i < n:
        while i < n and cleaned[i].isspace():
            i += 1
        if i >= n:
            break
        brace = cleaned.find("{", i)
        semi = cleaned.find(";", i)
        if semi >= 0 and (brace < 0 or semi < brace):
            i = semi + 1
            continue
        if brace < 0:
            break
        prelude = cleaned[i:brace].strip()
        body, i = _scan_block(brace + 1)
        if prelude.startswith("@"):
            low_p = prelude.lower()
            if low_p.startswith("@media") and "print" not in low_p:
                nested = _parse_stylesheet(body, start_order=order)
                rules.extend(nested)
                order += len(nested)
            continue
        decls = tuple(_split_css_declarations(body))
        if not decls:
            continue
        for raw_sel in prelude.split(","):
            parsed_sel = _parse_selector(raw_sel)
            if parsed_sel is None:
                continue
            parts, spec = parsed_sel
            rules.append(_CSSRule(parts=parts, specificity=spec, order=order, declarations=decls))
            order += 1
    return rules


class _StyleCollector(HTMLParser):
    """Collect active `<style>` blocks (excluding `<template>`/`<noscript>`)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._skip_depth = 0
        self._in_style = False
        self._buf: list[str] = []
        self.rules: list[_CSSRule] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag in {"template", "noscript"}:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and tag == "style":
            self._in_style = True
            self._buf.clear()

    def handle_endtag(self, tag: str) -> None:
        if tag in {"template", "noscript"}:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._in_style and tag == "style":
            self._in_style = False
            css = "".join(self._buf)
            self._buf.clear()
            self.rules.extend(_parse_stylesheet(css, start_order=len(self.rules)))

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._buf.append(data)


def _extract_stylesheet_rules(raw_html: str) -> tuple[_CSSRule, ...]:
    if "<style" not in raw_html.casefold():
        return ()
    collector = _StyleCollector()
    collector.feed(raw_html)
    collector.close()
    return tuple(collector.rules)


@dataclass(frozen=True, slots=True)
class _OpenElem:
    tag: str
    elem_id: str
    classes: frozenset[str]
    attrs: Mapping[str, str]
    effective_display_none: bool
    effective_ignored: bool
    visibility_hidden: bool
    custom_props: Mapping[str, str]
    is_visible_block: bool


def _compound_matches(comp: _CompoundSelector, elem: _OpenElem, *, is_root: bool) -> bool:
    if comp.root_only and not (elem.tag == "html" or is_root):
        return False
    if comp.tag is not None and elem.tag != comp.tag:
        return False
    if comp.elem_id is not None and elem.elem_id != comp.elem_id:
        return False
    if comp.classes and not all(cls in elem.classes for cls in comp.classes):
        return False
    for attr_name, op, expected in comp.attrs:
        if attr_name not in elem.attrs:
            return False
        if op is None or expected is None:
            continue
        actual = elem.attrs[attr_name]
        if op == "=" and actual != expected:
            return False
        if op == "~=" and expected not in actual.split():
            return False
        if op == "|=" and not (actual == expected or actual.startswith(expected + "-")):
            return False
        if op == "^=" and (not expected or not actual.startswith(expected)):
            return False
        if op == "$=" and (not expected or not actual.endswith(expected)):
            return False
        if op == "*=" and (not expected or expected not in actual):
            return False
    return True


def _rule_matches(rule: _CSSRule, chain: Sequence[_OpenElem]) -> bool:
    parts = rule.parts
    if not chain or not _compound_matches(parts[-1][1], chain[-1], is_root=len(chain) == 1):
        return False
    idx = len(parts) - 2
    pos = len(chain) - 2
    while idx >= 0:
        comb = parts[idx + 1][0]
        comp = parts[idx][1]
        if comb == ">":
            if pos < 0 or not _compound_matches(comp, chain[pos], is_root=pos == 0):
                return False
            pos -= 1
            idx -= 1
        else:
            found = False
            while pos >= 0:
                if _compound_matches(comp, chain[pos], is_root=pos == 0):
                    found = True
                    pos -= 1
                    break
                pos -= 1
            if not found:
                return False
            idx -= 1
    return True


def _normalize_input_type(raw_type: str) -> str:
    """Resolve an HTML `<input type>` attribute per HTML5 (no whitespace trimming)."""
    cleaned = raw_type.lower()
    return cleaned if cleaned in _KNOWN_INPUT_TYPES else "text"


def _is_valid_calendar_date(year: int, month: int, day: int) -> bool:
    """Validate Gregorian calendar dates across all HTML5 years (>= 0001, incl. 5+ digits)."""
    if year < 1 or not (1 <= month <= 12) or day < 1:
        return False
    is_leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days_in_month = (
        31,
        29 if is_leap else 28,
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    )[month - 1]
    return day <= days_in_month


def _is_valid_iso_week(year: int, week: int) -> bool:
    if year < 1 or not (1 <= week <= 53):
        return False
    # Gregorian calendar ISO week counts repeat exactly every 400 years.
    equiv_year = ((year - 1) % 400) + 2001
    try:
        date.fromisocalendar(equiv_year, week, 1)
    except ValueError:
        return False
    return True


def _is_valid_clock_time(hour: int, minute: int, second: int) -> bool:
    return 0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59


def _sanitize_input_value(
    input_type: str, raw_value: str, *, multiple: bool = False
) -> str:
    """Apply HTML5 value sanitization so invalid or whitespace values collapse to empty."""
    if input_type == "number":
        if not _HTML_NUMBER_RE.match(raw_value):
            return ""
        try:
            return raw_value if math.isfinite(float(raw_value)) else ""
        except (ValueError, OverflowError):
            return ""
    if input_type == "email":
        no_breaks = raw_value.replace("\r", "").replace("\n", "")
        if multiple:
            return ",".join(part.strip(" \t\f") for part in no_breaks.split(","))
        return no_breaks.strip(" \t\f")
    if input_type == "url":
        return raw_value.replace("\r", "").replace("\n", "").strip(" \t\f")
    if input_type in {"text", "search", "tel", "password"}:
        return raw_value.replace("\r", "").replace("\n", "")
    if input_type == "date":
        m = _HTML_DATE_RE.match(raw_value)
        if m is None:
            return ""
        return (
            raw_value
            if _is_valid_calendar_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            else ""
        )
    if input_type == "month":
        m = _HTML_MONTH_RE.match(raw_value)
        if m is None:
            return ""
        year, month = int(m.group(1)), int(m.group(2))
        return raw_value if year >= 1 and 1 <= month <= 12 else ""
    if input_type == "week":
        m = _HTML_WEEK_RE.match(raw_value)
        if m is None:
            return ""
        return raw_value if _is_valid_iso_week(int(m.group(1)), int(m.group(2))) else ""
    if input_type == "time":
        m = _HTML_TIME_RE.match(raw_value)
        if m is None:
            return ""
        sec = int(m.group(3)) if m.group(3) is not None else 0
        return (
            raw_value
            if _is_valid_clock_time(int(m.group(1)), int(m.group(2)), sec)
            else ""
        )
    if input_type == "datetime-local":
        m = _HTML_DATETIME_RE.match(raw_value)
        if m is None:
            return ""
        sec = int(m.group(6)) if m.group(6) is not None else 0
        return (
            raw_value
            if _is_valid_calendar_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            and _is_valid_clock_time(int(m.group(4)), int(m.group(5)), sec)
            else ""
        )
    return raw_value
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SPACE_RE = re.compile(r"\s+")
_SLUG_RE = re.compile(r"[^a-z0-9]+")

type OCROutcome = Literal["success", "timeout", "error", "skipped"]
type OCRStageOutcome = Literal["success", "error", "timeout", "rejected"]


def _record_metric(name: str, value: float, attributes: dict[str, str]) -> None:
    """Record content-free OCR telemetry through the shared manifest guard."""
    from therapy.observability import telemetry

    telemetry.record_metric(name, value, attributes)


def _record_ocr_run(
    outcome: OCROutcome,
    *,
    duration: float | None = None,
    count: int = 1,
) -> None:
    """Record an aggregate OCR attempt using only manifest enums."""
    _record_metric("therapy_ocr_runs_total", float(count), {"outcome": outcome})
    _record_metric("therapy_ocr_pages_total", float(count), {"outcome": outcome})
    if duration is not None and outcome != "skipped":
        _record_metric("therapy_ocr_seconds", duration, {"outcome": outcome})


def _record_ocr_stage(duration: float, outcome: OCRStageOutcome) -> None:
    """Record the OCR portion of research extraction without page labels."""
    _record_metric(
        "therapy_research_stage_seconds",
        duration,
        {"stage": "ocr", "outcome": outcome},
    )


def _emit_ocr_validation(outcome: str, error_type: str | None) -> None:
    """Emit the one-time local OCR backend validity result."""
    from therapy.observability import logging as observability_logging

    observability_logging.emit_event(
        "research_ocr_cold_start",
        component="research_ocr",
        operation="validate_backend",
        outcome=outcome,
        severity=logging.INFO if outcome == "success" else logging.ERROR,
        error_type=error_type,
    )


@dataclass(frozen=True, slots=True)
class OCRBlock:
    """One locally recognized text region."""

    text: str
    confidence: float
    bbox: tuple[int, int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class SourceBlock:
    """Stable citation block extracted from a source."""

    anchor: str
    text: str
    extraction_method: str
    page: int | None = None
    heading: str | None = None
    confidence: float | None = None
    needs_review: bool = False
    bbox: tuple[int, int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class ExtractedSource:
    """Normalized source content plus extraction audit metadata."""

    format: str
    media_type: str
    markdown: str
    blocks: tuple[SourceBlock, ...]
    status: str
    ocr_metadata: dict[str, object]


class OCRBackend(Protocol):
    """Local OCR boundary used by image and scanned-PDF extractors."""

    @property
    def metadata(self) -> dict[str, object]: ...

    def recognize(self, image: Image) -> list[OCRBlock]: ...


@runtime_checkable
class _PdfDocument(Protocol):
    """Runtime-checked PyMuPDF document surface used during local ingest."""

    needs_pass: object
    page_count: object

    def load_page(self, page_id: int) -> object: ...

    def close(self) -> None: ...


@runtime_checkable
class _PdfPage(Protocol):
    """Runtime-checked PyMuPDF page surface."""

    def get_text(self, option: str) -> object: ...

    def get_pixmap(self, *, dpi: int, alpha: bool, annots: bool) -> object: ...


@runtime_checkable
class _PdfPixmap(Protocol):
    """Runtime-checked rendered-page surface."""

    width: object
    height: object

    def tobytes(self, output: str) -> object: ...


def _runtime_value(value: object) -> object:
    """Erase incomplete third-party hints before runtime protocol checks."""
    return value


def _slug(value: str) -> str:
    slug = _SLUG_RE.sub("-", value.casefold()).strip("-")
    return slug[:80] or "section"


def _decode_text(data: bytes) -> str:
    if b"\x00" in data:
        raise ValueError("text source contains NUL bytes")
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("text source must be UTF-8 encoded")
    if len(text) > MAX_SOURCE_CHARS:
        raise ValueError("source exceeds character limit")
    return text


def _normalize(value: str) -> str:
    return _SPACE_RE.sub(" ", value).strip()


def validate_input(data: bytes, filename: str, declared_type: str | None) -> str:
    if not data:
        raise ValueError("source file is empty")
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError("source exceeds 25 MiB limit")
    if Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError("filename must not contain a path")
    suffix = Path(filename).suffix.casefold()
    format_ = SUPPORTED_EXTENSIONS.get(suffix)
    if format_ is None:
        raise ValueError("unsupported source format")
    if format_ == "pdf" and not data.startswith(b"%PDF-"):
        raise ValueError("PDF extension does not match file signature")
    if format_ == "image":
        valid_signature = (
            data.startswith(b"\x89PNG\r\n\x1a\n")
            if suffix == ".png"
            else data.startswith(b"\xff\xd8\xff")
            if suffix in {".jpg", ".jpeg"}
            else data.startswith(b"RIFF") and data[8:12] == b"WEBP"
            if suffix == ".webp"
            else data.startswith((b"II*\x00", b"MM\x00*"))
        )
        if not valid_signature:
            raise ValueError("image extension does not match file signature")
    declared = (declared_type or "application/octet-stream").split(";", 1)[0].strip()
    if declared not in {"", "application/octet-stream"}:
        compatible = (
            declared == "application/pdf"
            if format_ == "pdf"
            else declared
            in {
                ".png": {"image/png"},
                ".jpg": {"image/jpeg"},
                ".jpeg": {"image/jpeg"},
                ".webp": {"image/webp"},
                ".tif": {"image/tiff"},
                ".tiff": {"image/tiff"},
            }[suffix]
            if format_ == "image"
            else declared in {"text/plain", "text/markdown"}
            if format_ in {"markdown", "text"}
            else declared in {"text/html", "application/xhtml+xml"}
        )
        if not compatible:
            raise ValueError("declared MIME type does not match source format")
    return format_


class TesseractOCR:
    """Local Tesseract adapter with orientation and bounded preprocessing."""

    def __init__(self, languages: str | None = None) -> None:
        self.languages = languages or os.getenv("THERAPY_OCR_LANGUAGES", "eng+spa+por")
        self._validation_reported = False
        self._metadata: dict[str, object] | None = None

    @property
    def metadata(self) -> dict[str, object]:
        if self._metadata is not None:
            return dict(self._metadata)
        try:
            import pytesseract

            requested = self.languages.split("+")
            installed = set(pytesseract.get_languages(config=""))
            missing = sorted(set(requested) - installed)
            if missing:
                raise RuntimeError(
                    "Missing local Tesseract language packs: " + ", ".join(missing)
                )
            metadata: dict[str, object] = {
                "engine": "tesseract",
                "version": str(pytesseract.get_tesseract_version()).splitlines()[0],
                "languages": requested,
            }
        except Exception as error:
            if not self._validation_reported:
                error_type = (
                    "missing_dependency"
                    if isinstance(error, ImportError)
                    else "invalid_backend"
                )
                _emit_ocr_validation("error", error_type)
                self._validation_reported = True
            raise
        if not self._validation_reported:
            _emit_ocr_validation("success", None)
            self._validation_reported = True
        self._metadata = metadata
        return dict(metadata)

    @staticmethod
    def _prepare(image: Image) -> Image:
        import pytesseract
        from PIL import ImageOps

        prepared = ImageOps.exif_transpose(image).convert("RGB")
        if prepared.width * prepared.height > MAX_IMAGE_PIXELS:
            raise ValueError("image exceeds pixel limit")
        try:
            osd = pytesseract.image_to_osd(prepared, timeout=OCR_TIMEOUT_SECONDS)
            match = re.search(r"Rotate:\s*(90|180|270)", osd)
            if match:
                prepared = prepared.rotate(-int(match.group(1)), expand=True)
        except pytesseract.TesseractError:
            pass
        return ImageOps.autocontrast(ImageOps.grayscale(prepared))

    def recognize(self, image: Image) -> list[OCRBlock]:
        """Recognize line blocks with confidence and bounding boxes."""
        import pytesseract
        from pytesseract import Output

        _ = self.metadata
        try:
            data = pytesseract.image_to_data(
                self._prepare(image),
                lang=self.languages,
                config="--psm 6",
                output_type=Output.DICT,
                timeout=OCR_TIMEOUT_SECONDS,
            )
        except RuntimeError as error:
            if "timeout" in str(error).casefold():
                raise TimeoutError("local OCR timed out") from error
            raise
        lines: dict[tuple[int, int, int], list[int]] = {}
        for index, text in enumerate(data["text"]):
            if not str(text).strip():
                continue
            key = (
                int(data["block_num"][index]),
                int(data["par_num"][index]),
                int(data["line_num"][index]),
            )
            lines.setdefault(key, []).append(index)
        result: list[OCRBlock] = []
        for indices in lines.values():
            text = " ".join(str(data["text"][index]).strip() for index in indices)
            scores = [max(0.0, float(data["conf"][index])) / 100 for index in indices]
            left = min(int(data["left"][index]) for index in indices)
            top = min(int(data["top"][index]) for index in indices)
            right = max(
                int(data["left"][index]) + int(data["width"][index])
                for index in indices
            )
            bottom = max(
                int(data["top"][index]) + int(data["height"][index])
                for index in indices
            )
            result.append(
                OCRBlock(text, sum(scores) / len(scores), (left, top, right, bottom))
            )
        return result


ORIGINAL_TEXT_EXTRACTOR_VERSION = 10
_NON_HTML_MIN_ORIGINAL_TEXT_VERSION = 5


def min_trusted_original_text_version(
    *, fmt: str = "", filename: str = "", media_type: str = ""
) -> int:
    """Return the minimum cached original-text version trusted for this format.

    HTML extraction evolved through v7 (block separation, visible regions,
    hidden template/noscript exclusion, and populated placeholder suppression).
    Non-HTML formats (plain text, Markdown, digital/scanned PDF, PNG/TIFF OCR)
    have been complete since v5, so an HTML-only bump does not invalidate
    already-complete offline OCR caches while still rejecting incomplete v1-v4 caches.
    """
    f = fmt.casefold()
    name = filename.casefold()
    mtype = media_type.casefold()
    if f == "html" or name.endswith((".html", ".htm")) or mtype == "text/html":
        return ORIGINAL_TEXT_EXTRACTOR_VERSION
    return _NON_HTML_MIN_ORIGINAL_TEXT_VERSION

_GENERATED_MARKUP_RE = re.compile(
    r"<!--\s*anchor:[^>]*-->|\[OCR REVIEW REQUIRED\]|^##\s+Page\s+\d+\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def strip_generated_markdown_markup(text: str) -> str:
    """Remove generated anchor comments, page headings, and OCR-review badges."""
    return _GENERATED_MARKUP_RE.sub(" ", text)


_HTML_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "h1", "h2", "h3", "h4", "h5", "h6",
        "head", "title", "body",
        "p", "div", "li", "blockquote", "section", "article", "main",
        "details", "summary", "figure", "header", "footer", "nav", "aside",
        "form", "fieldset", "dl", "dt", "dd", "table", "thead", "tbody", "tfoot",
        "td", "th", "tr", "figcaption", "option", "optgroup", "textarea",
        "menu", "search", "hgroup", "pre", "address", "caption", "legend",
        "dialog", "br", "hr",
    }
)


class _SafeHTMLParser(HTMLParser):
    def __init__(
        self,
        *,
        ignored_tags: frozenset[str] = _IGNORED_HTML,
        style_rules: Sequence[_CSSRule] = (),
        track_visibility: bool = False,
    ) -> None:
        super().__init__(convert_charrefs=True)
        self._ignored_tags = ignored_tags
        self._style_rules = tuple(style_rules)
        self._track_visibility = track_visibility
        self._stack: list[_OpenElem] = []
        self._head_depth = 0
        self._textarea_placeholder = ""
        self._in_textarea = False
        self.current_tag: str | None = None
        self.current_heading: str | None = None
        self._heading_emitted = True
        self.buffer: list[str] = []
        self._hidden_buffer: list[str] = []
        self.blocks: list[tuple[str | None, str]] = []
        self.all_blocks: list[tuple[bool, str | None, str]] = []
        self.has_body_blocks = False

    def _emit_block(self, heading: str | None, text: str) -> None:
        self.blocks.append((heading, text))
        if self._track_visibility:
            self.all_blocks.append((True, heading, text))
        if self._head_depth == 0 and self.current_tag != "title":
            self.has_body_blocks = True

    def _flush_hidden(self) -> None:
        if not self._hidden_buffer:
            return
        text = _normalize("".join(self._hidden_buffer))
        self._hidden_buffer.clear()
        if text and self._track_visibility:
            self.all_blocks.append((False, None, text))

    def _is_suppressed(self) -> bool:
        if not self._stack:
            return False
        top = self._stack[-1]
        return (
            top.effective_display_none
            or top.effective_ignored
            or top.visibility_hidden
        )

    def _is_box_free_context(self) -> bool:
        return bool(self._stack and self._stack[-1].effective_display_none)

    def _pop_frame(self) -> _OpenElem:
        frame = self._stack.pop()
        if frame.tag == "head" and not frame.effective_display_none:
            self._head_depth = max(0, self._head_depth - 1)
        if frame.is_visible_block:
            self._flush()
            if frame.tag == self.current_tag:
                self.current_tag = None
        elif self._track_visibility and frame.tag in _HTML_BLOCK_TAGS:
            self._flush_hidden()
        return frame

    def _apply_implicit_close_on_start(self, tag: str) -> None:
        if self._stack and self._stack[-1].tag == "p" and tag in _HTML_P_CLOSING_TAGS:
            self._pop_frame()
        rule = _IMPLICIT_CLOSE_RULES.get(tag)
        if rule is None:
            return
        close_targets, barriers = rule
        for idx in range(len(self._stack) - 1, -1, -1):
            open_tag = self._stack[idx].tag
            if open_tag in barriers:
                break
            if open_tag in close_targets:
                while len(self._stack) > idx:
                    self._pop_frame()
                break

    def _compute_elem_frame(
        self, tag: str, attr_names: set[str], attr_map: dict[str, str]
    ) -> _OpenElem:
        parent = self._stack[-1] if self._stack else None
        parent_dn = parent.effective_display_none if parent is not None else False
        parent_ign = parent.effective_ignored if parent is not None else False
        parent_vis = parent.visibility_hidden if parent is not None else False
        custom_props: dict[str, str] = (
            dict(parent.custom_props) if parent is not None else {}
        )
        elem_id = attr_map.get("id", "")
        classes = frozenset(attr_map.get("class", "").split())
        probe_elem = _OpenElem(
            tag=tag,
            elem_id=elem_id,
            classes=classes,
            attrs=attr_map,
            effective_display_none=parent_dn,
            effective_ignored=parent_ign,
            visibility_hidden=parent_vis,
            custom_props=custom_props,
            is_visible_block=False,
        )
        # Collect CSS declarations from matching <style> rules + inline style.
        # Sort key: (important, is_inline, specificity, order).
        matched_decls: list[tuple[tuple[int, int, tuple[int, int, int], int], str, str]] = []
        if self._style_rules:
            chain = (*self._stack, probe_elem)
            for rule in self._style_rules:
                if _rule_matches(rule, chain):
                    for prop, val, imp in rule.declarations:
                        matched_decls.append(
                            ((1 if imp else 0, 0, rule.specificity, rule.order), prop, val)
                        )
        raw_style = attr_map.get("style", "")
        if raw_style:
            for idx_s, (prop, val, imp) in enumerate(_split_css_declarations(raw_style)):
                matched_decls.append(
                    ((1 if imp else 0, 1, (0, 0, 0), idx_s), prop, val)
                )
        matched_decls.sort(key=lambda item: item[0])
        # Pass 1: apply custom properties (--*).
        for _prio, prop, val in matched_decls:
            if prop.startswith("--"):
                custom_props[prop] = val
        # Pass 2: resolve display and visibility declarations.
        author_display: str | None = None
        author_visibility: str | None = None
        for _prio, prop, val in matched_decls:
            if prop == "display":
                resolved = _resolve_css_vars(val, custom_props)
                if resolved is not None:
                    cand = resolved.strip().lower()
                    if cand in _VALID_CSS_DISPLAY_VALUES:
                        author_display = cand
            elif prop == "visibility":
                resolved = _resolve_css_vars(val, custom_props)
                if resolved is not None:
                    cand = resolved.strip().lower()
                    if cand in _VALID_CSS_VISIBILITY_VALUES:
                        author_visibility = cand
        if tag in _NON_VISIBLE_HTML:
            own_dn = True
        elif author_display is not None:
            own_dn = author_display == "none"
        else:
            own_dn = "hidden" in attr_names or (
                tag == "dialog" and "open" not in attr_names
            )
        if author_visibility in {"hidden", "collapse"}:
            vis_hidden = True
        elif author_visibility in {"visible", "initial"}:
            vis_hidden = False
        else:
            vis_hidden = parent_vis
        eff_dn = parent_dn or own_dn
        eff_ign = parent_ign or (tag in self._ignored_tags)
        is_vis_block = (
            not eff_dn
            and not eff_ign
            and tag in _HTML_BLOCK_TAGS
            and tag != "textarea"
            and author_display != "inline"
        )
        return _OpenElem(
            tag=tag,
            elem_id=elem_id,
            classes=classes,
            attrs=attr_map,
            effective_display_none=eff_dn,
            effective_ignored=eff_ign,
            visibility_hidden=vis_hidden,
            custom_props=custom_props,
            is_visible_block=is_vis_block,
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # On runtimes where HTMLParser does not natively handle RCDATA elements,
        # switch to escapable cdata mode; on Python 3.12+ HTMLParser handles them natively.
        if tag in {"textarea", "title"} and tag not in getattr(
            self, "RCDATA_CONTENT_ELEMENTS", ()
        ):
            self.set_cdata_mode(tag)
        self._apply_implicit_close_on_start(tag)
        attr_names = {k.lower() for k, _ in attrs if k}
        attr_map = {k.lower(): (v or "") for k, v in attrs if k}
        if tag == "input":
            input_type = _normalize_input_type(attr_map.get("type", "text"))
            frame = self._compute_elem_frame(tag, attr_names, attr_map)
            # Hidden inputs and display:none inputs occupy zero layout space, so
            # never flush surrounding text (`Co<input type=hidden>balt` -> `Cobalt`).
            if (
                input_type == "hidden"
                or frame.effective_display_none
                or frame.effective_ignored
                or frame.visibility_hidden
            ):
                return
            self._flush()
            sanitized_value = _sanitize_input_value(
                input_type,
                attr_map.get("value", ""),
                multiple="multiple" in attr_names,
            )
            has_value = bool(sanitized_value)
            visible_attrs: list[str] = []
            if input_type not in _NON_VISIBLE_INPUT_TYPES and has_value:
                visible_attrs.append(sanitized_value)
            if input_type in _PLACEHOLDER_INPUT_TYPES and not has_value:
                visible_attrs.append(attr_map.get("placeholder", ""))
            if input_type == "image":
                visible_attrs.append(attr_map.get("alt", ""))
            for raw_attr in visible_attrs:
                normalized = _normalize(raw_attr)
                if normalized:
                    self._emit_block(self.current_heading, normalized)
                    self._heading_emitted = True
            return
        frame = self._compute_elem_frame(tag, attr_names, attr_map)
        if tag == "img":
            if (
                frame.effective_display_none
                or frame.effective_ignored
                or frame.visibility_hidden
            ):
                return
            alt = _normalize(attr_map.get("alt", ""))
            if alt:
                self._flush()
                self._emit_block(self.current_heading, alt)
                self._heading_emitted = True
            return
        if frame.effective_display_none:
            # Box-free elements (display:none, hidden, template, script, style,
            # noscript, closed dialog) never separate surrounding visible text.
            if self._track_visibility and tag in _HTML_BLOCK_TAGS:
                self._flush_hidden()
            if tag not in _HTML_VOID_TAGS:
                self._stack.append(frame)
            return
        if frame.effective_ignored:
            if tag in _HTML_BLOCK_TAGS or tag in self._ignored_tags:
                self._flush()
            if tag not in _HTML_VOID_TAGS:
                self._stack.append(frame)
            return
        if tag == "head":
            self._head_depth += 1
        if tag == "textarea":
            self._flush()
            if not frame.visibility_hidden:
                self._in_textarea = True
                self._textarea_placeholder = _normalize(attr_map.get("placeholder", ""))
                self.current_tag = tag
            self._stack.append(frame)
            return
        if frame.is_visible_block:
            self._flush()
            self.current_tag = tag
        if tag not in _HTML_VOID_TAGS:
            self._stack.append(frame)

    def handle_endtag(self, tag: str) -> None:
        if tag == "textarea" and self._in_textarea:
            raw_body = "".join(self.buffer)
            self.buffer.clear()
            self._in_textarea = False
            # HTML5 strips at most one single initial newline (\r\n, \n, or \r)
            # inside <textarea>; any remaining character suppresses placeholder.
            if raw_body.startswith("\r\n"):
                raw_body = raw_body[2:]
            elif raw_body.startswith(("\n", "\r")):
                raw_body = raw_body[1:]
            displayed = _normalize(raw_body) if raw_body else self._textarea_placeholder
            self._textarea_placeholder = ""
            if displayed:
                self._emit_block(self.current_heading, displayed)
                self._heading_emitted = True
            if tag == self.current_tag:
                self.current_tag = None
            for idx in range(len(self._stack) - 1, -1, -1):
                if self._stack[idx].tag == "textarea":
                    del self._stack[idx:]
                    break
            return
        # Pop matching open element from the stack without crossing a <template> barrier
        # unless closing <template> itself.
        for idx in range(len(self._stack) - 1, -1, -1):
            open_tag = self._stack[idx].tag
            if open_tag == tag:
                while len(self._stack) > idx:
                    self._pop_frame()
                return
            if open_tag == "template":
                break

    def handle_data(self, data: str) -> None:
        if not self._is_suppressed():
            self.buffer.append(data)
        elif self._track_visibility:
            # Record hidden text inside non-script/style regions separately
            # so visibility-aware migration can identify hidden duplicate blocks.
            if not any(
                e.tag in {"script", "style", "svg"} for e in self._stack
            ):
                self._hidden_buffer.append(data)

    def _flush(self) -> None:
        # Concatenate inline text chunks without injecting spaces so inline
        # tags and box-free hidden elements stay joined (`Co<span hidden>x</span>balt`).
        text = _normalize("".join(self.buffer))
        self.buffer.clear()
        if not text:
            return
        if self.current_tag and self.current_tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            if self.current_heading is not None and not self._heading_emitted:
                self._emit_block(self.current_heading, self.current_heading)
            self.current_heading = text
            self._heading_emitted = False
        else:
            self._emit_block(self.current_heading, text)
            self._heading_emitted = True

    def close(self) -> None:
        self._flush()
        self._flush_hidden()
        if self._textarea_placeholder:
            self._emit_block(self.current_heading, self._textarea_placeholder)
            self._textarea_placeholder = ""
        if self.current_heading is not None and not self._heading_emitted:
            self._emit_block(self.current_heading, self.current_heading)
            self._heading_emitted = True
        super().close()


def _text_blocks(text: str, *, markdown: bool) -> list[SourceBlock]:
    result: list[SourceBlock] = []
    heading: str | None = None
    heading_emitted = True
    section_counts: dict[str, int] = {}
    paragraph: list[str] = []

    def emit_block(body: str, block_heading: str | None) -> None:
        section = _slug(block_heading or "document")
        section_counts[section] = section_counts.get(section, 0) + 1
        result.append(
            SourceBlock(
                anchor=f"section-{section}-block-{section_counts[section]}",
                text=body,
                extraction_method="digital",
                heading=block_heading,
                confidence=1.0,
            )
        )

    def flush() -> None:
        nonlocal heading_emitted
        if not paragraph:
            return
        body = _normalize(" ".join(paragraph))
        paragraph.clear()
        if not body:
            return
        emit_block(body, heading)
        heading_emitted = True

    for line in text.splitlines():
        match = _HEADING_RE.match(line) if markdown else None
        if match:
            flush()
            if heading is not None and not heading_emitted:
                emit_block(heading, heading)
                heading_emitted = True
            next_heading = _normalize(match.group(2))
            heading = next_heading or None
            heading_emitted = heading is None
        elif line.strip():
            paragraph.append(line)
        else:
            flush()
    flush()
    if heading is not None and not heading_emitted:
        emit_block(heading, heading)
    return result


def _html_blocks(text: str) -> list[SourceBlock]:
    rules = _extract_stylesheet_rules(text)
    parser = _SafeHTMLParser(style_rules=rules)
    parser.feed(text)
    parser.close()
    if not parser.has_body_blocks:
        # When an HTML document contains visible body text only inside regions
        # normally skipped for main-content indexing (header/footer/nav/form),
        # even if a <head><title> block was present, fall back to all visible
        # HTML regions while still excluding script/style/noscript/template/svg.
        parser = _SafeHTMLParser(ignored_tags=_NON_VISIBLE_HTML, style_rules=rules)
        parser.feed(text)
        parser.close()
    counts: dict[str, int] = {}
    blocks: list[SourceBlock] = []
    for heading, body in parser.blocks:
        section = _slug(heading or "document")
        counts[section] = counts.get(section, 0) + 1
        blocks.append(
            SourceBlock(
                anchor=f"section-{section}-block-{counts[section]}",
                text=body,
                extraction_method="digital",
                heading=heading,
                confidence=1.0,
            )
        )
    return blocks


def extract_html_visibility_map(raw_bytes: bytes) -> list[tuple[bool, str]]:
    """Return ordered `(is_visible, normalized_text)` entries for HTML migration alignment."""
    decoded = raw_bytes.decode("utf-8", errors="replace")
    rules = _extract_stylesheet_rules(decoded)
    parser = _SafeHTMLParser(style_rules=rules, track_visibility=True)
    parser.feed(decoded)
    parser.close()
    if not parser.has_body_blocks:
        parser = _SafeHTMLParser(
            ignored_tags=_NON_VISIBLE_HTML, style_rules=rules, track_visibility=True
        )
        parser.feed(decoded)
        parser.close()
    return [(vis, body) for vis, _heading, body in parser.all_blocks if body]


def _ocr_blocks(
    image: Image, backend: OCRBackend, *, prefix: str, page: int
) -> list[SourceBlock]:
    _record_metric("therapy_ocr_pixels", image.width * image.height, {})
    started = clock.now()
    try:
        recognized = backend.recognize(image)
    except TimeoutError:
        duration = clock.measure(started)
        _record_ocr_run("timeout", duration=duration)
        if duration is None:
            clock.record_clock_refusal()
        else:
            _record_ocr_stage(duration, "timeout")
        raise
    except ValueError:
        duration = clock.measure(started)
        _record_ocr_run("error", duration=duration)
        if duration is None:
            clock.record_clock_refusal()
        else:
            _record_ocr_stage(duration, "rejected")
        raise
    except Exception:
        duration = clock.measure(started)
        _record_ocr_run("error", duration=duration)
        if duration is None:
            clock.record_clock_refusal()
        else:
            _record_ocr_stage(duration, "error")
        raise
    duration = clock.measure(started)
    _record_ocr_run("success", duration=duration)
    if duration is None:
        clock.record_clock_refusal()
    else:
        _record_ocr_stage(duration, "success")
    blocks: list[SourceBlock] = []
    for index, item in enumerate(recognized, start=1):
        text = _normalize(item.text)
        if not text:
            continue
        blocks.append(
            SourceBlock(
                anchor=f"{prefix}-block-{index}",
                text=text,
                extraction_method="ocr",
                page=page,
                confidence=item.confidence,
                needs_review=item.confidence < OCR_REVIEW_THRESHOLD,
                bbox=item.bbox,
            )
        )
    _record_metric("therapy_ocr_blocks", len(blocks), {"kind": "total"})
    _record_metric(
        "therapy_ocr_blocks",
        sum(block.needs_review for block in blocks),
        {"kind": "review"},
    )
    return blocks


def _pdf_blocks(
    data: bytes, backend: OCRBackend | None
) -> tuple[list[SourceBlock], dict[str, object]]:
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError("PDF ingest requires the pymupdf dependency") from exc
    from PIL import Image

    try:
        opened = _runtime_value(pymupdf.open(stream=data, filetype="pdf"))
    except Exception as exc:
        raise ValueError("invalid or encrypted PDF") from exc
    if not isinstance(opened, _PdfDocument):
        raise RuntimeError("PyMuPDF returned an incompatible document")
    document = opened
    blocks: list[SourceBlock] = []
    skipped_ocr_runs = 0
    local_backend = backend
    ocr_metadata: dict[str, object] = {}
    try:
        needs_pass = document.needs_pass
        page_count = document.page_count
        if isinstance(needs_pass, bool):
            password_required = needs_pass
        elif isinstance(needs_pass, int) and needs_pass in {0, 1}:
            password_required = bool(needs_pass)
        else:
            raise RuntimeError("PyMuPDF document metadata has an invalid shape")
        if isinstance(page_count, bool) or not isinstance(page_count, int):
            raise RuntimeError("PyMuPDF document metadata has an invalid shape")
        if password_required:
            raise ValueError("encrypted PDF is not supported")
        if page_count > MAX_SOURCE_PAGES:
            raise ValueError("PDF exceeds page limit")
        for page_index in range(1, page_count + 1):
            loaded_page = document.load_page(page_index - 1)
            if not isinstance(loaded_page, _PdfPage):
                raise RuntimeError("PyMuPDF returned an incompatible page")
            raw_blocks = loaded_page.get_text("blocks")
            if not isinstance(raw_blocks, list):
                raise RuntimeError("PyMuPDF text blocks have an invalid shape")
            digital: list[str] = []
            for raw_block in cast(list[object], raw_blocks):
                if not isinstance(raw_block, Sequence) or isinstance(
                    raw_block, str | bytes | bytearray
                ):
                    continue
                block = cast(Sequence[object], raw_block)
                if len(block) < 5:
                    continue
                text = _normalize(str(block[4]))
                if text:
                    digital.append(text)
            get_images_fn = getattr(loaded_page, "get_images", None)
            raw_images = get_images_fn() if callable(get_images_fn) else ()
            page_images: list[object] = (
                list(cast(Sequence[object], raw_images))
                if isinstance(raw_images, Sequence)
                else []
            )
            get_image_info_fn = getattr(loaded_page, "get_image_info", None)
            if callable(get_image_info_fn):
                try:
                    raw_image_info = get_image_info_fn(xrefs=True)
                except TypeError:
                    raw_image_info = get_image_info_fn()
            else:
                raw_image_info = ()
            page_image_info: list[object] = (
                list(cast(Sequence[object], raw_image_info))
                if isinstance(raw_image_info, Sequence)
                else []
            )
            has_any_images = bool(page_images) or bool(page_image_info)
            if digital and (not has_any_images or len(" ".join(digital)) >= 40):
                blocks.extend(
                    SourceBlock(
                        anchor=f"page-{page_index}-block-{index}",
                        text=text,
                        extraction_method="digital",
                        page=page_index,
                        confidence=1.0,
                    )
                    for index, text in enumerate(digital, start=1)
                )
                if not has_any_images:
                    skipped_ocr_runs += 1
                    continue
                # Mixed page with digital caption AND XObject image(s): OCR each XObject image.
                seen_xrefs: set[int] = set()
                if page_images:
                    extract_image_fn = getattr(document, "extract_image", None)
                    if callable(extract_image_fn):
                        for img_idx, img_info in enumerate(page_images, start=1):
                            if (
                                not isinstance(img_info, Sequence)
                                or not img_info
                                or not isinstance(img_info[0], int)
                            ):
                                continue
                            xref = int(img_info[0])
                            if xref in seen_xrefs:
                                continue
                            seen_xrefs.add(xref)
                            extracted_img = extract_image_fn(xref)
                            if not isinstance(extracted_img, dict):
                                continue
                            img_dict = cast(dict[object, object], extracted_img)
                            img_bytes = img_dict.get("image")
                            if not isinstance(img_bytes, bytes) or not img_bytes:
                                continue
                            if local_backend is None:
                                local_backend = TesseractOCR()
                            emb_image = Image.open(io.BytesIO(img_bytes))
                            if emb_image.width * emb_image.height > MAX_IMAGE_PIXELS:
                                continue
                            ocr_img_blocks = _ocr_blocks(
                                emb_image,
                                local_backend,
                                prefix=f"page-{page_index}-img-{img_idx}",
                                page=page_index,
                            )
                            if ocr_img_blocks:
                                blocks.extend(ocr_img_blocks)
                                if not ocr_metadata:
                                    ocr_metadata = local_backend.metadata
                # Check whether every displayed image on the page was already
                # covered by an extracted XObject xref. Inline images (BI..ID..EI)
                # report xref == 0 (even when unused XObjects exist on the page),
                # so render and OCR the page whenever any displayed image is uncovered.
                has_uncovered_displayed_image = any(
                    not isinstance(info, Mapping)
                    or not isinstance(cast(Mapping[object, object], info).get("xref"), int)
                    or int(cast(int, cast(Mapping[object, object], info)["xref"])) <= 0
                    or int(cast(int, cast(Mapping[object, object], info)["xref"])) not in seen_xrefs
                    for info in page_image_info
                )
                if not has_uncovered_displayed_image:
                    continue
                # Mixed page containing displayed inline image(s) (BI..ID..EI):
                # render the page pixmap and OCR it alongside the digital blocks.
                if local_backend is None:
                    local_backend = TesseractOCR()
                rendered = loaded_page.get_pixmap(dpi=150, alpha=False, annots=False)
                if not isinstance(rendered, _PdfPixmap):
                    raise RuntimeError("PyMuPDF returned an incompatible pixmap")
                width = rendered.width
                height = rendered.height
                if not isinstance(width, int) or not isinstance(height, int):
                    raise RuntimeError("PyMuPDF pixmap dimensions are invalid")
                if width * height > MAX_IMAGE_PIXELS:
                    raise ValueError("rendered PDF page exceeds pixel limit")
                png = rendered.tobytes("png")
                if not isinstance(png, bytes):
                    raise RuntimeError("PyMuPDF pixmap bytes are invalid")
                inline_image = Image.open(io.BytesIO(png))
                ocr_inline_blocks = _ocr_blocks(
                    inline_image,
                    local_backend,
                    prefix=f"page-{page_index}-inline",
                    page=page_index,
                )
                if ocr_inline_blocks:
                    blocks.extend(ocr_inline_blocks)
                    if not ocr_metadata:
                        ocr_metadata = local_backend.metadata
                continue
            if local_backend is None:
                local_backend = TesseractOCR()
            rendered = loaded_page.get_pixmap(dpi=150, alpha=False, annots=False)
            if not isinstance(rendered, _PdfPixmap):
                raise RuntimeError("PyMuPDF returned an incompatible pixmap")
            width = rendered.width
            height = rendered.height
            if not isinstance(width, int) or not isinstance(height, int):
                raise RuntimeError("PyMuPDF pixmap dimensions are invalid")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("rendered PDF page exceeds pixel limit")
            png = rendered.tobytes("png")
            if not isinstance(png, bytes):
                raise RuntimeError("PyMuPDF pixmap bytes are invalid")
            image = Image.open(io.BytesIO(png))
            blocks.extend(
                _ocr_blocks(
                    image,
                    local_backend,
                    prefix=f"page-{page_index}",
                    page=page_index,
                )
            )
            if not ocr_metadata:
                ocr_metadata = local_backend.metadata
    finally:
        document.close()
        if skipped_ocr_runs:
            _record_ocr_run("skipped", count=skipped_ocr_runs)
    return blocks, ocr_metadata


def _image_blocks(
    data: bytes, backend: OCRBackend | None
) -> tuple[list[SourceBlock], dict[str, object]]:
    from PIL import Image

    try:
        image = Image.open(io.BytesIO(data))
        image.verify()
        image = Image.open(io.BytesIO(data))
    except Exception as exc:
        raise ValueError("invalid image source") from exc
    raw_frames = getattr(image, "n_frames", 1)
    frame_count = raw_frames if isinstance(raw_frames, int) and raw_frames >= 1 else 1
    if frame_count > MAX_SOURCE_PAGES:
        raise ValueError("image exceeds page limit")
    local_backend = backend or TesseractOCR()
    blocks: list[SourceBlock] = []
    total_pixels = 0
    for frame_index in range(frame_count):
        if frame_count > 1:
            image.seek(frame_index)
        frame_pixels = image.width * image.height
        total_pixels += frame_pixels
        if frame_pixels > MAX_IMAGE_PIXELS or total_pixels > MAX_IMAGE_PIXELS * MAX_SOURCE_PAGES:
            raise ValueError("image exceeds pixel limit")
        page_num = frame_index + 1
        blocks.extend(
            _ocr_blocks(
                image.copy() if frame_count > 1 else image,
                local_backend,
                prefix=f"image-{page_num}",
                page=page_num,
            )
        )
    return blocks, local_backend.metadata


def _markdown(blocks: list[SourceBlock]) -> str:
    sections: list[str] = []
    last_page: int | None = None
    last_heading: str | None = None
    for block in blocks:
        if block.page is not None and block.page != last_page:
            sections.append(f"## Page {block.page}")
            last_page = block.page
        if block.heading and block.heading != last_heading:
            sections.append(f"### {block.heading}")
            last_heading = block.heading
        review = " [OCR REVIEW REQUIRED]" if block.needs_review else ""
        sections.append(f"<!-- anchor:{block.anchor} -->\n{block.text}{review}")
    return "\n\n".join(sections)


def extract_source(
    data: bytes,
    filename: str,
    declared_type: str | None = None,
    *,
    ocr_backend: OCRBackend | None = None,
) -> ExtractedSource:
    """Validate and normalize one supported local source without network access."""
    format_ = validate_input(data, filename, declared_type)
    if format_ == "pdf":
        blocks, metadata = _pdf_blocks(data, ocr_backend)
        media_type = "application/pdf"
    elif format_ == "image":
        blocks, metadata = _image_blocks(data, ocr_backend)
        media_type = declared_type or "image/*"
    else:
        text = _decode_text(data)
        blocks = (
            _html_blocks(text)
            if format_ == "html"
            else _text_blocks(text, markdown=format_ == "markdown")
        )
        media_type = {
            "html": "text/html",
            "markdown": "text/markdown",
            "text": "text/plain",
        }[format_]
        metadata = {}
    if not blocks:
        raise ValueError("source contains no extractable text")
    if sum(len(block.text) for block in blocks) > MAX_SOURCE_CHARS:
        raise ValueError("extracted source exceeds character limit")
    status = (
        "review_required" if any(block.needs_review for block in blocks) else "indexed"
    )
    return ExtractedSource(
        format_, media_type, _markdown(blocks), tuple(blocks), status, metadata
    )


def extract_searchable_source_text(
    data: bytes,
    filename: str,
    declared_type: str | None = None,
    *,
    ocr_backend: OCRBackend | None = None,
    raise_on_error: bool = False,
) -> str:
    """Return searchable owner-facing text for any supported research file format.

    Uses the format-aware extractor (`extract_source`) rather than raw byte decoding
    so container structure (such as PDF `/Kids` page-tree keys) and generated Markdown
    anchor comments never cause false boundary matches, while HTML elements/entities,
    digital PDFs, mixed PDFs, scanned PDFs, and OCR images are matched accurately.
    """
    suffix = Path(filename).suffix.casefold()
    if suffix not in SUPPORTED_EXTENSIONS:
        return ""
    if SUPPORTED_EXTENSIONS[suffix] == "html":
        # Preserve ALL rendered visible HTML regions (including <header>,
        # <footer>, <nav>, <form>, <fieldset>, <details>/<summary>) with block
        # boundaries for erasure checks, while excluding non-visible tags
        # (<script>, <style>, <noscript>, <template>, <svg>).
        try:
            validate_input(data, filename, declared_type)
            decoded = data.decode("utf-8", errors="replace")
            rules = _extract_stylesheet_rules(decoded)
            parser = _SafeHTMLParser(ignored_tags=_NON_VISIBLE_HTML, style_rules=rules)
            parser.feed(decoded)
            parser.close()
        except Exception:
            if raise_on_error:
                raise
            return ""
        html_parts: list[str] = []
        for heading, body in parser.blocks:
            if heading:
                html_parts.append(heading)
            if body:
                html_parts.append(body)
        return "\n".join(html_parts)
    try:
        extracted = extract_source(
            data, filename, declared_type, ocr_backend=ocr_backend
        )
    except Exception:
        if raise_on_error:
            raise
        return ""
    parts: list[str] = []
    for block in extracted.blocks:
        if block.heading:
            parts.append(block.heading)
        if block.text:
            parts.append(block.text)
    return "\n".join(parts)


__all__ = [
    "ExtractedSource",
    "MAX_SOURCE_BYTES",
    "OCRBackend",
    "OCRBlock",
    "ORIGINAL_TEXT_EXTRACTOR_VERSION",
    "SourceBlock",
    "SUPPORTED_EXTENSIONS",
    "TesseractOCR",
    "extract_searchable_source_text",
    "extract_source",
    "min_trusted_original_text_version",
    "strip_generated_markdown_markup",
    "validate_input",
]
