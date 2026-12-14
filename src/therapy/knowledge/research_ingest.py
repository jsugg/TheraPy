"""Bounded, fully local extraction and OCR for owner-curated research sources."""

from __future__ import annotations

import io
import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from functools import cache, lru_cache
from html import unescape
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
_CSS_IMPORTANT_RE = re.compile(r"\s*!\s*important\s*\Z", re.IGNORECASE)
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
    r"""([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*([~|^$*]?=)\s*"""
    r"""(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|([^\s\]]+?))(?:\s+([is]))?)?""",
    re.IGNORECASE,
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
        if not raw_prop or (not raw_val and not raw_prop.startswith("--")):
            continue
        prop = raw_prop if raw_prop.startswith("--") else raw_prop.lower()
        important = bool(_CSS_IMPORTANT_RE.search(raw_val))
        val = _CSS_IMPORTANT_RE.sub("", raw_val).strip() if important else raw_val
        decls.append((prop, val, important))
    return decls


_CSS_VAR_TOKENS = re.compile(
    r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?<![\w-])(var)\(""", re.IGNORECASE | re.DOTALL
)


def _css_var_calls(value: str) -> Iterator[re.Match[str]]:
    return (match for match in _CSS_VAR_TOKENS.finditer(value) if match[1])


def _resolve_css_vars(
    value: str, get_property: Callable[[str], str | None], depth: int = 0
) -> str | None:
    """Resolve CSS `var(--name[, fallback])` references up to bounded recursion depth."""
    call = next(_css_var_calls(value), None)
    if call is None:
        return value
    if depth >= 32:
        return None
    pos = call.start()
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
    replacement = get_property(var_name)
    if replacement is None:
        if fallback is None:
            return None
        replacement = fallback
    resolved_rep = _resolve_css_vars(replacement, get_property, depth + 1)
    if resolved_rep is None:
        return None
    combined = f"{value[:pos]} {resolved_rep} {value[inner_end + 1:]}"
    return _resolve_css_vars(combined, get_property, depth + 1)


_CSS_ESCAPE_RE = re.compile(r"\\(?:([0-9a-fA-F]{1,6})[ \t\r\n\f]?|([^\r\n\f]))")
_CSS_IDENT_RE = re.compile(r"(?:[\w-]|[^\x00-\x7f]|" + _CSS_ESCAPE_RE.pattern + r")+")
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_CSS_WIDE = frozenset({"initial", "inherit", "unset", "revert", "revert-layer"})


def _css_unescape(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        if match[1] is None:
            return match[2]
        code = int(match[1], 16)
        return chr(code) if 0 < code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF else "\ufffd"

    return _CSS_ESCAPE_RE.sub(replace, text)


def _css_tokens(text: str, separators: str) -> list[str]:
    """Split at top-level separators, keeping selectors and function arguments intact."""
    parts: list[str] = []
    start = index = depth = 0
    quote = ""
    while index < len(text):
        ch = text[index]
        if ch == "\\":
            escape = _CSS_ESCAPE_RE.match(text, index)
            if escape:
                index = escape.end()
                continue
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif depth == 0 and ch in separators:
            if index > start:
                parts.append(text[start:index])
            parts.append(ch)
            start = index + 1
        index += 1
    if start < len(text):
        parts.append(text[start:])
    return parts


def _css_arguments(text: str) -> list[str]:
    return [part.strip() for part in _css_tokens(text, ",") if part != ","]


@dataclass(frozen=True, slots=True)
class _MediaProfile:
    width: int
    height: int
    dark: bool = False
    touch: bool = False


_CANONICAL_PROFILE = _MediaProfile(1024, 780)
_PROFILE_WIDTHS = (320, 375, 414, 1024)
_PROFILE_WIDTH_RANGE = (320, 1440)
_PROFILE_HEIGHT_RANGE = (568, 900)
_MAX_PROFILE_POINTS = 48
_MAX_PROFILES = 4096


@dataclass(frozen=True, slots=True)
class _MQConst:
    value: bool | None


@dataclass(frozen=True, slots=True)
class _MQFeature:
    name: str
    op: str
    value: float | str | None


@dataclass(frozen=True, slots=True)
class _MQNot:
    child: _MQNode


@dataclass(frozen=True, slots=True)
class _MQAll:
    children: tuple[_MQNode, ...]


@dataclass(frozen=True, slots=True)
class _MQAny:
    children: tuple[_MQNode, ...]


type _MQNode = _MQConst | _MQFeature | _MQNot | _MQAll | _MQAny
type _MQToken = tuple[str, str, str]

_MQ_TOKEN_RE = re.compile(
    r"(?P<ident>-?[a-z_][a-z0-9_-]*)|(?P<num>(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(?P<unit>[a-z%]*)"
    r"|(?P<op><=|>=|[<>=:(),/*+-])"
)
_MQ_RESERVED = frozenset({"and", "or", "not", "only", "layer"})
_MQ_RANGE_FEATURES = {
    "width": "len", "height": "len", "device-width": "len", "device-height": "len",
    "aspect-ratio": "ratio", "device-aspect-ratio": "ratio",
    "color": "int", "color-index": "int", "monochrome": "int",
}
_MQ_DISCRETE_FEATURES: dict[str, frozenset[str]] = {
    "orientation": frozenset({"portrait", "landscape"}),
    "prefers-color-scheme": frozenset({"light", "dark"}),
    "hover": frozenset({"none", "hover"}),
    "any-hover": frozenset({"none", "hover"}),
    "pointer": frozenset({"none", "coarse", "fine"}),
    "any-pointer": frozenset({"none", "coarse", "fine"}),
    "prefers-reduced-motion": frozenset({"no-preference", "reduce"}),
    "prefers-reduced-transparency": frozenset({"no-preference", "reduce"}),
    "prefers-contrast": frozenset({"no-preference", "more", "less", "custom"}),
    "forced-colors": frozenset({"none", "active"}),
    "inverted-colors": frozenset({"none", "inverted"}),
    "scripting": frozenset({"none", "initial-only", "enabled"}),
    "update": frozenset({"none", "slow", "fast"}),
    "display-mode": frozenset(
        {"fullscreen", "standalone", "minimal-ui", "browser", "picture-in-picture", "window-controls-overlay"}
    ),
    "overflow-block": frozenset({"none", "scroll", "paged"}),
    "overflow-inline": frozenset({"none", "scroll"}),
    "color-gamut": frozenset({"srgb", "p3", "rec2020"}),
    "dynamic-range": frozenset({"standard", "high"}),
    "grid": frozenset({"0", "1"}),
}
_MQ_STATIC_VALUES = {
    "prefers-reduced-motion": "no-preference", "prefers-reduced-transparency": "no-preference",
    "prefers-contrast": "no-preference", "forced-colors": "none", "inverted-colors": "none",
    "scripting": "enabled", "update": "fast", "display-mode": "browser", "overflow-block": "scroll",
    "overflow-inline": "scroll", "color-gamut": "srgb", "dynamic-range": "standard", "grid": "0",
}
_MQ_UNITS = {
    "px": 1.0, "em": 16.0, "rem": 16.0, "in": 96.0, "cm": 96 / 2.54, "mm": 96 / 25.4,
    "q": 96 / 101.6, "pt": 96 / 72, "pc": 16.0,
}
_MQ_COMPARISONS = frozenset({"<", "<=", ">", ">=", "="})
_MQ_FLIPPED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}


class _MQError(Exception):
    pass


def _mq_tokens(text: str) -> list[_MQToken]:
    tokens: list[_MQToken] = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        match = _MQ_TOKEN_RE.match(text, index)
        if match is None:
            tokens.append(("bad", text[index], ""))
            index += 1
            continue
        if match["ident"]:
            tokens.append(("ident", match["ident"], ""))
        elif match["num"]:
            tokens.append(("num", match["num"], match["unit"]))
        else:
            tokens.append(("op", match["op"], ""))
        index = match.end()
    return tokens


def _mq_length(tokens: Sequence[_MQToken]) -> float:
    if len(tokens) == 1 and tokens[0][0] == "num":
        number, unit = float(tokens[0][1]), tokens[0][2]
        if not unit and number == 0:
            return 0.0
        if unit not in _MQ_UNITS:
            raise _MQError
        return number * _MQ_UNITS[unit]
    if (
        len(tokens) >= 3 and tokens[0] == ("ident", "calc", "") and tokens[1] == ("op", "(", "")
        and tokens[-1] == ("op", ")", "")
    ):
        value, length = _mq_calc(tokens[2:-1])
        if not length and value != 0:
            raise _MQError
        return value
    raise _MQError


def _mq_calc(tokens: Sequence[_MQToken]) -> tuple[float, bool]:
    position = 0

    def peek() -> _MQToken | None:
        return tokens[position] if position < len(tokens) else None

    def factor() -> tuple[float, bool]:
        nonlocal position
        token = peek()
        if token is None:
            raise _MQError
        position += 1
        if token[0] == "op" and token[1] in {"+", "-"}:
            value, length = factor()
            return (-value if token[1] == "-" else value), length
        if token[0] == "num":
            if not token[2]:
                return float(token[1]), False
            if token[2] not in _MQ_UNITS:
                raise _MQError
            return float(token[1]) * _MQ_UNITS[token[2]], True
        if token == ("ident", "calc", "") and peek() == ("op", "(", ""):
            position += 1
            token = ("op", "(", "")
        if token == ("op", "(", ""):
            result = expression()
            if peek() != ("op", ")", ""):
                raise _MQError
            position += 1
            return result
        raise _MQError

    def term() -> tuple[float, bool]:
        nonlocal position
        value, length = factor()
        while (token := peek()) is not None and token[0] == "op" and token[1] in {"*", "/"}:
            position += 1
            other, other_length = factor()
            if token[1] == "*":
                if length and other_length:
                    raise _MQError
                value, length = value * other, length or other_length
            else:
                if other_length or other == 0:
                    raise _MQError
                value /= other
        return value, length

    def expression() -> tuple[float, bool]:
        nonlocal position
        value, length = term()
        while (token := peek()) is not None and token[0] == "op" and token[1] in {"+", "-"}:
            position += 1
            other, other_length = term()
            if other_length != length:
                raise _MQError
            value = value + other if token[1] == "+" else value - other
        return value, length

    result = expression()
    if position != len(tokens):
        raise _MQError
    return result


def _mq_value(tokens: Sequence[_MQToken], name: str) -> float | str:
    discrete = _MQ_DISCRETE_FEATURES.get(name)
    if discrete is not None:
        if len(tokens) == 1 and tokens[0][0] in {"ident", "num"} and not tokens[0][2] and tokens[0][1] in discrete:
            return tokens[0][1]
        raise _MQError
    kind = _MQ_RANGE_FEATURES[name]
    if kind == "len":
        return _mq_length(tokens)
    numbers = [token for token in tokens if token[0] == "num" and not token[2]]
    if kind == "int":
        if len(tokens) == 1 and len(numbers) == 1 and numbers[0][1].isdigit():
            return float(numbers[0][1])
        raise _MQError
    if len(tokens) == 1 and len(numbers) == 1:
        return float(numbers[0][1])
    if len(tokens) == 3 and len(numbers) == 2 and tokens[1] == ("op", "/", "") and float(numbers[1][1]):
        return float(numbers[0][1]) / float(numbers[1][1])
    raise _MQError


def _mq_feature(tokens: Sequence[_MQToken]) -> _MQNode:
    if len(tokens) == 1 and tokens[0][0] == "ident":
        name = tokens[0][1]
        known = name in _MQ_RANGE_FEATURES or name in _MQ_DISCRETE_FEATURES
        return _MQFeature(name, "bool", None) if known else _MQConst(None)
    if len(tokens) >= 3 and tokens[0][0] == "ident" and tokens[1] == ("op", ":", ""):
        name, op = tokens[0][1], "="
        if name[:4] in {"min-", "max-"} and name[4:] in _MQ_RANGE_FEATURES:
            name, op = name[4:], ">=" if name.startswith("min-") else "<="
        if name not in _MQ_RANGE_FEATURES and name not in _MQ_DISCRETE_FEATURES:
            return _MQConst(None)
        return _MQFeature(name, op, _mq_value(tokens[2:], name))
    parts: list[list[_MQToken]] = [[]]
    ops: list[str] = []
    depth = 0
    for token in tokens:
        if token == ("op", "(", ""):
            depth += 1
        elif token == ("op", ")", ""):
            depth -= 1
        if depth == 0 and token[0] == "op" and token[1] in _MQ_COMPARISONS:
            ops.append(token[1])
            parts.append([])
        else:
            parts[-1].append(token)

    def feature_name(part: Sequence[_MQToken]) -> str | None:
        if len(part) == 1 and part[0][0] == "ident" and part[0][1] != "calc":
            return part[0][1]
        return None

    def ranged(name: str, op: str, value: Sequence[_MQToken]) -> _MQNode:
        if name not in _MQ_RANGE_FEATURES:
            if name in _MQ_DISCRETE_FEATURES or name[:4] in {"min-", "max-"}:
                raise _MQError
            return _MQConst(None)
        return _MQFeature(name, op, _mq_value(value, name))

    if len(ops) == 1:
        left, right = parts
        if (name := feature_name(left)) is not None:
            return ranged(name, ops[0], right)
        if (name := feature_name(right)) is not None:
            return ranged(name, _MQ_FLIPPED[ops[0]], left)
    elif len(ops) == 2 and (name := feature_name(parts[1])) is not None:
        rising = {"<", "<="}
        if (ops[0] in rising) == (ops[1] in rising) and "=" not in ops:
            low = ranged(name, _MQ_FLIPPED[ops[0]], parts[0])
            high = ranged(name, ops[1], parts[2])
            return _MQAll((low, high))
    raise _MQError


class _MQParser:
    def __init__(self, tokens: list[_MQToken]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self, offset: int = 0) -> _MQToken | None:
        index = self.position + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def keyword(self, *names: str) -> str | None:
        token = self.peek()
        if token is not None and token[0] == "ident" and token[1] in names:
            self.position += 1
            return token[1]
        return None

    def query(self) -> _MQNode:
        first = self.peek()
        if first is None:
            raise _MQError
        modifier: str | None = None
        second = self.peek(1)
        if first[0] == "ident" and first[1] in {"not", "only"} and second is not None and second[0] == "ident":
            modifier = first[1]
            self.position += 1
            first = second
        if first[0] == "ident" and (modifier is not None or first[1] != "not"):
            self.position += 1
            if first[1] in _MQ_RESERVED:
                raise _MQError
            node: _MQNode = _MQConst(first[1] in {"all", "screen"})
            if self.keyword("and") is not None:
                node = _MQAll((node, self.condition(allow_or=False)))
            return _MQNot(node) if modifier == "not" else node
        return self.condition(allow_or=True)

    def condition(self, *, allow_or: bool) -> _MQNode:
        if self.keyword("not") is not None:
            return _MQNot(self.in_parens())
        nodes = [self.in_parens()]
        joiner: str | None = None
        while (word := self.keyword("and", "or")) is not None:
            if (joiner is not None and word != joiner) or (word == "or" and not allow_or):
                raise _MQError
            joiner = word
            nodes.append(self.in_parens())
        if len(nodes) == 1:
            return nodes[0]
        return _MQAll(tuple(nodes)) if joiner == "and" else _MQAny(tuple(nodes))

    def in_parens(self) -> _MQNode:
        token = self.peek()
        if token is None:
            raise _MQError
        if token[0] == "ident" and self.peek(1) == ("op", "(", ""):
            self.position += 1
            self.group()
            return _MQConst(None)
        if token != ("op", "(", ""):
            raise _MQError
        inner = self.group()
        nested = _MQParser(inner)
        try:
            node = nested.condition(allow_or=True)
            if nested.position == len(inner):
                return node
        except _MQError:
            pass
        try:
            return _mq_feature(inner)
        except _MQError:
            return _MQConst(None)

    def group(self) -> list[_MQToken]:
        depth = 0
        start = self.position
        for index in range(start, len(self.tokens)):
            token = self.tokens[index]
            if token == ("op", "(", ""):
                depth += 1
            elif token == ("op", ")", ""):
                depth -= 1
                if depth == 0:
                    self.position = index + 1
                    return self.tokens[start + 1:index]
        raise _MQError


@lru_cache(maxsize=2048)
def _parse_media_list(text: str) -> tuple[_MQNode, ...]:
    branches: list[_MQNode] = []
    for branch in _css_arguments(text):
        tokens = _mq_tokens(branch)
        parser = _MQParser(tokens)
        try:
            node = parser.query()
            if parser.position != len(tokens):
                raise _MQError
        except _MQError:
            node = _MQConst(False)
        branches.append(node)
    return tuple(branches)


def _mq_actual(name: str, profile: _MediaProfile) -> float | str:
    if name in {"width", "device-width"}:
        return float(profile.width)
    if name in {"height", "device-height"}:
        return float(profile.height)
    if name in {"aspect-ratio", "device-aspect-ratio"}:
        return profile.width / profile.height
    if name == "color":
        return 8.0
    if name in {"color-index", "monochrome"}:
        return 0.0
    if name == "orientation":
        return "portrait" if profile.height >= profile.width else "landscape"
    if name == "prefers-color-scheme":
        return "dark" if profile.dark else "light"
    if name in {"hover", "any-hover"}:
        return "none" if profile.touch else "hover"
    if name in {"pointer", "any-pointer"}:
        return "coarse" if profile.touch else "fine"
    return _MQ_STATIC_VALUES[name]


def _mq_eval(node: _MQNode, profile: _MediaProfile) -> bool | None:
    if isinstance(node, _MQConst):
        return node.value
    if isinstance(node, _MQNot):
        child = _mq_eval(node.child, profile)
        return None if child is None else not child
    if isinstance(node, _MQAll | _MQAny):
        results = [_mq_eval(child, profile) for child in node.children]
        decisive = isinstance(node, _MQAny)
        if decisive in results:
            return decisive
        return None if None in results else not decisive
    actual = _mq_actual(node.name, profile)
    if node.op == "bool":
        return actual not in (0.0, "0", "none", "no-preference")
    expected = node.value
    if isinstance(actual, str) or not isinstance(expected, float):
        return node.op == "=" and actual == expected
    difference = actual - expected
    return {
        "=": abs(difference) < 1e-6, "<": difference < -1e-6, "<=": difference <= 1e-6,
        ">": difference > 1e-6, ">=": difference >= -1e-6,
    }[node.op]


def _media_matches(text: str, profile: _MediaProfile) -> bool:
    if not text.strip():
        return True
    return any(_mq_eval(node, profile) is True for node in _parse_media_list(text.translate(_ASCII_LOWER)))


def _mq_features(node: _MQNode) -> Iterator[_MQFeature]:
    if isinstance(node, _MQFeature):
        yield node
    elif isinstance(node, _MQNot):
        yield from _mq_features(node.child)
    elif isinstance(node, _MQAll | _MQAny):
        for child in node.children:
            yield from _mq_features(child)


def _profile_points(points: set[float], bounds: tuple[int, int], base: set[int]) -> list[int]:
    low, high = bounds
    edges: set[int] = set()
    for point in sorted(points):
        for candidate in (math.floor(point) - 1, math.floor(point), math.ceil(point), math.ceil(point) + 1):
            if low <= candidate <= high:
                edges.add(candidate)
    if len(edges) > _MAX_PROFILE_POINTS:
        ordered = sorted(edges)
        step = len(ordered) / _MAX_PROFILE_POINTS
        edges = {ordered[int(index * step)] for index in range(_MAX_PROFILE_POINTS)}
    values = sorted(edges | base | {low, high})
    midpoints = {(left + right) // 2 for left, right in zip(values, values[1:], strict=False)}
    return sorted(set(values) | midpoints | base)


def _media_profiles(queries: Iterable[str]) -> list[_MediaProfile]:
    widths: set[float] = set()
    heights: set[float] = set()
    ratios: set[float] = set()
    sized = scheme = touch = shaped = False
    for query in queries:
        for node in _parse_media_list(query.translate(_ASCII_LOWER)):
            for feature in _mq_features(node):
                value = feature.value
                if feature.name in {"width", "device-width"}:
                    sized = True
                    if isinstance(value, float):
                        widths.add(value)
                elif feature.name in {"height", "device-height"}:
                    shaped = True
                    if isinstance(value, float):
                        heights.add(value)
                elif feature.name in {"aspect-ratio", "device-aspect-ratio", "orientation"}:
                    shaped = True
                    if isinstance(value, float):
                        ratios.add(value)
                elif feature.name == "prefers-color-scheme":
                    scheme = True
                elif feature.name in {"hover", "any-hover", "pointer", "any-pointer"}:
                    touch = True
    if not (sized or shaped or scheme or touch):
        return [_CANONICAL_PROFILE]
    height_values = (
        _profile_points(heights, _PROFILE_HEIGHT_RANGE, {780}) if shaped else [780]
    )
    for ratio in ratios:
        widths.update(ratio * height for height in height_values)
    width_values = _profile_points(widths, _PROFILE_WIDTH_RANGE, set(_PROFILE_WIDTHS))
    schemes = (False, True) if scheme else (False,)
    inputs = (False, True) if touch else (False,)
    while len(width_values) * len(height_values) * len(schemes) * len(inputs) > _MAX_PROFILES:
        height_values = sorted({780, *height_values[::2]})
        width_values = sorted(set(_PROFILE_WIDTHS) | set(width_values[::2]))
    profiles = [_CANONICAL_PROFILE]
    for width in width_values:
        for height in height_values:
            for dark in schemes:
                for coarse in inputs:
                    profile = _MediaProfile(width, height, dark, coarse)
                    if profile != _CANONICAL_PROFILE:
                        profiles.append(profile)
    return profiles


_STYLE_PROPERTIES = ("display", "visibility", "content-visibility")
_SUPPORTED_CSS_PROPERTIES = frozenset(
    {
        "color", "background", "background-color", "background-image", "border", "border-radius",
        "margin", "padding", "width", "height", "min-width", "max-width", "min-height", "max-height",
        "position", "top", "right", "bottom", "left", "inset", "float", "clear", "overflow",
        "opacity", "transform", "transition", "animation", "font", "font-size", "font-family",
        "font-weight", "font-style", "line-height", "letter-spacing", "text-align", "text-decoration",
        "text-transform", "white-space", "word-break", "gap", "row-gap", "column-gap", "grid",
        "grid-template", "grid-template-columns", "grid-template-rows", "grid-area", "grid-column",
        "grid-row", "flex", "flex-direction", "flex-wrap", "flex-grow", "flex-shrink", "flex-basis",
        "justify-content", "align-items", "align-content", "align-self", "place-items", "order",
        "aspect-ratio", "z-index", "filter", "box-shadow", "box-sizing", "outline", "cursor",
        "pointer-events", "user-select", "content", "list-style", "object-fit", "accent-color",
        "appearance", "clip-path", "mask", "backdrop-filter", "container-type", "text-wrap",
        "hyphens", "scroll-behavior", "isolation", "contain", "columns", "column-count",
    }
)


def _style_declarations(raw: Sequence[tuple[str, str, bool]]) -> tuple[tuple[str, str, bool], ...]:
    declarations: list[tuple[str, str, bool]] = []
    for prop, raw_value, important in raw:
        value = _css_unescape(raw_value)
        substituted = next(_css_var_calls(value), None) is not None
        if prop == "all":
            if value.strip().lower() in _CSS_WIDE or substituted:
                declarations.extend((name, value, important) for name in _STYLE_PROPERTIES)
        elif prop.startswith("--"):
            declarations.append((prop, value, important))
        elif prop in _STYLE_PROPERTIES and (substituted or _valid_css_value(prop, value) is not None):
            declarations.append((prop, value, important))
    return tuple(declarations)


def _supports_units(text: str) -> list[tuple[str, str, str]] | None:
    units: list[tuple[str, str, str]] = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        if text[index] == "(":
            end = _css_closing_delimiter(text, index, "(", ")")
            if end < 0:
                return None
            units.append(("group", text[index + 1:end], ""))
            index = end + 1
            continue
        match = _SUPPORTS_WORD_RE.match(text, index)
        if match is None:
            return None
        word = match[0].translate(_ASCII_LOWER)
        index = match.end()
        if text[index:index + 1] == "(":
            end = _css_closing_delimiter(text, index, "(", ")")
            if end < 0:
                return None
            units.append(("func", text[index + 1:end], word))
            index = end + 1
        else:
            units.append(("word", word, ""))
    return units


_SUPPORTS_WORD_RE = re.compile(r"[\w-]+")


def _supports_condition(text: str, depth: int = 0) -> bool:
    units = _supports_units(text)
    if not units or depth > 16:
        return False
    if units[0] == ("word", "not", ""):
        return len(units) == 2 and units[1][0] != "word" and not _supports_unit(units[1], depth)
    if units[0][0] == "word":
        return False
    result = _supports_unit(units[0], depth)
    joiner: str | None = None
    for index in range(1, len(units), 2):
        kind, word, _ = units[index]
        if (
            kind != "word" or word not in {"and", "or"} or (joiner is not None and word != joiner)
            or index + 1 >= len(units) or units[index + 1][0] == "word"
        ):
            return False
        joiner = word
        value = _supports_unit(units[index + 1], depth)
        result = (result and value) if word == "and" else (result or value)
    return result


def _supports_unit(unit: tuple[str, str, str], depth: int) -> bool:
    kind, payload, name = unit
    if kind == "func":
        return name == "selector" and _parse_selector(payload) is not None
    inner = payload.strip()
    lowered = inner.translate(_ASCII_LOWER)
    if inner.startswith("(") or re.match(r"not[\s(]", lowered):
        return _supports_condition(inner, depth + 1)
    prop, separator, value = inner.partition(":")
    prop, value = prop.strip(), value.strip()
    if not separator or not prop:
        return False
    if prop.startswith("--"):
        return True
    prop = prop.translate(_ASCII_LOWER)
    if not value or _CSS_IMPORTANT_RE.search(value):
        return False
    if prop in _STYLE_PROPERTIES:
        return _valid_css_value(prop, _css_unescape(value)) is not None
    return prop in _SUPPORTED_CSS_PROPERTIES


type _Specificity = tuple[int, int, int]
type _Selector = tuple[tuple[str, _CompoundSelector], ...]


@dataclass(frozen=True, slots=True)
class _PseudoClass:
    name: str
    a: int = 0
    b: int = 0
    selectors: tuple[_Selector, ...] = ()
    words: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _CompoundSelector:
    tag: str | None
    ids: tuple[str, ...]
    classes: tuple[str, ...]
    attrs: tuple[tuple[str, str | None, str | None, bool], ...]
    root_only: bool
    functions: tuple[tuple[str, tuple[_Selector, ...]], ...]
    specificity: _Specificity
    pseudos: tuple[_PseudoClass, ...] = ()
    relative: tuple[tuple[tuple[str, _Selector], ...], ...] = ()


@dataclass(frozen=True, slots=True)
class _CSSRule:
    parts: _Selector
    specificity: _Specificity
    order: int
    declarations: tuple[tuple[str, str, bool], ...]
    media: tuple[str, ...] = ()
    layer: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class _LayerStatement:
    path: tuple[str, ...]
    media: tuple[str, ...] = ()


type _SheetItem = _CSSRule | _LayerStatement


def _css_closing_delimiter(text: str, start: int, left: str, right: str) -> int:
    depth = 1
    quote = ""
    index = start + 1
    while index < len(text):
        ch = text[index]
        if ch == "\\":
            escape = _CSS_ESCAPE_RE.match(text, index)
            if escape:
                index = escape.end()
                continue
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == left:
            depth += 1
        elif ch == right:
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _css_rule_delimiter(text: str, start: int, *, statement: bool) -> int:
    """Find the `{` (or, for at-rules, `;`) that ends a prelude outside strings and brackets."""
    depth = 0
    quote = ""
    index = start
    while index < len(text):
        ch = text[index]
        if ch == "\\":
            escape = _CSS_ESCAPE_RE.match(text, index)
            if escape:
                index = escape.end()
                continue
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and (ch == "{" or (statement and ch == ";")):
            return index
        index += 1
    return -1


_PSEUDO_ELEMENTS = frozenset(
    {
        "before", "after", "first-line", "first-letter", "marker", "placeholder", "selection",
        "backdrop", "file-selector-button", "cue", "cue-region", "grammar-error", "spelling-error",
        "target-text", "details-content", "search-text", "scroll-marker", "scroll-marker-group",
        "checkmark", "picker-icon", "part", "slotted", "highlight", "picker",
    }
)
_LEGACY_PSEUDO_ELEMENTS = frozenset({"before", "after", "first-line", "first-letter"})
_NEVER_PSEUDO_CLASSES = frozenset(
    {
        "hover", "active", "focus", "focus-visible", "focus-within", "visited", "target",
        "target-within", "current", "past", "future", "playing", "paused", "seeking", "buffering",
        "stalled", "muted", "volume-locked", "fullscreen", "modal", "picture-in-picture",
        "popover-open", "user-invalid", "user-valid", "autofill", "indeterminate", "blank",
        "local-link",
    }
)
_STATIC_PSEUDO_CLASSES = frozenset(
    {
        "first-child", "last-child", "only-child", "first-of-type", "last-of-type", "only-of-type",
        "empty", "link", "any-link", "checked", "disabled", "enabled", "defined", "required",
        "optional", "read-only", "read-write", "placeholder-shown", "open",
    }
)
_NTH_RE = re.compile(
    r"\s*(?:(odd)|(even)|([+-]?\d*)n\s*(?:([+-])\s*(\d+))?|([+-]?\d+))\s*", re.IGNORECASE
)


def _parse_nth(text: str) -> tuple[int, int] | None:
    match = _NTH_RE.fullmatch(text)
    if match is None:
        return None
    if match[1]:
        return 2, 1
    if match[2]:
        return 2, 0
    if match[6] is not None:
        return 0, int(match[6])
    coefficient = match[3]
    a = 1 if coefficient in {"", "+"} else -1 if coefficient == "-" else int(coefficient)
    b = int(match[5]) * (-1 if match[4] == "-" else 1) if match[5] else 0
    return a, b


def _parse_relative_selector(raw: str, depth: int) -> tuple[str, _Selector, _Specificity] | None:
    text = raw.strip()
    combinator = " "
    if text[:1] in {">", "+", "~"}:
        combinator, text = text[0], text[1:]
    parsed = _parse_selector(text, depth)
    if parsed is None:
        return None
    return combinator, parsed[0], parsed[1]


def _parse_compound_selector(token: str, depth: int) -> _CompoundSelector | None:
    tag: str | None = None
    ids: list[str] = []
    classes: list[str] = []
    attrs: list[tuple[str, str | None, str | None, bool]] = []
    root_only = False
    functions: list[tuple[str, tuple[_Selector, ...]]] = []
    pseudos: list[_PseudoClass] = []
    relative: list[tuple[tuple[str, _Selector], ...]] = []
    additional: list[_Specificity] = []
    pseudo_classes = pseudo_elements = 0
    index = 0
    if token.startswith("*"):
        index = 1
    elif match := _CSS_IDENT_RE.match(token):
        tag = _css_unescape(match[0]).translate(_ASCII_LOWER)
        index = match.end()
    while index < len(token):
        marker = token[index]
        if marker == "[":
            end = _css_closing_delimiter(token, index, "[", "]")
            match = _ATTR_SEL_RE.fullmatch(token[index + 1:end].strip()) if end >= 0 else None
            if match is None:
                return None
            _, op, double, single, bare, flag = match.groups()
            value = next((v for v in (double, single, bare) if v is not None), None)
            attrs.append((match[1].lower(), op, _css_unescape(value) if value is not None else None, flag == "i"))
            index = end + 1
            continue
        if marker == ":":
            element = token[index + 1:index + 2] == ":"
            match = _CSS_IDENT_RE.match(token, index + 1 + element)
            if match is None:
                return None
            name = _css_unescape(match[0]).translate(_ASCII_LOWER)
            index = match.end()
            argument: str | None = None
            if token[index:index + 1] == "(":
                end = _css_closing_delimiter(token, index, "(", ")")
                if end < 0:
                    return None
                argument = token[index + 1:end]
                index = end + 1
            if element or (name in _LEGACY_PSEUDO_ELEMENTS and argument is None):
                if not (name in _PSEUDO_ELEMENTS or name.startswith(("-webkit-", "view-transition"))):
                    return None
                pseudos.append(_PseudoClass("never"))
                pseudo_elements += 1
                continue
            if argument is None:
                if name in {"root", "scope"}:
                    root_only = True
                    continue
                if name in _NEVER_PSEUDO_CLASSES:
                    pseudos.append(_PseudoClass("never"))
                elif name in _STATIC_PSEUDO_CLASSES:
                    pseudos.append(_PseudoClass(name))
                else:
                    return None
                pseudo_classes += 1
                continue
            if name in {"is", "where", "not"}:
                choices = [_parse_selector(sel, depth + 1) for sel in _css_arguments(argument)]
                valid = [choice for choice in choices if choice is not None]
                if name == "not" and (not choices or len(valid) != len(choices)):
                    return None
                functions.append((name, tuple(parts for parts, _ in valid)))
                if name != "where" and valid:
                    additional.append(max(spec for _, spec in valid))
                continue
            if name == "has":
                relatives = [_parse_relative_selector(sel, depth + 1) for sel in _css_arguments(argument)]
                valid_relatives = [item for item in relatives if item is not None]
                if not relatives or len(valid_relatives) != len(relatives):
                    return None
                relative.append(tuple((comb, parts) for comb, parts, _ in valid_relatives))
                additional.append(max(spec for _, _, spec in valid_relatives))
                continue
            if name in {"nth-child", "nth-last-child", "nth-of-type", "nth-last-of-type"}:
                formula, *rest = re.split(r"\s+of\s+", argument, maxsplit=1, flags=re.IGNORECASE)
                nth = _parse_nth(formula)
                if nth is None or (rest and name not in {"nth-child", "nth-last-child"}):
                    return None
                selectors_of: tuple[_Selector, ...] = ()
                if rest:
                    choices = [_parse_selector(sel, depth + 1) for sel in _css_arguments(rest[0])]
                    valid = [choice for choice in choices if choice is not None]
                    if not choices or len(valid) != len(choices):
                        return None
                    selectors_of = tuple(parts for parts, _ in valid)
                    additional.append(max(spec for _, spec in valid))
                pseudos.append(_PseudoClass(name, nth[0], nth[1], selectors_of))
                pseudo_classes += 1
                continue
            if name in {"lang", "dir"}:
                words = tuple(
                    word.strip().strip("\"'").translate(_ASCII_LOWER) for word in _css_arguments(argument)
                )
                if not words or not all(words):
                    return None
                pseudos.append(_PseudoClass(name, words=words))
                pseudo_classes += 1
                continue
            return None
        match = _CSS_IDENT_RE.match(token, index + 1)
        if match is None:
            return None
        name = _css_unescape(match[0])
        index = match.end()
        if marker == "#":
            ids.append(name)
        elif marker == ".":
            classes.append(name)
        else:
            return None
    specificity = (
        len(ids) + sum(spec[0] for spec in additional),
        len(classes) + len(attrs) + int(root_only) + pseudo_classes + sum(spec[1] for spec in additional),
        int(tag is not None) + pseudo_elements + sum(spec[2] for spec in additional),
    )
    return _CompoundSelector(
        tag, tuple(ids), tuple(classes), tuple(attrs), root_only, tuple(functions), specificity,
        tuple(pseudos), tuple(relative),
    )


def _parse_selector(raw: str, depth: int = 0) -> tuple[_Selector, _Specificity] | None:
    if depth >= 8:
        return None
    parsed: list[tuple[str, _CompoundSelector]] = []
    pending = ""
    for token in _css_tokens(raw.strip(), " \t\r\n\f>+~"):
        if token.isspace():
            continue
        if token in {">", "+", "~"}:
            if not parsed or pending:
                return None
            pending = token
            continue
        comp = _parse_compound_selector(token, depth)
        if comp is None or len(parsed) >= 16:
            return None
        parsed.append((pending or (" " if parsed else ""), comp))
        pending = ""
    if not parsed or pending:
        return None
    return tuple(parsed), (
        sum(comp.specificity[0] for _, comp in parsed),
        sum(comp.specificity[1] for _, comp in parsed),
        sum(comp.specificity[2] for _, comp in parsed),
    )


_LAYER_NAME_RE = re.compile(r"-?[A-Za-z_][\w-]*(?:\.-?[A-Za-z_][\w-]*){0,15}")
_AT_RULE_RE = re.compile(r"@([\w-]+)(.*)", re.DOTALL)
_AT_RULE_START_RE = re.compile(r"\s*@")


class _StyleSheetCollector:
    """Collect rules and layer declarations in document order with their conditions."""

    def __init__(self) -> None:
        self.items: list[_SheetItem] = []
        self.order = 0
        self.anonymous = 0

    def parse(
        self, css: str, media: tuple[str, ...], layer: tuple[str, ...] | None, depth: int = 0
    ) -> None:
        if depth >= 16:
            return
        text = _strip_css_comments(css) if depth == 0 else css
        pos = 0
        while pos < len(text):
            statement = _AT_RULE_START_RE.match(text, pos) is not None
            delim = _css_rule_delimiter(text, pos, statement=statement)
            if delim < 0:
                break
            prelude = text[pos:delim].strip()
            if text[delim] == ";":
                self._statement(prelude, media, layer)
                pos = delim + 1
                continue
            end = _css_closing_delimiter(text, delim, "{", "}")
            body = text[delim + 1:end if end >= 0 else len(text)]
            pos = end + 1 if end >= 0 else len(text)
            if prelude.startswith("@"):
                self._block(prelude, body, media, layer, depth)
            else:
                self._rule(prelude, body, media, layer)

    def _statement(self, prelude: str, media: tuple[str, ...], layer: tuple[str, ...] | None) -> None:
        match = _AT_RULE_RE.match(prelude)
        if match is None or match[1].translate(_ASCII_LOWER) != "layer":
            return
        names = [name.strip() for name in match[2].split(",")]
        if not all(_LAYER_NAME_RE.fullmatch(name) for name in names):
            return
        for name in names:
            self.items.append(_LayerStatement((*(layer or ()), *name.split(".")), media))

    def _block(
        self, prelude: str, body: str, media: tuple[str, ...], layer: tuple[str, ...] | None, depth: int
    ) -> None:
        match = _AT_RULE_RE.match(prelude)
        if match is None:
            return
        name, rest = match[1].translate(_ASCII_LOWER), match[2].strip()
        if name == "media":
            self.parse(body, (*media, rest) if rest else media, layer, depth + 1)
        elif name == "supports":
            if _supports_condition(rest):
                self.parse(body, media, layer, depth + 1)
        elif name == "layer":
            if not rest:
                self.anonymous += 1
                path = (*(layer or ()), f"\x00{self.anonymous}")
            elif _LAYER_NAME_RE.fullmatch(rest):
                path = (*(layer or ()), *rest.split("."))
            else:
                return
            self.items.append(_LayerStatement(path, media))
            self.parse(body, media, path, depth + 1)

    def _rule(
        self, prelude: str, body: str, media: tuple[str, ...], layer: tuple[str, ...] | None
    ) -> None:
        if not prelude:
            return
        declarations = _style_declarations(_split_css_declarations(body))
        if not declarations:
            return
        selectors = [_parse_selector(raw) for raw in _css_arguments(prelude)]
        valid = [selector for selector in selectors if selector is not None]
        if not selectors or len(valid) != len(selectors):
            return
        self.order += 1
        for parts, spec in valid:
            self.items.append(_CSSRule(parts, spec, self.order, declarations, media, layer))


def _empty_children() -> list[_HTMLElement | str]:
    return []


def _empty_custom_props() -> dict[str, str]:
    return {}


@dataclass(eq=False, slots=True)
class _HTMLElement:
    tag: str
    attrs: dict[str, str]
    parent: _HTMLElement | None = None
    previous: _HTMLElement | None = None
    last_child: _HTMLElement | None = None
    children: list[_HTMLElement | str] = field(default_factory=_empty_children)
    child_index: int = 1
    child_count: int = 1
    type_index: int = 1
    type_count: int = 1


def _index_siblings(root: _HTMLElement) -> None:
    """Record element-only sibling positions and links once the tree is final."""
    pending = [root]
    while pending:
        node = pending.pop()
        elements = [child for child in node.children if isinstance(child, _HTMLElement)]
        totals: dict[str, int] = {}
        for element in elements:
            totals[element.tag] = totals.get(element.tag, 0) + 1
        seen: dict[str, int] = {}
        previous: _HTMLElement | None = None
        for position, element in enumerate(elements, 1):
            seen[element.tag] = seen.get(element.tag, 0) + 1
            element.parent = node
            element.previous = previous
            element.child_index, element.child_count = position, len(elements)
            element.type_index, element.type_count = seen[element.tag], totals[element.tag]
            previous = element
        node.last_child = previous
        pending.extend(elements)


def _attribute_matches(actual: str, op: str, expected: str) -> bool:
    if op == "=":
        return actual == expected
    if op == "~=":
        return expected in actual.split()
    if op == "|=":
        return actual == expected or actual.startswith(expected + "-")
    if not expected:
        return False
    if op == "^=":
        return actual.startswith(expected)
    if op == "$=":
        return actual.endswith(expected)
    return expected in actual


def _element_siblings(elem: _HTMLElement) -> list[_HTMLElement]:
    if elem.parent is None:
        return [elem]
    return [child for child in elem.parent.children if isinstance(child, _HTMLElement)]


def _nth_matches(a: int, b: int, index: int) -> bool:
    if a == 0:
        return index == b
    return (index - b) % a == 0 and (index - b) // a >= 0


def _inherited_attribute(elem: _HTMLElement, *names: str) -> str | None:
    node: _HTMLElement | None = elem
    while node is not None:
        for name in names:
            if name in node.attrs:
                return node.attrs[name].strip().translate(_ASCII_LOWER)
        node = node.parent
    return None


_FORM_CONTROLS = frozenset({"button", "input", "select", "textarea", "optgroup", "option", "fieldset"})
_TEXT_INPUT_TYPES = frozenset(
    {"text", "search", "url", "tel", "email", "password", "date", "month", "week", "time",
     "datetime-local", "number"}
)


def _read_write(elem: _HTMLElement) -> bool:
    if elem.attrs.get("contenteditable", "false").strip().lower() in {"", "true", "plaintext-only"}:
        return True
    editable = elem.tag == "textarea" or (
        elem.tag == "input" and _normalize_input_type(elem.attrs.get("type", "text")) in _TEXT_INPUT_TYPES
    )
    return editable and "readonly" not in elem.attrs and "disabled" not in elem.attrs


def _pseudo_matches(pseudo: _PseudoClass, elem: _HTMLElement, quirks: bool) -> bool:
    name = pseudo.name
    if name == "never":
        return False
    if name == "first-child":
        return elem.child_index == 1
    if name == "last-child":
        return elem.child_index == elem.child_count
    if name == "only-child":
        return elem.child_count == 1
    if name == "first-of-type":
        return elem.type_index == 1
    if name == "last-of-type":
        return elem.type_index == elem.type_count
    if name == "only-of-type":
        return elem.type_count == 1
    if name in {"nth-child", "nth-last-child"}:
        if pseudo.selectors:
            def selected(node: _HTMLElement) -> bool:
                return any(_rule_matches(parts, node, quirks) for parts in pseudo.selectors)

            if not selected(elem):
                return False
            siblings = [node for node in _element_siblings(elem) if selected(node)]
            position = next(index for index, node in enumerate(siblings, 1) if node is elem)
            count = len(siblings)
        else:
            position, count = elem.child_index, elem.child_count
        index = position if name == "nth-child" else count - position + 1
        return _nth_matches(pseudo.a, pseudo.b, index)
    if name == "nth-of-type":
        return _nth_matches(pseudo.a, pseudo.b, elem.type_index)
    if name == "nth-last-of-type":
        return _nth_matches(pseudo.a, pseudo.b, elem.type_count - elem.type_index + 1)
    if name == "empty":
        return not elem.children
    if name in {"link", "any-link"}:
        return elem.tag in {"a", "area"} and "href" in elem.attrs
    if name == "checked":
        if elem.tag == "option":
            return "selected" in elem.attrs
        return (
            elem.tag == "input" and "checked" in elem.attrs
            and _normalize_input_type(elem.attrs.get("type", "text")) in {"checkbox", "radio"}
        )
    if name in {"disabled", "enabled"}:
        return elem.tag in _FORM_CONTROLS and ("disabled" in elem.attrs) == (name == "disabled")
    if name in {"required", "optional"}:
        return elem.tag in {"input", "select", "textarea"} and ("required" in elem.attrs) == (name == "required")
    if name in {"read-write", "read-only"}:
        return _read_write(elem) == (name == "read-write")
    if name == "placeholder-shown":
        if elem.tag == "textarea":
            return "placeholder" in elem.attrs and not any(isinstance(c, str) and c for c in elem.children)
        return elem.tag == "input" and "placeholder" in elem.attrs and not elem.attrs.get("value")
    if name == "open":
        return elem.tag in {"details", "dialog"} and "open" in elem.attrs
    if name == "defined":
        return True
    if name == "lang":
        language = _inherited_attribute(elem, "lang", "xml:lang")
        return language is not None and any(
            word == "*" or language == word or language.startswith(word + "-") for word in pseudo.words
        )
    if name == "dir":
        direction = _inherited_attribute(elem, "dir")
        return (direction if direction in {"ltr", "rtl"} else "ltr") in pseudo.words
    return False


def _relative_matches(combinator: str, parts: _Selector, anchor: _HTMLElement, quirks: bool) -> bool:
    if combinator in {" ", ">"}:
        roots = [child for child in anchor.children if isinstance(child, _HTMLElement)]
    else:
        siblings = _element_siblings(anchor)
        roots = siblings[next(index for index, node in enumerate(siblings) if node is anchor) + 1:]
        if combinator == "+":
            roots = roots[:1]
    deep = len(parts) > 1 or combinator == " "
    pending = list(reversed(roots))
    while pending:
        node = pending.pop()
        if _rule_matches(parts, node, quirks, anchor=anchor, leading=combinator):
            return True
        if deep:
            pending.extend(child for child in reversed(node.children) if isinstance(child, _HTMLElement))
    return False


def _compound_matches(comp: _CompoundSelector, elem: _HTMLElement, quirks: bool) -> bool:
    if comp.root_only and elem.parent is not None:
        return False
    if comp.tag is not None and elem.tag != comp.tag:
        return False
    elem_id = elem.attrs.get("id")
    classes = elem.attrs.get("class", "").split()
    if quirks:
        elem_id = elem_id.translate(_ASCII_LOWER) if elem_id is not None else None
        classes = [cls.translate(_ASCII_LOWER) for cls in classes]
    if any((ident.translate(_ASCII_LOWER) if quirks else ident) != elem_id for ident in comp.ids):
        return False
    if any((cls.translate(_ASCII_LOWER) if quirks else cls) not in classes for cls in comp.classes):
        return False
    for name, op, expected, insensitive in comp.attrs:
        actual = elem.attrs.get(name)
        if actual is None:
            return False
        if op is not None and expected is not None:
            if insensitive:
                actual = actual.translate(_ASCII_LOWER)
                expected = expected.translate(_ASCII_LOWER)
            if not _attribute_matches(actual, op, expected):
                return False
    if not all(_pseudo_matches(pseudo, elem, quirks) for pseudo in comp.pseudos):
        return False
    for name, choices in comp.functions:
        matched = any(_rule_matches(parts, elem, quirks) for parts in choices)
        if matched == (name == "not"):
            return False
    return all(
        any(_relative_matches(comb, parts, elem, quirks) for comb, parts in group)
        for group in comp.relative
    )


def _anchored(node: _HTMLElement, anchor: _HTMLElement, combinator: str) -> bool:
    if combinator == ">":
        return node.parent is anchor
    if combinator == "+":
        return node.previous is anchor
    candidate = node.previous if combinator == "~" else node.parent
    while candidate is not None:
        if candidate is anchor:
            return True
        candidate = candidate.previous if combinator == "~" else candidate.parent
    return False


def _rule_matches(
    parts: _Selector, elem: _HTMLElement, quirks: bool,
    *, anchor: _HTMLElement | None = None, leading: str = " ",
) -> bool:
    @cache
    def match(position: int, node: _HTMLElement) -> bool:
        combinator, compound = parts[position]
        if not _compound_matches(compound, node, quirks):
            return False
        if position == 0:
            return anchor is None or _anchored(node, anchor, leading)
        sibling = combinator in {"+", "~"}
        candidate = node.previous if sibling else node.parent
        while candidate is not None:
            if match(position - 1, candidate):
                return True
            if combinator in {">", "+"}:
                break
            candidate = candidate.previous if sibling else candidate.parent
        return False

    result = match(len(parts) - 1, elem)
    match.cache_clear()
    return result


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
    searchable_text: str | None = None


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


ORIGINAL_TEXT_EXTRACTOR_VERSION = 12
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


_HEAD_TAGS = frozenset({"base", "link", "meta", "title", "style", "script", "template", "noscript", "noframes"})
_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_TABLE_SECTIONS = frozenset({"thead", "tbody", "tfoot"})
_TABLE_TEXT_CONTEXTS = _TABLE_SECTIONS | {"table", "tr"}
_CELL_TAGS = frozenset({"td", "th"})
_TABLE_STRUCTURE = _TABLE_SECTIONS | _CELL_TAGS | {"caption", "colgroup", "col", "tr"}
_FOSTER_EXEMPT = _TABLE_STRUCTURE | {"table", "script", "style", "template"}
_TABLE_SCOPE = frozenset({"table", "template", "html"})
_NESTED_TABLE_SCOPE = _TABLE_SCOPE | _CELL_TAGS | {"caption"}
_SCOPE_BOUNDARIES = frozenset({"html", "table", "td", "th", "caption", "button", "object", "applet", "marquee", "template", "noscript", "svg"})
_INERT_HTML = frozenset({"script", "style", "noscript", "template", "svg", "iframe", "canvas", "noframes", "noembed"})
_LEGACY_INERT = frozenset({"template", "noscript"})
_STYLESHEET_BARRIERS = _INERT_HTML | {"title", "textarea"}
_DOCTYPE_RE = re.compile(
    r"""doctype(?:\s+([^\s"'>]+))?(?:\s+(public|system))?(?:\s*("[^"]*"|'[^']*'))?(?:\s*("[^"]*"|'[^']*'))?""",
    re.IGNORECASE | re.DOTALL,
)
_QUIRKS_PUBLIC_IDS = frozenset(
    {"-//w3o//dtd w3 html strict 3.0//en//", "-/w3c/dtd html 4.0 transitional/en", "html"}
)
_QUIRKS_PUBLIC_PREFIXES = (
    "+//silmaril//dtd html pro v0r11 19970101//", "-//as//dtd html 3.0 aswedit + extensions//",
    "-//advasoft ltd//dtd html 3.0 aswedit + extensions//", "-//ietf//dtd html 2.0 level 1//",
    "-//ietf//dtd html 2.0 level 2//", "-//ietf//dtd html 2.0 strict level 1//",
    "-//ietf//dtd html 2.0 strict level 2//", "-//ietf//dtd html 2.0 strict//", "-//ietf//dtd html 2.0//",
    "-//ietf//dtd html 2.1e//", "-//ietf//dtd html 3.0//", "-//ietf//dtd html 3.2 final//",
    "-//ietf//dtd html 3.2//", "-//ietf//dtd html 3//", "-//ietf//dtd html level 0//",
    "-//ietf//dtd html level 1//", "-//ietf//dtd html level 2//", "-//ietf//dtd html level 3//",
    "-//ietf//dtd html strict level 0//", "-//ietf//dtd html strict level 1//",
    "-//ietf//dtd html strict level 2//", "-//ietf//dtd html strict level 3//", "-//ietf//dtd html strict//",
    "-//ietf//dtd html//", "-//metrius//dtd metrius presentational//",
    "-//microsoft//dtd internet explorer 2.0 html strict//", "-//microsoft//dtd internet explorer 2.0 html//",
    "-//microsoft//dtd internet explorer 2.0 tables//", "-//microsoft//dtd internet explorer 3.0 html strict//",
    "-//microsoft//dtd internet explorer 3.0 html//", "-//microsoft//dtd internet explorer 3.0 tables//",
    "-//netscape comm. corp.//dtd html//", "-//netscape comm. corp.//dtd strict html//",
    "-//o'reilly and associates//dtd html 2.0//", "-//o'reilly and associates//dtd html extended 1.0//",
    "-//o'reilly and associates//dtd html extended relaxed 1.0//",
    "-//sq//dtd html 2.0 hotmetal + extensions//",
    "-//softquad software//dtd hotmetal pro 6.0::19990601::extensions to html 4.0//",
    "-//softquad//dtd hotmetal pro 4.0::19971010::extensions to html 4.0//",
    "-//spyglass//dtd html 2.0 extended//", "-//sun microsystems corp.//dtd hotjava html//",
    "-//sun microsystems corp.//dtd hotjava strict html//", "-//w3c//dtd html 3 1995-03-24//",
    "-//w3c//dtd html 3.2 draft//", "-//w3c//dtd html 3.2 final//", "-//w3c//dtd html 3.2//",
    "-//w3c//dtd html 3.2s draft//", "-//w3c//dtd html 4.0 frameset//", "-//w3c//dtd html 4.0 transitional//",
    "-//w3c//dtd html experimental 19960712//", "-//w3c//dtd html experimental 970421//",
    "-//w3c//dtd w3 html//", "-//w3o//dtd w3 html 3.0//", "-//webtechs//dtd mozilla html 2.0//",
    "-//webtechs//dtd mozilla html//",
)


def _doctype_quirks(decl: str) -> bool:
    match = _DOCTYPE_RE.match(decl.strip())
    if match is None or (match[1] or "").translate(_ASCII_LOWER) != "html":
        return True
    keyword = (match[2] or "").translate(_ASCII_LOWER)
    first = match[3][1:-1].translate(_ASCII_LOWER) if match[3] else None
    second = match[4][1:-1].translate(_ASCII_LOWER) if match[4] else None
    public, system = (first, second) if keyword == "public" else (None, first)
    if system == "http://www.ibm.com/data/dtd/v11/ibmxhtml1-transitional.dtd":
        return True
    if public is None:
        return False
    if public in _QUIRKS_PUBLIC_IDS or public.startswith(_QUIRKS_PUBLIC_PREFIXES):
        return True
    return system is None and public.startswith(
        ("-//w3c//dtd html 4.01 frameset//", "-//w3c//dtd html 4.01 transitional//")
    )


class _HTMLTreeBuilder(HTMLParser):
    """Build the document tree used by the screen-text extractor."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _HTMLElement("html", {})
        self.head = self._append(self.root, "head", {})
        self.body = self._append(self.root, "body", {})
        self.quirks_mode = True
        self._stack = [self.root, self.head]
        self._in_body = False
        self._head_closed = False
        self._seen_content = False
        self._rcdata: _HTMLElement | None = None
        self._in_rcdata_fallback = False

    @staticmethod
    def _append(parent: _HTMLElement, tag: str, attrs: dict[str, str]) -> _HTMLElement:
        node = _HTMLElement(tag, attrs, parent, parent.last_child)
        parent.children.append(node)
        parent.last_child = node
        return node

    def _start_body(self) -> None:
        self._in_body = True
        self._stack = [self.root, self.body]

    def _close_to(self, tags: frozenset[str], barriers: frozenset[str]) -> bool:
        for idx in range(len(self._stack) - 1, 1, -1):
            tag = self._stack[idx].tag
            if tag in tags:
                del self._stack[idx:]
                return True
            if tag in barriers:
                break
        return False

    def _nearest(self, tags: frozenset[str]) -> int:
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx].tag in tags:
                return idx
        return 0

    def _close_optional(self, tag: str) -> None:
        if tag in {"a", "button"}:
            self._close_to(frozenset({tag}), _SCOPE_BOUNDARIES)
        if tag in _HTML_P_CLOSING_TAGS:
            self._close_to(frozenset({"p"}), _SCOPE_BOUNDARIES)
        if tag in _HEADINGS and self._stack[-1].tag in _HEADINGS:
            self._stack.pop()
        if tag in _TABLE_SECTIONS or tag in {"tr", "td", "th", "caption", "colgroup"}:
            scope = frozenset({"table", "template", "noscript", "svg"})
            self._close_to(frozenset({"caption", "colgroup"}), scope)
            if tag not in _CELL_TAGS:
                self._close_to(frozenset({"tr"}), scope)
            if tag not in _CELL_TAGS and tag != "tr":
                self._close_to(_TABLE_SECTIONS, scope)
        rule = _IMPLICIT_CLOSE_RULES.get(tag)
        if rule is not None and tag not in _TABLE_TEXT_CONTEXTS:
            targets, barriers = rule
            if tag == "optgroup":
                self._close_to(frozenset({"option"}), barriers | {"noscript", "svg"})
                targets = frozenset({"optgroup"})
            self._close_to(targets, barriers | {"noscript", "svg"})

    def _insert_table_wrappers(self, tag: str) -> None:
        current = self._stack[-1]
        if tag == "col" and current.tag == "table":
            self._stack.append(self._append(current, "colgroup", {}))
        if tag in _CELL_TAGS or tag == "tr":
            if current.tag == "table":
                current = self._append(current, "tbody", {})
                self._stack.append(current)
            if tag in _CELL_TAGS and current.tag in _TABLE_SECTIONS:
                self._stack.append(self._append(current, "tr", {}))

    def _clear_table_context(self, table: int, tag: str) -> None:
        """Pop back to the table, section or row that receives a table-structure tag."""
        def innermost(tags: frozenset[str]) -> int | None:
            for idx in range(len(self._stack) - 1, table, -1):
                if self._stack[idx].tag in tags:
                    return idx
            return None

        if tag == "col" and self._stack[-1].tag == "colgroup":
            return
        if tag in _CELL_TAGS and (row := innermost(frozenset({"tr"}))) is not None:
            del self._stack[row + 1:]
            return
        if tag in _CELL_TAGS or tag == "tr":
            section = innermost(_TABLE_SECTIONS)
            if section is not None:
                del self._stack[section + 1:]
            else:
                del self._stack[table + 1:]
                self._stack.append(self._append(self._stack[table], "tbody", {}))
            if tag in _CELL_TAGS:
                self._stack.append(self._append(self._stack[-1], "tr", {}))
            return
        del self._stack[table + 1:]
        if tag == "col":
            self._stack.append(self._append(self._stack[table], "colgroup", {}))

    def _foster(self, tag: str, attrs: dict[str, str]) -> _HTMLElement:
        for idx in range(len(self._stack) - 1, -1, -1):
            candidate = self._stack[idx]
            if candidate.tag == "template":
                return self._append(candidate, tag, attrs)
            if candidate.tag == "table" and candidate.parent is not None:
                parent = candidate.parent
                node = _HTMLElement(tag, attrs, parent, candidate.previous)
                parent.children.insert(parent.children.index(candidate), node)
                candidate.previous = node
                return node
        return self._append(self._stack[-1], tag, attrs)

    def handle_decl(self, decl: str) -> None:
        if not self._seen_content and not self._in_body and decl.lower().startswith("doctype"):
            self.quirks_mode = _doctype_quirks(decl)
            self._seen_content = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._seen_content = True
        attributes: dict[str, str] = {}
        for key, value in attrs:
            attributes.setdefault(key, value or "")
        if tag in {"html", "head", "body"}:
            if any(node.tag in _LEGACY_INERT for node in self._stack[2:]):
                return
            if tag == "html":
                for key, value in attributes.items():
                    self.root.attrs.setdefault(key, value)
            elif tag == "head" and not self._in_body and not self._head_closed:
                self.head.attrs.update(attributes)
            elif tag == "body":
                if not self._in_body:
                    self._start_body()
                for key, value in attributes.items():
                    self.body.attrs.setdefault(key, value)
            return
        if not self._in_body and len(self._stack) == 2 and tag not in _HEAD_TAGS:
            self._start_body()
        if self._stack[-1].tag == "colgroup" and tag not in {"col", "template"}:
            self._stack.pop()
        table = self._nearest(_TABLE_SCOPE)
        in_table = self._stack[table].tag == "table"
        if tag == "table":
            nested = self._nearest(_NESTED_TABLE_SCOPE)
            if self._stack[nested].tag == "table" and nested > 1:
                del self._stack[nested:]
        top = self._stack[-1]
        if in_table and tag in _TABLE_STRUCTURE:
            self._clear_table_context(table, tag)
            node = self._append(self._stack[-1], tag, attributes)
        elif top.tag in _TABLE_TEXT_CONTEXTS and tag not in _FOSTER_EXEMPT:
            if tag == "form" or (tag == "input" and attributes.get("type", "").lower() == "hidden"):
                self._append(top, tag, attributes)
                return
            node = self._foster(tag, attributes)
        else:
            self._close_optional(tag)
            self._insert_table_wrappers(tag)
            node = self._append(self._stack[-1], tag, attributes)
        if tag not in _HTML_VOID_TAGS:
            self._stack.append(node)
        if tag in {"textarea", "title"}:
            self._rcdata = node
            self._in_rcdata_fallback = tag not in getattr(self, "RCDATA_CONTENT_ELEMENTS", ())
            if self._in_rcdata_fallback:
                self.set_cdata_mode(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if self._rcdata is not None:
            self._in_rcdata_fallback = True
            self.set_cdata_mode(tag)
        elif tag in {"script", "style", "iframe", "noembed", "noframes"}:
            self.set_cdata_mode(tag)
        elif any(node.tag == "svg" for node in self._stack[2:]):
            self.handle_endtag(tag)

    def _finish_rcdata(self) -> None:
        node = self._rcdata
        if node is not None and self._in_rcdata_fallback:
            node.children[:] = [unescape("".join(text for text in node.children if isinstance(text, str)))]
        self._rcdata = None
        self._in_rcdata_fallback = False

    def handle_endtag(self, tag: str) -> None:
        if tag == "br":
            self.handle_starttag("br", [])
            return
        if tag == "head" and not self._in_body and len(self._stack) == 2:
            self._head_closed = True
        if self._rcdata is not None and tag == self._rcdata.tag:
            self._finish_rcdata()
        if tag in _HEADINGS:
            self._close_to(_HEADINGS, _SCOPE_BOUNDARIES)
            return
        if tag == "p":
            if not self._close_to(frozenset({"p"}), _SCOPE_BOUNDARIES) and self._in_body:
                self.handle_starttag("p", [])
                self._close_to(frozenset({"p"}), _SCOPE_BOUNDARIES)
            return
        self._close_to(frozenset({tag}), _LEGACY_INERT | {"svg"})

    def handle_data(self, data: str) -> None:
        if data.strip():
            self._seen_content = True
        if not self._in_body and len(self._stack) == 2:
            if not data.strip():
                return
            self._start_body()
        current = self._stack[-1]
        if current.tag == "colgroup" and data.strip():
            self._stack.pop()
            current = self._stack[-1]
        if current.tag in _TABLE_TEXT_CONTEXTS and data.strip():
            for node in reversed(self._stack):
                if node.tag in _LEGACY_INERT:
                    break
                if node.tag == "table" and node.parent is not None:
                    siblings = node.parent.children
                    position = siblings.index(node)
                    if position and isinstance(previous := siblings[position - 1], str):
                        siblings[position - 1] = previous + data
                    else:
                        siblings.insert(position, data)
                    return
        current.children.append(data)

    def close(self) -> None:
        super().close()
        if self._rcdata is not None:
            remaining = cast(str, getattr(self, "rawdata", ""))
            if remaining:
                self._rcdata.children.append(
                    remaining if self._in_rcdata_fallback else unescape(remaining)
                )
            self._finish_rcdata()
        _index_siblings(self.root)


def _collect_stylesheets(tree: _HTMLTreeBuilder) -> list[_SheetItem]:
    collector = _StyleSheetCollector()
    queue = [tree.root]
    while queue:
        node = queue.pop()
        if node.tag == "style" and node.attrs.get("type", "").strip().lower() in {"", "text/css"}:
            media = node.attrs.get("media", "").strip()
            sheet = "".join(child for child in node.children if isinstance(child, str))
            collector.parse(sheet, (media,) if media else (), None)
        if node.tag not in _STYLESHEET_BARRIERS:
            queue.extend(child for child in reversed(node.children) if isinstance(child, _HTMLElement))
    return collector.items


def _css_display(value: str) -> str | None:
    if value in _VALID_CSS_DISPLAY_VALUES:
        return value
    if value == "flow":
        return "block"
    words = value.split()
    outer = [word for word in words if word in {"block", "inline", "run-in"}]
    inner = [word for word in words if word in {"flow", "flow-root", "table", "flex", "grid", "ruby"}]
    list_items = words.count("list-item")
    if (
        len(words) < 2 or len(outer) > 1 or len(inner) > 1 or list_items > 1
        or len(words) != len(outer) + len(inner) + list_items
        or (list_items and inner and inner[0] not in {"flow", "flow-root"})
    ):
        return None
    if outer == ["inline"]:
        return "inline"
    if outer == ["run-in"]:
        return "run-in"
    if not outer and inner == ["ruby"]:
        return "ruby"
    return "block"


def _valid_css_value(prop: str, value: str) -> str | None:
    value = value.strip().lower()
    if prop == "display":
        return _css_display(value)
    if prop == "visibility" and value in _VALID_CSS_VISIBILITY_VALUES:
        return value
    if prop == "content-visibility" and value in _CSS_WIDE | {"visible", "hidden", "auto"}:
        return value
    return None


def _computed_custom_properties(
    local: Mapping[str, str], inherited: Mapping[str, str]
) -> dict[str, str]:
    computed = dict(inherited)
    active: list[str] = []
    cyclic: set[str] = set()
    done: set[str] = set()

    def get(name: str) -> str | None:
        if name not in local or name in done:
            return computed.get(name)
        if name in active:
            cyclic.update(active[active.index(name):])
            return None
        if len(active) >= 64:
            return None
        active.append(name)
        raw = local[name]
        # References in fallbacks are dependencies even if the fallback is unused.
        for call in _css_var_calls(raw):
            reference = re.match(r"\s*(--[\w-]+)", raw[call.end():])
            if reference is not None:
                get(reference[1])
        keyword = raw.lower()
        value = (
            inherited.get(name) if keyword in _CSS_WIDE - {"initial"}
            else None if keyword == "initial" or name in cyclic
            else _resolve_css_vars(raw, get)
        )
        active.pop()
        done.add(name)
        if value is None:
            computed.pop(name, None)
        else:
            computed[name] = value
        return value

    for name in local:
        get(name)
    return computed


_DEFAULT_BLOCK_TAGS = (
    _HTML_BLOCK_TAGS - {"head", "title", "textarea", "br", "option", "optgroup"}
) | {"html", "ol", "ul", "center", "dir", "search", "menu", "hgroup"}
_BLOCK_DISPLAYS = frozenset({
    "block", "flex", "grid", "table", "list-item", "flow-root",
    "table-row", "table-cell", "table-caption", "table-row-group",
    "table-header-group", "table-footer-group",
})


def _ua_display(node: _HTMLElement) -> str:
    if (
        node.tag in _INERT_HTML | {"head", "datalist", "rp"}
        or "hidden" in node.attrs
        or "popover" in node.attrs
        or (node.tag == "dialog" and "open" not in node.attrs)
    ):
        return "none"
    return "block" if node.tag in _DEFAULT_BLOCK_TAGS else "inline"


@dataclass(frozen=True, slots=True)
class _ComputedHTMLStyle:
    display: str = "inline"
    visibility: str = "visible"
    content_visibility: str = "visible"
    custom_properties: dict[str, str] = field(default_factory=_empty_custom_props)


type _Priority = tuple[bool, bool, int, _Specificity, int, int]
type _Candidate = tuple[_Priority, str, int]
type _RenderEvent = tuple[_HTMLElement | str, _ComputedHTMLStyle, bool, bool]


class _LayerNode:
    __slots__ = ("children",)

    def __init__(self) -> None:
        self.children: dict[str, _LayerNode] = {}


class _Cascade:
    """Profile-independent selector matches plus per-profile rule activity and layer order."""

    def __init__(self, items: Sequence[_SheetItem], quirks: bool) -> None:
        self.items = list(items)
        self.rules = [item for item in self.items if isinstance(item, _CSSRule)]
        self.quirks = quirks
        self.conditions = list(dict.fromkeys(item.media for item in self.items if item.media))
        self._matched: dict[int, tuple[int, ...]] = {}

    def media_queries(self) -> list[str]:
        return [query for condition in self.conditions for query in condition]

    def key(self, profile: _MediaProfile) -> tuple[bool, ...]:
        return tuple(
            all(_media_matches(query, profile) for query in condition) for condition in self.conditions
        )

    def state(self, key: tuple[bool, ...]) -> _CascadeState:
        active = {condition for condition, on in zip(self.conditions, key, strict=True) if on}
        root = _LayerNode()
        for item in self.items:
            if item.media and item.media not in active:
                continue
            node = root
            for name in item.path if isinstance(item, _LayerStatement) else item.layer or ():
                node = node.children.setdefault(name, _LayerNode())
        ranks: dict[tuple[str, ...], int] = {}

        def visit(node: _LayerNode, path: tuple[str, ...]) -> None:
            for name, child in node.children.items():
                visit(child, (*path, name))
            ranks[path] = len(ranks)

        visit(root, ())
        rule_ranks = [
            ranks[rule.layer or ()] if not rule.media or rule.media in active else -1
            for rule in self.rules
        ]
        return _CascadeState(self, rule_ranks, ranks[()])

    def matched(self, node: _HTMLElement) -> tuple[int, ...]:
        cached = self._matched.get(id(node))
        if cached is None:
            cached = tuple(
                index for index, rule in enumerate(self.rules)
                if _rule_matches(rule.parts, node, self.quirks)
            )
            self._matched[id(node)] = cached
        return cached


class _CascadeState:
    def __init__(self, cascade: _Cascade, ranks: list[int], unlayered: int) -> None:
        self.cascade = cascade
        self.ranks = ranks
        self.unlayered = unlayered
        self._styles: dict[int, _ComputedHTMLStyle] = {}

    def style(self, node: _HTMLElement, parent: _ComputedHTMLStyle) -> _ComputedHTMLStyle:
        cached = self._styles.get(id(node))
        if cached is None:
            cached = _compute_html_style(node, parent, self)
            self._styles[id(node)] = cached
        return cached


def _next_layer(candidates: Sequence[_Candidate], index: int) -> int:
    """Skip every remaining candidate from the same importance and cascade layer."""
    important, layer = candidates[index][0][0], candidates[index][2]
    index += 1
    while index < len(candidates) and candidates[index][0][0] == important and candidates[index][2] == layer:
        index += 1
    return index


def _cascaded_custom_property(candidates: Sequence[_Candidate]) -> str | None:
    index = 0
    while index < len(candidates):
        keyword = candidates[index][1].strip().lower()
        if keyword == "revert":
            return None
        if keyword == "revert-layer":
            index = _next_layer(candidates, index)
            continue
        return candidates[index][1]
    return None


def _compute_html_style(
    node: _HTMLElement, parent: _ComputedHTMLStyle, state: _CascadeState
) -> _ComputedHTMLStyle:
    candidates: dict[str, list[_Candidate]] = {}
    unlayered = state.unlayered
    for index in state.cascade.matched(node):
        rank = state.ranks[index]
        if rank < 0:
            continue
        rule = state.cascade.rules[index]
        for position, (prop, value, important) in enumerate(rule.declarations):
            priority = (important, False, -rank if important else rank, rule.specificity, rule.order, position)
            candidates.setdefault(prop, []).append((priority, value, rank))
    if inline_style := node.attrs.get("style"):
        declarations = _style_declarations(_split_css_declarations(inline_style))
        for position, (prop, value, important) in enumerate(declarations):
            priority = (important, True, -unlayered if important else unlayered, (0, 0, 0), 0, position)
            candidates.setdefault(prop, []).append((priority, value, unlayered))
    for entries in candidates.values():
        entries.sort(key=lambda candidate: candidate[0], reverse=True)

    local: dict[str, str] = {}
    for prop, entries in candidates.items():
        if prop.startswith("--") and (value := _cascaded_custom_property(entries)) is not None:
            local[prop] = value
    custom = _computed_custom_properties(local, parent.custom_properties)

    def computed(prop: str, *, initial: str, inherited: str, ua: str, inherits: bool = False) -> str:
        entries = candidates.get(prop, [])
        index = 0
        while index < len(entries):
            resolved = _resolve_css_vars(entries[index][1], custom.get)
            value = _valid_css_value(prop, resolved) if resolved is not None else None
            if value == "revert":
                return ua
            if value == "revert-layer":
                index = _next_layer(entries, index)
                continue
            if value == "inherit":
                return inherited
            if value is None or value == "unset":
                return inherited if inherits else initial
            return initial if value == "initial" else value
        return ua

    return _ComputedHTMLStyle(
        display=computed("display", initial="inline", inherited=parent.display, ua=_ua_display(node)),
        visibility=computed(
            "visibility", initial="visible", inherited=parent.visibility,
            ua=parent.visibility, inherits=True,
        ),
        content_visibility=computed(
            "content-visibility", initial="visible", inherited=parent.content_visibility,
            ua="hidden" if node.attrs.get("hidden") == "until-found" else "visible",
        ),
        custom_properties=custom,
    )


class _HTMLText:
    def __init__(self) -> None:
        self.buffer: list[str] = []
        self.blocks: list[tuple[str | None, str]] = []
        self.visibility_map: list[tuple[bool, str]] = []
        self.order: list[str] = []
        self.heading: str | None = None
        self.pending_heading = False
        self.has_body_text = False

    def emit(self, value: str, *, in_head: bool = False, ordered: bool = True) -> None:
        text = _normalize(value)
        if text:
            self.blocks.append((self.heading, text))
            self.visibility_map.append((True, text))
            if ordered:
                self.order.append(text)
            self.pending_heading = False
            self.has_body_text |= not in_head

    def flush(self) -> None:
        if self.buffer:
            self.emit("".join(self.buffer))
            self.buffer.clear()

    def set_heading(self, title: str) -> None:
        self.finish_heading()
        self.heading = title
        self.pending_heading = True
        self.order.append(title)

    def finish_heading(self) -> None:
        if self.pending_heading and self.heading:
            self.emit(self.heading, ordered=False)


def _control_text(node: _HTMLElement) -> str | None:
    if node.tag == "textarea":
        raw = "".join(child for child in node.children if isinstance(child, str)).removeprefix("\n")
        return raw or node.attrs.get("placeholder", "")
    if node.tag == "img":
        return node.attrs.get("alt", "")
    if node.tag == "input":
        kind = _normalize_input_type(node.attrs.get("type", "text"))
        if kind == "image":
            return node.attrs.get("alt", "")
        value = _sanitize_input_value(kind, node.attrs.get("value", ""), multiple="multiple" in node.attrs)
        if not value and kind in _PLACEHOLDER_INPUT_TYPES:
            return node.attrs.get("placeholder", "")
        return value if kind not in _NON_VISIBLE_INPUT_TYPES else ""
    return None


def _legacy_hidden_blocks(node: _HTMLElement) -> list[tuple[bool, str]]:
    blocks: list[tuple[bool, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        text = _normalize("".join(buffer))
        buffer.clear()
        if text:
            blocks.append((False, text))

    pending: list[_HTMLElement | str | None] = list(reversed(node.children))
    while pending:
        child = pending.pop()
        if child is None:
            flush()
        elif isinstance(child, str):
            buffer.append(child)
        elif child.tag not in _INERT_HTML - _LEGACY_INERT:
            if child.tag in _HTML_BLOCK_TAGS:
                flush()
                pending.append(None)
            pending.extend(reversed(child.children))
    flush()
    return blocks


def _render_html_text(
    tree: _HTMLTreeBuilder, state: _CascadeState, *, main_content: bool
) -> _HTMLText:
    result = _HTMLText()
    heading_buffer: list[str] | None = None
    pending: list[_RenderEvent] = [(tree.root, _ComputedHTMLStyle(), False, False)]
    while pending:
        child, style, exiting, heading = pending.pop()
        if isinstance(child, str):
            if style.visibility == "visible":
                (heading_buffer if heading_buffer is not None else result.buffer).append(child)
            continue
        if exiting:
            if heading and heading_buffer is not None:
                title = _normalize("".join(heading_buffer))
                heading_buffer = None
                if title:
                    result.set_heading(title)
            result.flush()
            continue
        tag = child.tag
        if tag in _LEGACY_INERT:
            result.visibility_map.extend(_legacy_hidden_blocks(child))
            continue
        if tag in _INERT_HTML:
            continue
        if main_content and tag in _IGNORED_HTML:
            result.flush()
            continue
        style = state.style(child, style)
        if tag == "head" and style.display == "none":
            pending.extend(
                (node, style, False, False) for node in reversed(child.children)
                if isinstance(node, _HTMLElement) and node.tag in _LEGACY_INERT | {"title"}
            )
            continue
        if tag == "title":
            result.flush()
            result.emit("".join(t for t in child.children if isinstance(t, str)), in_head=True)
            continue
        children = child.children
        if style.display == "none" or style.content_visibility == "hidden":
            continue
        visible = style.visibility == "visible"
        if tag == "input" and _normalize_input_type(child.attrs.get("type", "text")) == "hidden":
            continue
        if tag in {"br", "hr"} and visible:
            if heading_buffer is not None:
                heading_buffer.append("\n")
            else:
                result.flush()
            continue
        if (control := _control_text(child)) is not None:
            if visible and control:
                result.flush()
                result.emit(control)
            continue
        if tag == "details" and "open" not in child.attrs:
            summary = next((node for node in children if isinstance(node, _HTMLElement) and node.tag == "summary"), None)
            children = [summary] if summary is not None else []
        boundary = visible and style.display in _BLOCK_DISPLAYS
        if boundary:
            if heading_buffer is not None:
                title = _normalize("".join(heading_buffer))
                heading_buffer = None
                if title:
                    result.set_heading(title)
            result.flush()
            heading = tag in _HEADINGS
            if heading:
                heading_buffer = []
            pending.append((child, style, True, heading))
        pending.extend((node, style, False, False) for node in reversed(children))
    result.flush()
    result.finish_heading()
    return result


SEARCHABLE_PROFILE_SEPARATOR = "\x1e"


@dataclass(frozen=True, slots=True)
class HTMLSourceViews:
    blocks: list[SourceBlock]
    searchable_text: str
    visibility_map: list[tuple[bool, str]]
    searchable_profiles: tuple[str, ...] = ()


def _parse_html_views(text: str) -> HTMLSourceViews:
    """Index the canonical desktop view; keep every distinct viewport's text for erasure."""
    builder = _HTMLTreeBuilder()
    builder.feed(text.replace("\r\n", "\n").replace("\r", "\n"))
    builder.close()
    cascade = _Cascade(_collect_stylesheets(builder), builder.quirks_mode)
    states: dict[tuple[bool, ...], _CascadeState] = {}
    for profile in _media_profiles(cascade.media_queries()):
        key = cascade.key(profile)
        if key not in states:
            states[key] = cascade.state(key)
    profiles: list[str] = []
    chosen: tuple[list[tuple[str | None, str]], list[tuple[bool, str]]] | None = None
    canonical: tuple[list[tuple[str | None, str]], list[tuple[bool, str]]] | None = None
    for state in states.values():
        visible = _render_html_text(builder, state, main_content=False)
        profile_text = "\n".join(visible.order)
        if profile_text and profile_text not in profiles:
            profiles.append(profile_text)
        if chosen is not None:
            continue
        indexed = _render_html_text(builder, state, main_content=True)
        use_main = indexed.has_body_text or (indexed.pending_heading or indexed.heading is not None)
        rows = indexed.blocks if use_main else visible.blocks
        view = (rows, indexed.visibility_map if use_main else visible.visibility_map)
        canonical = canonical or view
        if rows:
            chosen = view
    rows, visibility_map = chosen or canonical or ([], [])
    return HTMLSourceViews(
        _html_blocks(rows), SEARCHABLE_PROFILE_SEPARATOR.join(profiles), visibility_map, tuple(profiles)
    )


def _html_blocks(rows: Sequence[tuple[str | None, str]]) -> list[SourceBlock]:
    counts: dict[str, int] = {}
    blocks: list[SourceBlock] = []
    for heading, body in rows:
        section = _slug(heading or "document")
        counts[section] = counts.get(section, 0) + 1
        blocks.append(SourceBlock(
            anchor=f"section-{section}-block-{counts[section]}",
            text=body, extraction_method="digital", heading=heading, confidence=1.0,
        ))
    return blocks


def extract_html_views(raw_bytes: bytes) -> HTMLSourceViews:
    return _parse_html_views(_decode_text(raw_bytes))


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


def extract_html_visibility_map(raw_bytes: bytes) -> list[tuple[bool, str]]:
    """Return ordered text entries from the visible document and legacy inert regions."""
    return extract_html_views(raw_bytes).visibility_map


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
    searchable_text = None
    if format_ == "pdf":
        blocks, metadata = _pdf_blocks(data, ocr_backend)
        media_type = "application/pdf"
    elif format_ == "image":
        blocks, metadata = _image_blocks(data, ocr_backend)
        media_type = declared_type or "image/*"
    else:
        text = _decode_text(data)
        if format_ == "html":
            views = _parse_html_views(text)
            blocks = views.blocks
            searchable_text = views.searchable_text
        else:
            blocks = _text_blocks(text, markdown=format_ == "markdown")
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
        format_, media_type, _markdown(blocks), tuple(blocks), status, metadata, searchable_text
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
            return extract_html_views(data).searchable_text
        except Exception:
            if raise_on_error:
                raise
            return ""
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
