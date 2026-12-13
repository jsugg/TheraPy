"""Bounded, fully local extraction and OCR for owner-curated research sources."""

from __future__ import annotations

import html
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
        "address", "article", "aside", "blockquote", "details", "dialog",
        "div", "dl", "fieldset", "figcaption", "figure", "footer", "form",
        "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr",
        "main", "menu", "nav", "ol", "p", "pre", "search", "section",
        "table", "ul",
    }
)
_IMPLICIT_CLOSE_ON_START: dict[str, frozenset[str]] = {
    "p": _HTML_P_CLOSING_TAGS,
    "li": frozenset({"li"}),
    "dt": frozenset({"dt", "dd"}),
    "dd": frozenset({"dt", "dd"}),
    "option": frozenset({"option", "optgroup"}),
    "optgroup": frozenset({"optgroup"}),
    "tr": frozenset({"tr"}),
    "td": frozenset({"td", "th", "tr"}),
    "th": frozenset({"td", "th", "tr"}),
    "thead": frozenset({"thead", "tbody", "tfoot"}),
    "tbody": frozenset({"thead", "tbody", "tfoot"}),
    "tfoot": frozenset({"thead", "tbody", "tfoot"}),
}
_IMPLICIT_CLOSE_ON_END: dict[str, frozenset[str]] = {
    "p": frozenset(
        {
            "address", "article", "aside", "blockquote", "body", "dd", "details",
            "dialog", "div", "dt", "fieldset", "figcaption", "figure", "footer",
            "form", "header", "hgroup", "html", "li", "main", "menu", "nav",
            "search", "section", "td", "th",
        }
    ),
    "li": frozenset({"ul", "ol", "menu"}),
    "dt": frozenset({"dl"}),
    "dd": frozenset({"dl"}),
    "option": frozenset({"select", "datalist", "optgroup"}),
    "optgroup": frozenset({"select"}),
    "tr": frozenset({"table", "thead", "tbody", "tfoot"}),
    "td": frozenset({"tr", "table", "thead", "tbody", "tfoot"}),
    "th": frozenset({"tr", "table", "thead", "tbody", "tfoot"}),
    "thead": frozenset({"table"}),
    "tbody": frozenset({"table"}),
    "tfoot": frozenset({"table"}),
}
_IMPLICIT_SCOPE_TAGS: dict[str, frozenset[str]] = {
    "li": frozenset({"ul", "ol", "menu"}),
    "dt": frozenset({"dl"}),
    "dd": frozenset({"dl"}),
    "tr": frozenset({"table"}),
    "td": frozenset({"table"}),
    "th": frozenset({"table"}),
    "thead": frozenset({"table"}),
    "tbody": frozenset({"table"}),
    "tfoot": frozenset({"table"}),
}
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_IMPORTANT_RE = re.compile(r"\s*!\s*important\s*$")
_HTML_NUMBER_RE = re.compile(
    r"^-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$", re.ASCII
)
_HTML_DATE_RE = re.compile(r"^(\d{4,})-(\d{2})-(\d{2})$", re.ASCII)
_HTML_MONTH_RE = re.compile(r"^(\d{4,})-(\d{2})$", re.ASCII)
_HTML_WEEK_RE = re.compile(r"^(\d{4,})-W(\d{2})$", re.ASCII)
_HTML_TIME_RE = re.compile(
    r"^(\d{2}):(\d{2})(?::(\d{2})(?:\.\d{1,3})?)?$", re.ASCII
)
_HTML_DATETIME_RE = re.compile(
    r"^(\d{4,})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.\d{1,3})?)?$",
    re.ASCII,
)


def _is_style_display_none(raw_style: str) -> bool:
    """Return True when an inline style attribute resolves `display` to `none`."""
    if not raw_style or "display" not in raw_style.casefold():
        return False
    cleaned = _CSS_COMMENT_RE.sub("", raw_style)
    normal_display: str | None = None
    important_display: str | None = None
    for decl in cleaned.split(";"):
        if ":" not in decl:
            continue
        prop, val = decl.split(":", 1)
        if prop.strip().lower() != "display":
            continue
        lowered = val.strip().lower()
        if _CSS_IMPORTANT_RE.search(lowered):
            important_display = _CSS_IMPORTANT_RE.sub("", lowered).strip()
        else:
            normal_display = lowered
    effective = important_display if important_display is not None else normal_display
    return effective == "none"


def _normalize_input_type(raw_type: str) -> str:
    """Resolve an HTML `<input type>` attribute per HTML5 (no whitespace trimming)."""
    cleaned = raw_type.lower()
    return cleaned if cleaned in _KNOWN_INPUT_TYPES else "text"


def _is_valid_calendar_date(year: int, month: int, day: int) -> bool:
    if year < 1 or not (1 <= month <= 12):
        return False
    try:
        date(year, month, day)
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
        year, week = int(m.group(1)), int(m.group(2))
        if year < 1:
            return ""
        try:
            date.fromisocalendar(year, week, 1)
        except ValueError:
            return ""
        return raw_value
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


ORIGINAL_TEXT_EXTRACTOR_VERSION = 9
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
    def __init__(self, *, ignored_tags: frozenset[str] = _IGNORED_HTML) -> None:
        super().__init__(convert_charrefs=True)
        self._ignored_tags = ignored_tags
        # Each frame is (tag, same_tag_depth, inner_scope_depth).
        self._ignore_stack: list[tuple[str, int, int]] = []
        self._head_depth = 0
        self._textarea_placeholder = ""
        self.current_tag: str | None = None
        self.current_heading: str | None = None
        self._heading_emitted = True
        self.buffer: list[str] = []
        self.blocks: list[tuple[str | None, str]] = []
        self.has_body_blocks = False

    def _emit_block(self, heading: str | None, text: str) -> None:
        self.blocks.append((heading, text))
        if self._head_depth == 0 and self.current_tag != "title":
            self.has_body_blocks = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # HTML5 treats <textarea> and <title> as RCDATA so embedded markup like
        # `<span hidden>` stays literal text rather than parsed tags.
        if tag in {"textarea", "title"}:
            self.set_cdata_mode(tag)
        # HTML5 implicitly closes open <p>, <li>, <dt>/<dd>, <option>, <tr>/<td>/<th>
        # when a closing start tag begins at scope depth 0.
        while self._ignore_stack:
            top_tag, depth, scope_depth = self._ignore_stack[-1]
            if (
                depth == 1
                and scope_depth == 0
                and tag in _IMPLICIT_CLOSE_ON_START.get(top_tag, ())
            ):
                self._ignore_stack.pop()
                continue
            break
        if self._ignore_stack:
            top_tag, depth, scope_depth = self._ignore_stack[-1]
            if tag in _IMPLICIT_SCOPE_TAGS.get(top_tag, ()):
                self._ignore_stack[-1] = (top_tag, depth, scope_depth + 1)
            elif tag == top_tag and tag not in _HTML_VOID_TAGS:
                self._ignore_stack[-1] = (top_tag, depth + 1, scope_depth)
            return
        attr_names = {k.lower() for k, _ in attrs if k}
        attr_map = {k.lower(): (v or "") for k, v in attrs if k}
        is_hidden_elem = (
            tag in self._ignored_tags
            or "hidden" in attr_names
            or _is_style_display_none(attr_map.get("style", ""))
            or (tag == "dialog" and "open" not in attr_names)
        )
        if is_hidden_elem:
            # Flush only for block/ignored elements so hidden inline spans
            # (e.g. `Co<span hidden>unused</span>balt`) keep surrounding text joined.
            if tag in _HTML_BLOCK_TAGS or tag in self._ignored_tags:
                self._flush()
            if tag not in _HTML_VOID_TAGS:
                self._ignore_stack.append((tag, 1, 0))
            return
        if tag == "head":
            self._head_depth += 1
        if tag == "input":
            self._flush()
            input_type = _normalize_input_type(attr_map.get("type", "text"))
            if input_type != "hidden":
                sanitized_value = _sanitize_input_value(
                    input_type,
                    attr_map.get("value", ""),
                    multiple="multiple" in attr_names,
                )
                has_value = bool(sanitized_value)
                visible_attrs: list[str] = []
                if input_type not in _NON_VISIBLE_INPUT_TYPES and has_value:
                    visible_attrs.append(sanitized_value)
                # Browsers render placeholder text only when the sanitized value
                # is empty (including empty password, invalid/overflow number,
                # newline-only text, or whitespace-only email/url), and hide it once populated.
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
        if tag == "img":
            alt = _normalize(attr_map.get("alt", ""))
            if alt:
                self._flush()
                self._emit_block(self.current_heading, alt)
                self._heading_emitted = True
            return
        if tag in _HTML_BLOCK_TAGS:
            self._flush()
            self.current_tag = tag
            if tag == "textarea":
                self._textarea_placeholder = _normalize(attr_map.get("placeholder", ""))

    def handle_endtag(self, tag: str) -> None:
        while self._ignore_stack:
            top_tag, depth, scope_depth = self._ignore_stack[-1]
            if tag == top_tag:
                if depth > 1:
                    self._ignore_stack[-1] = (top_tag, depth - 1, scope_depth)
                else:
                    self._ignore_stack.pop()
                return
            if scope_depth > 0 and tag in _IMPLICIT_SCOPE_TAGS.get(top_tag, ()):
                self._ignore_stack[-1] = (top_tag, depth, scope_depth - 1)
                return
            if (
                depth == 1
                and scope_depth == 0
                and tag in _IMPLICIT_CLOSE_ON_END.get(top_tag, ())
            ):
                self._ignore_stack.pop()
                continue
            return
        if tag == "head":
            self._head_depth = max(0, self._head_depth - 1)
        if tag == "textarea":
            raw_body = html.unescape("".join(self.buffer))
            self.buffer.clear()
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
            return
        if tag in _HTML_BLOCK_TAGS:
            self._flush()
            if tag == self.current_tag:
                self.current_tag = None

    def handle_data(self, data: str) -> None:
        if not self._ignore_stack:
            self.buffer.append(data)

    def _flush(self) -> None:
        # Concatenate inline text chunks without injecting spaces so inline
        # tags like `co<b>ba</b>lt` stay whole words (`cobalt`).
        joined = "".join(self.buffer)
        if self.current_tag == "title":
            joined = html.unescape(joined)
        text = _normalize(joined)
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
    parser = _SafeHTMLParser()
    parser.feed(text)
    parser.close()
    if not parser.has_body_blocks:
        # When an HTML document contains visible body text only inside regions
        # normally skipped for main-content indexing (header/footer/nav/form),
        # even if a <head><title> block was present, fall back to all visible
        # HTML regions while still excluding script/style/noscript/template/svg.
        parser = _SafeHTMLParser(ignored_tags=_NON_VISIBLE_HTML)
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
            parser = _SafeHTMLParser(ignored_tags=_NON_VISIBLE_HTML)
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
