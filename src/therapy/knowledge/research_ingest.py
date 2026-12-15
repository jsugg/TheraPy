"""Bounded, fully local extraction and OCR for owner-curated research sources."""

from __future__ import annotations

import io
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

from pyld import ContextResolver, RemoteDocument, jsonld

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
    unreadable_metadata_text: str = ""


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


# Versions the cached erasure text (`research_original_text`). Raising it re-reads originals
# for privacy rules and never rebuilds paragraphs.
ERASURE_TEXT_VERSION = 21
# Versions the generated HTML paragraphs (`research_documents.blocks_extractor_version`).
HTML_BLOCK_PRODUCER_VERSION = 13
_NON_HTML_MIN_ORIGINAL_TEXT_VERSION = 5


def min_trusted_original_text_version(
    *, fmt: str = "", filename: str = "", media_type: str = ""
) -> int:
    """Return the minimum cached erasure-text version trusted for this format.

    Only HTML erasure text changed after v5, so an HTML bump never invalidates
    complete offline OCR caches for plain text, Markdown, PDF or images.
    """
    f = fmt.casefold()
    name = filename.casefold()
    mtype = media_type.casefold()
    if f == "html" or name.endswith((".html", ".htm")) or mtype == "text/html":
        return ERASURE_TEXT_VERSION
    return _NON_HTML_MIN_ORIGINAL_TEXT_VERSION

_GENERATED_MARKUP_RE = re.compile(
    r"<!--\s*anchor:[^>]*-->|\[OCR REVIEW REQUIRED\]|^##\s+Page\s+\d+\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def strip_generated_markdown_markup(text: str) -> str:
    """Remove generated anchor comments, page headings, and OCR-review badges."""
    return _GENERATED_MARKUP_RE.sub(" ", text)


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


_CSS_ESCAPE_RE = re.compile(r"\\(?:([0-9a-fA-F]{1,6})[ \t\r\n\f]?|([^\r\n\f]))")


def _css_unescape(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        if match[1] is None:
            return match[2]
        code = int(match[1], 16)
        return chr(code) if 0 < code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF else "\ufffd"

    return _CSS_ESCAPE_RE.sub(replace, text)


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
_LEGACY_INERT = frozenset({"template", "noscript"})
_LEGACY_SKIPPED = frozenset({"script", "style", "svg", "iframe", "canvas", "noframes", "noembed"})
# Paragraphs skip these subtrees in place: a page without author styles shows none of their text.
_UNREAD_HTML = frozenset(
    {"script", "style", "template", "noscript", "svg", "math", "iframe", "canvas", "noframes", "noembed", "datalist"}
)
# Page chrome stays out of paragraphs unless the page has no other text.
_CHROME_HTML = frozenset({"nav", "header", "footer", "form"})
# Text inside one of these never runs together with the text around it.
_TEXT_UNIT_TAGS: frozenset[str] = frozenset(
    {
        "html", "head", "title", "body", "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "div", "ul", "ol", "li", "dl", "dt", "dd", "menu", "dir", "blockquote",
        "section", "article", "main", "aside", "header", "footer", "nav", "search",
        "hgroup", "address", "center", "details", "summary", "dialog", "figure",
        "figcaption", "form", "fieldset", "legend", "table", "caption", "colgroup",
        "col", "thead", "tbody", "tfoot", "tr", "td", "th", "select", "datalist",
        "optgroup", "option", "textarea", "pre", "listing", "xmp", "plaintext",
        "br", "hr", "template", "noscript", "svg", "math", "iframe", "canvas",
        "noframes", "noembed", "object", "video", "audio", "frameset",
    }
)
_READABLE_ATTRIBUTES = (
    "alt", "title", "placeholder", "value", "label", "aria-label",
    "aria-description", "aria-valuetext", "aria-placeholder", "aria-roledescription",
    "aria-braillelabel", "aria-brailleroledescription", "abbr",
)
_META_TEXT_NAMES = frozenset({"description", "keywords"})
# Social properties whose content is a link, not prose.
_META_LINK_NAMES = frozenset({
    "og:url", "og:image", "og:audio", "og:video", "og:see_also", "og:logo",
    "twitter:url", "twitter:image", "twitter:player",
})
_META_LINK_PARTS = frozenset({"url", "secure_url", "src", "stream"})
# Social properties whose one-token content is a code, not prose: `og:locale` is `en_US`.
_META_TOKEN_PARTS = frozenset({"type", "locale", "determiner", "card", "width", "height"})
_LOCAL_BASE = "https://therapy.invalid/local/"
_UNMAPPED_VOCAB = "https://therapy.invalid/unmapped/"
_SCHEMA_CONTEXT_URL = re.compile(
    r"https?://(?:www\.)?schema\.org(?:/|/[^?#]*\.jsonld)?(?:\?[^#]*)?", re.IGNORECASE
)
_SCHEMA_CONTEXT: dict[str, object] = {
    "@vocab": "http://schema.org/",
    "type": "@type",
    "id": "@id",
    "schema": "http://schema.org/",
    "HTML": {"@id": "rdf:HTML"},
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dct": "http://purl.org/dc/terms/",
    "dcam": "http://purl.org/dc/dcam/",
    "dcat": "http://www.w3.org/ns/dcat#",
    "dctype": "http://purl.org/dc/dcmitype/",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "og": "http://ogp.me/ns#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "vcard": "http://www.w3.org/2006/vcard/ns#",
    "bibo": "http://purl.org/ontology/bibo/",
    "csvw": "http://www.w3.org/ns/csvw#",
    "doap": "http://usefulinc.com/ns/doap#",
    "eli": "http://data.europa.eu/eli/ontology#",
    "hydra": "http://www.w3.org/ns/hydra/core#",
    "mo": "http://purl.org/ontology/mo/",
    "odrl": "http://www.w3.org/ns/odrl/2/",
    "org": "http://www.w3.org/ns/org#",
    "prof": "http://www.w3.org/ns/dx/prof/",
    "prov": "http://www.w3.org/ns/prov#",
    "qb": "http://purl.org/linked-data/cube#",
    "sh": "http://www.w3.org/ns/shacl#",
    "sosa": "http://www.w3.org/ns/sosa/",
    "ssn": "http://www.w3.org/ns/ssn/",
    "time": "http://www.w3.org/2006/time#",
    "vann": "http://purl.org/vocab/vann/",
    "void": "http://rdfs.org/ns/void#",
    "wgs": "http://www.w3.org/2003/01/geo/wgs84_pos#",
    "xml": "http://www.w3.org/XML/1998/namespace",
    **{
        term: {"@id": f"schema:{term}"}
        for term in (
            "image", "url", "sameAs", "logo", "photo", "screenshot", "target", "email",
            "mainEntityOfPage", "isPartOf", "hasPart", "license", "codeRepository",
            "additionalType", "hasMap", "acquireLicensePage", "archivedAt", "publishingPrinciples",
            "relatedLink", "significantLink", "termsOfService", "usageInfo", "name", "alternateName",
            "headline", "alternativeHeadline", "description", "disambiguatingDescription", "text",
            "articleBody", "abstract", "caption", "keywords", "comment", "reviewBody", "about",
            "citation", "inLanguage", "encodingFormat", "fileFormat", "additionalProperty",
        )
    },
}
_JSON_LD_MAX_DEPTH = 96
_JSON_LD_MAX_VALUES = 32_768
UNREADABLE_METADATA_BOUNDARY_ERROR = (
    "Source contains unreadable metadata that cannot be verified against an active never_store boundary"
)
_JSON_LD_VALUE_KEYS = frozenset({"@list", "@set", "@none"})
_JSON_LD_NODE_KEYS = frozenset({"@graph", "@included", "@nest", "@reverse"})
# A property IRI or compact IRI names the same property as its last segment.
_JSON_LD_PREFIX_RE = re.compile(r"^.*[/#:]")
_JSON_LD_LINK_KEYS = frozenset({
    "@vocab", "@base", "id", "sameas", "image", "logo", "photo", "screenshot", "target",
    "email", "mainentityofpage", "ispartof", "license", "coderepository", "additionaltype",
    "hasmap", "acquirelicensepage", "archivedat", "publishingprinciples", "relatedlink",
    "significantlink", "termsofservice", "usageinfo",
})
_JSON_LD_TEXT_KEYS = frozenset({
    "name", "alternatename", "headline", "alternativeheadline", "description", "disambiguatingdescription",
    "text", "articlebody", "abstract", "caption", "keywords", "comment", "reviewbody", "about",
})
# One token there is a language tag or a media type, not text.
_JSON_LD_TOKEN_KEYS = frozenset({"inlanguage", "encodingformat", "fileformat"})
# Text or a reference: one token there is a link when it is a URI or a path.
_JSON_LD_REFERENCE_KEYS = frozenset({"citation"})
_URI_RE = re.compile(r"([a-z][a-z0-9+.-]*):(.+)")
# Any `scheme://` token is a URI. Without `//`, only these schemes are, so `Cobalt:1` stays text.
_URI_SCHEMES = frozenset({
    "http", "https", "mailto", "tel", "urn", "data", "javascript", "ftp", "ftps",
    "file", "sms", "geo", "blob", "ws", "wss", "doi",
})
_RELATIVE_URI_PREFIXES = ("/", "./", "../", "?", "#")
_NON_TEXT_INPUT_TYPES = frozenset({"hidden", "checkbox", "radio", "file", "range", "color"})
_CSS_CONTENT_PROPERTY_RE = re.compile(r"content\s*:", re.IGNORECASE)
_CSS_LINE_CONTINUATION_RE = re.compile(r"\\(?:\r\n|[\n\r\f])")


def _empty_children() -> list[_HTMLElement | str]:
    return []


@dataclass(eq=False, slots=True)
class _HTMLElement:
    tag: str
    attrs: dict[str, str]
    parent: _HTMLElement | None = None
    children: list[_HTMLElement | str] = field(default_factory=_empty_children)


def _element_text(node: _HTMLElement) -> str:
    return "".join(child for child in node.children if isinstance(child, str))


class _HTMLTreeBuilder(HTMLParser):
    """Build the document tree that both the paragraphs and the erasure text read."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _HTMLElement("html", {})
        self.head = self._append(self.root, "head", {})
        self.body = self._append(self.root, "body", {})
        self._stack = [self.root, self.head]
        self._in_body = False
        self._head_closed = False
        self._rcdata: _HTMLElement | None = None
        self._in_rcdata_fallback = False

    @staticmethod
    def _append(parent: _HTMLElement, tag: str, attrs: dict[str, str]) -> _HTMLElement:
        node = _HTMLElement(tag, attrs, parent)
        parent.children.append(node)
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
                node = _HTMLElement(tag, attrs, parent)
                parent.children.insert(parent.children.index(candidate), node)
                return node
        return self._append(self._stack[-1], tag, attrs)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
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
            node.children[:] = [unescape(_element_text(node))]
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


def _css_string_end(css: str, start: int) -> tuple[int, int]:
    """Return where the quoted CSS string at `start` ends and where its body ends."""
    quote = css[start]
    index = start + 1
    while index < len(css):
        char = css[index]
        if char == "\\":
            index += 2
            continue
        if char == quote:
            return index + 1, index
        if char == "\n":
            return index, index
        index += 1
    return len(css), len(css)


def _css_content_strings(css: str) -> list[str]:
    """Return the quoted strings of every `content:` declaration, CSS escapes decoded."""
    text = _strip_css_comments(css)
    found: list[str] = []
    index = 0
    declaration = True
    while index < len(text):
        char = text[index]
        if char in "\"'":
            index = _css_string_end(text, index)[0]
            declaration = False
            continue
        if char in "{};":
            declaration = True
            index += 1
            continue
        if char.isspace():
            index += 1
            continue
        match = _CSS_CONTENT_PROPERTY_RE.match(text, index) if declaration else None
        declaration = False
        if match is None:
            index += 1
            continue
        index = match.end()
        while index < len(text) and text[index] not in ";{}":
            if text[index] not in "\"'":
                index += 1
                continue
            end, body_end = _css_string_end(text, index)
            if not text[max(0, index - 64):index].rstrip().casefold().endswith("url("):
                found.append(_css_unescape(_CSS_LINE_CONTINUATION_RE.sub("", text[index + 1:body_end])))
            index = end
    return found


def _json_ld_offline_loader(url: str, _options: dict[str, object]) -> RemoteDocument:
    if not _SCHEMA_CONTEXT_URL.fullmatch(url):
        raise ValueError(f"Unknown remote JSON-LD context: {url}")
    return {"contextUrl": None, "documentUrl": url, "document": {"@context": deepcopy(_SCHEMA_CONTEXT)}}


def _json_ld_expand_offline(data: object) -> list[object]:
    return jsonld.expand(data, options={
        "documentLoader": _json_ld_offline_loader,
        "contextResolver": ContextResolver({}, _json_ld_offline_loader),
        "expandContext": {"@vocab": _UNMAPPED_VOCAB},
        "base": _LOCAL_BASE,
    })


def _json_ld_json_literal_terms(context: object) -> frozenset[str]:
    terms: set[str] = set()
    for entry in _json_ld_context_entries([context]):
        if not isinstance(entry, dict):
            continue
        for term, definition in cast(dict[str, object], entry).items():
            if isinstance(definition, dict) and cast(dict[str, object], definition).get("@type") == "@json":
                terms.add(term)
    return frozenset(terms)


def _json_ld_context_slots(data: object) -> list[dict[str, object]] | None:
    """Find context declarations and bound the tree before handing it to PyLD."""
    contexts: list[dict[str, object]] = []
    pending: list[tuple[object, int, bool, frozenset[str]]] = [(data, 0, False, frozenset())]
    remaining = _JSON_LD_MAX_VALUES
    while pending:
        item, depth, literal, json_terms = pending.pop()
        remaining -= 1
        if remaining < 0 or depth > _JSON_LD_MAX_DEPTH:
            return None
        if isinstance(item, dict):
            mapping = cast(dict[str, object], item)
            active_json_terms = json_terms
            if not literal and "@context" in mapping:
                contexts.append(mapping)
                declared = _json_ld_json_literal_terms(mapping["@context"])
                if declared:
                    active_json_terms = active_json_terms | declared
            pending.extend(
                (value, depth + 1, literal or key == "@value" or key in active_json_terms, active_json_terms)
                for key, value in mapping.items()
            )
        elif isinstance(item, list):
            pending.extend((value, depth + 1, literal, json_terms) for value in cast(list[object], item))
    return contexts


def _json_ld_context_entries(context: list[object]) -> list[object]:
    entries: list[object] = []
    pending = list(reversed(context))
    while pending:
        entry = pending.pop()
        if isinstance(entry, list):
            pending.extend(reversed(cast(list[object], entry)))
        elif entry is None:
            entries.extend((None, {"@vocab": _UNMAPPED_VOCAB}))
        elif isinstance(entry, dict):
            entries.append(cast(dict[str, object], entry))
        elif isinstance(entry, str):
            entries.append(entry)
    return entries


def _json_ld_local_contexts(contexts: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        cast(dict[str, object], entry)
        for slot in contexts
        for entry in _json_ld_context_entries([slot.get("@context")])
        if isinstance(entry, dict)
    ]


def _json_ld_repair_containers(contexts: list[dict[str, object]]) -> bool:
    """Keep usable term definitions when a container contains non-string entries."""
    repaired = False
    for context in contexts:
        for definition in context.values():
            if not isinstance(definition, dict):
                continue
            term = cast(dict[str, object], definition)
            container = term.get("@container")
            if isinstance(container, list):
                values = cast(list[object], container)
                valid = [value for value in values if isinstance(value, str)]
                if len(valid) == len(values):
                    continue
                if valid:
                    term["@container"] = valid
                else:
                    del term["@container"]
            elif isinstance(container, dict):
                del term["@container"]
            else:
                continue
            repaired = True
    return repaired


def _json_ld_term_dependencies(context: dict[str, object], term: str) -> set[str]:
    definition = context[term]
    iris: list[object]
    if isinstance(definition, dict):
        mapping = cast(dict[str, object], definition)
        iris = [mapping.get("@type"), mapping.get("@reverse")]
        if "@reverse" not in mapping:
            iri = mapping.get("@id", term)
            if iri != term:
                iris.append(iri)
            if iri is not None:
                prefix, colon, suffix = term.partition(":")
                if colon and prefix != "_" and (iri == term or not suffix.startswith("//")):
                    iris.append(prefix)
    elif definition != term:
        iris = [definition]
    else:
        prefix, colon, _ = term.partition(":")
        iris = [prefix] if colon and prefix != "_" else []

    dependencies: set[str] = set()
    for iri in iris:
        if not isinstance(iri, str) or iri.startswith("@"):
            continue
        if iri in context:
            dependencies.add(iri)
        prefix, colon, suffix = iri.partition(":")
        if (
            colon and prefix not in ("_", "") and not prefix.startswith("@")
            and not suffix.startswith("//") and prefix in context
        ):
            dependencies.add(prefix)
    return dependencies


def _json_ld_repair_cycles(contexts: list[dict[str, object]]) -> bool:
    """Drop cyclic components while keeping terms that only depend on them."""
    repaired = False
    for context in contexts:
        edges = {
            term: _json_ld_term_dependencies(context, term)
            for term in context if not term.startswith("@")
        }
        reverse: dict[str, list[str]] = {term: [] for term in edges}
        for term, dependencies in edges.items():
            for dependency in dependencies:
                reverse[dependency].append(term)

        # Compute finishing order, then use reversed edges to find strongly connected components.
        seen: set[str] = set()
        finished: list[str] = []
        for term in edges:
            pending: list[tuple[str, bool]] = [(term, False)]
            while pending:
                current, visited = pending.pop()
                if visited:
                    finished.append(current)
                elif current not in seen:
                    seen.add(current)
                    pending.append((current, True))
                    pending.extend((dependency, False) for dependency in edges[current])
        seen.clear()
        for term in reversed(finished):
            component: list[str] = []
            reachable = [term]
            while reachable:
                current = reachable.pop()
                if current not in seen:
                    seen.add(current)
                    component.append(current)
                    reachable.extend(reverse[current])
            if len(component) > 1 or (component and term in edges[term]):
                for member in component:
                    del context[member]
                repaired = True
    return repaired


def _json_ld_text(data: object) -> list[str]:
    found: list[str] = []
    pending: list[tuple[str, object, bool]] = [("", data, False)]
    while pending:
        prop, item, literal = pending.pop()
        if isinstance(item, str):
            if not _json_ld_link(prop, item):
                found.append(item)
        elif isinstance(item, list):
            pending.extend((prop, value, literal) for value in reversed(cast(list[object], item)))
        elif isinstance(item, dict):
            node = cast(dict[str, object], item)
            if literal:
                pending.extend(
                    (_JSON_LD_PREFIX_RE.sub("", key.casefold()), value, True)
                    for key, value in reversed(node.items())
                )
                continue
            if "@value" in node:
                pending.append((prop, node["@value"], True))
                continue
            iri = node.get("@id")
            if prop and len(node) == 1 and isinstance(iri, str):
                value = iri.removeprefix(_LOCAL_BASE)
                if any(character.isspace() for character in value):
                    found.append(value)
                continue
            for name, value in reversed(node.items()):
                if name in _JSON_LD_VALUE_KEYS:
                    pending.append((prop, value, False))
                elif name in _JSON_LD_NODE_KEYS:
                    pending.append(("", value, False))
                elif not name.startswith("@"):
                    pending.append((_JSON_LD_PREFIX_RE.sub("", name.casefold()), value, False))
    return found


def _parse_json_ld(source: str) -> object:
    try:
        return json.loads(source)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(source, strict=False)
    except json.JSONDecodeError:
        pass

    source = source.removeprefix("\ufeff")
    repaired: list[str] = []
    comma: int | None = None
    significant = ""
    index = 0
    while index < len(source):
        char = source[index]
        if char == '"':
            start = index
            index += 1
            while index < len(source):
                if source[index] == "\\":
                    index += 2
                elif source[index] == '"':
                    index += 1
                    break
                else:
                    index += 1
            repaired.append(source[start:index])
            significant, comma = '"', None
            continue
        if source.startswith("//", index):
            end = source.find("\n", index + 2)
            index = len(source) if end < 0 else end + 1
            repaired.append(" ")
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            if end < 0:
                raise ValueError("Unclosed JSON-LD comment")
            repaired.append(" ")
            index = end + 2
            continue
        if char not in " \t\r\n":
            if comma is not None and char in "]}":
                repaired[comma] = ""
            comma = len(repaired) if char == "," and significant not in ("", "[", "{", ":", ",") else None
            significant = char
        repaired.append(char)
        index += 1
    return json.loads("".join(repaired), strict=False)


_JSON_UNICODE_ESCAPE_RE = re.compile(
    r"(?:\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4})"
)


def _decode_json_unicode_escapes(source: str) -> str:
    def decode(match: re.Match[str]) -> str:
        token = match.group(0)
        try:
            decoded = cast(str, json.loads('"' + token + '"'))
        except ValueError:
            return token
        return decoded

    return _JSON_UNICODE_ESCAPE_RE.sub(decode, source)


def _unreadable_json_ld_units(source: str, parsed: object | None = None) -> list[str]:
    if isinstance(parsed, (dict, list)):
        units: list[str] = []
        seen: set[str] = set()
        pending: list[object] = [parsed]
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                if item == _UNMAPPED_VOCAB:
                    continue
                text = _normalize(item)
                if text and text not in seen:
                    seen.add(text)
                    units.append(text)
            elif isinstance(item, dict):
                for key, value in reversed(cast(dict[str, object], item).items()):
                    if key == "@vocab" and value == _UNMAPPED_VOCAB:
                        continue
                    pending.append(value)
                    key_text = _normalize(key)
                    if key_text and key_text not in seen:
                        seen.add(key_text)
                        units.append(key_text)
            elif isinstance(item, list):
                pending.extend(reversed(cast(list[object], item)))
        if units:
            return units
    raw_norm = _normalize(source)
    if not raw_norm:
        return []
    if "\\u" in source or "\\U" in source:
        decoded_norm = _normalize(_decode_json_unicode_escapes(source))
        if decoded_norm and decoded_norm != raw_norm:
            return [raw_norm, decoded_norm]
    return [raw_norm]


def _json_ld_error_code(error: jsonld.JsonLdError) -> str:
    cause: object = error
    code = error.code or ""
    while True:
        inner = getattr(cause, "cause", None)
        if not isinstance(inner, jsonld.JsonLdError):
            inner = getattr(cause, "__cause__", None)
        if not isinstance(inner, jsonld.JsonLdError):
            return code
        cause = inner
        if inner.code:
            code = inner.code


def _json_ld_extract(source: str) -> tuple[list[str], list[str]]:
    """Extract confirmed prose or return unreadable units for separate matching."""
    if not source.strip():
        return [], []
    parsed: object | None = None
    try:
        document = _parse_json_ld(source)
        parsed = document
        if not isinstance(document, (dict, list)):
            return _json_ld_text(document), []
        container: dict[str, object] | list[object] = cast(dict[str, object] | list[object], document)
        contexts = _json_ld_context_slots(container)
        if contexts is None:
            return [], _unreadable_json_ld_units(source, container)
        for slot in contexts:
            local = slot["@context"]
            if local is None or isinstance(local, list):
                slot["@context"] = _json_ld_context_entries([local])
            elif not isinstance(local, (dict, str)):
                del slot["@context"]

        repairs = {
            "invalid container mapping": _json_ld_repair_containers,
            "cyclic IRI mapping": _json_ld_repair_cycles,
        }
        while True:
            try:
                return _json_ld_text(_json_ld_expand_offline(container)), []
            except jsonld.JsonLdError as error:
                repair = repairs.pop(_json_ld_error_code(error), None)
                if repair is None or not repair(_json_ld_local_contexts(contexts)):
                    return [], _unreadable_json_ld_units(source, container)
    except (ValueError, TypeError, LookupError, RecursionError):
        return [], _unreadable_json_ld_units(source, parsed)


def _is_uri(token: str, *, relative: bool) -> bool:
    """Whether one token with no whitespace is a URI."""
    text = token.casefold()
    uri = _URI_RE.fullmatch(text)
    if uri is not None and (uri[2].startswith("//") or uri[1] in _URI_SCHEMES):
        return True
    return text.startswith("//") or (relative and text.startswith(_RELATIVE_URI_PREFIXES))


def _json_ld_link(key: str, value: str) -> bool:
    """Whether a JSON-LD string is one link: by its key, or by its form unless the key holds prose.

    A link never holds whitespace, even at its ends, so a sentence is prose even when it begins
    with a URL.
    """
    if not value or any(character.isspace() for character in value):
        return False
    if key in _JSON_LD_LINK_KEYS or key in _JSON_LD_TOKEN_KEYS:
        return True
    if key.endswith("url") or key.startswith("url"):
        return True
    if key in _JSON_LD_REFERENCE_KEYS and "/" in value:
        return True
    return _is_uri(value, relative=key not in _JSON_LD_TEXT_KEYS)


def _social_meta_link(name: str) -> bool:
    """Whether a social property holds a link; `twitter:image0` is a gallery's `twitter:image`."""
    parts = [part.rstrip("0123456789") for part in name.split(":")]
    return ":".join(parts) in _META_LINK_NAMES or not _META_LINK_PARTS.isdisjoint(parts[1:])


def _meta_text(name: str, content: str) -> bool:
    """Whether `<meta>` content is text under this name, by the whole-value rule JSON-LD follows."""
    app_link = name.startswith("al:")
    social = app_link or name.startswith(("og:", "twitter:"))
    if not social and name not in _META_TEXT_NAMES:
        return False
    if any(character.isspace() for character in content):
        return True
    if social and (
        _social_meta_link(name)
        or not _META_TOKEN_PARTS.isdisjoint(name.split(":")[1:])
        or name.startswith("twitter:app:id:")
        or (app_link and name.endswith((":app_store_id", ":app_id", ":package", ":class")))
    ):
        return False
    return not _is_uri(content, relative=False)


def _microdata_meta_text(itemprop: str, content: str) -> bool:
    for name in itemprop.casefold().split():
        if name.startswith(("http://schema.org/", "https://schema.org/")):
            name = name.split("/", 3)[-1]
        if _JSON_LD_PREFIX_RE.search(name) is None and not _json_ld_link(name, content):
            return True
    return False


def _attribute_text(node: _HTMLElement) -> list[str]:
    attrs = node.attrs
    found = [attrs[name] for name in _READABLE_ATTRIBUTES if attrs.get(name)]
    if node.tag == "meta":
        content = attrs.get("content", "")
        names = {attrs.get(key, "").strip().casefold() for key in ("name", "property")}
        if any(_meta_text(name, content) for name in names) or _microdata_meta_text(attrs.get("itemprop", ""), content):
            found.append(content)
    if attrs.get("style"):
        found.extend(_css_content_strings(attrs["style"]))
    return found


def _source_text_units(root: _HTMLElement) -> tuple[list[str], list[str]]:
    """Every text node, readable attribute, CSS content string and JSON-LD string, one unit each.

    Inline markup keeps its text together; script code, style rules and comments add nothing.
    """
    units: list[str] = []
    unreadable_blocks: list[str] = []
    buffer: list[str] = []

    def add(value: str) -> None:
        text = _normalize(value)
        if text:
            units.append(text)

    def flush() -> None:
        add("".join(buffer))
        buffer.clear()

    pending: list[_HTMLElement | str | None] = [root]
    while pending:
        node = pending.pop()
        if node is None:
            flush()
            continue
        if isinstance(node, str):
            buffer.append(node)
            continue
        for value in _attribute_text(node):
            add(value)
        if node.tag == "style":
            for value in _css_content_strings(_element_text(node)):
                add(value)
            continue
        if node.tag == "script":
            kind = node.attrs.get("type", "").split(";", 1)[0].strip().casefold()
            if kind == "application/ld+json":
                values, unreadable = _json_ld_extract(_element_text(node))
                for block in unreadable:
                    if block:
                        unreadable_blocks.append(block)
                for value in values:
                    add(value)
            continue
        if node.tag in _TEXT_UNIT_TAGS:
            flush()
            pending.append(None)
        pending.extend(reversed(node.children))
    flush()
    return units, unreadable_blocks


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


def _is_hidden(node: _HTMLElement) -> bool:
    value = node.attrs.get("hidden")
    return value is not None and value.strip().casefold() != "until-found"


def _control_text(node: _HTMLElement) -> str | None:
    if node.tag == "textarea":
        return _element_text(node).removeprefix("\n") or node.attrs.get("placeholder", "")
    if node.tag == "img":
        return node.attrs.get("alt", "")
    if node.tag == "input":
        kind = node.attrs.get("type", "text").lower()
        if kind == "image":
            return node.attrs.get("alt", "")
        if kind in _NON_TEXT_INPUT_TYPES:
            return ""
        value = node.attrs.get("value", "")
        if kind == "password":
            return "" if value else node.attrs.get("placeholder", "")
        return value or node.attrs.get("placeholder", "")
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
        elif child.tag not in _LEGACY_SKIPPED:
            if child.tag in _TEXT_UNIT_TAGS:
                flush()
                pending.append(None)
            pending.extend(reversed(child.children))
    flush()
    return blocks


def _reading_view(tree: _HTMLTreeBuilder, *, main_content: bool) -> _HTMLText:
    """Paragraphs from document structure alone; author styles play no part."""
    result = _HTMLText()
    heading_buffer: list[str] | None = None

    def boundary() -> None:
        nonlocal heading_buffer
        if heading_buffer is not None:
            title = _normalize("".join(heading_buffer))
            heading_buffer = None
            if title:
                result.set_heading(title)
        result.flush()

    pending: list[tuple[_HTMLElement | str, bool]] = [(tree.root, False)]
    while pending:
        node, exiting = pending.pop()
        if isinstance(node, str):
            (heading_buffer if heading_buffer is not None else result.buffer).append(node)
            continue
        if exiting:
            boundary()
            continue
        tag = node.tag
        if tag in _UNREAD_HTML or _is_hidden(node):
            if tag in _LEGACY_INERT:
                result.visibility_map.extend(_legacy_hidden_blocks(node))
            continue
        if main_content and tag in _CHROME_HTML:
            boundary()
            continue
        if tag == "title":
            boundary()
            result.emit(_element_text(node), in_head=True)
            continue
        if tag in {"br", "hr"}:
            if heading_buffer is not None:
                heading_buffer.append("\n")
            else:
                result.flush()
            continue
        if (control := _control_text(node)) is not None:
            if control:
                boundary()
                result.emit(control)
            continue
        if tag in _TEXT_UNIT_TAGS:
            boundary()
            if tag in _HEADINGS:
                heading_buffer = []
            pending.append((node, True))
        pending.extend((child, False) for child in reversed(node.children))
    boundary()
    result.finish_heading()
    return result


SEARCHABLE_PROFILE_SEPARATOR = "\x1e"


@dataclass(frozen=True, slots=True)
class HTMLSourceViews:
    blocks: list[SourceBlock]
    searchable_text: str
    visibility_map: list[tuple[bool, str]]
    unreadable_metadata_text: str = ""


def _parse_html_views(text: str) -> HTMLSourceViews:
    """Paragraphs from structure; erasure text from every unit of source text, each matched alone."""
    builder = _HTMLTreeBuilder()
    builder.feed(text.replace("\r\n", "\n").replace("\r", "\n"))
    builder.close()
    full = _reading_view(builder, main_content=False)
    main = _reading_view(builder, main_content=True)
    chosen = main if main.has_body_text or main.pending_heading or main.heading is not None else full
    source_units, unreadable_blocks = _source_text_units(builder.root)
    units = dict.fromkeys([*source_units, *full.order, *main.order])
    return HTMLSourceViews(
        _html_blocks(chosen.blocks), SEARCHABLE_PROFILE_SEPARATOR.join(units), chosen.visibility_map,
        SEARCHABLE_PROFILE_SEPARATOR.join(dict.fromkeys(filter(None, unreadable_blocks))),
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


class _ReleaseBaseHTMLParser(HTMLParser):
    """The paragraph extractor shipped before blocks recorded their producer, kept unchanged."""

    _IGNORED = frozenset({"script", "style", "nav", "header", "footer", "form", "svg"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ignored_depth = 0
        self.current_tag: str | None = None
        self.current_heading: str | None = None
        self.buffer: list[str] = []
        self.blocks: list[tuple[str | None, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag in self._IGNORED:
            self.ignored_depth += 1
            return
        if self.ignored_depth:
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote"}:
            self._flush()
            self.current_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag in self._IGNORED:
            self.ignored_depth = max(0, self.ignored_depth - 1)
            return
        if not self.ignored_depth and tag == self.current_tag:
            self._flush()
            self.current_tag = None

    def handle_data(self, data: str) -> None:
        if not self.ignored_depth and self.current_tag is not None:
            self.buffer.append(data)

    def _flush(self) -> None:
        text = _normalize(" ".join(self.buffer))
        self.buffer.clear()
        if not text:
            return
        if self.current_tag and self.current_tag.startswith("h"):
            self.current_heading = text
        else:
            self.blocks.append((self.current_heading, text))

    def close(self) -> None:
        self._flush()
        super().close()


def extract_release_base_html_blocks(raw_bytes: bytes) -> list[SourceBlock]:
    """Rebuild the paragraphs the release-base extractor stored for these bytes."""
    parser = _ReleaseBaseHTMLParser()
    parser.feed(_decode_text(raw_bytes))
    parser.close()
    return _html_blocks(parser.blocks)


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
    unreadable_metadata_text = ""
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
            unreadable_metadata_text = views.unreadable_metadata_text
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
        format_, media_type, _markdown(blocks), tuple(blocks), status, metadata, searchable_text, unreadable_metadata_text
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
    searchable, _ = extract_source_erasure_profile(
        data, filename, declared_type, ocr_backend=ocr_backend, raise_on_error=raise_on_error,
    )
    return searchable


def extract_source_erasure_profile(
    data: bytes,
    filename: str,
    declared_type: str | None = None,
    *,
    ocr_backend: OCRBackend | None = None,
    raise_on_error: bool = False,
) -> tuple[str, str]:
    """Return confirmed searchable text and unreadable HTML metadata."""
    suffix = Path(filename).suffix.casefold()
    if suffix not in SUPPORTED_EXTENSIONS:
        return "", ""
    if SUPPORTED_EXTENSIONS[suffix] == "html":
        # All source text, hidden or not, as separately matched units.
        try:
            validate_input(data, filename, declared_type)
            views = extract_html_views(data)
            return views.searchable_text, views.unreadable_metadata_text
        except Exception:
            if raise_on_error:
                raise
            return "", ""
    try:
        extracted = extract_source(
            data, filename, declared_type, ocr_backend=ocr_backend
        )
    except Exception:
        if raise_on_error:
            raise
        return "", ""
    parts: list[str] = []
    for block in extracted.blocks:
        if block.heading:
            parts.append(block.heading)
        if block.text:
            parts.append(block.text)
    return "\n".join(parts), ""


__all__ = [
    "ExtractedSource",
    "MAX_SOURCE_BYTES",
    "OCRBackend",
    "OCRBlock",
    "ERASURE_TEXT_VERSION",
    "HTML_BLOCK_PRODUCER_VERSION",
    "SourceBlock",
    "SUPPORTED_EXTENSIONS",
    "TesseractOCR",
    "extract_searchable_source_text",
    "extract_source_erasure_profile",
    "extract_source",
    "min_trusted_original_text_version",
    "strip_generated_markdown_markup",
    "validate_input",
]
