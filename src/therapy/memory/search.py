"""Turning what someone typed into a search, and a hit into something renderable.

Matching itself belongs to SQLite's full-text index, which folds diacritics as
it tokenizes — a phone keyboard in PT/ES rarely produces the accent, so
``irmao`` has to find ``irmão``. This module owns the two edges around that.

**Going in: the search box takes prose, not an expression language.** Binding a
parameter stops SQL injection but not the index's own query syntax, which is
parsed from the bound string: a stray quote is a syntax error, a bare ``*`` is a
wildcard, and ``OR`` is an operator rather than a word someone said. Every term
is therefore emitted as a quoted phrase, which neutralises all of it, and the
one operator we do want — prefix matching, so results appear while you type —
is added by us, outside the quotes.

**Coming out: a hit is one line plus the offsets to emphasise in it.** The index
marks matches in place with sentinels; those become ranges, and the sentinels
are stripped. Ranges are measured in **UTF-16 code units**, because the only
consumer indexes with ``String.prototype.slice``. Python counts code points, so
the two disagree from the first emoji onwards, and an offset that is wrong by
one does not raise — it slices mid-character and renders a replacement glyph.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

#: Longer queries cannot match anything a person typed and only cost index time.
MAX_QUERY_CHARS = 128

#: Roughly the 120 characters of context a result line has room for.
SNIPPET_TOKENS = 16

#: Wrapped around each match by the index, then converted to ranges and dropped.
#: Control characters, so no transcript or reply can contain one.
MATCH_OPEN = "\x02"
MATCH_CLOSE = "\x03"
SNIPPET_ELLIPSIS = "…"

_SENTINELS = re.compile(f"([{MATCH_OPEN}{MATCH_CLOSE}])")


@dataclass(frozen=True, slots=True)
class Snippet:
    """A matching line, and where in it to draw attention.

    ``ranges`` are half-open ``[start, end)`` pairs in UTF-16 code units over
    ``text``. They are never markup: the client builds its own elements, so a
    conversation containing ``<img onerror=…>`` stays a conversation containing
    those characters.
    """

    text: str
    ranges: list[list[int]]
    role: str

    def as_dict(self) -> dict[str, object]:
        return {"text": self.text, "ranges": self.ranges, "role": self.role}


def normalize_query(raw: str | None) -> str:
    """Trim and bound an incoming query; empty means "no search"."""
    if not raw:
        return ""
    return raw.strip()[:MAX_QUERY_CHARS]


def match_expression(query: str) -> str:
    """Build an index expression that searches for what was typed, literally.

    Each whitespace-separated term becomes a quoted phrase, with any quote
    inside it doubled, so no character in it can be read as syntax. The trailing
    ``*`` is a prefix operator we add deliberately: search runs on every
    keystroke, so every half-typed word is a query someone is waiting on results
    for, and ``guitarr`` finding nothing on the way to ``guitarra`` reads as
    "we don't have it".

    Terms with no letter or digit — ``%``, ``--``, a lone quote — index nothing
    and are dropped. A query made only of those returns ``""``: no expression,
    therefore no results, rather than a wildcard that matches every
    conversation.
    """
    terms = [term for term in normalize_query(query).split() if _is_searchable(term)]
    return " ".join('"' + term.replace('"', '""') + '" *' for term in terms)


def snippet_from_marked(marked: str, role: str) -> Snippet:
    """Convert the index's in-place marks into text plus UTF-16 ranges.

    Unbalanced sentinels are ignored rather than trusted, so the worst a
    surprise in the corpus can do is cost a highlight — never shift one.
    """
    pieces: list[str] = []
    ranges: list[list[int]] = []
    width = 0
    opened: int | None = None
    for piece in _SENTINELS.split(marked):
        if piece == MATCH_OPEN:
            opened = width
        elif piece == MATCH_CLOSE:
            if opened is not None:
                ranges.append([opened, width])
                opened = None
        else:
            pieces.append(piece)
            width += _utf16_width(piece)
    return Snippet(text="".join(pieces), role=role, ranges=ranges)


def _is_searchable(term: str) -> bool:
    """Whether the index would get any token at all out of this term.

    ``unicode61`` keeps characters in Unicode categories L* and N* and treats
    everything else as a separator, so this is its rule rather than a guess at
    it.
    """
    return any(unicodedata.category(char)[0] in "LN" for char in term)


def _utf16_width(text: str) -> int:
    """Length of ``text`` as the client counts it: UTF-16 code units."""
    return len(text.encode("utf-16-le")) // 2
