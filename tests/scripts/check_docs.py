#!/usr/bin/env -S uv run python
"""Catch documentation drift before a human has to read for it.

Three failure modes, each of which has already cost this campaign real time:

1. **An orphan revision number.** ``r#`` numbers the spec and nothing else, and a revision
   exists only when it has a row in the revision log. r15-r18 were invented across two
   documents on a single day and one of them was cited as rule provenance that nothing
   backed. Anything matching ``r<digits>`` outside the log, in a file that is not the spec,
   is reported.

2. **A file:line citation that no longer resolves.** Nine had drifted by 2026-08-03, one by
   ~350 lines and one onto an entirely unrelated function. A citation is a claim, and this
   checks the cheap half of it: that the file exists and is long enough. It cannot check that
   the line still says what the document claims -- only a human can.

3. **A status line that has gone quiet.** ``STATUS: ...`` and ``verified ... <date>`` markers
   older than the staleness window are surfaced, because the documents' own rule is that
   unresolved work carries forward unless explicitly closed, and a status nobody has touched
   in months is not evidence of anything.

Exit 0 when clean, 1 when anything is reported. Read-only; it never edits a document.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.rules_inline import StateInline, html_inline, image, link
from markdown_it.token import Token
from regex import sub as unicode_sub

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / ".local" / "voice-messaging"
TRACKED_DOCS = REPO / "docs"

SPEC = "voice-messaging-spec.md"
REVLOG = "voice-messaging-spec-revision-log.md"

# `r12`, `r10.1` -- word-bounded so `r2d2` and hex shas do not match.
#
# A backticked `r15` is a *mention* -- the token itself under discussion, as when a document
# explains how r15-r18 were invented. Bare `r15` in prose is a *citation*, i.e. an appeal to
# an authority. Only citations are checked; that distinction is the whole reason the
# documents may narrate the incident without tripping the check that exists because of it.
REVISION = re.compile(r"(?<!`)\br(\d+(?:\.\d+)?)\b(?!`)")
# `app.js:4692`, `src/therapy/x.py:187`, optionally a range `:4727-4745`.
FILELINE = re.compile(r"`([A-Za-z0-9_./-]+\.(?:js|py|ya?ml|json|toml)):(-?\d+)(?:-(-?\d+))?`")
ISO = re.compile(r"(20\d\d-\d\d-\d\d)")
STATUS = re.compile(r"^\s*>?\s*\*{0,2}(?:STATUS|Last verified|verified)\b.*$", re.I | re.M)

# Documents legitimately cite spec revisions (e.g. "G-8 as amended r13"). What they may not
# do is coin one. So a revision is an error only when the log has no row for it.
SEARCH_ROOTS = ("src", "tests", "scripts", "deploy")


def revisions_in_log(text: str) -> set[str]:
    """Revision ids the log actually defines: leading `| **r14** |` or `| r13 |` table cells."""
    return {m.group(1) for m in re.finditer(r"^\|\s*\*{0,2}r(\d+(?:\.\d+)?)\*{0,2}\s*\|", text, re.M)}


class TrackedCheckout:
    def __init__(self) -> None:
        tracked = subprocess.run(
            ["git", "ls-files", "-z"], cwd=REPO, check=True, capture_output=True,
        )
        self.files = {REPO / os.fsdecode(name) for name in tracked.stdout.split(b"\0") if name}
        self.directories = {
            parent
            for path in self.files
            if path.is_symlink() or path.is_file()
            for parent in path.parents
            if parent.is_relative_to(REPO)
        }

    def _tracked_path(self, path: Path) -> bool:
        if not path.is_relative_to(REPO):
            return False
        current = REPO
        for part in path.relative_to(REPO).parts:
            current = current.parent if part == ".." else current / part
            if current not in self.files and current not in self.directories:
                return False
            if current.is_symlink():
                if not self._tracked_path(current.parent / current.readlink()):
                    return False
                current = current.resolve(strict=True)
        return True

    def target(self, path: Path) -> Path | None:
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(REPO) or not self._tracked_path(path):
                return None
            if resolved.is_file() and resolved in self.files:
                return resolved
            if resolved.is_dir() and resolved in self.directories:
                return resolved
        except (OSError, RuntimeError, ValueError):
            pass  # A missing target, an invalid path, or a symlink loop.
        return None

    def file(self, path: Path) -> Path | None:
        target = self.target(path)
        return target if target is not None and target.is_file() else None


def resolve(rel: str, tracked: TrackedCheckout | None = None) -> tuple[Path | None, str]:
    """Resolve a citation, distinguishing *missing* from *ambiguous*.

    They need different fixes: a missing file means the citation is wrong, an ambiguous one
    means the citation is under-specified. This repo has four `conftest.py`, so a bare
    `conftest.py:859` names none of them -- which is a defect in the document even though a
    file by that name exists.
    """
    path = REPO / rel
    if tracked is None:
        if path.is_file():
            return path, "ok"
    elif (direct := tracked.file(path)) is not None:
        return direct, "ok"
    if "/" in rel:
        return None, "no such file"
    name = Path(rel).name
    hits: list[Path] = []
    if tracked is None:
        for root in SEARCH_ROOTS:
            if (REPO / root).is_dir():
                hits.extend((REPO / root).rglob(name))
    else:
        hits = [
            target
            for path in tracked.files
            if path.name == name
            and path.relative_to(REPO).parts[0] in SEARCH_ROOTS
            and (target := tracked.file(path)) is not None
        ]
    if len(hits) == 1:
        return hits[0], "ok"
    if len(hits) > 1:
        return None, f"ambiguous: {len(hits)} files named {name}; qualify the path"
    return None, "no such file"


def _invalid_line_bounds(path: Path, start: int, end: int) -> int | None:
    length = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
    return None if 1 <= start <= end <= length else length


def check(
    docs: Path,
    stale_days: int,
    *,
    check_revisions: bool = True,
    check_status: bool = True,
    paths: list[Path] | None = None,
    tracked: TrackedCheckout | None = None,
) -> list[str]:
    problems: list[str] = []
    log_path = docs / REVLOG
    known: set[str] = (
        revisions_in_log(log_path.read_text(encoding="utf-8"))
        if check_revisions and log_path.is_file()
        else set()
    )
    if check_revisions and not known:
        problems.append(f"{REVLOG}: no revision rows found -- the counter has no source of truth")

    today = dt.date.today()

    for path in sorted(paths if paths is not None else docs.glob("*.md")):
        if check_revisions and path.name in {REVLOG, "VERIFICATION.md"}:
            continue  # the log defines revisions; VERIFICATION is append-only history
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(docs).as_posix()

        if check_revisions:
            for m in REVISION.finditer(text):
                rev = m.group(1)
                if rev not in known:
                    line = text.count("\n", 0, m.start()) + 1
                    problems.append(
                        f"{rel}:{line}: cites r{rev}, which has no row in {REVLOG}. "
                        f"Either add the row (human) or re-anchor to a date. Do not invent it."
                    )

        for m in FILELINE.finditer(text):
            citation, start = m.group(1), int(m.group(2))
            line = text.count("\n", 0, m.start()) + 1
            target, why = resolve(citation, tracked)
            if target is None:
                problems.append(f"{rel}:{line}: `{citation}` -- {why}")
                continue
            end = int(m.group(3) or start)
            length = _invalid_line_bounds(target, start, end)
            if length is not None:
                problems.append(
                    f"{rel}:{line}: `{citation}:{start}-{end}` is outside valid line bounds "
                    f"(1 <= start <= end <= {length}). "
                    f"The citation has drifted; re-read the source."
                )

        if check_status:
            for m in STATUS.finditer(text):
                dates = ISO.findall(m.group(0))
                if not dates:
                    continue
                newest = max(dt.date.fromisoformat(d) for d in dates)
                age = (today - newest).days
                if age > stale_days:
                    line = text.count("\n", 0, m.start()) + 1
                    problems.append(
                        f"{rel}:{line}: status last touched {newest} ({age}d ago) -- re-verify or re-date"
                    )

    return problems


LINE_FRAGMENT = re.compile(r"L([0-9]+)(?:-L([0-9]+))?")
# GitHub strips these Unicode categories, preserving alphabetic characters and underscores.
SLUG_PUNCTUATION = r"(?V1)[[\p{No}\p{P}\p{S}\p{Cc}\p{Co}\p{Cf}\p{Cn}\p{Z}]--[\p{Alphabetic}\p{Pc} \-]]"


class _MarkdownParser(MarkdownIt):
    def normalizeLink(self, url: str) -> str:
        return url  # Keep the destination as written for diagnostics and local paths.


def _with_source_line(
    rule: Callable[[StateInline, bool], bool], token_type: str,
) -> Callable[[StateInline, bool], bool]:
    def located_rule(state: StateInline, silent: bool) -> bool:
        position, first_token = state.pos, len(state.tokens)
        matched = rule(state, silent)
        if matched and not silent:
            token = next(token for token in state.tokens[first_token:] if token.type == token_type)
            token.meta["line_offset"] = state.src.count("\n", 0, position)
        return matched

    return located_rule


MARKDOWN = _MarkdownParser("commonmark").enable(("table", "strikethrough"))
MARKDOWN.inline.ruler.at("link", _with_source_line(link, "link_open"))
MARKDOWN.inline.ruler.at("image", _with_source_line(image, "image"))
MARKDOWN.inline.ruler.at("html_inline", _with_source_line(html_inline, "html_inline"))


class _HTMLReferences(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.anchors: set[str] = set()
        self.links: list[tuple[int, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        destination = {"a": "href", "img": "src"}.get(tag)
        for attribute, value in attrs:
            if not value:
                continue
            if attribute == "id" or (tag == "a" and attribute == "name"):
                self.anchors.add(value)
            if attribute == destination:
                self.links.append((self.getpos()[0], value))


def _heading_text(tokens: list[Token]) -> str:
    parts: list[str] = []
    for token in tokens:
        if token.type in {"text", "code_inline"}:
            parts.append(token.content)
        elif token.type in {"softbreak", "hardbreak"}:
            parts.append(" ")
        elif token.type == "image" and token.children:
            parts.append(_heading_text(token.children))
    return "".join(parts)


def _markdown_anchors(tokens: list[Token]) -> set[str]:
    headings: set[str] = set()
    duplicates: dict[str, int] = {}
    explicit = _HTMLReferences()
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            label = _heading_text(tokens[index + 1].children or []).replace("\N{NO-BREAK SPACE}", " ")
            base = unicode_sub(SLUG_PUNCTUATION, "", label.lower()).replace(" ", "-")
            slug = base
            while slug in headings:
                duplicates[base] = duplicates.get(base, 0) + 1
                slug = f"{base}-{duplicates[base]}"
            headings.add(slug)
        if token.type == "html_block":
            explicit.feed(token.content)
        for child in token.children or []:
            if child.type == "html_inline":
                explicit.feed(child.content)
    return headings | explicit.anchors


def _html_links(content: str, line_offset: int) -> Iterator[tuple[int, str]]:
    html = _HTMLReferences()
    html.feed(content)
    for line, target in html.links:
        yield line_offset + line, target


def _markdown_links(tokens: list[Token]) -> Iterator[tuple[int, str]]:
    attributes = {"link_open": "href", "image": "src"}
    for block in tokens:
        if block.map is None:
            continue
        if block.type == "html_block":
            yield from _html_links(block.content, block.map[0])
        for token in block.children or []:
            offset = token.meta.get("line_offset")
            if not isinstance(offset, int):
                continue
            line_offset = block.map[0] + offset
            if token.type == "html_inline":
                yield from _html_links(token.content, line_offset)
                continue
            attribute = attributes.get(token.type)
            target = token.attrGet(attribute) if attribute else None
            if isinstance(target, str):
                yield line_offset + 1, target


def check_markdown_links(
    docs: Path, *, paths: list[Path] | None = None, tracked: TrackedCheckout | None = None,
) -> list[str]:
    """Report broken local links in Markdown documents under ``docs``."""
    problems: list[str] = []
    parsed_docs: dict[Path, list[Token]] = {}
    anchors: dict[Path, set[str]] = {}

    def parse(path: Path) -> list[Token]:
        if path not in parsed_docs:
            parsed_docs[path] = MARKDOWN.parse(path.read_text(encoding="utf-8"))
        return parsed_docs[path]

    for path in sorted(paths if paths is not None else docs.rglob("*.md")):
        for line, target in _markdown_links(parse(path)):
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or (not parsed.path and not parsed.fragment):
                continue
            location = f"{path.relative_to(docs).as_posix()}:{line}: link `{target}`"
            destination = unquote(parsed.path)
            if not destination:
                candidate = path
            elif destination.startswith("/"):
                candidate = REPO / destination.lstrip("/")
            else:
                candidate = path.parent / destination
            resolved = tracked.target(candidate) if tracked is not None else candidate
            if resolved is None or not resolved.exists():
                problems.append(f"{location} does not exist")
                continue

            fragment = unquote(parsed.fragment)
            if not fragment or not resolved.is_file():
                continue
            source_lines = LINE_FRAGMENT.fullmatch(fragment)
            if candidate.suffix.lower() in {".md", ".markdown"}:
                if resolved not in anchors:
                    anchors[resolved] = _markdown_anchors(parse(resolved))
                if fragment in anchors[resolved]:
                    continue
                if source_lines is None or not parsed.path:
                    problems.append(f"{location} anchor does not exist")
                    continue
            if source_lines is not None:
                start = int(source_lines[1])
                end = int(source_lines[2] or start)
                length = _invalid_line_bounds(resolved, start, end)
                if length is not None:
                    problems.append(
                        f"{location} is outside valid line bounds (1 <= start <= end <= {length})"
                    )
    return problems


BLOAT_INFO_LINES = 1000


def _bloat_advisory(docs: Path) -> list[str]:
    notes: list[str] = []
    for path in sorted(docs.glob("*.md")):
        if path.name in {REVLOG, "VERIFICATION.md", SPEC}:
            continue  # append-only history / normative spec not subject to leanness advisory
        n = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        if n > BLOAT_INFO_LINES:
            notes.append(f"{path.name}: {n} lines — info: exceeds {BLOAT_INFO_LINES}L leanness advisory (single-file; see ON-RESUME.md DO NOT BLOAT).")
    return notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, help="campaign document directory (default: if present)")
    ap.add_argument("--stale-days", type=int, default=30, help="age at which a status line is reported")
    args = ap.parse_args()

    if args.docs is not None and not args.docs.is_dir():
        print(f"no such directory: {args.docs}", file=sys.stderr)
        return 2

    campaign_docs = args.docs or DOCS
    problems = check(campaign_docs, args.stale_days) if campaign_docs.is_dir() else []
    checked = [str(campaign_docs)] if campaign_docs.is_dir() else []
    if args.docs is None and TRACKED_DOCS.is_dir():
        tracked = TrackedCheckout()
        paths = [
            path for path in tracked.files
            if path.is_relative_to(TRACKED_DOCS) and path.suffix == ".md"
            and tracked.file(path) is not None
        ]
        checked.append(str(TRACKED_DOCS))
        problems.extend(
            check(
                TRACKED_DOCS,
                args.stale_days,
                check_revisions=False,
                check_status=False,
                paths=paths,
                tracked=tracked,
            )
        )
        problems.extend(check_markdown_links(TRACKED_DOCS, paths=paths, tracked=tracked))
    if campaign_docs.is_dir():
        for note in _bloat_advisory(campaign_docs):
            print(f"check_docs: info: {note}")
    if not problems:
        print(f"check_docs: clean ({' and '.join(checked) or 'no document directories present'})")
        return 0

    print(f"check_docs: {len(problems)} problem(s)\n")
    for p in problems:
        print(f"  {p}")
    print("\nA citation is a claim. Fix the document, or fix the code, but do not annotate.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
