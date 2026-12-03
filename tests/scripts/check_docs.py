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
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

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


def resolve(rel: str) -> tuple[Path | None, str]:
    """Resolve a citation, distinguishing *missing* from *ambiguous*.

    They need different fixes: a missing file means the citation is wrong, an ambiguous one
    means the citation is under-specified. This repo has four `conftest.py`, so a bare
    `conftest.py:859` names none of them -- which is a defect in the document even though a
    file by that name exists.
    """
    direct = REPO / rel
    if direct.is_file():
        return direct, "ok"
    if "/" in rel:
        return None, "no such file"
    name = Path(rel).name
    hits: list[Path] = []
    for root in SEARCH_ROOTS:
        if (REPO / root).is_dir():
            hits.extend((REPO / root).rglob(name))
    if len(hits) == 1:
        return hits[0], "ok"
    if len(hits) > 1:
        return None, f"ambiguous: {len(hits)} files named {name}; qualify the path"
    return None, "no such file"


def check(
    docs: Path,
    stale_days: int,
    *,
    check_revisions: bool = True,
    check_status: bool = True,
    paths: list[Path] | None = None,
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
            target, why = resolve(citation)
            if target is None:
                problems.append(f"{rel}:{line}: `{citation}` -- {why}")
                continue
            length = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
            end = int(m.group(3) or start)
            if not 1 <= start <= end <= length:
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


MARKDOWN_LINK = re.compile(
    r"!?\[[^\]]*\]\(\s*(?:<([^>\n]+)>|([^\s)>]+))(?:\s+[^)]*)?\)"
)
FENCED_CODE = re.compile(r"^\s*(```|~~~).*?^\s*\1\s*$", re.M | re.S)
INLINE_CODE = re.compile(r"(?<!`)`+[^`]*`+(?!`)")
_ESCAPE_OR_WRAP = r"\\?\n(?![ \t]*\n)|\\."
REFERENCE_DEFINITION = re.compile(
    r"^ {0,3}\[([^\]\n]+)\]:[ \t]*(?:\n[ \t]*)?(?:<([^>\n]+)>|([^\s>]+))"
    rf"(?:[ \t]+(?:\"(?:{_ESCAPE_OR_WRAP}|[^\"\\\n])*\"|'(?:{_ESCAPE_OR_WRAP}|[^'\\\n])*'"
    rf"|\((?:{_ESCAPE_OR_WRAP}|[^()\\\n])*\)))?[ \t]*$",
    re.M,
)
_LABEL = rf"(?:{_ESCAPE_OR_WRAP}|[^\\\[\]\n])"
REFERENCE_LINK = re.compile(rf"!?\[({_LABEL}+)\](?:\[({_LABEL}*)\])?(?!\()")


def _mask_code(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))


def _reference_label(label: str) -> str:
    return " ".join(label.split()).casefold()


def check_markdown_links(docs: Path, *, paths: list[Path] | None = None) -> list[str]:
    """Report missing local links in Markdown documents under ``docs``."""
    problems: list[str] = []
    for path in sorted(paths if paths is not None else docs.rglob("*.md")):
        text = FENCED_CODE.sub(_mask_code, path.read_text(encoding="utf-8"))
        text = INLINE_CODE.sub(_mask_code, text)
        definitions: dict[str, str] = {}
        for match in REFERENCE_DEFINITION.finditer(text):
            destination = match.group(2) if match.group(2) is not None else match.group(3)
            definitions.setdefault(_reference_label(match.group(1)), destination)
        text = REFERENCE_DEFINITION.sub(_mask_code, text)
        links = [
            (match.start(), match.group(1) if match.group(1) is not None else match.group(2))
            for match in MARKDOWN_LINK.finditer(text)
        ]
        for match in REFERENCE_LINK.finditer(text):
            label = _reference_label(match.group(2) or match.group(1))
            if label in definitions:
                links.append((match.start(), definitions[label]))
        for position, target in sorted(links):
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            destination = unquote(parsed.path)
            if destination.startswith("/"):
                resolved = REPO / destination.lstrip("/")
            else:
                resolved = path.parent / destination
            if not resolved.exists():
                line = text.count("\n", 0, position) + 1
                problems.append(f"{path.relative_to(docs).as_posix()}:{line}: link `{target}` does not exist")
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
        tracked = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.md"],
            cwd=TRACKED_DOCS,
            check=True,
            capture_output=True,
            text=True,
        )
        paths = [TRACKED_DOCS / name for name in tracked.stdout.split("\0") if name]
        checked.append(str(TRACKED_DOCS))
        problems.extend(
            check(
                TRACKED_DOCS,
                args.stale_days,
                check_revisions=False,
                check_status=False,
                paths=paths,
            )
        )
        problems.extend(check_markdown_links(TRACKED_DOCS, paths=paths))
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
