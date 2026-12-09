"""Source files from the unpublished commits that regression tests pin.

Those commits exist only in local history, so a published clone (and CI, which
checks out a single commit) cannot `git show` them. Their exact bytes live under
`tests/fixtures/historical/<revision>/<path>.blob`, and `manifest.json` records
each file's git blob id so the copy can be checked without the history.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "historical"
MANIFEST = ROOT / "manifest.json"


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def vendored_path(spec: str) -> Path:
    revision, _, path = spec.partition(":")
    return ROOT / revision / f"{path}.blob"


def historical_source(spec: str) -> bytes:
    """The bytes `git show <revision>:<path>` names, from the vendored copy."""
    expected = json.loads(MANIFEST.read_text(encoding="utf-8")).get(spec)
    if expected is None:
        return subprocess.check_output(["git", "show", spec], cwd=ROOT.parents[2])
    data = vendored_path(spec).read_bytes()
    if git_blob_id(data) != expected:
        raise ValueError(f"vendored {spec} does not match its recorded blob {expected}")
    return data


def historical_text(spec: str) -> str:
    return historical_source(spec).decode("utf-8")
