"""Refuse an e2e lane on a host volume too full to hold its evidence.

Every e2e server leaves its data dir under `.e2e-tmp`, and a lane leaves dozens.
A run that fills the volume fails in ways that read as product reds, and the
`make up` that should recover the stack then cannot build. So a lane checks
before it starts and again between shards or runs, and stops below the floor.

Stdlib-only: the shard runner and the loaded-arm runner import it as a script,
and `tests/scripts/repeat_e2e.sh` runs it as one (exit 0, or the void status).
"""

from __future__ import annotations

import math
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

REPO: Final = Path(__file__).resolve().parents[2]
MIN_FREE_GB_ENV: Final = "THERAPY_E2E_MIN_FREE_GB"
DEFAULT_MIN_FREE_GIB: Final = 20.0
#: A lane stopped for disk proves nothing about the product, red or green.
VOID_DISK_STATUS: Final = 96
_GIB: Final = 1 << 30
#: Within this much of the floor, the shard runner prunes old evidence at start.
PRUNE_MARGIN_BYTES: Final = 10 * _GIB


def min_free_bytes(environ: Mapping[str, str] | None = None) -> int:
    """The floor: `THERAPY_E2E_MIN_FREE_GB` GiB when set, else 20 GiB."""
    raw = (os.environ if environ is None else environ).get(MIN_FREE_GB_ENV, "").strip()
    if not raw:
        return int(DEFAULT_MIN_FREE_GIB * _GIB)
    try:
        gib = float(raw)
    except ValueError:
        gib = math.nan
    if not math.isfinite(gib) or gib < 0:
        raise ValueError(
            f"{MIN_FREE_GB_ENV}={raw!r} is not a non-negative number of GiB"
        )
    return int(gib * _GIB)


def free_bytes(path: Path | None = None) -> int:
    """Free bytes on the volume holding `path` (the repo)."""
    return shutil.disk_usage(REPO if path is None else path).free


def crowded(path: Path | None = None, environ: Mapping[str, str] | None = None) -> bool:
    """Whether the volume is within `PRUNE_MARGIN_BYTES` of the floor, or below it."""
    return free_bytes(path) < min_free_bytes(environ) + PRUNE_MARGIN_BYTES


def shortfall(
    path: Path | None = None, environ: Mapping[str, str] | None = None
) -> str | None:
    """Why the volume holding `path` (the repo) is below the floor; None when it is not."""
    volume = REPO if path is None else path
    floor = min_free_bytes(environ)
    free = free_bytes(volume)
    if free >= floor:
        return None
    return (
        f"the host volume holding {volume} has {free / _GIB:.1f} GiB free, below the "
        f"{floor / _GIB:.1f} GiB floor; free space (`tests/scripts/prune_e2e_evidence.py` "
        f"lists old evidence) or move the floor with {MIN_FREE_GB_ENV}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 when the repo volume has room, else print why and exit the void status."""
    if argv:
        print(f"usage: {Path(__file__).name} (no arguments)", file=sys.stderr)
        return 2
    try:
        reason = shortfall()
    except ValueError as exc:
        print(f"e2e disk guard: {exc}", file=sys.stderr)
        return 2
    if reason is None:
        return 0
    print(f"e2e disk guard: {reason}", file=sys.stderr)
    return VOID_DISK_STATUS


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
