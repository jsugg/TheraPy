#!/usr/bin/env -S uv run python
"""Collect every test lane and record what each one holds.

Why this exists: "the full suite passed" has meant a subset in this repo more than once, and
a lane can rot silently -- the `dom` lane went a week with a broken client symbol and two
tests encoding a contract the product had already changed, because nothing routinely asked it
what it contained.

This runs collection only. It executes no test, so it is safe at any time and cannot disturb a
gate in flight. It drives the **Make targets** rather than re-deriving each lane's command, so
there is exactly one definition of where a lane runs and this script cannot drift from it.

Output is a JSON manifest under `.e2e-tmp/lane-counts/`, plus a diff against the previous run
when one exists. A lane whose count moves without an intended test change is the signal.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / ".e2e-tmp" / "lane-counts"
INTEGRATION_DIR = REPO / "tests" / "suites" / "integration"

Half = Literal["container", "host"]
ContainerPartition = Literal["container-exclusive", "container-parallel"]

# Co-load changes the wall-clock budgets and CPU ratio these two files assert.
CONTAINER_EXCLUSIVE_FILES: frozenset[str] = frozenset({
    "tests/suites/integration/test_the_per_connection_voice_build_fits_its_budget.py",
    "tests/suites/integration/test_the_recall_session_runs_on_more_than_one_core.py",
})


class LaneRecord(TypedDict):
    """What one lane held, and whether the count could be read at all."""

    count: int | None
    target: str
    needs_container: bool
    note: str


class PartitionRecord(TypedDict):
    """File counts per half of the integration lane, so a routing change diffs."""

    container: int
    host: int


class Manifest(TypedDict):
    """One run of this script. Written verbatim to `.e2e-tmp/lane-counts/`."""

    recorded_at: str
    git_sha: str
    lanes: dict[str, LaneRecord]
    # Absent from manifests written before the partition moved here; read with `.get`.
    integration_partition: NotRequired[PartitionRecord]

# lane -> (make target, needs the container up)
LANES: dict[str, tuple[str, bool]] = {
    "unit": ("test-unit", True),
    "integration": ("test-integration", True),
    "meta": ("test-meta", True),
    # Browser on the host, server in the container -- `make test-dom` is a host
    # target, so the manifest must not claim this lane needs `docker compose exec`.
    "dom": ("test-dom", False),
    # Collected and counted, executed by no lane on this host (owner's real-device checklist).
    "real_device": ("test-real-device", False),
    # Streaming STT against real Whisper; its accuracy bar is red until live reading matches.
    "stt_parity": ("test-stt-parity", False),
    "e2e": ("test-e2e", True),
    "topology": ("test-topology", False),
}

# Importing any of these pulls the real pipecat package into the process: the product's
# adapter package imports it, so depending on the adapter is as binding as depending on
# the package. `make test` sends exactly these files to the container, because the host
# holds pipecat at deliberately older pins (`[tool.uv]` in pyproject.toml) and its
# answers are therefore not the ones to trust.
PIPECAT_IMPORT_ROOTS: tuple[str, ...] = ("pipecat", "therapy.integrations.pipecat")


def _is_pipecat_module(module: str) -> bool:
    return any(module == root or module.startswith(f"{root}.") for root in PIPECAT_IMPORT_ROOTS)


def _importorskip_target(node: ast.Call) -> str | None:
    """The module name in a `pytest.importorskip("...")` call, if this call is one."""
    func = node.func
    named = (
        func.attr if isinstance(func, ast.Attribute)
        else func.id if isinstance(func, ast.Name)
        else None
    )
    if named != "importorskip" or not node.args:
        return None
    first = node.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None


#: Marks that send a module to the container half whatever it imports:
#: `needs_pipecat` for a file that reaches pipecat only through the application,
#: `needs_container` for one that needs the container's Linux itself (ptrace,
#: `/proc`, the real py-spy) rather than any package.
CONTAINER_MARKS: tuple[str, ...] = ("needs_pipecat", "needs_container")


def _declares_needs_pipecat(tree: ast.AST) -> bool:
    """True if the module carries a `CONTAINER_MARKS` mark in its `pytestmark`.

    The declarative escape hatch for a file whose need for the container shows
    in no import: an unused one written to satisfy this walk would need
    suppressing for both the linter and the type checker.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            continue
        marks = ast.unparse(node.value)
        if any(mark in marks for mark in CONTAINER_MARKS):
            return True
    return False


def requires_pipecat(path: Path) -> bool:
    """True when this module cannot be imported without the real pipecat package.

    Keyed on import statements, on a `CONTAINER_MARKS` marker, and on a legacy
    `pytest.importorskip` declaration
    rather than on the word `pipecat` anywhere in the file. The word is not the
    dependency: `test_hostwatch.py` fabricates fake `pipecat` modules precisely to prove
    the code works *without* the package, and four other files name it only in a
    docstring, a comment, a path string or a span name. Function-level imports count --
    an import inside a test body needs the package just as much as one at the top.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if _declares_needs_pipecat(tree):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_is_pipecat_module(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            # Relative imports (level > 0) stay inside the test tree and never reach it.
            if node.level == 0 and node.module is not None and _is_pipecat_module(node.module):
                return True
        elif isinstance(node, ast.Call):
            target = _importorskip_target(node)
            if target is not None and _is_pipecat_module(target):
                return True
    return False


def partition_integration_files(directory: Path = INTEGRATION_DIR) -> dict[Half, list[str]]:
    """Split the integration lane in two by actual pipecat dependency.

    The two halves are a true partition of `test_*.py` -- every file lands in exactly one
    -- because `make test` runs one half in the container and the other on the host, and a
    file that fell between them would simply stop running with nothing to say so.
    Paths are repo-relative POSIX, which is what both halves' pytest invocations want.
    """
    halves: dict[Half, list[str]] = {"container": [], "host": []}
    for path in sorted(directory.glob("test_*.py")):
        half: Half = "container" if requires_pipecat(path) else "host"
        halves[half].append(path.relative_to(REPO).as_posix())
    return halves


def partition_container_files(container_files: list[str]) -> dict[ContainerPartition, list[str]]:
    """Split the container half into exclusive files and the parallel remainder.

    Args:
        container_files: Repo-relative paths from the integration container partition.

    Returns:
        Disjoint serial and parallel lists preserving the input order and coverage.

    Raises:
        ValueError: An exclusive file no longer belongs to the container partition.
    """
    missing = CONTAINER_EXCLUSIVE_FILES.difference(container_files)
    if missing:
        raise ValueError(f"exclusive files outside container partition: {', '.join(sorted(missing))}")
    return {
        "container-exclusive": [p for p in container_files if p in CONTAINER_EXCLUSIVE_FILES],
        "container-parallel": [p for p in container_files if p not in CONTAINER_EXCLUSIVE_FILES],
    }


# `-q --collect-only` ends with "N tests collected" or "N/M tests collected"; older/other
# shapes print "collected N items". Accept both rather than depending on one.
COUNT_PATTERNS = (
    re.compile(r"^(\d+)\s*/\s*(\d+)\s+tests? collected", re.M),
    re.compile(r"^(\d+)\s+tests? collected", re.M),
    re.compile(r"^collected\s+(\d+)\s+items?", re.M),
)


def collected_count(output: str) -> int | None:
    for pat in COUNT_PATTERNS:
        m = pat.search(output)
        if m:
            return int(m.group(1))
    return None


def run_lane(target: str, timeout: int) -> tuple[int | None, str]:
    """Collect one lane. Returns (count, note). `None` means the lane could not be read."""
    cmd = ["make", target, 'ARGS=--collect-only -q']
    try:
        proc = subprocess.run(
            cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout}s"
    except FileNotFoundError:
        return None, "make not found"

    blob = proc.stdout + proc.stderr
    count = collected_count(blob)
    if count is not None:
        return count, "ok"

    # No count anywhere is itself diagnostic: a lane that cannot even be collected is a
    # broken lane, not an empty one, and the two must never read the same.
    tail = " | ".join(
        line.strip() for line in blob.strip().splitlines()[-3:] if line.strip()
    )
    return None, f"no count in output (exit {proc.returncode}): {tail[:160]}"


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO, capture_output=True, text=True, timeout=10,
        ).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def previous(out_dir: Path) -> Manifest | None:
    runs = sorted(out_dir.glob("*.json"))
    if not runs:
        return None
    try:
        return cast(Manifest, json.loads(runs[-1].read_text(encoding="utf-8")))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lanes", nargs="*", default=list(LANES),
                    help=f"subset to collect (default: all of {', '.join(LANES)})")
    ap.add_argument("--timeout", type=int, default=600, help="per-lane timeout, seconds")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--print-partition",
                    choices=("container", "host", "container-exclusive", "container-parallel"),
                    default=None,
                    help="print an integration partition, one repo-relative path per line, "
                         "and exit; container is the full half, container-exclusive and "
                         "container-parallel are its sequential passes in `make test`")
    args = ap.parse_args()

    # Emitting the partition executes nothing and needs no container, so it answers
    # before the lane work and is safe to call from inside the `test` recipe itself.
    requested = cast(Half | ContainerPartition | None, args.print_partition)
    if requested is not None:
        halves = partition_integration_files()
        parts = partition_container_files(halves["container"])
        paths = parts[requested] if requested in ("container-exclusive", "container-parallel") else halves[requested]
        for path in paths:
            print(path)
        return 0

    lanes = cast(list[str], args.lanes)
    unknown = [name for name in lanes if name not in LANES]
    if unknown:
        print(f"unknown lane(s): {unknown}; known: {list(LANES)}", file=sys.stderr)
        return 2

    out_dir = cast(Path, args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prev = previous(out_dir)
    prev_counts: dict[str, LaneRecord] = prev["lanes"] if prev else {}

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    halves = partition_integration_files()
    partition: PartitionRecord = {"container": len(halves["container"]), "host": len(halves["host"])}
    record: Manifest = {"recorded_at": stamp, "git_sha": git_sha(), "lanes": {},
                        "integration_partition": partition}

    print(f"collecting {len(lanes)} lane(s) at {record['git_sha']} "
          f"— collection only, nothing is executed\n")
    failures = 0
    for lane in lanes:
        target, needs_container = LANES[lane]
        print(f"  {lane:12s} (make {target}) ... ", end="", flush=True)
        count, note = run_lane(target, cast(int, args.timeout))
        record["lanes"][lane] = {"count": count, "target": target,
                                 "needs_container": needs_container, "note": note}
        seen = prev_counts.get(lane)
        was = seen["count"] if seen else None
        if count is None:
            failures += 1
            print(f"UNREADABLE — {note}")
        elif was is None:
            print(f"{count}")
        elif was == count:
            print(f"{count}  (unchanged)")
        else:
            print(f"{count}  ({count - was:+d} vs {was})")

    path = out_dir / f"{stamp}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    total = sum(
        entry["count"]
        for entry in record["lanes"].values()
        if entry["count"] is not None
    )
    print(f"\n  total collected: {total}")
    was_partition = prev.get("integration_partition") if prev else None
    moved = (
        "" if was_partition is None or was_partition == partition
        else f"  (was {was_partition['container']} container / {was_partition['host']} host)"
    )
    print(f"  integration split: {partition['container']} container files / "
          f"{partition['host']} host files{moved}")
    print(f"  written: {path.relative_to(REPO)}")
    if prev:
        print(f"  compared against: {prev['recorded_at']} @ {prev['git_sha']}")
    if failures:
        print(f"\n  {failures} lane(s) could not be collected. A lane that cannot be read is "
              f"broken, not empty — fix it before trusting any gate that claims to cover it.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
