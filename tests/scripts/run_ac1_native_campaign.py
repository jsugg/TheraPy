#!/usr/bin/env python3
"""Repeat the AC-1 native sender-overlap arm and classify its evidence."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / ".e2e-tmp"
TEST_FILE = ROOT / "tests/suites/dom/test_rtc_startup_capture_discriminator.py"
PREFIX = "AC1_RTC_DISCRIMINATOR "


def _positive_int(raw: str) -> int:
    """Parse a positive campaign run count."""
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("runs must be at least 1")
    return value


def _diagnostic(stdout: str) -> dict[str, object] | None:
    """Return the single structured diagnostic emitted by one pytest run."""
    matches = [
        line[len(PREFIX) :] for line in stdout.splitlines() if line.startswith(PREFIX)
    ]
    if len(matches) != 1:
        return None
    decoded = json.loads(matches[0])
    if not isinstance(decoded, dict):
        return None
    raw = cast("dict[object, object]", decoded)
    if not all(isinstance(key, str) for key in raw):
        return None
    return cast("dict[str, object]", raw)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> int:
    """Run the campaign and fail unless it produces passing valid evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=_positive_int, default=120)
    args = parser.parse_args()
    runs = cast("int", args.runs)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in OUTPUT_DIR.glob("ac1-native-campaign-run-*.json"):
        stale.unlink()

    command = [
        sys.executable,
        "-m",
        "pytest",
        str(TEST_FILE),
        "-m",
        "ac1_native_campaign",
        "-p",
        "no:randomly",
        "-p",
        "no:cacheprovider",
        "-q",
        "-s",
    ]
    valid = 0
    invalid = 0
    exact_pass = 0
    exact_fail = 0
    plumbing_failures = 0

    for index in range(1, runs + 1):
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        diagnostic = _diagnostic(completed.stdout)
        verdict = diagnostic.get("verdict") if diagnostic else None
        raw_reasons = diagnostic.get("validity_reasons") if diagnostic else None
        reasons = (
            [str(reason) for reason in cast("list[object]", raw_reasons)]
            if isinstance(raw_reasons, list)
            else []
        )
        oracle = diagnostic.get("app_startup_oracle") if diagnostic else None
        oracle_passed = (
            cast("dict[str, object]", oracle).get("passed")
            if isinstance(oracle, dict)
            else None
        )
        if completed.returncode != 0 or diagnostic is None:
            plumbing_failures += 1
            invalid += 1
            classification = "ERROR"
        elif verdict == "VALID":
            valid += 1
            if oracle_passed is True:
                exact_pass += 1
                classification = "VALID_EXACT"
            else:
                exact_fail += 1
                classification = "VALID_INEXACT"
        else:
            invalid += 1
            classification = "INVALID"

        record: dict[str, object] = {
            "run": index,
            "command": command,
            "returncode": completed.returncode,
            "classification": classification,
            "reasons": reasons,
            "capture_track_ready_state_at_a_start": (
                diagnostic.get("capture_track_ready_state_at_a_start")
                if diagnostic
                else None
            ),
            "capture_track_ready_state_at_a_end": (
                diagnostic.get("capture_track_ready_state_at_a_end")
                if diagnostic
                else None
            ),
            "source_delivery_witness": (
                diagnostic.get("source_delivery_witness") if diagnostic else None
            ),
            "diagnostic": diagnostic,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
        _write_json(
            OUTPUT_DIR / f"ac1-native-campaign-run-{index:03d}.json",
            record,
        )
        reason_suffix = f" ({'; '.join(reasons)})" if reasons else ""
        print(
            f"AC1 native campaign {index}/{runs}: {classification}{reason_suffix}",
            flush=True,
        )

    summary: dict[str, object] = {
        "runs": runs,
        "valid": valid,
        "invalid": invalid,
        "valid_exact_pass": exact_pass,
        "valid_exact_fail": exact_fail,
        "plumbing_failures": plumbing_failures,
    }
    summary_path = OUTPUT_DIR / "ac1-native-campaign-summary.json"
    _write_json(summary_path, summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    print(f"summary: {summary_path}", flush=True)

    if valid == 0:
        print("NO EVIDENCE: no VALID native overlap observed", file=sys.stderr)
        return 1
    if exact_fail:
        print("VALID native overlap failed capture exactness", file=sys.stderr)
        return 1
    if plumbing_failures:
        print("native campaign had pytest or diagnostic failures", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
