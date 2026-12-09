#!/usr/bin/env -S uv run python
"""Show offer boundaries without treating browser minus handler time as transport.

The response trace joins the browser witness to one offer in the server log.
The browser JSON read includes waiting for the body; the handler-to-ASGI-header
interval includes serialization. Neither is a network measurement. Monotonic
stage differences below use main's own timestamps, never the worker's clock.

Reads a batch directory written by `repeat_e2e.sh`: `run.log` carries the
browser's `GATE_ASSERTION` line per run, and `run-N-server/server.log` carries
that run's events.

    python tests/scripts/analyze_offer_attribution.py .e2e-tmp/ac1-attrib-<stamp>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

type Record = dict[str, object]

RUN_HEADER = re.compile(r"^=+ RUN (\d+) / \d+")


def _phase_ms(field: object) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(field, str):
        return out
    for pair in field.split(","):
        name, _, value = pair.partition("=")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            continue
    return out


def _num(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _events(log: Path, wanted: frozenset[str]) -> Iterator[Record]:
    """Decode the log's JSONL, keeping only `wanted` event names.

    The server log is line-number-prefixed when read through some tools but not
    on disk; the substring pre-filter keeps the JSON decode off every line.
    """
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for line in text.splitlines():
        if not any(name in line for name in wanted):
            continue
        try:
            decoded: object = json.loads(line.strip())
        except json.JSONDecodeError:
            continue
        if not isinstance(decoded, dict):
            continue
        # `json.loads` widens to `Any`; the isinstance guard is the boundary
        # check that makes this cast sound.
        record = cast(Record, decoded)
        if record.get("event.name") in wanted:
            yield record


def _browser_spans(run_log: Path) -> dict[int, dict[str, object]]:
    """The worst measured offer leg per run, from the batch's stdout."""
    spans: dict[int, dict[str, object]] = {}
    run = 0
    for line in run_log.read_text(encoding="utf-8", errors="replace").splitlines():
        header = RUN_HEADER.match(line.strip())
        if header:
            run = int(header.group(1))
            continue
        marker = line.find("GATE_ASSERTION ")
        if marker == -1 or not run:
            continue
        try:
            decoded: object = json.loads(line[marker + len("GATE_ASSERTION ") :])
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            row = cast(dict[str, object], decoded)
            measured = _num(row.get("offer_post_to_answer_ms"))
            previous = _num(spans.get(run, {}).get("offer_post_to_answer_ms"))
            if measured is not None and (previous is None or measured > previous):
                spans[run] = row
    return spans


def _main_gap(
    phases: dict[str, Record], begin: str, end: str
) -> float | None:
    first = phases.get(begin, {}).get("monotonic_ns")
    last = phases.get(end, {}).get("monotonic_ns")
    if type(first) is not int or type(last) is not int or last < first:
        return None
    return (last - first) / 1_000_000


def _report(batch: Path) -> int:
    run_log = batch / "run.log"
    if not run_log.exists():
        print(f"no run.log in {batch}", file=sys.stderr)
        return 2
    spans = _browser_spans(run_log)

    header = (
        f"{'run':>3} {'browser':>8} {'json':>7} {'ASGI':>7} {'handler':>8} "
        f"{'encode':>7} {'send':>7} {'queue':>7} {'snapshot':>8} {'negot':>7}"
    )
    print(header)
    print("-" * len(header))
    servers: dict[int, list[Path]] = {}
    for slot in sorted(batch.glob("run-*-server*")):
        matched = re.fullmatch(r"run-(\d+)-server(?:-\d+)?", slot.name)
        if matched is not None:
            servers.setdefault(int(matched[1]), []).append(slot / "server.log")
    rows = 0
    for run, logs in sorted(servers.items()):
        gate = spans.get(run, {})
        browser = _num(gate.get("offer_post_to_answer_ms"))
        trace = gate.get("offer_trace")
        phases = {
            operation: event
            for log in logs
            for event in _events(log, frozenset({"voice.offer_timing"}))
            if isinstance(trace, str) and event.get("trace_id") == trace
            and isinstance(operation := event.get("operation"), str)
        }
        handler = phases.get("handler_complete", {})
        legs = _phase_ms(handler.get("phase_ms"))

        def _f(value: float | None, width: int = 7) -> str:
            return f"{'-':>{width}}" if value is None else f"{value:{width}.0f}"

        print(
            f"{run:>3} {_f(browser, 8)} {_f(_num(gate.get('offer_json_read_ms')))} "
            f"{_f(_num(phases.get('response_complete', {}).get('duration_ms')))} "
            f"{_f(_num(handler.get('duration_ms')), 8)} "
            f"{_f(_main_gap(phases, 'handler_complete', 'response_started'))} "
            f"{_f(_main_gap(phases, 'response_started', 'response_complete'))} "
            f"{_f(_main_gap(phases, 'snapshot_submitted', 'snapshot_entered'))} "
            f"{_f(_main_gap(phases, 'snapshot_entered', 'snapshot_exited'), 8)} "
            f"{_f(legs.get('negotiate'))}" + ("" if phases else "  [no matched trace]")
        )
        rows += 1
    if not rows:
        print("no runs with server logs found", file=sys.stderr)
        return 2
    print(
        "\nAll columns are ms. json includes body read; encode is handler return to ASGI headers; "
        "send ends at the final ASGI body handoff. '-' means unknown or not applicable."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="repeat_e2e.sh output directory")
    return _report(parser.parse_args(argv).batch)


if __name__ == "__main__":
    raise SystemExit(main())
