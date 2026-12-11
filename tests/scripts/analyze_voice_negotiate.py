#!/usr/bin/env -S uv run python
"""Aggregate AC-1 `voice.negotiate` server-leg gates from e2e server JSONL logs.

The four AC-1 final gates are defined in prose at
`.local/enhancements/AC-1-negotiate-latency-proposal.md` §3.5 and are not
computed anywhere else in the repo:

  1. `signaling` p99 <= 500ms AND `>500ms` rate < 2% across >=300 negotiates.
  2. `voice.negotiate_queued` never exceeds `_NEGOTIATE_QUEUE_REPORT_MS` (50.0).
  3. zero >=500ms `event_loop.stalled` attributions to `user_model._connect`,
     `language_choice.label_language`, or `importlib`.
  4. `signaling_foreign_loop_cpu` p90 < 50ms.

`voice.negotiate` is emitted by `runtime.negotiate()` with a `phase_ms` string
of `name=ms` pairs (queued, signaling, map, signaling_proc_cpu,
signaling_loop_cpu, signaling_foreign_loop_cpu, signaling_resumes). `signaling`
is the per-negotiate value of the `signaling` phase. `event_loop.stalled`
carries `duration_ms` and `stalled_in` (a `module.function:lineno` location).

Run after a gate/e2e lane has produced >=300 `voice.negotiate` records, e.g.::

    python tests/scripts/analyze_voice_negotiate.py .e2e-tmp/**/server.log

Glob expansion is done internally (the shell's `**` is unreliable across
platforms). Prints a PASS/FAIL verdict per gate and the raw distribution.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import cast

#: One decoded JSONL line. The emitter writes arbitrary event fields, so the
#: value type stays `object` and every read goes through a coercion helper.
type Record = dict[str, object]
#: The gate verdict: a flat mapping of gate field name to its computed value.
type Verdict = dict[str, object]

#: `_NEGOTIATE_QUEUE_REPORT_MS` in runtime.py — `voice.negotiate_queued` is only
#: emitted when `queued_ms >= this`, so the absence of the metric over >=300
#: negotiates is the gate-2 proof.
QUEUE_REPORT_MS = 50.0
MIN_NEGOTIATES = 300
SIGNALING_BUDGET_MS = 500.0
SIGNALING_OVER_RATE_MAX = 0.02
FOREIGN_LOOP_CPU_P90_MAX_MS = 50.0
STALL_ATRIB_BLOCKLIST = (
    "user_model._connect",
    "language_choice.label_language",
    "importlib",
)


def _percentile(values: Sequence[float], quantile: float) -> float:
    """Linear-interpolated percentile; empty raises (caller guards)."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of empty sequence")
    if quantile <= 0:
        return ordered[0]
    if quantile >= 1:
        return ordered[-1]
    index = quantile * (len(ordered) - 1)
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[int(index)]
    span = ordered[high] - ordered[low]
    return ordered[low] + (index - low) * span


def _parse_phase_ms(field: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for pair in field.split(","):
        if "=" not in pair:
            continue
        name, _, value = pair.partition("=")
        try:
            out[name.strip()] = float(value.strip())
        except ValueError:
            continue
    return out


def _as_float(value: object, default: float = 0.0) -> float:
    """Coerce a decoded JSON value to float; anything non-numeric is `default`."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _event_name(record: Record) -> str:
    name = record.get("event.name") or record.get("event_name")
    return name if isinstance(name, str) else ""


def _iter_records(log_paths: Iterable[Path]) -> Iterator[Record]:
    for path in log_paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if "voice.negotiate" not in line and "event_loop.stalled" not in line:
                continue
            try:
                decoded: object = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(decoded, dict):
                continue
            # `json.loads` widens to `Any`; the isinstance guard above is the
            # boundary check that makes this cast sound.
            record = cast(Record, decoded)
            if _event_name(record) in ("voice.negotiate", "event_loop.stalled"):
                yield record


def analyze(log_paths: Iterable[Path]) -> Verdict:
    """Compute the four AC-1 gates from the supplied server logs."""
    signaling: list[float] = []
    foreign_loop_cpu: list[float] = []
    queued_exceeded = 0
    queued_total = 0
    stalls_blocked: list[tuple[str, float, str]] = []
    stalls_ge_500 = 0

    for record in _iter_records(log_paths):
        name = _event_name(record)
        if name == "voice.negotiate":
            raw_phase = record.get("phase_ms", "")
            phase = _parse_phase_ms(raw_phase if isinstance(raw_phase, str) else "")
            if "signaling" in phase:
                signaling.append(phase["signaling"])
            if "signaling_foreign_loop_cpu" in phase:
                foreign_loop_cpu.append(phase["signaling_foreign_loop_cpu"])
            queued_total += 1
            queued = phase.get("queued", 0.0)
            if queued > QUEUE_REPORT_MS:
                queued_exceeded += 1
        elif name == "event_loop.stalled":
            duration = _as_float(record.get("duration_ms"))
            if duration >= 500.0:
                stalls_ge_500 += 1
                location = str(record.get("stalled_in", ""))
                if any(tok in location for tok in STALL_ATRIB_BLOCKLIST):
                    stalls_blocked.append((location, duration, "blocklisted"))

    n = len(signaling)
    verdict: Verdict = {"n_negotiates": n}

    # Gate 1: signaling p99 + >500ms rate
    if n >= 1:
        p99 = _percentile(signaling, 0.99)
        over = sum(1 for v in signaling if v > SIGNALING_BUDGET_MS)
        over_rate = over / n
        verdict["gate1_signaling_p99_ms"] = round(p99, 2)
        verdict["gate1_signaling_over_500_count"] = over
        verdict["gate1_signaling_over_500_rate"] = round(over_rate, 4)
        verdict["gate1_pass"] = (
            p99 <= SIGNALING_BUDGET_MS
            and over_rate < SIGNALING_OVER_RATE_MAX
            and n >= MIN_NEGOTIATES
        )
    else:
        verdict["gate1_pass"] = False

    # Gate 2: queued never exceeds report threshold
    verdict["gate2_queued_exceeded"] = queued_exceeded
    verdict["gate2_queued_total"] = queued_total
    verdict["gate2_pass"] = queued_exceeded == 0 and queued_total >= MIN_NEGOTIATES

    # Gate 3: zero >=500ms stalls on blocklisted locations
    verdict["gate3_stalls_ge_500"] = stalls_ge_500
    verdict["gate3_blocklisted_stalls"] = len(stalls_blocked)
    verdict["gate3_blocklisted_detail"] = stalls_blocked[:10]
    verdict["gate3_pass"] = len(stalls_blocked) == 0

    # Gate 4: signaling_foreign_loop_cpu p90
    if foreign_loop_cpu:
        p90 = _percentile(foreign_loop_cpu, 0.90)
        verdict["gate4_foreign_loop_cpu_p90_ms"] = round(p90, 2)
        verdict["gate4_pass"] = p90 < FOREIGN_LOOP_CPU_P90_MAX_MS
    else:
        verdict["gate4_pass"] = False

    verdict["all_pass"] = all(
        verdict.get(f"gate{i}_pass", False) for i in (1, 2, 3, 4)
    )
    return verdict


def _expand_globs(patterns: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        if any(ch in pattern for ch in "*?["):
            paths.extend(sorted(Path().glob(pattern)))
        else:
            paths.append(Path(pattern))
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "logs",
        nargs="+",
        help="server JSONL log paths or globs (.e2e-tmp/**/server.log)",
    )
    args = parser.parse_args(argv)

    log_paths = _expand_globs(args.logs)
    if not log_paths:
        print("no log files matched", file=sys.stderr)
        return 2

    verdict = analyze(log_paths)
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0 if verdict["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
