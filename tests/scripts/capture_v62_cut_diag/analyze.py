"""Classify processor cuts from CUT_DIAG lines (pwa-035 §13). Usage: analyze.py LOG..."""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from typing import Any, cast

type Json = dict[str, Any]

MARKER_BASE = 20_000


def load(path: str) -> tuple[list[Json], str, Json | None]:
    text = open(path).read()
    diags: list[Json] = [json.loads(m) for m in re.findall(r"CUT_DIAG (\{.*\})$", text, re.M)]
    status = (
        "FAILED"
        if re.search(r"^FAILED ", text, re.M)
        else ("PASSED" if re.search(r" passed", text) else "ERROR")
    )
    successor = re.search(r"SUCCESSOR (\{.*\})$", text, re.M)
    return diags, status, (json.loads(successor.group(1)) if successor else None)


class Stream:
    def __init__(self, reads: list[Json]) -> None:
        self.reads = reads
        self.rate: float = reads[0]["rate"]
        self.ramp: dict[int, int] = {}
        self.marker: dict[int, int] = {}
        self.value: dict[int, Any] = {}
        for r in reads:
            for off, v, n, step in cast(list[Any], r["runs"] or []):
                for j in range(n):
                    idx = r["first"] + off + j
                    val = v + step * j
                    self.value[idx] = val
                    if val < 0 and -val <= MARKER_BASE:
                        self.ramp.setdefault(-val, idx)
                    elif val < -MARKER_BASE:
                        self.marker.setdefault(-val - MARKER_BASE, idx)

    def frame(self, idx: int) -> Json | None:
        for r in self.reads:
            if r["first"] <= idx < r["first"] + r["n"]:
                return r
        return None

    def stamp(self, idx: int) -> Any:
        r = self.frame(idx)
        return None if r is None else r["ts"] + (idx - r["first"]) * 1e6 / self.rate

    def sample_at(self, native_us: float) -> int:
        """turn-ledger.js sampleAt(…, Math.ceil) over this source's anchors."""
        reads = self.reads
        for i, r in enumerate(reads):
            index = r["first"] + math.ceil((native_us - r["ts"]) * self.rate / 1e6)
            nxt = reads[i + 1]["first"] if i + 1 < len(reads) else math.inf
            if index < nxt:
                return index if i == 0 else max(index, r["first"])
        return reads[-1]["first"] + reads[-1]["n"]

    def anchor_for(self, native_us: float) -> Json:
        reads = self.reads
        for i, r in enumerate(reads):
            index = r["first"] + math.ceil((native_us - r["ts"]) * self.rate / 1e6)
            nxt = reads[i + 1]["first"] if i + 1 < len(reads) else math.inf
            if index < nxt:
                return r
        return reads[-1]


def clock_at(inputs: list[Json], wall: float) -> tuple[float, float]:
    lower, upper = -math.inf, math.inf
    for e in inputs:
        if e["type"] == "evidence" and e["wall"] <= wall:
            lower, upper = max(lower, e["lowerUs"]), min(upper, e["upperUs"])
    return lower, upper


def residuals(
    stream: Stream, around_idx: int | None, span: int = 50
) -> tuple[list[float], list[float], float | None]:
    """Each frame's timestamp less the sample clock's prediction from the source's first frame."""
    r0 = stream.reads[0]
    out = [
        r["ts"] - (r0["ts"] + (r["first"] - r0["first"]) * 1e6 / stream.rate)
        for r in stream.reads
    ]
    k = next(
        (
            i
            for i, r in enumerate(stream.reads)
            if r["first"] <= around_idx < r["first"] + r["n"]
        ),
        None,
    )
    near = out[max(0, k - span) : k + span] if k is not None else []
    return out, near, (out[k] if k is not None else None)


def true_offsets(stream: Stream, mark: Json, changes: list[Any]) -> list[Json]:
    """For each observed render of the ramp: page time it was seen rendered less the stamp of its
    last sample. `hi` uses the poll that saw it (an upper bound of the true offset)."""
    rows: list[Json] = []
    for seen, prev, ct in changes:
        k = round((ct - mark["startedAt"]) * 16_000)
        if 1 <= k <= mark["at"] and k in stream.ramp:
            s = stream.stamp(stream.ramp[k])
            rows.append(
                {
                    "k": k,
                    "hi": seen - s,
                    "lo": prev - s,
                    "gap": seen - prev,
                    "seen": seen,
                }
            )
    return rows


def cut_row(diag: Json, mark: Json, kind_of_cut: set[str], turn_type: str) -> Json:
    led: Json = diag["ledger"]
    inputs: list[Json] = led["inputs"]
    gesture = [
        e
        for e in inputs
        if e["type"] == turn_type
        and e["atUs"] is not None
        and mark["t0"] - 1 <= e["atUs"] <= mark["t1"] + 1
    ]
    if not gesture:
        return {"error": f"no {turn_type} input in the mark's task"}
    g = gesture[0]
    cuts = [
        c
        for c in led["cuts"]
        if c["type"] in kind_of_cut
        and (c["id"] == g["id"] or g["id"] in (c["ids"] or []))
    ]
    if not cuts:
        return {"error": "no cut", "id": g["id"]}
    cut = cuts[0]
    source = (
        next(e["source"] for e in inputs if e["type"] == "arm" and e["id"] == g["id"])
        if any(
            e["type"] == "arm" and e["id"] == g["id"] and e["source"] is not None
            for e in inputs
        )
        else None
    )
    reads = [r for r in led["reads"] if source is None or r["source"] == source]
    if source is None:
        sources = {r["source"] for r in led["reads"]}
        reads = [
            r
            for r in led["reads"]
            if r["source"]
            == max(sources, key=lambda s: sum(x["source"] == s for x in led["reads"]))
        ]
    stream = Stream(reads)
    lower, upper = clock_at(inputs, cut["wall"])
    at = mark["at"]
    s_at = stream.ramp.get(at)
    end = cut["end"]
    calc = stream.sample_at(g["atUs"] - lower)
    anchor = stream.anchor_for(g["atUs"] - lower)
    stamp_at = stream.stamp(s_at) if s_at is not None else None
    last_kept = stream.value.get(end - 1) if end is not None else None
    marker1 = stream.marker.get(1)
    r_end = stream.value.get(marker1 - 1) if marker1 is not None else None
    r_end_ramp = (
        -r_end if (r_end is not None and r_end < 0) else max(stream.ramp, default=None)
    )
    s_rend = stream.ramp.get(r_end_ramp) if r_end_ramp else None
    stamp_rend = stream.stamp(s_rend) if s_rend is not None else None
    rows = true_offsets(stream, mark, diag["render"])
    before = [r for r in rows if r["seen"] <= mark["t0"]]
    near_rows = [r for r in rows if abs(r["seen"] - mark["t0"]) <= 50_000]
    _, near, here = residuals(stream, s_at if s_at is not None else end)
    arrivals = [r["wall"] - (r["ts"] + r["n"] * 1e6 / stream.rate) for r in reads]
    return {
        "id": g["id"],
        "cut_type": cut["type"],
        "continuity": cut["continuity"],
        "lower": lower,
        "upper": upper,
        "width_us": upper - lower,
        "evidence_events": sum(e["type"] == "evidence" for e in inputs),
        "click_us": g["atUs"],
        "t0": mark["t0"],
        "t1": mark["t1"],
        "oracle_at": at,
        "currentTime": mark["currentTime"],
        "startedAt": mark["startedAt"],
        "output": mark["output"],
        "baseLatency": mark["baseLatency"],
        "end": end,
        "end_recomputed": calc,
        "anchor_ts": anchor["ts"],
        "anchor_first": anchor["first"],
        "anchor_value0": stream.value.get(anchor["first"]),
        "last_kept_value": last_kept,
        "last_kept_ramp": -last_kept
        if last_kept is not None and last_kept < 0
        else last_kept,
        "S_at": s_at,
        "stamp_at": stamp_at,
        "past_at_samples": (cast(int, end) - 1 - s_at) if s_at is not None else None,
        "needed_lower_max_us": (g["atUs"] - stamp_at) if stamp_at is not None else None,
        "lower_minus_needed_us": (lower - (g["atUs"] - stamp_at))
        if stamp_at is not None
        else None,
        "ramp_end_in_stream": (-r_end if r_end is not None and r_end < 0 else r_end),
        "R_end": r_end_ramp,
        "past_R_end_samples": (cast(int, end) - 1 - s_rend) if s_rend is not None else None,
        "lower_minus_needed_R_end_us": (lower - (g["atUs"] - stamp_rend))
        if stamp_rend is not None
        else None,
        "oracle_error": ((-r_end) - at) if (r_end is not None and r_end < 0) else None,
        "marker1_index": marker1,
        "true_offset_hi_min": min((r["hi"] for r in rows), default=None),
        "true_offset_hi_max": max((r["hi"] for r in rows), default=None),
        "true_offset_lo_max": max((r["lo"] for r in rows), default=None),
        "true_hi_min_minus_lower": (min(r["hi"] for r in rows) - lower)
        if rows
        else None,
        "near_hi_minus_lower_minmax": [
            min(r["hi"] for r in near_rows) - lower,
            max(r["hi"] for r in near_rows) - lower,
        ]
        if near_rows
        else None,
        "ramp_max_in_stream": max(stream.ramp, default=None),
        "zeros_between_ramp_and_marker": (marker1 - 1 - s_at)
        if (marker1 is not None and s_at is not None)
        else None,
        "last_hi_minus_lower": (before[-1]["hi"] - lower) if before else None,
        "click_minus_last_render_seen_us": (mark["t0"] - before[-1]["seen"])
        if before
        else None,
        "last_render_k_minus_at": (before[-1]["k"] - at) if before else None,
        "true_offset_last_before_click_hi": before[-1]["hi"] if before else None,
        "poll_gap_max_us": max((r["gap"] for r in rows), default=None),
        "render_observations": len(rows),
        "ts_residual_here_us": here,
        "ts_residual_near_minmax_us": [min(near), max(near)] if near else None,
        "arrival_minus_stamp_us": [
            min(arrivals),
            statistics.median(arrivals),
            max(arrivals),
        ],
    }


def main(paths: list[str]) -> None:
    out: list[Json] = []
    for p in paths:
        diags, status, _ = load(p)
        for d in diags:
            if d["ledger"] is None:
                out.append({"log": p, "status": status, "error": "no ledger diag"})
                continue
            if d.get("click"):
                row = cut_row(d, d["click"], {"draft", "overlap"}, "draft")
                out.append({"log": p, "status": status, "what": "click", **row})
            if d.get("release"):
                row = cut_row(
                    d, d["release"], {"publication", "sealed", "overlap"}, "release"
                )
                out.append({"log": p, "status": status, "what": "release", **row})
    for row in out:
        print(json.dumps(row))


if __name__ == "__main__":
    main(sys.argv[1:])
