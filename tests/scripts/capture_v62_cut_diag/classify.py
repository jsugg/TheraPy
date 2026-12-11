"""Per-cut quantities against the host's realtime-monotonic offset O (pwa-035 §13).
Usage: classify.py click|release LOG...  -> one JSON row per log."""

# ruff: noqa: E741  (O is the offset named in the report)
import json
import os
import re
import statistics
import sys
from typing import Any, cast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import Stream, clock_at, load

O_DEFAULT = 1794911576246281


def header(text: str, key: str) -> str | None:
    m = re.search(rf"^{key}=(.*)$", text, re.M)
    return m.group(1) if m else None


def row(path: str, what: str) -> dict[str, Any]:
    text = open(path).read()
    diags, status, _ = load(path)
    out: dict[str, Any] = {
        "log": path.split("/")[-1],
        "status": status,
        "mem_mb": header(text, "MEM_AVAILABLE_MB"),
        "load": header(text, "LOADAVG"),
    }
    o = header(text, "HOST_OFFSET_US")
    O = int(o) if o else O_DEFAULT
    out["O_measured"] = o is not None
    if not diags or not diags[-1].get(what) or not diags[-1].get("ledger"):
        return {**out, "error": "no diag"}
    d = diags[-1]
    mark, led = d[what], d["ledger"]
    types = {"click": ("draft",), "release": ("release",)}[what]
    gs = [
        e
        for e in led["inputs"]
        if e["type"] in types
        and e["atUs"]
        and mark["t0"] - 1 <= e["atUs"] <= mark["t1"] + 1
    ]
    if not gs:
        return {**out, "error": "no gesture"}
    g = gs[0]
    cuts = [
        c
        for c in led["cuts"]
        if c["end"] is not None and (c["id"] == g["id"] or g["id"] in (c["ids"] or []))
    ]
    if not cuts:
        return {**out, "error": "no cut"}
    cut = cuts[0]
    src = max(
        {r["source"] for r in led["reads"]},
        key=lambda s: sum(r["source"] == s for r in led["reads"]),
    )
    st = Stream([r for r in led["reads"] if r["source"] == src])
    lo, up = clock_at(led["inputs"], cut["wall"])
    at, end = mark["at"], cut["end"]
    ramp_max = max((k for k in st.ramp if k <= 20_000), default=None)
    marker1 = st.marker.get(1)
    r_end = None
    if what == "click" and marker1 is not None:
        r_end = max(k for k, i in st.ramp.items() if i < marker1)
    obs: list[dict[str, Any]] = []
    for seen, prev, ct in d["render"]:
        k = round((ct - mark["startedAt"]) * 16_000)
        if k in st.ramp and (r_end is None or k <= r_end) and seen <= mark["t0"]:
            s = st.ramp[k]
            obs.append(
                {
                    "k": k,
                    "lat_seen": (st.stamp(s) + O - seen) / 1000,
                    "lat_prev": (st.stamp(s) + O - prev) / 1000,
                    "seen": seen,
                }
            )
    last = obs[-1] if obs else None
    ref = r_end if what == "click" else at
    s_ref = st.ramp.get(ref) if ref is not None else None
    out.update(
        {
            "cut": cut["type"],
            "end": end,
            "at": at,
            "R_end": r_end,
            "oracle_err": (r_end - at) if r_end is not None else None,
            "ramp_max": ramp_max,
            "past_ref": (end - 1 - s_ref) if s_ref is not None else None,
            "past_at": (end - 1 - st.ramp[at]) if at in st.ramp else None,
            "kept_last_ramp": -cast(int, st.value.get(end - 1))
            if st.value.get(end - 1, 0) < 0 and -cast(int, st.value.get(end - 1)) <= 20_000
            else None,
            "width_ms": (up - lo) / 1000,
            "O_minus_lower_ms": (O - lo) / 1000,
            "upper_minus_O_ms": (up - O) / 1000,
            "lat_seen_med_ms": statistics.median(o_["lat_seen"] for o_ in obs)
            if obs
            else None,
            "lat_seen_min_ms": min(o_["lat_seen"] for o_ in obs) if obs else None,
            "lat_seen_max_ms": max(o_["lat_seen"] for o_ in obs) if obs else None,
            "lat_last_ms": last["lat_seen"] if last else None,
            "last_k_minus_ref": (last["k"] - ref) if last and ref is not None else None,
            "click_minus_last_seen_ms": (mark["t0"] - last["seen"]) / 1000
            if last
            else None,
            "task_ms": (mark["t1"] - mark["t0"]) / 1000,
            "zeros_before_marker": (cast(int, marker1) - 1 - st.ramp[r_end])
            if r_end is not None
            else None,
            "render_obs": len(obs),
        }
    )
    # The frame holding the reference sample: its stamp step from the previous frame, less 10 ms.
    if s_ref is not None:
        reads = st.reads
        k = next(
            i for i, r in enumerate(reads) if r["first"] <= s_ref < r["first"] + r["n"]
        )
        steps = [
            (reads[j]["ts"] - reads[j - 1]["ts"]) / 1000 - reads[j - 1]["n"] / 16
            for j in range(max(1, k - 3), min(len(reads), k + 4))
        ]
        out["stamp_step_err_ms_near"] = [round(x, 2) for x in steps]
        out["ref_stamp_plus_O_minus_click_ms"] = (
            st.stamp(s_ref) + O - g["atUs"]
        ) / 1000
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    for p in sys.argv[2:]:
        print(json.dumps(row(p, what)))
