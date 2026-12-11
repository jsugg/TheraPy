"""Release cut vs the ramp index at release (pwa-035 §13). Ramp values above 20000 are decoded from the marker map."""

# ruff: noqa: E741  (O is the offset named in the report)
import json
import os
import re
import sys
from typing import cast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import Stream, cut_row, load

for p in sys.argv[1:]:
    text = open(p).read()
    diags, status, _ = load(p)
    m = re.search(r"^HOST_OFFSET_US=(\d+)", text, re.M)
    O = int(cast(re.Match[str], m).group(1))
    load1 = float(cast(re.Match[str], re.search(r"^LOADAVG=(\S+)", text, re.M)).group(1))
    d = next((x for x in diags if x.get("release")), None)
    if not d:
        print(json.dumps({"log": p, "status": status, "error": "no release diag"}))
        continue
    r = cut_row(d, d["release"], {"publication", "sealed", "overlap"}, "release")
    led = d["ledger"]
    src = max(
        {x["source"] for x in led["reads"]},
        key=lambda s: sum(x["source"] == s for x in led["reads"]),
    )
    st = Stream([x for x in led["reads"] if x["source"] == src])
    at = r["oracle_at"]
    idx = st.ramp.get(at) if at <= 20000 else st.marker.get(at - 20000)
    row = {
        "log": p.split("/")[-1],
        "status": status,
        "load1": load1,
        "cut": r["cut_type"],
        "end_minus_at": r["last_kept_ramp"] - at if r["last_kept_ramp"] else None,
        "width_ms": r["width_us"] / 1000,
        "O_minus_lower_ms": (O - r["lower"]) / 1000,
        "upper_minus_O_ms": (r["upper"] - O) / 1000,
    }
    if idx is not None:
        row["lat_at_ms"] = (st.stamp(idx) + O - r["t0"]) / 1000
        row["slack_minus_lat_ms"] = row["O_minus_lower_ms"] - row["lat_at_ms"]
    mark = d["release"]
    lats: list[float] = []
    for seen, _prev, ct in d["render"]:
        k = round((ct - mark["startedAt"]) * 16_000)
        i = st.ramp.get(k) if k <= 20000 else st.marker.get(k - 20000)
        if i is not None:
            lats.append((st.stamp(i) + O - seen) / 1000)
    lats.sort()
    row["lat_seen_med_ms"] = lats[len(lats) // 2] if lats else None
    row["render_obs"] = len(lats)
    print(json.dumps(row))
