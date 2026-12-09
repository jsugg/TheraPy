"""Frames, clock evidence and render polls around one cut. Usage: detail.py LOG [click|release]"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import Stream, clock_at, load

path, what = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "click")
diags, status, _ = load(path)
d = diags[-1]
mark = d[what]
led = d["ledger"]
src = max(
    {r["source"] for r in led["reads"]},
    key=lambda s: sum(r["source"] == s for r in led["reads"]),
)
reads = [r for r in led["reads"] if r["source"] == src]
st = Stream(reads)
g = [
    e
    for e in led["inputs"]
    if e["type"] in ("draft", "release")
    and e["atUs"]
    and mark["t0"] - 1 <= e["atUs"] <= mark["t1"] + 1
][0]
cut = [c for c in led["cuts"] if c["id"] == g["id"] or g["id"] in (c["ids"] or [])][0]
lo, up = clock_at(led["inputs"], cut["wall"])
print(
    "status",
    status,
    "src",
    src,
    "gesture",
    g["type"],
    "cut",
    cut["type"],
    "end",
    cut["end"],
    "first",
    cut["first"],
)
print(
    "evidence",
    [
        (e["lowerUs"] - lo, e["upperUs"] - lo, round((e["wall"] - g["atUs"]) / 1000, 1))
        for e in led["inputs"]
        if e["type"] == "evidence"
    ],
)
print(
    "click(page)",
    g["atUs"],
    "native target",
    g["atUs"] - lo,
    "t0..t1 ms",
    (mark["t1"] - mark["t0"]) / 1000,
    "at",
    mark["at"],
)
tgt = g["atUs"] - lo
for r in reads:
    if abs(r["first"] - cut["end"]) <= 800:
        vals = [st.value.get(r["first"]), st.value.get(r["first"] + r["n"] - 1)]
        print(
            f"  frame first={r['first']} n={r['n']} ts-target={(r['ts'] - tgt) / 1000:.2f}ms wall-click={(r['wall'] - g['atUs']) / 1000:.1f}ms ts_end-prevts={(r['ts'] - prev) / 1000 if (prev := globals().get('_p')) else 0:.2f} vals={vals}"
        )
        globals()["_p"] = r["ts"]
print("renders near click (seen-click ms, ramp k, hi-offset-lower ms):")
for seen, _prev, ct in d["render"]:
    k = round((ct - mark["startedAt"]) * 16000)
    if abs(seen - g["atUs"]) < 40_000:
        s = st.ramp.get(k)
        hi = (seen - st.stamp(s) - lo) / 1000 if s is not None else None
        print(f"  {(seen - g['atUs']) / 1000:7.1f} k={k} idx={s} hi-lower={hi}")
