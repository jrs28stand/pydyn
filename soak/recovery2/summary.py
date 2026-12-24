"""One table of the pilot fits (data/fits.jsonl, pydyn main): python summary.py [model]"""
import json
import sys
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent / "data"
rows = {}
for line in (H / "fits.jsonl").read_text().splitlines():
    r = json.loads(line.replace("-Infinity", "null"))
    rows[r["key"]] = r
for k, r in rows.items():
    if len(sys.argv) > 1 and not k.startswith(sys.argv[1]):
        continue
    t, e = np.array(r["truth"]), np.array(r.get("estimate", []))
    q = np.abs(e / t - 1)
    q = np.where([n.startswith("me ") for n in r["names"]], np.nan, q)
    print(f"{k:40s} {r['ll'] - r['ll_truth']:12.2f} {r['evals']:6d} {r['seconds']:6.0f} {r.get('wall', 0):6.0f}  "
          f"{100 * np.nanmedian(q):5.1f} {100 * np.nanmax(q):7.1f} {r['names'][int(np.nanargmax(q))]}  coll {r.get('collapses', '-')}")
