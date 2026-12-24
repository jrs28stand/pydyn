"""One table of the fits of both ports: python summary.py [model]"""
import json
import sys
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent / "data"
for f in ("pilot_fits.jsonl", "pilot_fits_jl.jsonl", "fits.jsonl", "fits_jl.jsonl"):
    if not (H / f).exists():
        continue
    rows = {}
    for line in (H / f).read_text().splitlines():
        r = json.loads(line.replace("-Infinity", "null"))
        rows[r["key"]] = r
    for k, r in rows.items():
        if len(sys.argv) > 1 and not k.startswith(sys.argv[1]):
            continue
        t, e = np.array(r["truth"]), np.array(r.get("estimate", []))
        se = np.array([np.nan if x is None else x for x in r.get("se_opg", [])], float)
        z = np.abs(e - t) / se if len(e) else np.array([])
        print(f"{f[:-6]:9s} {k:28s} {r['status'][:22]:22s} ll-truth {r['ll'] - r['ll_truth']:8.2f} evals {r['evals']:5d} s {r['seconds']:5.0f}  "
              f"|est/truth-1| median {100 * np.median(np.abs(e / t - 1)):5.1f}% max {100 * np.max(np.abs(e / t - 1)):6.1f}% ({r['names'][int(np.argmax(np.abs(e / t - 1)))]})"
              f"  |z| max {np.nanmax(z):5.1f}")
