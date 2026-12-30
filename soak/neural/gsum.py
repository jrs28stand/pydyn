import json
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
def read(f): return [json.loads(l.replace("-Infinity", "null").replace("NaN", "null").replace("Infinity", "null")) for l in open(f)]
for lab, f in (("data from the GRID solution, NETWORK in the ensemble filter", H / "data/study_net/fits.jsonl"), ("data from the GRID solution", H / "data/study/fits.jsonl"), ("data from pydyn's own order-2 solution (the study)", H.parent / "recovery2/data/fits.jsonl")):
    if not f.exists(): continue
    print(lab)
    for m in "bed":
        best = {}
        for r in read(f):
            if r["model"] == "borrow" and r["method"] == m and r["case"] == "me1-1" and r.get("estimate") and r.get("ll") is not None and (r["variant"] in ("base", "truth", "from-e") if m == "b" else r["variant"] == ("base" if m == "e" else "from-e-polish")):
                if r["dataset"] not in best or r["ll"] > best[r["dataset"]]["ll"]: best[r["dataset"]] = r
        if not best: continue
        E = np.array([r["estimate"] for r in best.values()]) / np.array(r["truth"]); nm = r["names"]
        gap = [r["ll"] - r["ll_truth"] for r in best.values() if r.get("ll_truth") is not None]
        cov = [abs(np.array(r["estimate"]) - np.array(r["truth"])) < 1.96 * np.array([np.nan if s is None else s for s in r["se_opg"]], float) for r in best.values()]
        print(f" {m} ({len(E)} sets) median estimate / truth:", " ".join(f"{a} {v:.2f}" for a, v in zip(nm, np.median(E, 0))), "| typical error %.0f%%" % (100 * np.median(abs(E - 1))), "| rmse GAMMAC %.0f%%" % (100 * np.sqrt(((E[:, 0] - 1) ** 2).mean())),
              "| ll above truth %.0f" % np.median(gap), "| coverage %.2f" % np.mean(cov))
