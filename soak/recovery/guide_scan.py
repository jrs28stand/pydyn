"""Where does the particle filter's guide fail?  Periods in which more than half of the particle weight has no guide (both
searches given up), with 200 particles: ``cells`` = every parameter vector of every study 1 cell run with the particle
filter as reference; ``fits`` = the estimates of study 2's particle fits (c, d).  Resumable: guide_scan.jsonl."""
import json
import sys

from common import *
from guide import load

store = Store(HERE / "guide_scan.jsonl")
plain = load(False, "pf_scan")


def scan(key, tr, rows, Y, R, Q, **meta):
    plain.UNGUIDED.clear()
    try:
        r = plain.regime_particle_filter(tr, Y, R, Q, 200, 5, obs_rows=rows)
    except Exception as exc:
        store.add(key, error=f"{type(exc).__name__}: {exc}", **meta)
        return
    bad = [(t, round(w, 2)) for t, w, _ in plain.UNGUIDED if w > 0.5]
    store.add(key, periods=bad, ess_min=float(r.ess.min() / 200), ll=r.log_likelihood, failed=r.failed_members, **meta)
    if bad:
        print(key, bad, "ess min/N %.3f" % (r.ess.min() / 200), flush=True)


def cells():
    import study1
    seen = []

    def grab(cell, probs, meta, **kw):
        for i, (tr, rows, Y, R, Q, _) in enumerate(probs):
            if not store.done(f"{cell}|{i}"):
                scan(f"{cell}|{i}", tr, rows, Y, R, Q, **meta)
        seen.append(cell)
        print("scanned", cell, flush=True)
    study1.run_cell = grab
    for d in range(3):
        for share in (0.01, 0.05):
            for order in (1, 2):
                for freq in ("rare", "freq"):
                    study1.nkm_cells(order, freq, d, share)
                study1.bf_cells(order, d, share)


def fits():
    from fit import Setup, K
    S = Setup()
    done = Store(HERE / "fits.jsonl").rows
    for r in list(done.values()):
        key = f"fit|{r['key']}"
        if r["method"] not in "cd" or "estimate" not in r or store.done(key):
            continue
        Y, B, R, ys = S.data(r["design"], r["dataset"], r["variant"] == "gaps")
        th = np.array(S_truth(r["design"]))
        th[K] = r["estimate"]
        tr, Q, rows, _ = nkm_problem(S.e[1 if r["method"] == "c" else 2], th)
        scan(key, tr, rows, Y, R, Q, method=r["method"], design=r["design"], dataset=r["dataset"])


from design import truth as S_truth

if __name__ == "__main__":
    {"cells": cells, "fits": fits}[sys.argv[1]]()
