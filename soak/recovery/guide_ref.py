"""The reference again, with the remedy of guide.py, at the parameter vectors of study 1 where guide_scan.py found periods
without a guide (and at the truth of the same cells).  Writes to guide_scan.jsonl."""
import sys

from common import *
from guide import load
import study1

store = Store(HERE / "guide_scan.jsonl")
fixed = load(True, "pf_ref")
bad = {}
for r in list(store.rows.values()):
    cell, _, i = r["key"].rpartition("|")
    if not r["key"].startswith(("fit|", "ref|")) and r.get("periods"):
        bad.setdefault(cell, []).append(int(i))


def grab(cell, probs, meta, **kw):
    if cell not in bad:
        return
    for i in [0] + bad[cell]:
        tr, rows, Y, R, Q, _ = probs[i]
        for s in (71, 72):
            key = f"ref|{cell}|{i}|{s}"
            if store.done(key):
                continue
            fixed.UNGUIDED.clear()
            r = fixed.regime_particle_filter(tr, Y, R, Q, 4000, s, obs_rows=rows)
            store.add(key, cell=cell, theta=i, seed=s, ll=r.log_likelihood, ess_min=float(r.ess.min() / 4000),
                      unguided=max(w for _, w, _ in fixed.UNGUIDED))
            print(key, round(r.log_likelihood, 3), "ess min/N %.3f" % (r.ess.min() / 4000), flush=True)


study1.run_cell = grab
bad["regime|o2|freq|d0|me0.01|regime"] = [4]
for cell in bad:
    tag, o, freq, d, me, form = cell.split("|")
    study1.nkm_cells(int(o[1:]), freq, int(d[1:]), float(me[2:]), form=form, tag=tag)
