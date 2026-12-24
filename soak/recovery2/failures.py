"""Where the ensemble filter has no likelihood AT THE TRUTH: every dataset, the default settings, and for the failing ones the
number of members without a solution by period (from a run allowed to carry on) and whether allowing the integer programme
(obc_milp_time_limit = 1 s; the default for this filter is none) gives a likelihood.  failures.py MODEL K"""
import sys
from models import *

name, K = sys.argv[1], int(sys.argv[2])
store = Store(DATA / "failures.jsonl")
for share in (0.01, 0.05):
    for k in range(1, K + 1):
        key = f"{name}|{share}|{k}"
        if store.done(key):
            continue
        levels, var = observed(name, k, share)
        rec = dict(pydyn="b0d228b")

        def go(extra, **settings):
            e = est(name, obc_filter="enkf", obc_method="news", obc_order=2, **extra)
            tr, Q, rows, ys = problem(e, truth(e))
            t = time.time()
            r = en.enkf_filter(tr, (levels - ys).T, np.diag(var), Q, en.settings(dict(members=400, **settings), ""), obs_rows=rows)
            return r, time.time() - t
        try:
            r, s = go({})
            rec.update(ok=True, ll=r.log_likelihood, failed_members=r.failed_members, seconds=s,
                       worst=max((n for _, n in r.failed_periods), default=0))
        except Exception as x:
            rec.update(ok=False, error=f"{type(x).__name__}: {x}"[:400])
            try:
                r, s = go({}, max_failures=0.999)
                rec.update(periods_over_20=[(t, n) for t, n in r.failed_periods if n > 20], failed_members=r.failed_members)
            except Exception as y:
                rec.update(carried_on=f"{type(y).__name__}: {y}"[:200])
            try:
                r, s = go(dict(obc_milp_time_limit=1.0))
                rec.update(milp=dict(ok=True, ll=r.log_likelihood, seconds=s, failed_members=r.failed_members))
            except Exception as y:
                rec.update(milp=dict(ok=False, error=f"{type(y).__name__}: {y}"[:200]))
        store.add(key, **rec)
        print(key, {a: b for a, b in rec.items() if a not in ("error",)}, flush=True)
