"""The 5% rule on sw, dataset 1, truth, order 2: single filters of 1,000 against groups of four.  sw5.py GROUPS"""
import sys
from fit2 import *

P = Problem("sw", 1, "d", "me1-1")
P.key = "sw5"
th, R = P.split(to_x(P.names, P.truth))
tr, Q, rows, ys = problem(P.e, th)
Y = (P.levels - ys).T
ref = en.enkf_filter(tr, Y, R, Q, en.settings(dict(members=MEMBERS), ""), obs_rows=rows).log_likelihood
for g in range(int(sys.argv[1])):
    one = []
    for j in range(4):
        r = regime_particle_filter(tr, Y, R, Q, 1000, P.seed + 100 * g + j, obs_rows=rows)
        one.append(dict(ll=float(np.sum(r.lik)), worst=max((n for _, n in r.failed_periods), default=0)))
    ok = [o["ll"] for o in one if o["worst"] <= 50]
    mean = None if not ok else float(np.logaddexp.reduce(ok) - np.log(4))
    rec = dict(group=g, filters=one, failed=4 - len(ok), mean4=mean, ensemble=float(ref), pydyn=PYDYN)
    print(json.dumps(rec), flush=True)
    open(DATA / "sw5.jsonl", "a").write(json.dumps(rec) + "\n")
