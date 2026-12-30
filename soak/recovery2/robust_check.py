"""pydyn.robust_std on the main case: robust_check.py MODEL METHODS OUT.  Keeps the pieces, so that settings can be compared."""
import json, subprocess, sys, pickle
from fit2 import *
from robust_std import robust_std
name, methods, out = sys.argv[1:4]
subprocess.run([sys.executable, "pick.py", "me1-1", f"/tmp/rc_{name}.jsonl"], check=True, stdout=subprocess.DEVNULL)
res = []


class E:
    """The study's problem (measurement error fixed, some parameters held) in natural units."""
    prior_restrictions = None
    def __init__(s, P): s.P, s.names = P, P.names; s.lb = np.array([1.0 if v in ABOVE1 else 0.0 for v in P.names]) + 1e-6; s.ub = np.array([.999 if v in UNIT else np.inf for v in P.names]); s.prior = type("p", (), dict(is_bayesian=False))
    def log_likelihood_contributions(s, th):
        l = s.P(to_x(s.names, th))
        if l is None: raise ValueError
        return l


for r in map(json.loads, open(f"/tmp/rc_{name}.jsonl")):
    if r["model"] == name and r["method"] in methods:
        P = Problem(name, r["dataset"], r["method"], "me1-1"); t = time.time()
        try:
            q = robust_std(E(P), np.array(r["estimate"]), quiet=True)
        except ValueError as ex:
            print(r["key"], ex, flush=True); continue
        res.append(dict(method=r["method"], dataset=r["dataset"], names=q.names, est=r["estimate"], truth=r["truth"], parts=q.parts, fit=q.fit, ev=q.eigenvalues, se_opg=r["se_opg"], s=time.time() - t, n=q.points))
        pickle.dump(res, open(out, "wb"))
