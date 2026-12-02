"""Controlled scan at the base NKM calibration: only inomlb moved, so that the steady-state gap inomnot - inomlb takes a given value; the same
shocks (20 periods, shock scale 1 and 2.3) at order 1 and order 2 (regime formulation, horizon 40 and 160), with the risky-mean gap."""
import sys, warnings, time
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nkm_o2_common import *
from pydyn.obc_ho import HigherOrderNews
m = part_d2.load("nkm_est")
base = np.array(m.params, float)
rng = np.random.default_rng(1)
sd = np.sqrt(np.diag(np.array(m.Sigma_e, float)))
Z = rng.standard_normal((20, m.n_exo))
names = list(m.endo_names); k = names.index("inomnot")
def risky_gap(h, lb):
    I = np.eye(len(h.ist)); m2s = np.linalg.solve(I - h.ghx[h.ist], h.c2[h.ist]); m2 = h.ghx @ m2s + h.c2
    tot = np.empty(h.n); tot[h.ov] = m2
    return h.ob.ys[k] + tot[k] - lb
print("gap_ss(bp)  gap_risky(bp) | sscale -> o1 h40 / o2 h40 / o2 h160")
for g in [0.0080, 0.0040, 0.0020, 0.0010, 0.0005, 0.0003, 0.0001, 0.0, -0.0005, -0.002]:
    p = base.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ss = HigherOrderNews(m, params=p, order=1).ob.ys[k]
        p[m._ip["inomlb"]] = ss - g
        out = []
        for sc in (1.0, 2.3):
            S = Z * sd * sc
            row = []
            for kw in (dict(order=1), dict(order=2), dict(order=2, horizon=160, check_ahead=160)):
                try:
                    h = HigherOrderNews(m, params=p, **kw)
                    t = time.time(); 
                    import signal; signal.alarm(20)
                    h.simulate(S); signal.alarm(0); row.append("ok")
                except BaseException as e:
                    signal.alarm(0); row.append(getattr(e, "status", type(e).__name__)[:12])
            out.append(f"{sc}: " + " / ".join(row))
        h2 = HigherOrderNews(m, params=p, order=2)
        print("%8.1f  %8.1f | " % (g * 1e4, risky_gap(h2, p[m._ip["inomlb"]]) * 1e4) + "  ||  ".join(out), flush=True)
