"""Seconds per likelihood at the truth, and the spread over seeds, for every filter and model."""
from models import *
T = 150
for name in sys.argv[1:]:
    e = {o: est(name, obc_filter="enkf", obc_method="news", obc_order=o) for o in (1, 2)}
    m = e[1].model
    th = np.array([m.params[m.param_names.index(n)] if n in m.param_names else m.Sigma_e[(m.exo_names.index(n.split()[-1]),) * 2] ** .5 for n in e[1].names], float)
    p = {o: problem(e[o], th) for o in (1, 2)}
    tr, Q, rows, ys = p[2]
    Y, B, rng = simulate(tr, rows, Q, 11, T)
    R = np.diag(0.01 * Y.var(axis=1)); Y = Y + np.sqrt(np.diag(R))[:, None] * rng.standard_normal(Y.shape)
    print(name, "binding", B.mean().round(3), "params", len(th), "obs", len(rows), flush=True)
    a = est(name, data=(Y + ys[:, None]).T, obc_filter="piecewise_kalman"); a._H0 = R.copy()
    for lab, f in [("piecewise", lambda s: a.log_likelihood(th)), ("enkf o2", lambda s: ll_enkf(*p[2][:1], rows, Y, R, Q, members=400, seed=s)),
                   ("pf o1", lambda s: ll_pf(p[1][0], p[1][2], Y, R, Q, 1000, s)), ("pf o2", lambda s: ll_pf(tr, rows, Y, R, Q, 1000, s))]:
        v, t = [], time.time()
        for s in range(3):
            try: v.append(f(s))
            except Exception as x: v.append(np.nan); print("   ", type(x).__name__, str(x)[:150])
        print("  %-10s ll %s  %.2f s each" % (lab, np.round(v, 2), (time.time() - t) / 3), flush=True)
