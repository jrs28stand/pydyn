from models import *
import sys
FILES['nkm'] = REF / 'occest_nkm.mod'
for arg in sys.argv[1:]:
    name, *over = arg.split(',')
    over = dict((k, float(v)) for k, v in (x.split('=') for x in over)); m = model(FILES[name])
    for k, v in over.items():
        if k in m.exo_names:
            j = m.exo_names.index(k); m.Sigma_e[j, j] = v ** 2; continue
        m.params[m.param_names.index(k)] = v
    print(over); print(name, "variables", m.n_endo, "obs", m.varobs, "shocks", m.exo_names)
    S = {}
    for o in (1, 2):
        e = est(name, obc_filter="enkf", obc_method="news", obc_order=o)
        th = np.array([m.params[m.param_names.index(n)] if n in m.param_names else np.sqrt(m.Sigma_e[m.exo_names.index(n.split()[-1]),][m.exo_names.index(n.split()[-1])]) for n in e.names])
        t = time.time(); tr, Q, rows, ys = problem(e, th); t1 = time.time() - t
        rng = np.random.default_rng(3); L = en.sym_root(Q)
        U = L @ rng.standard_normal((400, L.shape[0], 20)); X = None
        X = tr.initial(en.Draws(en.settings(dict(members=20, draws="random", moment_matching=False, seed=1), "")))
        Y, B, fails = [], [], 0
        t = time.time()
        X = X * 0
        for s in range(400):
            Xn, f = tr.step(X, U[s])
            bad = np.zeros(20, bool) if f is None else np.asarray(f, bool)
            fails += bad.sum(); Xn[:, bad] = 0; X = Xn
            Y.append(X[rows].copy()); B.append(tr.binding[:, 0].copy())
        Y = np.array(Y)[50:]; S[o] = Y
        print(" order", o, "set-up %.2f s, 8000 steps %.1f s" % (t1, time.time() - t), "constrained share %.3f" % np.mean(B[50:]), "failed", fails, "sd", Y.std(axis=(0, 2)).round(3), "mean", Y.mean(axis=(0, 2)).round(3))
    print(" order 2 minus 1: rms / sd", (np.sqrt(((S[2] - S[1]) ** 2).mean(axis=(0, 2))) / S[2].std(axis=(0, 2))).round(3))
