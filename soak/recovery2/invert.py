"""Can the states be recovered from the data?  With as many shocks as observables and little measurement error, an error in
a particle's state is carried on by  M = F - G (d y/d u)^-1 (d y/d x)  (shocks chosen to fit the data).  A root of M outside
the unit circle: errors grow (the model is not invertible there).  First order: without the bound from the decision rule;
in a spell at the bound from finite differences of the model with the bound."""
from models import *

FILES.update(LEVELS)
for name in FILES:
    e = enkf_est(name, 1)
    tr, Q, rows, ys = problem(e, truth(e))
    h = tr.h
    od = np.argsort(h.ov)[np.asarray(rows) - (tr.blocks - 1) * tr.n]
    F, G, Z, Zu = h.ghxs, h.ghus, h.ghx[od], h.ghu[od]
    ev = np.linalg.eigvals(F - G @ np.linalg.solve(Zu, Z))
    print(name, "no bound: largest roots of M", np.round(np.sort(np.abs(ev))[::-1][:4], 3))
    # in a spell: Jacobians of the model with the bound, at a simulated state where it binds in this and the next period
    rng = np.random.default_rng(5)
    L = en.sym_root(Q)
    X = tr.initial(en.Draws(en.settings(dict(members=20, draws="random", moment_matching=False, seed=1), "")))[:, :1]
    X, run = X * 0, 0
    for t in range(20000):
        u = L @ rng.standard_normal((len(L), 1))
        Xn, f = tr.step(X, u)
        if f is not None and f.any():
            continue
        b = bool(tr.binding[0, 0])
        deep = (b if name != "borrow" else not b)
        run = run + 1 if deep else 0
        if run >= 4:
            break
        X = Xn
    n, m = X.shape[0], len(L)
    eps = 1e-7
    base = tr.step(X, u)[0][:, 0]
    Fx = np.column_stack([(tr.step(X + eps * np.eye(n)[:, [i]], u)[0][:, 0] - base) / eps for i in range(n)])
    Gu = np.column_stack([(tr.step(X, u + eps * np.eye(m)[:, [i]])[0][:, 0] - base) / eps for i in range(m)])
    M = Fx - Gu @ np.linalg.solve(Gu[rows], Fx[rows])
    ev = np.linalg.eigvals(M)
    print(name, "in a spell (%s): largest roots" % ("limit slack" if name == "borrow" else "at the bound"), np.round(np.sort(np.abs(ev))[::-1][:4], 3), "found" if run >= 4 else "NO spell found")
