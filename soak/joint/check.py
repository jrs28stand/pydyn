"""Checks: the path equals pydyn's own transition; the gradient equals finite differences."""
import sys, time
from models import *
from rules import *


def borrow(k, bound=True, x0=None):
    e = enkf_est("borrow")
    d = design("borrow")
    data, var = observed("borrow", k, .01)
    P = Joint(lambda th: rules_bound(e, th, bound=bound), lambda x: to_th(d["names"], x), lambda th: th[4:7], x0 if x0 is not None else to_x(d["names"], d["truth"]), data, var, 3, 3)
    return P, e, np.array(d["truth"]), d["names"]


if __name__ == "__main__":
    P, e, th, names = borrow(1)
    rng = np.random.default_rng(0)
    v = np.concatenate([to_x(names, th), rng.standard_normal(P.dim - 7)])
    v[:7] += 0.05
    x = v[:7]
    got = P.path(v)
    r, U, X1, act, _ = got[1]
    tr, Q, rows, ys = problem(e, to_th(names, x)[0])
    # pydyn's transition over the sample, from the state after the presample
    from pydyn.enkf import SecondOrderTransition
    s = tr._second_order()
    x1, x2 = X1[0][:, None], r["m2"][:, None]
    for t in range(P.b):
        y1, y2 = s._step(x1, x2, U[t][:, None]); x1, x2 = y1[s.ist], y2[s.ist]
    tot = np.empty_like(y1); tot[s.ov] = y1 + y2
    X = tr._pack((y1, y2, None, np.zeros_like(y1), tot))
    Y = []
    for t in range(P.b, P.b + P.T):
        X, f = tr.step(X, U[t][:, None]); Y.append(X[rows, 0]); assert f is None or not f.any()
    mine = P.data - ys - got[0] * P.sd
    print("largest difference from pydyn's path", np.abs(np.array(Y) - mine).max(), "bound binding share", act[P.b:, 0].mean())
    lp, g = P.grad(v)
    worst = 0
    for i in list(range(7)) + list(rng.integers(7, P.dim, 25)):
        a = []
        for h in (1e-6, -1e-6):
            w = v.copy(); w[i] += h; a.append(P.logp(w)[0])
        fd = (a[0] - a[1]) / 2e-6
        worst = max(worst, abs(fd - g[i]) / (1 + abs(fd)))
    print("gradient, largest relative error", worst, "log density", lp)
    t = time.time()
    for _ in range(20): P.logp(v)
    t1 = time.time()
    for _ in range(20): P.path(v, r)
    t2 = time.time()
    for _ in range(20): P.grad(v)
    print("ms: density %.1f, path alone %.2f, gradient %.1f" % ((t1 - t) * 50, (t2 - t1) * 50, (time.time() - t2) * 50))
