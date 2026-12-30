"""Global solution of borrow.mod on a grid (endogenous grid method, Gauss-Hermite expectations): the reference.
State: cash x = y - R b(-1) + sv ev, log y, log m.  Choice b <= M m y, c = x + b.  Tables c(x; ly, lm), linear in x between the
endogenous nodes, bilinear in (ly, lm)."""
import numpy as np
from numba import njit, prange

R, BETA = 1.05, 0.93
TRUE = dict(GAMMAC=2.0, RHO=.9, RHOM=.7, M=1.0, su=.03, sv=.01, sm=.02)


@njit(cache=True)
def interp(xg, cg, x):
    """c at x: binding branch below the first node (c = x + limit is exact there: slope 1), extrapolation above the last."""
    n = xg.size
    if x <= xg[0]:
        return cg[0] + (x - xg[0])
    i = min(max(np.searchsorted(xg, x) - 1, 0), n - 2)
    return cg[i] + (cg[i + 1] - cg[i]) * (x - xg[i]) / (xg[i + 1] - xg[i])


@njit(cache=True)
def policy(X, Cg, lyg, lmg, x, ly, lm):
    dy, dm = lyg[1] - lyg[0], lmg[1] - lmg[0]
    i = min(max(int((ly - lyg[0]) / dy), 0), lyg.size - 2)
    j = min(max(int((lm - lmg[0]) / dm), 0), lmg.size - 2)
    a, b = (ly - lyg[i]) / dy, (lm - lmg[j]) / dm
    return ((1 - a) * (1 - b) * interp(X[i, j], Cg[i, j], x) + a * (1 - b) * interp(X[i + 1, j], Cg[i + 1, j], x)
            + (1 - a) * b * interp(X[i, j + 1], Cg[i, j + 1], x) + a * b * interp(X[i + 1, j + 1], Cg[i + 1, j + 1], x))


@njit(cache=True, parallel=True)
def update(X, Cg, lyg, lmg, sav, p, eu, wu, ev, wv, em, wm):
    g, rho, rhom, M, su, sv, sm = p
    Xn, Cn = np.empty_like(X), np.empty_like(Cg)
    for i in prange(lyg.size):
        for j in range(lmg.size):
            lim = M * np.exp(lmg[j] + lyg[i])
            for k in range(sav.size):
                b = lim - sav[k]
                s = 0.0
                for q in range(eu.size):
                    ly = rho * lyg[i] + su * eu[q]
                    for r in range(em.size):
                        lm = rhom * lmg[j] + sm * em[r]
                        for v in range(ev.size):
                            c = policy(X, Cg, lyg, lmg, np.exp(ly) - R * b + sv * ev[v], ly, lm)
                            s += wu[q] * wm[r] * wv[v] * max(c, 1e-6) ** (-g)
                Cn[i, j, k] = (BETA * R * s) ** (-1 / g)
                Xn[i, j, k] = Cn[i, j, k] - b
    return Xn, Cn


def gh(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def solve(p, ny=31, nm=21, ns=120, smax=1.5, width=4.5, nq=(9, 5, 7), tol=1e-9, verbose=False):
    p = np.array([p[k] for k in TRUE]) if isinstance(p, dict) else np.asarray(p, float)
    g, rho, rhom, M, su, sv, sm = p
    lyg = np.linspace(-1, 1, ny) * width * su / np.sqrt(1 - rho ** 2)
    lmg = np.linspace(-1, 1, nm) * width * sm / np.sqrt(1 - rhom ** 2)
    sav = smax * np.linspace(0, 1, ns) ** 2.5                         # distance from the limit
    lim = M * np.exp(lyg[:, None] + lmg[None, :])[:, :, None]
    Cg = np.broadcast_to(np.maximum(.9 + .05 * sav, .1), (ny, nm, ns)).copy()
    X = Cg - (lim - sav)
    q = [a for n in nq for a in gh(n)]
    for it in range(3000):
        Xn, Cn = update(X, Cg, lyg, lmg, sav, p, *q)
        d = max(np.abs(Cn - Cg).max(), np.abs(Xn - X).max())
        X, Cg = Xn, Cn
        if d < tol:
            break
    if verbose:
        print("iterations", it, "change", d)
    return X, Cg, lyg, lmg


@njit(cache=True)
def simulate(X, Cg, lyg, lmg, p, E, b0):
    """E (T, 3): eu, ev, em.  Returns (T, 5): c, b, y, m, slack."""
    g, rho, rhom, M, su, sv, sm = p
    out = np.empty((E.shape[0], 5))
    b, ly, lm = b0, 0.0, 0.0
    for t in range(E.shape[0]):
        ly, lm = rho * ly + su * E[t, 0], rhom * lm + sm * E[t, 2]
        x = np.exp(ly) - R * b + sv * E[t, 1]
        lim = M * np.exp(ly + lm)
        c = min(policy(X, Cg, lyg, lmg, x, ly, lm), x + lim)
        b = c - x
        out[t] = c, b, np.exp(ly), np.exp(lm), (1.0 if b < lim - 1e-9 else 0.0)
    return out


if __name__ == "__main__":
    import time
    p = np.array(list(TRUE.values()))
    E = np.random.default_rng(1).standard_normal((20200, 3))
    ref = None
    for kw in (dict(), dict(ny=41, nm=31, ns=200, nq=(11, 5, 7), width=5.0, smax=2.5)):
        t = time.time(); s = solve(p, verbose=True, **kw); t = time.time() - t
        z = simulate(*s, p, E, 1.0)[200:]
        print(kw, "s %.1f" % t, "slack share %.3f" % z[:, 4].mean(), "min b %.3f" % z[:, 1].min(), "mean c %.5f b %.5f" % tuple(z[:, :2].mean(0)), "sd log c %.5f" % np.log(z[:, 0]).std())
        if ref is not None:
            print("coarse against fine: largest and mean difference in c, %", 100 * np.abs(ref[:, 0] / z[:, 0] - 1).max(), 100 * np.abs(ref[:, 0] / z[:, 0] - 1).mean(), " b", 100 * np.abs(ref[:, 1] - z[:, 1]).max())
        ref = z
