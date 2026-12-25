"""Maximum likelihood for 7 to 30 parameters from per-period log densities.

Quasi-Newton: the first curvature matrix is the outer product of the per-period scores (BHHH), then BFGS updates; damped
as Levenberg-Marquardt; reset to the outer product when a step fails.  Gradients are forward differences.  Every likelihood
goes through an on-disk cache, so a fit interrupted by a reboot replays what it had and carries on."""
import json
import time
from pathlib import Path

import numpy as np


class Cache:
    """x -> per-period log densities (None: no likelihood there), kept as JSON lines."""

    def __init__(self, f, path=None):
        self.f, self.path, self.d = f, path and Path(path), {}
        self.seconds, self.n, self.fail = 0.0, 0, 0
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._count(r["k"], r["l"], r["s"])

    def _count(self, k, l, s):
        # beyond 1e12 the filter has exploded (nkbase told no measurement error: -1e22 at the truth, -1e184 elsewhere): no likelihood
        if l is not None and not sum(l) > -1e12:
            l = None
        self.d[k] = None if l is None else np.array(l)
        self.seconds += s
        self.n += 1
        self.fail += l is None

    def __call__(self, x):
        k = np.asarray(x, float).tobytes().hex()
        if k not in self.d:
            t = time.process_time()
            l = self.f(np.asarray(x, float))
            if l is not None and not np.isfinite(l).all():
                l = None
            s = time.process_time() - t
            l = None if l is None else [float(v) for v in l]
            self._count(k, l, s)
            if self.path:
                with open(self.path, "a") as fh:
                    fh.write(json.dumps(dict(k=k, l=l, s=s)) + "\n")
        return self.d[k]


def scores(ev, x, l, h, central=False):
    """(n, T) derivatives of the per-period log densities."""
    S = np.zeros((len(x), len(l)))
    for i in range(len(x)):
        d = np.zeros(len(x))
        d[i] = h[i]
        up = ev(x + d)
        dn = ev(x - d) if central or up is None else None
        if up is not None and dn is not None:
            # the smaller of the two one-sided differences, period by period: a jump in the likelihood (a solver or regime
            # switch) lies on one side only, and in a central difference it swamps the outer product of the scores
            f, g = (up - l) / h[i], (l - dn) / h[i]
            S[i] = np.where(np.abs(f) < np.abs(g), f, g)
        elif up is not None:
            S[i] = (up - l) / h[i]
        elif dn is not None:
            S[i] = (l - dn) / h[i]
    return S


def maximise(ev, x0, h=1e-4, B0=None, tol=0.01, cap=0.5, max_iter=80, log=None, bhhh=True):
    """``bhhh``: the curvature is the outer product at every step (the BFGS update broke down on sharp likelihoods with
    failed evaluations: nkbase, 16 parameters).  ``ev``: a :class:`Cache`.  ``B0``: a curvature matrix to start from and keep resetting to (for noisy likelihoods).
    Stops when the predicted gain g'B^-1 g / 2 is below ``tol`` log points with both curvature matrices."""
    x = np.asarray(x0, float)
    h = np.broadcast_to(h, x.shape).astype(float)
    l = ev(x)
    if l is None:
        return dict(status="no likelihood at the start")
    S = scores(ev, x, l, h)
    fresh = lambda S: np.array(B0, float) if B0 is not None else S @ S.T
    B, new, lam, path = fresh(S), True, 1e-3, []
    status = "iteration limit"
    for it in range(max_iter):
        g = S.sum(axis=1)
        D = np.diag(B) + 1e-6 * max(np.diag(B).max(), 1.0)
        d = np.linalg.solve(B + lam * np.diag(D), g)
        gain = float(0.5 * g @ np.linalg.solve(B + 1e-8 * np.diag(D), g))
        path.append(dict(it=it, ll=float(l.sum()), gain=gain, lam=lam, evals=ev.n))
        if log:
            log("it %2d ll %.3f predicted gain %.3g damping %.1g evals %d" % (it, l.sum(), gain, lam, ev.n))
        if gain < tol:
            if new:
                status = "ok"
                break
            B, new = fresh(S), True
            continue
        d *= min(1.0, cap / np.abs(d).max())
        ln = ev(x + d)
        if ln is not None and ln.sum() > l.sum():
            Sn = scores(ev, x + d, ln, h)
            y = g - Sn.sum(axis=1)
            sBs, sy = d @ B @ d, d @ y
            if sy > 1e-10 and sBs > 0 and not bhhh:
                B = B - np.outer(B @ d, B @ d) / sBs + np.outer(y, y) / sy
                new = False
            x, l, S = x + d, ln, Sn
            if bhhh:
                B, new = fresh(S), True
            lam = max(lam / 4, 1e-4)
        else:
            lam *= 10
            if lam > 1e3:
                if new:
                    status = "no better point along the step"
                    break
                B, new, lam = fresh(S), True, 1e-2
    return dict(status=status, x=x, ll=float(l.sum()), l=l, iterations=it + 1, path=path)


def hessian(ev, x, h):
    """Forward-difference Hessian of the log likelihood: 1 + 2n + n(n-1)/2 evaluations; None if one fails."""
    n = len(x)
    f = lambda d: (lambda v: np.nan if v is None else v.sum())(ev(x + d))
    E = np.eye(n) * h
    f0, up = f(0 * x), [f(E[i]) for i in range(n)]
    H = np.zeros((n, n))
    for i in range(n):
        H[i, i] = (up[i] - 2 * f0 + f(-E[i])) / E[i, i] ** 2
        for j in range(i):
            H[i, j] = H[j, i] = (f(E[i] + E[j]) - up[i] - up[j] + f0) / (E[i, i] * E[j, j])
    return H if np.isfinite(H).all() else None


def polish(ev, x, width=0.3, rounds=5, maxfev=100, tol=0.1, log=None):
    """Restarted Nelder-Mead from ``x``, for likelihoods with jumps: ``maxfev`` evaluations per parameter and round, a
    smaller simplex each round, until a round gains less than ``tol``.  Returns (x, log likelihood, per-period values,
    gain of the last round)."""
    from scipy.optimize import minimize
    n = len(x)
    f = lambda z: 1e300 if (l := ev(z)) is None else -float(l.sum())
    best = -f(x)
    for r in range(rounds):
        sim = np.vstack([x, x + np.diag(np.full(n, width / (r + 1)))])
        res = minimize(f, x, method="Nelder-Mead", options=dict(initial_simplex=sim, maxfev=maxfev * n, xatol=1e-4, fatol=0.01))
        gain = -res.fun - best
        x, best = res.x, -res.fun
        if log:
            log("polish round %d ll %.3f gain %.3f evals %d" % (r, best, gain, ev.n))
        if gain < tol:
            break
    return x, best, ev(x), gain
