"""A noise-tolerant maximiser: trust region on a fitted quadratic, then a central composite design whose quadratic fit
gives the estimate and the Hessian.  The same code and settings for every filter."""
import numpy as np
from scipy.optimize import minimize


class Objective:
    def __init__(self, f, lo, hi):
        self.f, self.lo, self.hi = f, np.asarray(lo, float), np.asarray(hi, float)
        self.X, self.V = [], []

    def __call__(self, u):
        u = np.clip(np.asarray(u, float), self.lo, self.hi)
        for x, v in zip(self.X, self.V):
            if np.max(np.abs(x - u)) < 1e-9:
                return v
        v = self.f(u)
        v = float(v) if np.isfinite(v) else -np.inf
        self.X.append(u)
        self.V.append(v)
        return v

    def near(self, c, s, r):
        """Finite points with max|(x - c)/s| <= r."""
        X, V = np.array(self.X), np.array(self.V)
        ok = np.isfinite(V) & (np.max(np.abs((X - c) / s), axis=1) <= r + 1e-9)
        return X[ok], V[ok]


def quad_fit(D, v, w):
    """Weighted least squares v = c + g'd + d'Hd/2."""
    n = D.shape[1]
    iu = np.triu_indices(n)
    A = np.column_stack([np.ones(len(D)), D] + [D[:, i] * D[:, j] * (0.5 if i == j else 1.0) for i, j in zip(*iu)])
    sw = np.sqrt(w)
    coef = np.linalg.lstsq(A * sw[:, None], v * sw, rcond=None)[0]
    H = np.zeros((n, n))
    H[iu] = coef[1 + n:]
    H = H + H.T - np.diag(np.diag(H))
    res = v - A @ coef
    return coef[0], coef[1:1 + n], H, float(np.sqrt((res ** 2).mean()))


def box_max(g, H, lo, hi, rng):
    best, x = -np.inf, None
    for start in [np.zeros_like(g)] + [rng.uniform(lo, hi) for _ in range(6)]:
        r = minimize(lambda d: -(g @ d + .5 * d @ H @ d), np.clip(start, lo, hi), jac=lambda d: -(g + H @ d),
                     bounds=list(zip(lo, hi)), method="L-BFGS-B")
        if -r.fun > best:
            best, x = -r.fun, r.x
    return x, best


def maximise(f, u0, lo, hi, seed=0, max_iter=40):
    """``u`` in units in which one unit is about one standard error.  Returns a dict."""
    obj = Objective(f, lo, hi)
    rng = np.random.default_rng(seed)
    n = len(u0)
    one = np.ones(n)
    radius = 3.0
    obj(u0)
    for i in range(n):
        for s in (-1, 1):
            d = np.zeros(n)
            d[i] = s * radius / 2
            obj(u0 + d)
    if not np.isfinite(obj.V).any():
        return dict(status="no finite value at the start", nevals=len(obj.V))
    it = 0
    for it in range(max_iter):
        c = obj.X[int(np.nanargmax(np.where(np.isfinite(obj.V), obj.V, -np.inf)))]
        D, v = obj.near(c, one, 2 * radius)
        tries = 0
        while len(D) < 21 and tries < 40:
            obj(c + rng.uniform(-radius, radius, n))
            D, v = obj.near(c, one, 2 * radius)
            tries += 1
        dist = np.max(np.abs(D - c), axis=1) / radius
        w = 1.0 / (1.0 + dist ** 4)
        w *= np.exp(-np.maximum(v.max() - v - 30, 0) / 50)             # very poor points count less
        c0, g, H, _ = quad_fit(D - c, v, w)
        d, _ = box_max(g, H, np.maximum(-radius, obj.lo - c), np.minimum(radius, obj.hi - c), rng)
        old = obj(c)
        new = obj(c + d)
        pred = g @ d + .5 * d @ H @ d
        step = np.max(np.abs(d))
        if step >= 0.8 * radius and new > old:
            radius = min(radius * 1.6, 8.0)
        elif not np.isfinite(new) or new - old < 0.25 * pred:
            radius *= 0.6
        if radius <= 1.2 and step < 0.4:
            break
        if radius < 0.6:
            break
        for _ in range(2):
            obj(c + rng.uniform(-radius, radius, n) / 1.5)
    search = len(obj.V)
    c = obj.X[int(np.argmax(np.where(np.isfinite(obj.V), obj.V, -np.inf)))]
    D, v = obj.near(c, one, 2.5)
    s = one.copy()
    if len(D) >= 15:
        _, _, H, _ = quad_fit(D - c, v, np.ones(len(D)))
        if np.all(np.linalg.eigvalsh(H) < 0):
            s = np.clip(1.2 * np.sqrt(np.diag(np.linalg.inv(-H))), 0.6, 2.5)
    out = None
    for rnd in range(4):
        for k in range(2 ** n):
            obj(c + s * np.array([1.0 if (k >> i) & 1 else -1.0 for i in range(n)]))
        for i in range(n):
            for a in (-2.0, 2.0, -0.8, 0.8):
                d = np.zeros(n)
                d[i] = a * s[i]
                obj(c + d)
        obj(c)
        D, v = obj.near(c, s, 2.0)
        dd = (D - c) / s
        c0, g, H, rms = quad_fit(dd, v, np.ones(len(D)))
        eig = np.linalg.eigvalsh(H)
        d, _ = box_max(g, H, np.maximum(-2 * one, (obj.lo - c) / s), np.minimum(2 * one, (obj.hi - c) / s), rng)
        inside = np.max(np.abs(d)) <= 1.2
        S = np.diag(s)
        Hu = np.linalg.inv(S) @ H @ np.linalg.inv(S)
        u = np.clip(c + s * d, obj.lo, obj.hi)
        out = dict(u=u, hessian=Hu, fit_rms=rms, points=int(len(D)), rounds=rnd + 1,
                   negdef=bool(eig.max() < 0), inside=bool(inside), max_eig=float(eig.max()))
        if inside and eig.max() < 0:
            break
        best = obj.X[int(np.argmax(np.where(np.isfinite(obj.V), obj.V, -np.inf)))]
        c = best if np.max(np.abs((best - c) / s)) > 1 else u
    u = out["u"]
    out["at_bound"] = bool(np.any((u <= obj.lo + 1e-6) | (u >= obj.hi - 1e-6)))
    out["ll"] = obj(u)
    out["ll_best"] = float(np.max(np.where(np.isfinite(obj.V), obj.V, -np.inf)))
    out["search_evals"], out["nevals"] = search, len(obj.V)
    out["failed_evals"] = int(np.sum(~np.isfinite(obj.V)))
    if out["negdef"] and not out["at_bound"]:
        V = np.linalg.inv(-out["hessian"])
        out["se"], out["cov"] = np.sqrt(np.diag(V)), V
    out["status"] = "ok" if out["negdef"] and out["inside"] and not out["at_bound"] else \
        "at bound" if out["at_bound"] else "no interior maximum" if out["negdef"] else "not concave"
    return out
