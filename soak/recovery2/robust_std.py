"""Robust ("sandwich") standard errors for a likelihood that is only an approximation, such as that of the piecewise Kalman filter.

If the likelihood is misspecified, the estimate is centred on the pseudo-true value and its covariance is ``H^-1 V H^-1``: ``H`` the
curvature of minus the log likelihood, ``V`` the variance of its scores (Huber 1967, White 1982).  The usual standard errors take
``V = H``.  Mueller (Econometrica 2013) shows that a normal posterior at the mode with this covariance is also the better Bayesian answer.
It repairs the WIDTH of intervals, not a bias of the estimate.

The piecewise Kalman filter's likelihood has jumps, where numerical derivatives are useless.  Here ``H`` and the scores come from one
least-squares fit of a quadratic, period by period, to the log densities at a few hundred points around the estimate.

A trial, not part of pydyn: on the three models of this study it did not improve the coverage reliably (docs/OBC_RECOVERY2.md, section 8)."""
import warnings
from dataclasses import dataclass, field

import numpy as np


ROUNDS = 6                                          # largest number of clouds


class RobustStdWarning(UserWarning):
    """The curvature at the estimate is not that of a maximum, or the quadratic fits badly."""


@dataclass
class RobustStd:
    names: list
    x: np.ndarray
    std: np.ndarray                                 # H^-1 V H^-1
    cov: np.ndarray
    std_curvature: np.ndarray                       # H^-1 of the same fit: what the usual formula gives without the jumps
    std_scores: np.ndarray                          # V^-1, the outer product of the scores
    eigenvalues: np.ndarray                         # of H relative to the outer product of the scores at the estimate: about 1 if well specified
    floored: list                                   # parameters that weigh most in the directions whose eigenvalue was raised to ``floor``
    points: int
    fit: float                                      # share of the variation of the log posterior explained by the quadratic
    settings: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict, repr=False)

    @property
    def maximum(self):
        """True if the curvature is that of a maximum in every direction (above ``floor``)."""
        return not self.floored

    def interval(self, z=1.959963984540054):
        """``(lower, upper)``, 95% by default."""
        return self.x - z * self.std, self.x + z * self.std


class _Target:
    """theta -> (per-period log densities, log prior), None outside the bounds or without a solution."""

    def __init__(self, est, units):
        self.est, self.units, self.n = est, units, 0

    def __call__(self, v):
        e, x = self.est, self.units.back(v)
        if (x < e.lb).any() or (x > e.ub).any():
            return None
        self.n += 1
        try:
            p = float(e.log_prior(x)) if e.prior.is_bayesian else 0.0
            if e.prior_restrictions is not None:
                p += float(e.prior_restrictions(x))
            if not np.isfinite(p):
                return None
            l = np.asarray(e.log_likelihood_contributions(x), float)
        except (KeyboardInterrupt, MemoryError):
            raise
        except Exception:                               # rejected: no solution, no likelihood
            return None
        return (l, p) if l.size and np.isfinite(l).all() else None


class _Units:
    """Coordinates in which a quadratic fits better: logs of parameters that must be positive, logits of those between two finite bounds
    within [0, 1], the parameter itself otherwise."""

    def __init__(self, x, lb, ub):
        self.kind = np.zeros(len(x), int)
        for i in range(len(x)):
            if lb[i] >= 0 and x[i] > 0:
                self.kind[i] = 2 if ub[i] <= 1 and x[i] < 1 else 1

    def to(self, x):
        v = np.array(x, float)
        a, b = self.kind == 1, self.kind == 2
        v[a], v[b] = np.log(v[a]), np.log(v[b] / (1 - v[b]))
        return v

    def back(self, v):
        x = np.array(v, float)
        a, b = self.kind == 1, self.kind == 2
        x[a], x[b] = np.exp(np.minimum(x[a], 700)), 1 / (1 + np.exp(-np.clip(x[b], -700, 700)))
        return x

    def slope(self, x):
        """d x / d v"""
        return np.where(self.kind == 1, x, np.where(self.kind == 2, x * (1 - x), 1.0))


def _widths(f, x, start, y0):
    """For each parameter the step at which the log posterior falls by about one half (one conditional standard deviation)."""
    h = np.empty(len(x))
    for i in range(len(x)):
        s, lo, hi = start[i], 0.0, np.inf
        top = 100 * start[i]
        for _ in range(12):
            d = []
            for sign in (1, -1):
                z = x.copy()
                z[i] += sign * s
                v = f(z)
                if v is not None:
                    d.append(y0 - v[0].sum() - v[1])
            drop = np.mean(d) if d else np.inf
            if 0.25 < drop < 1.0:
                break
            if drop >= 1.0:
                hi = s
            else:
                lo = s
                if s >= top:
                    break
            s = min(top, 2 * s if hi == np.inf else hi / 4 if lo == 0.0 else np.sqrt(lo * hi))
        h[i] = s
    return h


def _scores(f, x, h, l0):
    """Per-period scores; of the two one-sided differences the smaller one, since a jump lies on one side only."""
    S = np.zeros((len(x), len(l0)))
    for i in range(len(x)):
        g = []
        for sign in (1, -1):
            z = x.copy()
            z[i] += sign * h[i]
            v = f(z)
            if v is not None:
                g.append(sign * (v[0] - l0) / h[i])
        if g:
            S[i] = g[0] if len(g) == 1 else np.where(np.abs(g[0]) < np.abs(g[1]), g[0], g[1])
    return S


def _prior_precision(est, units, x, h):
    if not est.prior.is_bayesian:
        return np.zeros(len(x))
    lp = lambda v: est.log_prior(units.back(v))
    p0, out = lp(x), np.zeros(len(x))
    for i in range(len(x)):
        s = 0.1 * h[i]
        a, b = x.copy(), x.copy()
        a[i] += s
        b[i] -= s
        d = -(lp(a) + lp(b) - 2 * p0) / s ** 2
        out[i] = d if np.isfinite(d) and d > 0 else 0.0
    return out


def _long_run(S, lags):
    """Sum of the scores' outer products, with Newey-West weights for ``lags`` > 0."""
    S = S - S.mean(axis=1, keepdims=True)
    V = S @ S.T
    for j in range(1, lags + 1):
        g = S[:, j:] @ S[:, :-j].T
        V += (1 - j / (lags + 1)) * (g + g.T)
    return V


def _fit(f, x, L, Z0, M, m, y0):
    """One cloud of points x + L z: ``(H, S, share explained)`` of the quadratic, in units of ``L``."""
    n = len(x)
    top = 2.5 * np.sqrt(n)
    Z, Y, P = [], [], []
    for z in Z0:
        z = z * min(1.0, top / np.linalg.norm(z))
        v = f(x + L @ z)
        if v is not None and v[0].sum() + v[1] > y0 - 60 - 3 * n:        # beyond a cliff the fit would describe the cliff
            Z.append(z)
            Y.append(v[0])
            P.append(v[1])
        if len(Z) == M:
            break
    if len(Z) < 1.5 * m:
        raise ValueError(f"robust standard errors: only {len(Z)} of {len(Z0)} points around the estimate have a likelihood close to it; "
                         f"{int(np.ceil(1.5 * m))} are needed")
    Z, Y = np.array(Z), np.column_stack([np.array(Y), P])
    iu = np.triu_indices(n)
    X = np.column_stack([np.ones(len(Z)), Z, Z[:, iu[0]] * Z[:, iu[1]]])
    c = np.linalg.lstsq(X, Y, rcond=None)[0]
    H = np.zeros((n, n))
    H[iu] = c[1 + n:].sum(axis=1)
    total = Y.sum(axis=1)
    res = total - X @ c.sum(axis=1)
    v = np.zeros((n, n))                                # squared standard errors of the elements of H
    v[iu] = (res @ res / max(len(Z) - m, 1)) * np.diag(np.linalg.pinv(X.T @ X, hermitian=True))[1 + n:]
    noise = v + v.T + 2 * np.diag(np.diag(v))
    return -(H + H.T), noise, c[1:1 + n, :-1], float(1 - np.var(total - X @ c.sum(axis=1)) / np.var(total))


def combine(parts, names, floor, lags, shrink=True):
    """Standard errors from the fitted pieces ``L`` (the scale), ``H``, ``S`` and ``prior`` (all in units of ``L``)."""
    L, H, S, Pr = parts["L"], parts["H"], parts["S"], parts["prior"]
    V = _long_run(S, lags) + Pr                         # the prior counts as one more, correctly specified, observation
    # a noisy H is shrunk towards V, its value if the likelihood is well specified: weight = noise / (noise + distance), as Ledoit and Wolf
    T = S @ S.T + Pr
    share = float(np.clip(parts["noise"].sum() / max(((H - T) ** 2).sum(), 1e-300), 0.0, 1.0)) if shrink else 0.0
    w, U = np.linalg.eigh((1 - share) * H + share * T)
    wf = np.maximum(w, floor)
    Hi = (U / wf) @ U.T
    C = L @ (Hi @ V @ Hi) @ L.T
    floored = []
    for j in np.flatnonzero(w < floor):
        load = np.abs(L @ U[:, j]) / np.sqrt(np.maximum(np.diag(L @ L.T), 1e-300))
        floored += [names[i] for i in np.argsort(-load)[:2] if names[i] not in floored]
    d = lambda A: np.sqrt(np.maximum(np.diag(L @ A @ L.T), 0.0))
    return C, d(Hi @ V @ Hi), d(Hi), d(np.linalg.pinv(V, hermitian=True)), w, floored, share


def robust_std(est, theta, points=None, floor=0.1, lags=0, seed=0, draws=None, quiet=False):
    """Sandwich standard errors of ``est`` (an ``Estimation``) at the estimate ``theta``: a :class:`RobustStd`.

    ``points``: number of likelihood evaluations of the quadratic fit (default six per coefficient).  ``floor``: smallest curvature
    accepted, relative to the outer product of the scores; directions below it are raised to it, with a warning.  ``lags``: Newey-West lags of the
    scores (0: none).  ``draws``: the standard normal points (M, n) to use instead of those of ``seed``."""
    if getattr(est, "_endo_prior", None) is not None:
        raise NotImplementedError("robust standard errors with endogenous_prior: the prior depends on the data")
    if getattr(est, "obc_filter", None) == "particle":
        raise NotImplementedError("robust standard errors with obc_filter='particle': its likelihood is not an approximation (more particles reduce its noise)")
    if not 0 < floor <= 1:
        raise ValueError(f"floor must be in (0, 1] (got {floor!r})")
    if int(lags) != lags or lags < 0:
        raise ValueError(f"lags must be an integer >= 0 (got {lags!r})")
    theta = np.asarray(theta, float).copy()
    units = _Units(theta, np.asarray(est.lb, float), np.asarray(est.ub, float))
    x, slope = units.to(theta), units.slope(theta)
    n, names, f = len(x), list(est.names), _Target(est, units)
    base = f(x)
    if base is None:
        raise ValueError("robust standard errors: the model has no likelihood at the estimate")
    y0 = base[0].sum() + base[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = _widths(f, x, np.where(units.kind > 0, 0.05, 0.02 * np.maximum(np.abs(x), 1e-3)), y0)
        G = _scores(f, x, 0.3 * h, base[0])
        G = G @ G.T
        pp = _prior_precision(est, units, x, h)
        Gs = h[:, None] * (G + np.diag(pp)) * h
        w, U = np.linalg.eigh((Gs + Gs.T) / 2)
        L = h[:, None] * (U / np.sqrt(np.maximum(w, 0.01)))              # one scale unit: at most ten conditional standard deviations
        m = 1 + n + n * (n + 1) // 2
        M = int(points) if points is not None else 6 * m
        if M < 2 * m:
            raise ValueError(f"points must be at least {2 * m} for {n} parameters")
        Z0 = np.random.default_rng(seed).standard_normal((3 * M, n)) if draws is None else np.asarray(draws, float)
        for rounds in range(1, ROUNDS + 1):
            # jumps make the scores at the estimate too large and the first cloud too small: each round takes its scale from the scores
            # of the round before, which are slopes over the whole cloud
            H, noise, S, fit = _fit(f, x, L, Z0, M, m, y0)
            w, U = np.linalg.eigh(S @ S.T + L.T @ np.diag(pp) @ L)
            grow = 1 / np.sqrt(np.clip(w, 1 / 16, 16))
            if rounds == ROUNDS or np.abs(np.log(grow)).max() < np.log(1.5):
                break
            L = L @ (U * grow)
    parts = dict(L=slope[:, None] * L, H=H, noise=noise, S=S, prior=L.T @ np.diag(pp) @ L)
    C, std, s1, s2, ev, floored, share = combine(parts, names, floor, int(lags))
    out = RobustStd(names, theta, std, C, s1, s2, ev, floored, f.n, fit, dict(floor=floor, lags=int(lags), seed=seed, rounds=rounds, shrinkage=share), parts)
    if not quiet and floored:
        warnings.warn(f"robust standard errors: the likelihood is flat or curved upwards in {int((ev < floor).sum())} direction(s) at the estimate, mainly "
                   f"{', '.join(floored)}. The robust standard errors of these parameters depend on the smallest curvature allowed "
                   f"(floor = {floor:g}). Check the mode, or compare with another filter", RobustStdWarning)
    return out
