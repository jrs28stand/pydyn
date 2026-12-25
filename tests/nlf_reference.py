# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""References for the nonlinear filters, written independently of pydyn.nonlinear_filters (no shared code): the exact Kalman filter
with missing observations and a bootstrap particle filter for second-order models (pruned or not), plus model and data makers."""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov


class Quadratic:
    """s_t = c_s + A s + B e + quadratic terms (deviations from the steady state), y_t = the same with C, D: every row of
    ``(s, y)`` has a linear part and symmetric matrices for ss, ee and a rectangular one for se. e ~ N(0, Q)."""

    def __init__(self, gx, gu, Q, H, gxx=None, guu=None, gxu=None, c=None):
        m, n = gx.shape
        q = gu.shape[1]
        self.gx, self.gu, self.Q, self.H, self.n, self.q, self.p = gx, gu, np.atleast_2d(Q), np.atleast_2d(H), n, q, m - n
        self.gxx = np.zeros((m, n, n)) if gxx is None else gxx
        self.guu = np.zeros((m, q, q)) if guu is None else guu
        self.gxu = np.zeros((m, n, q)) if gxu is None else gxu
        self.c = np.zeros(m) if c is None else c
        self.linear = gxx is None
        self.P0 = solve_discrete_lyapunov(gx[:n], gu[:n] @ self.Q @ gu[:n].T)
        self.P0 = (self.P0 + self.P0.T) / 2

    def step(self, s, e, first=None):
        """Rows (s, y) for the columns of s and e; with ``first`` (pruned first-order states) the quadratic terms use it and the
        new first-order states are returned too."""
        x = s if first is None else first
        out = (self.c[:, None] + self.gx @ s + self.gu @ e + 0.5 * np.einsum("mij,iN,jN->mN", self.gxx, x, x, optimize=True)
               + 0.5 * np.einsum("mij,iN,jN->mN", self.guu, e, e, optimize=True)
               + np.einsum("mij,iN,jN->mN", self.gxu, x, e, optimize=True))
        return out, (None if first is None else self.gx[:self.n] @ first + self.gu[:self.n] @ e)

    def reduced_form(self):
        from pydyn.nonlinear_filters import ReducedForm
        m, n, q = self.gx.shape[0], self.n, self.q
        z = np.zeros(m)
        return ReducedForm(ghx=self.gx, ghu=self.gu, ghxx=self.gxx.reshape(m, n * n), ghuu=self.guu.reshape(m, q * q),
                           ghxu=self.gxu.reshape(m, n * q), ghs2=2 * self.c, steadystate=z, constant=self.c,
                           state_variables_steady_state=np.zeros(n), mf0=np.arange(n), mf1=np.arange(n, m), Q=self.Q, H=self.H,
                           StateVectorMean=self.c[:n].copy(), StateVectorVariance=self.P0)


def root(P):
    w, U = np.linalg.eigh(P)
    return U * np.sqrt(np.maximum(w, 0))


def simulate(mod, T, rng, pruning=False, burn=200):
    """T observations with measurement errors (p x T)."""
    s = np.zeros((mod.n, 1))
    f = np.zeros((mod.n, 1)) if pruning else None
    Lq, Lh, Y = root(mod.Q), root(mod.H), []
    for t in range(burn + T):
        out, f = mod.step(s, Lq @ rng.standard_normal((mod.q, 1)), f)
        s = out[:mod.n]
        if t >= burn:
            Y.append(out[mod.n:, 0] + Lh @ rng.standard_normal(mod.p))
    return np.array(Y).T


def kalman(mod, Y, Qs=None):
    """Exact per-period log densities of the linear model; NaN = missing.  ``Qs``: the covariance matrix of the shocks of every
    period, the first one included (the initial state has the distribution with ``mod.Q``)."""
    A, B, C, D = mod.gx[:mod.n], mod.gu[:mod.n], mod.gx[mod.n:], mod.gu[mod.n:]
    m, P, lik = np.zeros(mod.n), mod.P0.copy(), []
    for t, y in enumerate(Y.T):
        Q = mod.Q if Qs is None else Qs[t]
        BQB, DQD, BQD = B @ Q @ B.T, D @ Q @ D.T, B @ Q @ D.T
        i = np.flatnonzero(~np.isnan(y))
        ms, Ps = A @ m, A @ P @ A.T + BQB
        if i.size == 0:
            lik.append(0.0)
            m, P = ms, (Ps + Ps.T) / 2
            continue
        S = (C @ P @ C.T + DQD + mod.H)[np.ix_(i, i)]
        cov = (A @ P @ C.T + BQD)[:, i]
        v = y[i] - (C @ m)[i]
        lik.append(-0.5 * (i.size * np.log(2 * np.pi) + np.linalg.slogdet(S)[1] + v @ np.linalg.solve(S, v)))
        K = np.linalg.solve(S, cov.T).T
        m, P = ms + K @ v, Ps - K @ S @ K.T
        P = (P + P.T) / 2
    return np.array(lik)


def particle(mod, Y, N, seed, pruning=False, by_period=None):
    """Bootstrap particle filter (systematic resampling every period with an observation): per-period log densities.
    ``by_period``: the model of every period (the initial state is that of ``mod``)."""
    rng = np.random.default_rng(seed)
    dev = root(mod.P0) @ rng.standard_normal((mod.n, N))
    s = dev + mod.c[:mod.n, None]
    f = dev.copy() if pruning else None
    lik = []
    for t, y in enumerate(Y.T):
        mod = mod if by_period is None else by_period[t]
        out, f = mod.step(s, root(mod.Q) @ rng.standard_normal((mod.q, N)), f)
        s = out[:mod.n]
        i = np.flatnonzero(~np.isnan(y))
        if i.size == 0:
            lik.append(0.0)
            continue
        Hi = mod.H[np.ix_(i, i)]
        v = y[i, None] - out[mod.n + i]
        lw = -0.5 * np.einsum("iN,ij,jN->N", v, np.linalg.inv(Hi), v, optimize=True)
        a = lw.max()
        w = np.exp(lw - a)
        lik.append(a + np.log(w.mean()) - 0.5 * (i.size * np.log(2 * np.pi) + np.linalg.slogdet(Hi)[1]))
        c = np.cumsum(w)
        k = np.minimum(np.searchsorted(c, (np.arange(N) + rng.random()) / N * c[-1]), N - 1)
        s = s[:, k]
        f = None if f is None else f[:, k]
    return np.array(lik)


def make(n, q, p, seed, me=0.1, correlated=False, curvature=0.0, rho=0.9):
    """A random stable model with n states, q shocks and p observables; ``me``: s.d. of the measurement errors relative to the
    series; ``curvature``: size of the quadratic terms relative to the linear ones for one-s.d. movements."""
    r = np.random.default_rng(seed)
    M = r.standard_normal((n, n))
    A = M * rho / np.max(np.abs(np.linalg.eigvals(M)))
    B = r.standard_normal((n, q))
    gx = np.vstack([A, r.standard_normal((p, n)) @ A if p <= q else r.standard_normal((p, n))])
    gu = np.vstack([B, r.standard_normal((p, q))])
    m = Quadratic(gx, gu, np.eye(q), np.eye(p))
    sd = np.sqrt(np.diag(gx[n:] @ m.P0 @ gx[n:].T + gu[n:] @ gu[n:].T))
    R = np.eye(p)
    if correlated:
        F = r.standard_normal((p, p))
        R = F @ F.T + 0.3 * np.eye(p)
        d = np.sqrt(np.diag(R))
        R = R / d[:, None] / d[None, :]
    H = (me * sd)[:, None] * R * (me * sd)[None, :]
    if not curvature:
        return Quadratic(gx, gu, np.eye(q), H)
    sx = np.sqrt(np.diag(m.P0))
    scale = np.sqrt(np.diag(gx @ m.P0 @ gx.T + gu @ gu.T))
    sym = lambda k: (lambda Z: (Z + Z.transpose(0, 2, 1)) / 2)(r.standard_normal((n + p, k, k)))   # noqa: E731
    gxx = curvature * sym(n) * scale[:, None, None] / sx[None, :, None] / sx[None, None, :] / n
    guu = curvature * sym(q) * scale[:, None, None] / q
    gxu = curvature * r.standard_normal((n + p, n, q)) * scale[:, None, None] / sx[None, :, None] / np.sqrt(n * q)
    gxx[:n] *= 1 - rho                                          # the states are persistent: their quadratic terms accumulate
    guu[:n] *= 1 - rho
    gxu[:n] *= 1 - rho
    return Quadratic(gx, gu, np.eye(q), H, gxx, guu, gxu, 0.1 * curvature * scale * r.standard_normal(n + p) * (1 - rho))


def gaps(Y, kind, seed=0):
    """The missing patterns of the checks."""
    Y, r = Y.copy(), np.random.default_rng(seed)
    p, T = Y.shape
    if kind == "random":
        Y[r.random(Y.shape) < 0.25] = np.nan
    elif kind == "periods":
        Y[:, T // 4:T // 4 + 12] = np.nan
        Y[:, T // 2] = np.nan
    elif kind == "quarterly":
        Y[0, np.arange(T) % 4 != 3] = np.nan
    elif kind == "late":
        Y[0, :T // 3] = np.nan
    elif kind == "mixed":
        Y = gaps(gaps(gaps(Y, "random", seed), "periods"), "late")
    elif kind != "none":
        raise ValueError(kind)
    return Y


PATTERNS = ("none", "random", "periods", "quarterly", "late", "mixed")


def third_order_particle(rf, Y, N, seed, pruning):
    """Bootstrap particle filter on a third-order reduced form (arrays of Dynare's dr, Kronecker columns, first index slowest),
    written from the formulas of the third-order approximation; with ``pruning`` the three components are carried separately."""
    rng = np.random.default_rng(seed)
    n, q = len(rf.mf0), rf.Q.shape[0]
    ss = rf.steadystate[:, None]
    k = lambda *v: np.einsum(",".join("abc"[i] + "N" for i in range(len(v))) + "->" + "abc"[:len(v)] + "N", *v).reshape(-1, N)   # noqa: E731
    dev = root(rf.StateVectorVariance) @ rng.standard_normal((n, N))
    drift = (rf.StateVectorMean - rf.state_variables_steady_state)[:, None]
    x1, x2, x3 = (dev, drift + 0 * dev, 0 * dev) if pruning else (dev + drift,) * 3
    Lq, lik = root(rf.Q), []
    for y in Y.T:
        e = Lq @ rng.standard_normal((q, N))
        const = 0.5 * rf.ghs2.reshape(-1, 1) + 0.5 * rf.ghuu @ k(e, e)
        cubic = (rf.ghxxx @ k(x1, x1, x1) / 6 + rf.ghuuu @ k(e, e, e) / 6 + 0.5 * rf.ghxxu @ k(x1, x1, e) + 0.5 * rf.ghxuu @ k(x1, e, e)
                 + 0.5 * rf.ghxss @ x1 + 0.5 * rf.ghuss @ e)
        if pruning:
            z1 = rf.ghx @ x1 + rf.ghu @ e
            z2 = rf.ghx @ x2 + const + 0.5 * rf.ghxx @ k(x1, x1) + rf.ghxu @ k(x1, e)
            z3 = rf.ghx @ x3 + cubic + rf.ghxx @ k(x1, x2) + rf.ghxu @ k(x2, e)
            out, new = ss + z1 + z2 + z3, (z1[rf.mf0], z2[rf.mf0], z3[rf.mf0])
        else:
            out = ss + rf.ghx @ x1 + rf.ghu @ e + const + 0.5 * rf.ghxx @ k(x1, x1) + rf.ghxu @ k(x1, e) + cubic
            new = (out[rf.mf0] - ss[rf.mf0],) * 3
        i = np.flatnonzero(~np.isnan(y))
        if i.size:
            Hi = rf.H[np.ix_(i, i)]
            v = y[i, None] - out[rf.mf1[i]]
            lw = -0.5 * np.sum(v * np.linalg.solve(Hi, v), axis=0)
            w = np.exp(lw - lw.max())
            lik.append(lw.max() + np.log(w.mean()) - 0.5 * (i.size * np.log(2 * np.pi) + np.linalg.slogdet(Hi)[1]))
            c = np.cumsum(w)
            j = np.minimum(np.searchsorted(c, (np.arange(N) + rng.random()) / N * c[-1]), N - 1)
            new = tuple(a[:, j] for a in new)
        else:
            lik.append(0.0)
        x1, x2, x3 = new
    return np.array(lik)
