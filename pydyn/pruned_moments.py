# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Moments of the pruned solution from tensor equations, and the expected sample variance of a finite sample.

``pruned_state_space_system.m`` stacks the pruned states and their products in one vector and solves one Lyapunov equation of that
size (``x^2 + 2x`` at order 2 with ``x`` states).  With Gaussian shocks the first-order states are Gaussian too, so the moments of
their products are known (Isserlis), and only equations in the pieces of the covariance matrix are left: ``x`` by ``x``, and one ``x`` by
``x`` by ``x``.  The results are those of the big equation up to rounding; Octave mode keeps Dynare's steps (:mod:`pydyn.moments`).

:func:`expected_sample_variance`: the expectation of the variance of a sample of ``n`` observations around its own mean,

    ``E[1/n sum_t (y_t - ybar)^2] = 1/n^2 sum_{t > s} E(y_t - y_s)^2``     (``t``, ``s``: observed periods),

which is below the variance of the model when the series is persistent and finite when it has a unit root.  The classes give
``increments(K)``: ``E(y_t - y_{t-k})^2`` for ``k = 1..K``."""
from __future__ import annotations

import numpy as np


#: roots with a modulus above this count as unit roots (as the default ``qz_criterium`` of the diffuse filter has it)
UNIT = 1 - 1e-6


class NotDefined(Exception):
    """The expected sample variance has no value (the reason is the message)."""


def _sym(X):
    return (X + X.swapaxes(-1, -2)) / 2


def _lyap(A, V):
    """``X = A X A' + V`` by doubling (all roots of ``A`` inside the unit circle)."""
    for _ in range(64):
        D = A @ V @ A.T
        V = V + D
        A = A @ A
        if not np.abs(D).max(initial=0.0) > 1e-17 * np.abs(V).max(initial=0.0):
            break
    return _sym(V)


def _rows(C, A, m):
    """``C A^k`` for ``k = 0..m-1``: an array (m, rows, columns), by doubling."""
    W = C[None]
    while len(W) < m:
        W = np.concatenate([W, W @ A])
        A = A @ A
    return W[:m]


# --------------------------------------------------------------------------------------------------------------- unit roots
class Split:
    """The unit roots of ``A`` (modulus above ``UNIT``) taken apart: ``s = U w + s1`` with ``w = L s``, ``w_t = J w_{t-1} + ...``
    and ``s1 = P s`` stationary.  ``k``: their number (0: ``P`` is the identity)."""

    def __init__(self, A):
        from scipy.linalg import schur, solve_sylvester
        n = A.shape[0]
        self.k, self.P, self.A = 0, np.eye(n), A
        if n == 0:
            return
        if np.abs(np.linalg.eigvals(A)).max() <= UNIT:
            return
        S, Z, k = schur(A, output="real", sort=lambda re, im=0.0: np.hypot(re, im) > UNIT)
        self.k = k
        self.J = S[:k, :k]
        X = solve_sylvester(self.J, -S[k:, k:], S[:k, k:]) if k < n else np.zeros((k, 0))
        self.U = Z[:, :k]
        self.L = Z[:, :k].T + X @ Z[:, k:].T
        self.P = np.eye(n) - self.U @ self.L
        self.A = self.P @ A @ self.P

    def loading(self, C, names):
        """How the rows ``C`` load on the unit roots; :class:`NotDefined` unless they are plain random walks."""
        b = C @ self.U
        b[np.abs(b) < 1e-9 * max(1.0, np.abs(C).max(initial=0.0))] = 0.0
        bad = np.abs(b @ (self.J - np.eye(self.k))).max(axis=1, initial=0.0) > 1e-5 * np.maximum(1.0, np.abs(b).max(axis=1, initial=0.0))
        if bad.any():
            raise NotDefined("the changes of " + ", ".join(np.asarray(names)[bad]) + " are not stationary (a second unit root, a seasonal one "
                             "or an explosive root)")
        return b


# ----------------------------------------------------------------------------------------------------------------- order 1
class Linear:
    """``y_t = C s_t``, ``s_t = A s_{t-1} + B e_t``, ``e_t ~ (0, Q)``; unit roots are allowed where they are random walks."""

    def __init__(self, A, B, Q, C, names):
        sp = Split(A)
        self.Q, self.C, self.A = Q, C, sp.A
        self.B = sp.P @ B if sp.k else B
        self.u = sp.loading(C, names) @ sp.L @ B if sp.k else None           # the shocks of the random walk in y
        self.S = _lyap(self.A, self.B @ Q @ self.B.T)
        self.g0 = np.einsum("ij,jk,ik->i", C, self.S, C)

    @property
    def unit_root(self):
        return np.zeros(len(self.C), bool) if self.u is None else np.any(self.u != 0, axis=1)

    def increments(self, K):
        W = _rows(self.C, self.A, K + 1)
        g = np.einsum("kij,ji->ki", W[1:], self.S @ self.C.T)
        D = 2 * (self.g0 - g)
        if self.u is not None:
            uQ = self.u @ self.Q
            cross = np.cumsum(np.einsum("kij,ji->ki", W[:K], self.B @ uQ.T), axis=0)
            D = D + np.arange(1, K + 1)[:, None] * np.einsum("ij,ij->i", uQ, self.u) + 2 * cross
        return D


def linear_of_rules(hx, hu, gx, gu, Q, names):
    """:class:`Linear` for ``x_t = hx x_{t-1} + hu e_t``, ``y_t = gx x_{t-1} + gu e_t``."""
    n, p = len(hx), len(gx)
    A = np.zeros((n + p, n + p))
    A[:n, :n], A[n:, :n] = hx, gx
    return Linear(A, np.vstack([hu, gu]), Q, np.eye(n + p)[n:], names)


# ----------------------------------------------------------------------------------------------------------------- order 2
class Order2:
    """The pruned solution at order 2 for the variables in the rows ``r`` of the decision rules ``R`` (:class:`pydyn.moments._Rules`).
    Everything here is stationary: with unit roots pass the rules of :func:`without_unit_roots`."""

    def __init__(self, rules, Q):
        self.Q = Q
        hx, hu, H, U, W, gx, gu, Gx, Gu, Gw = rules[:10]
        self.rules = rules
        n, p = len(hx), len(gx)
        self.S = S = _lyap(hx, hu @ Q @ hu.T)
        SHS, SUQ, QWQ = S @ H @ S, S @ U @ Q, Q @ W @ Q
        X = hx @ SUQ @ hu.T
        # Cov(xs, xf xf') = C: C = hx.C.(hx x hx)' + the covariance of the new terms
        C = hx @ SHS @ hx.T + X + X.swapaxes(1, 2) + hu @ QWQ @ hu.T
        P = hx
        for _ in range(64):
            D = np.tensordot(P, P @ C @ P.T, 1)
            C = C + D
            P = P @ P
            if not np.abs(D).max(initial=0.0) > 1e-17 * np.abs(C).max(initial=0.0):
                break
        self.C = C

        def f(a, b):
            return a.reshape(len(a), -1) @ b.reshape(len(b), -1).T

        Cx, self.Cg = .5 * f(C, H), .5 * f(C, Gx)                                    # Cov(xs, new terms of xs next period, of y)
        AC = hx @ Cx
        self.Vs = Vs = _lyap(hx, .5 * f(SHS, H) + f(SUQ, U) + .5 * f(QWQ, W) + AC + AC.T)
        self.qr = .5 * f(SHS, Gx) + f(SUQ, Gu) + .5 * f(QWQ, Gw)
        self.Cx = Cx
        SGS, SGQ, QGQ = S @ Gx @ S, S @ Gu @ Q, Q @ Gw @ Q
        self.y_terms = SGS, SGQ, QGQ
        gc = gx @ self.Cg
        self.var1 = gx @ S @ gx.T + gu @ Q @ gu.T
        self.var2 = gx @ Vs @ gx.T + .5 * f(SGS, Gx) + f(SGQ, Gu) + .5 * f(QGQ, Gw) + gc + gc.T
        self.var = self.var1 + self.var2

    def _next(self):
        """``Cov(xs_t, y2_t)`` (x by y) and ``Cov(xf_t xf_t', y2_t)`` (y by x by x)."""
        hx, hu, gx = self.rules[0], self.rules[1], self.rules[5]
        SGS, SGQ, QGQ = self.y_terms
        m2 = hx @ (self.Vs @ gx.T + self.Cg) + self.Cx.T @ gx.T + self.qr
        X = hx @ SGQ @ hu.T
        m3 = hx @ (np.tensordot(gx, self.C, 1) + SGS) @ hx.T + X + X.swapaxes(1, 2) + hu @ QGQ @ hu.T
        return m2, m3

    def _step(self, m2, m3):
        hx, H = self.rules[0], self.rules[2]
        return hx @ m2 + .5 * H.reshape(len(H), -1) @ m3.reshape(len(m3), -1).T, hx @ m3 @ hx.T

    def autocovariances(self, nlags):
        """``Cov(y_t, y_{t-i})``, ``i = 1..nlags``."""
        hx, hu, gx, gu, Gx = (self.rules[i] for i in (0, 1, 5, 6, 7))
        if nlags == 0:
            return []
        first = _rows(gx, hx, nlags) @ (hx @ self.S @ gx.T + hu @ self.Q @ gu.T)
        m2, m3 = self._next()
        out = []
        for i in range(nlags):
            out.append(first[i] + gx @ m2 + .5 * Gx.reshape(len(gx), -1) @ m3.reshape(len(gx), -1).T)
            if i < nlags - 1:
                m2, m3 = self._step(m2, m3)
        return out

    def second_order_autocovariances(self, K):
        """``Cov(y2_t, y2_{t-k})`` of each variable's second-order part, ``k = 1..K``: (K, y).  ``b`` steps of the covariances and ``K/b``
        steps of ``b`` periods of the row that picks the variable, with ``b`` near the square root of ``K``."""
        hx, H, gx, Gx = (self.rules[i] for i in (0, 2, 5, 7))
        n, p = len(hx), len(gx)
        s = max(int(round(np.log2(max(K, 1)) / 2)), 0)
        b = 2 ** s
        m = [self._next()]
        for _ in range(b - 1):
            m.append(self._step(*m[-1]))
        M2 = np.array([x[0].T for x in m])                                           # (b, p, n)
        M3 = np.array([x[1] for x in m]).reshape(b, p, -1)
        A, Hb = hx, .5 * H                                                       # b periods: xs' = A xs + Hb : (xf xf')
        for _ in range(s):
            Hb = np.tensordot(A, Hb, 1) + A.T @ Hb @ A
            A = A @ A
        r2, r3 = gx, .5 * Gx
        out = []
        for a in range(-(-K // b)):
            out.append(np.einsum("ij,bij->bi", r2, M2) + np.einsum("ij,bij->bi", r3.reshape(p, -1), M3))
            r2, r3 = r2 @ A, A.T @ r3 @ A + np.tensordot(r2, Hb, 1)
        return np.concatenate(out)[:K]


def rules_of(R, obs):
    """The arrays of :class:`Order2` from ``_Rules``: hx, hu, hxx, hxu, huu, gx, gu, gxx, gxu, guu, hss, gss (tensors, symmetric)."""
    s, r = R.index_states, R.inv_order_var[obs]
    n, u, p = R.nspred, R.nexo, len(r)
    return [R.ghx[s], R.ghu[s], _sym(R.ghxx[s].reshape(n, n, n)), R.ghxu[s].reshape(n, n, u), _sym(R.ghuu[s].reshape(n, u, u)),
            R.ghx[r], R.ghu[r], _sym(R.ghxx[r].reshape(p, n, n)), R.ghxu[r].reshape(p, n, u), _sym(R.ghuu[r].reshape(p, u, u)),
            R.ghs2[s], R.ghs2[r]]


def without_unit_roots(rules, split, names):
    """The rules of the stationary part of a model with unit roots, for its second-order terms.  The random walks may enter ``y`` and the
    states only linearly, and may not have a drift of second order: else the variance of the changes depends on the date."""
    hx, hu, H, U, W, gx, gu, Gx, Gu, Gw, hss, gss = rules
    b = split.loading(gx, names)
    big = max(1.0, max(np.abs(X).max(initial=0.0) for X in (H, U, Gx, Gu)))
    if max(np.abs(X).max(initial=0.0) for X in (H @ split.U, Gx @ split.U, U.swapaxes(1, 2) @ split.U, Gu.swapaxes(1, 2) @ split.U)) > 1e-8 * big:
        raise NotDefined("a variable with a unit root enters the second-order terms, so that the variance of the changes grows with time")
    c = b @ split.L
    big = max(1.0, max(np.abs(X).max(initial=0.0) for X in (H, U, W, hss)))
    if max(np.abs(np.tensordot(c, X, 1)).max(initial=0.0) for X in (H, U, W, hss)) > 1e-8 * big:
        raise NotDefined("the unit root has a drift or a changing trend of second order, i.e. a trend is left in the data")
    P = split.P
    return [split.A, P @ hu, np.tensordot(P, H, 1), np.tensordot(P, U, 1), np.tensordot(P, W, 1), gx @ P, gu, Gx, Gu, Gw, P @ hss, gss]


class PrunedOrder2:
    """``increments(K)`` of the pruned solution at order 2."""

    def __init__(self, R, Q, obs, names):
        rules = rules_of(R, obs)
        self.linear = linear_of_rules(rules[0], rules[1], rules[5], rules[6], Q, names)
        split = Split(rules[0])
        if split.k:
            rules = without_unit_roots(rules, split, names)
        self.second = Order2(rules, Q)
        self.g0 = self.linear.g0 + np.diag(self.second.var2)

    unit_root = property(lambda self: self.linear.unit_root)

    def increments(self, K):
        return self.linear.increments(K) + 2 * (np.diag(self.second.var2) - self.second.second_order_autocovariances(K))


def pruned_order2(R, Sigma, ivar, o, out=None):
    """What :func:`pydyn.moments._pruned_order2` returns: ``(E_y, Var_y, Corr_y, Corr_yi)``; ``out``: also ``Var_yi``."""
    Sigma = np.asarray(Sigma, float)
    rules = rules_of(R, ivar)
    hx, hu, H, U, W, gx, gu, Gx, Gu, Gw, hss, gss = rules
    limit = 2 - o["qz_criterium"] if len(hx) > 1 else 1 - 1e-15                  # lyapunov_symm.m does not look for the root of a scalar
    if len(hx) and np.abs(np.linalg.eigvals(hx)).max() > limit:
        raise NotImplementedError("pruned_state_space_system: the pruned state space currently does not support unit roots at higher order.")
    m = Order2(rules, Sigma)
    Exs = np.linalg.solve(np.eye(len(hx)) - hx, .5 * (np.tensordot(H, m.S, 2) + np.tensordot(W, Sigma, 2) + hss))
    E_y = R.ys[R.order_var][R.inv_order_var[ivar]] + gx @ Exs + .5 * (np.tensordot(Gx, m.S, 2) + np.tensordot(Gw, Sigma, 2) + gss)
    Var_y = np.where(np.abs(m.var) < 1e-12, 0.0, m.var)
    Var_yi = m.autocovariances(int(o["ar"]))
    sd = np.sqrt(np.diag(Var_y))
    sy = np.outer(sd, sd)
    with np.errstate(all="ignore"):
        Corr_y, Corr_yi = Var_y / sy, [v / sy for v in Var_yi]
    if out is not None:
        out.update(Var_y=Var_y, Var_yi=Var_yi, Corr_y=Corr_y, E_y=E_y)
    return E_y, Var_y, Corr_y, Corr_yi


# ----------------------------------------------------------------------------------------------------- finite samples
def pair_counts(observed):
    """How many pairs of observed periods lie ``k`` periods apart: ``observed`` (periods, series) of booleans -> (periods - 1, series)."""
    o = np.asarray(observed, float)
    T = len(o)
    m = 2 ** int(np.ceil(np.log2(max(2 * T, 2))))
    F = np.fft.rfft(o, m, axis=0)
    return np.rint(np.fft.irfft(F * F.conj(), m, axis=0)[1:T])


def expected_sample_variance(model, counts, n, noise=0.0):
    """The expected variance around the sample mean (divisor ``n``): ``counts`` of :func:`pair_counts`, ``n`` observations of each series,
    ``noise`` the variances of measurement errors that are independent over time."""
    n = np.asarray(n, float)
    return np.sum(counts * model.increments(len(counts)), axis=0) / n ** 2 + noise * (1 - 1 / n)
