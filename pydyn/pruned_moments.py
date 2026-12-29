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

from .dynare_bugs import dynare_bug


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
            raise NotDefined("the changes of " + ", ".join(v for v, x in zip(names, bad) if x) + " are not stationary (a second unit root, a seasonal one "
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


def _floats(x):
    x = np.asarray(x)
    return x if x.dtype.kind == "c" else np.asarray(x, float)


def rules_of(R, obs):
    """The arrays of :class:`Order2` from ``_Rules``: hx, hu, hxx, hxu, huu, gx, gu, gxx, gxu, guu, hss, gss (tensors, symmetric)."""
    s, r = R.index_states, R.inv_order_var[obs]
    n, u, p = R.nspred, R.nexo, len(r)
    xx, xu, uu, ss = (_floats(R.dr[k]) for k in ("ghxx", "ghxu", "ghuu", "ghs2"))
    ss = ss.ravel()
    return [R.ghx[s], R.ghu[s], _sym(xx[s].reshape(n, n, n)), xu[s].reshape(n, n, u), _sym(uu[s].reshape(n, u, u)),
            R.ghx[r], R.ghu[r], _sym(xx[r].reshape(p, n, n)), xu[r].reshape(p, n, u), _sym(uu[r].reshape(p, u, u)), ss[s], ss[r]]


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


def _refuse_unit_roots(hx, o):
    limit = 2 - o["qz_criterium"] if len(hx) > 1 else 1 - 1e-15                  # lyapunov_symm.m does not look for the root of a scalar
    if len(hx) and np.abs(np.linalg.eigvals(hx)).max() > limit:
        raise NotImplementedError("pruned_state_space_system: the pruned state space currently does not support unit roots at higher order.")


def _results(R, rules, Sigma, ivar, second, m, o, out):
    hx, hu, H, U, W, gx, gu, Gx, Gu, Gw, hss, gss = rules
    Exs = np.linalg.solve(np.eye(len(hx)) - hx, .5 * (np.tensordot(H, second.S, 2) + np.tensordot(W, Sigma, 2) + hss))
    E_y = R.ys[R.order_var][R.inv_order_var[ivar]] + gx @ Exs + .5 * (np.tensordot(Gx, second.S, 2) + np.tensordot(Gw, Sigma, 2) + gss)
    Var_y = np.where(np.abs(m.var) < 1e-12, 0.0, m.var)
    Var_yi = _autocovariances(m, int(o["ar"]), Var_y, getattr(R, "replicate", False))
    sd = np.sqrt(np.diag(Var_y))
    sy = np.outer(sd, sd)
    with np.errstate(all="ignore"):
        Corr_y, Corr_yi = Var_y / sy, [v / sy for v in Var_yi]
    if out is not None:
        out.update(Var_y=Var_y, Var_yi=Var_yi, Corr_y=Corr_y, E_y=E_y)
    return E_y, Var_y, Corr_y, Corr_yi


def use_complete(omitted, Var_y, replicate):
    """Order 3: True where the terms Dynare leaves out of the autocovariances (``omitted``, a list by lag) are to be added
    (``pruned-order3-autocovariances``).  They must change this result by more than rounding, which also gates the warning."""
    sd = np.sqrt(np.maximum(np.diag(np.asarray(Var_y, float)), 0.0))
    sy = np.outer(sd, sd)
    ok = np.isfinite(sy) & (sy > 0)
    if not any(np.any(np.abs(np.asarray(v))[ok] > 1e-10 * sy[ok]) for v in omitted):
        return False
    return not dynare_bug("pruned-order3-autocovariances", replicate)


def _autocovariances(m, nlags, Var_y, replicate):
    if not nlags or not isinstance(m, Order3):
        return m.autocovariances(nlags)
    every, omitted = m.autocovariances(nlags, complete=True), m._omitted(nlags)
    return every if use_complete(omitted, Var_y, replicate) else [a - b for a, b in zip(every, omitted)]


def pruned_order2(R, Sigma, ivar, o, out=None):
    """What :func:`pydyn.moments._pruned_order2` returns: ``(E_y, Var_y, Corr_y, Corr_yi)``; ``out``: also ``Var_yi``."""
    Sigma = np.asarray(Sigma, float)
    rules = rules_of(R, ivar)
    _refuse_unit_roots(rules[0], o)
    m = Order2(rules, Sigma)
    return _results(R, rules, Sigma, ivar, m, m, o, out)


# ----------------------------------------------------------------------------------------------------------------- order 3
def _all_axes(A, X):
    """``A`` applied to every axis of ``X`` (each application moves the axis to the end, so that the order is the old one after all)."""
    for _ in range(X.ndim):
        X = np.tensordot(X, A, (0, 1))
    return X


def _solve_tensor(A, F):
    """``X = A(X) + F`` with ``A`` applied to every axis, by doubling."""
    X = F
    for _ in range(64):
        D = _all_axes(A, X)
        X = X + D
        A = A @ A
        if not np.abs(D).max(initial=0.0) > 1e-17 * np.abs(X).max(initial=0.0):
            break
    return X


def _dot2(X, Y):
    """``sum_ij X[..., i, j] Y[i, j, ...]``."""
    return np.tensordot(X, Y, 2)


def _sym3(K):
    """Symmetric in the last three axes."""
    return (K + K.transpose(0, 1, 3, 2) + K.transpose(0, 2, 1, 3) + K.transpose(0, 2, 3, 1) + K.transpose(0, 3, 1, 2)
            + K.transpose(0, 3, 2, 1)) / 6


class Order3:
    """The pruned solution at order 3.  With ``v_t = (xf_{t-1}, e_t)``, the first-order states before the shocks and the shocks,

        ``xs_t = hx xs_{t-1} + 1/2 H(v_t, v_t) + 1/2 hss``
        ``xr_t = hx xr_{t-1} + H(v_t, xs_{t-1}) + 1/6 K(v_t, v_t, v_t) + 1/2 l v_t``

    and ``y_t`` likewise.  All of this is polynomial in Gaussian variables.  It splits into uncorrelated pieces: the second-order part
    (:class:`Order2`, even in the shocks) and, of the odd part, what is linear in the shocks of all dates (``first``) and what is of
    third degree without its linear part (``third``: products with all contractions taken out).  Products of Gaussian variables have known
    covariances; ``c_t[a, i]``, the linear part of ``xf_t[a] (xs_t[i] - E xs[i])``, brings the only equation in ``x^4`` elements with three others
    in ``x^3`` or ``x^4``.  No equation is larger; the cost grows with ``x^5``, against ``x^9`` for the state space of
    ``pruned_state_space_system.m``."""

    def __init__(self, rules, third, Q, second=None):
        hx, hu, H2, U2, W2, gx, gu, Gx, Gu, Gw, hss, gss = rules
        n, u, p = len(hx), hu.shape[1], len(gx)
        self.n, self.p, self.Q, self.hx, self.gx = n, p, Q, hx, gx
        self.even = second or Order2(rules, Q)
        S, C, Vs = self.even.S, self.even.C, self.even.Vs
        m = n + u
        V = np.zeros((m, m), S.dtype)                                                 # complex: a derivative is carried along (:func:`derivatives`)
        V[:n, :n], V[n:, n:] = S, Q
        self.V, self.C, self.Vs = V, C, Vs
        F = np.hstack([hx, hu])

        def square(xx, xu, uu):
            T = np.zeros((len(xx), m, m), xx.dtype)
            T[:, :n, :n], T[:, :n, n:], T[:, n:, :n], T[:, n:, n:] = xx, xu, xu.swapaxes(1, 2), uu
            return T

        def cube(xxx, xxu, xuu, uuu):
            K = np.zeros((len(xxx), m, m, m), xxx.dtype)
            x, e = slice(0, n), slice(n, m)
            K[:, x, x, x], K[:, e, e, e] = _sym3(xxx), _sym3(uuu)
            a, b = (xxu + xxu.swapaxes(1, 2)) / 2, (xuu + xuu.swapaxes(2, 3)) / 2
            K[:, x, x, e], K[:, x, e, x], K[:, e, x, x] = a, a.transpose(0, 1, 3, 2), a.transpose(0, 3, 1, 2)
            K[:, x, e, e], K[:, e, x, e], K[:, e, e, x] = b, b.transpose(0, 2, 1, 3), b.transpose(0, 2, 3, 1)
            return K

        hK, gK = cube(*third[0][:4]), cube(*third[1][:4])
        hl, gl = np.hstack(third[0][4:]), np.hstack(third[1][4:])
        H, G = square(H2, U2, W2), square(Gx, Gu, Gw)
        self.gxss = third[1][4]
        self.F, self.H, self.H1, self.G1 = F, H, H[:, :, :n], G[:, :, :n]                       # ..1: (v, xs)
        self.Hx, self.Gx, self.hK, self.gK = H2, Gx, hK, gK
        self.mean = mu = np.linalg.solve(np.eye(n) - hx, .5 * (_dot2(H, V) + hss))
        self._first(F, H, hl, gl, mu, hu, gu)
        self._third()
        self.var = self.even.var2 + self.var_first + self.var_third

    # the part that is linear in the shocks: states xf, r = xf + the linear part of xr, c
    def _first(self, F, H, hl, gl, mu, hu, gu):
        n, V, hx, gx = self.n, self.V, self.hx, self.gx
        h1 = self.H1 @ mu + .5 * np.tensordot(self.hK, V, 2) + .5 * hl
        g1 = self.G1 @ mu + .5 * np.tensordot(self.gK, V, 2) + .5 * gl
        h1[:, n:] += hu
        g1[:, n:] += gu
        self.h1, self.g1 = h1, g1
        self.M = M = (F @ V @ H).transpose(1, 0, 2)                                    # c_t = hx c_{t-1} hx' + M v_t
        VM = np.tensordot(M, V, 1)
        Cxf = _solve_tensor(hx, np.tensordot(VM, F, (2, 1)))                          # Cov(c_t, xf_t)
        cv = np.zeros((n, n, len(V)), V.dtype)                                        # Cov(c_{t-1}, v_t)
        cv[:, :, :n] = Cxf
        X = np.tensordot(hx @ cv.transpose(2, 0, 1) @ hx.T, M, (0, 2))
        self.Ccc = Ccc = _solve_tensor(hx, X + X.transpose(2, 3, 0, 1) + np.tensordot(VM, M, (2, 2)))
        Hc = _dot2(self.Hx, Cxf)                                                      # Cov(Hxx : c, xf)
        HC = _dot2(self.Hx, Ccc)                                                      # (n, n, n): Cov(Hxx : c, c)
        self.Cxf = Cxf
        self.Crf = Crf = _solve_tensor(hx, h1 @ V @ F.T + Hc @ hx.T)
        rv = np.zeros((n, len(V)), V.dtype)
        rv[:, :n] = Crf
        cv2 = np.moveaxis(cv, 2, 0)                                                   # Cov(v_t, c_{t-1})
        self.cv2 = cv2

        def with_c(a1, HCx, Hcx):
            """Cov(a1 v_t + X : c_{t-1}, c_t), from Cov(X : c, c) and Cov(X : c, v)."""
            return (np.tensordot(a1, VM, (1, 2)) + hx @ (np.tensordot(a1, cv2, 1) + HCx) @ hx.T
                    + np.tensordot(Hcx, M, (1, 2)))
        Hcv = np.zeros((n, len(V)), V.dtype)
        Hcv[:, :n] = Hc
        Crc = _solve_tensor(hx, np.tensordot(hx @ rv, M, (1, 2)) + with_c(h1, HC, Hcv))

        def cov(a, A, Ac, Av, b, B, Bv):
            """Cov(a v_t + A : c_{t-1}, b v_t + B : c_{t-1}); Ac = Cov(A : c, c), Av = Cov(A : c, v)."""
            return a @ V @ b.T + a @ Bv.T + Av @ b.T + np.tensordot(Ac, B, ((1, 2), (1, 2)))
        Gc = _dot2(self.Gx, Cxf)
        GC = _dot2(self.Gx, Ccc)
        Gcv = np.zeros((self.p, len(V)), V.dtype)
        Gcv[:, :n] = Gc
        h, g = (h1, self.Hx, HC, Hcv), (g1, self.Gx, GC, Gcv)

        def short(a):
            return a[0], a[1], a[3]
        rh = rv @ h1.T + np.tensordot(Crc, self.Hx, ((1, 2), (1, 2)))                  # Cov(r_{t-1}, the new terms of r_t)
        rg = rv @ g1.T + np.tensordot(Crc, self.Gx, ((1, 2), (1, 2)))
        Crr = _solve_tensor(hx, cov(*h, *short(h)) + hx @ rh + (hx @ rh).T)
        a = gx @ rg
        self.var_first = gx @ Crr @ gx.T + a + a.T + cov(*g, *short(g))
        # Cov(xf_t, y_t), Cov(r_t, y_t), Cov(c_t, y_t) of the linear part of y
        fy = (gx @ Crf @ hx.T + g1 @ V @ F.T + Gc @ hx.T).T
        ry = hx @ (Crr @ gx.T + rg) + rh.T @ gx.T + cov(*h, *short(g))
        cy = hx @ np.tensordot(gx, Crc, 1) @ hx.T + np.tensordot(gx @ rv, M, (1, 2)) + with_c(g1, GC, Gcv)
        self.first0 = fy, ry, cy

    def _first_step(self, s):
        xf, r, c = s
        n, hx = self.n, self.hx
        return (hx @ xf, hx @ r + self.h1[:, :n] @ xf + np.tensordot(self.Hx, c, ((1, 2), (1, 2))),
                hx @ c @ hx.T + np.tensordot(xf, self.M[:, :, :n], (0, 2)))

    def _first_y(self, s):
        xf, r, c = s
        return self.gx @ r + self.g1[:, :self.n] @ xf + np.tensordot(self.Gx, c, ((1, 2), (1, 2)))

    # the part of third degree: states xr, p = xf xs, t = xf xf xf, all without their linear parts
    def _with_t(self, X1, K):
        """Cov(X1 : (v, xs) + 1/6 K : (v, v, v), xf_t xf_t xf_t)."""
        n, hx, VF = self.n, self.hx, self.V @ self.F.T
        a = np.tensordot(VF.T @ X1, hx @ self.C @ hx.T, 1)                            # (., a, b, c), symmetric in b, c
        for _ in range(3):
            K = np.tensordot(K, VF, (1, 0))
        return a + a.transpose(0, 2, 1, 3) + a.transpose(0, 2, 3, 1) + K

    def _with_p(self, X1, K):
        """Cov(X1 : (v, xs) + 1/6 K : (v, v, v), xf_t xs_t)."""
        n, hx, V, F, H, C = self.n, self.hx, self.V, self.F, self.H, self.C
        VF = V @ F.T
        a = VF.T @ X1                                                                 # (., a, xs)
        out = a @ (self.Vs @ hx.T + .5 * np.tensordot(C, H[:, :n, :n], ((1, 2), (1, 2))))
        Y = np.tensordot(X1[:, :n], self.Ccc, ((1, 2), (0, 3)))                       # (., l, c): X[b,k] Ccc[b,l,c,k]
        out = out + hx @ Y.transpose(0, 2, 1) @ hx.T
        # V_ab H_j,bg C_k,dg F_ad: X1[., a, k] (V H_j)[a, g] (C_k hx')[g, a']
        Z = np.tensordot(X1, C @ hx.T, (2, 0))                                        # (., alpha, g, a')
        out = out + np.tensordot(Z, (V @ H)[:, :, :n], ((1, 2), (1, 2)))
        k = VF.T @ K.reshape(len(K), V.shape[0], -1)
        k = k.reshape(len(K), n, V.shape[0], V.shape[0])
        out = out + .5 * np.tensordot(k, V @ H @ V, ((2, 3), (1, 2)))
        return out + .5 * np.tensordot(k[:, :, :n, :n], C, ((2, 3), (1, 2))) @ hx.T

    def _between(self, X1, K, Y1, L):
        """Cov(X1 : (v, xs) + 1/6 K : (v, v, v), Y1 : (v, xs) + 1/6 L : (v, v, v))."""
        n, V, C = self.n, self.V, self.C

        def f(a, b):
            return a.reshape(len(a), -1) @ b.reshape(len(b), -1).T
        out = f(V @ X1 @ self.Vs, Y1)
        Z = np.tensordot(X1[:, :n], self.Ccc, ((1, 2), (0, 3)))                       # (., j, b)
        out = out + f(Z.transpose(0, 2, 1), Y1[:, :n])

        def mixed(X, T):
            return f(V @ X, .5 * np.tensordot(T[:, :, :n, :n], C, ((2, 3), (1, 2))))
        out = out + mixed(X1, L) + mixed(Y1, K).T
        for _ in range(3):
            K = np.tensordot(K, V, (1, 0))
        return out + f(K, L) / 6

    def _third(self):
        n, hx, gx = self.n, self.hx, self.gx
        h, g = (self.H1, self.hK), (self.G1, self.gK)
        E4 = _solve_tensor(hx, self._with_t(*h))
        hE4 = np.tensordot(hx, E4, 1)
        B = .5 * hx @ np.tensordot(hE4, self.Hx, ((2, 3), (1, 2)))
        E3 = _solve_tensor(hx, B + self._with_p(*h))

        def lagged(X1, K):                                                            # Cov(xr_{t-1}, new terms)
            return (np.tensordot(E3, X1[:, :n], ((1, 2), (1, 2)))
                    + np.tensordot(E4, K[:, :n, :n, :n], ((1, 2, 3), (1, 2, 3))) / 6)
        rh, rg = lagged(*h), lagged(*g)
        E = _solve_tensor(hx, self._between(*h, *h) + hx @ rh + (hx @ rh).T)
        a = gx @ rg
        self.var_third = gx @ E @ gx.T + a + a.T + self._between(*g, *g)
        gE4 = np.tensordot(gx, E4, 1)
        t = gE4
        for _ in range(3):
            t = np.tensordot(t, hx, (1, 1))
        self.third0 = (hx @ (E @ gx.T + rg) + rh.T @ gx.T + self._between(*h, *g),
                       hx @ np.tensordot(gx, E3, 1) @ hx.T + .5 * hx @ np.tensordot(gE4, self.Hx, ((2, 3), (1, 2)))
                       + self._with_p(*g), t + self._with_t(*g))

    def _third_step(self, s):
        r, q, t = s
        n, hx, p = self.n, self.hx, len(s[1])
        r = hx @ r + np.tensordot(self.Hx, q, ((1, 2), (1, 2))) + np.tensordot(self.hK[:, :n, :n, :n], t, ((1, 2, 3), (1, 2, 3))) / 6
        t1 = (hx @ t.reshape(p, n, -1)).reshape(t.shape)                              # hx on the first of the three axes
        q = hx @ q @ hx.T + .5 * t1.reshape(p, n, -1) @ self.Hx.reshape(n, -1).T
        return r, q, hx @ t1 @ hx.T

    def _third_y(self, s):
        r, q, t = s
        n = self.n
        return (self.gx @ r + np.tensordot(self.Gx, q, ((1, 2), (1, 2)))
                + np.tensordot(self.gK[:, :n, :n, :n], t, ((1, 2, 3), (1, 2, 3))) / 6)

    def odd_autocovariances(self, K, diagonal=False):
        """``Cov(y_t, y_{t-k})`` of the odd part, ``k = 1..K``."""
        a, b, out = self.first0, self.third0, []
        for k in range(K):
            v = self._first_y(a) + self._third_y(b)
            out.append(np.diag(v) if diagonal else v)
            if k < K - 1:
                a, b = self._first_step(a), self._third_step(b)
        return out

    def _omitted(self, nlags):
        """What Dynare 7.2 leaves out of ``Var_yi`` at order 3: in ``pruned_state_space_system.m`` the products ``xf(-1) u u`` of the periods
        after ``t`` are taken as uncorrelated with the shocks of ``t``, although ``xf`` contains them."""
        n, hx, gx, S, Q = self.n, self.hx, self.gx, self.even.S, self.Q
        Crf, Gc = self.Crf, _dot2(self.Gx, self.Cxf)
        gxf = self.G1[:, :n] @ self.mean + .5 * np.tensordot(self.gK[:, :n, :n, :n], S, 2) + .5 * self.gxss
        J = self.first0[0] - hx @ (gx @ Crf + gxf @ S + Gc).T                          # Cov(xf_t, the terms of y_t with shocks of t)
        gq, hq = (.5 * np.tensordot(K[:, :n, n:, n:], Q, 2) for K in (self.gK, self.hK))
        F, H, p = self.F, self.H, self.p
        hu = F[:, n:]
        QQ, m0, HQ = hu @ Q @ hu.T, .5 * np.tensordot(H[:, n:, n:], Q, 2), np.tensordot(hu @ Q, H[:, :n, n:], (1, 2))
        out, state = [], (np.zeros((n, p), J.dtype), np.zeros((p, n, n), J.dtype), np.zeros((p, n, n, n), J.dtype))
        for _ in range(nlags):
            out.append(self._third_y(state) + gq @ J)
            r, q, t = self._third_step(state)
            hJ = hx @ J
            a = hJ.T[:, :, None, None] * QQ                                            # xf u u in xf, xf xs and xf xf xf of the next period
            state = (r + hq @ J, q + hJ.T[:, :, None] * m0 + np.tensordot(J, HQ, (0, 2)),
                     t + a + a.transpose(0, 2, 1, 3) + a.transpose(0, 2, 3, 1))
            J = hJ
        return out

    def autocovariances(self, nlags, complete=False):
        """``Cov(y_t, y_{t-i})``, ``i = 1..nlags``: Dynare's (:meth:`_omitted`), or with ``complete`` all of it (pydyn's default;
        see :func:`use_complete`)."""
        if nlags == 0:
            return []
        gx, hx = self.gx, self.hx
        first = _rows(gx, hx, nlags) @ (hx @ self.even.S @ gx.T + self.even.rules[1] @ self.Q @ self.even.rules[6].T)
        every = [e - f + v for e, f, v in zip(self.even.autocovariances(nlags), first, self.odd_autocovariances(nlags))]
        return every if complete else [a - b for a, b in zip(every, self._omitted(nlags))]

    def shock_responses(self, w, K):
        """``Cov(y_t, w_i e_{t-k})`` for each variable ``i``, ``k = 0..K-1``."""
        n = self.n
        Qw = self.Q @ w.T
        s = (self.F[:, n:] @ Qw, self.h1[:, n:] @ Qw, np.tensordot(Qw, self.M[:, :, n:], (0, 2)))
        out = [np.diag(self.g1[:, n:] @ Qw)]
        for k in range(1, K):
            out.append(np.diag(self._first_y(s)))
            s = self._first_step(s)
        return np.array(out)


def third_rules_of(R, obs):
    """``(states, variables)``: the arrays ghxxx, ghxxu, ghxuu, ghuuu, ghxss, ghuss as tensors."""
    s, r = R.index_states, R.inv_order_var[obs]
    n, u, g = R.nspred, R.nexo, R.dr
    shapes = (("ghxxx", (n, n, n)), ("ghxxu", (n, n, u)), ("ghxuu", (n, u, u)), ("ghuuu", (u, u, u)), ("ghxss", (n,)), ("ghuss", (u,)))
    return [[_floats(g[k])[i].reshape((len(i),) + sh) for k, sh in shapes] for i in (s, r)]


def third_without_unit_roots(third, split, c):
    """As :func:`without_unit_roots` for the arrays of :func:`third_rules_of`; ``c``: how the variables load on the states' unit roots."""
    P, tol = split.P, 1e-8 * max(1.0, max(np.abs(X).max(initial=0.0) for part in third for X in part))
    for part in third:
        for X, axes in zip(part, ((1, 2, 3), (1, 2), (1,), (), (1,), ())):
            if any(np.abs(np.tensordot(X, split.U, (a, 0))).max(initial=0.0) > tol for a in axes):
                raise NotDefined("a variable with a unit root enters the third-order terms, so that the variance of the changes grows with time")
    if any(np.abs(np.tensordot(c, X, 1)).max(initial=0.0) > tol for X in third[0]):
        raise NotDefined("the unit root moves with terms of third order: not available at order 3")
    return [[np.tensordot(P, X, 1) for X in third[0]], third[1]]


class PrunedOrder3:
    """``increments(K)`` of the pruned solution at order 3 (``K`` steps; the products of three states are carried along)."""

    def __init__(self, R, Q, obs, names):
        rules, third = rules_of(R, obs), third_rules_of(R, obs)
        split = Split(rules[0])
        self.u = None
        if split.k:
            hu = rules[1]
            c = split.loading(rules[5], names) @ split.L
            third = third_without_unit_roots(third, split, c)
            rules = without_unit_roots(rules, split, names)
            self.u = c @ hu
        self.Q, self.all = Q, Order3(rules, third, Q)
        self.g0 = np.diag(self.all.var)

    @property
    def unit_root(self):
        return np.zeros(len(self.g0), bool) if self.u is None else np.any(self.u != 0, axis=1)

    def increments(self, K):
        g = np.array(self.all.odd_autocovariances(K, True)) + self.all.even.second_order_autocovariances(K)
        D = 2 * (self.g0 - g)
        if self.u is not None:
            s2 = np.einsum("ij,jk,ik->i", self.u, self.Q, self.u)
            f = self.all.shock_responses(self.u, K + 1)                                # y_t holds the random walk of t - 1
            D = D + np.arange(1, K + 1)[:, None] * s2 + 2 * (np.cumsum(f[1:], axis=0) - f[0])
        return D


def pruned_order3(R, Sigma, ivar, o, out=None):
    """What :func:`pydyn.moments._pruned_order3` returns."""
    Sigma = np.asarray(Sigma, float)
    rules = rules_of(R, ivar)
    _refuse_unit_roots(rules[0], o)
    m = Order3(rules, third_rules_of(R, ivar), Sigma)
    return _results(R, rules, Sigma, ivar, m.even, m, o, out)


# ----------------------------------------------------------------------------------------------------- parameter derivatives
#: the step of :func:`derivatives` along the imaginary axis (its square is far below the last digit of everything)
_STEP = 1e-40


class _RowRules:
    """What :func:`rules_of` and :func:`third_rules_of` read of ``moments._Rules``, for rows of the decision rules."""

    def __init__(self, dr, states):
        self.dr, self.index_states, self.ghx, self.ghu = dr, states, dr["ghx"], dr["ghu"]
        self.nspred, self.nexo, self.inv_order_var = len(states), dr["ghu"].shape[1], np.arange(len(dr["ghx"]))


def derivatives(dr, Sigma, states, obs, order, nlags, o, derivs=None, replicate=False):
    """``E_y``, ``Var_y``, ``Var_yi`` (list by lag) and their parameter derivatives ``dE_y``, ``dVar_y``, ``dVar_yi`` (parameters on the last axis), as
    :func:`pydyn.pruned_octave.pruned_system` returns them, at orders 2 and 3.  Everything in :class:`Order2` and :class:`Order3` is a polynomial or the limit
    of one, so that a parameter's direction put on the imaginary axis comes out as the derivative, without a rounding error of differences.
    ``states``, ``obs``: rows of the decision rules.  Without ``derivs`` the values alone."""
    names = ["ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2"] + (["ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"] if order == 3 else [])
    n = len(dr["ghx"])
    val = {k: np.asarray(dr[k], float).reshape(n, -1) for k in names}
    Sigma, ys = np.asarray(Sigma, float), np.asarray(dr["ys"], float)[np.asarray(dr["order_var"], int)][obs]
    npar = 0
    if derivs is not None:
        npar = derivs["dghx"].shape[-1]
        der = {k: np.asarray(derivs["d" + k], float).reshape(n, -1, npar) for k in names}
        dSigma, dys = np.asarray(derivs["dSigma_e"], float), np.asarray(derivs["dYss"], float)[obs]
    _refuse_unit_roots(val["ghx"][states], o)

    def run(rules, S):
        R = _RowRules(rules, states)
        a = rules_of(R, obs)
        m = Order2(a, S) if order == 2 else Order3(a, third_rules_of(R, obs), S)
        second = m if order == 2 else m.even
        hx, H, W, gx, Gx, Gw, hss, gss = (a[i] for i in (0, 2, 4, 5, 7, 9, 10, 11))
        Exs = np.linalg.solve(np.eye(len(hx)) - hx, .5 * (np.tensordot(H, second.S, 2) + np.tensordot(W, S, 2) + hss))
        E = gx @ Exs + .5 * (np.tensordot(Gx, second.S, 2) + np.tensordot(Gw, S, 2) + gss)
        if order == 2:
            return E, m.var, m.autocovariances(nlags), []
        return E, m.var, m.autocovariances(nlags, complete=True), m._omitted(nlags) if nlags else []
    E, V, Vi, omitted = run(val, Sigma)
    V = np.where(np.abs(V) < 1e-12, 0.0, V)
    dE, dV, dVi = np.empty((len(obs), npar)), np.empty((*V.shape, npar)), [np.empty((*V.shape, npar)) for _ in Vi]
    dleft = [np.empty((*V.shape, npar)) for _ in omitted]
    for j in range(npar):
        e, v, vi, left = run({k: val[k] + 1j * _STEP * der[k][:, :, j] for k in names}, Sigma + 1j * _STEP * dSigma[:, :, j])
        dE[:, j], dV[:, :, j] = e.imag / _STEP + dys[:, j], v.imag / _STEP
        for a, b in zip(dVi + dleft, vi + left):
            a[:, :, j] = b.imag / _STEP
    dV[np.abs(dV) < 1e-12] = 0.0
    # a parameter at which a term that Dynare leaves out is zero and its derivative is not counts as well
    if omitted and not use_complete(omitted + [d[:, :, j] for d in dleft for j in range(npar)], V, replicate):
        Vi, dVi = [a - b for a, b in zip(Vi, omitted)], [a - b for a, b in zip(dVi, dleft)]
    if derivs is None:
        return {"E_y": ys + E, "Var_y": V, "Var_yi": Vi}
    return {"E_y": ys + E, "Var_y": V, "Var_yi": Vi, "dE_y": dE, "dVar_y": dV, "dVar_yi": dVi}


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
