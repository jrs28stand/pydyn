# This file is part of pydyn.
#
# It follows matlab/+pruned_SS/{pruned_state_space_system, prodmom, bivmom, allVL1, quadruplication, Q6_plication, commutation}.m of
# Dynare 7.2 (Copyright (C) 2020-2025 Dynare Team, GPL-3.0-or-later; Willi Mutschler, Raymond Kan), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``pruned_SS.pruned_state_space_system`` with its parameter derivatives, orders 1 to 3.

:func:`pruned_system` returns ``E_y``, ``Var_y`` and the autocovariances ``Var_yi`` of the selected variables, and with ``derivs`` (the
parameter derivatives of the decision rules, :mod:`pydyn.perturbation_params_derivs`) their derivatives.  The values are computed
statement for statement as in the m-file, in Octave mode with Octave's operators.  The derivatives come from the same statements by
forward differentiation (every quantity carries its derivatives along: :class:`_D`) instead of Dynare's written-out product rules:
the same formulas, summed in another order (equal to rounding).  In Octave mode, orders 1 and 2, :func:`_derivatives_octave` follows the
m-file's product rules instead, for the last bits.

``pydyn.moments`` has another version of the values (``_pruned_order2``, ``_pruned_order3``) that uses the structure of the system and is
faster; the default mode takes it when no derivatives are asked for."""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np

from . import reflapack as _rl
from .dynare_bugs import dynare_bug

__all__ = ["pruned_system", "prodmom"]


def _mt(a, b, tb=False):
    if _rl.exact():
        return _rl.mtimes(a, b, tb=tb)
    return a @ (b.T if tb else b)


class _D:
    """A matrix ``v`` with its derivatives ``d`` (parameters first; None: constant)."""
    __slots__ = ("v", "d")

    def __init__(self, v, d=None):
        self.v, self.d = v, d

    def __add__(self, o):
        return _D(self.v + o.v, o.d if self.d is None else self.d if o.d is None else self.d + o.d)

    def __sub__(self, o):
        return self + (-1.0) * o

    def __rmul__(self, c):
        return _D(c * self.v, None if self.d is None else c * self.d)

    def __matmul__(self, o):
        return _D(_mt(self.v, o.v), _prod(self.d, o.v, self.v, o.d))

    def mt(self, o):
        """``self*o'``"""
        d = None
        if self.d is not None:
            d = self.d @ o.v.T
        if o.d is not None:
            e = self.v @ np.swapaxes(o.d, 1, 2)
            d = e if d is None else d + e
        return _D(_mt(self.v, o.v, tb=True), d)

    @property
    def T(self):
        return _D(self.v.T, None if self.d is None else np.swapaxes(self.d, 1, 2))

    def vec(self):
        return self.rs(self.v.size, 1)

    def rs(self, r, c):
        """``reshape(self, r, c)``"""
        d = None if self.d is None else np.swapaxes(np.swapaxes(self.d, 1, 2).reshape(len(self.d), c, r), 1, 2)
        return _D(self.v.reshape((r, c), order="F"), d)

    def __getitem__(self, k):
        return _D(self.v[k], None if self.d is None else self.d[(slice(None), *(k if isinstance(k, tuple) else (k,)))])


def _prod(da, b, a, db):
    d = None if da is None else da @ b
    if db is not None:
        e = a @ db
        d = e if d is None else d + e
    return d


def _kron(a, b):
    d = None
    if a.d is not None:
        d = np.stack([np.kron(x, b.v) for x in a.d])
    if b.d is not None:
        e = np.stack([np.kron(a.v, x) for x in b.d])
        d = e if d is None else d + e
    return _D(np.kron(a.v, b.v), d)


class _Blocks:
    """``zeros(r, c)`` filled block by block."""

    def __init__(self, r, c, npar):
        self.v = np.zeros((r, c))
        self.d = np.zeros((npar, r, c)) if npar else None

    def put(self, i, j, x):
        self.v[i, j] = x.v
        if x.d is not None:
            self.d[:, i, j] = x.d

    def done(self):
        return _D(self.v, self.d)


@functools.lru_cache(maxsize=32)
def _commutation_rows(n, m):
    """Rows ``p`` with ``commutation(n, m)*X = X(p, :)`` (``K*kron(a, b) = kron(b, a)`` conventions of commutation.m)."""
    k = np.kron(np.eye(n).ravel(order="F")[:, None], np.eye(m)).reshape((n * m, n * m), order="F")
    return np.argmax(k, axis=1), np.argmax(k, axis=0)


# ------------------------------------------------------------------------------------------------ moments of the Gaussian shocks
def _bivmom(p, rho):
    s1, s2 = int(p[0]), int(p[1])
    rho2 = rho * rho
    r, s = s1 // 2, s2 // 2
    y = c = 1.0
    odd = 2 * (s1 % 2)
    for j in range(1, min(r, s) + 1):
        c = 2 * c * (r + 1 - j) * (s + 1 - j) * rho2 / (j * (2 * j - 1 + odd))
        y = y + c
    if odd:
        y = y * rho
    return math.prod(range(1, s1 + 1, 2)) * math.prod(range(1, s2 + 1, 2)) * y


def prodmom(V, nu):
    """``pruned_SS.prodmom(V, 1:n, nu)``: ``E[prod(u.^nu)]`` of zero-mean normal variables with covariance ``V`` (Kan, 2008)."""
    nu = np.asarray(nu, int)
    s = int(nu.sum())
    if s == 0:
        return 1.0
    if s % 2:
        return 0.0
    k = np.flatnonzero(nu)
    nu = nu[k]
    V = np.asarray(V, float)[np.ix_(k, k)]
    s2 = s // 2
    if k.size == 1:
        return math.pow(V[0, 0], s2) * math.prod(range(1, s, 2))
    if k.size == 2:
        a, b = float(V[0, 0]), float(V[1, 1])
        if a == 0 or b == 0:
            return 0.0
        return math.pow(a, nu[0] / 2) * math.pow(b, nu[1] / 2) * _bivmom(nu, float(V[0, 1]) / math.sqrt(a * b))
    o = np.argsort(-nu, kind="stable")
    nu, V = nu[o], V[np.ix_(o, o)] / 2
    m = nu.size
    x = np.zeros(m)
    nu2 = nu / 2
    p = 2.0
    q = float(_mt(_mt(nu2[None, :], V), nu2[:, None]).ravel()[0])
    y = 0.0
    for _ in range(int(np.prod(nu + 1)) // 2):
        y = y + p * math.pow(q, s2)
        for j in range(m):
            if x[j] < nu[j]:
                x[j] += 1
                t = p * (nu[j] + 1 - x[j]) / x[j]
                p = -(math.floor(abs(t) + 0.5) * math.copysign(1.0, t))
                q = q - float(_mt((2 * (nu2 - x))[None, :], V[:, j][:, None]).ravel()[0]) - V[j, j]
                break
            x[j] = 0
            if nu[j] % 2:
                p = -p
            q = q + float(_mt((2 * nu[j] * (nu2 - x))[None, :], V[:, j][:, None]).ravel()[0]) - nu[j] ** 2 * V[j, j]
    return y / math.prod(range(1, s2 + 1))


@functools.lru_cache(maxsize=16)
def _index_multisets(n, k):
    """The unique index tuples of ``kron(u, ..., u)`` (k times) and, for every element of the vector, which one it is."""
    combos = list(itertools.combinations_with_replacement(range(n), k))
    at = {c: i for i, c in enumerate(combos)}
    where = np.array([at[tuple(sorted(t))] for t in itertools.product(range(n), repeat=k)])
    return combos, where


def _isserlis(S, idx):
    if not idx:
        return 1.0
    return sum(S[idx[0], idx[j]] * _isserlis(S, idx[1:j] + idx[j + 1:]) for j in range(1, len(idx)))


def _isserlis_d(S, dS, idx):
    """``(moment, derivative)`` along one direction."""
    if not idx:
        return 1.0, 0.0
    v = d = 0.0
    for j in range(1, len(idx)):
        a, da = S[idx[0], idx[j]], dS[idx[0], idx[j]]
        b, db = _isserlis_d(S, dS, idx[1:j] + idx[j + 1:])
        v += a * b
        d += da * b + a * db
    return v, d


def _gaussian_moments(Sigma, k):
    """``E[kron(u, ..., u)]`` (k times) as a column (``QPu*E_u_u_u_u``, ``Q6Pu*E_u_u_u_u_u_u``)."""
    S = Sigma.v
    n = S.shape[0]
    combos, where = _index_multisets(n, k)
    vals = np.array([prodmom(S, np.bincount(c, minlength=n)) for c in combos])
    d = None
    if Sigma.d is not None:
        d = np.zeros((len(Sigma.d), len(combos)))
        for p, dS in enumerate(Sigma.d):
            if dS.any():
                d[p] = [_isserlis_d(S, dS, c)[1] for c in combos]
        d = d[:, where][:, :, None]
    return _D(vals[where][:, None], d)


# ------------------------------------------------------------------------------------------------ Lyapunov equations
def _lyap_order1(A, Om, o):
    if _rl.exact():
        from .kalman import lyapunov_symm_octave
        return lyapunov_symm_octave(A, Om, o["qz_criterium"], o["lyapunov_complex_threshold"], return_u=True)
    from .moments import lyapunov_symm
    return lyapunov_symm(A, Om, o["qz_criterium"], o["lyapunov_complex_threshold"])


def _lyap_higher(A, Om, o, what, quiet=False):
    from .moments import disclyap_fast
    V, err = disclyap_fast(A, Om, o["lyapunov_doubling_tol"])
    if err and quiet:
        return _lyap_order1(A, Om, {**o, "qz_criterium": 1.0})[0]
    if err:
        print(f"PRUNED_STATE_SPACE_SYSTEM: error flag in disclyap_fast at order={what}, use lyapunov_symm")
        V = _lyap_order1(A, Om, {**o, "qz_criterium": 1.0})[0]
    return V


def _lyap_derivatives(A, V, dOm, o):
    """``dV = A*dV*A' + dA*V*A' + A*V*dA' + dOm`` for every parameter, by doubling (the powers of ``A`` are shared)."""
    AV = A.v @ V
    rhs = np.array(dOm)
    if A.d is not None:
        x = A.d @ AV.T
        rhs = rhs + x + np.swapaxes(x, 1, 2)
    P, B = rhs, A.v
    for _ in range(2000):
        inc = B @ P @ B.T
        P1 = P + inc
        B = B @ B
        size = np.max(np.abs(inc)) if inc.size else 0.0
        P = P1
        if not np.isfinite(size) or size <= o["lyapunov_doubling_tol"] * max(1.0, float(np.max(np.abs(P)))):
            break
    return (P + np.swapaxes(P, 1, 2)) / 2


def _lyap(A, Om, o, order):
    if order == 1:
        V, U = _lyap_order1(A.v, Om.v, o)
    else:
        V, U = _lyap_higher(A.v, Om.v, o, order), np.zeros((A.v.shape[0], 0))
    d = None
    if Om.d is not None:
        if U.shape[1]:
            raise NotImplementedError("the parameter derivatives of the pruned state space need stationary states (a unit root was found)")
        d = _lyap_derivatives(A, V, Om.d, o)
    return _D(V, d), U


# ------------------------------------------------------------------------------------------------ the system
#: with fewer states than this the derivatives come from the state space itself, which is as fast there
_SMALL = {2: 6, 3: 4}


def pruned_system(dr, Sigma, indx, indy, order, nlags, o, derivs=None, replicate_dynare_bugs=False, system=False, white=False):
    """``pruned_state_space = pruned_SS.pruned_state_space_system(M_, options_, dr, indy, nlags, 0, compute_derivs)``.

    ``dr``: the decision rules in Dynare's layout (``ys`` in declaration order, ``order_var``); ``indx``: the rows of the states, ``indy``:
    those of the variables wanted (0-based, decision-rule order); ``o``: ``qz_criterium``, ``lyapunov_complex_threshold``,
    ``lyapunov_doubling_tol``, ``schur_vec_tol``.  ``derivs``: a dict with ``dYss`` (rows in decision-rule order), ``dSigma_e`` and
    ``dghx`` ... ``dghuss`` with the parameters on the last axis (standard deviations, correlations, model parameters: ``dYss`` too), and
    ``n_shock_params``.  ``replicate_dynare_bugs``: with Dynare's mistakes at order 3 (autocovariances without the covariance of later
    ``xf u u`` with the shocks of ``t``, and two in the derivatives).  Returns a dict: ``E_y``, ``Var_y``, ``Var_yi`` (list by lag) and with ``derivs`` ``dE_y``, ``dVar_y``, ``dVar_yi``
    (parameters on the last axis); with ``system`` also ``A``, ``B``, ``C``, ``D``, ``Varinov`` (and ``dA`` ...),
    and with ``system="only"`` nothing else.  ``white``: at order 3 these matrices are those of :func:`_white_innovations`."""
    only = system == "only"
    if order > 1 and (len(indx) >= _SMALL.get(order, 0) if derivs is not None else not system) and not only and not replicate_dynare_bugs and _rl.regroup():
        bugs = []
        if order == 3 and derivs is not None:                      # the mistakes that a run of Dynare would reach here are named
            if derivs["n_shock_params"] > 0:
                bugs.append(dynare_bug("ident-fourth-moments-last-shock", False))
            if nlags:
                bugs.append(dynare_bug("ident-autocovariance-derivative-lag", False))
        if not any(bugs):
            from .pruned_moments import derivatives
            out = derivatives(dr, Sigma, np.asarray(indx, int), np.asarray(indy, int), order, nlags, o, derivs)
            if system:
                out.update(pruned_system(dr, Sigma, indx, indy, order, nlags, o, derivs=derivs, system="only", white=white))
            return out
    octave_derivs = derivs is not None and order <= 2 and _rl.exact()
    npar = 0 if derivs is None or octave_derivs else derivs["dghx"].shape[-1]

    def rule(name, rows):
        v = np.asarray(dr[name], float)
        v = v.reshape(v.shape[0], -1)[rows]
        d = None
        if npar:
            d = np.asarray(derivs["d" + name], float)
            d = np.moveaxis(d.reshape(d.shape[0], -1, npar)[rows], -1, 0)
        return _D(v, d)
    ys = np.asarray(dr["ys"], float)[np.asarray(dr["order_var"], int)]
    Yss = _D(ys[indy][:, None], np.moveaxis(np.asarray(derivs["dYss"], float)[indy][:, None, :], -1, 0) if npar else None)
    S = _D(np.asarray(Sigma, float), np.moveaxis(np.asarray(derivs["dSigma_e"], float), -1, 0) if npar else None)
    x, u, y = len(indx), S.v.shape[0], len(indy)
    options = o
    zero = lambda r, c: _D(np.zeros((r, c)))                                                          # noqa: E731
    hx, gx, hu, gu = rule("ghx", indx), rule("ghx", indy), rule("ghu", indx), rule("ghu", indy)
    z, n_i = x, u
    A, B, C, D, Vi, d = hx, hu, gx, gu, S, zero(y, 1)
    Om = (B @ Vi).mt(B)
    Var_z, U = _lyap(A, Om, o, 1)
    st = np.arange(y)
    if U.shape[1]:
        if order > 1:
            raise NotImplementedError("pruned_state_space_system: the pruned state space currently does not support unit roots at higher order.")
        st = np.flatnonzero(np.all(np.abs(_mt(gx.v, U)) < o["schur_vec_tol"], axis=1))
    Ez = zero(x, 1)
    cross = None                                                    # E[inov*z(-1)'], not zero at order 3
    if order > 1:
        o = {**o, "qz_criterium": 1.0}
        Vx = Var_z
        hxx, gxx, hxu, gxu = rule("ghxx", indx), rule("ghxx", indy), rule("ghxu", indx), rule("ghxu", indy)
        huu, guu, hss, gss = rule("ghuu", indx), rule("ghuu", indy), rule("ghs2", indx), rule("ghs2", indy)
        hx_hx, hx_hu, hu_hu = _kron(hx, hx), _kron(hx, hu), _kron(hu, hu)
        Kr, _ = _commutation_rows(x, x)
        iv = np.eye(x) - hx.v
        inv1 = _solve_eye(iv)
        inv1 = _D(inv1, None if hx.d is None else inv1 @ hx.d @ inv1)
        m4 = _gaussian_moments(S, 4)
        vS = S.vec()
        c2 = 0.5 * hss + (0.5 * huu) @ vS
        E_xs = inv1 @ ((0.5 * hxx) @ Vx.vec() + c2)
        d = 0.5 * gss + (0.5 * guu) @ vS
        m22 = m4.rs(u * u, u * u) - vS.mt(vS)
        sym = hx_hu + hx_hu[Kr]                                     # (I_xx+K_x_x)*hx_hu
        z, n_i = 2 * x + x * x, u + u * u + x * u
        z1, z2, z3 = slice(0, x), slice(x, 2 * x), slice(2 * x, z)
        i1, i2, i3 = slice(0, u), slice(u, u + u * u), slice(u + u * u, n_i)
        a = _Blocks(z, z, npar)
        for i, j, b in ((z1, z1, hx), (z2, z2, hx), (z2, z3, 0.5 * hxx), (z3, z3, hx_hx)):
            a.put(i, j, b)
        b_ = _Blocks(z, n_i, npar)
        for i, j, b in ((z1, i1, hu), (z2, i2, 0.5 * huu), (z2, i3, hxu), (z3, i2, hu_hu), (z3, i3, sym)):
            b_.put(i, j, b)
        c_ = _Blocks(y, z, npar)
        for j, b in ((z1, gx), (z2, gx), (z3, 0.5 * gxx)):
            c_.put(slice(None), j, b)
        d_ = _Blocks(y, n_i, npar)
        for j, b in ((i1, gu), (i2, 0.5 * guu), (i3, gxu)):
            d_.put(slice(None), j, b)
        v_ = _Blocks(n_i, n_i, npar)
        for i, b in ((i1, S), (i2, m22), (i3, _kron(Vx, S.T))):
            v_.put(i, i, b)
        A, B, C, D, Vi = a.done(), b_.done(), c_.done(), d_.done(), v_.done()
        if only and order == 2:
            return _matrices(A, B, C, D, Vi, npar)
        Var_z, _ = _lyap(A, (B @ Vi).mt(B), o, 2)
        _clear(Var_z, ((z1, z2), (z1, z3), (z2, z1), (z3, z1)))
        Ez = _stack(zero(x, 1), E_xs, Vx.vec())
    if order > 2:
        hxxx, gxxx, hxxu, gxxu = rule("ghxxx", indx), rule("ghxxx", indy), rule("ghxxu", indx), rule("ghxxu", indy)
        hxuu, gxuu, huuu, guuu = rule("ghxuu", indx), rule("ghxuu", indy), rule("ghuuu", indx), rule("ghuuu", indy)
        hxss, gxss, huss, guss = rule("ghxss", indx), rule("ghxss", indy), rule("ghuss", indx), rule("ghuss", indy)
        E_xsxs = Var_z[z2, z2] + E_xs.mt(E_xs)
        E_xsxx = Var_z[z2, z3] + E_xs.mt(Vx.vec())
        E_xxxs = Var_z[z3, z2] + Vx.vec().mt(E_xs)
        E_xxxx = Var_z[z3, z3] + Vx.vec().mt(Vx.vec())
        inv2 = _solve_eye(np.eye(x * x) - hx_hx.v)
        inv2 = _D(inv2, None if hx.d is None else inv2 @ hx_hx.d @ inv2)
        Kxxx, _ = _commutation_rows(x * x, x)
        m4_here = m4
        if npar and derivs["n_shock_params"] > 0 and dynare_bug("ident-fourth-moments-last-shock", replicate_dynare_bugs):
            # `if jp2 < (stderrparam_nbr+corrparam_nbr)`: the derivative of the fourth moments is left out for the last of them
            keep = np.array(m4.d)
            keep[derivs["n_shock_params"] - 1] = 0.0
            m4_here = _D(m4.v, keep)
        tot = (hxx @ E_xxxs.vec()[Kxxx].rs(x * x, x)).mt(hx) + (hxu @ _kron(E_xs, S)).mt(hu)
        tot = tot + ((1 / 6 * hxxx) @ E_xxxx.rs(x ** 3, x)).mt(hx) + ((1 / 6 * huuu) @ m4_here.rs(u ** 3, u)).mt(hu)
        tot = tot + ((3 / 6 * hxxu) @ _kron(Vx.vec(), S)).mt(hu) + ((3 / 6 * hxuu) @ _kron(Vx, vS)).mt(hx)
        tot = tot + ((3 / 6 * hxss) @ Vx).mt(hx) + ((3 / 6 * huss) @ S).mt(hu)
        E_xrdx = (inv2 @ tot.vec()).rs(x, x)
        m6 = _gaussian_moments(S, 6)
        z = x + x + x ** 2 + x + x ** 2 + x ** 3
        cut = np.cumsum([0, x, x, x ** 2, x, x ** 2, x ** 3])
        z1, z2, z3, z4, z5, z6 = (slice(cut[k], cut[k + 1]) for k in range(6))
        cut = np.cumsum([0, u, u ** 2, x * u, x * u, x ** 2 * u, x * u ** 2, u ** 3])
        n_i = int(cut[-1])
        i1, i2, i3, i4, i5, i6, i7 = (slice(cut[k], cut[k + 1]) for k in range(7))
        half_ss, half_xx, half_uu = 0.5 * hss, 0.5 * hxx, 0.5 * huu
        a = _Blocks(z, z, npar)
        for i, j, b in ((z1, z1, hx), (z2, z2, hx), (z2, z3, half_xx), (z3, z3, hx_hx), (z4, z1, 3 / 6 * hxss), (z4, z4, hx), (z4, z5, hxx),
                        (z4, z6, 1 / 6 * hxxx), (z5, z1, _kron(hx, half_ss)), (z5, z5, hx_hx), (z5, z6, _kron(hx, half_xx)),
                        (z6, z6, _kron(hx, hx_hx))):
            a.put(i, j, b)
        K_uxx = _commutation_rows(u, x * x)[1]                       # X*K = X(:, columns)
        K_uux = _commutation_rows(u, u * x)[1]
        swap = hx_hu[Kr]
        cols = lambda m, k: _D(_right(m.v, k), None if m.d is None else _right(m.d, k))                                    # noqa: E731
        b_ = _Blocks(z, n_i, npar)
        for i, j, b in ((z1, i1, hu), (z2, i2, half_uu), (z2, i3, hxu), (z3, i2, hu_hu), (z3, i3, sym), (z4, i1, 3 / 6 * huss), (z4, i4, hxu),
                        (z4, i5, 3 / 6 * hxxu), (z4, i6, 3 / 6 * hxuu), (z4, i7, 1 / 6 * huuu), (z5, i1, _kron(hu, half_ss)), (z5, i4, swap),
                        (z5, i5, _kron(hx, hxu) + _kron(half_xx, hu)[Kr]), (z5, i6, _kron(hx, half_uu) + _kron(hxu, hu)[Kr]),
                        (z5, i7, _kron(hu, half_uu)),
                        (z6, i5, _kron(hx_hx, hu) + _kron(hx, swap) + cols(_kron(hu, hx_hx), K_uxx)),
                        (z6, i6, _kron(hx, hu_hu) + cols(_kron(hu, hx_hu), K_uux) + cols(_kron(hu, swap), K_uux)),
                        (z6, i7, _kron(hu_hu, hu))):
            b_.put(i, j, b)
        c_ = _Blocks(y, z, npar)
        for j, b in ((z1, gx + 3 / 6 * gxss), (z2, gx), (z3, 0.5 * gxx), (z4, gx), (z5, gxx), (z6, 1 / 6 * gxxx)):
            c_.put(slice(None), j, b)
        d_ = _Blocks(y, n_i, npar)
        for j, b in ((i1, gu + 3 / 6 * guss), (i2, 0.5 * guu), (i3, gxu), (i4, gxu), (i5, 3 / 6 * gxxu), (i6, 3 / 6 * gxuu), (i7, 1 / 6 * guuu)):
            d_.put(slice(None), j, b)
        m13, m31 = m4.rs(u, u ** 3), m4.rs(u ** 3, u)
        vV = Vx.vec()
        v_ = _Blocks(n_i, n_i, npar)
        for i, j, b in ((i1, i1, S), (i1, i4, _kron(E_xs.T, S)), (i1, i5, _kron(vV.T, S)), (i1, i7, m13), (i2, i2, m22), (i3, i3, _kron(Vx, S.T)),
                        (i4, i1, _kron(E_xs, S)), (i4, i4, _kron(E_xsxs, S)), (i4, i5, _kron(E_xsxx, S)), (i4, i7, _kron(E_xs, m13)),
                        (i5, i1, _kron(vV, S)), (i5, i4, _kron(E_xxxs, S)), (i5, i5, _kron(E_xxxx, S)), (i5, i7, _kron(vV, m13)),
                        (i6, i6, _kron(Vx, m4.rs(u * u, u * u))), (i7, i1, m31), (i7, i4, _kron(E_xs.T, m31)), (i7, i5, _kron(vV.T, m31)),
                        (i7, i7, m6.rs(u ** 3, u ** 3))):
            v_.put(i, j, b)
        A, B, C, D, Vi = a.done(), b_.done(), c_.done(), d_.done(), v_.done()
        matrices = (A, B, C, D, Vi) if not (system and white) else _white_innovations(A, B, C, D, Vi, z1, i6, vS, _kron(Vx, m22), copy=not only)
        if only:
            return _matrices(*matrices, npar)
        Kx, _ = _commutation_rows(x * x, x)
        x_xx = E_xsxx.vec()[Kx].rs(x, x * x)                         # reshape(K_xx_x*vec(E_xsxf_xf), x, x^2)
        xxxx3 = E_xxxx.rs(x, x ** 3)

        def cross_cov(hi):
            """``E[inov*z(-i)']`` with ``hi = hx^i``."""
            t = (lambda m: m) if hi is None else (lambda m: hi @ m)
            e = _Blocks(n_i, z, npar)
            for j, b in ((z1, Vx), (z4, E_xrdx.T), (z5, x_xx), (z6, xxxx3)):
                e.put(i6, j, _kron(t(b), vS))
            return e.done()
        cross = cross_cov(None)
        t = (B @ cross).mt(A)
        Var_z, _ = _lyap(A, (B @ Vi).mt(B) + t + t.T, o, 3)
        first, second = (z1, z4, z5, z6), (z2, z3)                    # odd and even parts are uncorrelated
        _clear(Var_z, [(i, j) for i in first for j in second] + [(j, i) for i in first for j in second])
        Ez = _stack(zero(x, 1), E_xs, Vx.vec(), zero(x, 1), zero(x * x, 1), zero(x ** 3, 1))
    Cs, Ds = C[st, :], D[st, :]
    V = (Cs @ Var_z).mt(Cs)
    if cross is not None:
        V = V + (Ds @ cross).mt(Cs) + (Cs @ cross.T).mt(Ds)
    V = V + (Ds @ Vi).mt(Ds)
    small = np.abs(V.v) < 1e-12
    V.v = np.where(small, 0.0, V.v)
    if V.d is not None:
        V.d = np.where(np.abs(V.d) < 1e-12, 0.0, V.d)

    def full(m):
        out = np.full((y, y), np.nan)
        out[np.ix_(st, st)] = m
        return out
    def full0(m):
        out = np.zeros((y, y))
        out[np.ix_(st, st)] = m
        return out
    res = {"Var_y": full(V.v), "Var_yi": []}
    if system:
        res.update(_matrices(*(matrices if order > 2 else (A, B, C, D, Vi)), npar))
    if npar:
        res["dVar_y"] = np.stack([full(m) for m in V.d], axis=-1)
        res["dVar_yi"] = []
    tmp = None
    if nlags:
        tmp = (A @ Var_z).mt(Cs) + (B @ Vi).mt(Ds) if cross is None else (A @ cross.T).mt(Ds) + (B @ Vi).mt(Ds)
        Ai, hi, Vzi, ei = _D(np.eye(z)), None, Var_z, cross
        omitted = []
        if cross is not None:
            # what the m-file leaves out (pruned-order3-autocovariances): the inov of later periods are correlated with those of t,
            # E[inov_{t+k} inov_t'] is kron(hx^(k-1)*E[xf_t inov_t'], vec(Sigma_e)) in the rows of xf u u
            J = (A.mt(cross) + B @ Vi)[z1, :]
            W, hk = _D(np.zeros((z, n_i))), _D(np.eye(x))
            for lag in range(nlags):
                e = _Blocks(n_i, n_i, npar)
                e.put(i6, slice(None), _kron(hk @ J, vS))
                G = e.done()
                omitted.append((Cs @ W + Ds @ G).mt(Ds))
                W, hk = A @ W + B @ G, hx @ hk
        for lag in range(nlags):
            part = (Cs @ Ai) @ tmp
            if cross is not None:
                new = A @ Vzi + B @ ei
                if new.d is not None and A.d is not None and dynare_bug("ident-autocovariance-derivative-lag", replicate_dynare_bugs):
                    # the m-file updates Var_zi before it differentiates the update: dA is multiplied with the covariance of the next lag
                    new.d = new.d + A.d @ (new.v - Vzi.v)
                Vzi = new
                hi = hx if hi is None else hx @ hi
                ei = cross_cov(hi)
                part = (Cs @ Vzi).mt(Cs) + part + (Ds @ ei).mt(Cs)
            res["Var_yi"].append(full(part.v))
            if npar:
                res["dVar_yi"].append(np.stack([full(m) for m in part.d], axis=-1))
            if lag < nlags - 1:
                Ai = A if lag == 0 else Ai @ A
        if omitted:
            from .pruned_moments import use_complete
            left = [o_.v for o_ in omitted]
            if npar:                    # a parameter at which the term is zero and its derivative is not
                left += [d for o_ in omitted if o_.d is not None for d in o_.d]
            add = use_complete(left, V.v, replicate_dynare_bugs)
            if add:
                for lag, o_ in enumerate(omitted):
                    res["Var_yi"][lag] = res["Var_yi"][lag] + full0(o_.v)
                    if npar and o_.d is not None:
                        res["dVar_yi"][lag] = res["dVar_yi"][lag] + np.stack([full0(m) for m in o_.d], axis=-1)
    E = Yss + C @ Ez + d
    e = E.v[:, 0].copy()
    non = np.setdiff1d(np.arange(y), st)
    e[non] = np.nan
    res["E_y"] = e
    if npar:
        de = np.moveaxis(E.d[:, :, 0], 0, -1).copy()
        de[non] = np.nan
        res["dE_y"] = de
    if octave_derivs:
        first = None if order == 1 else dict(Vx=Vx.v, E_xs=E_xs.v, inv1=inv1.v, hx=hx.v, hu=hu.v, gu=gu.v, hxx=hxx.v, huu=huu.v, guu=guu.v,
                                             hu_hu=hu_hu.v, Kr=Kr, Om=Om.v)
        _derivatives_octave(res, derivs, S.v, indx, indy, order, nlags, options, st, A.v, B.v, C.v, D.v, Vi.v, Var_z.v, Ez.v,
                            None if tmp is None else tmp.v, first, system)
    return res


def _white_innovations(A, B, C, D, Vi, xf, xuu, vS, V, copy=True):
    """The state space of order 3 with white innovations.  Dynare's has ``xf(-1)*u*u`` among them (columns ``xuu``), whose mean given the
    past is ``xf(-1)*vec(Sigma_e)``: they are correlated with the lagged state and with each other over time, and the usual formulas for the
    spectrum and the autocovariances do not hold.  Here that mean belongs to the state's part, ``A z(-1) + B inov =
    (A + B P) z(-1) + B (inov - P z(-1))`` with ``P`` = ``kron(I, vec(Sigma_e))`` in the columns ``xf`` and rows ``xuu``, and the same for
    ``C`` and ``D``.  What is left, ``xf(-1)*(u*u - vec(Sigma_e))`` with the covariance ``V``, has mean zero given the past.
    ``copy=False``: ``A``, ``C`` and ``Vi`` are overwritten."""
    n = xf.stop - xf.start
    P = _kron(_D(np.eye(n)), vS)

    def own(M):
        return _D(M.v.copy(), None if M.d is None else M.d.copy()) if copy else M

    def with_mean(M, load):
        add, out = load[:, xuu] @ P, own(M)
        out.v[:, xf] += add.v
        if add.d is not None:
            out.d[:, :, xf] += add.d
        return out
    Vw = own(Vi)
    Vw.v[xuu, xuu] = V.v
    if V.d is not None:
        Vw.d[:, xuu, xuu] = V.d
    return with_mean(A, B), B, with_mean(C, D), D, Vw


def _matrices(A, B, C, D, Vi, npar):
    res = {}
    for k, m in (("A", A), ("B", B), ("C", C), ("D", D), ("Varinov", Vi)):
        res[k] = m.v
        if npar:
            res["d" + k] = np.zeros((*m.v.shape, npar)) if m.d is None else np.moveaxis(m.d, 0, -1)
    return res


def _prodmom_deriv(V, nu, dV, dC):
    """``dy`` of ``pruned_SS.prodmom_deriv(V, 1:n, nu, dV, dC)`` (parameters on the last axis of ``dV`` and ``dC``)."""
    nu = np.asarray(nu, int)
    s, npar = int(nu.sum()), dV.shape[2]
    if s % 2:
        return np.zeros(npar)
    k = np.flatnonzero(nu)
    nu, V, dV = nu[k], V[np.ix_(k, k)], dV[np.ix_(k, k)]
    s2 = s // 2
    if k.size == 1:
        return s2 * math.pow(V[0, 0], s2 - 1) * dV[0, 0] * math.prod(range(1, s, 2))
    if k.size == 2:
        a, b = float(V[0, 0]), float(V[1, 1])
        if a == 0 or b == 0:
            return np.zeros(npar)
        rho = float(V[0, 1]) / math.sqrt(a * b)
        n1, n2 = int(nu[0]), int(nu[1])
        tmp, dtmp = _bivmom(nu, rho), _bivmom_d(nu, rho)
        return ((n1 / 2) * math.pow(a, n1 / 2 - 1) * dV[0, 0] * math.pow(b, n2 / 2) * tmp
                + math.pow(a, n1 / 2) * (n2 / 2) * math.pow(b, n2 / 2 - 1) * dV[1, 1] * tmp
                + math.pow(a, n1 / 2) * math.pow(b, n2 / 2) * dtmp * dC[k[0], k[1]])
    o = np.argsort(-nu, kind="stable")
    nu, V, dV = nu[o], V[np.ix_(o, o)] / 2, dV[np.ix_(o, o)] / 2
    m = nu.size
    x, nu2, p = np.zeros(m), nu / 2, 2.0
    dot = lambda u, w: float(_mt(u[None, :], w[:, None]).ravel()[0])                                                     # noqa: E731
    q = float(_mt(_mt(nu2[None, :], V), nu2[:, None]).ravel()[0])
    dq = np.array([float(_mt(_mt(nu2[None, :], dV[:, :, j]), nu2[:, None]).ravel()[0]) for j in range(npar)])
    dy = np.zeros(npar)
    for _ in range(int(np.prod(nu + 1)) // 2):
        dy = dy + p * s2 * math.pow(q, s2 - 1) * dq
        for j in range(m):
            if x[j] < nu[j]:
                x[j] += 1
                t = p * (nu[j] + 1 - x[j]) / x[j]
                p = -(math.floor(abs(t) + 0.5) * math.copysign(1.0, t))
                q = q - dot(2 * (nu2 - x), V[:, j]) - V[j, j]
                dq = np.array([dq[i] - dot(2 * (nu2 - x), dV[:, j, i]) - dV[j, j, i] for i in range(npar)])
                break
            x[j] = 0
            if nu[j] % 2:
                p = -p
            dq = np.array([dq[i] + dot(2 * nu[j] * (nu2 - x), dV[:, j, i]) - nu[j] ** 2 * dV[j, j, i] for i in range(npar)])
            q = q + dot(2 * nu[j] * (nu2 - x), V[:, j]) - nu[j] ** 2 * V[j, j]
    return dy / math.prod(range(1, s2 + 1))


def _bivmom_d(p, rho):
    """``dy`` of bivmom.m."""
    s1, s2 = int(p[0]), int(p[1])
    if (s1 + s2) % 2:
        return 0.0
    rho2, drho2 = rho * rho, 2 * rho
    r, s = s1 // 2, s2 // 2
    y = c = 1.0
    dy = dc = 0.0
    odd = 2 * (s1 % 2)
    for j in range(1, min(r, s) + 1):
        q = j * (2 * j - 1 + odd)
        dc = 2 * dc * (r + 1 - j) * (s + 1 - j) * rho2 / q + 2 * c * (r + 1 - j) * (s + 1 - j) * drho2 / q
        c = 2 * c * (r + 1 - j) * (s + 1 - j) * rho2 / q
        y = y + c
        dy = dy + dc
    if odd:
        dy = y + dy * rho
    return math.prod(range(1, s1 + 1, 2)) * math.prod(range(1, s2 + 1, 2)) * dy


def _derivatives_octave(res, derivs, S, indx, indy, order, nlags, o, st, A, B, C, D, Vi, Var_z, Ez, tmp, f, system):
    """The parameter derivatives of the pruned state space at orders 1 and 2, statement by statement as the m-file writes them."""
    dS_all, n0 = np.asarray(derivs["dSigma_e"], float), derivs["n_shock_params"]
    npar = derivs["dghx"].shape[-1]
    x, u, y = len(indx), S.shape[0], len(indy)
    d_ = lambda k, rows, j: np.asarray(derivs["d" + k], float)[rows, ..., j].reshape(len(rows), -1)                       # noqa: E731
    vec = lambda m: np.asarray(m).ravel(order="F")[:, None]                                                                # noqa: E731
    abt = lambda a, b, c: _mt(_mt(a, b), c, tb=True)                                                                       # noqa: E731
    vS = vec(S)
    hx, hu = (A, B) if order == 1 else (f["hx"], f["hu"])
    Vx, Vi1 = (Var_z, Vi) if order == 1 else (f["Vx"], S)
    z, n_i = A.shape[0], B.shape[1]
    if order == 2:
        dCorr = np.zeros((u, u, max(n0, 1)))
        for i, (a, b) in enumerate(np.asarray(derivs.get("indpcorr", ()), int).reshape(-1, 2)):
            j = len(derivs["indpstderr"]) + i
            dCorr[a, b, j] = dCorr[b, a, j] = 1.0
        combos, where = _index_multisets(u, 4)
        dm4 = np.zeros((len(combos), n0))
        for i, c in enumerate(combos) if n0 else ():
            dm4[i] = _prodmom_deriv(S, np.bincount(c, minlength=u), dS_all[:, :, :n0], dCorr)
    Cs, Ds = C[st, :], D[st, :]
    out = {k: np.full((y, y, npar), np.nan) for k in ["dVar_y", *range(nlags)]}
    dEy = np.full((y, npar), np.nan)
    keep = {k: np.zeros((*m.shape, npar)) for k, m in (("dA", A), ("dB", B), ("dC", C), ("dD", D), ("dVarinov", Vi))}
    grid = np.ix_(st, st)
    dV1 = _lyap_order1_many(hx, [abt(hu, dS_all[:, :, j], hu) if j < n0 else
                                 abt(d_("ghx", indx, j), Vx, hx) + abt(hx, Vx, d_("ghx", indx, j)) + (abt(d_("ghu", indx, j), Vi1, hu) + abt(hu, Vi1, d_("ghu", indx, j)))
                                 for j in range(npar)], o)
    for j in range(npar):
        dhx, dgx, dhu, dgu = d_("ghx", indx, j), d_("ghx", indy, j), d_("ghu", indx, j), d_("ghu", indy, j)
        dV = dV1[j]
        if order == 1:
            dA, dB, dC, dD, dVi, dd, dEz = dhx, dhu, dgx, dgu, dS_all[:, :, j], np.zeros((y, 1)), np.zeros((x, 1))
        else:
            dSj = dS_all[:, :, j] if j < n0 else np.zeros((u, u))
            dm = dm4[where, j].reshape((u * u, u * u), order="F") if j < n0 else np.zeros((u * u, u * u))
            dhxx, dhuu, dhss = d_("ghxx", indx, j), d_("ghuu", indx, j), d_("ghs2", indx, j)
            dguu, dgss = d_("ghuu", indy, j), d_("ghs2", indy, j)
            z1, z2, z3 = slice(0, x), slice(x, 2 * x), slice(2 * x, z)
            i1, i2, i3 = slice(0, u), slice(u, u + u * u), slice(u + u * u, n_i)
            dA, dB, dC, dD, dVi = np.zeros((z, z)), np.zeros((z, n_i)), np.zeros((y, z)), np.zeros((y, n_i)), np.zeros((n_i, n_i))
            dA[z1, z1] = dA[z2, z2] = dhx
            dA[z2, z3] = 0.5 * dhxx
            dA[z3, z3] = np.kron(dhx, hx) + np.kron(hx, dhx)
            dhx_hu = np.kron(dhx, hu) + np.kron(hx, dhu)
            dB[z1, i1], dB[z2, i2], dB[z2, i3] = dhu, 0.5 * dhuu, d_("ghxu", indx, j)
            dB[z3, i2] = np.kron(dhu, hu) + np.kron(hu, dhu)
            dB[z3, i3] = dhx_hu + dhx_hu[f["Kr"]]                    # (I_xx+K_x_x)*dhx_hu
            dc2 = 0.5 * dhss + _mt(0.5 * dhuu, vS) + _mt(0.5 * f["huu"], vec(dSj))
            dC[:, z1] = dC[:, z2] = dgx
            dC[:, z3] = 0.5 * d_("ghxx", indy, j)
            dD[:, i1], dD[:, i2], dD[:, i3] = dgu, 0.5 * dguu, d_("ghxu", indy, j)
            dd = 0.5 * dgss + _mt(0.5 * f["guu"], vec(dSj)) + _mt(0.5 * dguu, vS)
            dVi[i1, i1] = dSj
            dVi[i2, i2] = dm - _mt(vec(dSj), vS, tb=True) - _mt(vS, vec(dSj), tb=True)
            dVi[i3, i3] = np.kron(dV, S) + np.kron(Vx, dSj)
            dE_xs = _mt(f["inv1"], _mt(dhx, f["E_xs"]) + _mt(0.5 * dhxx, vec(Vx)) + _mt(0.5 * f["hxx"], vec(dV)) + dc2)
            dEz = np.vstack([np.zeros((x, 1)), dE_xs, vec(dV)])
            rhs = abt(dA, Var_z, A) + abt(A, Var_z, dA) + (abt(dB, Vi, B) + abt(B, dVi, B) + abt(B, Vi, dB))
            dV = _lyap_higher(A, rhs, {**o, "qz_criterium": 1.0}, 2, quiet=True)
            for a, b in ((z1, z2), (z1, z3), (z2, z1), (z3, z1)):
                dV[a, b] = 0.0
        dCs, dDs = dC[st, :], dD[st, :]
        v = (abt(dCs, Var_z, Cs) + abt(Cs, dV, Cs) + abt(Cs, Var_z, dCs) + abt(dDs, Vi, Ds) + abt(Ds, dVi, Ds) + abt(Ds, Vi, dDs))
        v[np.abs(v) < 1e-12] = 0.0
        out["dVar_y"][(*grid, j)] = v
        if nlags:
            dtmp = (abt(dA, Var_z, Cs) + abt(A, dV, Cs) + abt(A, Var_z, dCs) + abt(dB, Vi, Ds) + abt(B, dVi, Ds) + abt(B, Vi, dDs))
            Ai, dAi = np.eye(z), np.zeros((z, z))
            for i in range(nlags):
                out[i][(*grid, j)] = _mt(_mt(dCs, Ai), tmp) + _mt(_mt(Cs, dAi), tmp) + _mt(_mt(Cs, Ai), dtmp)
                if i < nlags - 1:
                    dAi = _mt(dAi, A) + _mt(Ai, dA)
                    Ai = _mt(Ai, A)
        e = (_mt(dC, Ez) + _mt(C, dEz) + dd).ravel()
        if j >= n0:
            e = e + np.asarray(derivs["dYss"], float)[indy, j]
        dEy[st, j] = e[st]
        for k, m in (("dA", dA), ("dB", dB), ("dC", dC), ("dD", dD), ("dVarinov", dVi)):
            keep[k][:, :, j] = m
    res["dVar_y"], res["dVar_yi"], res["dE_y"] = out["dVar_y"], [out[i] for i in range(nlags)], dEy
    if system:
        res.update(keep)


def _lyap_order1_many(a, rhs, o):
    """``lyapunov_symm`` with the persistent Schur form (method 2): the same numbers as solving anew."""
    return [_lyap_order1(a, r, o)[0] for r in rhs]


def _right(m, k):
    """``m*K`` for the permutation matrix whose column ``j`` has its one in row ``k[j]``."""
    return m[..., k]


def _solve_eye(a):
    n = a.shape[0]
    if _rl.exact():
        return np.asarray(1.0 / a if n == 1 else _rl.mldivide(a, np.eye(n)), float).reshape(n, n)
    return np.linalg.inv(a)


def _clear(V, blocks):
    for i, j in blocks:
        V.v[i, j] = 0.0
        if V.d is not None:
            V.d[:, i, j] = 0.0


def _stack(*parts):
    v = np.vstack([p.v for p in parts])
    ds = [p.d for p in parts]
    if all(d is None for d in ds):
        return _D(v)
    n = next(len(d) for d in ds if d is not None)
    return _D(v, np.concatenate([np.zeros((n, *p.v.shape)) if p.d is None else p.d for p in parts], axis=1))
