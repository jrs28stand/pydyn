# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The third-order perturbation solution of the default mode, by matrix products (:func:`solve`).

The rules solve equations that are linear in the rule itself, for example

    A ghxxx + B ghxxx (f (x) f (x) f) + g3 (zx (x) zx (x) zx) + (three terms with g2 and ghxx) = 0,

the same as those of Dynare's k-order library, which :mod:`pydyn.korder` calls in Octave mode and wherever this module gives no answer.
The library works order by order through general tensor code (Faa Di Bruno, one small product per symmetry and column); here the
sparse derivatives are contracted one index at a time and the generalised Sylvester equation is solved by doubling.  The results agree to rounding
(tests/test_third_order.py)."""
from __future__ import annotations

import functools
import itertools
import warnings

import numpy as np
from scipy import linalg, sparse

from . import _ckernel
from .perturbation import BlanchardKahnError, SolverOptionError, dr_ordering, solve_linear_re

__all__ = ["solve"]


class _Contraction:
    """A model's derivatives of order ``k`` (distinct entries, any one ordering of their indices), all symmetric entries, times ``k`` matrices.
    Compiled (``_ckernels/pfold.c``), or with scipy's sparse products."""

    def __init__(self, rows, cols, n, nz):
        rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
        k = cols.shape[1]
        perms = list(itertools.permutations(range(k)))
        r, src = np.tile(rows, len(perms)), np.tile(np.arange(len(rows)), len(perms))
        key = r.copy()
        c = np.concatenate([cols[:, p] for p in perms])
        for j in range(k):
            key = key * nz + c[:, j]
        key, first = np.unique(key, return_index=True)
        self.src, self.n, self.nz = src[first], n, nz
        lead, last = key // nz, key % nz
        u, pos = np.unique(lead, return_inverse=True)
        self.first = last, np.concatenate([[0], np.cumsum(np.bincount(pos, minlength=len(u)))]), (len(u), nz), pos.astype(np.int64)
        self.steps = []
        for _ in range(k - 1):
            up, col = u // nz, u % nz
            u, pos = np.unique(up, return_inverse=True)
            self.steps.append((col, pos.astype(np.int64), len(u)))
        self.rows = u

    def __call__(self, vals, *z):
        """``z``: one matrix (nz x m_j) per index; the array n x m_1 x ... x m_k."""
        if not len(self.rows):
            return np.zeros((self.n,) + tuple(a.shape[1] for a in z))
        last, indptr, shape, pos = self.first
        L = _ckernel.lib()
        if L is not None:
            a = [np.ascontiguousarray(x, float) for x in z]
            vals, p = np.ascontiguousarray(vals, float), _ckernel._addr
            t = np.zeros((shape[0], a[-1].shape[1]))
            L.pydyn_contract_first(len(last), p(pos), p(last), p(self.src), p(vals), p(a[-1]), t.shape[1], p(t))
            for (col, pos, m), zz in zip(self.steps, a[-2::-1]):
                new = np.zeros((m, zz.shape[1] * t.shape[1]))
                L.pydyn_contract_step(len(col), p(pos), p(col), p(zz), zz.shape[1], p(t), t.shape[1], p(new))
                t = new
            out = np.zeros((self.n, t.shape[1]))
            out[self.rows] = t
            return out.reshape((self.n,) + tuple(x.shape[1] for x in a))
        t = np.asarray(sparse.csr_matrix((vals[self.src], last, indptr), shape=shape) @ z[-1])
        for (col, pos, m), zz in zip(self.steps, z[-2::-1]):
            # t[l, rest] zz[col(l), a] summed over the l of one group: a sparse matrix whose column l holds the non-zeros of zz[col(l)]
            s, w = sparse.csr_matrix(zz)[col], zz.shape[1]
            M = sparse.csc_matrix((s.data, np.repeat(pos * w, np.diff(s.indptr)) + s.indices, s.indptr), shape=(m * w, len(col)))
            t = np.asarray(M @ t).reshape(m, -1)
        out = np.zeros((self.n,) + t.shape[1:])
        out[self.rows] = t
        return out.reshape((self.n,) + tuple(a.shape[1] for a in z))


def _mul(X, *f):
    """``X (f_1 (x) ... (x) f_k)`` for ``X`` [n x r_1 x ... x r_k]."""
    for a in f:
        X = np.moveaxis(np.tensordot(X, a, (1, 0)), -1, X.ndim - 1)          # the axis goes to the end: after all of them the order is the old one
    return X


def _at(X, a, axis):
    """``a`` applied to one axis of ``X``."""
    return np.moveaxis(np.tensordot(X, a, (axis, 0)), -1, axis)


def _sylvester(P, F, C):
    """``X = F + P X (C (x) ... (x) C)`` for ``F`` [n x m x ... x m] by doubling, or None where that does not converge."""
    X, axes = F, F.ndim - 1
    for _ in range(50):
        D = _mul(np.tensordot(P, X, 1), *[C] * axes)
        X = X + D
        P, C = P @ P, C @ C
        size, big = np.abs(D).max(initial=0.0), np.abs(X).max(initial=0.0)
        if not np.isfinite(big):
            return None
        if size <= 1e-17 * big:
            return X
    return None


@functools.lru_cache(maxsize=16)
def _folded(n, k):
    """The sorted index tuples of a symmetric tensor of order ``k`` (columns of the folded form, and each one's place in the full form), and for every
    element of the full form its column."""
    combos = np.array(list(itertools.combinations_with_replacement(range(n), k)), np.int64).reshape(-1, k)
    at = combos[:, 0]
    for j in range(1, k):
        at = at * n + combos[:, j]
    full = np.stack(np.unravel_index(np.arange(n ** k), (n,) * k), axis=1)
    full.sort(axis=1)
    key = full[:, 0]
    for j in range(1, k):
        key = key * n + full[:, j]
    return at, np.searchsorted(at, key)


def _symmetric(X):
    """The array with every element replaced by the one with sorted indices (all axes but the first)."""
    m, k = X.shape[1], X.ndim - 1
    at, where = _folded(m, k)
    return X.reshape(len(X), -1)[:, at[where]].reshape(X.shape)


def _full(blocks, n, ns, nu, extra=0):
    """The derivatives with respect to (states, shocks[, sigma]) from the blocks ``x..x``, ``x..xu``, ..., ``u..u`` in this order."""
    k, N = len(blocks) - 1, ns + nu + extra
    T = np.zeros((n,) + (N,) * k)
    x, u = slice(0, ns), slice(ns, ns + nu)
    for q, X in enumerate(blocks):
        for which in itertools.combinations(range(k), q):                       # the places of the shocks
            order = [i for i in range(k) if i not in which] + list(which)
            inverse = np.argsort(order)
            T[(slice(None),) + tuple(u if i in which else x for i in range(k))] = X.transpose((0,) + tuple(1 + int(i) for i in inverse))
    return T


def _contraction(model, k, rows, cols, n, nz):
    """The contraction for the derivatives of order ``k``, kept with the model for as long as the positions are the same."""
    all_kept = model.__dict__.setdefault("_contractions_by_order", {})
    kept = all_kept.get(k)
    if kept is None or not (np.array_equal(kept[0], rows) and np.array_equal(kept[1], cols)):
        kept = all_kept[k] = np.array(rows), np.array(cols), _Contraction(rows, cols, n, nz)
    return kept[2]


def solve(model, derivatives, ys, Sigma, qz_criterium, pruning, first=None, risk=None):
    """The rules and tensors in the dict of :func:`pydyn.korder.k_order` at order 2 or 3, or None: the library has to run (its errors are Dynare's).
    ``first``: ``(ghx, ghu)`` where the first-order solution is known.  ``risk`` (a dict): receives ``fuu``, ``LHS`` and ``RHS`` of
    ``second_order.risk_correction``.  ``derivatives``: ``[(rows, columns, values)]`` of the dynamic model at the orders 1 to 2 or 3, columns (y(-1), y, y(+1), shocks)."""
    n, nu = model.n_endo, model.n_exo
    lli = np.asarray(model.lead_lag_incidence)
    order_var, state_var, cnt = dr_ordering(lli)
    ov, st = np.asarray(order_var, int), np.asarray(state_var, int)
    ns, nl = len(st), cnt["nboth"] + cnt["nfwrd"]
    if not (ns and nl and nu):
        return None
    nz = 3 * n + nu
    (r1, c1, v1), (r2, c2, v2) = ((np.asarray(a), np.asarray(b), np.asarray(v, float)) for a, b, v in derivatives[:2])
    g1 = np.zeros((n, nz))
    g1[r1, c1[:, 0]] = v1
    try:
        if first is None:
            G, H, _ = solve_linear_re(g1[:, :n], g1[:, n:2 * n], g1[:, 2 * n:3 * n], g1[:, 3 * n:], qz_criterium=qz_criterium, lead_lag_incidence=lli)
            ghx, ghu = G[np.ix_(ov, st)], H[ov]
        else:
            ghx, ghu = (np.asarray(x, float) for x in first)
    except (BlanchardKahnError, SolverOptionError, np.linalg.LinAlgError, ValueError):
        return None
    s = cnt["nstatic"] + np.arange(ns)                                            # the states and the variables with a lead, among the rows of the rules
    lead = cnt["nstatic"] + cnt["npred"] + np.arange(nl)
    if not (np.isfinite(ghx).all() and np.isfinite(ghu).all()):
        return None
    g2 = _contraction(model, 2, r2, c2, n, nz)
    lead_vars = ov[lead]
    B = g1[:, 2 * n + lead_vars]
    A = g1[:, n:2 * n][:, ov]
    A[:, s] = A[:, s] + B @ ghx[lead]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", linalg.LinAlgWarning)
            lu = linalg.lu_factor(A, check_finite=False)
    except (linalg.LinAlgWarning, np.linalg.LinAlgError):
        return None

    def left(D):
        return -linalg.lu_solve(lu, D.reshape(n, -1), check_finite=False).reshape(D.shape)

    def z(cur=None, ahead=None, lag=None, exo=None):
        a = next(v for v in (cur, ahead) if v is not None)
        out = np.zeros((nz,) + a.shape[1:])
        if lag is not None:
            out[st] = lag
        if cur is not None:
            out[n + ov] = cur
        if ahead is not None:
            out[2 * n + lead_vars] = ahead
        if exo is not None:
            out[3 * n:] = exo
        return out

    def flat(t):
        return t.reshape(len(t), -1)
    f = {"x": ghx[s], "u": ghu[s]}
    zz = {"x": z(ghx, ghx[lead] @ ghx[s], lag=np.eye(ns)), "u": z(ghu, ghx[lead] @ ghu[s], exo=np.eye(nu))}
    size = {"x": ns, "u": nu}
    PB = left(B)                                                                  # -inv(A) B
    xx = left(g2(v2, zz["x"], zz["x"]))
    ahead = _sylvester(PB[lead], xx[lead], f["x"])
    if ahead is None:
        return None
    xx = _symmetric(xx + np.tensordot(PB, _mul(ahead, f["x"], f["x"]), 1))
    Bxx = np.tensordot(B, xx[lead], 1)
    Bxu = _at(Bxx, f["u"], 2)
    xu = left(g2(v2, zz["x"], zz["u"]) + _at(Bxu, f["x"], 1))
    uu = _symmetric(left(g2(v2, zz["u"], zz["u"]) + _at(Bxu, f["u"], 1)))
    up = z(ahead=ghu[lead])
    AB = A.copy()
    AB[:, lead] += B
    try:
        RHS = g2(v2, up, up) + np.tensordot(B, uu[lead], 1)
        fuu = np.tensordot(RHS, Sigma, 2)[:, None]
        ss = -np.linalg.solve(AB, fuu)
        if risk is not None:
            risk.update(LHS=AB, RHS=flat(RHS), fuu=fuu)
    except np.linalg.LinAlgError:
        return None

    def third():
        r3, c3, v3 = np.asarray(derivatives[2][0]), np.asarray(derivatives[2][1]), np.asarray(derivatives[2][2], float)
        g3 = _contraction(model, 3, r3, c3, n, nz)
        second = {"xx": xx, "xu": xu, "uu": uu}
        z2 = {k: z(v, _mul(xx[lead], f[k[0]], f[k[1]]) + np.tensordot(ghx[lead], v[s], 1)) for k, v in second.items()}

        def pair(a, bc):
            """What the second derivatives give for the index ``a`` and the pair ``bc``."""
            t = flat(g2(v2, zz[a], flat(z2[bc]))) + flat(np.tensordot(_at(Bxx, f[a], 1), flat(second[bc][s]), 1))
            return t.reshape(n, size[a], size[bc[0]], size[bc[1]])

        def known(a, b, c):
            q = pair(a, b + c)
            t = g3(v3, zz[a], zz[b], zz[c]) + q
            if a == b == c:
                return t + q.transpose(0, 2, 1, 3) + q.transpose(0, 2, 3, 1)
            if a == b:                                                                # x x u
                return t + q.transpose(0, 2, 1, 3) + np.moveaxis(pair(c, a + b), 1, 3)
            q = np.moveaxis(pair(b, a + c), 1, 2)                                     # x u u
            return t + q + q.swapaxes(2, 3)

        xxx = left(known("x", "x", "x"))
        ahead = _sylvester(PB[lead], xxx[lead], f["x"])
        if ahead is None:
            return None
        xxx = _symmetric(xxx + np.tensordot(PB, _mul(ahead, f["x"], f["x"], f["x"]), 1))
        BX = np.tensordot(B, xxx[lead], 1)
        BXu = np.tensordot(BX, f["u"], (3, 0))                                        # the third index applied to the shocks
        xxu = left(known("x", "x", "u") + _at(_at(BXu, f["x"], 1), f["x"], 2))
        xxu = (xxu + xxu.swapaxes(1, 2)) / 2
        BXuu = _at(BXu, f["u"], 2)
        xuu = left(known("x", "u", "u") + _at(BXuu, f["x"], 1))
        xuu = (xuu + xuu.swapaxes(2, 3)) / 2
        uuu = _symmetric(left(known("u", "u", "u") + _at(BXuu, f["u"], 1)))
        # the risk terms that move with the state and the shocks
        zss = z(ss, ss[lead] + ghx[lead] @ ss[s])
        upup = z(ahead=uu[lead])

        def risk(a):
            zup = z(ahead=_at(xu[lead], f[a], 1))
            q = g2(v2, flat(zup), up).reshape(n, size[a], nu, nu)
            F = g3(v3, zz[a], up, up) + q + q.swapaxes(2, 3) + g2(v2, zz[a], flat(upup)).reshape(n, size[a], nu, nu)
            F = F + np.tensordot(B, _at(xuu[lead], f[a], 1), 1)
            t = np.tensordot(_at(Bxx, f[a], 1), ss[s], 1)[:, :, 0] + g2(v2, zz[a], zss)[:, :, 0]
            return t + np.tensordot(F, Sigma, 2)
        xss = left(risk("x"))
        ahead = _sylvester(PB[lead], xss[lead], f["x"])
        if ahead is None:
            return None
        xss = xss + PB @ (ahead @ f["x"])
        uss = left(risk("u") + B @ (xss[lead] @ f["u"]))
        return {"ghxxx": xxx, "ghxxu": xxu, "ghxuu": xuu, "ghuuu": uuu, "ghxss": xss, "ghuss": uss}

    rules = {"ghx": ghx, "ghu": ghu, "ghxx": xx, "ghxu": xu, "ghuu": uu, "ghs2": ss}
    N, lin = ns + nu, np.hstack([ghx, ghu])
    sig = np.zeros_like(lin)
    if len(derivatives) == 3:
        rest = third()
        if rest is None:
            return None
        rules.update(rest)
        sig = np.hstack([rest["ghxss"], rest["ghuss"]])
    if not all(np.isfinite(v).all() for v in rules.values()):
        return None
    T2 = _full([xx, xu, uu], n, ns, nu)
    res = {k: np.asfortranarray(flat(v)) for k, v in rules.items()}
    res.update(g_0=np.asfortranarray(ss / 2), g_1=np.asfortranarray(lin + sig / 2), g_2=np.asfortranarray(flat(T2)[:, _folded(N, 2)[0]] / 2))
    if pruning:                                                                    # full tensors in (states, shocks, sigma)
        U2 = np.zeros((n, N + 1, N + 1))
        U2[:, :N, :N], U2[:, N, N] = T2, ss[:, 0]
        res.update(pruning_g_0=np.zeros((n, 1), order="F"), pruning_g_1=np.asfortranarray(np.hstack([lin, np.zeros((n, 1))])),
                   pruning_g_2=np.asfortranarray(flat(U2) / 2))
    if len(derivatives) == 3:
        T3 = _full([rules[k] for k in ("ghxxx", "ghxxu", "ghxuu", "ghuuu")], n, ns, nu)
        res["g_3"] = np.asfortranarray(1 / 6 * flat(T3)[:, _folded(N, 3)[0]])         # 1/6*ghxxx, as the library's: a .mod file can test it
        if pruning:
            U3 = np.zeros((n, N + 1, N + 1, N + 1))
            U3[:, :N, :N, :N] = T3
            U3[:, :N, N, N] = U3[:, N, :N, N] = U3[:, N, N, :N] = sig
            res["pruning_g_3"] = np.asfortranarray(1 / 6 * flat(U3))
    return res
