# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""One period of the law of motion at order 2 and above for many particles, in another order of the same sums
(``_ckernels/pfold.c``).  Used by the nonlinear filters where ``reflapack.regroup()`` is true; Dynare's Fortran routines
``local_state_space_iteration_3`` and ``local_state_space_iteration_k``, and at order 2 ``_ckernels/particle.c``, stay as the definition and
the fall-back.

* The Fortran routines take one particle, one variable and one term after the other; here the products of states and shocks are formed
  once for a block of particles and each block takes one matrix product.
* As in ``local_state_space_iteration_3`` a product of the same variables in another order is not formed again: the column of the
  tensor with increasing indices is multiplied by the number of its permutations.
* Columns that are exactly zero for all variables (a volatility or an exogenous process that enters linearly) are left out, and so are
  the shocks where all of them are zero (first stage of the auxiliary filter, measurement equations).
* The steady state is added last, to the sum of the deviations.

Numbers that are not finite are left to the Fortran routines.
"""
from __future__ import annotations

import functools
import math
import operator

import numpy as np

_BLOCK = 64              # particles per matrix product
_ORDER2_MIN = 200_000    # particles times (states + shocks) squared from which the blocks are faster at order 2 (measured)
_ready = {}


def _lib():
    from . import _ckernel
    L = _ckernel.lib()
    if L is None:
        return None
    if _ready.get("lib") is not L:
        import ctypes
        vp, i64 = ctypes.c_void_p, ctypes.c_int64
        L.pydyn_pfold.restype = ctypes.c_int
        L.pydyn_pfold.argtypes = [vp] + [i64] * 4 + [vp, i64, i64, vp, i64, vp] + [i64] * 4 + [vp, i64, vp, vp, i64] + [vp] * 4
        L.pydyn_cpf_propose.restype = ctypes.c_int
        L.pydyn_cpf_propose.argtypes = [i64] * 4 + [vp, i64, i64, vp] + [i64] * 4 + [vp] * 4 + [ctypes.c_double] + [vp] * 3
        _ready["gemm"] = ctypes.cast(_ckernel._numpy_blas().scipy_cblas_dgemm64_, vp)
        _ready["lib"] = L
    return L


@functools.lru_cache(maxsize=32)
def _folded(nv, order):
    """For the products of ``d = 2 .. order`` of ``nv`` variables with increasing indices, in lexicographic order: a list of
    ``(indices, position of the product of the first d - 1 of them in the list for d - 1, number of permutations)``."""
    out = [(np.arange(nv).reshape(-1, 1), None, np.ones(nv))]
    for d in range(2, order + 1):
        prev = out[-1][0]
        cnt = nv - prev[:, -1]
        par = np.repeat(np.arange(len(prev)), cnt)
        last = np.arange(len(par)) - np.repeat(np.cumsum(cnt) - cnt, cnt) + prev[par, -1]
        idx = np.column_stack([prev[par], last])
        run, perms = np.ones(len(idx)), np.full(len(idx), float(math.factorial(d)))
        for k in range(1, d):                            # d! / (product of the factorials of the numbers of equal indices)
            run = np.where(idx[:, k] == idx[:, k - 1], run + 1, 1.0)
            perms /= run
        out.append((idx, par, perms))
    return out


class Rule:
    """The tables of ``pydyn_pfold``.  ``terms``: rows ``(a, b, c, d)`` of the products ``a b`` (``c = -1``) or ``a b + c d`` that follow
    the ``nin`` inputs, factors before products; ``mats``: for each block of the result its (m x number of terms) coefficients."""

    def __init__(self, nin, terms, mats, cst, ss, pruned):
        nz = nin + len(terms)
        used = np.zeros((len(mats), nz), bool)
        for k, G in enumerate(mats):
            used[k] = (G != 0).any(axis=0)
        need = used.any(axis=0)
        parent = np.zeros(nz, bool)
        parent[:nin] = True
        for r in range(nz - 1, nin - 1, -1):             # a term is also needed where a needed one is made from it
            if need[r]:
                t = terms[r - nin]
                f = t[t >= 0]
                need[f] = parent[f] = True
        need[:nin] = True
        rows = np.concatenate([np.flatnonzero(need & parent), np.flatnonzero(need & ~parent)])
        new = np.full(nz + 1, -1)                        # (new[-1] = -1: no second product)
        new[rows] = np.arange(len(rows))
        self.nin, self.nz, self.kept = nin, len(rows), int(np.sum(need & parent))
        self.terms = np.ascontiguousarray(new[terms[rows[nin:] - nin]], np.int64).reshape(-1, 4)
        jobs, self.G = [], []
        for k, G in enumerate(mats):
            at = np.flatnonzero(used[k][rows])
            if not at.size:
                continue
            for run in np.split(at, np.flatnonzero(np.diff(at) > 4) + 1):        # short gaps (zeros) are filled
                lo, hi = int(run[0]), int(run[-1]) + 1
                jobs.append((k, lo, hi - lo))
                self.G.append(np.ascontiguousarray(G[:, rows[lo:hi]], float))
        self.jobs = np.array(jobs, np.int64).reshape(-1, 3)
        self.m, self.blocks = mats[0].shape[0], len(mats)
        self.cst, self.ss, self.pruned = np.ascontiguousarray(cst, float), np.ascontiguousarray(ss, float), pruned

    def __call__(self, X, E, shift=None):
        """``X`` (states x N, three blocks with pruning; ``shift`` is taken from every column), ``E`` (shocks x N, or None: a rule without shocks): ``y``, or
        ``(y, latent)``, or None where a number is not finite."""
        L = _lib()
        N = X.shape[1]
        q = 0 if E is None else E.shape[0]
        shift = np.zeros(X.shape[0]) if shift is None else np.ascontiguousarray(shift, float)
        ptr = np.array([g.ctypes.data for g in self.G] or [0], np.uintp)       # (made here: a copied or pickled rule has other arrays)
        out = np.empty((self.blocks * self.m, N))
        y = np.empty((self.m, N)) if self.pruned else None
        ok = L.pydyn_pfold(_ready["gemm"], N, _BLOCK, self.m, X.shape[0], X.ctypes.data, X.strides[0] // 8, X.strides[1] // 8,
                           shift.ctypes.data, q,
                           None if E is None else E.ctypes.data, *((0, 0) if E is None else (E.strides[0] // 8, E.strides[1] // 8)),
                           self.nz, self.kept, self.terms.ctypes.data, len(self.G), self.jobs.ctypes.data, ptr.ctypes.data, self.blocks,
                           self.cst.ctypes.data, self.ss.ctypes.data, out.ctypes.data, None if y is None else y.ctypes.data)
        if not ok:
            return None
        return (y, out) if self.pruned else out


def _joint2(n, q, ghxx, ghuu, ghxu, shocks):
    """The coefficients of the folded products of two of ``(x, u)`` (without ``shocks``: of x only)."""
    i2, _, p2 = _folded(n + q if shocks else n, 2)[1]
    G2 = np.empty((ghxx.shape[0], len(i2)))
    i, j = i2.T
    for s, G, col, f in ((j < n, ghxx, i * n + j, 0.5), ((i < n) & (j >= n), ghxu, i * q + (j - n), 0.5),
                         (i >= n, ghuu, (i - n) * q + (j - n), 0.5)):
        G2[:, s] = G[:, col[s]] * (f * p2[s])            # (x, u) counts twice among the permutations, ghxu once in the rule
    return G2


def _joint3(n, q, ghxxx, ghuuu, ghxxu, ghxuu, shocks):
    """The same for the products of three."""
    i3, _, p3 = _folded(n + q if shocks else n, 3)[2]
    G3 = np.empty((ghxxx.shape[0], len(i3)))
    i, j, k = i3.T
    a, b, c = i - n, j - n, k - n
    for s, G, col in ((k < n, ghxxx, (i * n + j) * n + k), ((j < n) & (k >= n), ghxxu, (i * n + j) * q + c),
                      ((i < n) & (j >= n), ghxuu, (i * q + b) * q + c), (i >= n, ghuuu, (a * q + b) * q + c)):
        G3[:, s] = G[:, col[s]] * (p3[s] / 6)
    return G3


def order3(ghx, ghu, ghxx, ghuu, ghxu, ghs2, ghxxx, ghuuu, ghxxu, ghxuu, ghxss, ghuss, ss, pruning, shocks=True):
    """The :class:`Rule` of ``local_state_space_iteration_3``, or None where it does not apply.  ``shocks``: False for a rule without them."""
    mats = [np.asarray(a, float) for a in (ghx, ghu, ghxx, ghuu, ghxu, ghxxx, ghuuu, ghxxu, ghxuu, ghxss, ghuss)]
    ghx, ghu, ghxx, ghuu, ghxu, ghxxx, ghuuu, ghxxu, ghxuu, ghxss, ghuss = mats
    ghs2, ss = np.asarray(ghs2, float).ravel(), np.asarray(ss, float).ravel()
    m, n = ghx.shape
    q = ghu.shape[1]
    if [a.shape for a in mats] != [(m, k) for k in (n, q, n * n, q * q, n * q, n ** 3, q ** 3, n * n * q, n * q * q, n, q)] \
            or ghs2.shape != (m,) or ss.shape != (m,) or not (m and n and q) \
            or not all(np.isfinite(a).all() for a in (*mats, ghs2, ss)):
        return None
    G2, G3 = _joint2(n, q, ghxx, ghuu, ghxu, shocks), _joint3(n, q, ghxxx, ghuuu, ghxxu, ghxuu, shocks)
    nu = q if shocks else 0
    nv = n + nu
    _, (i2, _, _), (i3, par3, _) = _folded(nv, 3)
    g1 = np.hstack([ghx, ghu[:, :nu]])
    lin3 = np.hstack([0.5 * ghxss, 0.5 * ghuss[:, :nu]])
    if not pruning:
        no = np.full(len(i2) + len(i3), -1)
        first = np.concatenate([i2[:, 0], nv + par3])
        terms = np.column_stack([first, np.concatenate([i2[:, 1], i3[:, 2]]), no, no])
        return Rule(nv, terms, [np.hstack([g1 + lin3, G2, G3])], ss + 0.5 * ghs2, ss, False)
    # inputs x1, x2, x3, u; terms: products of two of (x1, u), x1_i x2_j + x1_j x2_i (i < j) or x1_i x2_i, x2 u, products of three
    at = np.concatenate([np.arange(n), 3 * n + np.arange(nu)])                   # (x1, u) among the inputs
    nin = 3 * n + nu
    i, j = np.triu_indices(n)
    d = i == j
    mixed = np.column_stack([i, n + j, np.where(d, -1, j), np.where(d, -1, n + i)])
    a, b = np.repeat(np.arange(n), nu), np.tile(np.arange(nu), n)
    no2, nou, no3 = (np.full(k, -1) for k in (len(i2), len(a), len(i3)))
    terms = np.concatenate([np.column_stack([at[i2[:, 0]], at[i2[:, 1]], no2, no2]), mixed,
                            np.column_stack([n + a, 3 * n + b, nou, nou]), np.column_stack([nin + par3, at[i3[:, 2]], no3, no3])])
    z = lambda k: np.zeros((m, k))                                               # noqa: E731
    k2, kmx, k3 = len(i2), len(mixed) + len(a), len(i3)
    d1 = np.hstack([ghx, z(2 * n), ghu[:, :nu], z(k2 + kmx + k3)])
    d2 = np.hstack([z(n), ghx, z(n + nu), G2, z(kmx + k3)])
    d3 = np.hstack([lin3[:, :n], z(n), ghx, lin3[:, n:], z(k2), ghxx[:, i * n + j], ghxu.reshape(m, n, q)[:, :, :nu].reshape(m, -1), G3])
    zero = np.zeros(m)
    return Rule(nin, terms, [d1, d2, d3], np.concatenate([zero, 0.5 * ghs2, zero]), ss, True)


def order2(ghx, ghu, ghxx, ghuu, ghxu, constant, ss, pruning, shocks=True):
    """The :class:`Rule` of ``local_state_space_iteration_2``, or None.  With pruning the states are ``(x; x1)``, x1 the first-order one, and
    the result ``(y; y1)``."""
    mats = [np.asarray(a, float) for a in (ghx, ghu, ghxx, ghuu, ghxu)]
    ghx, ghu, ghxx, ghuu, ghxu = mats
    constant, ss = np.asarray(constant, float).ravel(), np.asarray(ss, float).ravel()
    m, n = ghx.shape
    q = ghu.shape[1]
    if [a.shape for a in mats] != [(m, k) for k in (n, q, n * n, q * q, n * q)] or constant.shape != (m,) or ss.shape != (m,) \
            or not (m and n and q) or not all(np.isfinite(a).all() for a in (*mats, constant, ss)):
        return None
    nu = q if shocks else 0
    G2, i2 = _joint2(n, q, ghxx, ghuu, ghxu, shocks), _folded(n + nu, 2)[1][0]
    first = n if pruning else 0                                                 # (x1, u) follow x
    no = np.full(len(i2), -1)
    terms = np.column_stack([first + i2[:, 0], first + i2[:, 1], no, no])
    if not pruning:
        return Rule(n + nu, terms, [np.hstack([ghx, ghu[:, :nu], G2])], constant, ss, False)
    z = lambda k: np.zeros((m, k))                                               # noqa: E731
    return Rule(2 * n + nu, terms, [np.hstack([ghx, z(n), ghu[:, :nu], G2]), np.hstack([z(n), ghx, ghu[:, :nu], z(len(i2))])],
                np.concatenate([constant, ss]), ss, False)


def order_k(g, ys, shocks=True, n=None):
    """The :class:`Rule` of ``local_state_space_iteration_k``: ``g[d]`` the folded tensor of degree d of ``(x, u)``, its rows those of the
    result (``dr.g_0 ...``: the coefficients include 1/d!), ``ys`` the steady state.  Without ``shocks``: the first ``n`` variables only."""
    order = len(g) - 1
    m, nv = g[1].shape
    fold = _folded(nv, order)
    if g[0].shape != (m, 1) or ys.shape != (m,) or not (m and nv) or not np.isfinite(ys).all() \
            or any(G.shape != (m, len(f[0])) or not np.isfinite(G).all() for G, f in zip(g[1:], fold)) or not np.isfinite(g[0]).all():
        return None
    mats = [G * f[2] for G, f in zip(g[1:], fold)]
    if not shocks:
        mats = [G[:, f[0][:, -1] < n] for G, f in zip(mats, fold)]
        nv, fold = n, _folded(n, order)
    terms, base = [], 0
    for f in fold[1:]:
        no = np.full(len(f[0]), -1)
        terms.append(np.column_stack([base + f[1], f[0][:, -1], no, no]))
        base = nv if base == 0 else base + len(terms[-2][:, 0])
    return Rule(nv, np.concatenate(terms), [np.hstack(mats)], ys + g[0][:, 0], ys, False)


def _plain(a):
    return type(a) is np.ndarray and a.dtype == np.float64 and a.ndim == 2 and a.strides[0] % 8 == 0 and a.strides[1] % 8 == 0


def _kept_rule(rf, key, arrays, make):
    """``make()``, kept with the reduced form for its next periods (as long as it has the same arrays)."""
    kept = rf.__dict__.setdefault("_pfold", {})
    old = kept.get(key)
    if old is None or len(old[0]) != len(arrays) or not all(map(operator.is_, old[0], arrays)):
        old = kept[key] = arrays, make()
    return old[1]


def _usable(X, E):
    from . import reflapack
    return reflapack.regroup() and _plain(X) and _plain(E) and X.shape[1] == E.shape[1] and X.shape[1] > 0 and X.size > 0 and E.size > 0 \
        and _lib() is not None


def worthwhile_2(rf, N):
    """Whether the blocks are faster at order 2, where the products of ``_ckernels/particle.c`` are the alternative."""
    return N * (rf.ghx.shape[1] + rf.ghu.shape[1]) ** 2 >= _ORDER2_MIN


def iterate_2(rf, X, epsilon, X_):
    """``local_state_space_iteration_2`` for a ``ReducedForm`` and states in levels (``X_``: the first-order ones, with pruning, or None):
    ``(y, y_)``, or None where the present code has to run."""
    n, N = X.shape
    if not _usable(X, epsilon) or n != rf.ghx.shape[1] or epsilon.shape[0] != rf.ghu.shape[1] or (X_ is not None and X_.shape != X.shape):
        return None
    shocks, pruning = bool(epsilon.any()), X_ is not None
    a = (rf.ghx, rf.ghu, rf.ghxx, rf.ghuu, rf.ghxu, rf.constant, rf.steadystate)
    rule = _kept_rule(rf, (2, pruning, shocks), a, lambda: order2(*a, pruning, shocks))
    ssv = rf.state_variables_steady_state
    y = None if rule is None else rule(np.concatenate([X, X_]) if pruning else X, epsilon if shocks else None, np.tile(ssv, 2) if pruning else ssv)
    if y is None:
        return None
    return (y[:rule.m], y[rule.m:]) if pruning else (y, None)


def iterate_3(rf, X, epsilon, pruning):
    """``local_state_space_iteration_3`` for a ``ReducedForm`` and states ``X`` in levels: ``y`` or ``(y, latent)``; None where the Fortran
    routine has to run."""
    if not _usable(X, epsilon):
        return None
    shocks = bool(epsilon.any())
    a = (rf.ghx, rf.ghu, rf.ghxx, rf.ghuu, rf.ghxu, rf.ghs2, rf.ghxxx, rf.ghuuu, rf.ghxxu, rf.ghxuu, rf.ghxss, rf.ghuss, rf.steadystate)
    if X.shape[0] != rf.ghx.shape[1] * (3 if pruning else 1) or epsilon.shape[0] != rf.ghu.shape[1]:
        return None
    rule = _kept_rule(rf, (3, pruning, shocks), a, lambda: order3(*a, pruning, shocks))
    ssv = rf.state_variables_steady_state
    return None if rule is None else rule(X, epsilon if shocks else None, np.tile(ssv, 3) if pruning else ssv)


def _order_k_tables(kdr, order, rows):
    """The folded tensors ``g_0 .. g_order`` and the steady state at ``rows`` (1-based positions in decision-rule order)."""
    r = np.asarray(rows, float).ravel().astype(int) - 1
    n = len(np.ravel(kdr["ys"]))
    g = [np.asarray(kdr[f"g_{d}"], float).reshape(n, -1, order="F")[r] for d in range(order + 1)]
    ys = np.asarray(kdr["ys"], float).ravel()[np.asarray(kdr["order_var"], float).ravel().astype(int) - 1][r]
    return g, ys


def iterate_k(rf, X, epsilon):
    """``local_state_space_iteration_k`` for a ``ReducedForm`` and states ``X`` in levels: ``y``, or None where the Fortran routine has to
    run."""
    if not _usable(X, epsilon) or X.shape[0] != rf.ghx.shape[1]:
        return None
    order, dr = int(rf.k_options["order"]), rf.k_dr
    shocks, n = bool(epsilon.any()), X.shape[0]

    def make():
        g, ys = _order_k_tables(dr, order, dr["restrict_var_list"])
        return order_k(g, ys, shocks, n) if g[1].shape[1] == n + epsilon.shape[0] else None
    a = tuple(dr[f"g_{d}"] for d in range(order + 1)) + (dr["ys"], dr["order_var"], dr["restrict_var_list"])
    rule = _kept_rule(rf, ("k", shocks, n, epsilon.shape[0]), a, make)
    return None if rule is None else rule(X, epsilon if shocks else None, rf.state_variables_steady_state)


def mex_3(args, pruning):
    """``local_state_space_iteration_3`` on its first 15 arguments (MATLAB's interpreter): ``y`` or ``(y, latent)``, or None."""
    a = [np.asarray(v, float) for v in args]
    if not all(v.ndim == 2 for v in a) or not _usable(*a[:2]) or a[0].shape[0] != a[2].shape[1] * (3 if pruning else 1) \
            or a[1].shape[0] != a[3].shape[1]:
        return None
    rule = order3(*a[2:], pruning)
    return None if rule is None else rule(*a[:2])


def mex_k(X, epsilon, udr, ys, rows):
    """``local_state_space_iteration_k``: ``udr`` the unfolded tensors ``[g_0, g_1, ...]`` (first index slowest), ``ys`` the steady state in
    decision-rule order, ``rows`` (0-based) the variables wanted; or None."""
    nv = X.shape[0] + epsilon.shape[0]
    if not _usable(X, epsilon) or any(G.shape != (len(ys), nv ** d) for d, G in enumerate(udr)) or not len(rows):
        return None
    g = [udr[0][rows]] + [G[rows][:, f[0] @ nv ** np.arange(d, -1, -1)] for d, (G, f) in enumerate(zip(udr[1:], _folded(nv, len(udr) - 1)))]
    rule = order_k(g, ys[rows])
    return None if rule is None else rule(X, epsilon)


# ====================================================================== the conditional particle filter
def propose(tmp, rows, nodes, w, wc, y, Hi):
    """``nonlinear_filters_corrected._propose`` after the law of motion: ``tmp`` (m x N K) its result, ``rows`` the observed variables, ``y``
    their data.  ``(means q x N, roots N x q x q, log densities)``, equal up to rounding (triangular solves in place of LU, sums in order), or
    None: a particle needs the care of the Python code, or no kernels."""
    L = _lib()
    q, K = nodes.shape[:2]
    N, p = tmp.shape[1] // K, len(rows)
    nd = nodes.reshape(q, K, -1) if nodes.ndim == 2 else nodes
    if L is None or not _plain(tmp) or nd.dtype != np.float64 or not N or nd.shape[2] not in (1, N):
        return None
    O = np.ascontiguousarray(tmp[rows, :])
    w, wc, y, Hi = (np.ascontiguousarray(a, float) for a in (w, wc, y, Hi))
    mu, R, ld = np.empty((q, N)), np.empty((N, q, q)), np.empty(N)
    if L.pydyn_cpf_propose(p, q, K, N, O.ctypes.data, N * K, 1, nd.ctypes.data, *(s // 8 for s in nd.strides), nd.shape[2], w.ctypes.data,
                           wc.ctypes.data, y.ctypes.data, Hi.ctypes.data, p * math.log(2 * math.pi), mu.ctypes.data, R.ctypes.data,
                           ld.ctypes.data):
        return None
    return mu, R, ld
