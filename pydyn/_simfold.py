# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Simulations at orders 2 and 3 in another order of the same sums (``_ckernels/simfold.c``), used by
``simulate.simulate_batch`` where ``reflapack.regroup()`` is true; its loops stay as the definition and the fall-back.

* a product ``x_i x_j`` (``x_i x_j x_k``) of symmetric terms is formed once: the columns of ``ghxx``, ``ghuu``, ``ghxxx`` ... for the
  permutations of the same indices are added up beforehand ("folded");
* with pruning the first-order states follow a linear recursion of their own, the second-order ones a linear recursion driven by
  them, and so on: only the recursions go period by period, the rest is one matrix product per block of periods;
* without pruning only the state rows are evaluated period by period, the other variables once per block.

The states are kept as deviations from the steady state throughout (the loops add it and take it off again every period).
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

_ready = {}
_BLOCK = 256            # periods per matrix product, fewer for large models (the terms of a block are held in memory)
_BLOCK_DOUBLES = 2 ** 20


def _lib():
    from . import _ckernel
    L = _ckernel.lib()
    if L is None:
        return None
    if _ready.get("lib") is not L:
        import ctypes
        B = _ckernel._numpy_blas()
        vp, i = ctypes.c_void_p, ctypes.c_int
        L.pydyn_sim_set_blas.restype = None
        L.pydyn_sim_set_blas.argtypes = [vp, vp]
        L.pydyn_sim_set_blas(ctypes.cast(B.scipy_cblas_dgemm64_, vp), ctypes.cast(B.scipy_cblas_dgemv64_, vp))
        L.pydyn_sim_full.restype = i
        L.pydyn_sim_full.argtypes = [i] * 7 + [vp] * 10
        L.pydyn_sim_pruned.restype = i
        L.pydyn_sim_pruned.argtypes = [i] * 6 + [vp] * 13
        _ready["lib"] = L
    return L


def _fold2(G, n):
    """Columns (i, j) and (j, i) of an (N, n*n) tensor added, in the order i <= j."""
    i, j = np.triu_indices(n)
    F = G[:, i * n + j]
    F[:, i != j] += G[:, j[i != j] * n + i[i != j]]
    return F


def _fold3(G, n):
    """All permutations of (i, j, k) of an (N, n**3) tensor added, in the order i <= j <= k."""
    pos = {c: p for p, c in enumerate(combinations_with_replacement(range(n), 3))}
    idx = np.array([pos[tuple(sorted((i, j, k)))] for i in range(n) for j in range(n) for k in range(n)], int)
    F = np.zeros((len(pos), G.shape[0]))
    np.add.at(F, idx, G.T)
    return F.T


def simulate(dr, order, pruning, ys, ov, ipred, sv, shocks, y0):
    """``shocks`` (R, T, n_exo), ``y0`` (R, n) in levels; returns (R, T, n), or None (no kernels, a rule this does not take,
    or a path that is not finite: the loops then give their own NaN and Inf)."""
    L = _lib()
    if L is None or order not in (2, 3):
        return None
    R, T, ne = shocks.shape
    n, nx = len(ys), len(sv)
    ghx, ghu = np.asarray(dr["ghx"], float), np.asarray(dr["ghu"], float)
    if ghx.shape != (n, nx) or ghu.shape != (n, ne) or len(ov) != n:
        return None
    half_s2 = 0.5 * np.asarray(dr["ghs2"], float).ravel()
    ghxu = np.asarray(dr["ghxu"], float)
    G2 = np.hstack([0.5 * _fold2(np.asarray(dr["ghxx"], float), nx), 0.5 * _fold2(np.asarray(dr["ghuu"], float), ne), ghxu])
    G3 = cubic = None
    if order == 3:
        g = {k: np.asarray(dr[k], float) for k in ("ghxx", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")}
        i, j = np.triu_indices(nx)
        xxu = g["ghxxu"].reshape(n, nx, nx, ne)
        Fxxu = xxu[:, i, j, :].copy()
        Fxxu[:, i != j, :] += xxu[:, j[i != j], i[i != j], :]
        i, j = np.triu_indices(ne)
        xuu = g["ghxuu"].reshape(n, nx, ne, ne)
        Fxuu = xuu[:, :, i, j].copy()
        Fxuu[:, :, i != j] += xuu[:, :, j[i != j], i[i != j]]
        cubic = np.hstack([_fold3(g["ghxxx"], nx) / 6, _fold3(g["ghuuu"], ne) / 6, 0.5 * Fxxu.reshape(n, -1),
                           0.5 * Fxuu.reshape(n, -1)])          # the order of cubic() in simfold.c
        if pruning:
            G3 = np.asfortranarray(np.hstack([g["ghxx"], ghxu, cubic, 0.5 * g["ghxss"], 0.5 * g["ghuss"]]))
        else:
            ghx, ghu = ghx + 0.5 * g["ghxss"], ghu + 0.5 * g["ghuss"]
    if pruning:
        nz = (G3 if order == 3 else G2).shape[1]
    else:
        G = np.hstack([ghx, ghu, G2] + ([] if cubic is None else [cubic]))
        nz = G.shape[1]
    B = int(max(1, min(T, _BLOCK, max(16, _BLOCK_DOUBLES // max(1, nz)))))
    f = np.asfortranarray
    ov64, ipred = np.ascontiguousarray(ov, np.int64), np.ascontiguousarray(ipred, np.int64)
    ys_ov = np.ascontiguousarray(ys[ov], float)
    shocks = np.ascontiguousarray(shocks)
    x0 = np.ascontiguousarray(y0[:, sv] - ys[sv], dtype=float)
    out = np.empty((R, T, n))
    a = lambda *x: [None if v is None else v.ctypes.data for v in x]     # noqa: E731
    if pruning:
        cst = np.ascontiguousarray(half_s2)
        args = (f(ghx), f(ghu), f(ghx[ipred]), f(ghu[ipred]), f(G2), G3, cst, ys_ov, ov64, ipred, shocks, x0, out)
        ok = L.pydyn_sim_pruned(R, T, n, nx, ne, B, *a(*args))
    else:
        G = f(G)
        cst = np.ascontiguousarray(half_s2)
        args = (G, f(G[ipred]), cst, np.ascontiguousarray(cst[ipred]), ys_ov, ov64, ipred, shocks, x0, out)
        ok = L.pydyn_sim_full(order == 3, R, T, n, nx, ne, B, *a(*args))
    if not ok or not np.isfinite(out).all():
        return None
    return out
