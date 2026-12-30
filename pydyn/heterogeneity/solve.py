# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Port of matlab/+heterogeneity/solve.m of Dynare 7.2 (Copyright (C) 2025-2026 Dynare Team, author Normann Rion,
# GPL-3.0-or-later), modified in 2026.
"""``heterogeneity.solve``: the first-order solution in the sequence space (Auclert, Bardóczy, Rognlie and Straub 2021).

1. The responses of the policies to news about each aggregate input, 0 to T-1 periods ahead, backwards in time; with each the change of the
   aggregates (``curlyYs``) and of the distribution (``curlyDs``).  Dynare keeps the responses of all variables at all horizons in one
   array; here one horizon is kept, and only the variables that matter (states, summed variables, variables with a lead).
2. The expectations of the summed variables t periods ahead, and the "fake news" matrices ``F`` = expectations' * curlyDs; ``J_ha`` sums them
   along the diagonals.
3. The aggregate equations stacked over T periods, ``G`` = -(derivatives by the endogenous) \\ (derivatives by the shocks).  In Octave mode the
   full matrix is factorised as Dynare does; the default mode first substitutes the variables whose own block is a multiple of the
   identity, which leaves a small dense system."""
from __future__ import annotations

import re

import numpy as np

from .. import reflapack as _rl
from ..matlab import MatlabError, ReadHooks, SparseMatrix, Struct, _F, ret
from . import kernels as K
from ..dynare_bugs import dynare_bug


def _pages(A, B):
    """A(:, :, i) \\ B(:, :, i) for all pages."""
    n = A.shape[2]
    X = np.empty(B.shape, order="F")
    if _rl.exact():
        for i in range(n):
            X[:, :, i] = _rl.mldivide(A[:, :, i], B[:, :, i])
        return X
    a, b = np.moveaxis(A, 2, 0), np.moveaxis(B, 2, 0)
    try:
        return np.asfortranarray(np.moveaxis(np.linalg.solve(a, b), 0, 2))
    except np.linalg.LinAlgError:
        for i in range(n):
            try:
                X[:, :, i] = np.linalg.solve(a[i], b[i])
            except np.linalg.LinAlgError:
                X[:, :, i] = np.linalg.lstsq(a[i], b[i], rcond=None)[0]
        return X


def _page_product(A, B):
    if _rl.exact():
        return np.stack([_rl.mtimes(A[:, :, i], B[:, :, i]) for i in range(A.shape[2])], axis=2)
    return np.einsum("ilk,ljk->ijk", A, B)


def agents(H, A, T):
    """(curlyYs T x N_Y x N_Ix, curlyDs T x N_om x N_Y, F T x T x N_Y x N_Ix)"""
    nh, Mu, dF = H.nh, A["Mu"], A["dF"]
    exact = _rl.exact()
    n = 3 * nh + H.nx
    inputs = np.unique(H.g1_col[(H.g1_col > n) & (H.g1_col <= n + 3 * H.n_agg + H.n_exo)]) - 1
    ny, st = len(inputs), H.state_var
    ix = np.array([a[2] - 1 if a[0] == "sum" else -1 for a in H.aggregates], int)
    # two states or more, and a choice at the last grid point (its weight on the point below is zero)
    w = np.atleast_2d(A["pol_w"])
    top = w.shape[1] > 1 and bool(np.any(w == 0)) and \
        not dynare_bug("het-top-of-grid-derivative", getattr(H.model, "_replicate_dynare_bugs", False), H.model)
    Ex = K.expected_dx(A["x_bar"], A["pol_ind"], A["pol_w"], A["pol_inv_h"], Mu, A["pol_dims"], top)
    lead = dF[:, 2 * nh:3 * nh]
    f = dF[:, nh:2 * nh].copy(order="F")
    f[:, st] += _page_product(lead, Ex)
    leads = np.array([l for l in range(nh) if np.any(lead[:, l] != 0)], int)
    keep = np.array(sorted(set(st.tolist()) | set(ix.tolist()) | set(leads.tolist())), int)
    Z = -_pages(f, np.concatenate([lead[:, leads], dF[:, inputs]], axis=1))
    at = {v: i for i, v in enumerate(keep)}
    Nom = A["Nom"]
    cY, cD = np.zeros((T, ny, len(ix)), order="F"), np.empty((T, Nom, ny), order="F")
    pol = K.corners(A["pol_ind"], A["pol_w"], A["pol_dims"]) if not exact else (np.zeros(0, np.int32), np.zeros(0))
    if exact and K.lib() is None:
        pol = K.corners(A["pol_ind"], A["pol_w"], A["pol_dims"])
    if ny:
        K.backward(exact, T, [at[v] for v in leads], Z[keep, :len(leads)], Z[keep, len(leads):], pol, Mu, A["Phi_e"],
                   None if A["same_grid"] else A["Phi"], [at[v] for v in st], [at[v] for v in ix], A["hist"],
                   (A["d_ind"], A["d_w"], A["d_inv_h"]), A["d_dims"], cD, cY, top)
    F = np.empty((T, T, ny, len(ix)), order="F")
    idx, beta = K.corners(A["d_ind"], A["d_w"], A["d_dims"])
    E = np.empty((Nom, T - 1, len(ix)), order="F")
    for j, v in enumerate(ix):
        e = A["d_x_bar"][v]
        for s in range(T - 1):
            if s:
                e = K.expected_y(idx, beta, e[:, None], Mu)[:, 0]
            e = e - np.cumsum(e)[-1] / Nom
            E[:, s, j] = e
    for j in range(len(ix)):
        F[0, :, :, j] = cY[:, :, j]
        for i in range(ny):
            F[1:, :, i, j] = K.expectation_products(exact, E[:, :, j], cD[:, :, i])
    return cY, cD, F


def ha_jacobian(F):
    """compute_heterogeneous_jacobian: every element plus the one before it on its diagonal."""
    J = F.copy(order="F")
    for t in range(1, J.shape[0]):
        J[1:, t] += J[:-1, t - 1]
    return J


class Aggregate:
    """The stacked aggregate equations: for each pair (equation, variable) the numbers on the main diagonal, the one below (lag) and the one
    above (lead), and the dense blocks of the agents."""

    def __init__(self, H, A, indices, J, T):
        self.T, self.n, self.m = T, H.n_agg, H.n_exo
        n, dG = self.n, np.asarray(A["dG"].toarray())
        self.bands = (dG[:, :n], dG[:, n:2 * n], dG[:, 2 * n:3 * n])           # lag, current, lead
        self.shocks, self.dense, self.dense_x = dG[:, 3 * n:], [], []
        row = [e - 1 for t, e in H.aux_vars if t == 14]
        Y = indices["Y"]["ind_in_dG"]
        at = {k: np.ravel(Y[k]).astype(int) - 1 for k in ("lag", "current", "lead", "exo")}
        have = set((np.flatnonzero(np.atleast_2d(H.lead_lag)[0]) + 0).tolist())
        for i, r in enumerate(row):
            k = 0
            for v in at["lag"]:
                if v not in have and dynare_bug("het-lagged-input-stops", getattr(H.model, "_replicate_dynare_bugs", False), H.model):
                    raise MatlabError(f"index (0,_): subscripts must be either integers 1 to (2^63)-1 or logicals (Dynare stops here because "
                                      f"{H.agg_names[v]} has a lag in the agents' equations and in no aggregate equation; add the equation "
                                      f"{H.agg_names[v]}_lag = {H.agg_names[v]}(-1) to the model block and use {H.agg_names[v]}_lag)")
                self.dense.append((r, v, -J[:, 1:, k, i], 0))
                k += 1
            for v in at["current"]:
                self.dense.append((r, v, -J[:, :, k, i], 0))
                k += 1
            for v in at["lead"]:
                self.dense.append((r, v, -J[:, :-1, k, i], 1))
                k += 1
            for v in at["exo"]:
                self.dense_x.append((r, v, -J[:, :, k, i]))
                k += 1

    def band(self, r, c):
        """The T x T block of the aggregate equation r and the variable c, without the agents."""
        T, B = self.T, np.zeros((self.T, self.T), order="F")
        lag, cur, lead = (b[r, c] for b in self.bands)
        i = np.arange(T)
        B[i, i] = cur
        B[i[1:], i[:-1]] = lag
        B[i[:-1], i[1:]] = lead
        return B

    def blocks(self):
        out = {}
        for r in range(self.n):
            for c in range(self.n):
                if any(b[r, c] != 0 for b in self.bands):
                    out[r, c] = self.band(r, c)
        for r, c, B, at in self.dense:
            if (r, c) not in out:
                out[r, c] = np.zeros((self.T, self.T), order="F")
            out[r, c][:, at:at + B.shape[1]] += B
        return out

    def rhs(self):
        T, X = self.T, np.zeros((self.n * self.T, self.m * self.T), order="F")
        i = np.arange(T)
        for r, c in zip(*np.nonzero(self.shocks)):
            X[r * T + i, c * T + i] = self.shocks[r, c]
        for r, c, B in self.dense_x:
            X[r * T:(r + 1) * T, c * T:(c + 1) * T] += B
        return X

    def solve(self):
        """The n T x m T matrix G."""
        T, n = self.T, self.n
        blocks, X = self.blocks(), self.rhs()
        if _rl.exact():
            S = np.zeros((n * T, n * T), order="F")
            for (r, c), B in blocks.items():
                S[r * T:(r + 1) * T, c * T:(c + 1) * T] = B
            del blocks
            np.negative(S, out=S)
            return _rl.mldivide(S, X)
        return self._substitute(blocks, X)

    def _substitute(self, blocks, X):
        T, n = self.T, self.n
        diag = {}                                                               # (r, c) -> d where the block is d * identity
        for r in range(n):
            for c in range(n):
                lag, cur, lead = (b[r, c] for b in self.bands)
                if cur != 0 and lag == 0 and lead == 0:
                    diag[r, c] = cur
        for r, c, _, _ in self.dense:
            diag.pop((r, c), None)
        rows, cols = {r: {} for r in range(n)}, {c: set() for c in range(n)}
        for (r, c), B in blocks.items():
            rows[r][c] = B
            cols[c].add(r)
        rhs = {r: X[r * T:(r + 1) * T].copy(order="F") for r in range(n)}
        left, steps, dense = set(range(n)), [], {(r, c) for r, c, _, _ in self.dense}
        size = [max(np.max(np.abs(b[r])) for b in self.bands) for r in range(n)]
        while True:
            # the variable whose substitution makes the fewest new blocks; its coefficient must not be small in its equation
            best = None
            for (r, c), d in diag.items():
                if abs(d) < 0.05 * size[r]:
                    continue
                cost = (len(rows[r]) - 1) * (len(cols[c]) - 1)
                if best is None or cost < best[0]:
                    best = (cost, r, c, d)
            if best is None:
                break
            _, r, c, d = best
            piv = rows.pop(r)
            piv.pop(c)
            for k in piv:
                cols[k].discard(r)
            for q in sorted(cols[c] - {r}):
                L = rows[q].pop(c)
                L = L / d
                if (q, c) in diag:
                    s = diag[q, c] / d

                    def mul(B, s=s):
                        return s * B
                else:
                    band = self._banded(L)

                    def mul(B, L=L, band=band):
                        return L @ B if band is None else band(B)
                for k, B in piv.items():
                    if k in rows[q]:
                        rows[q][k] = rows[q][k] - mul(B)
                    else:
                        rows[q][k] = -mul(B)
                        cols[k].add(q)
                    diag.pop((q, k), None)
                rhs[q] = rhs[q] - mul(rhs[r])
            cols.pop(c)
            steps.append((c, d, piv, rhs.pop(r)))
            left.discard(c)
            diag = {k: v for k, v in diag.items() if k[0] != r and k[1] != c}
        rest_r, rest_c = sorted(rows), sorted(left)
        G = np.empty((n * T, X.shape[1]), order="F")
        if rest_c:
            pos = {c: i for i, c in enumerate(rest_c)}
            S = np.zeros((len(rest_r) * T, len(rest_c) * T), order="F")
            Y = np.empty((len(rest_r) * T, X.shape[1]), order="F")
            for i, r in enumerate(rest_r):
                for c, B in rows[r].items():
                    S[i * T:(i + 1) * T, pos[c] * T:(pos[c] + 1) * T] = B
                Y[i * T:(i + 1) * T] = rhs[r]
            try:
                Z = np.linalg.solve(S, -Y)
            except np.linalg.LinAlgError:
                _rl._warn_singular(0.0)
                Z = np.linalg.lstsq(S, -Y, rcond=None)[0]
            for c, i in pos.items():
                G[c * T:(c + 1) * T] = Z[i * T:(i + 1) * T]
        for c, d, piv, y in reversed(steps):
            y = -y
            for k, B in piv.items():
                y -= B @ G[k * T:(k + 1) * T]
            G[c * T:(c + 1) * T] = y / d
        return G

    @staticmethod
    def _banded(L):
        """A product with a tridiagonal block, or None if the block is dense."""
        if np.count_nonzero(L[:, 0]) > 2 or np.count_nonzero(L) > 3 * L.shape[0] - 2:
            return None
        a, b, c = np.diag(L), np.diag(L, -1), np.diag(L, 1)
        if np.count_nonzero(a) + np.count_nonzero(b) + np.count_nonzero(c) != np.count_nonzero(L):
            return None

        def mul(B):
            out = a[:, None] * B
            out[1:] += b[:, None] * B[:-1]
            out[:-1] += c[:, None] * B[1:]
            return out
        return mul


def _field(text):
    return re.sub(r"\W", "_", text)


def entries(H, A):
    """``dr.J`` and what to call when it is read (None: it is as Dynare's).  Where Dynare's loops overwrite entries or misfile
    them, the corrected structure unless Dynare's is asked for.  Nothing in Dynare or pydyn reads the field, so only a read by
    the MATLAB lines of the .mod file warns."""
    right = _entries(H, A, False)
    try:
        dynare = _entries(H, A, True)
    except MatlabError as exc:
        dynare = exc
    if isinstance(dynare, Struct) and _same(right, dynare):
        return right, None
    replicate = bool(getattr(H.model, "_replicate_dynare_bugs", False))

    def read():
        dynare_bug("het-dr-j-overwritten", replicate, H.model)
    if not replicate:
        return right, read
    if isinstance(dynare, MatlabError):                   # Dynare stops here, read or not
        read()
        raise dynare
    return dynare, read


def _same(a, b):
    return a.keys() == b.keys() and all(a[k].keys() == b[k].keys() and all(np.array_equal(a[k][v], b[k][v]) for v in a[k]) for k in a)


def _entries(H, A, bug):
    """``dr.J``: for each aggregate equation and variable the date and the value of the derivative.  Dynare walks through the blocks current
    (which it files under date 0), lag (-1), lead (1) and shocks (0)."""
    dr = Struct()
    S, n = A["dG"], H.n_agg
    eq = None
    cols = np.repeat(np.arange(S.shape[1]), np.diff(S.indptr))
    for first, date, names in ((n, 0, H.agg_names), (0, -1, H.agg_names), (2 * n, 1, H.agg_names), (3 * n, 0, H.exo_names)):
        for r, c, v in zip(S.indices.tolist(), cols.tolist(), S.data.tolist()):
            if not first <= c < first + (n if first < 3 * n else H.n_exo):
                continue
            if r < H.n_agg_orig:
                eq = _field("res_" + H.tags.get(r + 1, str(r + 1)))
            elif not bug:
                eq = _field("res_" + H.agg_names[r])
            if eq is None:
                raise MatlabError("'eq' undefined")
            f, x = dr.setdefault(eq, Struct()), np.array([[float(date), v]])
            name = names[c - first]
            f[name] = np.vstack([f[name], x]) if name in f and (date == -1 or not bug) else x
    return dr


def solve(H, opt, fields, A):
    """``dr = heterogeneity.solve(M_, options_het_solve, oo_het)``"""
    T = int(opt["truncation_horizon"])
    if T < 2:
        raise MatlabError("heterogeneity_solve: truncation_horizon must be at least 2")
    if "dF" not in A:
        raise MatlabError("invalid use of undefined value")
    if H.n_agg_orig == 0:
        raise MatlabError("heterogeneity_solve: the model has no aggregate equations")
    indices, sizes = fields["indices"], fields["sizes"]
    cY, cD, F = agents(H, A, T)
    J = ha_jacobian(F)
    G = Aggregate(H, A, indices, J, T).solve()
    dr = Struct(G=Struct())
    for i, v in enumerate(H.agg_names):
        for j, e in enumerate(H.exo_names):
            dr["G"].setdefault(v, Struct())[e] = ret(np.array(G[i * T:(i + 1) * T, j * T:(j + 1) * T], order="F"))
    names = indices["Y"]["names"]
    inputs = [v + s for k, s in (("lag", "_lag"), ("current", ""), ("lead", "_lead"), ("exo", "")) for v in names[k].items]
    for j, (op, _, v) in enumerate(H.aggregates):
        out = f"{op.upper()}_{H.names[v - 1]}"
        for k, u in enumerate(inputs):
            for f, X in (("J_ha", J), ("F", F)):
                dr.setdefault(f, Struct()).setdefault(out, Struct())[u] = ret(X[:, :, k, j])
    dr["J"], read = entries(H, A)
    shape = [T] + [int(sizes["shocks"][s]) for s in H.shocks] + [int(sizes["d"]["states"][s]) for s in H.states]
    for j, (_, _, v) in enumerate(H.aggregates):
        for k, u in enumerate(inputs):
            dr.setdefault("curlyYs", Struct()).setdefault(u, Struct())[H.names[v - 1]] = ret(cY[:, k, j].reshape(-1, 1).copy())
    for k, u in enumerate(inputs):
        dr.setdefault("curlyDs", Struct())[u] = ret(cD[:, :, k].reshape(shape, order="F"))
    return dr if read is None else ReadHooks(dr, {"J": read})
