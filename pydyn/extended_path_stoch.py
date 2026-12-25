# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 2013-2026 Dynare Team, https://www.dynare.org), modified in
# 2026: matlab/ep/solve_stochastic_perfect_foresight_model_0.m, solve_stochastic_perfect_foresight_model_1.m, ep_problem_0.m,
# ep_problem_1.m, setup_integration_nodes.m, cubature_with_gaussian_weight.m, gauss_hermite_weights_and_nodes.m,
# cartesian_product_of_sets.m, get_block_world_nbr.m.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The stochastic extended path with the full tree of future innovations (``options_.ep.stochastic.algo = 0``) or the sparse tree
(``algo = 1``, ``ep_problem_1.m``), the integration rules ``Tensor-Gaussian-Quadrature``, ``Unscented`` and ``Stroud-Cubature-3/5``
(``cubature_with_gaussian_weight.m``) and the hybrid correction of the last integrated period (``hybrid_order``: ``0.5*ghs2`` of the
order-2 rule, ``g_0`` of the k-order rule above 2).

For ``order = k`` the shocks of the ``k`` first periods ahead are integrated over a tree of ``nnodes`` branches per period; later
periods are perfect foresight with the shocks at their mean.  The stacked system is the one of ``ep_problem_0.m``, assembled here
with the same index bookkeeping (the unknowns are the endogenous variables of the nodes of the tree in the order Dynare uses), and
solved with the trust region of ``dynare_solve`` (``solve_algo = 9``).

Not implemented (refused by the caller): models whose maximum lag or lead differs from one.
"""
from __future__ import annotations

import os

import warnings

import numpy as np
from scipy import sparse

from . import extended_path as _ep
from . import reflapack as _rl
from .dynare_bugs import dynare_bug
from .extended_path import _pf
from .stacked_lu import StackedLU


class SEPError(Exception):
    pass


#: PYDYN_EP_BATCH=0 evaluates the model one period at a time in the tree problems (the results are the same bit for bit)
BATCH = os.environ.get("PYDYN_EP_BATCH", "1") != "0"


def _batch_head(m, Z, XI, params, ss, n3, res=True, jac=True):
    """The residuals (B, n) and Jacobians (B, n, 3 n) (without the exogenous columns) of the requests ``Z`` (list of 3 n vectors)
    and ``XI`` (the exogenous variables of each), all at once; zeros for the part that is not asked for."""
    Z, XI = np.array(Z), np.array(XI)
    n = m.n_endo
    return (m.dynamic_resid_batch(Z, XI, params, ss) if res else np.zeros((len(Z), n)),
            m.dynamic_jac_batch(Z, XI, params, ss)[:, :, :n3] if jac else np.zeros((len(Z), n, n3)))


class _Assembly:
    """A sparse matrix built again and again from triplets: while the positions are the same and no two entries fall on the same place,
    only the values are put into the structure ``build`` made the first time."""

    def __init__(self):
        self.rows = None

    def __call__(self, vals, rows, cols, split, build):
        if self.rows is None or self.split != split or not np.array_equal(rows, self.rows) or not np.array_equal(cols, self.cols):
            self.rows, self.cols, self.split = rows, cols, split
            pat = build(np.arange(1, len(vals) + 1, dtype=float), rows, cols)
            self.perm = pat.data.astype(np.intp) - 1 if pat.nnz == len(vals) and pat.has_sorted_indices else None
            self.pat = pat
        if self.perm is None:
            return build(vals, rows, cols)
        A = sparse.csc_matrix((vals[self.perm], self.pat.indices.copy(), self.pat.indptr.copy()), shape=self.pat.shape)
        A.has_canonical_format = True
        return A


def _batch_sparse(m, Z, XI, params, ss, n3, sel, chunk=512, res=True):
    """For each request: the residuals (B, n) and the non-zeros of ``jac[:, :n3][:, sel]`` as ``(b, row, col, value)`` arrays in the
    order of ``np.nonzero(sub.T)[::-1]`` period by period (``sub`` the block of one period)."""
    n = m.n_endo
    d1 = m.dynamic_resid_batch(Z, XI, params, ss) if res else None
    pos = np.full(m.jac_dims[1], -1)
    pos[np.asarray(sel)] = np.arange(len(sel))
    pc = pos[m.jac_cols]
    keep = pc >= 0                                      # the structural non-zeros inside the block
    pc, pr = pc[keep], m.jac_rows[keep]
    key = pc.astype(np.int64) * n + pr
    by = np.argsort(key, kind="stable")
    if key.size and (np.diff(key[by]) > 0).all():       # each position once: the order of np.nonzero is that of the sorted positions
        pc, pr = pc[by], pr[by]
        vals = m.dynamic_jac_values_batch(Z, XI, params, ss)[:, np.flatnonzero(keep)[by]]
        at = np.flatnonzero(vals)
        b, q = np.divmod(at, vals.shape[1])
        return d1, b, pr[q], pc[q], vals.reshape(-1)[at]
    bs, rs, cs, vs = [], [], [], []
    for a in range(0, len(Z), chunk):
        vals = m.dynamic_jac_values_batch(Z[a:a + chunk], XI[a:a + chunk], params, ss)[:, keep]
        G = np.zeros((vals.shape[0], len(sel), n))      # transposed block: np.nonzero then runs through it as nonzero(sub.T) does
        G[:, pc, pr] = vals
        b, c, r = np.nonzero(G)
        bs.append(b + a)
        rs.append(r)
        cs.append(c)
        vs.append(G[b, c, r])
    cat = np.concatenate
    return d1, cat(bs), cat(rs), cat(cs), cat(vs)


def _tail(self, Y, x, res, offc, offr, want_res=True, want_jac=True):
    """The periods after the integrated ones (``i = order + 2 .. P``) of every world: perfect foresight at the mean of the shocks.
    ``offc``/``offr`` (W,) are the column/row offsets of the first of them in each world.  Fills ``res`` and returns the
    ``(rows, cols, vals)`` of the Jacobian blocks (all worlds, all periods) -- the same entries ``problem`` collects one period at a
    time, with the periods evaluated at once."""
    m, n, order, P, W = self.model, self.n, self.order, self.periods, self.world_nbr
    n3, T = 3 * n, P - order - 1
    if T <= 0:
        return [], [], []
    idx = (order + 1) * n + n * np.arange(T)[:, None] + np.arange(n3)[None, :]
    Z = np.ascontiguousarray(Y[:, :W].T[:, idx].reshape(W * T, n3))
    XI = np.tile(np.asarray(x)[order + 2:P + 1], (W, 1))
    last = (np.arange(W * T) % T) == T - 1
    rows, cols, vals = [], [], []
    for mask, sel in ((~last, self.i_cols_j), (last, self.i_cols_T)):
        g = np.flatnonzero(mask)
        if not g.size:
            continue
        jw, t = g // T, g % T
        if not want_jac:
            res[:, order + 1 + t, jw] = m.dynamic_resid_batch(Z[g], XI[g], self.params, self.ss).T
            continue
        d1, b, ir, ic, v = _batch_sparse(m, Z[g], XI[g], self.params, self.ss, n3, sel, res=want_res)
        if want_res:
            res[:, order + 1 + t, jw] = d1.T
        bj, bt = jw[b], t[b]
        rows.append(offr[bj] + bt * (W * n) + ir)
        cols.append(offc[bj] + bt * (W * n) + self.icA[ic])
        vals.append(v)
    return rows, cols, vals


class _Probe:
    """Stands for the model while :class:`_Plan` reads the structure of a tree off ``problem``: request ``b`` has the "residuals" 0 and
    the "derivative" ``1 + b nnz + k`` at the ``k``-th structural non-zero."""

    def __init__(self, model):
        self.model, self.n_endo, self.count = model, model.n_endo, 0
        self.jac_dims, self.jac_rows, self.jac_cols = model.jac_dims, model.jac_rows, model.jac_cols
        self.Z, self.X, self.first = [], [], []

    def dynamic_jac_values_batch(self, Z, X, params, ss):
        b = self.count + np.arange(len(Z))
        self.count += len(Z)
        self.Z.append(np.array(Z))
        self.X.append(np.array(X))
        nnz = len(self.jac_rows)
        return 1.0 + b[:, None] * float(nnz) + np.arange(nnz)

    def dynamic_jac_batch(self, Z, X, params, ss):
        v = self.dynamic_jac_values_batch(Z, X, params, ss)
        g = np.zeros((len(v),) + tuple(self.jac_dims))
        g[:, self.jac_rows, self.jac_cols] = v
        return g


class _Plan:
    """The stacked problem of a tree as index lists: every evaluation of the model takes its arguments from the unknowns, the initial and
    the terminal condition, the exogenous path and the nodes; residuals and Jacobian are fixed linear combinations (the weights of the
    nodes) of the values.  The lists are read off ``problem``, the definition, called once on numbers that stand for positions.

    Against ``problem`` the terms of the weighted sums are the same, added up in another order, and derivatives that happen to be zero
    stay in the sparse matrix."""

    def __init__(self, tree):
        m, n, P = tree.model, tree.n, tree.periods
        dim, nx, nn = tree.dimension, m.n_exo, tree.nnodes
        self.model, self.n, self.nx, self.dim, self.lu = m, n, nx, dim, StackedLU(n, tree=True)
        probe = _Probe(m)
        # positions + 1 in (unknowns, initial condition, terminal condition) and in (exogenous path, nodes); 0: not to be used
        endo = np.zeros((P + 2, n))
        endo[0] = dim + 1 + np.arange(n)
        endo[-1] = dim + n + 1 + np.arange(n)
        x = 1.0 + np.arange((P + 2) * nx).reshape(P + 2, nx)
        npos = len(tree.pos)
        got = {}

        def keep(vals, rows, cols, split, build):
            rows = np.array(rows)
            if split:                                       # ep_problem_0.m stacks two matrices, the triplets from ``split`` on are the second's
                rows[split:] += n * tree.nblocks1
            got["v"], got["r"], got["c"] = vals, rows, cols
        saved = tree.model, tree.ss, tree.nodes, tree.weights, tree.hybrid, tree.assembly
        try:
            tree.model, tree.ss, tree.hybrid, tree.assembly = probe, endo[-1], None, keep
            tree.nodes, tree.weights = x.size + 1.0 + np.arange(nn * npos).reshape(nn, npos), np.ones(nn)
            tree.problem(1.0 + np.arange(dim), endo, x, False, True)
        finally:
            tree.model, tree.ss, tree.nodes, tree.weights, tree.hybrid, tree.assembly = saved
        B = self.B = probe.count
        used = np.unique(np.asarray(m.jac_cols))
        self.used = used = used[used < 3 * n]
        self.zi = np.concatenate(probe.Z)[:, used].T.astype(np.intp) - 1            # (used, B)
        self.xi = np.concatenate(probe.X).T.astype(np.intp) - 1                     # (nx, B)
        if self.zi.min() < 0 or self.xi.min() < 0:
            raise SEPError("the structure of the tree could not be read off its definition")
        nnz = len(m.jac_rows)
        b, k = np.divmod(got["v"].astype(np.int64) - 1, nnz)
        block = np.zeros(B, dtype=np.int64)                                         # the rows of an evaluation in the stacked system
        block[b] = got["r"] // n
        w, hyb = self._weights(tree, B)
        J = sparse.coo_matrix((np.ones(len(b)), (got["r"], got["c"])), shape=(dim, dim)).tocsc()      # duplicates added up
        J.sort_indices()
        self.indices, self.indptr = J.indices, J.indptr
        key = np.repeat(np.arange(dim, dtype=np.int64), np.diff(J.indptr)) * dim + J.indices
        at = np.searchsorted(key, got["c"].astype(np.int64) * dim + got["r"])
        self.J = sparse.csr_matrix((w[b], (at, k * B + b)), shape=(J.nnz, nnz * B))
        rows = (block[None, :] * n + np.arange(n)[:, None]).ravel()
        self.R = sparse.csr_matrix((np.tile(w, n), (rows, np.arange(n * B))), shape=(dim, n * B))
        # the hybrid correction is added to the leads of some of the evaluations
        self.lead = np.flatnonzero(used >= 2 * n)
        self.hyb = None if tree.hybrid is None else (tree.hybrid[used[self.lead] - 2 * n][:, None], np.flatnonzero(hyb))

    @staticmethod
    def _weights(tree, B):
        """The weight of each evaluation and whether the hybrid correction applies to it, in the order of ``_head_requests``."""
        w, h = np.ones(B), np.zeros(B, bool)
        b, nn, order, full = 0, tree.nnodes, tree.order, type(tree) is Tree
        for i in range(1, order + 2):
            for j in range(1, (nn ** (i - 1) if full else 1 + (nn - 1) * (i - 1)) + 1):
                if i <= order and (full or j == 1):
                    w[b:b + nn] = tree.weights
                    h[b:b + nn] = i == order if full else (np.arange(nn) > 0) | (i == order)
                    b += nn
                else:
                    b += 1
        return w, h

    def __call__(self, y, endo_first, endo_last, x, nodes, params, ss, want_res, want_jac):
        """``(residuals, Jacobian)``, None for the one that is not asked for; None where the model has to be evaluated period by period."""
        m, n = self.model, self.n
        yb = np.concatenate([y, endo_first, endo_last])
        xb = np.concatenate([np.asarray(x, float).ravel(), nodes.ravel()])

        def take(a, e):
            z = np.zeros((3 * n, e - a))
            v = yb[self.zi[:, a:e]]
            if self.hyb is not None:
                at = self.hyb[1][(self.hyb[1] >= a) & (self.hyb[1] < e)] - a
                if at.size:
                    v[np.ix_(self.lead, at)] += self.hyb[0]
            z[self.used] = v
            return z, xb[self.xi[:, a:e]]
        r = A = None
        if want_res:
            d = m.values_rows("dynamic_resid", take, self.B, params, ss)
            if d is None:
                return None
            r = self.R @ d.ravel()
        if want_jac:
            v = m.values_rows("dynamic_jac", take, self.B, params, ss)
            if v is None:
                return None
            A = sparse.csc_matrix((self.J @ v.ravel(), self.indices, self.indptr), shape=(self.dim, self.dim))
            A.has_canonical_format = True
            self.lu.mark(A)
        return r, A


def gauss_hermite(n):
    """gauss_hermite_weights_and_nodes.m (probabilists' normalisation: weights sum to one, nodes scaled by sqrt(2))."""
    b = np.sqrt(np.arange(1, n) / 2.0)
    J = np.diag(b, 1) + np.diag(b, -1)
    vals, vecs = np.linalg.eigh(J) if n > 1 else (np.zeros(1), np.ones((1, 1)))
    idx = np.argsort(vals, kind="stable")
    nodes = np.sqrt(2.0) * vals[idx]
    weights = vecs[0, idx] ** 2
    return nodes, weights


STROUD_ONE_SHOCK_WARNING = ("Stroud-Cubature-5 is not defined for a single shock, falling back to Gaussian quadrature with "
                            "3 nodes.")


class StroudOneShockWarning(UserWarning):
    """setup_integration_nodes.m's warning for Stroud-Cubature-5 with a single shock (raised at every call)."""


def integration_nodes(algorithm, nodes_per_shock, Omega):
    """setup_integration_nodes.m: ``(nodes (nnodes x n), weights (nnodes,))`` for the shocks with a positive variance;
    ``Omega`` is the upper Cholesky factor of their covariance matrix."""
    n = Omega.shape[0]
    if algorithm == "Tensor-Gaussian-Quadrature":
        nodes0, weights0 = gauss_hermite(int(nodes_per_shock))
        nodes0 = np.tile(nodes0[:, None], (1, n)) @ Omega
        grids = np.meshgrid(*[nodes0[:, i] for i in range(n)], indexing="ij")
        nodes = np.column_stack([g.ravel(order="F") for g in grids])
        wgrids = np.meshgrid(*[weights0] * n, indexing="ij")
        weights = np.prod(np.column_stack([g.ravel(order="F") for g in wgrids]), axis=1)
        return nodes, weights
    if algorithm == "Unscented":
        k = 3
        C = np.sqrt(n + k) * Omega.T
        nodes = np.vstack([np.zeros((1, n)), -C, C])
        weights = np.concatenate([[k / (n + k)], np.full(2 * n, 1.0 / (2 * (n + k)))])
        return nodes, weights
    if algorithm == "Stroud-Cubature-3":
        nodes0, weights0 = stroud_cubature(n, 3)
        return (Omega.T @ nodes0).T, weights0 / weights0.sum()
    if algorithm == "Stroud-Cubature-5":
        if n == 1:
            # setup_integration_nodes.m: not defined for a single shock, Gaussian quadrature with 3 nodes (the weights are not
            # renormalised); Octave prints the warning at every call of the function, i.e. once per extended_path statement
            warnings.warn_explicit(STROUD_ONE_SHOCK_WARNING, StroudOneShockWarning, __file__, 0, module=__name__, registry=None)
            nodes0, weights0 = gauss_hermite(3)
            return nodes0[:, None] @ Omega, weights0
        nodes0, weights0 = stroud_cubature(n, 5)
        return (Omega.T @ nodes0).T, weights0 / weights0.sum()
    raise SEPError(f"Stochastic extended path:: Unknown integration algorithm {algorithm}!")


def stroud_cubature(d, n):
    """cubature_with_gaussian_weight.m (method 'Stroud'): ``(nodes (d x m), weights (m,))`` of the cubature of order ``n`` (3 or 5)."""
    if n == 3:
        return np.sqrt(d) * np.hstack([np.eye(d), -np.eye(d)]), np.full(2 * d, 1.0 / (2 * d))
    if n != 5:
        raise SEPError(f"cubature_with_gaussian_weight:: Cubature (Stroud tables) is not yet implemented with n = {n}!")
    r, s = np.sqrt(d + 2), np.sqrt((d + 2) / 2)
    m = 2 * d ** 2 + 1
    A, B, C = 2 / (n + 2), (4 - d) / (2 * (n + 2) ** 2), 1 / (n + 2) ** 2
    nodes, weights = np.zeros((d, m)), np.zeros(m)
    weights[0] = A
    skip = 1
    nodes[:, skip:skip + d] = r * np.eye(d)
    weights[skip:skip + d] = B
    skip += d
    nodes[:, skip:skip + d] = -r * np.eye(d)
    weights[skip:skip + d] = B
    skip += d
    for i in range(d - 1):
        for j in range(i + 1, d):
            e = np.zeros((d, 4))
            ei, ej = np.zeros(d), np.zeros(d)
            ei[i], ej[j] = 1.0, 1.0
            e[:, 0], e[:, 1] = ei + ej, ei - ej
            e[:, 2], e[:, 3] = -e[:, 1], -e[:, 0]
            nodes[:, skip:skip + 4] = s * e
            weights[skip:skip + 4] = C
            skip += 4
    return nodes, weights


class Tree:
    """The state of ``pfm`` for ``algo = 0``: ``setup_stochastic_perfect_foresight_model_solver.m`` and the first call of
    ``solve_stochastic_perfect_foresight_model_0.m``."""

    def __init__(self, model, params, ss, Sigma_e, order, periods, nodes, weights, hybrid=None):
        n = model.n_endo
        self.hybrid = None if hybrid is None else np.asarray(hybrid, float)
        self.assembly, self.plan = _Assembly(), None
        if int(model.info["maximum_lag"]) != 1 or int(model.info["maximum_lead"]) != 1:
            raise SEPError("the stochastic extended path is implemented for models with maximum lag and lead equal to one")
        lli = np.asarray(model.lead_lag_incidence) > 0                       # n x 3 (lag, current, lead)
        if not lli[:, 1].all():
            raise SEPError("a variable does not appear at the current period in the dynamic model")
        self.model, self.params, self.ss = model, params, np.asarray(ss, float)
        self.n, self.order, self.periods = n, int(order), int(periods)
        self.pos = np.flatnonzero(np.diag(Sigma_e) > 0)
        # make sure that there is a node equal to zero, and put it first
        k = np.flatnonzero(np.abs(nodes).sum(axis=1) < 1e-12)
        if k.size == 0:
            raise SEPError("solve_stochastic_perfect_foresight_model_0: there is no node equal to zero")
        k = int(k[0])
        perm = [k] + [i for i in range(len(weights)) if i != k]
        self.nodes, self.weights = nodes[perm], weights[perm]
        nn = self.nnodes = len(self.weights)
        W = self.world_nbr = nn ** self.order
        if self.periods <= self.order:
            raise SEPError("ep.periods must exceed the order of the stochastic extended path")
        flat = np.flatnonzero(lli.ravel(order="F"))                           # find(lead_lag_incidence')
        nyp, nyf = int(lli[:, 0].sum()), int(lli[:, 2].sum())
        self.nyp, self.nyf = nyp, nyf
        self.i_cols_j = flat
        self.i_cols_1 = np.flatnonzero(lli[:, 1:3].ravel(order="F")) + n
        self.i_cols_T = np.flatnonzero(lli[:, 0:2].ravel(order="F"))
        self.i_cols_Ap0 = flat[:nyp]
        self.i_cols_As0 = flat[nyp:nyp + n]
        self.i_cols_Af0 = flat[nyp + n:nyp + n + nyf] - n
        S = sum(nn ** i for i in range(self.order))
        self.S = S
        self.dimension = n * (S + (self.periods - self.order) * W)
        if self.dimension > 2_000_000:
            raise SEPError(f"the tree of future innovations has {self.dimension} unknowns ({nn} nodes per period, order "
                           f"{self.order}, {self.periods} periods): too large for pydyn")
        self.icA = np.concatenate([np.flatnonzero(lli[:, 0]), np.flatnonzero(lli[:, 1]) + W * n,
                                   np.flatnonzero(lli[:, 2]) + 2 * W * n])
        # i_upd_r, i_upd_y
        dim, P = self.dimension, self.periods
        upd_r = np.zeros(dim, dtype=np.int64)
        upd_y = np.zeros(dim, dtype=np.int64)
        upd_r[:n] = np.arange(n)
        upd_y[:n] = n + np.arange(n)
        i1, i2, n1, n2 = n, 2 * n, n, 2 * n
        for i in range(2, P + 1):
            for j in range(1, nn ** min(i - 1, self.order) + 1):
                upd_r[i1:i2] = np.arange(n1, n2) + (j - 1) * n * P
                upd_y[i1:i2] = np.arange(n1, n2) + n + (j - 1) * n * (P + 2)
                i1 = i2
                i2 += n
            n1 = n2
            n2 += n
        self.i_upd_r, self.i_upd_y = upd_r, upd_y
        self.nblocks1 = sum(nn ** i for i in range(self.order + 1))

    def _head_requests(self, Y, x):
        """The ``(z, xi)`` pairs ``problem`` evaluates in its first loop, in that order (the tree's integrated periods)."""
        n, order, nn = self.n, self.order, self.nnodes
        i_cols_p, i_cols_s, i_cols_f = np.arange(n), n + np.arange(n), 2 * n + np.arange(n)
        Z, XI = [], []
        for i in range(1, order + 2):
            i_w_p = 0
            for j in range(1, nn ** (i - 1) + 1):
                xi = x[i]
                if i > 1:
                    xi = xi.copy()
                    xi[self.pos] = self.nodes[(j - 1) % nn]
                if i <= order:
                    for k in range(1, nn + 1):
                        zf = Y[i_cols_f, (j - 1) * nn + k - 1]
                        if self.hybrid is not None and i == order:
                            zf = zf + self.hybrid
                        Z.append(np.concatenate([Y[i_cols_p, i_w_p], Y[i_cols_s, j - 1], zf]))
                        XI.append(xi)
                else:
                    Z.append(np.concatenate([Y[i_cols_p, i_w_p], Y[i_cols_s, j - 1], Y[i_cols_f, j - 1]]))
                    XI.append(xi)
                if j % nn == 0:
                    i_w_p += 1
            i_cols_p, i_cols_s, i_cols_f = i_cols_p + n, i_cols_s + n, i_cols_f + n
        return Z, XI

    # ep_problem_0.m
    def problem(self, y, endo_simul, x, want_res=True, want_jac=True):
        """``(res, A)`` of ep_problem_0 at the unknowns ``y``; ``endo_simul`` is ``(periods+2) x n`` (its first row is the initial
        condition, the others the guess), ``x`` the ``(periods+2) x n_exo`` exogenous variables."""
        m, n, order, P, nn, W = self.model, self.n, self.order, self.periods, self.nnodes, self.world_nbr
        params, ss, nodes, weights = self.params, self.ss, self.nodes, self.weights
        Y = np.tile(np.asarray(endo_simul, float).reshape(-1), (W, 1)).T.copy(order="F")      # repmat(endo_simul(:), 1, W)
        Yf = Y.reshape(-1, order="F")
        Yf[self.i_upd_y] = y
        Y = Yf.reshape(Y.shape, order="F")
        a1r, a1c, a1v = [], [], []                      # A1 as triplets (duplicates add up, as A1(rows, cols) = A1(rows, cols) + ...)

        def put(rows_, cols_, block):
            if not want_jac:
                return
            ir, ic = np.nonzero(block)
            a1r.append(rows_[ir])
            a1c.append(cols_[ic])
            a1v.append(block[ir, ic])

        res = np.zeros((n, P, W), order="F")
        i_cols_p = np.arange(n)
        i_cols_s = n + np.arange(n)
        i_cols_f = 2 * n + np.arange(n)
        i_rows = np.arange(n)
        i_cols_Ap, i_cols_As, i_cols_Af = self.i_cols_Ap0.copy(), self.i_cols_As0.copy(), self.i_cols_Af0.copy()
        i_cols_1, i_cols_j = self.i_cols_1, self.i_cols_j
        n3 = 3 * n

        pre = _batch_head(m, *self._head_requests(Y, x), params, ss, n3, want_res, want_jac) if BATCH else None
        count = [-1]

        def evaluate(z, xi):
            if pre is not None:                           # the same request as _head_requests made, evaluated with all the others
                count[0] += 1
                return pre[0][count[0]], pre[1][count[0]]
            d1 = np.asarray(m.dynamic_resid(z, xi, params, ss), float)
            jac = np.asarray(m.dynamic_jac(z, xi, params, ss), float)[:, :n3]
            return d1, jac

        for i in range(1, order + 2):
            i_w_p = 0
            for j in range(1, nn ** (i - 1) + 1):
                innovation = x.copy()
                if i > 1:
                    innovation[i, self.pos] = nodes[(j - 1) % nn]
                if i <= order:
                    for k in range(1, nn + 1):
                        zf = Y[i_cols_f, (j - 1) * nn + k - 1]
                        if self.hybrid is not None and i == order:
                            zf = zf + self.hybrid
                        z = np.concatenate([Y[i_cols_p, i_w_p], Y[i_cols_s, j - 1], zf])
                        d1, jac = evaluate(z, innovation[i])
                        if i == 1:
                            cols = np.concatenate([i_cols_As - n, i_cols_Af])
                            put(i_rows, cols, weights[k - 1] * jac[:, i_cols_1])
                        else:
                            cols = np.concatenate([i_cols_Ap, i_cols_As, i_cols_Af])
                            put(i_rows, cols, weights[k - 1] * jac[:, i_cols_j])
                        res[:, i - 1, j - 1] += weights[k - 1] * d1
                        i_cols_Af = i_cols_Af + n
                else:
                    z = np.concatenate([Y[i_cols_p, i_w_p], Y[i_cols_s, j - 1], Y[i_cols_f, j - 1]])
                    d1, jac = evaluate(z, innovation[i])
                    if i == 1:
                        cols = np.concatenate([i_cols_As - n, i_cols_Af])
                        put(i_rows, cols, jac[:, i_cols_1])
                    else:
                        cols = np.concatenate([i_cols_Ap, i_cols_As, i_cols_Af])
                        put(i_rows, cols, jac[:, i_cols_j])
                    res[:, i - 1, j - 1] = d1
                    i_cols_Af = i_cols_Af + n
                i_rows = i_rows + n
                if j % nn == 0:
                    i_w_p += 1
                if i > 1:
                    if j % nn == 0:
                        i_cols_Ap = i_cols_Ap + n
                    i_cols_As = i_cols_As + n
            i_cols_p = i_cols_p + n
            i_cols_s = i_cols_s + n
            i_cols_f = i_cols_f + n
        rows, cols, vals = [], [], []
        for j in range(1, 1 if BATCH else W + 1):
            i_rows_y = np.arange(n3) + (order + 1) * n
            offset_c = n * (self.S + j - 1)
            offset_r = (j - 1) * n
            for i in range(order + 2, P + 1):
                d1, jac = evaluate(Y[i_rows_y, j - 1], x[i])
                sub = jac[:, self.i_cols_T] if i == P else jac[:, i_cols_j]
                ir, ic = np.nonzero(sub.T)[::-1]                                 # find(): column-major order
                rows.append(offset_r + ir)
                cols.append(offset_c + self.icA[ic])
                vals.append(sub[ir, ic])
                res[:, i - 1, j - 1] = d1
                i_rows_y = i_rows_y + n
                offset_c += W * n
                offset_r += W * n
        if BATCH:
            rows, cols, vals = _tail(self, Y, x, res, n * (self.S + np.arange(W)), np.arange(W) * n, want_res, want_jac)
        if not want_jac:
            return res.reshape(-1, order="F")[self.i_upd_r], None
        nrow2 = n * (P - order - 1) * W
        k = sum(map(len, a1v))

        def build(v, r, c):
            A1 = sparse.coo_matrix((v[:k], (r[:k], c[:k])), shape=(n * self.nblocks1, self.dimension))
            A2 = sparse.coo_matrix((v[k:], (r[k:], c[k:])), shape=(nrow2, self.dimension)) if rows else \
                sparse.coo_matrix((0, self.dimension))
            return sparse.vstack([A1.tocsr(), A2.tocsr()], format="csc")
        A = self.assembly(np.concatenate(a1v + vals), np.concatenate(a1r + rows), np.concatenate(a1c + cols), k, build)
        return res.reshape(-1, order="F")[self.i_upd_r], A

    def _parts(self, y, endo_simul, x, want_res, want_jac):
        """``problem`` through the index lists of :class:`_Plan` where another order of the sums is allowed, else ``problem`` itself."""
        if _rl.regroup() and not self.model.n_exo_det and self.model._vector_fns() is not None:
            if self.plan is None:
                self.plan = _Plan(self)
            r = self.plan(y, endo_simul[0], endo_simul[-1] if type(self) is Tree else self.ss, x, self.nodes, self.params, self.ss,
                          want_res, want_jac)
            if r is not None:
                return r
        return self.problem(y, endo_simul, x, want_res, want_jac)

    def solve(self, endo_simul, exo_simul, y, o, log=None):
        """solve_stochastic_perfect_foresight_model_0.m (without the first-call bookkeeping done in ``__init__``): returns
        ``(errorflag, endo_simul, y)``."""
        n = self.n
        endo_simul = np.asarray(endo_simul, float)
        if y is None:
            y = np.tile(self.ss, self.dimension // n)
        tolf, tolx = o["dynatol.f"], o["dynatol.x"]

        def fun(v):
            return self.problem(v, endo_simul, exo_simul)
        if BATCH and not self.model._ext_names and not self.model.functions:
            fun = _ep.Parts(lambda v, res, jac: self._parts(v, endo_simul, exo_simul, res, jac))

        with np.errstate(all="ignore"):
            algo = int(o.get("solve_algo", 9))
            f0 = getattr(fun, "resid", lambda v: fun(v)[0])(np.asarray(y, float)) if algo == 9 else np.zeros(0)
            if algo != 9:
                ynew, err = _other_solver(self, fun, y, algo, o)
            elif np.all(np.isfinite(f0)) and np.max(np.abs(f0)) < tolf:
                err, ynew = False, np.asarray(y, float)
            else:
                from .steady import refuse_numerical_jacobian
                refuse_numerical_jacobian(self.model, "the stochastic extended path (ep.solve_algo=9)")
                ynew, err = _ep.trust_region(fun, y, tolf, tolx, int(o["simul.maxit"]),
                                             o.get("trust_region_initial_step_bound_factor", 1.0))
        out = endo_simul.copy()
        out[1] = ynew[:n]
        return bool(err), out, ynew


class Tree1(Tree):
    """The state of ``pfm`` for ``algo = 1`` (the sparse tree of ``solve_stochastic_perfect_foresight_model_1.m``): after the first
    period only one world per node of the first ``order`` periods, instead of ``nnodes ** order`` worlds."""

    def __init__(self, model, params, ss, Sigma_e, order, periods, nodes, weights, hybrid=None):
        n = model.n_endo
        self.hybrid = None if hybrid is None else np.asarray(hybrid, float)
        self.assembly, self.plan = _Assembly(), None
        if int(model.info["maximum_lag"]) != 1 or int(model.info["maximum_lead"]) != 1:
            raise SEPError("the stochastic extended path is implemented for models with maximum lag and lead equal to one")
        lli = np.asarray(model.lead_lag_incidence) > 0
        if not lli[:, 1].all():
            raise SEPError("a variable does not appear at the current period in the dynamic model")
        self.model, self.params, self.ss = model, params, np.asarray(ss, float)
        self.n, self.order, self.periods = n, int(order), int(periods)
        self.pos = np.flatnonzero(np.diag(Sigma_e) > 0)
        k = np.flatnonzero(np.abs(nodes).sum(axis=1) < 1e-12)
        if k.size == 0:
            raise SEPError("there is no nodes equal to zero")
        k = int(k[0])
        perm = [k] + [i for i in range(len(weights)) if i != k]
        self.nodes, self.weights = nodes[perm], weights[perm]
        N = self.nnodes = len(self.weights)
        o, P = self.order, self.periods
        if P <= o:
            raise SEPError("ep.periods must exceed the order of the stochastic extended path")
        # get_block_world_nbr.m, algo 1
        W = self.world_nbr = 1 + (N - 1) * o
        self.block_nbr = o + (N - 1) * (o - 1) * o // 2 + (P - o) * W
        flat = np.flatnonzero(lli.ravel(order="F"))
        nyp, nyf = int(lli[:, 0].sum()), int(lli[:, 2].sum())
        self.nyp, self.nyf = nyp, nyf
        self.i_cols_j = flat
        self.i_cols_1 = np.flatnonzero(lli[:, 1:3].ravel(order="F")) + n
        self.i_cols_T = np.flatnonzero(lli[:, 0:2].ravel(order="F"))
        self.i_cols_Ap0 = flat[:nyp]
        self.i_cols_As0 = flat[nyp:nyp + n]
        self.i_cols_Af0 = flat[nyp + n:nyp + n + nyf] - n
        self.dimension = dim = n * self.block_nbr
        if dim > 2_000_000:
            raise SEPError(f"the tree of future innovations has {dim} unknowns: too large for pydyn")
        self.icA = np.concatenate([np.flatnonzero(lli[:, 0]), np.flatnonzero(lli[:, 1]) + W * n,
                                   np.flatnonzero(lli[:, 2]) + 2 * W * n])
        upd_r = np.zeros(dim, dtype=np.int64)
        upd_y = np.zeros(dim, dtype=np.int64)
        upd_r[:n] = np.arange(n)
        upd_y[:n] = n + np.arange(n)
        i1, i2, n1, n2 = n, 2 * n, n, 2 * n
        for i in range(2, P + 1):
            kk = np.arange(n1, n2)
            for j in range(1, 1 + (N - 1) * min(i - 1, o) + 1):
                upd_r[i1:i2] = kk + (j - 1) * n * P
                upd_y[i1:i2] = kk + n + (j - 1) * n * (P + 2)
                i1 = i2
                i2 += n
            n1 = n2
            n2 += n
        self.i_upd_r, self.i_upd_y = upd_r, upd_y

    def _head_requests(self, Y, x):
        """The ``(z, xi)`` pairs ``problem`` evaluates in its first loop, in that order."""
        n, order, N, pos, hyb = self.n, self.order, self.nnodes, self.pos, self.hybrid
        i_cols_p, i_cols_s, i_cols_f = np.arange(n), n + np.arange(n), 2 * n + np.arange(n)
        Z, XI = [], []
        for i in range(1, order + 2):
            for j in range(1, 1 + (N - 1) * (i - 1) + 1):
                if i <= order and j == 1:
                    for k in range(1, N + 1):
                        xi = x[i]
                        if i > 1:
                            xi = xi.copy()
                            xi[pos] = self.nodes[k - 1]
                        k1 = 1 if k == 1 else (N - 1) * (i - 1) + k
                        zf = Y[i_cols_f, k1 - 1]
                        if hyb is not None and (k > 1 or i == order):
                            zf = zf + hyb
                        Z.append(np.concatenate([Y[i_cols_p, 0], Y[i_cols_s, 0], zf]))
                        XI.append(xi)
                elif j > 1 + (N - 1) * (i - 2):
                    k = j - (N - 1) * (i - 2)
                    xi = x[i].copy()
                    xi[pos] = self.nodes[k - 1]
                    Z.append(np.concatenate([Y[i_cols_p, 0], Y[i_cols_s, j - 1], Y[i_cols_f, j - 1]]))
                    XI.append(xi)
                else:
                    Z.append(np.concatenate([Y[i_cols_p, j - 1], Y[i_cols_s, j - 1], Y[i_cols_f, j - 1]]))
                    XI.append(x[i])
            i_cols_p, i_cols_s, i_cols_f = i_cols_p + n, i_cols_s + n, i_cols_f + n
        return Z, XI

    # ep_problem_1.m
    def problem(self, y, endo_simul, x, want_res=True, want_jac=True):
        m, n, order, P, N, W = self.model, self.n, self.order, self.periods, self.nnodes, self.world_nbr
        params, ss, nodes, weights = self.params, self.ss, self.nodes, self.weights
        hyb = self.hybrid
        Y = np.zeros((n * (P + 2), W), order="F")
        Y[:n, 0] = np.asarray(endo_simul, float)[0]
        Y[-n:, :] = ss[:, None]
        Yf = Y.reshape(-1, order="F")
        Yf[self.i_upd_y] = y
        Y = Yf.reshape(Y.shape, order="F")
        n3 = 3 * n
        pos = self.pos
        i_cols_1, i_cols_j, i_cols_T, icA = self.i_cols_1, self.i_cols_j, self.i_cols_T, self.icA
        Ap0, Af0 = self.i_cols_Ap0, self.i_cols_Af0
        res = np.zeros((n, P, W), order="F")
        a1r, a1c, a1v = [], [], []

        pre = _batch_head(m, *self._head_requests(Y, x), params, ss, n3, want_res, want_jac) if BATCH else None
        count = [-1]

        def evaluate(z, xi):
            if pre is not None:                           # the same request as _head_requests made, evaluated with all the others
                count[0] += 1
                return pre[0][count[0]], pre[1][count[0]]
            d1 = np.asarray(m.dynamic_resid(z, xi, params, ss), float)
            jac = np.asarray(m.dynamic_jac(z, xi, params, ss), float)[:, :n3]
            return d1, jac

        def put(rows_, cols_, block):
            if not want_jac:
                return
            ir, ic = np.nonzero(block)
            a1r.append(rows_[ir])
            a1c.append(cols_[ic])
            a1v.append(block[ir, ic])

        i_rows = np.arange(n)
        i_cols_p, i_cols_s, i_cols_f = np.arange(n), n + np.arange(n), 2 * n + np.arange(n)
        i_cols_As = self.i_cols_As0.copy()
        offset_r0 = 0
        for i in range(1, order + 2):
            for j in range(1, 1 + (N - 1) * (i - 1) + 1):
                innovation = x.copy()
                if i <= order and j == 1:
                    # first world, integrating the future shocks
                    for k in range(1, N + 1):
                        if i >= 2:
                            i_cols_Ap = Ap0 + n * (i - 2 + (N - 1) * (i - 2) * (i - 3) // 2)
                        if k == 1:
                            i_cols_Af = Af0 + n * (i - 1 + (N - 1) * i * (i - 1) // 2)
                        else:
                            i_cols_Af = Af0 + n * (i - 1 + (N - 1) * i * (i - 1) // 2 + (i - 1) * (N - 1) + k - 1)
                        if i > 1:
                            innovation[i, pos] = nodes[k - 1]
                        k1 = 1 if k == 1 else (N - 1) * (i - 1) + k
                        zf = Y[i_cols_f, k1 - 1]
                        if hyb is not None and (k > 1 or i == order):
                            zf = zf + hyb
                        z = np.concatenate([Y[i_cols_p, 0], Y[i_cols_s, 0], zf])
                        d1, jac = evaluate(z, innovation[i])
                        if i == 1:
                            put(i_rows, np.concatenate([i_cols_As - n, i_cols_Af]), weights[k - 1] * jac[:, i_cols_1])
                        else:
                            put(i_rows, np.concatenate([i_cols_Ap, i_cols_As, i_cols_Af]), weights[k - 1] * jac[:, i_cols_j])
                        res[:, i - 1, 0] += weights[k - 1] * d1
                elif j > 1 + (N - 1) * (i - 2):
                    # new world: previous state of world 1, hit by the shocks of the nodes
                    i_cols_Ap = Ap0 + n * (i - 2 + (N - 1) * (i - 2) * (i - 3) // 2)
                    i_cols_Af = Af0 + n * (i + (N - 1) * i * (i - 1) // 2 + j - 2)
                    k = j - (N - 1) * (i - 2)
                    innovation[i, pos] = nodes[k - 1]
                    z = np.concatenate([Y[i_cols_p, 0], Y[i_cols_s, j - 1], Y[i_cols_f, j - 1]])
                    d1, jac = evaluate(z, innovation[i])
                    put(i_rows, np.concatenate([i_cols_Ap, i_cols_As, i_cols_Af]), jac[:, i_cols_j])
                    res[:, i - 1, j - 1] = d1
                else:
                    # existing worlds other than the first
                    i_cols_Ap = Ap0 + n * (i - 2 + (N - 1) * (i - 2) * (i - 3) // 2 + j - 1)
                    i_cols_Af = Af0 + n * (i + (N - 1) * i * (i - 1) // 2 + j - 2)
                    z = np.concatenate([Y[i_cols_p, j - 1], Y[i_cols_s, j - 1], Y[i_cols_f, j - 1]])
                    d1, jac = evaluate(z, innovation[i])
                    put(i_rows, np.concatenate([i_cols_Ap, i_cols_As, i_cols_Af]), jac[:, i_cols_j])
                    res[:, i - 1, j - 1] = d1
                i_rows = i_rows + n
                if i > 1:
                    i_cols_As = i_cols_As + n
                offset_r0 += n
            i_cols_p, i_cols_s, i_cols_f = i_cols_p + n, i_cols_s + n, i_cols_f + n
        if BATCH:
            r_, c_, v_ = _tail(self, Y, x, res, n * (order + (N - 1) * (order - 1) * order // 2 + np.arange(W)),
                               offset_r0 + np.arange(W) * n, want_res, want_jac)
            a1r.extend(r_)
            a1c.extend(c_)
            a1v.extend(v_)
        for j in range(1, 1 if BATCH else W + 1):
            i_rows_y = np.arange(n3) + (order + 1) * n
            offset_c = n * (order + (N - 1) * (order - 1) * order // 2 + j - 1)
            offset_r = offset_r0 + (j - 1) * n
            for i in range(order + 2, P + 1):
                d1, jac = evaluate(Y[i_rows_y, j - 1], x[i])
                sub = jac[:, i_cols_T] if i == P else jac[:, i_cols_j]
                ir, ic = np.nonzero(sub.T)[::-1]
                a1r.append(offset_r + ir)
                a1c.append(offset_c + icA[ic])
                a1v.append(sub[ir, ic])
                res[:, i - 1, j - 1] = d1
                i_rows_y = i_rows_y + n
                offset_c += W * n
                offset_r += W * n
        if not want_jac:
            return res.reshape(-1, order="F")[self.i_upd_r], None
        dim = self.dimension
        A = self.assembly(np.concatenate(a1v), np.concatenate(a1r), np.concatenate(a1c), 0,
                          lambda v, r, c: sparse.coo_matrix((v, (r, c)), shape=(dim, dim)).tocsc())
        return res.reshape(-1, order="F")[self.i_upd_r], A


def _other_solver(tree, fun, y, algo, o):
    """``dynare_solve(@ep_problem_<k>, y, ...)`` with an ``ep.solve_algo`` other than 9: LMMCP (10) with the bounds of the model's
    complementarity conditions in every block, else pydyn's port of dynare_solve on the sparse system.  Returns ``(y, errorflag)``."""
    if algo != 10:
        from . import stacked_solve as _ss
        ynew, err, _ = _ss._solve(_ss._Problem(lambda z, jac: fun(z)), np.asarray(y, float), o, getattr(tree.model, "_dynare_stream", None),
                                  tree.model)
        return ynew, bool(err)
    lb, ub, eq = _pf.complementarity_conditions(tree.model, tree.params)
    n = tree.n
    blocks = len(y) // n
    LB, UB = np.tile(lb, blocks), np.tile(ub, blocks)
    if type(tree) is Tree and not np.array_equal(eq, np.arange(n)):
        # ep_problem_0.m does not reorder the equations (pfm.eq_index), so that LMMCP pairs them with the wrong variables;
        # ep_problem_1.m does.  Only the pairs of bounded variables matter
        replicate = getattr(tree.model, "_replicate_dynare_bugs", False)
        if np.any((np.asarray(eq) != np.arange(n)) & (np.isfinite(lb) | np.isfinite(ub))):
            replicate = dynare_bug("ep-lmmcp-equation-order", replicate, tree.model)
        if replicate:
            eq = np.arange(n)
    order = (np.arange(blocks)[:, None] * n + np.asarray(eq, int)[None, :]).ravel()          # pfm.eq_index in every block

    def reordered(z, jac):
        r, A = fun(z)
        return r[order], (A.tocsr()[order].tocsc() if jac else None)
    z, _F, flag, _it = _pf.lmmcp(reordered, y, LB, UB, tolfun=o.get("lmmcp.tolfun"), maxiter=o.get("lmmcp.maxiter", 500))
    return z, flag != 1


def run(model, params, ss, xss, Sigma_e, ep, samplesize, y0, shocks, o, log=None, first_order=None):
    """The loop of ``extended_path.m`` for ``order > 0`` with the full tree.  ``ep``: the dict of ``options_.ep`` (``periods``,
    ``order``, ``IntegrationAlgorithm``, ``nodes``).  Homotopy is off (extended_path_initialization.m)."""
    n, nx = model.n_endo, model.n_exo
    lag, lead = int(model.info["maximum_lag"]), int(model.info["maximum_lead"])
    periods = int(ep["periods"])
    pos = np.flatnonzero(np.diag(Sigma_e) > 0)
    if pos.size == 0:
        raise SEPError("the stochastic extended path needs at least one shock with a positive variance")
    Omega = np.linalg.cholesky(np.asarray(Sigma_e, float)[np.ix_(pos, pos)]).T
    nodes, weights = integration_nodes(ep["IntegrationAlgorithm"], ep["nodes"], Omega)
    cls = Tree1 if int(ep.get("algo", 0)) == 1 else Tree
    tree = cls(model, params, ss, Sigma_e, ep["order"], periods, nodes, weights, hybrid=ep.get("h_correction"))
    rows = lag + periods + lead
    exo_full = np.tile(np.asarray(xss, float)[None, :], (rows, 1))
    path = np.full((samplesize + lag, n), np.nan)
    path[0] = y0
    status = True
    y = None
    endo = None
    t = 1
    while t <= samplesize:
        t += 1
        exo = exo_full.copy()
        exo[1] = shocks[t - 2]
        if first_order is not None:                      # extended_path_core.m: simult_ of the first-order rule
            init = _ep.first_order_guess(first_order, path[t - 2], exo)
        elif t > 2:
            init = np.vstack([endo[1:], np.asarray(ss, float)[None, :]])
        else:
            init = np.vstack([y0[None, :], np.tile(np.asarray(ss, float)[None, :], (periods + lead, 1))])
        err, endo, y = tree.solve(init, exo, y, o, log)
        if err:
            if log:
                log(f"extended_path: No convergence of the (stochastic) perfect foresight solver (in period {t})!")
            status = False
            break
        path[t - 1] = endo[1]
    exo_sim = np.vstack([np.tile(np.asarray(xss, float)[None, :], (lag, 1)), shocks])
    return _ep.EPResult(path, exo_sim, status, shocks)
