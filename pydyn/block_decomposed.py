# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 1996-2026 Dynare Team, https://www.dynare.org), modified in 2026:
# matlab/perfect-foresight-models/solve_block_decomposed_problem.m, solve_two_boundaries_lbj.m, solve_two_boundaries_stacked.m,
# matlab/optimization/solve_one_boundary.m and lin_solve.m (the cases listed below), and of mex/sources/perfect_foresight_problem/
# perfect_foresight_block_problem.cc and perfect_foresight_problem_common.hh, all GPL-3.0-or-later.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``solve_block_decomposed_problem.m``: the perfect-foresight problem of a ``model(block)`` model, block by block.

Dynare goes through the blocks of the model in the order of the preprocessor's decomposition and, for each block, evaluates it
(``Simulation_Type`` 1 and 2, period by period), solves it period by period with a Newton iteration with a path length and a
correction of a singular Jacobian (``solve_one_boundary.m``: the types 3, 4, 6 and 7), or solves it over all periods
(``solve_two_boundaries_lbj.m`` with ``stack_solve_algo`` 1 and 6, ``solve_two_boundaries_stacked.m`` with the others: the types 5
and 8).  The functions below are those files statement by statement; ``fh`` is the block's function
``+<fname>/+block/dynamic_<k>.m`` (run by pydyn's interpreter of MATLAB) or, with ``bytecode``, the wrapper of the bytecode MEX file
that ``solve_block_decomposed_problem.m`` defines.

Arrays have MATLAB's layout (``y`` is ``endo_nbr x (maximum_lag + periods + maximum_lead)``); indices are 0-based.  The linear
algebra is Octave's (``reflapack``) in Octave mode: dense ``\\`` and products as ``sim1_lbj``; sparse ``\\`` as the stacked solver
of pydyn emulates UMFPACK.

Cases that need MATLAB's iterative solvers or a library pydyn does not have (``stack_solve_algo`` 2, 3 and 8 to 10 inside a
block) are not ported: :func:`supported` says which ``stack_solve_algo`` are."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from . import iter_solve
from . import matlab as _ml
from .blocks import BlockComplexError
from .lbj import back_subst_lbj, _kernels
from . import stacked_lu as _slu

#: ``stack_solve_algo`` handled here (0 and 4: the stacked and one-boundary Newton with LU; 1 and 6: LBJ; 2 and 3: GMRES and
#: BiCGStab, scipy's, see pydyn.iter_solve)
SUPPORTED = (0, 1, 2, 3, 4, 6)
CUTOFF = 1e-15                      # solve_block_decomposed_problem.m


def supported(stack_solve_algo) -> bool:
    return int(stack_solve_algo) in SUPPORTED


def _norm_inf(v):
    v = np.abs(np.asarray(v, float))
    return float(np.nan) if np.isnan(v).any() else (float(v.max()) if v.size else 0.0)


def _spsolve(A, b):
    """Octave's ``A\\b`` for a sparse square ``A`` (see ``perfect_foresight._lu_solve``)."""
    from .perfect_foresight import _lu_solve, _backslash
    from . import reflapack
    A = _slu.carry(sparse.csc_matrix(A), A)
    b = np.asarray(b, float)
    if reflapack.exact():
        with np.errstate(all="ignore"):
            x = reflapack.sparse_mldivide(A, b)        # the classes Octave solves with its own substitutions and LAPACK's band routines
        if x is not None:
            return x               # Octave's result as it is, a singular system included (dmsolve's, with the singular-matrix warning)
    x = _lu_solve(A, b)
    if not np.all(np.isfinite(x)):
        x = _backslash(A, b)
    return x


def _det(A):
    """``det (A)`` of a sparse square matrix (the product of the pivots of an LU factorisation, as Octave's UMFPACK-based ``det``;
    0 where the factorisation finds a zero pivot)."""
    from scipy.sparse.linalg import splu
    A = sparse.csc_matrix(A)
    if A.shape[0] <= 60:
        with np.errstate(all="ignore"):
            return float(np.linalg.det(A.toarray()))
    try:
        with np.errstate(all="ignore"):
            lu = splu(A)
            sign = 1.0
            for perm in (lu.perm_r, lu.perm_c):
                seen = np.zeros(len(perm), bool)
                for i in range(len(perm)):                      # parity of the permutation
                    if not seen[i]:
                        j, ln = i, 0
                        while not seen[j]:
                            seen[j] = True
                            j = perm[j]
                            ln += 1
                        if ln % 2 == 0:
                            sign = -sign
            d = lu.U.diagonal()                      # summed as logarithms: the running product overflows before it underflows
            return float(sign * np.prod(np.sign(d)) * np.exp(np.sum(np.log(np.abs(d)))))
    except RuntimeError:
        return 0.0


def lin_solve(A, b, o, force_lu=False):
    """lin_solve.m for ``stack_solve_algo`` 0 (and ``force_lu``): ``A\\b`` of the sparse matrix, non-finite values set to 0."""
    b = np.asarray(b, float)
    if iter_solve.zero_step(b, o):
        return 0.0
    algo = int(o["stack_solve_algo"])
    if algo != 0 and not force_lu:
        raise NotImplementedError(f"lin_solve with stack_solve_algo={algo} is not ported")
    x = _spsolve(A, b)
    if not o["simul.allow_nonfinite_values"]:
        x = np.where(np.isfinite(x), x, 0.0)
    return x


def lin_solve_iter(A, b, o, first_iter_lu, force_lu, periods):
    """``[x, first_iter_lu] = lin_solve (A, b, options_, first_iter_lu, force_lu)`` for every stack_solve_algo this module handles: 0, 1, 6
    (and ``force_lu``) with the exact sparse solve, 2 and 3 with pydyn.iter_solve (scipy's GMRES and BiCGStab)."""
    ssa = int(o["stack_solve_algo"])
    if ssa in (2, 3) and not force_lu:
        return iter_solve.lin_solve(A, b, o, first_iter_lu, False, periods=periods)
    return lin_solve(A, b, o, force_lu), first_iter_lu


def dynendo(y, it):
    """The ``dynendo`` of solve_one_boundary.m and the ``y3n`` of solve_block_decomposed_problem.m (``it`` 0-based)."""
    n = y.shape[0]
    if 0 < it < y.shape[1] - 1:
        return y[:, it - 1:it + 2].ravel(order="F")
    if it > 0:                                                     # purely backward model (in last period)
        return np.concatenate([y[:, it - 1:it + 1].ravel(order="F"), np.full(n, np.nan)])
    if it < y.shape[1] - 1:                                        # purely forward model (in first period)
        return np.concatenate([np.full(n, np.nan), y[:, it:it + 2].ravel(order="F")])
    return np.concatenate([np.full(n, np.nan), y[:, it], np.full(n, np.nan)])      # static model


class BlockFunction:
    """``fh_dynamic`` of solve_block_decomposed_problem.m for block ``blk`` (0-based):
    ``fh(y3n, x, T) -> (y3n, T, r, g1)`` with ``g1`` the block's sparse Jacobian (mfs x mfs for the one-boundary types, mfs x 3 mfs
    for the two-boundary ones)."""

    def __init__(self, bm, blk, params, ss, model=None, bytecode=False):
        self.bm, self.blk, self.params, self.ss = bm, blk, np.asarray(params, float), np.asarray(ss, float)
        self.model, self.bytecode = model, bytecode
        self.b = bm.blocks[blk]

    def __call__(self, y3n, x, T, nargout=4):
        if self.bytecode:
            return self._bytecode(y3n, x, T)
        outs = self.bm.call(self.blk, y3n, x, self.params, self.ss, np.asarray(T, float).reshape(-1, 1), nargout)
        if nargout == 2:
            return np.asarray(outs[0], float).reshape(-1), np.asarray(outs[1], float).reshape(-1), None, None
        g1 = outs[3]
        g1 = g1 if sparse.issparse(g1) else sparse.csc_matrix(np.asarray(g1, float))
        return (np.asarray(outs[0], float).reshape(-1), np.asarray(outs[1], float).reshape(-1),
                np.asarray(outs[2], float).reshape(-1), g1)

    def _bytecode(self, y3n, x, T):
        """The ``bytecode_wrapper`` of solve_block_decomposed_problem.m."""
        from . import bytecode as bc
        b = self.b
        n, nx = self.bm.n, len(x)
        ypath = np.asarray(y3n, float).reshape(n, 3, order="F")
        xpath = np.vstack([np.full((1, nx), np.nan), np.asarray(x, float).reshape(1, -1), np.full((1, nx), np.nan)])
        r, g1, ypath, T = bc.evaluate_block_dynamic(self.model, self.blk + 1, ypath, xpath, self.params, self.ss, T)
        mfs = b["mfs"]
        cols = np.asarray(b.get("bytecode_jacob_cols_to_sparse", []), int)
        ncol = mfs if b["Simulation_Type"] in (3, 4, 6, 7) else 3 * mfs
        g1b = np.zeros((mfs, ncol))
        sel = np.flatnonzero(cols)
        g1 = np.asarray(g1, float).reshape(mfs, -1)
        g1b[:, cols[sel] - 1] = g1[:, sel]
        return ypath.ravel(order="F"), T, np.asarray(r, float).reshape(-1), sparse.csc_matrix(g1b)


# ------------------------------------------------------------------------------------------------ solve_one_boundary.m
def solve_one_boundary(fh, y, x, ss, T, y_index_eq, periods, is_linear, blk_num, lag, maxit, solve_tolf, cutoff, ssa,
                       is_forward, o, log=None):
    """``[y, T, success, max_res, iter] = solve_one_boundary(...)`` for the dynamic problem (``is_dynamic = true``); ``y_index_eq``
    0-based, ``blk_num`` 1-based (messages)."""
    n = y.shape[0]
    Blck_size = len(y_index_eq)
    correcting_factor = 0.01
    max_resa = 1e100
    lam = 1.0
    if is_forward:
        rng = range(lag, lag + periods)
    else:
        rng = range(lag + periods - 1, lag - 1, -1)
    verbose = bool(o.get("verbosity"))
    max_res, it_iter = np.nan, 0
    first_iter_lu = None
    for it in rng:
        cvg = False
        it_iter = 0
        while not (cvg or it_iter > maxit):
            # a block function that computes a complex number (a negative base with a fractional power) raises BlockComplexError:
            # Octave goes on with complex values (max_res = (-(norm (r, Inf))^2)^0.5), pydyn's interpreter has none
            yy, T[:, it], r, g1 = fh(dynendo(y, it), x[it, :], T[:, it])
            y[:, it] = yy[n:2 * n]
            max_res = _norm_inf(r)
            if np.isnan(max_res):
                cvg = False
            elif is_linear and it_iter > 0:
                cvg = True
            else:
                cvg = max_res < solve_tolf
            if not cvg:
                if it_iter > 0:
                    if np.isnan(max_res) or (max_resa < max_res and it_iter > 1):
                        detJ = _det(g1a)
                        if abs(detJ) < 1e-7:
                            max_factor = float(np.abs(g1a).max())
                            if correcting_factor < max_factor:
                                correcting_factor = correcting_factor * 4
                                dx = _spsolve(g1 + correcting_factor * sparse.identity(Blck_size, format="csc"), r)
                                y[y_index_eq, it] = ya_save - lam * dx
                                continue
                            if verbose:
                                print("The singularity of the Jacobian matrix could not be corrected")
                            return y, T, False, max_res, it_iter
                    elif lam < 1:
                        lam = max(lam * 2, 1)
                ya = y[y_index_eq, it].copy()
                ya_save = ya
                g1a = g1
                if ssa == 4:
                    stpmax = 100 * max(np.sqrt(ya @ ya), float(Blck_size))
                    g = g1.toarray().T @ r
                    f = 0.5 * (r @ r)
                    p = -_spsolve(g1, r)
                    ya = _lnsrch(ya, f, g, p, stpmax, y, y_index_eq, it, fh, x, T, o["dynatol.x"])
                    dx = ya - y[y_index_eq, it]
                    y[y_index_eq, it] = ya
                    _, T[:, it], _, _ = fh(dynendo(y, it), x[it, :], T[:, it])    # recompute the temporary terms
                elif ssa in (0, 1, 2, 3, 6):
                    # block diagonal LU preconditioner and LBJ do not make sense for one boundary problems, hence use LU
                    force_lu = (ssa in (2, 3) and o["simul.preconditioner"] == "block_diagonal_lu") or ssa in (1, 6)
                    dx, first_iter_lu = lin_solve_iter(g1, r, {**o, "stack_solve_algo": ssa}, first_iter_lu, force_lu, periods)
                    ya = ya - lam * dx
                    y[y_index_eq, it] = ya
                else:
                    raise ValueError(f"options_.stack_solve_algo = {ssa} not implemented")
                it_iter += 1
                max_resa = max_res
        if not cvg:
            return y, T, False, max_res, it_iter
    lin = y.ravel(order="F")[np.asarray(y_index_eq, int)]
    if np.isnan(lin).any() or np.isinf(lin).any():
        return y, T, False, max_res, it_iter
    return y, T, True, max_res, it_iter


def _lnsrch(ya, f, g, p, stpmax, y, y_index_eq, it, fh, x, T, tolx):
    """``lnsrch1(ya, f, g, p, stpmax, @lnsrch1_wrapper_one_boundary, nn, nn, tolx, ...)``: the residuals at a trial point."""
    from .steady import _lnsrch1
    n = y.shape[0]
    nn = np.arange(len(ya))

    def func(z):
        yt = y.copy()
        yt[y_index_eq, it] = z
        _, _, r, _ = fh(dynendo(yt, it), x[it, :], T[:, it])
        return (r,)
    return _lnsrch1(func, ya, f, g, p, stpmax, tolx, nn, nn)[0]


# ----------------------------------------------------------------------------------------- perfect_foresight_block_problem
def fill_dynamic_endogenous(t, periods, ny, y, y0, yT):
    """perfect_foresight_problem_common.hh: the 3 ny values of period ``t`` (0-based) of the stacked path ``y`` (ny x periods)."""
    if 0 < t < periods - 1:
        return y[:, t - 1:t + 2].ravel(order="F")
    if t > 0:
        return np.concatenate([y[:, t - 1:t + 1].ravel(order="F"), yT])
    if t < periods - 1:
        return np.concatenate([y0, y[:, t:t + 2].ravel(order="F")])
    return np.concatenate([y0, y[:, t], yT])


def block_problem(bm, blk, yy, y0, yT, x, params, ss, T, periods, lag, jac=True):
    """``[y, T, residual, jacobian] = perfect_foresight_block_problem(blk, y, y0, yT, x, params, ss, T, periods, M_, options_)`` (the
    MEX file, run with the block functions of MATLAB, i.e. ``options_.use_dll = false``): the residual of the block's ``mfs``
    equations in each period, stacked, and the sparse stacked Jacobian; ``blk`` is 0-based."""
    b = bm.blocks[blk]
    mfs, n = b["mfs"], bm.n
    params, ss = np.asarray(params, float), np.asarray(ss, float)
    y = np.array(yy, float)
    TT = np.array(T, float)
    res = np.zeros(periods * mfs)
    rows, cols, vals = [], [], []
    linear = bool(b.get("is_linear"))
    G0 = None
    nan_jac = False
    for t in range(periods):
        y3n = fill_dynamic_endogenous(t, periods, n, y, y0, yT)
        compute = jac and not (linear and G0 is not None)
        try:
            with _ml.complex_as_nan():           # the MEX file: a complex element of the outputs is NaN, the others are kept
                outs = bm.call(blk, y3n, x[t + lag, :], params, ss, TT[:, t + lag].reshape(-1, 1), 4 if compute else 3)
        except BlockComplexError:
            # a complex number from an operation that cannot go on with NaN: the whole period is NaN
            res[t * mfs:(t + 1) * mfs] = np.nan
            nan_jac = True
            continue
        res[t * mfs:(t + 1) * mfs] = np.asarray(outs[2], float).reshape(-1)
        y[:, t] = np.asarray(outs[0], float).reshape(-1)[n:2 * n]
        TT[:, t + lag] = np.asarray(outs[1], float).reshape(-1)
        if jac:
            G = outs[3] if compute else G0
            if compute:
                G0 = G
            G = sparse.coo_matrix(G)
            for dt in (-1, 0, 1):
                if not 0 <= t + dt < periods:
                    continue
                m = (G.col >= (dt + 1) * mfs) & (G.col < (dt + 2) * mfs)
                rows.append(t * mfs + G.row[m])
                cols.append((t + dt) * mfs + G.col[m] - (dt + 1) * mfs)
                vals.append(G.data[m])
    if not jac:
        return y, TT, res, None
    r = np.concatenate(rows) if rows else np.zeros(0, int)
    c = np.concatenate(cols) if cols else np.zeros(0, int)
    v = np.concatenate(vals) if vals else np.zeros(0)
    keep = v != 0.0                                              # compress_stacked_jacobian
    A = sparse.csc_matrix((v[keep], (r[keep], c[keep])), shape=(periods * mfs, periods * mfs))
    if nan_jac:
        A = A.tolil()
        A[0, 0] = np.nan
        A = A.tocsc()
    return y, TT, res, A


# ------------------------------------------------------------------------------------------- solve_two_boundaries_lbj.m
def solve_two_boundaries_lbj(fh, bm, y, x, params, ss, T, blk, periods, lag, o, log=None):
    solve, mul = _kernels()
    b = bm.blocks[blk]
    ny = b["mfs"]
    n = y.shape[0]
    colptr = np.asarray(b["g1_sparse_colptr"], int)
    iyp = np.flatnonzero(np.diff(colptr[:ny + 1]))
    iyf = np.flatnonzero(np.diff(colptr[2 * ny:]))
    y_index = np.asarray(b["variable"][b["endo_nbr"] - ny:], int) - 1
    success = False
    it_iter = 0
    for it_iter in range(1, int(o["simul.maxit"]) + 1):
        c = np.zeros((ny * periods, len(iyf) + 1))
        it = lag
        yy, T[:, it], r, g1 = fh(y[:, it - 1:it + 2].ravel(order="F"), x[it, :], T[:, it])
        y[:, it] = yy[n:2 * n]
        G = g1.toarray()
        ic = np.arange(ny)
        icp = iyp.copy()
        c[ic, :] = solve(G[:, ny:2 * ny], np.hstack([G[:, 2 * ny + iyf], -r.reshape(-1, 1)]))
        for it in range(lag + 1, lag + periods):
            yy, T[:, it], r, g1 = fh(y[:, it - 1:it + 2].ravel(order="F"), x[it, :], T[:, it])
            y[:, it] = yy[n:2 * n]
            G = g1.toarray()
            j = np.hstack([G[:, ny:2 * ny], -r.reshape(-1, 1)])
            cs = np.r_[iyf, ny]
            if len(iyp):
                j[:, cs] = j[:, cs] - mul(G[:, iyp], c[icp, :])
            ic = ic + ny
            icp = icp + ny
            c[ic, :] = solve(j[:, :ny], np.hstack([G[:, 2 * ny + iyf], j[:, ny:ny + 1]]))
        dy = back_subst_lbj(c, ny, iyf, periods, mul)
        y[np.ix_(y_index, np.arange(lag, lag + periods))] = y[np.ix_(y_index, np.arange(lag, lag + periods))] + dy
        err_x = _norm_inf(dy)
        if log is not None:
            log(f"Iter: {it_iter},\t err. = {err_x:g}")
        if err_x < o["dynatol.x"]:
            success = True
            break
    _, _, ra, _ = block_problem(bm, blk, y[:, lag:lag + periods], y[:, lag - 1] if lag > 0 else np.full(n, np.nan),
                                y[:, lag + periods], x, params, ss, T, periods, lag, jac=False)
    return y, T, success, _norm_inf(ra), it_iter


# ---------------------------------------------------------------------------------------- solve_two_boundaries_stacked.m
def solve_two_boundaries_stacked(bm, y, x, params, ss, T, blk, cutoff, o, periods, lag, lead, log=None):
    b = bm.blocks[blk]
    n = y.shape[0]
    Blck_size = b["mfs"]
    y_index = np.asarray(b["variable"][b["endo_nbr"] - Blck_size:], int) - 1
    ssa = int(o["stack_solve_algo"])
    if ssa not in (0, 2, 3, 4):
        raise ValueError("Unsupported stack_solve_algo value")
    first_iter_lu = None
    y0 = y[:, lag - 1].copy() if lag > 0 else np.full(n, np.nan)
    yT = y[:, lag + periods].copy() if lead > 0 else np.full(n, np.nan)
    yy = y[:, lag:lag + periods].copy()
    cvg = False
    it_iter = 0
    correcting_factor = 0.01
    lam = 1.0
    max_res = np.nan
    verbose = bool(o.get("verbosity"))
    lu = _slu.StackedLU(Blck_size)
    det_of = detJ = None
    while not (cvg or it_iter > o["simul.maxit"]):
        yy, T, ra, g1a = block_problem(bm, blk, yy, y0, yT, x, params, ss, T, periods, lag)
        lu.mark(g1a)
        ya = yy[y_index, :].ravel(order="F")
        max_res = _norm_inf(ra)
        if np.isnan(max_res) or np.isnan(g1a.data).any():
            cvg = False
        elif b.get("is_linear") and it_iter > 0:
            cvg = True
        else:
            cvg = max_res < o["dynatol.f"]
        if not cvg:
            if it_iter > 0:
                if np.isnan(max_res) or np.isnan(g1a.data).any():
                    if det_of is not g1aa:                     # the step is halved from the same matrix again and again
                        det_of, detJ = g1aa, _det(g1aa)
                    if abs(detJ) < 1e-7:
                        max_factor = float(np.abs(g1aa).max())
                        if correcting_factor < max_factor:
                            correcting_factor = correcting_factor * 4
                            dx = -_spsolve(g1aa + correcting_factor * sparse.identity(periods * Blck_size, format="csc"), ra_save)
                            yy[y_index, :] = (ya_save + lam * dx).reshape(len(y_index), periods, order="F")
                            continue
                        y[:, lag:lag + periods] = yy
                        return y, T, False, max_res, it_iter
                    elif lam > 1e-8 and ssa != 4:
                        lam = lam / 2
                        yy[y_index, :] = (ya_save + lam * dx).reshape(len(y_index), periods, order="F")
                        continue
                    else:
                        y[:, lag:lag + periods] = yy
                        return y, T, False, max_res, it_iter
                else:
                    if lam < 1 and ssa != 4:
                        lam = max(lam * 2, 1)
            ya_save = ya
            ra_save = ra
            g1aa = g1a
            if ssa in (0, 2, 3):
                # fall back to LU if the block is too small for block_diagonal_lu
                force_lu = (ssa in (2, 3) and o["simul.preconditioner"] == "block_diagonal_lu" and o["simul.block_diagonal_lu_nperiods"] == 0
                            and o["simul.block_diagonal_lu_nlu"] == 0 and g1a.shape[0] < o["simul.block_diagonal_lu_maxlu"])
                mdx, first_iter_lu = lin_solve_iter(g1a, ra, {**o, "stack_solve_algo": ssa}, first_iter_lu, force_lu, periods)
                dx = -mdx
                ya = ya + lam * dx
                yy[y_index, :] = ya.reshape(len(y_index), periods, order="F")
            else:                                                  # stack_solve_algo = 4
                stpmax = 100 * max(np.sqrt(ya @ ya), float(len(y_index)))
                g = g1a.T @ ra
                f = 0.5 * (ra @ ra)
                p = -_spsolve(g1a, ra)
                yn = _lnsrch_stacked(bm, blk, ya, f, g, p, stpmax, y_index, yy, y0, yT, x, params, ss, T, periods, lag,
                                     o["dynatol.x"], len(ra))
                dx = ya - yn
                yy[y_index, :] = yn.reshape(len(y_index), periods, order="F")
        it_iter += 1
        if log is not None and verbose:
            log(f"iteration: {it_iter} error: {max_res:e}")
    if np.isnan(yy[y_index, :]).any() or np.isinf(yy[y_index, :]).any():
        return y, T, False, max_res, it_iter
    y[:, lag:lag + periods] = yy
    if it_iter > o["simul.maxit"]:
        return y, T, False, max_res, it_iter
    return y, T, True, max_res, it_iter


def _lnsrch_stacked(bm, blk, ya, f, g, p, stpmax, y_index, yy, y0, yT, x, params, ss, T, periods, lag, tolx, nres):
    from .steady import _lnsrch1
    nn = np.arange(nres)

    def func(z):
        y2 = yy.copy()
        y2[y_index, :] = z.reshape(len(y_index), periods, order="F")
        _, _, ra, _ = block_problem(bm, blk, y2, y0, yT, x, params, ss, T, periods, lag, jac=False)
        return (ra,)
    return _lnsrch1(func, ya, f, g, p, stpmax, tolx, nn, nn)[0]


# ------------------------------------------------------------------------------------ solve_block_decomposed_problem.m
def solve_block_decomposed_problem(bm, y, exo, params, ss, o, periods, lag, lead, model=None, bytecode=False, log=None):
    """``[y, success, maxerror, per_block_status] = solve_block_decomposed_problem(y, exo_simul, steady_state, options_, M_)``.
    ``y`` is ``endo_nbr x (lag + periods + lead)``, ``exo`` ``(lag + periods + lead) x exo_nbr``."""
    ssa = int(o["stack_solve_algo"])
    if not supported(ssa):
        raise ValueError(f"options_.stack_solve_algo = {ssa} not implemented")
    n = y.shape[0]
    y = np.array(y, float)
    T = np.full((bm.dyn_tmp_nbr, periods + lag + lead), np.nan)
    maxerror = 0.0
    status = []
    ss = np.asarray(ss, float)
    for blk, b in enumerate(bm.blocks):
        fh = BlockFunction(bm, blk, params, ss, model=model, bytecode=bytecode)
        typ = b["Simulation_Type"]
        it_iter = None
        if typ in (1, 2):
            rng = range(lag, lag + periods) if typ == 1 else range(lag + periods - 1, lag - 1, -1)
            for it in rng:
                yy, T[:, it], _, _ = fh(dynendo(y, it), exo[it, :], T[:, it], 2)
                y[:, it] = yy[n:2 * n]
            success, maxblkerror = True, 0.0
        elif typ in (3, 4, 6, 7):
            is_forward = typ in (3, 6)
            y_index = np.asarray(b["variable"][b["endo_nbr"] - b["mfs"]:], int) - 1
            y, T, success, maxblkerror, it_iter = solve_one_boundary(
                fh, y, exo, ss, T, y_index, periods, b.get("is_linear", False), blk + 1, lag, int(o["simul.maxit"]),
                o["dynatol.f"], CUTOFF, ssa, is_forward, o, log)
        else:                                                      # 5, 8: solveTwoBoundaries{Simple,Complete}
            if ssa in (1, 6):
                y, T, success, maxblkerror, it_iter = solve_two_boundaries_lbj(fh, bm, y, exo, params, ss, T, blk, periods, lag, o, log)
            else:
                y, T, success, maxblkerror, it_iter = solve_two_boundaries_stacked(bm, y, exo, params, ss, T, blk, CUTOFF, o,
                                                                                    periods, lag, lead, log)
        tmp = y[np.asarray(b["variable"], int) - 1, :]
        if np.isnan(tmp).any() or np.isinf(tmp).any():
            print(f"Inf or Nan value during the resolution of block {blk + 1}")
            success = False
        status.append({"success": success, "error": maxblkerror, "iter": it_iter})
        maxerror = maxerror if np.isnan(maxblkerror) else max(maxblkerror, maxerror)           # MATLAB's max ignores NaN
        if not success:
            return y, success, maxerror, status
    return y, True, maxerror, status
