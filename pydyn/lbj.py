# This file is part of pydyn.
#
# sim1_lbj and back_subst_lbj below are a Python port of matlab/perfect-foresight-models/sim1_lbj.m and back_subst_lbj.m of
# Dynare 7.2 (Copyright (C) 1996-2026 Dynare Team, https://www.dynare.org), modified in 2026, GPL-3.0-or-later.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Laffargue, Boucekkine and Juillard's algorithm for the stacked perfect-foresight problem: ``stack_solve_algo=1`` (and its synonym 6).

``sim1_lbj`` is ``sim1_lbj.m`` statement for statement.  The model comes in as a function ``dynamicmodel(it)`` that returns the
residuals and the Jacobian (columns of the existing lag, current and lead variables, in the order of ``find(lead_lag_incidence')``)
of period ``it`` (0-based column of the ``endo`` matrix), so that the same algorithm serves the model's own functions and the
bytecode MEX file (``options_.bytecode``).  In Octave mode (``reflapack.exact()``) every ``\\`` and every product is Octave's."""
from __future__ import annotations

import numpy as np


def _kernels():
    from .steady import _la
    solve, _, mul, _ = _la()
    return solve, mul


def back_subst_lbj(c, ny, iyf, periods, mul):
    """back_subst_lbj.m (``iyf``: 0-based indices of the variables that appear with a lead)."""
    c = c.copy()
    nyf = len(iyf)
    ir = (periods - 2) * ny + np.arange(ny)
    irf = np.asarray(iyf, np.intp) + (periods - 1) * ny
    for _ in range(2, periods + 1):
        c[ir, nyf] = c[ir, nyf] - mul(c[np.ix_(ir, np.arange(nyf))], c[irf, nyf].reshape(-1, 1)).reshape(-1)
        ir = ir - ny
        irf = irf - ny
    return c[:, nyf].reshape(periods, ny).T          # reshape(c(:,nrc), ny, periods)


def sim1_lbj(endo, exo, lli, lag, periods, dynamicmodel, cp, maxit, tolx, log=None, ncols=None):
    """sim1_lbj.m.  ``endo`` (lag + periods + lead rows, n) and ``exo`` (rows, n_exo) are in pydyn's layout (one row per period);
    ``lli`` is the ``n x 3`` lead-lag incidence (non-zero where the variable appears at that lag or lead);
    ``dynamicmodel(Y, X, it)`` -> ``(r, g1, g1_full)`` evaluates period ``it`` (0-based) of ``Y`` (n x time) and ``X`` (time x n_exo):
    ``g1`` has the ``ny + nyp + nyf`` columns of the existing entries, ``g1_full`` the ``3 n + n_exo`` columns of the full
    Jacobian (only used with controlled paths, ``cp``: one dict per period with 0-based ``exogenize_id``/``endogenize_id``).
    Returns (endo, exo, success, iterations)."""
    solve, mul = _kernels()
    lli = np.asarray(lli)
    Y = np.ascontiguousarray(np.asarray(endo, float).T)         # ny x time, as MATLAB
    X = np.array(exo, float)
    ny = Y.shape[0]
    nyp, nyf = int((lli[:, 0] > 0).sum()), int((lli[:, 2] > 0).sum())
    nrs, nrc = ny + nyp + nyf + 1, nyf + 1
    iyf = np.flatnonzero(lli[:, 2] > 0)
    iyp = np.flatnonzero(lli[:, 0] > 0)
    isp = np.arange(nyp)
    is_ = np.arange(nyp, ny + nyp)
    isf = iyf + nyp
    isf1 = np.arange(nyp + ny, nyf + nyp + ny + 1)
    iz = np.arange(ny + nyp + nyf)
    success = False
    if cp is not None:
        for p in range(periods):
            if len(cp[p]["exogenize_id"]):
                Y[cp[p]["exogenize_id"], p + lag] = cp[p]["values"]
    cols_sf = np.r_[isf, nrs - 1]
    it_count = 0
    for it_count in range(1, maxit + 1):
        c = np.zeros((ny * periods, nrc))
        d1, jac, jfull = dynamicmodel(Y, X, lag)
        jac = _controlled_columns(jac, jfull, cp, 0, periods, lli, nyp, ny) if cp is not None else jac
        jacobian = np.hstack([jac[:, iz], -np.asarray(d1, float).reshape(-1, 1)])
        ic = np.arange(ny)
        icp = iyp.copy()
        c[ic, :] = solve(jacobian[:, is_], jacobian[:, isf1])
        for it in range(lag + 1, lag + periods):
            d1, jac, jfull = dynamicmodel(Y, X, it)
            if cp is not None:
                jac = _controlled_columns(jac, jfull, cp, it - lag, periods, lli, nyp, ny)
            jacobian = np.hstack([jac[:, iz], -np.asarray(d1, float).reshape(-1, 1)])
            if nyp > 0:
                jacobian[:, cols_sf] = jacobian[:, cols_sf] - mul(jacobian[:, isp], c[icp, :])
            ic = ic + ny
            icp = icp + ny
            c[ic, :] = solve(jacobian[:, is_], jacobian[:, isf1])
        dy = back_subst_lbj(c, ny, iyf, periods, mul)
        Y[:, lag:lag + periods] = Y[:, lag:lag + periods] + dy
        if cp is not None:
            for p in range(periods):
                en, ex = cp[p]["endogenize_id"], cp[p]["exogenize_id"]
                if len(en) == 0:
                    continue
                Y[ex, p + lag] = cp[p]["values"]
                X[p + lag, en] = X[p + lag, en] + dy[ex, p]
        err_x = float(np.nan) if np.isnan(dy).any() else (float(np.abs(dy).max()) if dy.size else 0.0)
        if log is not None:
            log(f"Iter: {it_count},\t err. = {err_x:g}")
        if err_x < tolx:
            success = True
            break
    return np.ascontiguousarray(Y.T), X, success, it_count


def _controlled_columns(jac, jfull, cp, p0, periods, lli, nyp, ny):
    """The edits of the Jacobian of ``dynamicmodel`` in sim1_lbj.m for controlled paths (``p0``: 0-based period)."""
    jac = np.array(jac, float)
    ex_p, en_p = cp[p0]["exogenize_id"], cp[p0]["endogenize_id"]
    if p0 > 0 and len(cp[p0 - 1]["exogenize_id"]):
        idx = lli[cp[p0 - 1]["exogenize_id"], 0]
        jac[:, idx[idx > 0] - 1] = 0
    if len(ex_p):
        jac[:, nyp + np.asarray(ex_p, np.intp)] = jfull[:, 3 * ny + np.asarray(en_p, np.intp)]
    if p0 < periods - 1 and len(cp[p0 + 1]["exogenize_id"]):
        idx = lli[cp[p0 + 1]["exogenize_id"], 2]
        jac[:, idx[idx > 0] - 1] = 0
    return jac
