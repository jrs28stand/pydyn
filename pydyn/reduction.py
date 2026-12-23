# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Port of Dynare 7.2 mex/sources/cycle_reduction/mexFunction.f08 and mex/sources/logarithmic_reduction/mexFunction.f08
# (Copyright (C) 2022-2026 Dynare Team, GPL-3.0-or-later; the algorithms are those of Bini, Latouche and Meini, 2002, and
# Bini and Meini, 1996), which are what Dynare 7.2 runs under Octave and MATLAB (the m-files in matlab/missing/mex are only
# used where the mex files are not built).
"""Cycle reduction and logarithmic reduction for the quadratic matrix equation ``A0 + A1 X + A2 X^2 = 0``
(``dr=cycle_reduction``, ``dr=logarithmic_reduction`` of ``stoch_simul``).

Both follow the Fortran routines Dynare calls (same recursion, same stopping rules, same ``info`` codes), with LAPACK's
``dgesv`` for ``A\\B`` and BLAS products from numpy.  ``info`` is 0 or ``(code, value)``:

====  ==============================================================================================
401   cycle reduction reached ``max_it`` (value: log of the 1-norm of the current ``A1``)
402   cycle reduction met NaN/Inf or a singular ``A1`` (same value)
403   residual check failed (value: log of the residual 1-norm)
411   logarithmic reduction reached ``max_it`` (value: log of the last increment)
412   logarithmic reduction met NaN/Inf or a singular matrix (value: 1)
413   residual check failed
====  ==============================================================================================

Differences to the m-files of ``matlab/missing/mex`` that the mex files (hence Dynare under Octave) have, and that are kept:
``logarithmic_reduction`` returns the iterate *before* the last one when it stops (the increment is below ``tol`` anyway), and
a singular matrix is reported through ``info`` instead of a warning.
The mex ``cycle_reduction`` does not return when the iteration fails (401, 402): it goes on to compute ``X`` and, if the residual
check is on (see below), reports 403 instead whenever ``X`` does not solve the equation to ``tol``.

Dynare 7.2 bug (corrected unless ``replicate_dynare_bugs``): the mex function ``cycle_reduction`` reads its fifth argument
twice, as ``max_it`` and as the object ``ch`` whose presence switches the residual check on, so the call of
``dyn_first_order_solver.m`` (``cycle_reduction(A1, B1, C1, tol, maxiter)``, which passes no ``ch``) always checks the residual
and fails with info 403 where ``norm(A0 + A1 X + A2 X^2, 1) > tol`` although the iteration converged (a model whose Jacobian
has a large scale is enough: the check is not scale invariant).  ``check=None`` means that bug-compatible default of Dynare's
call and is resolved by the caller; here ``check`` is a plain boolean."""
from __future__ import annotations

import numpy as np
from scipy.linalg import lapack

from .dynare_bugs import dynare_bug

__all__ = ["cycle_reduction", "logarithmic_reduction", "REDUCTION_MESSAGES"]

#: matlab/get_error_message.m
REDUCTION_MESSAGES = {
    401: "Cycle reduction reached the iteration limit. Try increasing maxit.",
    402: "Cycle reduction terminated with NaN/Inf.",
    403: "Cycle reduction converged to a solution that does not solve the matrix equation.",
    411: "Logarithmic reduction reached the iteration limit. Try increasing maxit.",
    412: "Logarithmic reduction terminated with NaN/Inf.",
    413: "Logarithmic reduction converged to a solution that does not solve the matrix equation.",
}


def _norm1(a):
    return float(np.max(np.sum(np.abs(a), axis=0))) if a.size else 0.0


def residual_ratio(A0, A1, A2, X):
    """Largest row of ``A0 + A1 X + A2 X^2`` relative to the same row of the coefficients times the size of ``X`` (at least 1):
    rounding error (about 1e-15) for a solution, whatever the scales of the equations."""
    if not A0.size:
        return 0.0
    with np.errstate(all="ignore"):
        g = max(1.0, float(np.abs(X).sum(axis=1).max()))
        res = np.abs(A0 + (A1 + A2 @ X) @ X).sum(axis=1)
        size = np.abs(A0).sum(axis=1) + g * np.abs(A1).sum(axis=1) + g * g * np.abs(A2).sum(axis=1)
        ratio = np.where(res == 0, 0.0, res / size)
    return float(ratio.max()) if np.isfinite(ratio).all() else np.inf


def _left_divide(a, b):
    """``a\\b`` as LAPACK's dgesv: returns (solution, info); if ``a`` is exactly singular (info > 0) ``b`` comes back unchanged."""
    _, _, x, info = lapack.dgesv(np.asfortranarray(a), np.asfortranarray(b))
    return (x if info == 0 else np.array(b, float, order="F")), int(info)


def _log(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.log(x))


def cycle_reduction(A0, A1, A2, tol, max_it, check=False, stats=None, dynare_call=False):
    """``[X, info] = cycle_reduction(A0, A1, A2, tol, max_it[, ch])``: solves ``A0 + A1 X + A2 X^2 = 0``.

    ``check=False``: the m-file's flow (``matlab/missing/mex/cycle_reduction.m`` called without ``ch``, the documented
    behaviour of ``dyn_first_order_solver.m``): a failed iteration (401, 402) returns at once, with ``X`` zero.
    ``check=True``: the mex file's flow when it is given ``max_it`` (Dynare's actual behaviour, see the module docstring): the
    iteration's failure leaves the loop only, ``X`` is still computed and the residual is checked, which overrides info 401 or
    402 by 403 when the residual exceeds ``tol``.  ``stats`` (dict, optional) receives ``iterations``.
    ``dynare_call=True``: the call is the one of ``dyn_first_order_solver.m``, so a residual above ``tol`` is a case of the Dynare
    bug (warned about: ``check`` says whether it is reproduced)."""
    A0, A1, A2 = (np.asarray(a, float) for a in (A0, A1, A2))
    n = A0.shape[0]
    max_it = int(max_it)
    info = 0
    A02 = np.empty((n, 2 * n))
    A02[:, :n], A02[:, n:] = A0, A2
    Ahat = A1.copy()
    A1i = A1.copy()
    it = 0
    with np.errstate(all="ignore"):
        while True:
            # [A0 A2] A1^-1 [A0 A2] blocks, by left division as the Fortran does
            inv_A02, info_inv = _left_divide(A1i, A02)
            Q0 = A02[:, :n] @ inv_A02
            Q2 = A02[:, n:] @ inv_A02
            A1i = A1i - Q0[:, n:] - Q2[:, :n]
            A02 = np.concatenate([-Q0[:, :n], -Q2[:, n:]], axis=1)
            Ahat = Ahat - Q2[:, :n]
            crit = _norm1(A02[:, :n])
            if crit < tol:
                if _norm1(A02[:, n:]) < tol:
                    break
            elif it == max_it:
                info = (401, _log(_norm1(A1i)))
                break
            elif np.isnan(crit) or info_inv != 0:
                info = (402, _log(_norm1(A1i)))
                break
            it += 1
        if stats is not None:
            stats["iterations"] = it + 1
        if info and not check:
            if dynare_call:                  # would the mex (which goes on and checks the residual) have reported 403?
                Xd, _ = _left_divide(Ahat, -A0)
                if _norm1(A0 + (A1 + A2 @ Xd) @ Xd) > tol:
                    dynare_bug("cycle-reduction-check", False)
            return np.zeros((n, n)), info
        X, _ = _left_divide(Ahat, -A0)
        if check or dynare_call:
            res = _norm1(A0 + (A1 + A2 @ X) @ X)
            if res > tol and dynare_bug("cycle-reduction-check", check):
                info = (403, _log(res))
    return X, info


def logarithmic_reduction(A, B, C, tol, max_it, check=False, stats=None):
    """``[G, info] = logarithmic_reduction(A, B, C, tol, max_it[, ch])`` of Dynare's mex: solves ``A G^2 + B G + C = 0``
    (``dyn_first_order_solver.m`` calls it with ``(C1, B1, A1)``)."""
    A2, A1, A0 = (np.asarray(a, float) for a in (A, B, C))      # the mex's names: A0 + A1 G + A2 G^2 = 0
    n = A0.shape[0]
    max_it = int(max_it)
    Id = np.eye(n)
    info = 0
    with np.errstate(all="ignore"):
        D02 = np.concatenate([A0, A2], axis=1)
        D02, _ = _left_divide(-A1, D02)
        G = D02[:, :n].copy()
        P = D02[:, n:].copy()
        it = 0
        while True:
            D0, D2 = D02[:, :n], D02[:, n:]
            tmp_inv = Id - D0 @ D2 - D2 @ D0
            tmp = np.concatenate([D0 @ D0, D2 @ D2], axis=1)
            tmp, info_inv = _left_divide(tmp_inv, tmp)
            G_new = G + P @ tmp[:, :n]
            P_new = P @ tmp[:, n:]
            crit = _norm1(G_new - G)
            if crit < tol:
                break
            elif it == max_it:
                info = (411, _log(crit))
                break
            elif np.isnan(crit) or info_inv != 0:
                info = (412, 1.0)
                break
            it += 1
            G, P, D02 = G_new, P_new, tmp
        if stats is not None:
            stats["iterations"] = it + 1
        if check:
            res = _norm1(A0 + (A1 + A2 @ G) @ G)
            if res > tol:
                info = (413, _log(res))
    return G, info
