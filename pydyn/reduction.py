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

from . import _ckernel
from .dynare_bugs import dynare_bug
from . import reflapack as _rl
from .reflapack import regroup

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
    if _rl.exact():                                  # the reference LAPACK's dgesv (dgetrf, dgetrs), as the mex files call it
        lu, piv, info = _rl._getrf(a)
        return (_rl.getrs(lu, piv, b) if info == 0 else np.array(b, float, order="F")), int(info)
    _, _, x, info = lapack.dgesv(np.asfortranarray(a), np.asfortranarray(b))
    return (x if info == 0 else np.array(b, float, order="F")), int(info)


def _mm(a, b, add=None, sign=1.0):
    """``add + sign*a*b`` (Dynare's ``matmul_add``: in Octave mode one call of the reference ``dgemm``)."""
    if not _rl.exact():
        return sign * (a @ b) if add is None else add + sign * (a @ b)
    if add is None:
        return _rl._dgemm("N", "N", a, sign * b)
    return _rl.dgemm_acc("N", "N", a, sign * b, add)


def _residual(A0, A1, A2, X):
    return _norm1(_mm(_mm(A2, X, A1), X, A0))


def _log(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.log(x))


def _span(a):
    """The slice from the first to the last non-zero column of ``a``."""
    k = np.flatnonzero(a.any(axis=0))
    return slice(int(k[0]), int(k[-1]) + 1) if k.size else slice(0, 0)


def _left_divide_f(a, b):
    """``a\\b`` in place (both in Fortran order and not needed any more), or None where LAPACK finds ``a`` singular."""
    _, _, x, info = lapack.dgesv(a, b, overwrite_a=1, overwrite_b=1)
    return x if info == 0 else None


def _cycle_reduction_columns(A0, A1, A2, tol, max_it, compiled=True):
    """The iteration of :func:`cycle_reduction` without the columns and rows of ``A0`` and ``A2`` that are zero (they are zero in every
    iterate): the lagged part of the matrix has non-zeros in the columns of the states only, the led part in those of the jumpers.
    Returns ``(X, iterations)``, or None where the iteration does not simply converge (the full version then says what Dynare reports).
    ``_ckernels/reduction.c`` runs these statements in C (``compiled=False``: here)."""
    n = A0.shape[0]
    S, F = _span(A0), _span(A2)
    r = _ckernel.reduction("cycle", A0, A1, A2, S, F, tol, max_it) if compiled else False
    if r is not False:
        return r
    r0, r2 = np.flatnonzero(A0.any(axis=1)), np.flatnonzero(A2.any(axis=1))
    s, m = S.stop - S.start, S.stop - S.start + F.stop - F.start
    a0, a2 = np.asfortranarray(A0[r0][:, S]), np.asfortranarray(A2[r2][:, F])
    A1i, Ahat = np.array(A1, order="F"), np.array(A1, order="F")
    for it in range(max_it + 1):
        x = np.zeros((n, m), order="F")
        x[r0, :s], x[r2, s:] = a0, a2
        x = _left_divide_f(A1i.copy(order="F"), x)
        if x is None:
            return None
        Q0, Q2 = a0 @ x[S], a2 @ x[F]
        A1i[r0, F] -= Q0[:, s:]
        A1i[r2, S] -= Q2[:, :s]
        Ahat[r2, S] -= Q2[:, :s]
        a0, a2 = np.asfortranarray(-Q0[:, :s]), np.asfortranarray(-Q2[:, s:])
        crit, crit2 = _norm1(a0), _norm1(a2)
        if not np.isfinite(crit + crit2):
            return None
        if crit < tol and crit2 < tol:
            x = _left_divide_f(Ahat, np.asfortranarray(-A0[:, S]))
            if x is None or not np.isfinite(x).all():
                return None
            X = np.zeros((n, n), order="F")
            X[:, S] = x
            return X, it + 1
    return None


def _logarithmic_reduction_columns(A0, A1, A2, tol, max_it, compiled=True):
    """The iteration of :func:`logarithmic_reduction` without the zero columns, as :func:`_cycle_reduction_columns`: ``(G, iterations)`` or
    None."""
    n = A0.shape[0]
    S, F = _span(A0), _span(A2)
    r = _ckernel.reduction("log", A0, A1, A2, S, F, tol, max_it) if compiled else False
    if r is not False:
        return r
    s = S.stop - S.start
    d = np.empty((n, s + F.stop - F.start), order="F")
    d[:, :s], d[:, s:] = A0[:, S], A2[:, F]
    d = _left_divide_f(np.asfortranarray(-A1), d)
    if d is None:
        return None
    G, P = d[:, :s].copy(order="F"), d[:, s:].copy(order="F")
    for it in range(max_it + 1):
        D0, D2 = d[:, :s], d[:, s:]
        M = np.zeros((n, n), order="F")
        M[np.arange(n), np.arange(n)] = 1.0
        M[:, F] -= D0 @ D2[S]
        M[:, S] -= D2 @ D0[F]
        t = np.empty_like(d)
        t[:, :s], t[:, s:] = D0 @ D0[S], D2 @ D2[F]
        t = _left_divide_f(M, t)
        if t is None:
            return None
        step = P @ t[F, :s]
        Gn = G + step
        crit = _norm1(Gn - G)
        if not np.isfinite(crit):
            return None
        if crit < tol:
            X = np.zeros((n, n), order="F")
            X[:, S] = G
            return X, it + 1
        G, P, d = Gn, P @ t[F, s:], t
    return None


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
    if regroup() and n:
        with np.errstate(all="ignore"):
            r = _cycle_reduction_columns(A0, A1, A2, tol, max_it)
            if r is not None and not ((check or dynare_call) and _norm1(A0 + (A1 + A2 @ r[0]) @ r[0]) > tol):
                if stats is not None:
                    stats["iterations"] = r[1]
                return r[0], 0
    A02 = np.empty((n, 2 * n))
    A02[:, :n], A02[:, n:] = A0, A2
    Ahat = A1.copy()
    A1i = A1.copy()
    it = 0
    with np.errstate(all="ignore"):
        while True:
            # [A0 A2] A1^-1 [A0 A2] blocks, by left division as the Fortran does
            inv_A02, info_inv = _left_divide(A1i, A02)
            Q0 = _mm(A02[:, :n], inv_A02)
            Q2 = _mm(A02[:, n:], inv_A02)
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
                if _residual(A0, A1, A2, Xd) > tol:
                    dynare_bug("cycle-reduction-check", False)
            return np.zeros((n, n)), info
        X, _ = _left_divide(Ahat, -A0)
        if check or dynare_call:
            res = _residual(A0, A1, A2, X)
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
    if regroup() and n:
        with np.errstate(all="ignore"):
            r = _logarithmic_reduction_columns(A0, A1, A2, tol, max_it)
            if r is not None and not (check and _norm1(A0 + (A1 + A2 @ r[0]) @ r[0]) > tol):
                if stats is not None:
                    stats["iterations"] = r[1]
                return r[0], 0
    with np.errstate(all="ignore"):
        D02 = np.concatenate([A0, A2], axis=1)
        D02, _ = _left_divide(-A1, D02)
        G = D02[:, :n].copy()
        P = D02[:, n:].copy()
        it = 0
        while True:
            D0, D2 = D02[:, :n], D02[:, n:]
            tmp_inv = _mm(D2, D0, _mm(D0, D2, Id, -1.0), -1.0)
            tmp = np.concatenate([_mm(D0, D0), _mm(D2, D2)], axis=1)
            tmp, info_inv = _left_divide(tmp_inv, tmp)
            G_new = _mm(P, tmp[:, :n], G)
            P_new = _mm(P, tmp[:, n:])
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
            res = _residual(A0, A1, A2, G)
            if res > tol:
                info = (413, _log(res))
    return G, info
