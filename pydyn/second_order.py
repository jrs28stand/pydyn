# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 2001-2026 Dynare Team,
# https://www.dynare.org), modified in 2026: matlab/stochastic_solver/dyn_second_order_solver.m and the order-2 part
# of matlab/stochastic_solver/stochastic_solvers.m.  The three MEX functions that Dynare's m-file calls are Dynare's own
# C++ code, in pydyn's C library (``korder/``): gensylv (libkorder/sylv), sparse_hessian_times_B_kronecker_C and
# A_times_B_kronecker_C.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's default second-order solver (``dyn_second_order_solver.m``), as an alternative to the C++ k-order library.

Dynare 7.2 solves order 2 in two ways (``stochastic_solvers.m``):

* with ``options_.k_order_solver`` (the option, or order >= 3): the C++ k-order library (:mod:`pydyn.korder`);
* otherwise: ``dyn_first_order_solver.m`` (QZ, or cycle/logarithmic reduction for ``dr=cycle_reduction`` /
  ``dr=logarithmic_reduction``) followed by ``dyn_second_order_solver.m``, which is what :func:`second_order` does.
  It also stores ``oo_.dr.fuu``.

Which of the two pydyn uses for order 2 when the .mod file does not set ``k_order_solver`` is the ``order2_solver``
option of ``pydyn.dynare()`` (``'korder'`` or ``'dynare'``, default ``'dynare'``; see :func:`resolve_order2_solver`).  ``dr=cycle_reduction``
and ``dr=logarithmic_reduction`` always use this module at order 2: the k-order library takes no reduction-based
first-order solution.

Differences in the last bits from Dynare come from the dense linear algebra that numpy performs (OpenBLAS where
Octave uses the system's reference BLAS/LAPACK), from the model derivatives, and from the first-order solution; the
three kernels are Dynare's.
"""
from __future__ import annotations

import ctypes
import warnings
from typing import NamedTuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from .perturbation import BlanchardKahnError, SolverOptionError, dr_ordering, first_order

ORDER2_SOLVERS = ("korder", "dynare")
#: the order-2 algorithm of ``pydyn.dynare()`` when the .mod file does not set ``k_order_solver`` and ``order2_solver`` is not given:
#: Dynare's own (measurements and reasons: docs/SECOND_ORDER_NOTES.md).  Change it to ``"korder"`` to make the C++ k-order library the default.
DYNARE_DEFAULT_ORDER2_SOLVER = "dynare"
#: the same for the Python API (``order2_rules``, ``pydyn.moments.solve``, forecasts, ...) on a model that ``pydyn.dynare()`` did not
#: configure: the library, as before
DEFAULT_ORDER2_SOLVER = "korder"


#: states from which on the default mode takes the matrix products of ``third_order`` (``second_order(route=None)``).  Measured on 22 models: as fast or slower
#: up to 8 states, 2 times faster at 12 and 16, 8 at 56 (129 -> 15 ms), 12 at 191 (5.6 -> 0.5 s)
FROM_STATES = 12


class SolverInfoError(BlanchardKahnError):
    """A failure of ``stochastic_solvers.m`` that Dynare reports through ``info`` (``print_info``), e.g. NaN in the Hessian."""


def resolve_order2_solver(model, solver=None) -> str:
    """The order-2 algorithm for ``model``: ``solver`` if given, else the model's ``order2_solver`` setting
    (``pydyn.dynare(..., order2_solver=...)``), else :data:`DEFAULT_ORDER2_SOLVER`."""
    s = solver if solver is not None else getattr(model, "order2_solver", None)
    if s is None:
        s = DEFAULT_ORDER2_SOLVER
    if s not in ORDER2_SOLVERS:
        raise ValueError(f"order2_solver must be one of {ORDER2_SOLVERS}, not {s!r}")
    return s


# ---------------------------------------------------------------------------------------------- the three kernels
def _lib():
    from .korder import load_library               # chooses the BLAS of the present mode: at every use
    lib = load_library()
    if not hasattr(lib, "pydyn_gensylv"):
        raise RuntimeError("libpydyn_korder.so is older than pydyn: rebuild it with korder/build.sh <Dynare 7.2 source tree> "
                           "(it now also holds gensylv and the Kronecker kernels of dyn_second_order_solver.m)")
    if getattr(lib, "_pydyn_so_bound", False):
        return lib
    dp = up = ctypes.c_void_p                      # addresses (see _dp)
    ci = ctypes.c_int
    lib.pydyn_gensylv.restype = ci
    lib.pydyn_gensylv.argtypes = [ci, ci, ci, ci, dp, dp, dp, dp, dp, ctypes.c_char_p, ci]
    lib.pydyn_A_times_B_kronecker_C.restype = None
    lib.pydyn_A_times_B_kronecker_C.argtypes = [dp, ci, ci, dp, ci, ci, dp, ci, ci, dp]
    lib.pydyn_sparse_hessian_times_B_kronecker_C.restype = None
    lib.pydyn_sparse_hessian_times_B_kronecker_C.argtypes = [up, up, dp, ci, ci, dp, ci, ci, dp, ci, ci, dp, ci]
    lib.pydyn_oct_mtimes.restype = None
    lib.pydyn_oct_mtimes.argtypes = [dp, ci, ci, dp, ci, ci, dp]
    lib.pydyn_oct_sparse_mtimes.restype = None
    lib.pydyn_oct_sparse_mtimes.argtypes = [dp, ci, ci, dp, ci, dp]
    lib.pydyn_oct_solve.restype = ci
    lib.pydyn_oct_solve.argtypes = [ci, dp, ci, dp, dp, dp]
    lib._pydyn_so_bound = True
    return lib


def _dp(a):
    """The address of the array's data (the caller keeps the array alive during the call)."""
    return a.__array_interface__["data"][0] if a is not None else None


def _f(a):
    return np.asfortranarray(a, dtype=float)


def gensylv(order, A, B, C, D):
    """``gensylv(order, A, B, C, D)`` of Dynare (mex/sources/gensylv/gensylv.cc, one output): the solution X of
    ``A X + B X (C (x) ... (x) C) = D`` (``order`` Kronecker factors)."""
    lib = _lib()
    A, B, C, D = _f(A), _f(B), _f(C), _f(D)
    n, m = A.shape[0], C.shape[0]
    if A.shape[0] != A.shape[1] or B.shape[0] != n or B.shape[1] > n or C.shape[0] != C.shape[1] or D.shape != (n, m ** order):
        raise ValueError("gensylv: inconsistent dimensions")      # the checks of gensylv.cc
    X = np.empty((n, m ** order), order="F")
    err = ctypes.create_string_buffer(512)
    if lib.pydyn_gensylv(int(order), n, m, n - B.shape[1], _dp(A), _dp(B), _dp(C), _dp(D), _dp(X), err, len(err)):
        raise SolverOptionError(err.value.decode())
    return X


def A_times_B_kronecker_C(A, B, C=None):
    """``A_times_B_kronecker_C(A, B[, C])`` of Dynare (Fortran mex): ``A (B (x) C)``, or ``A (B (x) B)``."""
    lib = _lib()
    A, B = _f(A), _f(B)
    Cc = None if C is None else _f(C)
    mC, nC = (B.shape if Cc is None else Cc.shape)
    if B.shape[0] * mC != A.shape[1]:
        raise ValueError("A_times_B_kronecker_C: Input dimension error!")
    D = np.zeros((A.shape[0], B.shape[1] * nC), order="F")
    lib.pydyn_A_times_B_kronecker_C(_dp(A), A.shape[0], A.shape[1], _dp(B), B.shape[0], B.shape[1], _dp(Cc), mC, nC, _dp(D))
    return D


def sparse_hessian_times_B_kronecker_C(A, B, C=None, threads=1):
    """``sparse_hessian_times_B_kronecker_C(A, B[, C], threads)`` of Dynare: ``A (B (x) C)`` or ``A (B (x) B)`` for the
    (symmetric-pattern) sparse Hessian ``A`` (scipy CSC matrix)."""
    lib = _lib()
    if not isinstance(A, _CSC):
        A = sp.csc_matrix(A)
        A.sort_indices()
        A = _CSC(A.shape, np.ascontiguousarray(A.indptr, dtype=np.uint64), np.ascontiguousarray(A.indices, dtype=np.uint64),
                 np.ascontiguousarray(A.data, dtype=float))
    B = _f(B)
    Cc = None if C is None else _f(C)
    mC, nC = (B.shape if Cc is None else Cc.shape)
    if B.shape[0] * mC != A.shape[1]:
        raise ValueError("sparse_hessian_times_B_kronecker_C: Input dimension error!")
    D = np.zeros((A.shape[0], B.shape[1] * nC), order="F")
    lib.pydyn_sparse_hessian_times_B_kronecker_C(_dp(A.indices), _dp(A.indptr), _dp(A.data),
                                                 A.shape[0], A.shape[1], _dp(B), B.shape[0], B.shape[1], _dp(Cc), mC, nC,
                                                 _dp(D), max(int(threads), 1))
    return D


# ---------------------------------------------------------------------------------------------- Octave's dense linear algebra
def mtimes(A, B):
    """``A*B`` of two full matrices as Octave 8.4 computes it (xgemm: DDOT, DGEMV or DGEMM of the system BLAS)."""
    lib = _lib()
    A, B = _f(A), _f(B)
    if A.shape[1] != B.shape[0]:
        raise ValueError("operator *: nonconformant arguments")
    C = np.empty((A.shape[0], B.shape[1]), order="F")
    lib.pydyn_oct_mtimes(_dp(A), A.shape[0], A.shape[1], _dp(B), B.shape[0], B.shape[1], _dp(C))
    return C


def sparse_mtimes(S, D):
    """``S*D`` for a sparse ``S`` (passed as a dense array, its zeros skipped) and a full ``D``, with the additions of
    Octave's sparse-times-full product."""
    lib = _lib()
    S, D = _f(S), _f(D)
    if S.shape[1] != D.shape[0]:
        raise ValueError("operator *: nonconformant arguments")
    R = np.empty((S.shape[0], D.shape[1]), order="F")
    lib.pydyn_oct_sparse_mtimes(_dp(S), S.shape[0], S.shape[1], _dp(D), D.shape[1], _dp(R))
    return R


def left_divide(A, B):
    """``A \\ B`` for a full square ``A`` as Octave 8.4's operator computes it: its matrix-type probe, then ``dtrtrs``
    (triangular), ``dpotrf``/``dpotrs`` (symmetric positive definite) or ``dgetrf``/``dgetrs``, with the system LAPACK; a
    matrix whose reciprocal condition estimate is negligible gets Octave's warning and its minimum-norm least-squares
    solution (``dgelsd``)."""
    from . import reflapack as _rl
    if _rl.exact():                     # Octave's Matrix::solve (LU also when rcond is negligible; least squares after a zero pivot)
        return _rl.mldivide(np.asarray(A, float), np.asarray(B, float))
    lib = _lib()
    A, B = _f(A), _f(B)
    n = A.shape[0]
    if A.shape[1] != n or B.shape[0] != n:
        raise ValueError("operator \\: nonconformant arguments")
    X = np.empty((n, B.shape[1]), order="F")
    rc = ctypes.c_double(0.0)
    if n and lib.pydyn_oct_solve(n, _dp(A), B.shape[1], _dp(B), _dp(X), ctypes.byref(rc)):
        warnings.warn("matrix singular to machine precision" + (f", rcond = {rc.value:g}" if rc.value else ""))
        X = sla.lstsq(A, B, cond=None, lapack_driver="gelsd", check_finite=False)[0]
    return X


# ---------------------------------------------------------------------------------------------- the solver
class _CSC(NamedTuple):
    """A compressed sparse column matrix as the Kronecker kernel takes it (sorted rows, no explicit zeros)."""
    shape: tuple
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray


_PATTERNS: dict = {}                                 # (id(rows), id(cols), columns wanted) -> pattern of _hessian_csc


def _hessian_pattern(rows, cols, n, kk1, nk):
    """What :func:`_hessian_csc` needs of the positions: ``(which value, indptr, indices, shape)``."""
    K = len(kk1)
    pos = np.full(nk, -1, dtype=np.int64)
    pos[kk1] = np.arange(K)
    r, p, q = np.asarray(rows, np.int64), np.asarray(cols[:, 0], np.int64), np.asarray(cols[:, 1], np.int64)
    off = np.flatnonzero(p != q)
    src = np.concatenate([np.arange(len(r)), off])
    R, a, b = r[src], pos[np.concatenate([p, q[off]])], pos[np.concatenate([q, p[off]])]
    ok = (a >= 0) & (b >= 0)
    src, R, c = src[ok], R[ok], (a + K * b)[ok]
    o = np.lexsort((R, c))
    indptr = np.concatenate([[0], np.cumsum(np.bincount(c, minlength=K * K))]).astype(np.uint64)
    return src[o], indptr, R[o].astype(np.uint64), (n, K * K)


def _hessian_csc(rows, cols, vals, n, kk1, nk):
    """``g2(:, kk2(kk1, kk1))`` as a sparse matrix (dyn_second_order_solver.m: ``kk2 = reshape(1:nk^2, nk, nk)``), from the
    list of the distinct entries (p <= q) of the symmetric Hessian: column ``a + K*b`` holds ``H(:, kk1(a), kk1(b))``."""
    key = (id(rows), id(cols), kk1.tobytes(), n, nk)
    kept = _PATTERNS.get(key)
    if kept is None or kept[0] is not rows or kept[1] is not cols:
        if len(_PATTERNS) > 32:
            _PATTERNS.clear()
        kept = _PATTERNS[key] = (rows, cols, _hessian_pattern(rows, cols, n, kk1, nk))
    src, indptr, indices, shape = kept[2]
    v = np.asarray(vals, float)[src]
    if not v.all():                                    # Octave's sparse() drops the zeros
        nz = v != 0
        indptr = np.concatenate([[0], np.cumsum(nz)]).astype(np.uint64)[indptr.astype(np.int64)]
        v, indices = v[nz], indices[nz]
    return _CSC(shape, indptr, indices, v)


def _derivatives(model, ys, params):
    """``g1`` (dense, n x (3n + exo + exo_det)) and the entries of the Hessian ``g2`` at the steady state, with Dynare's
    column order (lags, current, leads, exogenous, deterministic exogenous)."""
    n = model.n_endo
    x = np.concatenate([model.exo_steady(), model.exo_det_steady()])
    yy = np.tile(ys, 3)
    r1, c1, v1 = model.dynamic_full_derivs(1, yy, x, params, ys)
    nk = 3 * n + model.n_exo + model.n_exo_det
    g1 = np.zeros((n, nk))
    g1[r1, c1[:, 0]] = v1
    r2, c2, v2 = model.dynamic_full_derivs(2, yy, x, params, ys)
    return g1, (np.asarray(r2), np.asarray(c2), np.asarray(v2, float)), nk


def dyn_second_order_solver(g1, g2, dr, lli, nk, nexo, nexo_det, Sigma_e, threads=1, parts=None):
    """``dyn_second_order_solver.m``: adds ``ghxx``, ``ghuu``, ``ghxu``, ``ghs2`` and ``fuu`` to ``dr``.

    ``g1``: dense Jacobian (n x nk); ``g2``: ``(rows, cols, vals)`` of the distinct entries of the Hessian; ``dr``: dict with
    ``ghx``, ``ghu`` (decision-rule order) and ``order_var``; ``lli``: ``model.lead_lag_incidence`` (n x 3);
    ``Sigma_e``: covariance of the shocks.  ``parts`` (a dict): receives what :func:`risk_correction` needs to give ``ghs2`` for
    another covariance."""
    order_var = np.asarray(dr["order_var"], int)
    n = len(order_var)
    _, _, cnt = dr_ordering(lli)
    nstatic, npred, nboth, nfwrd = cnt["nstatic"], cnt["npred"], cnt["nboth"], cnt["nfwrd"]
    nspred, nsfwrd = npred + nboth, nboth + nfwrd
    ghx, ghu = np.asarray(dr["ghx"], float), np.asarray(dr["ghu"], float)
    dr = dict(dr)
    for k in ("ghxx", "ghuu", "ghxu", "ghs2"):
        dr[k] = np.zeros((0, 0))
    # indices in the DR-reordered variables
    klag = nstatic + np.arange(nspred)
    kcurr = np.nonzero(np.asarray(lli)[order_var, 1] > 0)[0]
    klead = nstatic + npred + np.arange(nsfwrd)
    # indices in the g1 columns that map to DR order
    ilag = order_var[klag]
    icurr = n + order_var[kcurr]
    ilead = 2 * n + order_var[klead]
    kk1 = np.concatenate([ilag, icurr, ilead, 3 * n + np.arange(nexo + nexo_det)]).astype(np.int64)
    rows, cols, vals = g2
    G2 = _hessian_csc(rows, cols, vals, n, kk1, nk)                     # g2(:, kk2(kk1, kk1))
    Z = np.zeros

    # ghxx
    A = Z((n, n))
    A[:, kcurr] = g1[:, icurr]
    A[:, klag] = A[:, klag] + sparse_mtimes(g1[:, ilead], ghx[klead, :])
    B = Z((n, n))
    B[:, nstatic + npred:] = g1[:, ilead]
    C = ghx[klag, :]
    zx = np.vstack([np.eye(nspred), ghx[kcurr, :], mtimes(ghx[klead, :], ghx[klag, :]), Z((nexo, nspred)), Z((nexo_det, nspred))])
    zu = np.vstack([Z((nspred, nexo)), ghu[kcurr, :], mtimes(ghx[klead, :], ghu[klag, :]), np.eye(nexo), Z((nexo_det, nexo))])
    rhs = sparse_hessian_times_B_kronecker_C(G2, zx, None, threads)
    rhs = -rhs
    ghxx = gensylv(2, A, B, C, rhs)

    # ghxu
    rhs = sparse_hessian_times_B_kronecker_C(G2, zx, zu, threads)
    abcOut = A_times_B_kronecker_C(ghxx, ghx[klag, :], ghu[klag, :])
    rhs = -rhs - mtimes(B, abcOut)
    ghxu = left_divide(A, rhs)

    # ghuu
    rhs = sparse_hessian_times_B_kronecker_C(G2, zu, None, threads)
    B1 = A_times_B_kronecker_C(mtimes(B, ghxx), ghu[klag, :])
    rhs = -rhs - B1
    ghuu = left_divide(A, rhs)

    # ghs2: derivatives of F with respect to forward variables
    O1 = Z((n, nstatic))
    O2 = Z((n, nfwrd))
    LHS = Z((n, n))
    LHS[:, kcurr] = g1[:, icurr]
    RHS = Z((n, nexo ** 2))
    E = np.eye(n)
    G2f = _hessian_csc(rows, cols, vals, n, ilead.astype(np.int64), nk)   # g2(:, kk2(ilead, ilead)): only the forward variables
    B1 = sparse_hessian_times_B_kronecker_C(G2f, ghu[klead, :], None, threads)
    RHS = RHS + sparse_mtimes(g1[:, ilead], ghuu[klead, :]) + B1
    LHS = LHS + sparse_mtimes(g1[:, ilead], E[klead, :] + np.hstack([O1[klead, :], ghx[klead, :], O2[klead, :]]))
    if parts is not None:
        parts.update(LHS=LHS, RHS=RHS)
    dr.update(ghxx=ghxx, ghxu=ghxu, ghuu=ghuu, **risk_correction(LHS, RHS, Sigma_e))
    return dr


def risk_correction(LHS, RHS, Sigma_e):
    """``ghs2`` and ``fuu``: the only parts of the second-order rules that depend on the covariance of the shocks."""
    fuu = mtimes(RHS, np.asarray(Sigma_e, float).ravel(order="F").reshape(-1, 1))
    return {"ghs2": left_divide(LHS, -fuu), "fuu": fuu}


def _check_solvable(model, order):
    """The errors of ``stochastic_solvers.m`` before it computes anything at order >= 2 (the messages of the m-file)."""
    from .optimal_policy import _hessian_eq_zero
    from .perturbation import check_aim_solver
    check_aim_solver(model, 1 if _hessian_eq_zero(model) else order)
    lli = np.asarray(model.lead_lag_incidence)
    if not (lli[:, 0] > 0).any():
        raise SolverOptionError("2nd and 3rd order approximation not implemented for purely forward models "
                                "(to circumvent this restriction, add a backward-looking dummy equation of the form: junk=0.9*junk(-1); "
                                "the C++ k-order solver has the same restriction)")
    if not (lli[:, 2] > 0).any():
        if model.n_exo_det:
            raise SolverOptionError("var_exo_det not implemented for purely backwards models")
        raise SolverOptionError("2nd and 3rd order approximation not implemented for purely backward models "
                                "(to circumvent this restriction, add a forward-looking dummy equation of the form: junk=0.9*junk(+1); "
                                "the C++ k-order solver has the same restriction)")


def second_order(model, ys=None, params=None, qz_criterium=None, reduction=None, sol=None, Sigma_e=None, threads=1,
                 pruning=False, loglinear=False, parts=None, route=None) -> dict:
    """Second-order decision rules by Dynare's default algorithm: ``dyn_first_order_solver.m`` (pydyn's first-order solver:
    QZ, or ``reduction`` = ``{"kind": "cycle"|"logarithmic", "tol", "maxiter"}`` as in :func:`pydyn.perturbation.first_order`)
    and ``dyn_second_order_solver.m``.

    Returns the same dict as :func:`pydyn.korder.k_order` at order 2 (``ghx``, ``ghu``, ``ghxx``, ``ghxu``, ``ghuu``,
    ``ghs2``, ``ys``, ``order_var``, ``state_var``, ...) plus ``fuu``; it holds no folded tensors (``g_0`` ... ``g_2``)
    and no pruning tensors (neither does Dynare's solver).  ``sol`` is an already computed first-order solution
    (``first_order(model, ys, params, qz_criterium, reduction=reduction)``) to start from.

    ``route``: ``'dynare'``, the steps of Dynare's m-file and its three MEX functions; ``'products'``, the same equations
    by the matrix products of :mod:`pydyn.third_order` (equal up to rounding).  None: the first in Octave mode, where the user asked for
    ``order2_solver='dynare'``, and for models with fewer than ``FROM_STATES`` states; else the second.  The dict's ``route`` says which it was."""
    if route not in (None, "dynare", "products"):
        raise ValueError(f"route must be 'dynare' or 'products', not {route!r}")
    if route == "products" and model.n_exo_det:
        raise ValueError("route='products' is not available with deterministic exogenous variables (varexo_det)")
    if loglinear:
        raise SolverOptionError("Loglinear options currently only works at order 1")
    _check_solvable(model, 2)
    if sol is None:
        sol = first_order(model, ys=ys, params=params, qz_criterium=qz_criterium, loglinear=False, reduction=reduction)
    ys = np.asarray(sol.ys, float)
    params = np.asarray(sol.params, float)
    g1, g2, nk = _derivatives(model, ys, params)
    _info_checks(model, g1, g2, params)
    dr = {"ys": ys, "order_var": sol.order_var, "state_var": sol.state_var, "ghx": sol.ghx, "ghu": sol.ghu, "order": 2,
          "pruning": bool(pruning), "params": params.copy()}
    Sigma = np.asarray(model.Sigma_e if Sigma_e is None else Sigma_e, float)
    from . import reflapack
    if route == "products" or (route is None and reflapack.regroup() and len(sol.state_var) >= FROM_STATES and not model.n_exo_det
                               and not getattr(model, "_order2_as_dynare", False)):
        from .third_order import solve
        rows, cols = np.nonzero(g1)
        risk = {}
        got = solve(model, [(rows, cols[:, None], g1[rows, cols]), g2], ys, Sigma, qz_criterium, False, first=(sol.ghx, sol.ghu), risk=risk)
        if got is not None:
            dr.update({k: got[k] for k in ("ghxx", "ghxu", "ghuu", "ghs2")}, fuu=risk["fuu"], eigenvalues=sol.eigenvalues, route="products")
            if parts is not None:
                parts.update(LHS=risk["LHS"], RHS=risk["RHS"])
            return dr
    dr = dyn_second_order_solver(g1, g2, dr, model.lead_lag_incidence, nk, model.n_exo, model.n_exo_det, Sigma, threads, parts)
    dr["eigenvalues"], dr["route"] = sol.eigenvalues, "dynare"
    return dr


def order2_rules(model, solver=None, **kw) -> dict:
    """``k_order(model, order=2, **kw)`` by the order-2 algorithm in force (:func:`resolve_order2_solver`): the C++ k-order
    library, or Dynare's MATLAB path (:func:`second_order`: first-order solution, ``dyn_second_order_solver.m``).  The
    library is used whatever ``solver`` says if the .mod file sets ``k_order_solver`` or when pruning tensors are asked for.
    A failure to solve on the MATLAB path is raised as ``KOrderError`` (with Dynare's ``info`` code), as the library's would be;
    an ``error()`` of Dynare's (``SolverOptionError``) is raised as it is.  Same keywords as
    :func:`pydyn.korder.k_order` (``ys``, ``params``, ``pruning``, ``qz_criterium``, ``loglinear``, ``Sigma_e``)."""
    from . import options as _opt
    from .korder import KOrderError, k_order
    from .optimal_policy import _hessian_eq_zero
    from .perturbation import check_aim_solver
    check_aim_solver(model, 1 if _hessian_eq_zero(model) else 2)     # Dynare's error(), not a failure to solve at this point
    if (resolve_order2_solver(model, solver) != "dynare" or _opt.stoch_options(model).get("k_order_solver")
            or kw.get("pruning")):
        return k_order(model, order=2, **kw)
    try:
        return second_order(model, ys=kw.get("ys"), params=kw.get("params"), qz_criterium=kw.get("qz_criterium"),
                            Sigma_e=kw.get("Sigma_e"), loglinear=bool(kw.get("loglinear")))
    except BlanchardKahnError as exc:          # a failure to solve at this point, with Dynare's info code; a SolverOptionError (an
        err = KOrderError(str(exc))           # error() of Dynare's) is not caught: it stops the run, as in Dynare
        err.info = getattr(exc, "info", None)
        raise err from exc


def _info_checks(model, g1, g2, params):
    """The ``info`` codes of stochastic_solvers.m for the derivatives (11, 12, 10, 8)."""
    def err(code, msg):
        e = SolverInfoError(msg)
        e.info = (code, float("nan"))
        return e
    v2 = g2[2]
    if np.any(np.isinf(v2)):
        raise err(11, "The Hessian of the dynamic model used for second order solutions must not contain Inf")
    if np.any(np.isnan(v2)):
        raise err(12, "The Hessian of the dynamic model used for second order solutions must not contain NaN")
    if np.any(np.isinf(g1)):
        raise err(10, "The Jacobian of the dynamic model contains Inf. For more information, use options_.debug.")
    if np.any(np.isnan(g1)):
        bad = [nm for nm, v in zip(model.param_names, params) if not np.isfinite(v)]
        raise err(8, "The Jacobian contains NaNs because the following parameters are NaN: " + ", ".join(bad)
                  if bad else "The Jacobian contains NaNs. For more information, use options_.debug.")
