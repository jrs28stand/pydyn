# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Ports of GNU Octave 8.4's scripts scripts/sparse/gmres.m, bicgstab.m, private/__alltohandles__.m, private/__default__input__.m and
# of the builtin mgorth (Copyright (C) the Octave authors, GPL-3.0-or-later), modified in 2026 for Python.
"""Octave's ``gmres`` and ``bicgstab``, statement for statement: the starting point, the Arnoldi (modified Gram-Schmidt) process, the
small least-squares problem, the stopping rules (GMRES stops on its Arnoldi estimate of the preconditioned residual, ``presn <=
tol * norm (M \\ b)``; BiCGStab on ``norm (res) <= tol * norm (b)``), the flags, the best iterate returned, and the convergence message
printed when the function is called with fewer than two outputs (``nargout < 2``).

The operands are the ones Octave accepts: ``A`` a square matrix (dense array, scipy sparse) or a callable, the preconditioners ``M1``,
``M2`` square matrices (applied as ``M \\ x``, a singular one is flag 2: Octave turns ``Octave:singular-matrix`` into an error there) or
callables.  In Octave mode (:func:`pydyn.reflapack.exact`) every product, dot product, norm and solve is the reference-BLAS/LAPACK
one of Octave.  ``printf`` receives the text of the messages (default: standard output).
"""
from __future__ import annotations

import sys
import warnings

import numpy as np

from . import reflapack as _rl
from .refblas import norm2 as _norm2

__all__ = ["gmres", "bicgstab", "mgorth", "mldivide", "KrylovError", "fmt_d"]

_EPS = np.finfo(float).eps


class KrylovError(Exception):
    """An ``error`` of gmres.m, bicgstab.m or __alltohandles__.m (the message is Octave's)."""


def fmt_e(v):
    """``printf ("%e", v)`` with Octave's spelling of NaN and Inf."""
    v = float(v)
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return "%e" % v


def fmt_d(v):
    """Octave's ``printf ("%d", v)``: an integer value as an integer, any other as ``%g`` (``NaN``, ``Inf`` spelt as Octave)."""
    v = float(v)
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    if v == int(v) and abs(v) < 2 ** 63:
        return "%d" % int(v)
    return "%g" % v


def _is_sparse(M):
    from scipy import sparse
    return sparse.issparse(M)


def _norm(x):
    x = np.asarray(x, float).ravel()
    return _norm2(x) if _rl.exact() else float(np.linalg.norm(x))


def _dot(x, y):
    """``x' * y`` of two column vectors (``ddot``)."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    if _rl.exact() and x.size:
        return float(_rl.mtimes(x.reshape(1, -1), y.reshape(-1, 1))[0, 0])
    return float(x @ y)


def _matvec(A, x):
    """``A * x`` for a dense or sparse square matrix and a vector (a sparse matrix: the columns are added one after the other, as
    ``SparseMatrix * ColumnVector`` does; dense: ``dgemv``)."""
    x = np.asarray(x, float)
    if _is_sparse(A):
        from scipy import sparse
        return np.asarray(sparse.csc_matrix(A) @ x.ravel()).reshape(x.shape)
    A = np.asarray(A, float)
    if _rl.exact():
        return np.asarray(_rl.mtimes(A, x.reshape(-1, 1))).reshape(x.shape)
    return (A @ x.ravel()).reshape(x.shape)


def mldivide(M, x):
    """``M \\ x`` for a square dense or sparse ``M`` as Octave computes it (warns ``OctaveSingularWarning`` where Octave's "matrix
    singular to machine precision" would)."""
    x = np.asarray(x, float)
    if _is_sparse(M):
        from scipy import sparse
        y = _rl.sparse_mldivide(sparse.csc_matrix(M), x.ravel()) if _rl.available() else None
        if y is None:
            from .perfect_foresight import _backslash
            y = _backslash(sparse.csc_matrix(M), x.ravel())
        return np.asarray(y).reshape(x.shape)
    M = np.asarray(M, float)
    if _rl.exact():
        return np.asarray(_rl.mldivide(M, x.reshape(-1, 1))).reshape(x.shape)
    return np.linalg.solve(M, x.ravel()).reshape(x.shape)


def mgorth(x, V):
    """``[y, h] = mgorth (x, V)``: ``x`` orthogonalised against the columns of ``V`` one after the other (modified Gram-Schmidt),
    ``h`` the coefficients followed by the norm of what is left; ``y`` is normalised where that norm is positive."""
    x = np.array(x, float).ravel()
    Vc = V.shape[1]
    h = np.zeros(Vc + 1)
    for j in range(Vc):
        vj = V[:, j]
        h[j] = _dot(vj, x)
        x = x - h[j] * vj
    h[Vc] = _norm(x)
    if h[Vc] > 0:
        x = x / h[Vc]
    return x, h


def _handles(A, b, M1, M2, solver):
    """``__alltohandles__``"""
    def fn(M, name):
        if M is None or (hasattr(M, "__len__") and not callable(M) and np.size(M) == 0):
            return lambda x: x
        if callable(M):
            return M
        if not (_is_sparse(M) or isinstance(M, np.ndarray)) or M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise KrylovError(f"{solver}: {name} must be a square matrix or a function handle")
        return lambda x: mldivide(M, x)
    if callable(A):
        Afcn = A
    else:
        if not (_is_sparse(A) or isinstance(A, np.ndarray)) or A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise KrylovError(f"{solver}: A must be a square matrix or a function handle")
        if A.shape[1] != np.shape(b)[0]:
            raise KrylovError("__alltohandles__: dimension of B is not consistent with A")
        Afcn = lambda x: _matvec(A, x)    # noqa: E731
    return Afcn, fn(M1, "M1"), fn(M2, "M2")


def _default(x, d):
    return d if x is None or (not callable(x) and np.size(x) == 0) else x


def _singular_as_error():
    """``warning ("error", "Octave:singular-matrix", "local")``"""
    cm = warnings.catch_warnings()
    return cm


def gmres(A, b, restart=None, tol=None, maxit=None, M1=None, M2=None, x0=None, *, nargout=5, printf=None):
    """``[x, flag, relres, iter, resvec] = gmres (A, b, restart, tol, maxit, M1, M2, x0)`` of Octave 8.4.  ``nargout < 2`` prints the
    convergence message (to ``printf``)."""
    out = printf or sys.stdout.write
    b = np.asarray(b, float).reshape(-1, 1) if np.ndim(b) <= 1 else np.asarray(b, float)
    Afcn, M1fcn, M2fcn = _handles(A, b, M1, M2, "gmres")
    tol = _default(tol, 1e-06)
    x0 = _default(x0, np.zeros(b.shape))
    x0 = np.asarray(x0, float).reshape(b.shape)
    empty_restart = restart is None or np.size(restart) == 0
    empty_maxit = maxit is None or np.size(maxit) == 0
    size_b = b.shape[0]
    if tol >= 1:
        warnings.warn("Input tol is bigger than 1. \n Try to use a smaller tolerance.")
    elif tol <= _EPS / 2:
        warnings.warn("Input tol may not be achievable by gmres. \n Try to use a bigger tolerance.")

    if empty_restart and empty_maxit:
        restart = size_b
        maxit = 1
        max_iter_number = min(size_b, 10)
    elif (not empty_restart and restart <= 0) or (not empty_maxit and maxit <= 0):
        raise KrylovError("gmres: MAXIT and RESTART must be positive integers")
    elif not empty_restart and restart < size_b and empty_maxit:
        maxit = min(size_b / restart, 10)
        max_iter_number = maxit * restart
    elif not empty_restart and restart == size_b and empty_maxit:
        maxit = 1
        max_iter_number = min(size_b, 10)
    elif not empty_restart and restart > size_b and empty_maxit:
        warnings.warn(f"RESTART is {restart} but it should be bounded by SIZE(A,2).\n Setting restart to {size_b}. \n")
        restart = size_b
        maxit = 1
        max_iter_number = restart
    elif empty_restart and maxit <= size_b:
        restart = size_b
        max_iter_number = maxit
    elif empty_restart and maxit > size_b:
        warnings.warn(f"MAXIT is {maxit} but it should be bounded by SIZE(A,2). \n Setting MAXIT to {size_b}")
        restart = size_b
        maxit = size_b
        max_iter_number = size_b
    elif restart > size_b and not empty_maxit:
        warnings.warn(f"RESTART is {restart} but it should be bounded by SIZE(A,2).\n Setting restart to {size_b}. \n")
        restart = size_b
        max_iter_number = restart * maxit
    elif restart == size_b and maxit <= size_b:
        max_iter_number = maxit
    else:
        max_iter_number = restart * maxit
    restart = int(restart)

    prec_b_norm = _norm(b)
    if prec_b_norm == 0:
        if nargout < 2:
            out("The right hand side vector is all zero so gmres\nreturned an all zero solution without iterating.\n")
        return b.copy(), 0, 0.0, np.array([0.0, 0.0]), np.array([0.0])

    x_old = x_pr = x_min = x = x0.copy()
    B = np.zeros(restart + 1)
    V = np.zeros((size_b, restart))
    H = np.zeros((restart + 1, restart))
    it_total = 1
    iter_min = 0
    outer_it = 1
    restart_it = 1
    it = np.zeros(2)
    resvec = np.zeros(int(max_iter_number) + 1)
    flag = 1
    presn = 0.0

    u = Afcn(x_old)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", _rl.OctaveSingularWarning)
            prec_res = M1fcn(b - u)
            prec_res = M2fcn(prec_res)
            presn = _norm(prec_res)
            resvec[0] = presn
            z = M1fcn(b)
            z = M2fcn(z)
            prec_b_norm = _norm(z)
            B[0] = presn
            V[:, 0] = (prec_res / presn).ravel()
    except _rl.OctaveSingularWarning:
        flag = 2

    iter_ = it_total
    while flag != 2 and iter_ <= max_iter_number and presn > tol * prec_b_norm:
        if restart_it > restart:
            restart_it = 1
            outer_it += 1
            x_old = x
            u = Afcn(x_old)
            prec_res = M1fcn(b - u)
            prec_res = M2fcn(prec_res)
            presn = _norm(prec_res)
            B[0] = presn
            H[:] = 0
            V[:, 0] = (prec_res / presn).ravel()
        u = Afcn(V[:, restart_it - 1].reshape(-1, 1))
        tmp = M1fcn(u)
        tmp = M2fcn(tmp)
        newv, hcol = mgorth(tmp, V[:, :restart_it])
        # V(:, restart_it+1) is outside V when restart_it == restart: Octave grows V by one column (its last column is then never read)
        if restart_it < restart:
            V[:, restart_it] = newv
        H[:restart_it + 1, restart_it - 1] = hcol
        Hs = H[:restart_it + 1, :restart_it]
        Y = (_rl.mldivide(Hs, B[:restart_it + 1].reshape(-1, 1)) if _rl.exact()
             else np.linalg.lstsq(Hs, B[:restart_it + 1], rcond=None)[0]).reshape(-1)
        Hy = np.asarray(_rl.mtimes(Hs, Y[:restart_it].reshape(-1, 1))).ravel() if _rl.exact() else Hs @ Y[:restart_it]
        little_res = B[:restart_it + 1] - Hy
        presn = _norm(little_res)
        Vy = (np.asarray(_rl.mtimes(V[:, :restart_it], Y[:restart_it].reshape(-1, 1))).ravel()
              if _rl.exact() else V[:, :restart_it] @ Y[:restart_it])
        x = x_old + Vy.reshape(x_old.shape)
        resvec[iter_] = presn
        if _norm(x - x_pr) <= _EPS * _norm(x):
            flag = 3
            break
        if resvec[iter_] <= resvec[iter_min]:
            x_min = x
            iter_min = iter_
            it = np.array([outer_it, restart_it], float)
        x_pr = x
        restart_it += 1
        iter_ += 1

    if flag == 2:
        resvec = np.array([_norm(b)])
        relres = 1.0
    else:
        resvec = resvec[:iter_]
        relres = resvec[iter_ - 1] / prec_b_norm
    if relres <= tol and flag == 1:
        flag = 0

    if nargout < 2:
        r0, r1 = (int(it[0]), int(it[1]))
        if restart != size_b:
            head = f"gmres ({restart}) "
            at = f"outer iteration {outer_it} (inner iteration {restart_it - 1}) "
            got = f"The iterated returned (number {r0}({r1})) "
            if flag == 0:
                out(f"gmres ({restart}) converged at outer iteration {r0} (inner iteration {r1}) ")
                out(f"to a solution with relative residual {fmt_d(relres)} \n")
            elif flag == 1:
                out(head + "stopped at " + at)
                out(f"without converging to the desired tolerance {fmt_d(tol)} ")
                out("because the maximum number of iterations was reached \n")
                out(got + f"has relative residual {fmt_d(relres)} \n")
            elif flag == 2:
                out(head + "stopped at " + at)
                out(f"without converging to the desired tolerance {fmt_d(tol)} ")
                out("because the preconditioner matrix is singular \n")
                out(got + f"has relative residual {fmt_d(relres)} \n")
            elif flag == 3:
                out(head + "stopped at " + at)
                out(f"without converging to the desired tolerance {fmt_d(tol)}")
                out("because it stagnates. \n")
                out(got + f"has relative residual {fmt_d(relres)} \n")
        else:
            if flag == 0:
                out(f"gmres converged at iteration {r1} ")
                out(f"to a solution with relative residual {fmt_d(relres)} \n")
            elif flag == 1:
                out(f"gmres stopped at iteration {restart_it - 1} ")
                out(f"without converging to the desired tolerance {fmt_d(tol)} ")
                out("because the maximum number of iterations was reached \n")
                out(f"The iterated returned (number {r1}) ")
                out(f"has relative residual {fmt_d(relres)} \n")
            elif flag == 2:
                out(f"gmres stopped at iteration {restart_it - 1} ")
                out(f"without converging to the desired tolerance {fmt_d(tol)} ")
                out("because the preconditioner matrix is singular \n")
                out(f"The iterated returned (number {r1}) ")
                out(f"has relative residual {fmt_d(relres)} \n")
            elif flag == 3:
                out(f"gmres stopped at iteration {restart_it - 1} ")
                out(f"without converging at the desired tolerance {fmt_d(tol)} ")
                out("because it stagnates\n")
                out(f"The iterated returned (number {r1}) ")
                out(f"has relative residual {fmt_d(relres)} \n")
    return x_min, flag, relres, it, resvec


def bicgstab(A, b, tol=None, maxit=None, M1=None, M2=None, x0=None, *, nargout=5, printf=None):
    """``[x, flag, relres, iter, resvec] = bicgstab (A, b, tol, maxit, M1, M2, x0)`` of Octave 8.4.  ``nargout < 2`` prints the
    convergence message (to ``printf``)."""
    out = printf or sys.stdout.write
    b = np.asarray(b, float).reshape(-1, 1) if np.ndim(b) <= 1 else np.asarray(b, float)
    Afcn, M1fcn, M2fcn = _handles(A, b, M1, M2, "bicgstab")
    tol = _default(tol, 1e-06)
    maxit = _default(maxit, min(b.shape[0], 20))
    x0 = np.asarray(_default(x0, np.zeros((b.shape[0], 1))), float).reshape(b.shape)

    norm_b = _norm(b)
    if norm_b == 0:
        if nargout < 2:
            out("The right hand side vector is all zero so bicgstab \n")
            out("returned an all zero solution without iterating.\n")
        return np.zeros((b.size, 1)), 0, 0.0, 0, np.array([0.0])

    d_maxit = int(2 * maxit)
    resvec = np.zeros(d_maxit)
    x = x_min = x_pr = x0.copy()
    iter_ = iter_min = 0
    flag = 1

    res = b - Afcn(x)
    rr = p = res
    rho_1 = _dot(rr, res)
    resvec[0] = _norm(res)
    real_tol = norm_b * tol

    p_hat = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", _rl.OctaveSingularWarning)
            p_hat = M1fcn(p)
            p_hat = M2fcn(p_hat)
    except _rl.OctaveSingularWarning:
        flag = 2

    v = omega = alpha = None
    while flag != 2 and iter_ < d_maxit and resvec[iter_] >= real_tol:
        v = Afcn(p_hat)
        prod_tmp = _dot(rr, v)
        if prod_tmp == 0:
            flag = 4
            break
        alpha = rho_1 / prod_tmp
        x = x + alpha * p_hat
        s = res - alpha * v
        iter_ += 1
        if iter_ >= resvec.size:
            resvec = np.concatenate([resvec, np.zeros(1)])               # Octave grows the vector on assignment
        resvec[iter_] = _norm(s)
        if resvec[iter_] <= real_tol:
            x_min = x
            iter_min = iter_
            break
        elif resvec[iter_] <= resvec[iter_min]:
            x_min = x
            iter_min = iter_
        s_hat = M1fcn(s)
        s_hat = M2fcn(s_hat)
        t = Afcn(s_hat)
        omega = _dot(t, s) / _dot(t, t)
        if omega == 0:
            flag = 4
            break
        x = x + omega * s_hat
        res = s - omega * t
        iter_ += 1
        if iter_ >= resvec.size:
            resvec = np.concatenate([resvec, np.zeros(1)])
        resvec[iter_] = _norm(res)
        if resvec[iter_] <= resvec[iter_min]:
            x_min = x
            iter_min = iter_
        if _norm(x - x_pr) <= _norm(x) * _EPS:
            flag = 3
            break
        x_pr = x
        rho_2 = rho_1
        rho_1 = _dot(rr, res)
        if rho_1 == 0:
            flag = 4
            break
        beta = (rho_1 / rho_2) * (alpha / omega)
        p = res + beta * (p - omega * v)
        p_hat = M1fcn(p)
        p_hat = M2fcn(p_hat)
    resvec = resvec[:iter_ + 1]

    relres = resvec[iter_min] / norm_b
    iter_ = iter_ / 2
    iter_min = iter_min / 2
    if flag == 1 and relres <= tol:
        flag = 0

    if nargout < 2:
        im, it_ = fmt_d(iter_min), fmt_d(iter_)
        if flag == 0:
            out(f"bicgstab converged at iteration {im} ")
            out("to a solution with relative residual %s\n" % fmt_e(relres))
        else:
            out(f"bicgstab stopped at iteration {it_} ")
            out("without converging to the desired tolerance %s\n" % fmt_e(tol))
            out({1: "because the maximum number of iterations was reached.\n",
                 2: "because the preconditioner matrix is singular.\n",
                 3: "because the method stagnated.\n",
                 4: "because the method can't continue.\n"}[flag])
            out(f"The iterate returned (number {im}) ")
            out("has relative residual %s\n" % fmt_e(relres))
    return x_min, flag, relres, iter_min, resvec
