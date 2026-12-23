# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``rcond``, ``inv`` and ``det`` of a small dense matrix the way Octave 8.4 computes them (reference LAPACK 3.12).

Dynare's ``kalman_filter.m`` takes ``rcond (F)``, ``log (det (F))`` and ``inv (F)`` of the forecast error variance.  Octave
classifies the matrix first (``MatrixType``): an upper or lower triangular matrix (so also a diagonal one) is handled with
the triangular routines, a matrix that is exactly symmetric with positive diagonal and ``a_ij^2 < a_ii a_jj`` by a Cholesky
factorisation (``dpotrf``/``dpocon``/``dpotri``), every other matrix by an LU factorisation (``dgetrf``/``dgecon``/``dgetri``);
a failed Cholesky falls back to the LU route.  The routines below are ports of the reference routines in their
operation order (recursive ``dgetrf2``/``dpotrf2``, unblocked ``dgetri``/``dtrti2``/``dlauu2``, the ``dlacn2`` condition
estimator with the fast path of ``dlatrs``, i.e. ``dtrsv``) without fused multiply-adds, so that the results are bit for bit
those of Octave (``tests/test_octave_la.py`` compares them with the system's reference ``liblapack`` when it is present).

Limits: matrices of order 64 or more (LAPACK switches to blocked algorithms there; used as if unblocked), and the careful
(scaling) branch of ``dlatrs`` taken only for a growth bound below ``safe minimum / eps``: there the condition estimate is
replaced by the exact ``1 / (||A||_1 ||A^-1||_1)``.  A lower triangular matrix that is not diagonal is treated as a full
one (a covariance matrix is symmetric, so it is not met).
"""
from __future__ import annotations

import math

import numpy as np

from . import _ckernel

KMAX = 32                                  # the compiled version works on arrays of this order

__all__ = ["KMAX", "classify", "rcond", "inv", "det", "inv_det_rcond"]

_SFMIN = 2.2250738585072014e-308           # dlamch('S')
_EPS = 1.1102230246251565e-16              # dlamch('P') / 2 = dlamch('E') (rounding mode)
_SMLNUM_TRS = _SFMIN / (2 * _EPS)          # dlatrs: dlamch('Safe minimum') / dlamch('Precision')


# ---------------------------------------------------------------------------------------------
# reference BLAS pieces (column-major semantics through [i, j] indexing; every update is a separate multiply and add)

def _idamax(x):
    best, k = -1.0, 0
    for i in range(len(x)):
        v = abs(x[i])
        if v > best:
            best, k = v, i
    return k


def _asum(x):
    s = 0.0
    for v in x:
        s += abs(v)
    return s


def _trsv(A, x, upper, trans, unit):
    """reference dtrsv (A is n x n)."""
    n = len(x)
    if not trans:
        if upper:
            for j in range(n - 1, -1, -1):
                if x[j] != 0:
                    if not unit:
                        x[j] = x[j] / A[j, j]
                    t = x[j]
                    for i in range(j - 1, -1, -1):
                        x[i] = x[i] - t * A[i, j]
        else:
            for j in range(n):
                if x[j] != 0:
                    if not unit:
                        x[j] = x[j] / A[j, j]
                    t = x[j]
                    for i in range(j + 1, n):
                        x[i] = x[i] - t * A[i, j]
    else:
        if upper:
            for j in range(n):
                t = x[j]
                for i in range(j):
                    t = t - A[i, j] * x[i]
                if not unit:
                    t = t / A[j, j]
                x[j] = t
        else:
            for j in range(n - 1, -1, -1):
                t = x[j]
                for i in range(n - 1, j, -1):
                    t = t - A[i, j] * x[i]
                if not unit:
                    t = t / A[j, j]
                x[j] = t


def _latrs_fast(A, x, upper, trans, unit, cnorm):
    """dlatrs when its growth bound allows the plain dtrsv solve (scale = 1).  Returns False when it does not.
    ``cnorm`` is a list holding the column norms of the off-diagonal part after the first call (``normin = 'Y'``)."""
    n = len(x)
    if n == 0:
        return True
    if not cnorm:
        for j in range(n):
            cnorm.append(_asum(A[:j, j]) if upper else _asum(A[j + 1:, j]))
    tmax = cnorm[_idamax(cnorm)]
    if tmax > 1.0 / _SMLNUM_TRS:
        return False
    xbnd = abs(x[_idamax(x)])
    smlnum = _SMLNUM_TRS
    if not trans:
        order = range(n - 1, -1, -1) if upper else range(n)
        if not unit:
            grow = 1.0 / max(xbnd, smlnum)
            xbnd = grow
            ok = True
            for j in order:
                if grow <= smlnum:
                    ok = False
                    break
                tjj = abs(A[j, j])
                xbnd = min(xbnd, min(1.0, tjj) * grow)
                if tjj + cnorm[j] >= smlnum:
                    grow = grow * (tjj / (tjj + cnorm[j]))
                else:
                    grow = 0.0
            if ok:
                grow = xbnd
        else:
            grow = min(1.0, 1.0 / max(xbnd, smlnum))
            ok = True
            for j in order:
                if grow <= smlnum:
                    ok = False
                    break
                grow = grow * (1.0 / (1.0 + cnorm[j]))
    else:
        order = range(n) if upper else range(n - 1, -1, -1)
        if not unit:
            grow = 1.0 / max(xbnd, smlnum)
            xbnd = grow
            ok = True
            for j in order:
                if grow <= smlnum:
                    ok = False
                    break
                xj = 1.0 + cnorm[j]
                grow = min(grow, xbnd / xj)
                tjj = abs(A[j, j])
                if xj > tjj:
                    xbnd = xbnd * (tjj / xj)
            if ok:
                grow = min(grow, xbnd)
        else:
            grow = min(1.0, 1.0 / max(xbnd, smlnum))
            ok = True
            for j in order:
                if grow <= smlnum:
                    ok = False
                    break
                grow = grow / (1.0 + cnorm[j])
    if not (ok and grow > smlnum):
        return False
    _trsv(A, x, upper, trans, unit)
    return True


def _lacn2(n, apply_a, apply_at):
    """dlacn2 driven by two callbacks (each overwrites its argument list with A x, A' x); returns the 1-norm estimate.
    Returns None when a callback reports that the careful dlatrs branch would be needed."""
    x = [1.0 / n] * n
    if apply_a(x) is False:
        return None
    if n == 1:
        return abs(x[0])
    est = _asum(x)
    isgn = [1 if v >= 0 else -1 for v in x]
    x = [float(s) for s in isgn]
    if apply_at(x) is False:
        return None
    j = _idamax(x)
    it = 2
    while True:
        x = [0.0] * n
        x[j] = 1.0
        if apply_a(x) is False:
            return None
        v = list(x)
        estold = est
        est = _asum(v)
        same = all((1 if x[i] >= 0 else -1) == isgn[i] for i in range(n))
        if same or est <= estold:
            break
        for i in range(n):
            isgn[i] = 1 if x[i] >= 0 else -1
            x[i] = float(isgn[i])
        if apply_at(x) is False:
            return None
        jlast = j
        j = _idamax(x)
        if (x[jlast] != abs(x[j])) and it < 5:
            it += 1
            continue
        break
    alt = 1.0
    for i in range(n):
        x[i] = alt * (1.0 + i / (n - 1))
        alt = -alt
    if apply_a(x) is False:
        return None
    temp = 2.0 * (_asum(x) / (3 * n))
    if temp > est:
        est = temp
    return est


# ---------------------------------------------------------------------------------------------
# LU route

def _getrf2(A):
    """dgetrf2 on the 2-D view A (in place).  Returns (ipiv 0-based, info)."""
    m, n = A.shape
    if m == 1:
        return [0], (1 if A[0, 0] == 0 else 0)
    if n == 1:
        i = _idamax(A[:, 0])
        info = 0
        if A[i, 0] != 0:
            if i != 0:
                A[0, 0], A[i, 0] = A[i, 0], A[0, 0]
            if abs(A[0, 0]) >= _SFMIN:
                r = 1.0 / A[0, 0]
                A[1:, 0] = A[1:, 0] * r
            else:
                A[1:, 0] = A[1:, 0] / A[0, 0]
        else:
            info = 1
        return [i], info
    n1 = min(m, n) // 2
    n2 = n - n1
    ip1, info = _getrf2(A[:, :n1])
    for k in range(n1):
        p = ip1[k]
        if p != k:
            t = A[k, n1:].copy(); A[k, n1:] = A[p, n1:]; A[p, n1:] = t
    for j in range(n2):                                      # dtrsm L,L,N,U
        for k in range(n1):
            b = A[k, n1 + j]
            if b != 0:
                for i in range(k + 1, n1):
                    A[i, n1 + j] = A[i, n1 + j] - b * A[i, k]
    for j in range(n2):                                      # dgemm: A22 = A22 - A21 A12
        for l in range(n1):
            t = -A[l, n1 + j]
            A[n1:, n1 + j] = A[n1:, n1 + j] + t * A[n1:, l]
    ip2, i2 = _getrf2(A[n1:, n1:])
    if info == 0 and i2 > 0:
        info = i2 + n1
    ipiv = ip1 + [p + n1 for p in ip2]
    for k in range(n1, min(m, n)):
        p = ipiv[k]
        if p != k:
            t = A[k, :n1].copy(); A[k, :n1] = A[p, :n1]; A[p, :n1] = t
    return ipiv, info


def _norm1(A):
    r = 0.0
    for j in range(A.shape[1]):
        s = 0.0
        for i in range(A.shape[0]):
            s += abs(A[i, j])
        if s != s:
            return s
        if s > r:
            r = s
    return r


def _gecon(LU, anorm):
    """dgecon('1'): reciprocal condition estimate of the matrix whose LU factors are LU; None = needs the careful branch."""
    n = LU.shape[0]
    if anorm == 0:
        return 0.0
    cl, cu = [], []

    def mul(x):                                     # inv(U) inv(L) x
        if _latrs_fast(LU, x, False, False, True, cl) is False:
            return False
        return _latrs_fast(LU, x, True, False, False, cu)

    def mult(x):                                    # inv(L') inv(U') x
        if _latrs_fast(LU, x, True, True, False, cu) is False:
            return False
        return _latrs_fast(LU, x, False, True, True, cl)

    # dgecon asks dlacn2 for A^-1 x (kase 1) and A^-T x (kase 2)
    est = _lacn2(n, mul, mult)
    if est is None:
        return None
    return 0.0 if est == 0 else (1.0 / est) / anorm


def _getri(A, ipiv):
    """dgetri (unblocked) on the LU factors in A (in place); returns info."""
    n = A.shape[0]
    for i in range(n):
        if A[i, i] == 0:
            return i + 1
    _trti2_upper(A)
    work = np.zeros(n)
    for j in range(n - 1, -1, -1):
        for i in range(j + 1, n):
            work[i] = A[i, j]
            A[i, j] = 0.0
        if j < n - 1:
            for l in range(j + 1, n):                      # dgemv N: y = y - A(:, j+1:) work(j+1:)
                t = -work[l]
                A[:, j] = A[:, j] + t * A[:, l]
    for j in range(n - 2, -1, -1):
        p = ipiv[j]
        if p != j:
            t = A[:, j].copy(); A[:, j] = A[:, p]; A[:, p] = t
    return 0


def _trti2_upper(A):
    """dtrti2('U', 'N') in place."""
    n = A.shape[0]
    for j in range(n):
        A[j, j] = 1.0 / A[j, j]
        ajj = -A[j, j]
        if j > 0:                                           # dtrmv U,N,N on A(:j, :j) x = A(:j, j)
            for c in range(j):
                if A[c, j] != 0:
                    t = A[c, j]
                    for i in range(c):
                        A[i, j] = A[i, j] + t * A[i, c]
                    A[c, j] = A[c, j] * A[c, c]
            for i in range(j):
                A[i, j] = A[i, j] * ajj


# ---------------------------------------------------------------------------------------------
# Cholesky route

def _potrf2(A):
    """dpotrf2 'U' on the view A (in place); info 0 or the failing order."""
    n = A.shape[0]
    if n == 1:
        a = A[0, 0]
        if a <= 0 or a != a:
            return 1
        A[0, 0] = math.sqrt(a)
        return 0
    n1 = n // 2
    n2 = n - n1
    i1 = _potrf2(A[:n1, :n1])
    if i1 != 0:
        return i1
    for j in range(n2):                                   # dtrsm L,U,T,N: A12 = inv(U11') A12
        for i in range(n1):
            t = A[i, n1 + j]
            for k in range(i):
                t = t - A[k, i] * A[k, n1 + j]
            A[i, n1 + j] = t / A[i, i]
    for j in range(n2):                                   # dsyrk U,T: A22 = A22 - A12' A12 (upper part)
        for i in range(j + 1):
            t = 0.0
            for l in range(n1):
                t = t + A[l, n1 + i] * A[l, n1 + j]
            A[n1 + i, n1 + j] = -t + A[n1 + i, n1 + j]
    i2 = _potrf2(A[n1:, n1:])
    return i2 + n1 if i2 else 0


def _potrf2_lower(A):
    """dpotrf2 'L' on the view A (in place)."""
    n = A.shape[0]
    if n == 1:
        a = A[0, 0]
        if a <= 0 or a != a:
            return 1
        A[0, 0] = math.sqrt(a)
        return 0
    n1 = n // 2
    n2 = n - n1
    i1 = _potrf2_lower(A[:n1, :n1])
    if i1 != 0:
        return i1
    for k in range(n1):                                   # dtrsm R,L,T,N: A21 = A21 inv(L11')
        t = 1.0 / A[k, k]
        A[n1:, k] = t * A[n1:, k]
        for j in range(k + 1, n1):
            if A[j, k] != 0:
                A[n1:, j] = A[n1:, j] - A[j, k] * A[n1:, k]
    for j in range(n2):                                   # dsyrk L,N: A22 = A22 - A21 A21' (lower part)
        for l in range(n1):
            if A[n1 + j, l] != 0:
                t = -A[n1 + j, l]
                A[n1 + j:, n1 + j] = A[n1 + j:, n1 + j] + t * A[n1 + j:, l]
    i2 = _potrf2_lower(A[n1:, n1:])
    return i2 + n1 if i2 else 0


def _pocon(U, anorm, upper=True):
    n = U.shape[0]
    if anorm == 0:
        return 0.0
    c = []

    def op(x):
        if upper:
            if _latrs_fast(U, x, True, True, False, c) is False:
                return False
            return _latrs_fast(U, x, True, False, False, c)
        if _latrs_fast(U, x, False, False, False, c) is False:
            return False
        return _latrs_fast(U, x, False, True, False, c)

    est = _lacn2(n, op, op)
    if est is None:
        return None
    return 0.0 if est == 0 else (1.0 / est) / anorm


def _potri(U):
    """dpotri 'U' in place (inverse of U'U in the upper triangle)."""
    n = U.shape[0]
    _trti2_upper(U)
    for i in range(n):                                    # dlauu2 'U'
        aii = U[i, i]
        if i < n - 1:
            s = 0.0
            for l in range(i, n):
                s = s + U[i, l] * U[i, l]
            U[i, i] = s
            if i > 0:                                     # dgemv N: y = aii * y + A(:i, i+1:) x
                U[:i, i] = U[:i, i] * aii
                for l in range(i + 1, n):
                    t = U[i, l]
                    U[:i, i] = U[:i, i] + t * U[:i, l]
        else:
            U[:i + 1, i] = U[:i + 1, i] * aii


# ---------------------------------------------------------------------------------------------
# Octave's classification and the three functions

def classify(F):
    """'upper' (triangular or diagonal; 1 x 1 non-zero included), 'hermitian' or 'full' (``matrix_real_probe``)."""
    n = F.shape[0]
    d = [F[j, j] for j in range(n)]
    upper = lower = herm = True
    for j in range(n):
        upper = upper and d[j] != 0
        lower = lower and d[j] != 0
        herm = herm and d[j] > 0
    for j in range(n):
        if not (upper or lower or herm):
            break
        for i in range(j):
            aij, aji = F[i, j], F[j, i]
            lower = lower and aij == 0
            upper = upper and aji == 0
            herm = herm and (aij == aji and aij * aij < d[i] * d[j])
    if upper:
        return "upper"
    if lower and n > 1 and not upper:
        return "lower"
    if herm:
        return "hermitian"
    return "full"


def _rcond_exact(F, iF):
    return 1.0 / (_norm1(F) * _norm1(iF))


def _lu_all(F, anorm, want_inv):
    """LU route: (rcond, det, inv)."""
    n = F.shape[0]
    LU = F.copy()
    ipiv, info = _getrf2(LU)
    if info != 0:
        return 0.0, 0.0, None
    det = 1.0
    for i in range(n):
        c = LU[i, i]
        det = det * (-c if ipiv[i] != i else c)
    rc = _gecon(LU, anorm)
    iF = None
    if rc is None or want_inv:
        iF = LU.copy()
        _getri(iF, ipiv)
        if rc is None:
            rc = _rcond_exact(F, iF)
    return rc, det, iF


def inv_det_rcond(F, want_inv=True, shared_type=False):
    """(rcond, det, inv) of the square matrix F as Octave's ``rcond``, ``det`` and ``inv`` give them (inv is None when Octave
    returns an Inf matrix, i.e. for a singular F; det is then 0).  F must be finite.  The three functions classify the matrix
    and factorise it independently (rcond and det with the lower Cholesky factor, inv with the upper one), as Octave does for
    three temporaries.  ``shared_type=True`` is the case of ``rcond (F)``, ``det (F)``, ``inv (F)`` of one variable F: Octave
    keeps the matrix type found (and downgraded) by ``rcond`` with the variable, so when the lower Cholesky factorisation of
    ``rcond`` fails the later ``inv`` goes to the LU route without trying the upper one.

    Computed by the compiled kernel (``_ckernels/octave_la.c``, the same bits) when it is loaded and the order is at most ``KMAX``."""
    F = np.array(F, dtype=float)
    if 0 < F.shape[0] <= KMAX and F.ndim == 2 and F.shape[0] == F.shape[1]:
        res = _ckernel.ola_inv_det_rcond(F if F.flags.c_contiguous else np.ascontiguousarray(F), want_inv, shared_type)
        if res is not None:
            return res
    return _inv_det_rcond_py(F, want_inv, shared_type)


def _inv_det_rcond_py(F, want_inv=True, shared_type=False):
    """:func:`inv_det_rcond` in Python: the definition of the compiled version, and its fallback."""
    F = np.array(F, dtype=float, order="F")
    n = F.shape[0]
    typ = classify(F)
    if typ == "lower":
        typ = "full"
    anorm = _norm1(F)
    if typ == "upper":                                   # triangular (diagonal in practice): dtrcon, dtrtri, product of the diagonal
        det = 1.0
        for i in range(n):
            det = det * F[i, i]
        U = np.triu(F)
        iU = U.copy()
        _trti2_upper(iU)
        c = []

        def mul(x):
            return _latrs_fast(U, x, True, False, False, c)

        def mult(x):
            return _latrs_fast(U, x, True, True, False, c)
        est = _lacn2(n, mul, mult)
        rc = _rcond_exact(U, iU) if est is None else (0.0 if est == 0 else (1.0 / anorm) / est)
        return rc, det, (np.triu(iU) if want_inv else None)
    rc = det = iF = None
    lu = None                                            # (rcond, det, inv) of the LU route, computed once if needed
    if typ == "hermitian":
        Lw = np.tril(F)
        if _potrf2_lower(Lw) == 0:
            det = 1.0
            for i in range(n):
                det = det * Lw[i, i]
            det = det * det
            rc = _pocon(Lw, anorm, upper=False)
            if rc is None:                               # careful dlatrs branch: exact condition number
                U = np.triu(F)
                rc = 0.0
                if _potrf2(U) == 0:
                    X = U.copy(); _potri(X); X = np.triu(X); rc = _rcond_exact(F, X + np.triu(X, 1).T)
        if want_inv and not (shared_type and rc is None):
            U = np.triu(F)
            if _potrf2(U) == 0:
                iF = U.copy()
                _potri(iF)
                iF = np.triu(iF)
                iF = iF + np.triu(iF, 1).T
    if rc is None:
        lu = _lu_all(F, anorm, want_inv)
        rc, det = lu[0], lu[1]
    if want_inv and iF is None:
        if lu is None:
            lu = _lu_all(F, anorm, True)
        iF = lu[2]
    if want_inv and (rc == 0.0 or (typ == "hermitian" and iF is not None and False)):
        iF = None
    return rc, det, iF


def rcond(F):
    return inv_det_rcond(F, False)[0]


def det(F):
    return inv_det_rcond(F, False)[1]


def inv(F):
    return inv_det_rcond(F, True)[2]
