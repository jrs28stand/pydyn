# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of the optim package 1.6.2 (Octave Forge) fmincon.m and what it calls for the problems Dynare poses (bound constraints
# only): the front end (fmincon.m, private/__process_constraints__.m, __constraints_interface__.m, __jacobian_constants__.m),
# the finite-difference Jacobian private/__dfdp__.m, the backends private/__octave_sqp_wrapper__.m and
# private/__lm_feasible__.m, cpiv_bard.m and gjp.m (Copyright (C) 2009-2018 Olaf Till and others, GPL-3.0-or-later), and of
# Octave 8.4's sqp.m / qp.m (Copyright (C) 2005-2023 The Octave Project Developers, GPL-3.0-or-later) with the active-set QP
# solver __qp__ of libinterp/corefcn/__qp__.cc (same copyright and licence), written out in numpy from the published
# algorithm.  Modified in 2026 for Python: only bound constraints are supported (linear and nonlinear constraint arguments of
# the original are refused), Dynare's call is the one that matters; products and sums are formed in the order of the reference
# BLAS that Octave 8.4 links here (pydyn.refblas) so that iterates follow Octave's.
"""Dynare's ``mode_compute = 1`` / ``osr(opt_algo = 1)``: the optim package's ``fmincon`` as Octave runs it.

Under Octave Dynare calls ``fmincon (func, x0, [], [], [], [], lb, ub, [], optim_options)`` with
``optimset ('display', 'iter', 'MaxFunEvals', 100000, 'TolFun', 1e-8, 'TolX', 1e-6, 'Algorithm', 'active-set')``, i.e. the
``octave_sqp`` backend (Octave's ``sqp``, forward-free central differences from ``__dfdp__``).  With ``analytic_derivation``
Dynare *replaces* the options by ``optimset ('GradObj', 'on', 'TolX', 1e-7)``, so ``fmincon`` falls back to its default
algorithm ``lm_feasible`` (a Levenberg-Marquardt/BFGS method with Bard's pivoting for active constraints, ``TolFun`` 1e-6,
at most 20 iterations) and the user's analytic gradient.  Both are ported here.

MATLAB's own ``fmincon`` is closed source and takes other steps; scipy's SLSQP is a different SQP implementation.  Neither
is used.
"""
from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np

from . import _ckernel
from . import refblas as _rb
from .lapack_ref import _dlarfg

__all__ = ["fmincon", "sqp", "qp", "dynare_fmincon_options", "FminconError"]

_EPS = np.finfo(float).eps
_NA = np.nan                                        # Octave's NA marks "default" in the vector options
#: development aid: a list that the backends append their iterates to (``("iter", it, p, vf, df)``, ``("eval", p, f)``)
_DEBUG_LOG = None


class FminconError(RuntimeError):
    """An error ``fmincon`` / ``sqp`` raises in Octave (same message)."""


# ----------------------------------------------------------------------------------------------------------------- helpers
def _seqsum(x):
    return _rb.seqsum(x)


def _dot(a, b):
    """``a' * b`` of two vectors (reference ddot)."""
    return _rb.ddot(a, b)


def _mv(A, x):
    """``A * x``."""
    A = np.asarray(A, float)
    if A.shape[1] == 0:
        return np.zeros(A.shape[0])
    return _rb.gemv_n(A, x)


def _mtv(A, x):
    """``A' * x``."""
    A = np.asarray(A, float)
    if A.shape[0] == 0:
        return np.zeros(A.shape[1])
    return _rb.gemv_t(A, x)


def _mm(A, B):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if A.shape[1] == 0:
        return np.zeros((A.shape[0], B.shape[1]))
    return _rb.gemm(A, B)


def _norm2(x):
    x = np.asarray(x, float).ravel()
    return _rb.norm2(x) if x.size else 0.0


def _norm1(x):
    x = np.asarray(x, float).ravel()
    return _seqsum(np.abs(x)) if x.size else 0.0


def _norminf(x):
    x = np.asarray(x, float).ravel()
    return float(np.max(np.abs(x))) if x.size else 0.0


def _eig_sym_or_general(M):
    """``[V, L] = eig (M)`` as Octave: LAPACK ``dsyev`` for an exactly symmetric matrix (reference LAPACK port), else
    ``dgeev`` (numpy's LAPACK).  Returns the real parts ``(L, V)``."""
    M = np.asarray(M, float)
    if np.array_equal(M, M.T):
        w, V = _lapack_eigh(M)
        return np.asarray(w), np.asarray(V)
    w, V = np.linalg.eig(M)
    return np.real(w), np.real(V)


def _lapack_eigh(M):
    from .lapack_ref import eigh_dsyev
    return eigh_dsyev(M)


# ------------------------------------------------------------------------------------------------------ __dfdp__ (Jacobian)
class _Dfdp:
    """``private/__dfdp__.m`` for a scalar function (one row of the Jacobian; ``vector=True``: a function with several values,
    the matrix), without the parallel branches (the options ``parallel_local`` / ``parallel_net`` are not exposed by Dynare)."""

    def __init__(self, diffp, typical_x, onesided, lbound, ubound, batch=None, vector=False):
        self.vector = vector
        self.batch = batch                # ``batch(points) -> values``: all the evaluations of one gradient at once, in order
        self.diffp = np.where(np.isnan(diffp), 0.001, diffp)
        self.typical_x = np.where(np.isnan(typical_x), 0.0001, np.abs(typical_x))
        self.onesided = np.asarray(onesided, bool)
        self.lbound = np.asarray(lbound, float)
        self.ubound = np.asarray(ubound, float)

    def __call__(self, func, p, fixed, f=None):
        p = np.asarray(p, float).ravel()
        n = p.size
        diffp, TypicalX, lbound, ubound = self.diffp, self.typical_x, self.lbound, self.ubound
        diff_onesided = self.onesided
        prt = np.zeros(n)
        del_ = diffp * np.maximum(np.abs(p), TypicalX)
        tpidx = p < 0
        del_[tpidx] = -del_[tpidx]
        del_[diff_onesided] = -del_[diff_onesided]
        absdel = np.abs(del_)
        idxd = ~(diff_onesided | fixed)
        p1 = np.zeros(n)
        p2 = np.zeros(n)
        idxvs = np.zeros(n, bool)
        idx1g2w = np.zeros(n, bool)
        idx1le2w = np.zeros(n, bool)
        idxvl = p <= lbound
        idxvg = p >= ubound
        p1[idxvl] = np.minimum(p[idxvl] + absdel[idxvl], ubound[idxvl])
        idxd[idxvl] = False
        p1[idxvg] = np.maximum(p[idxvg] - absdel[idxvg], lbound[idxvg])
        idxd[idxvg] = False
        idxs = ~(fixed | idxd)
        idxnv = ~(idxvl | idxvg)
        idxnvs = idxs & idxnv
        idxnvd = idxd & idxnv
        p1[idxnvs] = p[idxnvs] + del_[idxnvs]
        idxvs[idxnvs] = (p1[idxnvs] < lbound[idxnvs]) | (p1[idxnvs] > ubound[idxnvs])
        del1 = p[idxvs] - lbound[idxvs]
        del2 = ubound[idxvs] - p[idxvs]
        idx1g2 = del1 > del2
        idx1g2w[idxvs] = idx1g2
        idx1le2w[idxvs] = ~idx1g2
        p1[idx1g2w] = np.maximum(p[idx1g2w] - absdel[idx1g2w], lbound[idx1g2w])
        p1[idx1le2w] = np.minimum(p[idx1le2w] + absdel[idx1le2w], ubound[idx1le2w])
        p1[idxnvd] = np.minimum(p[idxnvd] + absdel[idxnvd], ubound[idxnvd])
        p2[idxnvd] = np.maximum(p[idxnvd] - absdel[idxnvd], lbound[idxnvd])
        del_[idxs] = p1[idxs] - p[idxs]
        del_[idxd] = p1[idxd] - p2[idxd]
        # the points of the whole gradient first (in the order the serial loop evaluates them), then their values: the values may
        # be obtained in any way (one by one, or all at once by worker processes), the arithmetic below is the same
        points = [] if f is not None else [p.copy()]
        for j in range(n):
            if not fixed[j]:
                ps = p.copy()
                ps[j] = p1[j]
                points.append(ps)
                if not idxs[j]:
                    ps = p.copy()
                    ps[j] = p2[j]
                    points.append(ps)
        if self.batch is not None:
            vals = [float(v) for v in self.batch(points)]
        elif self.vector:
            vals = [np.asarray(func(q), float).ravel() for q in points]
        else:
            vals = [float(np.asarray(func(q)).ravel()[0]) for q in points]
        k = 0
        if f is None:
            f = vals[0]
            k = 1
        if self.vector:
            prt = np.zeros((np.size(f), n))
        for j in range(n):
            if not fixed[j]:
                if idxs[j]:
                    tp1 = vals[k]
                    k += 1
                    prt[..., j] = (tp1 - f) / del_[j]
                else:
                    tp1 = vals[k]
                    tp2 = vals[k + 1]
                    k += 2
                    prt[..., j] = (tp1 - tp2) / del_[j]
        return prt


# ------------------------------------------------------------------------------------------------------------- qp (__qp__)
def _dlarf_right(v, tau, C):
    """Reference ``dlarf('R')``: ``C := C - tau * (C v) v'`` (``dgemv('N')`` then ``dger``), in place."""
    if tau == 0.0 or C.shape[0] == 0:
        return
    w = np.zeros(C.shape[0])
    for j in range(C.shape[1]):
        w = w + v[j] * C[:, j]
    for j in range(C.shape[1]):
        temp = -tau * v[j]
        C[:, j] = C[:, j] + w * temp


def _dlarf_left(v, tau, C):
    """Reference ``dlarf('L')``: ``C := C - tau * v (v' C)`` (``dgemv('T')`` then ``dger``), in place."""
    if tau == 0.0 or C.shape[1] == 0:
        return
    w = np.array([_seqsum(C[:, j] * v) for j in range(C.shape[1])])
    for j in range(C.shape[1]):
        temp = -tau * w[j]
        C[:, j] = C[:, j] + v * temp


def _dorgl2(a, m, n, k, tau):
    """Reference ``dorgl2``: the ``m`` x ``n`` matrix with orthonormal rows from ``k`` reflectors stored in the rows of ``a``."""
    if k < m:
        for j in range(n):
            for l in range(k, m):
                a[l, j] = 0.0
            if k <= j < m:
                a[j, j] = 1.0
    for i in range(k - 1, -1, -1):
        if i < n - 1:
            if i < m - 1:
                a[i, i] = 1.0
                _dlarf_right(a[i, i:].copy(), tau[i], a[i + 1:m, i:n])
            a[i, i + 1:n] = -tau[i] * a[i, i + 1:n]
        a[i, i] = 1.0 - tau[i]
        a[i, :i] = 0.0


def _null_rows_ref(A):
    """Rows ``m+1 .. n`` of ``VT`` of reference ``dgesvd('A', 'A')`` (what Octave's ``svd`` returns) for a full-row-rank
    ``m`` x ``n`` matrix with ``m < n``: they come from the Householder reflectors alone (``dgelqf`` + ``dorglq`` when
    ``n >= int (1.6 m)``, path 9t; ``dgebrd`` + ``dorgbr('P')``, path 10t, otherwise), not from the singular value
    iteration, so they can be reproduced bit for bit."""
    m, n = A.shape
    rows = _ckernel.rl_null_rows(A)                         # the steps below in C, bit for bit
    if rows is not None:
        return rows
    mnthr = int(1.6 * m)
    a = np.array(A, float)
    if n >= mnthr:
        tau = np.zeros(m)
        for i in range(m):                                  # dgelq2
            row = a[i, i + 1:n].copy()
            beta, tau[i] = _dlarfg(a[i, i], row)
            a[i, i + 1:n] = row
            a[i, i] = beta
            if i < m - 1:
                aii = a[i, i]
                a[i, i] = 1.0
                _dlarf_right(a[i, i:].copy(), tau[i], a[i + 1:m, i:n])
                a[i, i] = aii
        vt = np.zeros((n, n))
        vt[:m, :] = np.triu(a)
        _dorgl2(vt, n, n, m, tau)
        return vt[m:, :]
    taup = np.zeros(m)
    tauq = np.zeros(m)
    for i in range(m):                                      # dgebd2, m < n (lower bidiagonal)
        row = a[i, i + 1:n].copy()
        beta, taup[i] = _dlarfg(a[i, i], row)
        a[i, i + 1:n] = row
        d_i = beta
        a[i, i] = d_i
        if i < m - 1:
            a[i, i] = 1.0
            _dlarf_right(a[i, i:].copy(), taup[i], a[i + 1:m, i:n])
        a[i, i] = d_i
        if i < m - 1:
            col = a[i + 2:m, i].copy()
            beta, tauq[i] = _dlarfg(a[i + 1, i], col)
            a[i + 2:m, i] = col
            e_i = beta
            a[i + 1, i] = 1.0
            v = a[i + 1:m, i].copy()
            _dlarf_left(v, tauq[i], a[i + 1:m, i + 1:n])
            a[i + 1, i] = e_i
        else:
            tauq[i] = 0.0
    vt = np.zeros((n, n))
    vt[:m, :] = np.triu(a)
    _dorgl2(vt, n, n, m, taup)                               # dorgbr('P') with k = m < n is dorglq
    return vt[m:, :]


def _null(A):
    """``null`` of ``__qp__.cc``: orthonormal basis of the null space from the SVD (columns of V after the rank), entries
    smaller than eps set to zero.  Returns ``(Z, rank)``.  The singular values (for the rank) come from numpy; the null
    space basis from the reference-LAPACK Householder reflectors when the rows are independent (see
    :func:`_null_rows_ref`), else from numpy's SVD."""
    A = np.asarray(A, float)
    nr, nc = A.shape
    if A.size == 0:
        return np.zeros((nc, 0)), 0
    _, s, Vt = np.linalg.svd(A, full_matrices=True)
    tol = max(nr, nc) * s[0] * _EPS
    rank = int(np.sum(s > tol))
    if rank < nc:
        if nr < nc and rank == nr:
            Z = _null_rows_ref(A).T.copy()
        else:
            Z = Vt.T[:, rank:nc].copy()
    else:
        Z = np.zeros((nc, 0))
    Z[np.abs(Z) < _EPS] = 0.0
    return Z, rank


def _pinv(A, tol=0.0):
    """``Matrix::pseudo_inverse`` of liboctave (SVD, singular values below ``max (nr, nc) * sigma_1 * eps`` dropped)."""
    A = np.asarray(A, float)
    nr, nc = A.shape
    if A.size == 0:
        return np.zeros((nc, nr))
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if tol <= 0:
        tol = max(nr, nc) * s[0] * _EPS
        if tol == 0:
            tol = np.finfo(float).tiny
    r = len(s) - 1
    while r >= 0 and s[r] < tol:
        r -= 1
    if r < 0:
        return np.zeros((nc, nr))
    Ur = U[:, :r + 1]
    Vr = Vt.T[:, :r + 1]
    D = 1.0 / s[:r + 1]
    return _mm(Vr * D[None, :], Ur.T)


def _potrf2_upper(a):
    """Reference LAPACK 3.12 ``dpotrf2('U')`` (recursive; ``dpotrf`` calls it for matrices smaller than its block size 64) on
    the Fortran-ordered array ``a`` (upper triangle read and overwritten).  Returns ``info``."""
    n = a.shape[0]
    if n == 1:
        if a[0, 0] <= 0 or a[0, 0] != a[0, 0]:
            return 1
        a[0, 0] = math.sqrt(a[0, 0])
        return 0
    n1 = n // 2
    n2 = n - n1
    A11 = a[:n1, :n1]
    info = _potrf2_upper(A11)
    if info:
        return info
    # DTRSM ('L','U','T','N'): B := inv(A11') * B for B = A12
    B = a[:n1, n1:]
    for j in range(n2):
        for i in range(n1):
            temp = B[i, j]
            for k in range(i):
                temp = temp - A11[k, i] * B[k, j]
            temp = temp / A11[i, i]
            B[i, j] = temp
    # DSYRK ('U','T'): A22 := A22 - A12' * A12
    A22 = a[n1:, n1:]
    for j in range(n2):
        for i in range(j + 1):
            temp = 0.0
            for l in range(n1):
                temp += B[l, i] * B[l, j]
            A22[i, j] = -1.0 * temp + 1.0 * A22[i, j]
    info = _potrf2_upper(A22)
    if info:
        return info + n1
    return 0


def _chol_upper(A):
    """``[R, p] = chol (A)`` as Octave (reference ``dpotrf``; the upper triangle of ``A`` is read), ``p`` 0 if positive
    definite, else the order of the leading minor that is not."""
    A = np.array(A, float)
    r = _ckernel.rl_chol_upper(A)                           # dpotrf2 in C, bit for bit
    if r is not None:
        return r
    a = np.triu(A)
    info = _potrf2_upper(a)
    if info:
        return np.triu(a), info
    return np.triu(a), 0


def _chol2inv(R):
    """``chol2inv (R)``: inverse of ``R' * R`` by reference ``dpotri`` (``dtrti2`` then ``dlauu2``, upper), the lower triangle
    filled from the upper as liboctave does."""
    R = np.array(R, float)
    a = _ckernel.rl_chol2inv(R)                             # the loops below in C, bit for bit
    if a is not None:
        return a
    a = np.triu(R)
    n = a.shape[0]
    # DTRTI2 ('U', 'N')
    for j in range(n):
        a[j, j] = 1.0 / a[j, j]
        ajj = -a[j, j]
        # DTRMV ('U', 'N', non-unit) on x = a[:j, j] with the leading j x j block
        x = a[:j, j]
        for jj in range(j):
            if x[jj] != 0.0:
                temp = x[jj]
                for i in range(jj):
                    x[i] = x[i] + temp * a[i, jj]
                x[jj] = x[jj] * a[jj, jj]
        a[:j, j] = x * ajj
    # DLAUU2 ('U')
    for i in range(n):
        aii = a[i, i]
        if i < n - 1:
            t = 0.0
            for k in range(i, n):
                t += a[i, k] * a[i, k]
            a[i, i] = t
            # DGEMV ('N', i, n-i-1, 1, A(1:i, i+1:n), x = A(i, i+1:n), beta = aii, y = A(1:i, i))
            y = a[:i, i] * aii
            for jj in range(i + 1, n):
                temp = a[i, jj]
                y = y + temp * a[:i, jj]
            a[:i, i] = y
        else:
            a[:i + 1, i] = a[:i + 1, i] * aii
    for j in range(n):
        for i in range(j + 1, n):
            a[i, j] = a[j, i]
    return a


def _isdefinite(H):
    """Octave's ``isdefinite (H)`` (1 for positive definite, with the tolerance ``100 * eps * norm (H, 'fro')``)."""
    H = np.asarray(H, float)
    tol = 100 * _EPS * float(np.sqrt(_seqsum(H.ravel() ** 2)))
    A = H - tol * np.eye(H.shape[0])
    _, p = _chol_upper(A)
    if p == 0:
        return 1
    A = H + tol * np.eye(H.shape[0])
    _, p = _chol_upper(-A)
    if p == 0:
        return -1
    return 0


def _qp_main(x, H, q, Aeq, beq, Ain, bin_, maxit, rtol):
    """``qp`` of ``__qp__.cc``: active-set method, null-space step.  ``x`` is the (feasible) start.  Returns
    ``(x, lambda, info, iter)``."""
    x = np.array(x, float)
    n = x.size
    n_eq = beq.size
    n_in = bin_.size
    n_act = n_eq
    n_tot = n_eq + n_in
    Aact = np.array(Aeq, float).reshape(n_eq, n)
    bact = np.array(beq, float)
    Wact = []
    if n_in > 0:
        res = _mv(Ain, x) - bin_
        for i in range(n_in):
            res[i] /= (1.0 + abs(bin_[i]))
            if res[i] < rtol:
                n_act += 1
                Aact = np.vstack([Aact, Ain[i]])
                bact = np.append(bact, bin_[i])
                Wact.append(i)
    eigw, eigv = _eig_sym_or_general(H)
    minReal = float(np.min(eigw))
    indminR = int(np.argmax(eigw == minReal))
    Y = None
    lambda_tmp = np.zeros(n_in)
    p = np.zeros(n)
    it = 0
    info = 0
    done = False
    g = np.zeros(n)
    while not done:
        it += 1
        g = q + _mv(H, x)
        if n_act == 0:
            if minReal > 0.0:
                R, _ = _chol_upper(H)
                Hinv = _chol2inv(R)
                p = -_mv(Hinv, g)
                info = 0
            else:
                p = eigv[:, indminR].copy()
                if _dot(p, g) > _EPS:
                    p = -p
                info = 1
            lambda_tmp = np.zeros(n_in)
        else:
            Z, rank = _null(Aact)
            dimZ = n - rank
            Y = _pinv(Aact)
            Zt = Z.T
            rH = _mm(_mm(Zt, H), Z)
            pR = 0
            R = None
            if dimZ > 0:
                tR, pR = _chol_upper(rH)
                if pR == 0:
                    R = tR
            if pR == 0:
                info = 0
                if dimZ > 0:
                    rHinv = _chol2inv(R)
                    # __qp__.cc: "ColumnVector pz = -rHinv * Zt * g;", i.e. ((-rHinv) * Zt) * g: a matrix product first
                    pz = _mv(_mm(-rHinv, Zt), g)
                    p = _mv(Z, pz)
                else:
                    p = np.zeros(n)
            else:
                info = 1
                ew, ev = _eig_sym_or_general(rH)
                mRrH = float(np.min(ew))
                idx = int(np.argmax(ew == mRrH))
                p = _mv(Z, ev[:, idx])
                if _dot(p, g) > _EPS:
                    p = -p
        max_p = float(np.max(np.abs(p)))
        if max_p < rtol:
            if n_act - n_eq == 0:
                done = True
            else:
                Y = _pinv(Aact)
                Yt = Y.T[n_eq:n_act, :]
                lambda_tmp = _mv(Yt, g + _mv(H, p))
                min_lambda = float(np.min(lambda_tmp))
                if min_lambda >= 0:
                    done = True
                else:
                    which = int(np.argmax(lambda_tmp == min_lambda))
                    n_act -= 1
                    del Wact[which]
                    keep = [i for i in range(Aact.shape[0]) if i != n_eq + which]
                    Aact = Aact[keep]
                    bact = bact[keep]
        else:
            if n_act - n_eq == n_in:
                x = x + p
            else:
                alpha = 1.0
                is_block = -1
                for i in range(n_in):
                    if i not in Wact:
                        tmp_row = Ain[i]
                        tmp = _dot(tmp_row, p)
                        res = _dot(tmp_row, x)
                        if tmp < 0.0:
                            alpha_tmp = (bin_[i] - res) / tmp
                            if alpha_tmp < alpha:
                                alpha = alpha_tmp
                                is_block = i
                if is_block >= 0:
                    n_act += 1
                    Aact = np.vstack([Aact, Ain[is_block]])
                    bact = np.append(bact, bin_[is_block])
                    Wact.append(is_block)
                    x = x + alpha * p
                else:
                    x = x + p
        if it == maxit:
            done = True
            info = 3
    # multipliers of the last active set
    if n_act == 0 or Y is None:
        lambda_tmp = np.zeros(n_act)
    else:
        lambda_tmp = _mv(Y.T, g + _mv(H, p))
    lam = np.zeros(n_tot)
    lam[:n_eq] = lambda_tmp[:n_eq]
    for i in range(n_eq, n_tot):
        for j in range(n_act - n_eq):
            if Wact[j] == i - n_eq:
                lam[i] = lambda_tmp[n_eq + j]
                break
    return x, lam, info, it


_GLPK = None


def _libglpk():
    global _GLPK
    if _GLPK is None:
        import ctypes
        import ctypes.util
        try:
            lib = ctypes.CDLL(ctypes.util.find_library("glpk") or "libglpk.so.40")
            lib.glp_create_prob  # noqa: B018
            _GLPK = lib
        except (OSError, AttributeError):
            _GLPK = False
    return _GLPK


def glpk_lp(c, A, b, lb):
    """Octave 8.4's ``[xopt, fmin, errnum] = glpk (c, A, b, lb, [], repmat ("L", rows (A), 1))`` for a dense ``A`` (the call of ``qp.m``'s
    phase 1: minimise ``c'x`` s.t. ``A x >= b``, ``x >= lb`` (``-Inf``: free)), with the parameters ``glpk.m`` / ``__glpk__.cc`` use by
    default, through the system's ``libglpk``: ``msglev`` 1, the presolver on (so no scaling and no advanced basis), the primal simplex
    (``dual`` 1), steepest-edge pricing (34), Harris' ratio test (34), tolerances 1e-7 / 1e-7 / 1e-10, and the non-zeros of the dense
    matrix loaded row by row, as ``__glpk__`` loads them.  Returns ``None`` if the library is missing."""
    import ctypes
    lib = _libglpk()
    if not lib:
        return None
    c = np.asarray(c, float).ravel()
    A = np.asarray(A, float)
    b = np.asarray(b, float).ravel()
    m, n = A.shape
    P, I, D = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    lib.glp_create_prob.restype = P
    for f, a in (("glp_set_obj_dir", [P, I]), ("glp_add_cols", [P, I]), ("glp_add_rows", [P, I]),
                 ("glp_set_col_bnds", [P, I, I, D, D]), ("glp_set_obj_coef", [P, I, D]), ("glp_set_row_bnds", [P, I, I, D, D]),
                 ("glp_load_matrix", [P, I, P, P, P]), ("glp_init_smcp", [P]), ("glp_simplex", [P, P]),
                 ("glp_get_status", [P]), ("glp_get_obj_val", [P]), ("glp_get_col_prim", [P, I]), ("glp_delete_prob", [P])):
        getattr(lib, f).argtypes = a
    lib.glp_get_obj_val.restype = D
    lib.glp_get_col_prim.restype = D
    lp = lib.glp_create_prob()
    try:
        lib.glp_set_obj_dir(lp, 1)                                   # GLP_MIN
        lib.glp_add_cols(lp, n)
        for j in range(n):
            if np.isinf(lb[j]):
                lib.glp_set_col_bnds(lp, j + 1, 1, lb[j], np.inf)    # GLP_FR
            else:
                lib.glp_set_col_bnds(lp, j + 1, 2, lb[j], np.inf)    # GLP_LO
            lib.glp_set_obj_coef(lp, j + 1, c[j])
        lib.glp_add_rows(lp, m)
        for i in range(m):
            lib.glp_set_row_bnds(lp, i + 1, 2, b[i], b[i])           # GLP_LO ("L")
        ri, ci = np.nonzero(A)                                       # row-major: __glpk__'s loop over i, then j
        nz = ri.size
        ia = np.concatenate([[0], ri + 1]).astype(np.int32)
        ja = np.concatenate([[0], ci + 1]).astype(np.int32)
        ar = np.concatenate([[0.0], A[ri, ci]])
        lib.glp_load_matrix(lp, nz, ia.ctypes.data, ja.ctypes.data, ar.ctypes.data)
        buf = (ctypes.c_char * 512)()                                # glp_smcp (the fields up to ``presolve`` are set as __glpk__ does)
        lib.glp_init_smcp(ctypes.addressof(buf))
        ints = (ctypes.c_int * 128).from_buffer(buf)
        dbl = (ctypes.c_double * 64).from_buffer(buf)
        ints[0], ints[1], ints[2], ints[3] = 1, 1, 34, 34            # msg_lev, meth (GLP_PRIMAL), pricing, r_test
        dbl[2], dbl[3], dbl[4] = 1e-7, 1e-7, 1e-10                   # tol_bnd, tol_dj, tol_piv
        dbl[5], dbl[6] = -1.7976931348623157e308, 1.7976931348623157e308   # obj_ll, obj_ul
        ints[14], ints[15], ints[16], ints[17] = 2147483647, 2147483647, 200, 0   # it_lim, tm_lim, out_frq, out_dly
        ints[18] = 1                                                 # presolve
        err = lib.glp_simplex(lp, ctypes.addressof(buf))
        x = np.array([lib.glp_get_col_prim(lp, j + 1) for j in range(n)])
        fmin = lib.glp_get_obj_val(lp)
    finally:
        lib.glp_delete_prob(lp)
    return x, fmin, err


def _glpk_feasible_start(Ain, bin_, x0, rtol):
    """The phase-1 linear program of ``qp.m`` (n_eq = 0): ``[P, FMIN, status] = glpk (ctmp, [Ain, eye(n_in)], bin, lb, [], "L...")`` with
    ``ctmp = [0; 1]``, ``lb = [-Inf; 0]``, then ``qp.m``'s tests, through the system's ``libglpk`` with Octave's parameters
    (:func:`glpk_lp`: the same simplex, so the same vertex).  Returns the starting point, or ``None`` for ``info = 6`` (infeasible).
    Without the library: for box rows (every row ``+x_i >= lo_i`` or ``-x_i >= -hi_i``) the presolver's result (verified against
    Octave's ``glpk`` on 400 random LPs): both bounds, the point of [lo, hi] nearest the origin; one bound only, that bound; none, 0;
    other rows are refused (no substitute solver is used)."""
    n_in, n = Ain.shape
    r = glpk_lp(np.concatenate([np.zeros(n), np.ones(n_in)]), np.hstack([Ain, np.eye(n_in)]), bin_,
                np.concatenate([np.full(n, -np.inf), np.zeros(n_in)]))
    if r is not None:
        P, fmin, status = r
        if status != 0:
            return None
        tol = rtol * (1 + math.sqrt(_dot(bin_, bin_)))
        if np.all(np.abs(P[n + 1:]) < tol) and (P[n] < tol or P[n] == fmin):
            return P[:n]
        return None
    boxed = bool(np.all(np.sum(Ain != 0, axis=1) == 1) and np.all(np.abs(Ain[Ain != 0]) == 1))
    if not boxed:
        raise NotImplementedError("qp: an infeasible start with general inequality rows needs libglpk (phase 1 of qp.m), which is not available")
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    for i in range(n_in):
        j = int(np.flatnonzero(Ain[i])[0])
        if Ain[i, j] > 0:
            lo[j] = max(lo[j], bin_[i])
        else:
            hi[j] = min(hi[j], -bin_[i])
    if np.any(lo > hi):
        return None
    out = np.zeros(n)
    for j in range(n):
        if np.isfinite(lo[j]) and np.isfinite(hi[j]):
            out[j] = min(max(0.0, lo[j]), hi[j])
        elif np.isfinite(lo[j]):
            out[j] = lo[j]
        elif np.isfinite(hi[j]):
            out[j] = hi[j]
    return out


def qp(x0, H, q, A=None, b=None, Ain=None, bin_=None, maxit=200, tol=math.sqrt(_EPS)):
    """Octave's ``qp (x0, H, q, A, b, [], [], A_lb, A_in, A_ub)`` for the form ``sqp`` uses: equality ``A x = b`` and
    inequality ``Ain x >= bin`` (the upper limits infinite).  Returns ``(x, obj, info, lambda, iter)``."""
    H = np.asarray(H, float)
    n = H.shape[0]
    if not np.array_equal(H, H.T):
        H = (H + H.T) / 2
    x0 = np.asarray(x0, float).ravel().copy()
    q = np.zeros(n) if q is None or np.size(q) == 0 else np.asarray(q, float).ravel()
    A = np.zeros((0, n)) if A is None or np.size(A) == 0 else np.asarray(A, float)
    b = np.zeros(0) if b is None or np.size(b) == 0 else np.asarray(b, float).ravel()
    Ain = np.zeros((0, n)) if Ain is None or np.size(Ain) == 0 else np.asarray(Ain, float)
    bin_ = np.zeros(0) if bin_ is None or np.size(bin_) == 0 else np.asarray(bin_, float).ravel()
    n_eq = A.shape[0]
    n_in = bin_.size
    rtol = tol
    eq_infeasible = n_eq > 0 and bool(np.any(np.abs(_mv(A, x0) - b) > rtol * (1 + np.abs(b))))
    in_infeasible = n_in > 0 and bool(np.any(_mv(Ain, x0) - bin_ < -rtol * (1 + np.abs(bin_))))
    info = 0
    if _isdefinite(H) != 1:
        info = 2
    if info == 0 and (eq_infeasible or in_infeasible):
        if eq_infeasible:
            if np.linalg.matrix_rank(A) < n_eq:
                raise FminconError("qp: equality constraint matrix must be full row rank")
            xbar = _mv(_pinv(A), b)
        else:
            xbar = x0
        if n_in > 0:
            res = _mv(Ain, xbar) - bin_
            if np.any(res < -rtol * (1 + np.abs(bin_))):
                if n_eq > 0:
                    raise NotImplementedError("qp: infeasible start with equality constraints (glpk phase 1) is not ported")
                P = _glpk_feasible_start(Ain, bin_, x0, rtol)
                if P is None:
                    info = 6
                else:
                    x0 = P
            else:
                x0 = xbar
        else:
            x0 = xbar
    if info == 0:
        x, lam, info, it = _qp_main(x0, H, q, A, b, Ain, bin_, maxit, rtol)
    else:
        it = 0
        x = x0
        lam = np.zeros(0)
    obj = 0.5 * _dot(x, _mv(H, x)) + _dot(q, x)
    return x, obj, info, lam, it


# ----------------------------------------------------------------------------------------------------------- sqp (sqp.m)
def sqp(x0, obj_fcn, obj_grd, ce_fcn=None, ce_grd=None, ci_fcn=None, ci_grd=None, maxiter=None, tolerance=None):
    """Octave 8.4's ``sqp (x0, {obj_fcn, obj_grd}, {ce_fcn, ce_grd}, {ci_fcn, ci_grd}, -Inf, Inf, maxiter, tolerance)``
    (the form the optim package's ``__octave_sqp_wrapper__`` calls).  ``ci`` are ``>= 0`` constraints.  Returns
    ``(x, obj, info, iter, nfev, lambda)``."""
    x0 = np.asarray(x0, float).ravel()
    n = x0.size
    nfev = [0]
    if ce_fcn is None:
        ce_fcn = lambda x: np.zeros(0)
        ce_grd = lambda x: np.zeros((0, n))
    if ci_fcn is None:
        ci_fcn = lambda x: np.zeros(0)
        ci_grd = lambda x: np.zeros((0, n))

    def counted(x):
        nfev[0] += 1
        return float(obj_fcn(x))
    iter_max = 100 if maxiter is None else int(maxiter)
    tol = math.sqrt(_EPS) if tolerance is None else float(tolerance)
    x = x0.copy()
    obj = counted(x0)
    c = np.asarray(obj_grd(x0), float).ravel()
    B = np.eye(n)
    ce = np.asarray(ce_fcn(x0), float).ravel()
    F = np.asarray(ce_grd(x0), float).reshape(-1, n)
    ci = np.asarray(ci_fcn(x0), float).ravel()
    C = np.asarray(ci_grd(x0), float).reshape(-1, n)
    A = np.vstack([F, C])
    lam = 100.0 * np.ones(A.shape[0])
    info = 0
    it = 0
    while True:
        it += 1
        if not it < iter_max:
            break
        nr_f = F.shape[0]
        lambda_e = lam[:nr_f]
        lambda_i = lam[nr_f:]
        con = np.concatenate([ce, ci])
        t0 = _norm2(c - _mtv(A, lam))
        t1 = _norm2(ce)
        t2 = bool(np.all(ci >= 0))
        t3 = bool(np.all(lambda_i >= 0))
        t4 = _norm2(lam * con)
        if t2 and t3 and max(t0, t1, t4) < tol:
            info = 101
            break
        g = -ce
        d = -ci
        old_lambda = lam
        # qp (x, B, c, F, g, [], [], d, C, Inf (size (d)), struct ("TolX", tol)): A_lb = d, A_in = C, A_ub = Inf
        Ain, bin_ = C, d
        p, _, qinfo, lam, _ = qp(x, B, c, F, g, Ain, bin_, 200, tol)
        info = qinfo
        if info == 2:
            warnings.warn("sqp: QP subproblem is non-convex and unbounded")
        elif info == 3:
            warnings.warn("sqp: QP subproblem failed to converge in 200 iterations")
        elif info == 6:
            warnings.warn("sqp: QP subproblem is infeasible")
            lam = old_lambda
        x_new, alpha, obj_new = _linesearch_l1(x, p, counted, ce_fcn, ci_fcn, lam, obj, c)
        delx = x_new - x
        if _norm2(delx) < tol * _norm2(x):
            info = 104
            break
        c_new = np.asarray(obj_grd(x_new), float).ravel()
        ce_new = np.asarray(ce_fcn(x_new), float).ravel()
        F_new = np.asarray(ce_grd(x_new), float).reshape(-1, n)
        ci_new = np.asarray(ci_fcn(x_new), float).ravel()
        C_new = np.asarray(ci_grd(x_new), float).reshape(-1, n)
        A_new = np.vstack([F_new, C_new])
        y = c_new - c
        if A.size:
            if lam.size != A.shape[0]:
                # qp.m returns lambda = [] where it finds the subproblem non-convex (info 2); sqp.m restores the old lambda only
                # for info 6, so its next product fails.  Octave stops here with the first words of this message.
                raise FminconError(f"operator *: nonconformant arguments (op1 is {n}x{A.shape[0]}, op2 is {lam.size}x{min(lam.size, 1)}). "
                                   "Octave's sqp fails here: its BFGS approximation of the Hessian is no longer positive definite "
                                   "(\"QP subproblem is non-convex\"), often because the objective is very steep or undefined near "
                                   "the point reached. Use another optimiser (mode_compute=5 or 4) or other starting values")
            t = _mtv(A_new - A, lam)
            y = y - t
        delxt_B = _mtv(B, delx)                       # delx' * B
        d1 = _dot(delxt_B, delx)
        t1_ = 0.2 * d1
        t2_ = _dot(delx, y)
        if t2_ < t1_:
            theta = 0.8 * d1 / (d1 - t2_)
        else:
            theta = 1.0
        Bd = _mv(B, delx)
        r = theta * y + _mv((1 - theta) * B, delx)         # (1-theta)*B*delx evaluates left to right: ((1-theta)*B)*delx
        d2 = _dot(delx, r)
        if d1 == 0 or d2 == 0:
            info = 102
            break
        BdD = _mm(_mm(Bd.reshape(-1, 1), delx.reshape(1, -1)), B)
        B = B - BdD / d1 + _mm(r.reshape(-1, 1), r.reshape(1, -1)) / d2
        x = x_new
        obj = obj_new
        c = c_new
        ce = ce_new
        F = F_new
        ci = ci_new
        C = C_new
        A = A_new
    if it >= iter_max:
        info = 103
    return x, obj, info, it, nfev[0], lam


def _phi_l1(obj, obj_fcn, ce_fcn, ci_fcn, x, mu):
    ce = np.asarray(ce_fcn(x), float).ravel()
    ci = np.asarray(ci_fcn(x), float).ravel()
    con = np.concatenate([ce, ci[ci < 0]])
    if obj is None:
        obj = obj_fcn(x)
    merit = obj
    if con.size:
        merit = merit + _norm1(con) / mu
    return merit, obj


def _linesearch_l1(x, p, obj_fcn, ce_fcn, ci_fcn, lam, obj, c):
    eta = 0.25
    tau = 0.5
    delta_bar = math.sqrt(_EPS)
    if lam.size == 0:
        mu = 1 / delta_bar
    else:
        mu = 1 / (_norminf(lam) + delta_bar)
    alpha = 1.0
    ce = np.asarray(ce_fcn(x), float).ravel()
    phi_x_mu, obj = _phi_l1(obj, obj_fcn, ce_fcn, ci_fcn, x, mu)
    D_phi_x_mu = _dot(c, p)
    d = np.asarray(ci_fcn(x), float).ravel()
    con = np.concatenate([ce, d[d < 0]])
    if con.size:
        D_phi_x_mu += -_norm1(con) / mu
    while True:
        p1, obj = _phi_l1(None, obj_fcn, ce_fcn, ci_fcn, x + alpha * p, mu)
        p2 = phi_x_mu + eta * alpha * D_phi_x_mu
        if p1 > p2:
            alpha = 0.9 * tau * alpha
            if alpha == 0.0:
                raise FminconError("sqp: line search step length underflow (Octave's sqp does not terminate here)")
        else:
            break
    return x + alpha * p, alpha, obj


# --------------------------------------------------------------------------------------------------- cpiv_bard / gjp
def _gjp(m, k, l=None):
    """``gjp.m``: Gauss-Jordan pivot of ``m`` on element (k, l) (0-based)."""
    l = k if l is None else l
    m = np.array(m, float)
    p = m[k, l]
    if p == 0:
        raise FminconError("pivot is zero")
    cols = [j for j in range(m.shape[1]) if j != l]
    rows = [i for i in range(m.shape[0]) if i != k]
    m[k, cols] = m[k, cols] / p
    m[np.ix_(rows, cols)] = m[np.ix_(rows, cols)] - m[rows, l][:, None] * m[k, cols][None, :]
    m[rows, l] = -m[rows, l] / p
    m[k, l] = 1 / p
    return m


def _cpiv_bard(v, m, incl):
    """``cpiv_bard.m`` (``incl`` a logical vector or empty)."""
    n = v.size
    incl = np.flatnonzero(np.asarray(incl, bool)) if np.size(incl) else np.zeros(0, int)
    nincl = np.setdiff1d(np.arange(n), incl)
    sgn = np.ones(n)
    if incl.size == n:
        sgn = -sgn
        m = np.linalg.inv(m)
        m = np.column_stack([m, _mv(m, v)])
    else:
        m = np.column_stack([m, v])
        for i in incl:
            sgn[i] = -sgn[i]
            m = _gjp(m, i)
    nz = _EPS
    nl = 100 * n
    if nincl.size == 0:
        ready = True
    else:
        ready = False
        while not ready and nl > 0:
            vals = sgn[nincl] * m[nincl, -1]
            idm = int(np.argmin(vals))
            vm = vals[idm]
            if vm >= -nz:
                ready = True
            else:
                idm = nincl[idm]
                sgn[idm] = -sgn[idm]
                m = _gjp(m, idm)
                nl -= 1
    if not ready:
        raise FminconError("not successful")
    idx = sgn < 0
    lb = -m[idx, -1]
    ridx = (~idx) & (np.abs(m[:, -1]) <= nz)
    return lb, idx, ridx, m


# ------------------------------------------------------------------------------------------------------------ lm_feasible
def _lm_feasible(f, pin, grad, mc, vc, lbound, ubound, ftol, niter, fixed, maxstep, pprec, dfdp, eq_idx):
    """``private/__lm_feasible__.m`` for linear constraints only (``mc'*p + vc >= 0``, bounds first): no general
    constraints, no user Hessian."""
    n = pin.size
    if niter is None:
        niter = 20
    maxstep = np.where(np.isnan(maxstep), np.inf, maxstep)
    pprec = np.where(np.isnan(pprec), 0.0, pprec)
    add_pprec = np.zeros(n)
    add_pprec[pprec > 0] = math.sqrt(_EPS)
    n_lcstr = vc.size
    n_gencstr = 0
    have_constraints_except_bounds = n_lcstr + n_gencstr > int(np.sum(lbound != -np.inf)) + int(np.sum(ubound != np.inf))
    ac_idx = np.ones(n_lcstr, bool)
    nz = 200 * _EPS
    v0 = _mv(mc.T, pin) + vc if n_lcstr else np.zeros(0)
    if np.any(pin < lbound) or np.any(pin > ubound):
        raise FminconError("Initial parameters violate constraints.")
    fixed = fixed.copy()
    idx = lbound == ubound
    if np.any(idx):
        warnings.warn("lower and upper bounds identical for some parameters, fixing the respective parameters")
        fixed[idx] = True
    if np.all(fixed):
        raise FminconError("no free parameters")
    p = pin.copy()
    pbest = pin.copy()
    vf = fbest = f(pin)
    it = 0
    nobjf = 1
    done = False
    ll = 1.0
    ltab = [.1, 1, 1e2, 1e4, 1e6]
    chgprev = np.full(n, np.inf)
    df = None
    c_act = np.zeros(n_lcstr, bool)
    dca = np.zeros((n, 0))
    small = math.sqrt(_EPS)
    A = bfgsA = np.eye(n)
    chg = np.zeros(n)
    bidx = np.zeros(0, bool)
    lb = np.zeros(0)
    cvg = 0
    skipped = False
    vf_chg = math.nan
    while not done:
        it += 1
        old_df = df
        df = np.asarray(grad(p, fixed, vf), float).ravel()
        if _DEBUG_LOG is not None:
            _DEBUG_LOG.append(("iter", it, p.copy(), vf, df.copy()))
        v_cstr = _mv(mc.T, p) + vc if n_lcstr else np.zeros(0)
        old_c_act = c_act
        old_dca = dca
        c_act = (v_cstr < nz) | eq_idx
        if np.any(c_act):
            dcat = mc[:, c_act].T.copy()
            dcat[:, fixed] = 0
            dca = dcat.T
            a_eq_idx = eq_idx[c_act]
        else:
            dca = np.zeros((n, 0))
        if it > 1:
            if np.any(chg):
                # for linear constraints dca_new == dca_old for the constraints active in both: dch is exactly zero
                dch = np.zeros(n)
                y = df - old_df - dch
                sAs = _dot(chg, _mv(bfgsA, chg))
                cy = _dot(chg, y)
                if cy >= .2 * sAs:
                    th = 1.0
                else:
                    nom1 = .8 * sAs
                    den1 = sAs - cy
                    if abs(den1) < nom1 * small:
                        cvg = -4
                        break
                    th = nom1 / den1
                Ac = _mv(bfgsA, chg)
                r = th * y + (1 - th) * Ac
                nom2 = np.outer(r, r)
                nom3 = np.outer(Ac, Ac)
                den2 = _dot(chg, r)
                if np.all(abs(den2) < nom2 * small) or np.all(abs(sAs) < nom3 * small):
                    cvg = -4
                    break
                bfgsA = bfgsA + (nom2 / den2 - nom3 / sAs)
                if it > 2:
                    A = bfgsA
        Binv = np.diag(A).copy()
        z = Binv == 0
        Binv[~z] = 1.0 / np.sqrt(np.abs(Binv[~z]))
        Binv[z] = 1.0
        Binv = np.diag(Binv)
        L, V = _eig_sym_or_general(_mm(_mm(Binv, A), Binv))
        nminL = -float(np.min(L)) * 1.1 / ltab[0]
        G = _mm(Binv, V)
        fgoal = vf - (abs(vf) + math.sqrt(_EPS)) * ftol
        brk = False
        l = ll
        for lt in ltab:
            ll = max(ll, nminL)
            l = max(1e-7, ll * lt)
            R = _mm(_mm(G, np.diag(1.0 / (L + l))), G.T)
            if np.any(c_act):
                tp = _mm(dcat, R)
                lb, bidx, ridx, tbl = _cpiv_bard(-_mv(tp, df), _mm(tp, dca), a_eq_idx)
                chg = _mv(R, _mv(dca[:, bidx], lb) - df)
                c_inact = ~c_act
            else:
                chg = -_mv(R, df)
                lb = np.zeros(0)
                bidx = np.zeros(0, bool)
                c_inact = ac_idx
            k = 1.0
            c_tp = c_inact[:n_lcstr]
            mcit = mc[:, c_tp].T
            vci = vc[c_tp]
            hstep = _mv(mcit, chg) if mcit.shape[0] else np.zeros(0)
            idx = hstep < 0
            if np.any(idx):
                k = min(1.0, float(np.min(-(vci[idx] + _mv(mcit[idx, :], p)) / hstep[idx])))
            chg = k * chg
            ochg = chg.copy()
            idx = ~np.isinf(maxstep)
            limit = np.abs(maxstep[idx] * p[idx])
            chg[idx] = np.minimum(np.maximum(chg[idx], -limit), limit)
            aprec = pprec * (np.abs(pbest) + add_pprec)
            if np.any(np.abs(chg) > 0.1 * aprec):
                skipped = False
                p_chg = p + chg
                if not have_constraints_except_bounds:
                    lidx = p_chg < lbound
                    uidx = p_chg > ubound
                    p_chg[lidx] = lbound[lidx]
                    p_chg[uidx] = ubound[uidx]
                    chg[lidx] = p_chg[lidx] - p[lidx]
                    chg[uidx] = p_chg[uidx] - p[uidx]
                vf_chg = f(p_chg)
                nobjf += 1
                if _DEBUG_LOG is not None:
                    _DEBUG_LOG.append(("eval", l, p_chg.copy(), vf_chg))
                if vf_chg < fbest:
                    pbest = p_chg
                    fbest = vf_chg
                if vf_chg < fgoal:
                    p = p_chg
                    vf = vf_chg
                    break
            else:
                skipped = True
                break
        ll = l
        aprec = pprec * (np.abs(pbest) + add_pprec)
        if skipped:
            cvg = 2
            done = True
        elif vf_chg >= fgoal:
            cvg = 3
            done = True
        elif np.all(np.abs(chg) <= aprec) and np.all(np.abs(chgprev) <= aprec):
            cvg = 2
            done = True
        elif it == niter:
            cvg = 0
            done = True
        else:
            chgprev = chg
    return pbest, fbest, cvg, SimpleNamespace(niter=it, nobjf=nobjf)


# ---------------------------------------------------------------------------------------------------------------- front end
#: option names ``fmincon.m`` itself reads, and what pydyn does with them
_HONOURED = {"algorithm", "display", "findiffrelstep", "findifftype", "maxiter", "tolfun", "tolx", "typicalx", "gradobj",
             "maxfunevals"}


def fmincon(fun, x0, lb=None, ub=None, options=None, grad=None, batch=None):
    """``[p, objf, cvg, outp] = fmincon (fun, x0, [], [], [], [], lb, ub, [], options)`` of the optim package 1.6.2 (bounds
    only).  ``options`` is the ``optimset`` structure as a dict (case-insensitive keys): ``Algorithm`` (``"lm_feasible"``,
    the default; ``"active-set"`` selects ``octave_sqp``; ``"interior-point"``, ``"sqp"``, ``"sqp-legacy"`` map to
    ``lm_feasible`` as in ``fmincon.m``), ``TolFun`` (default 1e-6), ``MaxIter``, ``FinDiffType``, ``FinDiffRelStep``,
    ``TypicalX``, ``GradObj`` (``"on"`` needs ``grad``, the gradient function), ``Display`` (``"iter"`` prints nothing here),
    ``TolX`` and ``MaxFunEvals`` (read by ``fmincon`` but not used by either backend, as in Octave).  Other options are
    refused.  ``batch(points)``, if given, returns ``[float(fun(q)) for q in points]`` for the points of one finite-difference
    gradient (the same values, however they are computed: ``UseParallel``); ``fun`` is then not called for them.  Returns ``(p, objf, cvg, outp)`` with ``outp`` a ``SimpleNamespace`` (``niter``, ``nobjf``, ...)."""
    opts = {str(k).lower(): v for k, v in (options or {}).items()}
    bad = sorted(set(opts) - _HONOURED)
    if bad:
        raise NotImplementedError(f"fmincon: option(s) {bad} are not supported by pydyn's port (supported: "
                                  "Algorithm, Display, FinDiffRelStep, FinDiffType, MaxIter, TolFun, TolX, TypicalX, GradObj, "
                                  "MaxFunEvals)")
    pin = np.asarray(x0, float).ravel().copy()
    n = pin.size
    lbound = np.full(n, -np.inf) if lb is None else np.asarray(lb, float).ravel().copy()
    ubound = np.full(n, np.inf) if ub is None else np.asarray(ub, float).ravel().copy()
    if lbound.size != n or ubound.size != n:
        raise FminconError("fmincon: wrong dimensions of the bounds")
    algorithm = str(opts.get("algorithm", "lm_feasible"))
    algorithm = {"interior-point": "lm_feasible", "sqp": "lm_feasible", "sqp-legacy": "lm_feasible",
                 "active-set": "octave_sqp"}.get(algorithm, algorithm)
    if algorithm not in ("lm_feasible", "octave_sqp"):
        raise FminconError(f"fmincon: this fmincon has no backend for algorithm '{algorithm}'")
    findiff = opts.get("findifftype")
    onesided = np.zeros(n, bool)
    if findiff not in (None, [], ""):
        if str(findiff).lower() == "forward":
            onesided[:] = True
        elif str(findiff).lower() == "central":
            onesided[:] = False
        else:
            raise FminconError("invalid value of 'FinDiffType'")
    diffp = np.full(n, _NA)
    rel = opts.get("findiffrelstep")
    if rel is not None and np.size(rel):
        rel = np.broadcast_to(np.asarray(rel, float).ravel(), (n,)) if np.size(rel) in (1, n) else None
        if rel is None:
            raise FminconError("FinDiffRelStep: wrong dimensions")
        if not np.all(np.isnan(rel)):
            diffp = np.where(onesided, rel, rel / 2)
    typical = np.full(n, _NA)
    tx = opts.get("typicalx")
    if tx is not None and np.size(tx):
        typical = np.broadcast_to(np.asarray(tx, float).ravel(), (n,)).copy()
        if not np.all(typical):
            raise FminconError("TypicalX must not be zero.")
    if np.any(lbound > ubound):
        raise FminconError("some lower bounds larger than upper bounds")
    if np.any(diffp <= 0):
        raise FminconError("some elements of 'diffp' non-positive")
    ftol = opts.get("tolfun")
    ftol = 1e-6 if ftol is None or np.size(ftol) == 0 else float(ftol)
    if ftol < 0:
        raise FminconError("'TolFun' negative")
    maxiter = opts.get("maxiter")
    maxiter = None if maxiter is None or np.size(maxiter) == 0 else int(maxiter)
    gradobj = str(opts.get("gradobj", "off")).lower() == "on"
    if gradobj and grad is None:
        raise FminconError("fmincon: GradObj is 'on' but no gradient function was given")
    # linear constraints from the bounds: lower first (x - lb >= 0), then upper (ub - x >= 0)
    lidx = lbound != -np.inf
    uidx = ubound != np.inf
    eye = np.eye(n)
    mc = np.column_stack([eye[:, lidx], -eye[:, uidx]]) if (lidx.any() or uidx.any()) else np.zeros((n, 0))
    vc = np.concatenate([-lbound[lidx], ubound[uidx]])
    eq_idx = np.zeros(vc.size, bool)
    # __jacobian_constants__ hands "lbound"/"ubound" (the real bounds) to __dfdp__ for both backends; fmincon.m's jac_lbound
    # (which is -Inf for octave_sqp) is never read
    dfdp = _Dfdp(diffp, typical, onesided, lbound, ubound, batch)
    nobjf = [0]

    def fobj(p):
        return float(np.asarray(fun(np.asarray(p, float).copy())).ravel()[0])

    fixed0 = np.zeros(n, bool)
    if algorithm == "octave_sqp":
        def grad_f(p):
            if gradobj:
                return np.asarray(grad(np.asarray(p, float).copy()), float).ravel()
            return dfdp(fobj, p, fixed0)

        def ci(p):
            return (_mv(mc.T, p) + vc) if vc.size else np.zeros(0)

        def dci(p):
            return mc.T.copy()
        x, objf, info, niter, nobjf_, lam = sqp(pin, fobj, grad_f, None, None, ci, dci, maxiter, None)
        cvg = {101: 1, 102: -4, 103: 0, 104: 2}.get(info)
        if cvg is None:
            warnings.warn(f"return code {info} of sqp not recognized")
            cvg = math.nan
        outp = SimpleNamespace(niter=niter, nobjf=nobjf_, lambda_=lam)
    else:
        def grad_f(p, fixed, vf):
            if gradobj:
                return np.asarray(grad(np.asarray(p, float).copy()), float).ravel()
            return dfdp(fobj, p, fixed, f=vf)
        maxstep = np.full(n, _NA)
        pprec = np.full(n, _NA)
        x, objf, cvg, outp = _lm_feasible(fobj, pin, grad_f, mc, vc, lbound, ubound, ftol, maxiter, fixed0, maxstep, pprec,
                                          dfdp, eq_idx)
    outp.constrviolation = 0.0 if vc.size == 0 else max(0.0, float(np.max(-(_mv(mc.T, x) + vc))))
    return x, objf, cvg, outp


def dynare_fmincon_options(optim, analytic, where):
    """The ``optimset`` structure ``dynare_minimize_objective.m`` builds for ``case 1`` under Octave: ``'display', 'iter',
    'MaxFunEvals', 100000, 'TolFun', 1e-8, 'TolX', 1e-6, 'Algorithm', 'active-set'``; with ``analytic_derivation`` the options
    are *replaced* by ``'GradObj', 'on', 'TolX', 1e-7``; the user's ``optim`` pairs are then merged (``optimset`` of the
    existing structure).  ``silent_optimizer`` only sets ``display`` off."""
    if analytic:
        o = {"gradobj": "on", "tolx": 1e-7}
    else:
        o = {"display": "iter", "maxfunevals": 100000, "tolfun": 1e-8, "tolx": 1e-6, "algorithm": "active-set"}
    for k, v in (optim or {}).items():
        key = str(k).lower()
        if key in ("finitedifferencetype",):
            continue                                  # not an option of fmincon (optimset accepts it with a warning)
        if key not in _HONOURED:
            raise NotImplementedError(f"optim: {k!r} is not an option pydyn's fmincon port supports ({where})")
        o[key] = v
    return o
