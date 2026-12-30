# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Linear algebra of the semi-structural tools in two arithmetics.

Octave mode (``reflapack.exact()``) takes the operations in the order Octave takes them (reference BLAS / LAPACK).
Default mode uses numpy.  In neither mode is a Kronecker matrix ``kron(L, eye(n))`` formed: :func:`kron_left`
computes its products block by block, summing in the order of the reference BLAS, so that the numbers are those of
the large product (zero terms left out)."""
from __future__ import annotations

import ctypes

import numpy as np
from scipy.linalg import solve_triangular

from .. import reflapack as _rl


def mul(A, B, ta=False, tb=False, same=False):
    """``A*B`` (``A'*B`` with ``ta``; ``same``: Octave's symmetric ``A'*A``); 2-d arrays."""
    if _rl.exact():
        return np.asarray(_rl.mtimes(A, B, ta=ta, tb=tb, same=same))
    return (A.T if ta else A) @ (B.T if tb else B)


def dot(a, b):
    """``a'*b`` of two column vectors (``a'*a`` when ``a is b``), a float."""
    a = np.asarray(a, float).reshape(-1, 1)
    same = b is None
    b = a if same else np.asarray(b, float).reshape(-1, 1)
    return float(mul(a, b, ta=True, same=same)[0, 0])


def qr_econ(A):
    """``[Q, R] = qr(A, 0)``."""
    A = np.asarray(A, float)
    m, n = A.shape
    if not _rl.exact() or m <= n or n == 0:
        if _rl.exact() and n and m:
            q = _rl.qr_q(A)
            return q, np.triu(mul(q, A, ta=True))
        return np.linalg.qr(A)
    lap = _rl._LIBS[1]
    af = np.array(A, float, order="F")
    tau = np.zeros(n)
    info = ctypes.c_int(0)
    wq = np.zeros(1)
    lap.dgeqrf_(_rl._i(m), _rl._i(n), _rl._ptr(af), _rl._i(m), _rl._ptr(tau), _rl._ptr(wq), _rl._i(-1), ctypes.byref(info))
    lwork = max(1, int(wq[0]))
    work = np.zeros(lwork)
    lap.dgeqrf_(_rl._i(m), _rl._i(n), _rl._ptr(af), _rl._i(m), _rl._ptr(tau), _rl._ptr(work), _rl._i(lwork), ctypes.byref(info))
    R = np.triu(af[:n, :n])
    lap.dorgqr_(_rl._i(m), _rl._i(n), _rl._i(n), _rl._ptr(af), _rl._i(m), _rl._ptr(tau), _rl._ptr(wq), _rl._i(-1), ctypes.byref(info))
    lwork = max(1, int(wq[0]))
    work = np.zeros(lwork)
    lap.dorgqr_(_rl._i(m), _rl._i(n), _rl._i(n), _rl._ptr(af), _rl._i(m), _rl._ptr(tau), _rl._ptr(work), _rl._i(lwork), ctypes.byref(info))
    return np.array(af), R


def solve(A, B):
    """Octave's ``A \\ B``."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if _rl.exact():
        return np.asarray(_rl.mldivide(A, B))
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        _rl._warn_singular()
        return np.linalg.lstsq(A, B, rcond=None)[0]


def rsolve(b, A):
    """Octave's ``b / A`` for a row (or matrix) ``b``."""
    if _rl.exact():
        return np.asarray(_rl.mldivide(A, np.asarray(b, float).T, trans=True)).T
    return solve(np.asarray(A, float).T, np.asarray(b, float).T).T


def solve_upper(R, b):
    """``R \\ b`` with ``R`` upper triangular (a rank-deficient ``R`` as Octave: warning, least squares)."""
    if _rl.exact():
        return np.asarray(_rl.mldivide(R, b))
    d = np.abs(np.diag(R))
    if not d.size or d.min() <= d.max() * np.finfo(float).eps:
        _rl._warn_singular()
        return np.linalg.lstsq(R, b, rcond=None)[0]
    return solve_triangular(R, b)


def _symmetric_from_upper(A):
    """``np.triu(A) + np.triu(A, 1).T``, the same bits, for the small matrices of the Gibbs samplers (two calls every draw)."""
    n = A.shape[0]
    mask = _UPPER.get(n)
    if mask is None:
        mask = _UPPER[n] = np.triu(np.ones((n, n), bool))
    return np.where(mask, A, A.T) + 0.0


_UPPER = {}


def chol_upper(A):
    """``chol(A)``: the upper factor (read from the upper triangle); raises as Octave when ``A`` is not positive definite."""
    from ..matlab import MatlabError
    if _rl.exact():
        U, p = _rl.chol(A)
        if p:
            raise MatlabError("chol: input matrix must be positive definite")
        return np.asarray(U)
    A = np.asarray(A, float)
    try:
        return np.linalg.cholesky(_symmetric_from_upper(A)).T
    except np.linalg.LinAlgError:
        raise MatlabError("chol: input matrix must be positive definite") from None


def inv(A):
    A = np.asarray(A, float)
    if _rl.exact():
        return np.asarray(_rl.inv(A))
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        _rl._warn_singular()
        return np.full(A.shape, np.inf)


def kron_left(L, X):
    """``kron(L, eye(n)) * X`` for a square ``L`` (m x m) and ``X`` with ``m*n`` rows."""
    X = np.asarray(X, float)
    vec = X.ndim == 1
    if vec:
        X = X[:, None]
    m = L.shape[0]
    n = X.shape[0] // m
    B = X.reshape(m, n, X.shape[1])
    if _rl.exact():
        out = np.zeros_like(B)
        for i in range(m):
            for j in range(m):              # summed in the order of the reference BLAS
                out[i] += L[i, j] * B[j]
    else:
        out = np.tensordot(L, B, axes=1)
    out = out.reshape(X.shape)
    return out[:, 0] if vec else out


def seq_sum(x):
    """``sum`` along the first dimension, from the first element on as Octave in Octave mode."""
    x = np.asarray(x, float)
    if _rl.exact() and x.shape[0]:
        return np.add.accumulate(x, axis=0)[-1]
    return x.sum(axis=0)


def mean(x):
    return seq_sum(x) / np.asarray(x).shape[0]


def var(x):
    """``var`` of a column (N - 1)."""
    x = np.asarray(x, float)
    n = x.shape[0]
    if n == 1:
        return np.zeros(x.shape[1:])
    d = x - mean(x)
    return seq_sum(d * d) / (n - 1)


def cov(x):
    """``cov(x)`` of the columns of a matrix."""
    x = np.asarray(x, float)
    n = x.shape[0]
    d = x - mean(x)
    return mul(d, d, ta=True, same=True) / (n - 1 if n > 1 else 1)


def log(x):
    """Elementwise log of a non-negative or NaN array (the C library's in Octave mode)."""
    if _rl.exact():
        return _rl.log(x)
    with np.errstate(all="ignore"):
        return np.log(x)


def exp(x):
    if _rl.exact():
        return _rl.exp(x)
    with np.errstate(all="ignore"):
        return np.exp(x)
