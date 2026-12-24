# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""Small dense kernels that sum in the order of the reference BLAS (netlib ``dgemv``, ``dgemm``, ``ddot``) and of Octave's
vector ``norm``, without fused multiply-adds: Octave 8.4 on Linux links the reference BLAS/LAPACK 3.12 (``version -blas``),
so algorithms whose path depends on the exact bits of their iterates (Dynare's CMA-ES, whose population is sampled through
``BD * randn``) follow Octave only if their sums are formed in the same order.  numpy's ``@`` (OpenBLAS: blocked, FMA) does
not.  Only for the small matrices of optimisers; not a general replacement for ``@``."""
from __future__ import annotations

import math

import numpy as np

from . import _ckernel

__all__ = ["seqsum", "ddot", "gemv_n", "gemv_t", "gemm", "norm2", "mean_cols"]


def seqsum(x):
    """Sum of a 1-D array from the first element to the last (Octave's ``sum``, the reference BLAS loops)."""
    x = np.asarray(x, float).ravel()
    return float(np.cumsum(x)[-1]) if x.size else 0.0


def ddot(x, y):
    return seqsum(np.asarray(x, float) * np.asarray(y, float))


def gemv_n(A, x):
    """``A * x`` (reference ``dgemv('N')``: the columns of A, scaled by x(j), are added one after the other)."""
    A = np.asarray(A, float)
    x = np.asarray(x, float).ravel()
    y = _ckernel.rb_gemv(A, x, True)                   # the loop below in C, bit for bit
    if y is not None:
        return y
    y = np.zeros(A.shape[0])
    for j in range(A.shape[1]):
        y = y + x[j] * A[:, j]
    return y


def gemv_t(A, x):
    """``A' * x`` (reference ``dgemv('T')``: one sequential dot product per column)."""
    A = np.asarray(A, float)
    x = np.asarray(x, float).ravel()
    y = _ckernel.rb_gemv(A.T, x, False)
    if y is not None:
        return y
    return np.array([seqsum(A[:, j] * x) for j in range(A.shape[1])])


def gemm(A, B):
    """``A * B`` (reference ``dgemm('N','N')``: sequential over the inner index)."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    C = _ckernel.rb_gemm(A, B)
    if C is not None:
        return C
    C = np.zeros((A.shape[0], B.shape[1]))
    for l in range(A.shape[1]):
        C = C + A[:, l:l + 1] * B[l:l + 1, :]
    return C


def norm2(x):
    """Octave's ``norm (x)`` of a vector: the scaled sum of squares of its ``norm_accumulator_2``."""
    x = np.asarray(x, float)
    if x.size == 1:                       # one element: |v| (the accumulator gives scl * sqrt(1) = |v|; 0 for zero; NaN to the loop below)
        v = x.item()
        if v == v:
            return np.float64(abs(v)) if v != 0 else 0.0
    scl = 0.0
    s = 0.0
    for v in x.ravel():
        t = abs(v)
        if scl == t:
            s += 1.0
        elif scl < t:                     # pow2(x) = x*x in oct-norm.cc (Python's ** 2 calls the C library's pow)
            r = scl / t
            s *= r * r
            s += 1.0
            scl = t
        elif t != 0:
            r = t / scl
            s += r * r
    return scl * math.sqrt(s)


def sum_sq_indexed(v):
    """Octave's ``sum(v.^2)`` of an indexing result ``v``: a one-element result is a scalar, whose ``.^2`` is the C library's
    ``pow(x, 2)``; an array's ``.^2`` is ``x.*x``; ``sum`` adds from the first element to the last."""
    from . import reflapack as _rl
    if not _rl.exact():                       # the default (numpy) path
        return float(np.sum(np.asarray(v, float) ** 2))
    v = np.asarray(v, float).ravel().tolist()
    if len(v) == 1:
        return v[0] ** 2                      # CPython's float ** calls pow()
    s = 0.0
    for x in v:
        s += x * x
    return s


def mean_cols(M):
    """``mean (M, 2)``: the row sums formed from the first column to the last, divided by the number of columns."""
    M = np.asarray(M, float)
    s = M[:, 0].copy()
    for j in range(1, M.shape[1]):
        s = s + M[:, j]
    return s / M.shape[1]
