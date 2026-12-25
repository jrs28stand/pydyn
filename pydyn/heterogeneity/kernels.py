# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# rouwenhorst and compute_stationary port mex/sources/heterogeneity/utils/markov.f08 of Dynare 7.2
# (Copyright (C) 2025-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
"""The numerical kernels of the heterogeneous-agent models: Dynare's MEX files (mex/sources/heterogeneity) through ``_ckernels/hank.c``, or in
numpy where no compiler is available (the same sums in another order: equal to rounding).

Arrays are column-major with Dynare's shapes; indices of grid intervals are 0-based here (Dynare's are one higher)."""
from __future__ import annotations

import ctypes
import math

import numpy as np

from .. import _ckernel

_i, _q, _d, _vp = ctypes.c_int, ctypes.c_int64, ctypes.c_double, ctypes.c_void_p
_ready = False


def _p(a):
    return None if a is None else a.ctypes.data


def lib():
    global _ready
    L = _ckernel.lib()
    if L is not None and not _ready:
        for name, res, args in (
                ("eval", None, [_i, _vp, _vp, _q, _i, _vp, _vp, _i, _vp, _vp]),
                ("vexp", None, [_vp, _i, _vp]),
                ("bracket", None, [_i, _vp, _q, _vp, _vp, _vp]),
                ("corners", None, [_q, _i, _vp, _vp, _vp, _vp, _vp]),
                ("phi_e", _q, [_q, _i, _vp, _vp, _vp, _i, _vp, _vp, _vp, _vp]),
                ("csc_apply", None, [_i, _q] + [_vp] * 5),
                ("expected_dx", None, [_i, _q, _i, _i] + [_vp] * 7 + [_i]),
                ("expected_y", None, [_q, _i, _i, _i] + [_vp] * 5),
                ("curly_d", None, [_q, _i, _i, _i] + [_vp] * 8 + [_i]),
                ("backward", None, [_i] * 5 + [_q, _i] + [_vp] * 3 + [_i] + [_vp] * 6 + [_q] + [_vp] * 3 + [_i, _vp, _i] + [_vp] * 8 + [_i]),
                ("seq_product", None, [_q, _i, _q, _vp, _i, _vp, _vp]),
                ("interpolate", None, [_i, _q, _i] + [_vp] * 4),
                ("forward", _d, [_q, _i, _i, _vp, _vp, _vp, _i, _vp]),
                ("ratios", None, [_q, _i, _vp, _vp]),
                ("sweep", _q, [_vp, _vp, _vp, _i, _vp, _vp])):
            f = getattr(L, "pydyn_hk_" + name)
            f.restype, f.argtypes = res, args
        _ready = True
    return L


def _f(a, dtype=float):
    return np.asfortranarray(a, dtype=dtype)


# ---------------------------------------------------------------------------------------------- grids and Markov chains
def bracket(x, xq):
    """``[ind, w] = find_bracket_linear_weight(x, xq)`` (0-based ind): the interval of the grid ``x`` that holds each ``xq`` and the weight of
    its lower end; outside the grid the nearest end has all the weight."""
    x, xq = np.array(x, float).ravel(order="F"), np.array(xq, float).ravel(order="F")
    n = x.size
    L = lib()
    if L is not None:
        ind, w = np.empty(xq.size, np.int32), np.empty(xq.size)
        L.pydyn_hk_bracket(n, _p(x), xq.size, _p(xq), _p(ind), _p(w))
        return ind, w
    ind = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, n - 2).astype(np.int32)
    w = (x[ind + 1] - xq) / (x[ind + 1] - x[ind])
    w[xq < x[0]] = 1.0
    w[xq >= x[-1]] = 0.0
    return ind, w


def _seq(v):
    return float(np.cumsum(v)[-1])


def stationary(P, tol, maxiter):
    """``compute_stationary``: (p, whether the power iteration converged)."""
    n = P.shape[0]
    p = np.full(n, 1.0 / n)
    for _ in range(maxiter):
        t = np.cumsum(p[:, None] * P, axis=0)[-1]           # matmul: one sequential sum per column
        diff = float(np.max(np.abs(t - p)))
        p = t
        if diff < tol:
            return p, True
    return p, False


def _exp(x):
    """exp; in Octave mode with the C library's vector function where the MEX file, compiled by gfortran on x86-64, calls it."""
    from .. import reflapack
    L = lib() if reflapack.exact() else None
    if L is None:
        return np.array([math.exp(v) for v in x])
    f = None
    try:
        f = ctypes.cast(ctypes.CDLL("libmvec.so.1")._ZGVbN2v_exp, _vp)
    except (OSError, AttributeError):
        pass
    y = np.array(x, float)
    L.pydyn_hk_vexp(f, y.size, _p(y))
    return y


def rouwenhorst(rho, sigma, N, tol, maxiter):
    """``[y, p_vec, P_mat] = rouwenhorst(rho, sigma, N, tol, maxiter)``: the N-state Markov chain of a process whose log is an AR(1) with
    persistence ``rho`` and unconditional standard deviation ``sigma``; the grid ``y`` has stationary mean one."""
    N, maxiter = int(N), int(maxiter)
    p = (1.0 + rho) / 2.0
    P = np.zeros((N, N))
    P[:2, :2] = [[p, 1.0 - p], [1.0 - p, p]]
    for k in range(3, N + 1):
        A = P[:k - 1, :k - 1].copy()
        B = np.zeros((4, k, k))
        B[0, :k - 1, :k - 1], B[1, :k - 1, 1:], B[2, 1:, :k - 1], B[3, 1:, 1:] = p * A, (1.0 - p) * A, (1.0 - p) * A, p * A
        P[:k, :k] = B[0] + B[1] + B[2] + B[3]
        P[1:k - 1] = P[1:k - 1] / 2.0
    pv, _ = stationary(P, tol, maxiter)
    s = -1.0 + np.arange(N) * (2.0 / (N - 1))
    mean = _seq(s * pv)
    s = s * (sigma / math.sqrt(_seq(pv * ((s - mean) * (s - mean)))))
    y = _exp(s)
    return y / _seq(pv * y), pv, P


# ---------------------------------------------------------------------------------------------- interpolation
def _flip(t):
    return (t & -t).bit_length() - 1


def corners(ind, w, dims):
    """(idx, beta), each 2^n x N flattened with N the fastest: the linear index of every corner of the cell of each point (-1: no weight)."""
    N, n = w.shape
    K = 1 << n
    dims = np.array(dims, np.int32)
    ind, w = _f(ind, np.int32), _f(w)
    L = lib()
    idx, beta = np.empty(K * N, np.int32), np.empty(K * N)
    if L is not None:
        L.pydyn_hk_corners(N, n, _p(ind), _p(w), _p(dims), _p(idx), _p(beta))
        return idx, beta
    stride = np.concatenate([[1], np.cumprod(dims[:-1])]).astype(int)
    lin, z, b = (ind * stride).sum(1), (w == 0).sum(1), np.where(w == 0, 1.0, w).prod(1)
    up = [False] * n
    for t in range(K):
        if t:
            k = _flip(t)
            up[k] = not up[k]
            lin = lin + (stride[k] if up[k] else -stride[k])
            v, s = w[:, k], 1 if up[k] else -1
            z = z + s * (v == 1) - s * (v == 0)
            with np.errstate(all="ignore"):
                b = np.where((v == 0) | (v == 1), b, b * ((1 - v) / v if up[k] else v / (1 - v)))
        idx[t * N:(t + 1) * N] = np.where(z == 0, lin, -1)
        beta[t * N:(t + 1) * N] = b
    return idx, beta


def _corner_iter(idx, beta, N):
    for t in range(len(idx) // N):
        i, b = idx[t * N:(t + 1) * N], beta[t * N:(t + 1) * N]
        ok = np.flatnonzero(i >= 0)
        yield ok, i[ok], b[ok]


def phi_e(ind, w, dims, Mu):
    """``Phi_e`` in compressed columns with ascending rows (colptr, rows, vals): ``x_bar * Phi_e`` is the expectation of tomorrow's policies."""
    N, n = w.shape
    Ne = Mu.shape[0]
    Mu = _f(Mu)
    dims = np.array(dims, np.int32)
    L = lib()
    if L is not None:
        ind, w = _f(ind, np.int32), _f(w)
        cp, ri, va = np.empty(N + 1, np.int64), np.empty((1 << n) * Ne * N, np.int32), np.empty((1 << n) * Ne * N)
        nz = L.pydyn_hk_phi_e(N, n, _p(ind), _p(w), _p(dims), Ne, _p(Mu), _p(cp), _p(ri), _p(va))
        return cp, ri[:nz].copy(), va[:nz].copy()
    from scipy import sparse
    idx, beta = corners(ind, w, dims)
    rows, cols, vals = [], [], []
    for j, a, b in _corner_iter(idx, beta, N):
        for k in range(Ne):
            rows.append(a * Ne + k)
            cols.append(j)
            vals.append(b * Mu[j % Ne, k])
    S = sparse.coo_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsc()
    S.eliminate_zeros()
    S.sort_indices()
    return S.indptr.astype(np.int64), S.indices.astype(np.int32), S.data


def csc_apply(X, S, nc):
    """``X * S`` for a sparse ``S = (colptr, rows, vals)`` with ``nc`` columns, in Octave's order."""
    cp, ri, va = S
    X = _f(X)
    L = lib()
    if L is not None:
        Y = np.empty((X.shape[0], nc), order="F")
        L.pydyn_hk_csc_apply(X.shape[0], nc, _p(cp), _p(ri), _p(va), _p(X), _p(Y))
        return Y
    from scipy import sparse
    return np.asfortranarray((sparse.csc_array((va, ri, cp), shape=(X.shape[1], nc)).T @ X.T).T)


def _shock_mean(x, Mu, axis):
    """sum over e' of Mu(e, e') x(.. e' ..)."""
    return np.moveaxis(np.tensordot(x, Mu, axes=(axis, 1)), -1, axis)


def expected_dx(x, ind, w, inv_h, Mu, dims, top=False):
    """``compute_expected_dx``: the expected derivatives of the policies ``x`` (nx x N_sp) with respect to the n states, nx x n x N_sp.
    ``top`` False, as Dynare: with two states or more the derivative with respect to a state chosen at the end of its grid is lost."""
    nx, N = x.shape
    n, Ne = w.shape[1], Mu.shape[0]
    dims = np.array(dims, np.int32)
    L = lib()
    if L is not None:
        E = np.empty((nx, n, N), order="F")
        a = [_f(x), _f(ind, np.int32), _f(w), _f(inv_h), _f(Mu), dims, E]
        L.pydyn_hk_expected_dx(nx, N, Ne, n, *[_p(v) for v in a], int(top))
        return E
    Na = N // Ne
    Y = _shock_mean(np.reshape(x, (nx, Ne, Na), order="F"), Mu, 1).reshape(nx, N, order="F")
    E = np.zeros((nx, n, N), order="F")
    stride = np.concatenate([[1], np.cumprod(dims[:-1])]).astype(int)
    e = np.arange(N) % Ne
    for k in range(n):
        for t in range(1 << n):
            lin, c = (ind * stride).sum(1), (1.0 if t >> k & 1 else -1.0) * inv_h[:, k] * (top or n == 1 or w[:, k] != 0)
            for f in range(n):
                hi = t >> f & 1
                lin = lin + hi * stride[f]
                if f != k:
                    c = c * (1 - w[:, f] if hi else w[:, f])
            E[:, k, :] += c * Y[:, np.minimum(lin, Na - 1) * Ne + e]
    return E


def expected_y(idx, beta, y, Mu):
    """``compute_expected_y`` for the corners (idx, beta): E[y(next state)] for the columns of ``y`` (N_om x S)."""
    y = _f(y.reshape(y.shape[0], -1, order="F"))
    N, S = y.shape
    Ne = Mu.shape[0]
    L = lib()
    if L is not None:
        E, Mu = np.empty((N, S), order="F"), _f(Mu)
        L.pydyn_hk_expected_y(N, Ne, S, len(idx) // N, _p(idx), _p(beta), _p(Mu), _p(y), _p(E))
        return E
    Y = np.tensordot(Mu, y.reshape(Ne, -1, order="F"), axes=(1, 0)).reshape(N, S, order="F")
    E = np.zeros((N, S), order="F")
    for j, a, b in _corner_iter(idx, beta, N):
        E[j] += b[:, None] * Y[a * Ne + j % Ne]
    return E


def curly_d(ind, w, inv_h, a_hat, om, Mu, dims, top=False):
    """``compute_curlyDs``: N_om x S, the change of the distribution for the changes ``a_hat`` (N_om x S x n) of the policies of the states."""
    N, n = w.shape
    S, Ne = a_hat.shape[1], Mu.shape[0]
    dims = np.array(dims, np.int32)
    L = lib()
    if L is not None:
        D = np.empty((N, S), order="F")
        a = [_f(ind, np.int32), _f(w), _f(inv_h), _f(a_hat), _f(om).ravel(order="F"), _f(Mu), dims, D]
        L.pydyn_hk_curly_d(N, Ne, n, S, *[_p(v) for v in a], int(top))
        return D
    stride = np.concatenate([[1], np.cumprod(dims[:-1])]).astype(int)
    acc, e, om = np.zeros((N, S)), np.arange(N) % Ne, np.ravel(om, order="F")
    for k in range(n):
        for t in range(1 << n):
            lin, c = (ind * stride).sum(1), (1.0 if t >> k & 1 else -1.0) * inv_h[:, k] * om * (top or n == 1 or w[:, k] != 0)
            for f in range(n):
                hi = t >> f & 1
                lin = lin + hi * stride[f]
                if f != k:
                    c = c * (1 - w[:, f] if hi else w[:, f])
            ok = c != 0
            np.add.at(acc, lin[ok] * Ne + e[ok], c[ok, None] * a_hat[ok, :, k])
    D = np.tensordot(Mu.T, acc.reshape(Ne, -1, order="F"), axes=(1, 0))
    return np.asfortranarray(D.reshape(N, S, order="F"))


def backward(exact, T, lead, cF, x, pol, Mu, Phi_e, Phi_d, st, ix, hist, dist, dims, curlyD, curlyY, top=False):
    """The loop of ``solve.m`` over the news about the inputs (see hank.c): fills ``curlyD`` (T x N_om x N_Y) and ``curlyY`` (T x N_Y x N_Ix).
    ``pol = (idx, beta)`` the corners of the policy grid, ``dist = (ind, w, inv_h)`` of the distribution."""
    no, ny, N = x.shape
    nl, Ne, Nom = len(lead), Mu.shape[0], len(hist)
    lead, st, ix, dims = (np.array(v, np.int32) for v in (lead, st, ix, dims))
    ind, w, inv_h = dist
    x = np.array(x, float, order="F")
    L = lib()
    if L is not None:
        cF, Mu, hist = _f(cF), _f(Mu), _f(hist)
        ind, w, inv_h = _f(ind, np.int32), _f(w), _f(inv_h)
        L.pydyn_hk_backward(1 if exact else 0, T, no, nl, ny, N, Ne, _p(lead), _p(cF), _p(x), len(pol[0]) // N, _p(pol[0]), _p(pol[1]), _p(Mu),
                            *[_p(v) for v in Phi_e], Nom, *([_p(v) for v in Phi_d] if Phi_d else [None] * 3), len(st), _p(st), len(ix), _p(ix),
                            _p(hist), _p(ind), _p(w), _p(inv_h), _p(dims), _p(curlyD), _p(curlyY), int(top))
        return
    from scipy import sparse
    Pd = sparse.csc_array((Phi_d[2], Phi_d[1], Phi_d[0]), shape=(N, Nom)).T if Phi_d else None
    for s in range(T):
        if s:
            E = _shock_mean(x[lead].reshape(nl, ny, Ne, -1, order="F"), Mu, 2).reshape(nl, ny, N, order="F")
            Z = np.zeros((nl, ny, N))
            for j, a, b in _corner_iter(*pol, N):
                Z[:, :, j] += b * E[:, :, a * Ne + j % Ne]
            x = np.einsum("olj,lyj->oyj", cF, Z)
        for y in range(ny):
            X = x[:, y].T if Pd is None else Pd @ x[:, y].T                 # N_om x no
            curlyY[s, y] = hist @ X[:, ix]
            curlyD[s, :, y] = curly_d(ind, w, inv_h, X[:, None, st], hist, Mu, dims, top)[:, 0]


def expectation_products(exact, E, D):
    """``E' * D'`` for E (N_om x m) and D (T x N_om): m x T.  ``exact``: every sum from the first row to the last."""
    L = lib() if exact else None
    if L is not None:
        F = np.empty((E.shape[1], D.shape[0]), order="F")
        E, D = _f(E), _f(D)
        L.pydyn_hk_seq_product(E.shape[0], E.shape[1], E.shape[0], _p(E), D.shape[0], _p(D), _p(F))
        return F
    return (D @ E).T


# ---------------------------------------------------------------------------------------------- steady state
def interpolate(idx, beta, V, N):
    """The policies ``V`` (M x points) at the N points with the corners (idx, beta)."""
    V = _f(V)
    L = lib()
    if L is not None:
        A = np.empty((V.shape[0], N), order="F")
        L.pydyn_hk_interpolate(V.shape[0], N, len(idx) // N, _p(idx), _p(beta), _p(V), _p(A))
        return A
    A = np.zeros((V.shape[0], N), order="F")
    for j, a, b in _corner_iter(idx, beta, N):
        A[:, j] += b * V[:, a]
    return A


def ratios(w):
    """What :func:`forward` multiplies at each corner (hank.c, pydyn_hk_ratios)."""
    L = lib()
    if L is None:
        return None
    w = _f(w)
    r = np.empty(w.shape[0] << w.shape[1])
    L.pydyn_hk_ratios(w.shape[0], w.shape[1], _p(w), _p(r))
    return r


def forward(idx, beta, ratio, Mu, iters, d):
    """``iters`` steps of the distribution ``d`` (changed in place); the largest change in the last step."""
    L = lib()
    N, Ne = len(d), Mu.shape[0]
    if L is not None:
        Mu = _f(Mu)
        return L.pydyn_hk_forward(N, Ne, len(idx) // N, _p(idx), _p(ratio), _p(Mu), iters, _p(d))
    js, rows, vals = zip(*[(j, a * Ne + j % Ne, b) for j, a, b in _corner_iter(idx, beta, N)])
    j, r, v = (np.concatenate(q) for q in (js, rows, vals))
    diff = 0.0
    for _ in range(iters):
        nx = (Mu.T @ np.bincount(r, v * d[j], N).reshape(Ne, -1, order="F")).ravel(order="F")
        diff = float(np.nanmax(np.abs(d - nx)))
        d[:] = nx
    return diff
