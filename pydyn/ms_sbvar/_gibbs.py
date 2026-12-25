# This file is part of pydyn.
#
# It follows contrib/ms-sbvar/TZcode/MatlabFiles/fn_gibbsrvar.m (Copyright (C) 1997-2012 Daniel Waggoner and Tao Zha) and the loop of
# matlab/ms-sbvar/ms_mardd.m (Copyright (C) 2011-2026 Dynare Team) of Dynare 7.2, GPL-3.0-or-later, modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The Gibbs sampler of Waggoner and Zha for the columns of ``A0``, and the conditional density of one column at a given point."""
from __future__ import annotations

import math

import numpy as np

from .. import octave_la as _ola
from .. import refblas as _rb
from .. import reflapack as _rl
from ..semistructural.numerics import mul, solve
from .numerics import EPS, _dot, _log, _mv, qr_r

BUFFER = 1000


def _direction(A0, i):
    """The vector orthogonal to the other columns of ``A0`` (section 4.3 of the paper), not normalised."""
    X = A0.copy()
    X[:, i] = 0.0
    n = len(X)
    if _rl.exact():
        LU = np.asarray(_rl._getrf(X.T)[0])
    else:
        from scipy.linalg import lapack
        LU = lapack.dgetrf(X.T)[0]
    small = np.flatnonzero(np.abs(np.diag(LU)) < EPS)
    if not small.size:
        raise FloatingPointError("fn_gibbsrvar: the other columns of A0 leave no direction")
    j = int(small[0])
    w = np.zeros(n)
    w[j] = 1.0
    if j:
        U = np.triu(LU[:j, :j])
        w[:j] = np.asarray(solve(-U, LU[:j, [j]])).ravel()
    return w


def _basis(w1):
    """``[W, ~] = qr(w1)``."""
    return np.asarray(_rl.qr_q(w1[:, None])) if _rl.exact() else np.linalg.qr(w1[:, None], mode="complete")[0]


def sweep(A0, UT, fss, first, rng):
    """``[A0, W] = fn_gibbsrvar(A0, UT, nvar, fss, n0, first:nvar)``: new draws of the columns from ``first`` on, and ``W`` of column ``first``."""
    A0, sd, keep = A0.copy(), math.sqrt(1 / fss), None
    for i in range(first, len(UT)):
        w0 = mul(UT[i], _direction(A0, i)[:, None], ta=True).ravel()
        W = _basis(w0 / math.sqrt(_rb.sum_sq_indexed(w0)))
        q = w0.size
        beta = np.zeros(q)
        if q > 1:
            beta[1:] = sd * rng.randn(q - 1)
        r = sd * rng.randn(int(fss) + 1)
        size = math.sqrt(_dot(r, r, same=True))
        beta[0] = size if rng.rand() < 0.5 else -size
        A0[:, i] = _mv(UT[i], _mv(W, beta))
        keep = W if i == first else keep
    return A0, keep


def density(W, Tinv, b, fss, const, lg, l2pi):
    """The log of ``p(a_k | Y, a_others)`` at the free parameters ``b`` (p. 71 of Zha's note "Forecast (II)")."""
    V = np.asarray(solve(Tinv, W))
    beta = np.asarray(solve(V, b[:, None])).ravel()
    R = qr_r(V.T)
    det = _ola.det(V) if _rl.exact() else np.linalg.det(V)
    x = _rl.mldivide(R, _rl.mldivide(R, b, trans=True)) if _rl.exact() else solve(R, solve(R.T, b[:, None])).ravel()
    lo = lambda v: float(_log(np.array([abs(float(v))]))[0])
    return const - lo(det) - 0.5 * (b.size - 1) * l2pi - 0.5 * (fss + 1) * lo(2.0) - lg + fss * lo(beta[0]) - _dot(0.5 * fss * b, x)


class _Feed:
    """The random numbers of a block that was drawn ahead, then those of the generator: what the Python loop goes on with after the kernel."""

    def __init__(self, normals, uniforms, rng):
        self.z, self.u, self.rng = normals, uniforms, rng

    def randn(self, n):
        if not self.z.size:
            return self.rng.randn(n)
        out, self.z = self.z[:n], self.z[n:]
        return out

    def rand(self):
        if not self.u.size:
            return self.rng.rand()
        out, self.u = float(self.u[0]), self.u[1:]
        return out


def _compiled(A0, UT, Tinv, b, k, fss, burn, total, rng, consts, out, tick):
    """The sweeps through the kernel, in blocks: ``(A0, sweeps done, generator for the rest)``."""
    from .. import _ckernel
    if not _rl.available():
        return A0, 0, rng
    q = np.array([u.shape[1] for u in UT], dtype=np.int32)
    flat = np.concatenate([np.asarray(u, float).ravel(order="F") for u in UT])
    A, T, b = np.array(A0, order="F"), np.array(Tinv, order="F"), np.array(b, float)
    per = int(sum(int(v) + int(fss) for v in q[k:]))
    done, block = 0, max(1, min(BUFFER, 4_000_000 // per))
    while done < total:
        m = min(block, total - done, burn - done if done < burn else total)
        z, u = rng.randn(m * per), rng.rand(m * (len(UT) - k))
        at = max(done - burn, 0)
        ran = _ckernel.ms_gibbs(_rl._LIBS[1], k, int(fss), q, flat, T, b, A, m, m if done < burn else 0, z, u, out[at:], consts)
        if ran is None or ran < m:
            ran = ran or 0
            tick(done, done + ran)
            return np.array(A), done + ran, _Feed(z[ran * per:], u[ran * (len(UT) - k):], rng)
        tick(done, done + m)
        done += m
    return np.array(A), done, rng


def densities(A0, UT, Tinv, b, k, fss, burn, draws, rng, const, lg, l2pi, log):
    """Column ``k`` of ``ms_mardd.m``: ``burn`` draws thrown away, then the density at ``b`` after each of ``draws`` more."""
    out, total = np.zeros(draws), burn + draws

    def tick(a, z):
        for i in range(a, z) if burn else ():
            j, what = (i + 1, "1st tossed-away") if i < burn else (i + 1 - burn, "usable")
            if j % BUFFER == 0:
                log(f"\nThe {k + 1}th column or equation in A0 with {j} {what} draws in Gibbs")
    lo2 = float(_log(np.array([2.0]))[0])
    A0, done, rng = _compiled(A0, UT, Tinv, b, k, fss, burn, total, rng, np.array([const, lo2, lg, l2pi]), out, tick)
    for i in range(done, total):                                    # without the kernel, or what it left
        A0, W = sweep(A0, UT, fss, k, rng)
        if i >= burn:
            out[i - burn] = density(W, Tinv, b, fss, const, lg, l2pi)
        tick(i, i + 1)
    return out
