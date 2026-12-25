# This file is part of pydyn.
#
# It follows matlab/ms-sbvar/{sbvar,ms_mardd,msstart2,msstart_setup}.m of Dynare 7.2 (Copyright (C) 2011-2026 Dynare Team) and, from
# contrib/ms-sbvar/TZcode/MatlabFiles of Dynare 7.2, fn_calyrqm.m, fn_datana.m, fn_dataext.m, fn_impulse.m, fn_forecast.m, fn_varoots.m,
# fn_gibbsrvar_setup.m and fn_gibbsrvar.m (Copyright (C) 1997-2012 Tao Zha, Daniel Waggoner), all GPL-3.0-or-later, modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The numbers of the ``sbvar`` command: a structural VAR with constant parameters under the prior of Sims and Zha.

``growth_tables`` and ``forecast`` are the data and forecast tables of ``msstart2.m``; ``log_mdd`` is ``ms_mardd.m``, the marginal data density
by Chib's identity with the Gibbs sampler of Waggoner and Zha (2003).  The parts of ``msstart2.m`` that can never run (forecasts
under conditions: the number of conditions is set to 0 there) are not ported."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import octave_la as _ola
from .. import refblas as _rb
from .. import reflapack as _rl
from ..matlab import MatlabError
from ..octave_specfun import gammaln
from ..semistructural.numerics import chol_upper, mul, rsolve, solve
from . import _gibbs
from .numerics import _dot, _log, _mv, _sum, lu_abs_diag, qr_r

LOG_2PI = math.log(2 * math.pi)


# ------------------------------------------------------------------------------------------------ dates and growth rates
def calendar(freq, begin, end):
    """``fn_calyrqm.m``: the (year, subperiod) rows from ``begin`` to ``end``."""
    if begin[0] > end[0]:
        raise MatlabError("Eyrqm(1) must be equal to or greater than Byrqm(1)")
    if begin[0] == end[0] and begin[1] > end[1]:
        raise MatlabError("Eyrqm(2) must be equal to or greater than Byrqm(2) because of the same year")
    n = (end[0] - begin[0]) * freq + end[1] - begin[1] + 1
    t = begin[0] * freq + begin[1] - 1 + np.arange(n)
    return np.column_stack([t // freq, t % freq + 1]).astype(float)


def _row(table, date, name):
    """The row of ``date`` (the first of its year when the subperiod is 0)."""
    at = np.flatnonzero(table[:, 0] == date[0])
    if not at.size or (name == "Byrqm" and date[1] > 0 and date[1] < table[at[0], 1]):
        raise MatlabError(f"{name} is outside the date range indicated by xdatae(:,1:2)!")
    return int(at[0] + (date[1] - table[at[0], 1] if date[1] > 0 else 0))


def between(table, begin, end):
    """``fn_dataext.m``."""
    return table[_row(table, begin, "Byrqm"):_row(table, end, "Eyrqm") + 1]


def growth_tables(table, freq, logs, begin=None, end=None):
    """``fn_datana.m``: ``(annual, by period)`` growth over the same period of the last year, in percent, for the variables ``logs``
    (0-based) and levels times 100 for the others; every row starts with its date (year, subperiod; 0 for annual averages)."""
    if len(table) < 2 * freq:
        raise MatlabError("We need at least two years of xdatae to get annual rates.  Check xdatae!!")
    if begin is None:
        x, first = table, int(table[freq, 0])
    else:
        x, first = between(table, begin, end), begin[0] + 1
    v = x[:, 2:]
    levels = [j for j in range(v.shape[1]) if j not in logs]

    def rates(a, lag):
        g = a[lag:].copy()
        g[:, logs] = 100 * (_exp(a[lag:][:, logs] - a[:-lag][:, logs]) - 1)
        g[:, levels] *= 100
        return g
    years = len(x) // freq
    means = np.stack([np.cumsum(v[i * freq:(i + 1) * freq], axis=0)[-1] / freq for i in range(years)])
    annual = np.column_stack([first + np.arange(years - 1), np.zeros(years - 1), rates(means, 1)])
    return annual, np.column_stack([x[freq:, :2], rates(v, freq)])


def _exp(x):
    return _rl.exp(x) if _rl.exact() else np.exp(x)


# ------------------------------------------------------------------------------------------------ impulse responses and forecasts
def impulse(B, A0inv, nlags, steps):
    """``fn_impulse.m``: ``imf[t, (shock)*nvar + variable]``."""
    n = A0inv.shape[0]
    Ah = B.T
    M = np.zeros((n * (steps + nlags + 1), n))
    M[:n] = A0inv.T
    out = [M[:n].ravel(order="F").copy()]
    for t in range(1, steps):
        m = n * min(t, nlags)
        new = mul(Ah[:, :m], M[:m])
        M[n:n * (t + 1)] = M[:n * t].copy()
        M[:n] = new
        out.append(new.ravel(order="F").copy())
    return np.array(out)


def forecast(B, last, nvar, steps):
    """``fn_forecast.m``: point forecasts from the regressors ``last`` (lags, constant)."""
    x, out = last.copy(), np.zeros((steps, nvar))
    for t in range(steps):
        out[t] = mul(x.reshape(1, -1), B).ravel()
        x[nvar:-1] = x[:-1 - nvar].copy()
        x[:nvar] = out[t]
    return out


def inverse_roots(B, nvar, nlags):
    """``fn_varoots.m``: the eigenvalues of the companion matrix."""
    m = nvar * (nlags - 1)
    A = np.zeros((nvar * nlags, nvar * nlags))
    A[:nvar] = B[:nvar * nlags].T
    A[nvar:, :m] = np.eye(m)
    return np.asarray(_rl.eig(A)) if _rl.exact() else np.linalg.eigvals(A)


# ------------------------------------------------------------------------------------------------ the marginal data density
@dataclass
class Density:
    """The five pieces of Chib's identity and the marginal data density, with the names of ``ms_mardd.m``."""
    vlog_a0p: float
    vlog_Y_a: float
    logMarLHres: float
    vlog_a0_Yao: np.ndarray
    vlog_ap_Ya0: float
    vlogY: float


def _log_abs_det(A):
    d = _ola.det(A) if _rl.exact() else np.linalg.det(A)
    return float(_log(np.array([abs(d)]))[0]) if np.isfinite(d) and d else float(np.linalg.slogdet(A)[1])


def log_mdd(est, rng, ndraws1=1000, ndraws2=10000, log=lambda *_: None):
    """``ms_mardd.m``: the log of the marginal data density at the posterior mode ``est`` (:class:`pydyn.ms_sbvar.numerics.Estimate`).

    Random numbers: for every draw and every equation from ``k`` on, ``randn(n0-1)``, ``randn(fss+1)`` and ``rand(1)``."""
    d, p, A0, Ap = est.data, est.post, est.A0, est.Aplus
    n, fss = d.nvar, d.fss
    if p.Pt is None or not p.Pt:
        raise MatlabError("'H0invtld' undefined (sbvar(no_bayesian_prior): the marginal data density needs the prior)")
    l2pi = float(_log(np.array([2 * math.pi]))[0])
    quad = lambda a, M, b: float(mul(mul(a.reshape(-1, 1), M, ta=True), b.reshape(-1, 1))[0, 0])
    prior = fit = apost = 0.0
    for k in range(n):
        a, f = A0[:, k], Ap[:, k]
        b, g = mul(est.U[k], a[:, None], ta=True).ravel(), mul(est.V[k], f[:, None], ta=True).ravel()
        gbar = _mv(p.Pt[k], b)
        fit -= 0.5 * (quad(a, d.yty, a) - quad(2 * f, d.xty, a) + quad(f, d.xtx, f))
        prior = prior - 0.5 * (b.size + g.size) * l2pi + 0.5 * _log_abs_det(p.H0invt[k]) + 0.5 * _log_abs_det(p.Hpinvt[k]) - \
            0.5 * (quad(b, p.H0invt[k], b) + quad(g - gbar, p.Hpinvt[k], g - gbar))
        t = g - _mv(p.P[k], b)
        apost -= _dot(0.5 * t, _mv(p.Hpinv[k], t))
    log(f"vlog_a0p = {prior:.5g}")
    like = -0.5 * n * fss * l2pi + fss * _log_abs_det(A0) + fit
    ada = _sum(_log(lu_abs_diag(A0)))
    e = mul(d.y, A0) - mul(d.phi, Ap)
    check = 0.0
    for t in range(fss):
        check = check - (0.5 * n) * l2pi + ada - _dot(0.5 * e[t], e[t])
    log(f"vlog_Y_a = {like:.5g}\nlogMarLHres = {check:.5g}")
    dets = 0.0
    for k in range(n):
        dets += 0.5 * _log_abs_det(p.Hpinv[k])
    aplus = -0.5 * sum(v.shape[1] for v in est.V) * l2pi + dets + apost

    Tinv = [chol_upper(H / fss) for H in p.H0inv]
    UT = [rsolve(u, T) for u, T in zip(est.U, Tinv)]
    modes = [mul(est.U[k], A0[:, [k]], ta=True).ravel() for k in range(n)]
    at = np.zeros(n)
    const = [0.5 * (fss + b.size) * float(_log(np.array([float(fss)]))[0]) for b in modes]
    lg = gammaln(0.5 * (fss + 1)) if _rl.exact() else math.lgamma(0.5 * (fss + 1))
    for k in range(n):
        if k == n - 1:
            log("\nThe last(6th) column or equation in A0 with no Gibbs draws")
        v = _gibbs.densities(A0, UT, Tinv[k], modes[k], k, fss, *((ndraws1, ndraws2) if k < n - 1 else (0, 1)), rng, const[k], lg, l2pi, log)
        if k < n - 1:
            top = v.max()
            at[k] = top - float(_log(np.array([float(ndraws2)]))[0]) + float(_log(np.array([_sum(_exp(v - top))]))[0])
        else:
            at[k] = v[0]
    return Density(prior, like, check, at, aplus, prior + like - _sum(at) - aplus)
