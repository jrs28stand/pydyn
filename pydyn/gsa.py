# This file is part of pydyn.
#
# It follows matlab/+gsa/*.m of Dynare 7.2 (Copyright (C) 2012-2016 European Commission, Copyright (C) 2012-2025 Dynare Team,
# GPL-3.0-or-later; written by Marco Ratto, Joint Research Centre), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The numerical functions of Dynare's global sensitivity analysis toolbox (``matlab/+gsa``).

==============================  =====================================================================================
here                            m-file
==============================  =====================================================================================
``smirnov_test``                ``smirnov_test.m`` (two-sample Kolmogorov-Smirnov test, two-sided and one-sided)
``correlations``                the ``corrcoef`` call of ``stability_mapping_bivariate.m``
``univariate``                  ``stability_mapping_univariate.m`` without its figure (no caller of Dynare 7.2 asks for it)
``sampling_function``           ``Sampling_Function_2.m`` (Morris design)
``morris_measures``             ``Morris_Measure_Groups.m`` without groups (Dynare never passes any)
``PriorInverse``                ``prior_draw.m`` (uniform numbers into draws of the truncated priors)
``teff``                        ``teff.m``
``standardize_columns``         ``standardize_columns.m``
``boxplot_lines``               ``boxplot.m`` (the statistics and the coordinates of its lines)
``cumplot_xy``                  ``cumplot.m``
``axis_limits``                 the automatic axis limits that ``a = axis`` returns in Octave (``graphics.cc``)
==============================  =====================================================================================

``tcrit.m`` is called by no code of Dynare 7.2.  ``priorcdf.m``, ``log_transform.m`` and ``skewness.m`` serve only the ANOVA mapping of
``reduced_form_mapping.m``, which needs the external SS-ANOVA-R toolbox and stops without it (:mod:`pydyn.results_gsa`).
The commands (files, figures, tables, draws) are in :mod:`pydyn.results_gsa`."""
from __future__ import annotations

import math

import numpy as np

from . import reflapack as _rl

__all__ = ["smirnov_test", "univariate", "correlations", "sampling_function", "morris_measures", "PriorInverse", "teff",
           "standardize_columns", "boxplot_lines", "cumplot_xy", "axis_limits", "octave_sort"]


# ======================================================================================= Octave's sort and range
def octave_sort(x):
    """``[y, i] = sort(x)`` of a vector as Octave does it: a stable sort, NaN last; complex numbers by modulus, then by argument."""
    x = np.asarray(x)
    if np.iscomplexobj(x) and np.any(x.imag != 0):
        nan = np.isnan(x.real) | np.isnan(x.imag)
        with np.errstate(invalid="ignore"):
            i = np.lexsort((np.angle(x), np.abs(x), nan))
        return x[i], i
    x = np.real(x)
    i = np.argsort(x, kind="stable")
    return x[i], i


# ======================================================================================= Kolmogorov-Smirnov
def _ks_statistics(x1, x2):
    """The largest differences of the two empirical distribution functions at the pooled points: ``(max |F1 - F2|, max (F1 - F2),
    max (F2 - F1))``, as smirnov_test.m takes them (at duplicated points only the last of the equal bins holds the count)."""
    n1, n2 = x1.size, x2.size
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan, np.nan
    edges = np.concatenate([[-np.inf], np.sort(np.concatenate([x1, x2]), kind="stable"), [np.inf]])
    # histc: the bin of x is the last edge that is <= x
    c1 = np.bincount(np.searchsorted(edges, x1, "right") - 1, minlength=edges.size)
    c2 = np.bincount(np.searchsorted(edges, x2, "right") - 1, minlength=edges.size)
    f1, f2 = np.cumsum(c1)[:-1] / n1, np.cumsum(c2)[:-1] / n2
    d = f1 - f2
    hi, lo = float(d.max()), float(d.min())
    return max(hi, -lo), hi, -lo if lo else 0.0


_J = [float(j) for j in range(1, 102)]


def _ks_probability(d, n1, n2, iflag=0):
    n = n1 * n2 / (n1 + n2) if n1 + n2 else np.nan
    with np.errstate(all="ignore"):
        lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d if n and n == n else np.nan
    lam = lam if lam > 0 else 0.0                                # max(NaN, 0) is 0 in Octave
    if iflag:
        return math.exp(-2 * lam * lam)
    s = 0.0
    for j in _J:
        t = math.exp(-2 * lam * lam * (j * j))
        if t == 0.0:
            break
        s = s + t if j % 2 else s - t
    return min(1.0, max(2 * s, 0.0))


def smirnov_test(x1, x2, alpha=0.05, iflag=0):
    """``[H, prob, d] = smirnov_test(x1, x2, alpha, iflag)``: ``H`` true where the test rejects that the two samples come from the
    same distribution; ``iflag`` 0 two-sided, 1 for F1 > F2, -1 for F2 > F1 (the statistics' names of the m-file)."""
    x1, x2 = np.ravel(np.asarray(x1, float)), np.ravel(np.asarray(x2, float))
    d, up, down = _ks_statistics(x1, x2)
    d = {0: d, 1: up, -1: down}[int(iflag)]
    prob = _ks_probability(d, x1.size, x2.size, int(iflag))
    return bool(alpha >= prob), prob, d


def univariate(lpmat, ibeha, inobeha):
    """``[proba, dproba] = stability_mapping_univariate(lpmat, ibehaviour, inonbehaviour, ...)`` with ``iplot = 0``: the p-value and the
    statistic of the two-sided test between the two sub-samples, for every column."""
    lpmat = np.asarray(lpmat, float)
    a, b = lpmat[ibeha], lpmat[inobeha]
    proba, dproba = np.full(lpmat.shape[1], np.nan), np.full(lpmat.shape[1], np.nan)
    for j in range(lpmat.shape[1]):
        _, proba[j], dproba[j] = smirnov_test(a[:, j], b[:, j])
    return proba, dproba


def correlations(x):
    """``[r, p] = corrcoef(x)`` (Octave: Student's t with n - 2 degrees of freedom, ``p = 2 min(F(t), 1 - F(t))``)."""
    from scipy import special
    x = np.asarray(x, float)
    m, n = x.shape
    with np.errstate(all="ignore"):
        xc = x - x.sum(axis=0) / m
        c = xc.T @ xc / (m - 1)
        s = np.sqrt((xc * xc).sum(axis=0) / (m - 1))
        r = c / np.outer(s, s)
        df = m - 2
        t = np.sqrt(df) * r / np.sqrt(1 - r * r)
        cdf = special.stdtr(df, t) if df > 0 else np.full_like(t, np.nan)
        p = 2 * np.minimum(cdf, 1 - cdf)
    np.fill_diagonal(r, 1.0)
    np.fill_diagonal(p, 1.0)
    return r, p


# ======================================================================================= Morris design and measures
def sampling_function(p, k, r, rng):
    """``Sampling_Function_2(p, k, r, ones(k,1), zeros(k,1), [])``: ``r`` trajectories of ``k + 1`` points on the ``p``-level grid of
    the unit cube, in each of which every factor changes once by ``p/(2p-2)``.  ``rng`` supplies ``rand(k,1)`` (directions),
    ``randperm(k)`` (order) and ``rand(k,1)`` (starting levels), in this order for each trajectory."""
    from .posterior import _octave_range
    p, k, r = float(p), int(k), int(r)
    delta = p / (2 * p - 2)
    levels = np.asarray(_octave_range(0.0, 1 / (p - 1), 1 - delta), float)
    grid = np.asarray(_octave_range(0.0, 1 / levels.size, 1.0), float)
    b = np.tril(np.ones((k + 1, k)), -1)                         # B(1:j, j) = 0
    out = np.empty((r * (k + 1), k))
    for i in range(r):
        sign = np.where(np.reshape(rng.rand((k, 1)), k) < 0.5, -1.0, 1.0)
        perm = np.asarray(rng.randperm(k), int).ravel()                 # from 0
        aux = delta * 0.5 * ((2 * b - 1) * sign + 1)
        v = np.reshape(rng.rand((k, 1)), k)
        x0 = levels[np.searchsorted(grid, v, "left") - 1]        # the last level of the grid below v
        out[i * (k + 1):(i + 1) * (k + 1)] = (x0 + aux)[:, perm]
    return out


def morris_measures(sample, output, p):
    """``[~, OutMatrix] = Morris_Measure_Groups(npar, sample, output(:, j), p)`` for every column of ``output``: an array
    (npar, 3, columns) with the mean of the absolute elementary effects, their mean and the standard error of the mean.  Points
    without an output (NaN, the model has no solution) leave their effects out."""
    from .matlab import MatlabError
    sample, output = np.asarray(sample, float), np.asarray(output, float)
    if output.ndim == 1:
        output = output[:, None]
    k = sample.shape[1]
    delt = p / (2 * p - 2)
    r = int(sample.shape[0] // (k + 1))
    ncol = output.shape[1]
    s_abs, s_mu, count = np.zeros((k, ncol)), np.zeros((k, ncol)), np.zeros((k, ncol))
    effects = np.full((r, k, ncol), np.nan)
    for i in range(r):
        rows = slice(i * (k + 1), (i + 1) * (k + 1))
        step = np.diff(sample[rows], axis=0)
        moved = step != 0
        n = moved.sum(axis=1)
        if np.any(n != 1):                                       # not a Morris sample
            raise MatlabError(f"=: nonconformant arguments (op1 is 1x1, op2 is 1x{int(n[n != 1][0])})")
        factor = np.argmax(moved, axis=1)
        y = output[rows]
        up = step[np.arange(k), factor] > 0
        e = np.where(up[:, None], y[1:] - y[:-1], y[:-1] - y[1:]) / delt
        effects[i, factor] = e
        ok = ~np.isnan(effects[i])
        v = np.where(ok, effects[i], 0.0)
        s_abs += np.abs(v)
        s_mu += v
        count += ok
    with np.errstate(all="ignore"):
        absmu, mu = s_abs / count, s_mu / count
        acc = np.zeros((k, ncol))
        denom = count * (count - 1)
        for i in range(r):
            d = effects[i] - mu
            acc += np.where(np.isnan(effects[i]), 0.0, d * d / denom)
        acc = np.where(count == 0, 0.0, acc)                     # sum over nothing
        absmu, mu = np.where(count == 0, np.nan, absmu), np.where(count == 0, np.nan, mu)
        from . import reflapack as _rl
        if _rl.exact():                                          # x.^0.5 is pow(), not sqrt()
            from .octave_specfun import _pow
            sd = np.array([_pow(v, 0.5) for v in acc.ravel()]).reshape(acc.shape)
        else:
            sd = np.sqrt(acc)
    return np.stack([absmu, mu, sd], axis=1)


# ======================================================================================= draws from the truncated priors
class PriorInverse:
    """``prior_draw.m``: ``PriorInverse(prior, lb, ub)`` is the call with ``init = 1`` (``lb``, ``ub`` the prior bounds with
    ``options_.prior_trunc`` within the declared bounds), calling it with a matrix of uniform numbers (draws x parameters) gives
    the draws: the inverse distribution functions on the part of the unit interval within the bounds."""

    def __init__(self, prior, lb, ub):
        self.prior = prior
        n = len(prior)
        self.lcum, self.ucum = np.zeros(n), np.ones(n)
        self.p3, self.p4 = np.array(prior.p3, float), np.array(prior.p4, float)
        F = _cdfs()
        for i in range(n):
            sh, p3, p4, p6, p7 = int(prior.shape[i]), self.p3[i], self.p4[i], float(prior.p6[i]), float(prior.p7[i])
            a, b = float(lb[i]), float(ub[i])
            if sh == 1:
                self.lcum[i], self.ucum[i] = F.beta((a - p3) / (p4 - p3), p6, p7), F.beta((b - p3) / (p4 - p3), p6, p7)
            elif sh == 2:
                self.lcum[i], self.ucum[i] = F.gamma(a - p3, p6, p7), F.gamma(b - p3, p6, p7)
            elif sh == 3:
                self.lcum[i] = 0.5 * math.erfc(-(a - p6) / p7 / math.sqrt(2))
                self.ucum[i] = 0.5 * math.erfc(-(b - p6) / p7 / math.sqrt(2))
            elif sh == 4:
                self.lcum[i] = F.gamma(_div(1.0, (b - p3) * (b - p3)), p7 / 2, 2 / p6)
                self.ucum[i] = F.gamma(_div(1.0, (a - p3) * (a - p3)), p7 / 2, 2 / p6)
            elif sh == 5:
                self.p4[i], self.p3[i] = min(p4, b), max(p3, a)
            elif sh == 6:
                self.lcum[i] = F.gamma(_div(1.0, b - p3), p7 / 2, 2 / p6)
                self.ucum[i] = F.gamma(_div(1.0, a - p3), p7 / 2, 2 / p6)
            elif sh == 8:
                self.lcum[i], self.ucum[i] = F.weibull(a - p3, p7, p6), F.weibull(b - p3, p7, p6)

    def __call__(self, u):
        F = _cdfs()
        out = np.full(np.shape(u), np.nan)
        for i in range(len(self.prior)):
            sh, p3, p4, p6, p7 = int(self.prior.shape[i]), self.p3[i], self.p4[i], float(self.prior.p6[i]), float(self.prior.p7[i])
            r = u[:, i] * (self.ucum[i] - self.lcum[i]) + self.lcum[i]
            with np.errstate(all="ignore"):
                if sh == 5:
                    out[:, i] = r * (p4 - p3) + p3
                elif sh == 3:
                    out[:, i] = F.norminv(r, p6, p7)
                elif sh == 2:
                    out[:, i] = F.gaminv(r, p6, p7) + p3
                elif sh == 1:
                    out[:, i] = F.betainv(r, p6, p7) * (p4 - p3) + p3
                elif sh == 4:
                    out[:, i] = np.sqrt(1 / F.gaminv(r, p7 / 2, 2 / p6)) + p3
                elif sh == 6:
                    out[:, i] = 1 / F.gaminv(r, p7 / 2, 2 / p6) + p3
                elif sh == 8:
                    out[:, i] = F.wblinv(r, p7, p6) + p3
        return out


def _div(a, b):
    return a / b if b else math.copysign(math.inf, a)


class _OctaveCdf:
    """The distribution functions of Octave 8.4 and its statistics package 1.6.3, bit for bit (Octave mode)."""

    @staticmethod
    def beta(x, a, b):
        from . import octave_specfun as sf
        return float(sf.betainc(x, a, b))

    @staticmethod
    def gamma(x, a, b):
        from . import octave_specfun as sf
        return float(sf.gammainc(max(x, 0.0) / b, a))

    @staticmethod
    def weibull(x, lam, k):
        from . import octave_specfun as sf
        return float(-sf._expm1(-sf._pow(max(x, 0.0) / lam, k)))

    @staticmethod
    def _each(name, r, a, b):
        from . import octave_specfun as sf
        f = getattr(sf, name)
        return np.array([float(f(float(v), a, b)) for v in r])

    def norminv(self, r, a, b):
        return self._each("norminv", r, a, b)

    @staticmethod
    def gaminv(r, a, b):
        from . import octave_specfun as sf
        return np.array(sf.gaminv_vector(r, a, b))

    @staticmethod
    def betainv(r, a, b):
        from . import octave_specfun as sf
        return np.array(sf.betainv_vector(r, a, b))

    def wblinv(self, r, a, b):
        return self._each("wblinv", r, a, b)


class _ScipyCdf:
    """The same functions from scipy.special (default mode)."""

    @staticmethod
    def beta(x, a, b):
        from scipy import special
        return float(special.betainc(a, b, x))

    @staticmethod
    def gamma(x, a, b):
        from scipy import special
        return float(special.gammainc(a, max(x, 0.0) / b))

    @staticmethod
    def weibull(x, lam, k):
        return float(-np.expm1(-(max(x, 0.0) / lam) ** k))

    @staticmethod
    def norminv(r, a, b):
        from scipy import special
        return special.ndtri(r) * b + a

    @staticmethod
    def gaminv(r, a, b):
        from scipy import special
        return special.gammaincinv(a, r) * b

    @staticmethod
    def betainv(r, a, b):
        from scipy import special
        return special.betaincinv(a, b, r)

    @staticmethod
    def wblinv(r, lam, k):
        return lam * (-np.log1p(-r)) ** (1 / k)


def _cdfs():
    return _OctaveCdf() if _rl.exact() else _ScipyCdf()


# ======================================================================================= small helpers of the m-files
def teff(T, Nsam, istable):
    """``[yt, j0, ir, ic] = teff(T, Nsam, istable)``: the entries of the stacked matrices ``T`` (last dimension: the stable draws)
    that vary over the draws, one column each (NaN for the draws that are not stable).  ``istable``: 0-based; ``ir``, ``ic`` 1-based
    as Dynare stores them (``ic`` None for a two-dimensional ``T``)."""
    T = np.asarray(T, float)
    if T.shape[-1] == 0:
        return np.zeros((Nsam, 0)), 0, np.zeros(0), np.zeros(0)
    with np.errstate(invalid="ignore"):
        varies = np.fmax.reduce(T, axis=-1) - np.fmin.reduce(T, axis=-1) > 1e-8
    if T.ndim == 3:
        ic, ir = np.nonzero(varies.T)                            # find(): column by column
        y = T[ir, ic]
    else:
        ir = np.flatnonzero(varies)
        ic, y = None, T[ir]
    yt = np.full((Nsam, ir.size), np.nan)
    yt[istable] = y.T
    return yt, ir.size, ir + 1.0, None if ic is None else ic + 1.0


def standardize_columns(x):
    """``y = standardize_columns(x)`` of one column: ``(x - mean) / std`` over the values that are not NaN."""
    x = np.asarray(x, float)
    ok = x[~np.isnan(x)]
    n = ok.size
    if n == 0:
        return np.full(x.shape, np.nan)
    from .refblas import seqsum
    total = seqsum if _rl.exact() else np.sum
    m = total(ok) / n
    d = ok - m
    s = math.sqrt(total(d * d) / (n - 1)) if n > 1 else 0.0
    with np.errstate(all="ignore"):
        return (x - m) / s


def _prctile(x, p):
    """``myprctilecol`` of boxplot.m for one column with at least two values."""
    m = x.size
    q = np.concatenate([[0.0], 100 * (np.arange(m) + 0.5) / m, [100.0]])
    xx = np.concatenate([[x.min()], np.sort(x), [x.max()]])
    k = min(max(int(np.searchsorted(q, p, "right")) - 1, 0), m)
    return float((xx[k + 1] - xx[k]) / (q[k + 1] - q[k]) * (p - q[k]) + xx[k])


def boxplot_lines(data, maxwhisker=1.5):
    """``boxplot(data, [], symbol, [], maxwhisker)``: a dict with the coordinates of the lines it plots (``quartile``, ``whisker``,
    ``cap``, ``median``: x and y matrices, one line per column; ``outliers``, ``outliers2``: vectors), the statistics ``s`` (7 x
    columns: minimum, quartiles, maximum, notch) and the axis limits ``xlim`` and ``ylim``."""
    data = np.asarray(data, float)
    nc = data.shape[1]
    s, box = np.zeros((7, nc)), np.zeros(nc)
    col = np.arange(1, nc + 1, dtype=float)
    wx, wy = np.tile(np.concatenate([col, col]), (2, 1)), np.zeros((2, 2 * nc))
    o1, o2 = ([], []), ([], [])
    for i in range(nc):
        c = data[:, i]
        c = c[~np.isnan(c)]
        box[i] = nd = c.size
        if nd > 1:
            s[0, i], s[4, i] = c.min(), c.max()
            s[1, i], s[2, i], s[3, i] = (_prctile(c, q) for q in (25.0, 50.0, 75.0))
            est = 1.57 * (s[3, i] - s[1, i]) / math.sqrt(nd)
            s[5, i], s[6, i] = max(s[2, i] - est, s[1, i]), min(s[2, i] + est, s[3, i])
            iqr = maxwhisker * (s[3, i] - s[1, i])
            q1, q3 = s[1, i], s[3, i]
            wy[:, i] = c[c >= q1 - iqr].min(), q1
            wy[:, nc + i] = c[c <= q3 + iqr].max(), q3
            a = c[((c < q1 - iqr) & (c >= q1 - 2 * iqr)) | ((c > q3 + iqr) & (c <= q3 + 2 * iqr))]
            b = c[(c < q1 - 2 * iqr) | (c > q3 + 2 * iqr)]
            for o, v in ((o1, a), (o2, b)):
                o[0].extend([i + 1.0] * v.size)
                o[1].extend(v)
        elif nd == 1:
            s[:, i] = c
            o1[0].append(i + 1.0)
            o1[1].append(float(c[0]))
        else:
            s[:, i] = np.nan
    keep = box > 1
    with np.errstate(all="ignore"):
        box = box * 0.23 / box.max() if nc else box
    shape = np.array([-1, -1, -1, 1, 1, 1, 1, 1, -1, -1, -1.0])
    qx = col + shape[:, None] * box
    qy = s[[2, 6, 3, 3, 6, 2, 5, 1, 1, 5, 2]]
    mx, my = col + np.array([[-1.0], [1.0]]) * box, s[[2, 2]]
    k2 = np.concatenate([keep, keep])
    wx, wy = wx[:, k2], wy[:, k2]
    lo, hi = np.fmin.reduce(data, axis=None, initial=np.inf), np.fmax.reduce(data, axis=None, initial=-np.inf)
    if not np.any(~np.isnan(data)):
        lo = hi = 0.0
    eps = np.finfo(float).eps
    return {"s": s, "quartile": (qx[:, keep], qy[:, keep]), "whisker": (wx, wy),
            "cap": (wx + np.array([[-0.05], [0.05]]), wy[[0, 0]]), "median": (mx[:, keep], my[:, keep]),
            "outliers": (np.array(o1[0]), np.array(o1[1])), "outliers2": (np.array(o2[0]), np.array(o2[1])),
            "xlim": (0.5, nc + 0.5), "ylim": (lo - (hi - lo) * 0.05 - eps, hi + (hi - lo) * 0.05 + eps)}


def cumplot_xy(x):
    """``cumplot(x)``: the points of the empirical distribution function that ``stairs`` draws."""
    x = np.ravel(np.asarray(x, float))
    n = x.size
    with np.errstate(all="ignore"):
        y = np.concatenate([np.arange(n + 1, dtype=float), [float(n)]]) / n if n else np.full(2, np.nan)
    return np.concatenate([[-np.inf], np.sort(x, kind="stable"), [np.inf]]), y


def _tick_separation(lo, hi):
    """``axes::properties::calc_tick_sep`` of Octave's graphics.cc (five intervals)."""
    ticks = (hi - lo) / 5
    if ticks == 0:
        return 0.0
    n = math.floor(math.log10(abs(ticks)))
    a = ticks / 10.0 ** n
    a = 1.0 if a < math.sqrt(2) else 2.0 if a < math.sqrt(10) else 5.0 if a < math.sqrt(50) else 10.0
    return a * 10.0 ** n


def axis_limits(values):
    """The automatic limits of an axis that shows ``values`` (linear axis; infinite and missing values are left out). Octave
    rounds twice: ``get_axis_limits`` rounds the range of the data, and ``calc_ticks_and_lims`` rounds the result once more."""
    v = np.ravel(np.asarray(values, float))
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = float(v.min()), float(v.max())
    root = math.sqrt(np.finfo(float).eps)
    if lo == 0 and hi == 0:
        lo, hi = -1.0, 1.0
    elif abs(lo - hi) < root:                                    # one point only
        lo -= 0.1 * abs(lo)
        hi += 0.1 * abs(hi)
    for _ in range(2):
        sep = _tick_separation(lo, hi)
        lo, hi = min(sep * math.floor(lo / sep), lo), max(sep * math.ceil(hi / sep), hi)
    return lo, hi
