# This file is part of pydyn.
#
# It follows matlab/@dprior/draw.m and matlab/estimation/prior_sampler.m of Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team,
# GPL-3.0-or-later) and the gamrnd, betarnd and wblrnd of Octave's statistics package 1.6.3 (Copyright (C) 2018-2022 Octave
# project developers, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Prior draws and Dynare's ``prior_sampler``.

:func:`draw` is ``@dprior/draw.m``: uniform priors from ``rand``, normal priors from ``randn`` (Octave's streams, as the rest of
pydyn), gamma, beta, inverse gamma and Weibull priors from :func:`gamrnd`, :func:`betarnd` and :func:`wblrnd` with the call shapes
of Octave's statistics package, which reach ``randg`` / ``rande`` as :func:`pydyn.replay.randg` / :func:`pydyn.replay.rande`:
Octave does not seed those, so a Dynare run cannot be repeated; with a recording activated (``pydyn.replay``) the numbers are the
ones of a recorded Octave run.

:func:`classify` and :class:`Shares` are the counters of ``prior_sampler.m``; :func:`recursive_prior_moments` its recursion."""
from __future__ import annotations

import numpy as np

from . import replay


def gamrnd(k, theta):
    """``gamrnd(k, theta)`` of Octave's statistics package for column vectors (or scalars) ``k`` and ``theta``."""
    k = np.asarray(k, float).reshape(-1, 1)
    theta = np.asarray(theta, float).reshape(-1, 1)
    if k.size == 1 and theta.size == 1:
        if 0 < k[0, 0] < np.inf and 0 < theta[0, 0] < np.inf:
            return theta * replay.randg(k, (1, 1), "double")
        return np.full((1, 1), np.nan)
    r = np.full(k.shape, np.nan)
    valid = (k > 0) & (k < np.inf) & (theta > 0) & (theta < np.inf)
    g = replay.randg(k[valid].reshape(-1, 1), None, "double")
    r[valid] = theta[valid] * g.ravel(order="F")
    return r


def betarnd(a, b):
    """``betarnd(a, b)`` of Octave's statistics package: two ``randg`` calls (``a`` first)."""
    a = np.asarray(a, float).reshape(-1, 1)
    b = np.asarray(b, float).reshape(-1, 1)
    if a.size == 1 and b.size == 1:
        if 0 < a[0, 0] < np.inf and 0 < b[0, 0] < np.inf:
            tmpr = replay.randg(a, (1, 1), "double")
            return tmpr / (tmpr + replay.randg(b, (1, 1), "double"))
        return np.full((1, 1), np.nan)
    r = np.full(a.shape, np.nan)
    k = (a > 0) & (a < np.inf) & (b > 0) & (b < np.inf)
    tmpr = replay.randg(a[k].reshape(-1, 1), None, "double")
    other = replay.randg(b[k].reshape(-1, 1), None, "double")
    r[k] = (tmpr / (tmpr + other)).ravel(order="F")
    return r


def _pow(x, y):
    """``x .^ y``: the C library's ``pow`` in Octave mode (numpy's can differ in the last bit)."""
    from . import reflapack
    if not reflapack.exact():
        return x ** y
    from .octave_specfun import _pow as cpow
    x, y = np.broadcast_arrays(x, y)
    return np.array([cpow(a, b) for a, b in zip(x.ravel(), y.ravel())]).reshape(x.shape)


def wblrnd(lam, k):
    """``wblrnd(lambda, k)`` of Octave's statistics package (scale ``lambda``, shape ``k``), from ``rande``."""
    lam = np.asarray(lam, float).reshape(-1, 1)
    k = np.asarray(k, float).reshape(-1, 1)
    if lam.size == 1 and k.size == 1:
        if 0 < lam[0, 0] < np.inf and 0 < k[0, 0] < np.inf:
            return lam * _pow(replay.rande((1, 1), "double"), 1.0 / k)
        return np.full((1, 1), np.nan)
    with np.errstate(all="ignore"):
        r = lam * _pow(replay.rande(lam.shape, "double"), 1.0 / k)
    r[(lam <= 0) | (lam == np.inf) | (k <= 0) | (k == np.inf)] = np.nan
    return r


def draw(prior, lb, ub, r) -> np.ndarray:
    """One draw of ``@dprior/draw.m`` (priors truncated to ``[lb, ub]``); ``r`` has ``rand(n)`` and ``randn(n)``."""
    sh = np.asarray(prior.shape)
    p3, p4, p6, p7 = prior.p3, prior.p4, prior.p6, prior.p7
    p = np.full(len(sh), np.nan)

    def oob(idx):
        return np.flatnonzero((p[idx] > ub[idx]) | (p[idx] < lb[idx]))

    idx = np.flatnonzero(sh == 5)
    if idx.size:
        make = lambda: np.ravel(r.rand(idx.size)) * (p4[idx] - p3[idx]) + p3[idx]
        p[idx] = make()
        while oob(idx).size:
            p[idx] = make()
    idx = np.flatnonzero(sh == 3)
    if idx.size:
        p[idx] = np.ravel(r.randn(idx.size)) * p7[idx] + p6[idx]
        bad = oob(idx)
        while bad.size:
            j = idx[bad]
            p[j] = np.ravel(r.randn(j.size)) * p7[j] + p6[j]
            bad = oob(idx)
    makers = {
        2: lambda j: gamrnd(p6[j], p7[j]).ravel(order="F") + p3[j],
        1: lambda j: (p4[j] - p3[j]) * betarnd(p6[j], p7[j]).ravel(order="F") + p3[j],
        4: lambda j: np.sqrt(1.0 / gamrnd(p7[j] / 2, 2.0 / p6[j]).ravel(order="F")) + p3[j],
        6: lambda j: 1.0 / gamrnd(p7[j] / 2, 2.0 / p6[j]).ravel(order="F") + p3[j],
        8: lambda j: wblrnd(p7[j], p6[j]).ravel(order="F") + p3[j],
    }
    for code in (2, 1, 4, 6, 8):                              # the order of draw.m
        idx = np.flatnonzero(sh == code)
        if not idx.size:
            continue
        with np.errstate(all="ignore"):
            p[idx] = makers[code](idx)
            bad = oob(idx)
            while bad.size:
                j = idx[bad]
                p[j] = makers[code](j)
                bad = oob(idx)
    return p


#: ``INFO(1)`` of the draws and the counter of ``prior_sampler.m`` they go to
COUNTERS = {0: None, 1: "static_undefined", 2: "dll", 3: "bk_unstability", 4: "bk_indeterminacy", 5: "bk_singularity",
            6: "complex_jacobian", 19: "steadystate_file_exit", 20: "no_steadystate", 21: "complex_steadystate",
            22: "nan_steadystate", 23: "complex_params", 24: "nan_params", 26: "nonpositive_steadystate",
            49: "endogenous_prior_violation"}


class Shares:
    """The counters of ``prior_sampler.m`` and ``results.*`` it builds from them."""

    def __init__(self):
        self.count = {name: 0 for name in COUNTERS.values() if name}
        self.unknown = 0
        self.loop = 0

    def add(self, info):
        self.loop += 1
        if info == 0:
            return
        name = COUNTERS.get(int(info))
        if name is None:
            self.unknown += 1
        else:
            self.count[name] += 1

    def results(self, mean, variance):
        n = self.loop
        c = self.count
        s = {"bk": {"indeterminacy_share": c["bk_indeterminacy"] / n, "unstability_share": c["bk_unstability"] / n,
                    "singularity_share": c["bk_singularity"] / n},
             "dll": {"problem_share": c["dll"] / n},
             "ss": {"problem_share": c["no_steadystate"] / n, "complex_share": c["complex_steadystate"] / n,
                    "nonpositive_share": c["nonpositive_steadystate"] / n},
             "ass": {"problem_share": c["steadystate_file_exit"] / n},
             "jacobian": {"problem_share": c["complex_jacobian"] / n},
             "endogenous_prior_violation_share": c["endogenous_prior_violation"] / n}
        s["garbage_share"] = (s["bk"]["indeterminacy_share"] + s["bk"]["unstability_share"] + s["bk"]["singularity_share"]
                              + s["dll"]["problem_share"] + s["ss"]["problem_share"] + s["ass"]["problem_share"]
                              + s["ss"]["complex_share"] + s["ss"]["nonpositive_share"] + s["jacobian"]["problem_share"]
                              + s["endogenous_prior_violation_share"] + self.unknown / n)
        s["prior"] = {"mean": mean, "variance": variance, "mass": 1 - s["garbage_share"]}
        return s


def recursive_prior_moments(m0, s0, newobs, it):
    """``recursive_prior_moments`` of prior_sampler.m (``m0`` a column, ``newobs`` a row): returns ``(mean, covariance)``."""
    newobs = np.asarray(newobs, float).reshape(1, -1)
    m1 = m0 + (newobs.T - m0) / it
    qq = m1 @ m1.T
    s1 = s0 + ((newobs.T @ newobs - qq - s0) + (it - 1) * (m0 @ m0.T - qq.T)) / it
    return m1, s1
