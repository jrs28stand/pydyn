# This file is part of pydyn.
#
# It follows matlab/endogenous_prior_restrictions.m of Dynare 7.2 (Copyright (C) 2013-2023 Dynare Team, GPL-3.0-or-later), modified in
# 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The restrictions of the ``irf_calibration`` and ``moment_calibration`` blocks (``endogenous_prior_restrictions.m``).

A block sets ``options_.endogenous_prior_restrictions.irf`` (or ``.moment``): a cell with one row ``{variable, shock (or variable),
periods (or lags), [lower upper]}`` per restriction.  A restriction on several periods holds when one of them is inside the interval
(logical OR); all the rows must hold (logical AND).  The interval is open.  Parameter values that violate them get Dynare's info code
49: ``dsge_likelihood`` and ``dsge_conditional_likelihood_1`` give them a posterior density of zero (with the squared distances as the
optimisers' penalty), ``prior_sampler`` and the sensitivity analysis count them.  Dynare's likelihoods of nonlinear filters and of
DSGE-VARs do not look at the restrictions.

The moments are the theoretical autocorrelations, for lag 0 the correlation and, for a variable with itself, its variance.  A
restriction on ``x, z(k)`` with k > 0 looks at the correlation of ``x(t)`` with ``z(t+k)``, as ``endogenous_prior_restrictions.m``
does."""
from __future__ import annotations

import math

import numpy as np

from . import reflapack as _rl

INFO = 49


def _any(v):
    """Octave's ``any`` of a vector (NaN does not count)."""
    v = np.asarray(v, float)
    return bool(np.any((v != 0) & ~np.isnan(v)))


def _violated(info):
    """``if any(info)`` of the m-file on the n x 2 matrix ``info``: with one row ``any`` runs over the row; with several it gives one
    value per column and the condition needs both, so a value exactly on a bound (distance 0) does not count as a violation."""
    return _any(info) if info.shape[0] == 1 else _any(info[:, 0]) and _any(info[:, 1])


class EndogenousRestrictions:
    """``irf``, ``moment``: lists of ``(name, name, periods or lags, (lower, upper))``; ``relative_irf``: ``options_.relative_irf``
    (the responses are to shocks of size 100 rather than one standard deviation)."""

    def __init__(self, model, irf=(), moment=(), relative_irf=False):
        self.model = model
        norm = lambda rows: [(str(a), str(b), np.atleast_1d(np.asarray(p, float)).ravel(), (float(q[0]), float(q[1])))   # noqa: E731
                             for a, b, p, q in rows]
        self.irf, self.moment, self.relative_irf = norm(irf), norm(moment), bool(relative_irf)
        ie, ix = {v: i for i, v in enumerate(model.endo_names)}, {v: i for i, v in enumerate(model.exo_names)}
        self._irf_ix = [(ie.get(a, -1), ix.get(b, -1)) for a, b, _, _ in self.irf]
        self.names = []                                            # var_list_: in the order of first appearance
        for a, b, _, _ in self.moment:
            for v in (a, b):
                if v not in self.names:
                    if v not in ie:
                        raise ValueError("One of the variable specified does not exist")
                    self.names.append(v)
        self._ivar = np.array([ie[v] for v in self.names], int)
        self._rules = self._options = None

    def __bool__(self):
        return bool(self.irf or self.moment)

    @staticmethod
    def _check(value, lo, hi, info_row):
        if lo < value < hi:
            info_row *= 0.0
            return
        d = value - lo if value < lo else value - hi
        info_row[0] *= INFO
        info_row[1] *= d * d

    # ------------------------------------------------------------------ impulse responses
    def _responses(self, G, H, Sigma_e, restrict):
        """The responses at periods 1..NT of the pairs (variable, shock) of the restrictions: a matrix NT x pairs."""
        NT = max([1] + [int(np.max(p)) for _, _, p, _ in self.irf if p.size])
        sd = np.sqrt(np.diag(Sigma_e))
        k = len(self.irf)
        out = np.full((NT, k), np.nan)
        m = self.model
        rows = np.array([a for a, _ in self._irf_ix])
        cols = np.array([b for _, b in self._irf_ix])
        if _rl.exact():
            # RR = T^(t-1)*R*diag(sqrt(diag(M_.Sigma_e))) on the matrices dynare_resolve returns: those of the restricted state
            # space when every variable of the restrictions belongs to it, else those of all the variables (decision-rule order)
            from .perturbation import dr_ordering
            r = dr_ordering(m.lead_lag_incidence)[0]
            if restrict is not None and np.isin(rows, restrict).all():
                r = restrict
            pos = np.full(m.n_endo, -1)
            pos[r] = np.arange(len(r))
            T, R = np.asfortranarray(G[np.ix_(r, r)]), np.asfortranarray(H[r])
            power, shocks = _Powers(T), np.unique(cols)
            col = np.searchsorted(shocks, cols)
            R, scale = np.asfortranarray(R[:, shocks]), 100.0 if self.relative_irf else sd[shocks][None]
            for t in sorted({int(v) for _, _, p, _ in self.irf for v in p if v >= 1 and v == math.floor(v)}):
                out[t - 1] = (_rl.mtimes(power(t - 1), R) * scale)[pos[rows], col]
            return out
        shocks, where = np.unique(cols, return_inverse=True)
        X = H[:, shocks] * (100.0 if self.relative_irf else sd[shocks])
        states = np.flatnonzero(G.any(axis=0))
        Gs = G[:, states]
        for t in range(NT):
            out[t] = X[rows, where]
            X = Gs @ X[states]
        return out

    # ------------------------------------------------------------------ moments
    def _autocorrelations(self, dr, Sigma_e, options):
        """``gamma_y = th_autocovariances(dr, ivar, M_, options_, 1)`` with ``options_.ar`` the largest lag of the restrictions."""
        from . import moments as _mom
        lags = np.concatenate([p for _, _, p, _ in self.moment])
        ar = int(max(abs(min(0.0, lags.min())), max(0.0, lags.max())))
        R = _mom._Rules(self.model, dr)
        gamma, _ = _mom._th_autocovariances(R, Sigma_e, self._ivar, dict(options, ar=ar), True)
        return gamma

    # ------------------------------------------------------------------ the m-file
    def evaluate(self, G, H, Sigma_e, dr=None, options=None, restrict=None, data=False):
        """``[info, info_irf, info_moment, data_irf, data_moment] = endogenous_prior_restrictions(...)`` at a solution ``y_t = G y_{t-1} +
        H u_t`` (declaration order).  ``dr`` (a dict of the decision rules) and ``options`` (th_autocovariances's options) are used
        for the moments; ``restrict``: the declaration indices of ``dr.restrict_var_list`` when dynare_resolve was called with
        'restrict'.  Without ``data`` only ``info`` is computed."""
        info = [0.0, 0.0]
        info_irf = info_moment = data_irf = data_moment = None
        if self.irf:
            RR = self._responses(G, H, Sigma_e, restrict)
            info_irf = np.ones((len(self.irf), 2))
            data_irf = []
            for j, (_, _, periods, (lo, hi)) in enumerate(self.irf):
                rows = []
                for t in sorted(set(periods[periods == np.floor(periods)].astype(int))):
                    if t >= 1:
                        v = float(RR[t - 1, j])
                        rows.append((float(t), v))
                        self._check(v, lo, hi, info_irf[j])
                data_irf.append(np.array(rows, float).reshape(-1, 2))
            if _violated(info_irf):
                info = [float(INFO), float(np.sum(info_irf[:, 1]))]
        if self.moment:
            gamma = self._autocorrelations(dr, Sigma_e, options)
            n = len(self.names)
            info_moment = np.ones((len(self.moment), 2))
            data_moment = []
            g0 = np.asarray(gamma[0], float)
            with np.errstate(all="ignore"):
                s = np.sqrt(np.diag(g0))
                first = g0 / np.outer(s, s) - np.eye(n) + np.diag(np.diag(g0))
            for j, (a, b, lags, (lo, hi)) in enumerate(self.moment):
                i1, i2 = self.names.index(a), self.names.index(b)
                rows = []
                for t in sorted(set(lags[lags == np.floor(lags)].astype(int))):
                    M = first if t == 0 else np.asarray(gamma[abs(t)], float)
                    v = float(M[i2, i1] if t > 0 else M[i1, i2])
                    rows.append((float(t), v))
                    self._check(v, lo, hi, info_moment[j])
                data_moment.append(np.array(rows, float).reshape(-1, 2))
            if _violated(info_moment):
                info = [float(INFO), info[1] + float(np.sum(info_moment[:, 1]))]
        if not data:
            return info
        return info, info_irf, info_moment, data_irf, data_moment


class _Powers:
    """Octave's ``A^n`` for integers ``n >= 0`` (xpow.cc: repeated squaring, the next square times the product so far); the squares and
    the products are kept from one exponent to the next."""

    def __init__(self, A):
        self.squares, self.kept = [A], {0: np.eye(A.shape[0]), 1: A}

    def __call__(self, n):
        done = self.kept.get(n)
        if done is None:
            top = (n - 1).bit_length() - 1                        # the highest bit of n - 1 is applied last
            while len(self.squares) <= top:
                self.squares.append(_rl.mtimes(self.squares[-1], self.squares[-1]))
            done = self.kept[n] = _rl.mtimes(self.squares[top], self(n - (1 << top)))
        return done


def penalty(info):
    """``info(4)`` of dsge_likelihood.m for the restrictions' ``info``."""
    return info[1] if math.isfinite(info[1]) else 0.1
