# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 1996-2026 Dynare Team,
# https://www.dynare.org), modified in 2026: matlab/kalman/get_Qvec_heteroskedastic_filter.m and the
# "set heteroskedastic shocks" section of matlab/estimation/dynare_estimation_init.m.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``heteroskedastic_shocks`` blocks and the ``heteroskedastic_filter`` estimation option.

With ``heteroskedastic_filter``, the covariance matrix of the structural shocks changes over the
sample: ``Qvalue`` (``values``: standard deviations) replaces the variance of a shock in given
periods and ``Qscale`` (``scales``) multiplies its standard deviation. Periods are those of the .mod
file, counted from ``first_obs`` (Dynare's ``options_.first_obs``); the arrays have ``nobs + 1``
columns. The Kalman filter uses ``Qvec[:, :, t + 1]`` in the prediction step from period ``t`` to
``t + 1`` (1-based ``t``) and never switches to the steady-state filter. The state before the sample has the
covariance of the constant ``Sigma_e``; the prediction for period 1 holds that period's shocks (:func:`first_prediction`: Dynare
gives them the constant variances too).
"""
from __future__ import annotations

import warnings

import numpy as np

from .dates import Date
from .dynare_bugs import dynare_bug


def blocks(model):
    """``(Qvalue_orig, Qscale_orig)``: lists of ``(exo index, first period, last period, value)`` as the blocks executed so far
    leave them (:mod:`pydyn.declared`)."""
    return list(model.declared.het_values), list(model.declared.het_scales)


def has_blocks(model) -> bool:
    return bool(model.declared.of_kind("heteroskedastic_shocks"))


def q_arrays(model, nobs, first_obs=1, first_date=None):
    """``M_.heteroskedastic_shocks.Qvalue`` and ``Qscale`` (n_exo, nobs + 1), NaN where not set.
    Periods given as dates are located with ``first_date``, the date of the first observation used
    (pydyn.dates; Dynare: ``dataset_.dates(1)``)."""
    values, scales = blocks(model)
    Qvalue = np.full((model.n_exo, nobs + 1), np.nan)
    Qscale = np.full((model.n_exo, nobs + 1), np.nan)
    for out, entries in ((Qvalue, values), (Qscale, scales)):
        for i, p1, p2, v in entries:
            if isinstance(p1, Date):
                if first_date is None:
                    raise ValueError("heteroskedastic_shocks: periods are dates but the data have none")
                if p1.freq != first_date.freq:
                    raise ValueError('heteroskedastic_shocks: dates in "periods" do not have the same frequency as '
                                     'those in the dataset')
                k = np.arange(p1 - first_date, p2 - first_date + 1)          # 0-based
                k = k[(k >= 0) & (k <= nobs - 1)]
            else:
                periods = np.arange(p1, p2 + 1)
                periods = periods[(periods >= first_obs) & (periods <= nobs + first_obs)]
                k = periods - first_obs
            out[i, k] = v ** 2
    if np.any(~np.isnan(Qvalue) & ~np.isnan(Qscale)):          # dynare_estimation_init.m
        raise ValueError('Scale and value defined for the same shock in the same period with "heteroskedastic_shocks".')
    return Qvalue, Qscale


_KEPT = [None, None, None]                          # the last two arrays (never written to after q_arrays) and their regimes


def regimes(Qvalue, Qscale):
    """The periods with the same settings: ``(first period of each regime, regime of each period)``."""
    if _KEPT[0] is not Qvalue or _KEPT[1] is not Qscale:
        _KEPT[:] = Qvalue, Qscale, _regimes(Qvalue, Qscale)
    return _KEPT[2]


def _regimes(Qvalue, Qscale):
    X = np.vstack([Qvalue, Qscale])
    _, first, which = np.unique(np.where(np.isnan(X), np.inf, X), axis=1, return_index=True, return_inverse=True)
    return first, which.ravel()


def qvec(Q, Qvalue, Qscale):
    """``get_Qvec_heteroskedastic_filter.m``: (n_exo, n_exo, nobs + 1)."""
    if Qvalue.shape[1] == 1:
        return _qvec(Q, Qvalue, Qscale)
    first, which = regimes(Qvalue, Qscale)
    return _qvec(Q, Qvalue[:, first], Qscale[:, first])[:, :, which]


def _qvec(Q, Qvalue, Qscale):
    """One matrix for every column of the settings."""
    Q = np.asarray(Q, float)
    k_n = Qvalue.shape[1]
    isqdiag = bool(np.all(np.abs(Q - np.diag(np.diag(Q))) < 1e-14))
    out = np.repeat(Q[:, :, None], k_n, axis=2)
    for k in range(k_n):
        Qk = out[:, :, k]
        inx = ~np.isnan(Qvalue[:, k])
        if inx.any():
            if isqdiag:
                ii = np.flatnonzero(inx)
                Qk[np.ix_(ii, ii)] = np.diag(Qvalue[ii, k])
            else:
                for s in np.flatnonzero(inx):
                    if Q[s, s] > 1e-14:
                        tmpscale = np.sqrt(Qvalue[s, k] / Q[s, s])
                        Qk[s, :] = Qk[s, :] * tmpscale
                        Qk[:, s] = Qk[:, s] * tmpscale
                    else:
                        Qk[s, s] = Qvalue[s, k]
        inx = ~np.isnan(Qscale[:, k])
        if inx.any():
            if isqdiag:
                ii = np.flatnonzero(inx)
                Qk[np.ix_(ii, ii)] = Qk[np.ix_(ii, ii)] * np.diag(Qscale[ii, k])
            else:
                for s in np.flatnonzero(inx):
                    tmpscale = np.sqrt(Qscale[s, k])
                    Qk[s, :] = Qk[s, :] * tmpscale
                    Qk[:, s] = Qk[:, s] * tmpscale
    return out


def rqr_path(R, Q, Qvalue, Qscale):
    """``rqr(R, qvec(Q, Qvalue, Qscale))``.  In the default mode one product for each regime, in the order ``(R*Q)*R'`` and with the periods first in
    memory, as the filter reads them."""
    from . import reflapack as _rl
    if not _rl.regroup():
        return rqr(R, qvec(Q, Qvalue, Qscale))
    first, which = regimes(Qvalue, Qscale)
    Qv = _qvec(Q, Qvalue[:, first], Qscale[:, first])
    return np.moveaxis(np.array([R @ Qv[:, :, k] @ R.T for k in range(len(first))])[which], 0, 2)


def rqr(R, Qv):
    """``R Q_t R'`` for every slice, (n_states, n_states, nobs + 1).  In Octave mode each slice is kalman_filter.m's
    ``R*Qvec(:,:,t+1)*transpose(R)`` with Octave's products."""
    from . import reflapack as _rl
    if _rl.exact():
        R = np.asarray(R, float)
        out = np.empty((R.shape[0], R.shape[0], Qv.shape[2]))
        done = {}                             # equal slices give equal products
        for t in range(Qv.shape[2]):
            key = Qv[:, :, t].tobytes()
            if key not in done:
                done[key] = _rl.mtimes(_rl.mtimes(R, Qv[:, :, t]), R.T)
            out[:, :, t] = done[key]
        return out
    return np.einsum("ij,jkt,lk->ilt", R, Qv, R)


class FirstPeriod:
    """What period 1's own shock covariance ``Q1`` changes in the covariance of the first prediction: ``D = R (Q1 - Q) R'``, and ``new = R Q1 R'``.
    ``valid``: the covariance to take where ``P + D`` is none (``smoother_redux``, which has a rule of its own for the other variables)."""

    def __init__(self, D, new, valid=None):
        self.D, self.new, self.valid = D, new, valid

    def padded(self, H):
        """For a state vector with the measurement errors (covariance matrix ``H``) appended, which keep their variances."""
        valid = None
        if self.valid is not None:
            valid = np.pad(self.valid, (0, len(H)))
            valid[-len(H):, -len(H):] = H
        return FirstPeriod(np.pad(self.D, (0, len(H))), np.pad(self.new, (0, len(H))), valid)


def first_period_change(R, Q, Q1):
    """:class:`FirstPeriod`, or None if ``Q1`` changes nothing."""
    Q, Q1 = np.asarray(Q, float), np.asarray(Q1, float)
    if np.array_equal(Q, Q1):
        return None
    D = R @ (Q1 - Q) @ R.T
    if not np.any(D):
        return None
    N = R @ Q1 @ R.T
    return FirstPeriod((D + D.T) / 2, (N + N.T) / 2)


def _indefinite(M, size):
    """Whether the symmetric ``M`` has a negative eigenvalue beyond the rounding of numbers of the given size."""
    return bool(M.size and np.isfinite(M).all() and np.linalg.eigvalsh((M + M.T) / 2)[0] < -1e-12 * size)


def _nearest(S):
    """The positive semi-definite matrix nearest to the symmetric ``S`` (Frobenius norm): its negative eigenvalues set to zero."""
    w, V = np.linalg.eigh((S + S.T) / 2)
    return (V * np.maximum(w, 0.0)) @ V.T


def valid_first_prediction(P, change, rest):
    """``P + D`` if it is a covariance matrix.  With ``lik_init`` 2 and 5, ``P`` (``Harvey_scale_factor``) can be smaller than the ordinary shocks'
    share ``R Q R'``; much smaller variances in period 1 then leave a matrix with negative eigenvalues.  Only then the part of period 0,
    ``P - R Q R'``, is replaced by the nearest positive semi-definite matrix, and the shocks of period 1 come on top.

    ``rest``: the variables the likelihood knows (observed ones and states).  Their block is worked out on its own, so that the likelihood
    and the smoother over all variables agree; the others keep the regression on them of the nearest matrix over all variables."""
    M, size = P + change.D, max(np.abs(P).max(initial=0.0), np.abs(change.D).max())
    ix, others = np.ix_(rest, rest), np.flatnonzero(~rest)
    Mr = M[ix]
    bad = _indefinite(Mr, size)
    if not bad and not (others.size and _indefinite(M, size)):
        return M
    S0 = P + change.D - change.new                                   # P - R Q R'
    if bad:
        Mr = _nearest(S0[ix]) + change.new[ix]
    if not others.size:
        return Mr
    N = _nearest(S0) + change.new
    Nsr = N[np.ix_(others, rest)]
    B = Nsr @ np.linalg.pinv(N[ix], rcond=1e-12, hermitian=True)
    out = np.empty_like(M)
    out[ix], out[np.ix_(others, rest)] = Mr, B @ Mr
    out[np.ix_(rest, others)] = (B @ Mr).T
    out[np.ix_(others, others)] = B @ Mr @ B.T + _nearest(N[np.ix_(others, others)] - B @ Nsr.T)
    return out


def first_prediction(P, change, replicate, run=None, Pinf=None, rest=None):
    """The covariance of the prediction for period 1, from ``P``, the one with the ordinary shock variances (Dynare's), and ``change``
    (:func:`first_period_change`; None: ``P`` is right).  ``Pinf``: an exact diffuse start, where ``P`` counts beside the infinite
    variance ``Pinf`` only.  ``rest`` (flags; None: all): see :func:`valid_first_prediction`.  Dynare bug heteroskedastic-first-period."""
    if change is None:
        return P
    if Pinf is not None:
        w, V = np.linalg.eigh((Pinf + Pinf.T) / 2)
        N = V[:, np.abs(w) <= 1e-10 * max(1.0, np.abs(w).max(initial=0.0))]
        if np.abs(N.T @ change.D @ N).max(initial=0.0) <= 1e-12 * np.abs(change.D).max():
            return P                                  # the variances of period 1 move states of infinite variance only
    if dynare_bug("heteroskedastic-first-period", replicate, run):
        return P
    if Pinf is not None:
        return P + change.D
    if change.valid is not None:
        return change.valid
    return valid_first_prediction(P, change, np.ones(len(P), bool) if rest is None else rest)


def densities_by_period(Q, Qv, replicate, run, names, presample, observed):
    """For the likelihoods that solve for the shocks (conditional_likelihood, OccBin's inversion filter): ``Qv`` (periods last) if it changes
    a period's density, else None.  Dynare takes ``Q`` in every period (bug heteroskedastic-filter-ignored).  ``observed``: (T, n) flags of
    the shocks that the period's data determine; each needs a variance."""
    T = observed.shape[0]
    if Qv is None or all(np.array_equal(Qv[:, :, t], Q) for t in range(presample, T)):
        return None
    if dynare_bug("heteroskedastic-filter-ignored", replicate, run):
        return None
    zero = np.einsum("iit->ti", Qv)[:T] <= 0
    bad = np.argwhere(zero[presample:] & observed[presample:])
    if bad.size:
        t, i = int(bad[0, 0]) + presample, int(bad[0, 1])
        raise ValueError(f"heteroskedastic_shocks switches the shock {names[i]} off in period {t + 1} of the sample, but this likelihood solves for "
                         "the shocks and needs one with a variance for each observed series. Leave the series out in those periods (NaN; not possible "
                         "with conditional_likelihood), give the shock a small variance, or use the Kalman filter")
    return Qv


class HeteroskedasticForecastNote(UserWarning):
    """Forecasts beyond the sample use other shock variances than the last period of the sample."""


def forecast_note(model, Qvalue, Qscale, Sigma_e, run=None):
    """Say, once per run, that ``forecast=`` uses the standard deviations of the ``shocks`` block (as Dynare: ``forecasts.run`` reads
    ``M_.Sigma_e``) where ``heteroskedastic_shocks`` sets others in the last period of the sample.  Returns the text, or None."""
    sd0 = np.sqrt(np.diag(np.atleast_2d(np.asarray(Sigma_e, float))))
    value, scale = Qvalue[:, -2], Qscale[:, -2]                 # the last column belongs to the period after the sample
    sd = np.where(np.isnan(value), sd0, np.sqrt(value)) * np.where(np.isnan(scale), 1.0, np.sqrt(scale))
    idx = np.flatnonzero(np.abs(sd - sd0) > 1e-12 * np.maximum(sd, sd0))
    owner = model if run is None else run
    if not idx.size or getattr(owner, "_het_forecast_note", False):
        return None
    owner._het_forecast_note = True
    names = list(model.exo_names)
    text = ("forecast: the forecasts beyond the sample use the standard deviations of the shocks block (or their estimates), not those "
            "that heteroskedastic_shocks sets for the last period of the sample (as Dynare). At the initial values: "
            + ", ".join(f"{names[i]} {sd0[i]:.4g} in the forecast, {sd[i]:.4g} in the last period" for i in idx)
            + ". To keep the last value in the forecast, make it the one of the shocks block and give the earlier periods in "
              "heteroskedastic_shocks.")
    warnings.warn(text, HeteroskedasticForecastNote, stacklevel=3)
    return text
