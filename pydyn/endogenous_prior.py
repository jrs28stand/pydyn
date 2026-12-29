# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 2011-2026 Dynare Team,
# https://www.dynare.org), modified in 2026: matlab/estimation/endogenous_prior.m and its use in
# matlab/estimation/dsge_likelihood.m.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Endogenous prior of Christiano, Trabandt and Walentin (2011), Dynare's ``endogenous_prior`` option.

The log density of the sample variances of the observed variables, given the variances the model implies at ``theta``, with a Newey-West
estimate (two lags, Bartlett weights) of the covariance matrix of the sample variances.  It is added to the log posterior kernel
(``dsge_likelihood.m``: ``fval = likelihood - lnprior - lnpriormom``).  :func:`lnpriormom` is ``endogenous_prior.m``.

Dynare uses the periods after the last missing observation only, and stationary models only.  :class:`EndogenousPrior` holds what pydyn adds
(docs/NONLINEAR_FILTERS.md, section "endogenous_prior"), as keywords of the estimation or ``options_.<name>`` lines of a .mod file:

``endogenous_prior_observations``   ``all`` (default): every observation, each series over the periods in which it is observed;
                                    ``after_last_gap``: Dynare's way (default in Octave mode and with ``replicate_dynare_bugs``)
``endogenous_prior_finite_sample``  the model's variance is replaced by the expected variance of a sample with these observed periods
                                    around its own mean (:mod:`pydyn.pruned_moments`); random walks are then allowed
``endogenous_prior_lags``           number of lags of the Newey-West estimate (default 2), or ``andrews``: Andrews's (1991) rule
"""
from __future__ import annotations

import numpy as np

SETTINGS = ("endogenous_prior_observations", "endogenous_prior_finite_sample", "endogenous_prior_lags")
#: below this ratio of the expected sample variance to the model's variance the finite-sample option is recommended
ADVICE_BELOW = 0.7
#: observations that a series needs (Dynare asks for the same number of complete periods)
MIN_OBSERVATIONS = 10
#: Dynare's stop in initial_estimation_checks.m where log(det(Shat)) is complex
COMPLEX = ("The initial value of the likelihood is complex (endogenous_prior.m: the covariance matrix of the sample variances is not positive "
           "definite, det(Shat) = %g)")


class EndogenousPriorNote(UserWarning):
    """What the endogenous prior does with these data where it differs from Dynare 7.2, or advice about its settings."""


# --------------------------------------------------------------------------------------------------- endogenous_prior.m
def lnpriormom(Y, Pstar, mf, H):
    """``endogenous_prior.m``. ``Y`` (n_obs, T) data used by the filter (from the first period after
    the last missing observation), ``Pstar`` the stationary state covariance, ``mf`` the positions of
    the observed variables in the state vector, ``H`` the measurement-error covariance matrix."""
    from . import reflapack as _rl
    mf = np.asarray(mf, int)
    Ftheta = np.diag(np.asarray(Pstar)[np.ix_(mf, mf)] + np.asarray(H, float) * np.ones((len(mf), len(mf))))
    Y = np.asarray(Y, float)
    if _rl.exact():
        return _lnpriormom_octave(Y, Ftheta)
    T, Fhat, Shat = _dynare_moments(Y)
    return _log_density(T, Fhat - Ftheta, Shat)


def _dynare_moments(Y, lags=2):
    """``(T, Fhat, Shat)`` for complete data: the statements of endogenous_prior.m (for ``lags = 2``), each sum added in order."""
    Y = Y.T
    T, n = Y.shape
    Yd = Y - Y.mean(axis=0)
    Fhat = np.sum(Yd * Yd, axis=0) / T
    h = Yd * Yd - Fhat
    Shat = None
    for k in range(lags + 1):
        C = np.add.accumulate(1 / (T - k) * (h[k:, :, None] * h[:T - k, None, :]), axis=0)[-1]
        Shat = C if k == 0 else Shat + (1 - k / (lags + 1)) * (C + C.T)
    return T, Fhat, Shat


def _log_density(T, d, Shat):
    n = len(d)
    det = np.linalg.det(Shat)
    with np.errstate(all="ignore"):
        logdet = np.log(det) if det != 0 and np.isfinite(det) else np.linalg.slogdet(Shat)[1]
    return float(0.5 * n * np.log(T / (2 * np.pi)) - 0.5 * logdet - 0.5 * T * d @ np.linalg.solve(Shat, d))


def _lnpriormom_octave(Y, Ftheta):
    """The m-file with Octave's operators, bit for bit."""
    import math
    from . import octave_la, reflapack as _rl
    from .estimation import EstimationError
    Y = Y.T
    T, n = Y.shape
    Yd = Y - np.add.accumulate(Y, axis=0)[-1] / T
    Fhat = np.diag(_rl.mtimes(Yd, Yd, ta=True, same=True)) / T
    h = Yd * Yd - Fhat
    C = [np.add.accumulate((1 / (T - k) * h[k:])[:, :, None] * h[:T - k, None, :], axis=0)[-1] for k in range(3)]
    Shat = C[0] + (1 - 1 / 3) * (C[1] + C[1].T) + (1 - 2 / 3) * (C[2] + C[2].T)
    det = float(Shat[0, 0]) if n == 1 else float(octave_la.inv_det_rcond(Shat, False)[1]) if np.isfinite(Shat).all() else np.nan
    if det < 0:                     # initial_estimation_checks.m: log(det(Shat)) is complex
        raise EstimationError(COMPLEX % det)
    d = (Fhat - Ftheta)[:, None]
    q = _rl.mtimes(_rl.mldivide(Shat.T, .5 * T * d).T, d)[0, 0]
    logdet = math.log(det) if det > 0 else -math.inf if det == 0 else math.nan
    return float(.5 * n * math.log(T / (2 * math.pi)) - .5 * logdet - q)


# -------------------------------------------------------------------------------------------------- settings and samples
def read_settings(given, model, options, on, replicate, warn):
    """The three settings as a dict: from the keywords (``options``: their names; ``given``: the values of all options), else from
    ``options_.<name>`` lines.  Checks them; ``on``: whether ``endogenous_prior`` is."""
    from .estimation import EstimationError
    from .options import matlab_option
    from . import reflapack as _rl
    v = {k: given[k] if given.get(k) is not None else matlab_option(model, k) for k in SETTINGS}
    v = {k: x[0] if isinstance(x, (list, tuple)) and len(x) == 1 else x for k, x in v.items()}
    named = [k for k in SETTINGS if v[k] is not None]
    if named and not on:
        if any(k in options for k in named):
            raise EstimationError(f"{named[0]} needs the option endogenous_prior")
        warn(f"{', '.join(named)}: no effect in an estimation without the option endogenous_prior")
    obs, fs, lags = (v[k] for k in SETTINGS)
    if obs is not None:
        obs = str(obs).strip("'\"").strip().lower()
        if obs not in ("all", "after_last_gap"):
            raise EstimationError(f"endogenous_prior_observations must be 'all' or 'after_last_gap' (got {obs!r})")
    fs = _flag(fs)
    if lags is None:
        lags = 2
    elif isinstance(lags, str) and lags.strip("'\"").strip().lower() == "andrews":
        lags = "andrews"
    else:
        try:
            x = float(np.asarray(lags, float).ravel()[0]) if np.size(lags) == 1 else np.nan
        except (TypeError, ValueError):
            x = np.nan
        if not (x >= 0 and x == int(x)):
            raise EstimationError(f"endogenous_prior_lags must be a whole number of at least 0, or 'andrews' (got {lags!r})")
        lags = int(x)
    if replicate and on:
        wrong = [t for t, bad in ((f"endogenous_prior_observations = '{obs}'", obs == "all"), ("endogenous_prior_finite_sample", fs),
                                  (f"endogenous_prior_lags = {lags}", lags != 2)) if bad]
        if wrong:
            raise EstimationError(f"{', '.join(wrong)}: Dynare 7.2 does not have this (leave replicate_dynare_bugs or the setting out)")
    if obs is None:
        obs = "after_last_gap" if replicate or _rl.exact() else "all"
    return {"endogenous_prior_observations": obs, "endogenous_prior_finite_sample": fs, "endogenous_prior_lags": lags}


def _flag(x):
    from .estimation import EstimationError
    if x is None:
        return False
    t = str(np.asarray(x).ravel()[0] if np.size(x) == 1 else x).strip("'\"").strip().lower()
    if t in ("1", "1.0", "true", "on", "yes"):
        return True
    if t in ("0", "0.0", "false", "off", "no"):
        return False
    raise EstimationError(f"endogenous_prior_finite_sample must be true or false (got {x!r})")


def andrews_lags(h, seen):
    """The lag length of Andrews (1991) for Bartlett weights with an AR(1) for each series of ``h`` (periods x series, zero where not
    ``seen``): ``1.1447 (a T)^(1/3)``, ``a`` the average over the series of ``4 r^2/(1 - r^2)^2``.  ``r`` is at most 0.97; at most a third of
    the periods.  A series observed every ``d`` periods gives ``r`` from its pairs ``d`` periods apart."""
    T, n = h.shape
    a = []
    for i in range(n):
        r = 0.0
        for d in range(1, T):
            pairs = np.count_nonzero(seen[d:, i] & seen[:T - d, i])
            if 2 * pairs >= np.count_nonzero(seen[:, i]) - d:
                c = (h[d:, i] @ h[:T - d, i] / pairs) / (h[:, i] @ h[:, i] / np.count_nonzero(seen[:, i])) if pairs else 0.0
                r = min(max(c, 0.0), 0.97 ** d) ** (1 / d)
                break
        a.append(4 * r * r / (1 - r * r) ** 2)
    return int(min(1.1447 * (np.mean(a) * T) ** (1 / 3), T // 3))


class EndogenousPrior:
    """The endogenous prior of one estimation: its settings and the periods of the data it uses.  ``data``: periods x series, NaN where
    missing.  ``warn(text)`` issues a note, once per run."""

    def __init__(self, settings, data, names, replicate, warn):
        from .estimation import EstimationError
        self.names, self.replicate, self.warn = list(names), replicate, warn
        self.finite_sample, self.lags = settings["endogenous_prior_finite_sample"], settings["endogenous_prior_lags"]
        self.all = settings["endogenous_prior_observations"] == "all"
        self._advised = self.finite_sample or replicate
        self._fallback = False
        seen = ~np.isnan(np.asarray(data, float))
        nobs, rows = len(seen), np.flatnonzero(~seen.all(axis=1))
        after = int(rows[-1]) + 1 if len(rows) else 0
        dynare_stops = len(rows) > 0 and after + 1 >= nobs - 10                                      # dynare_estimation_init.m
        self.first, self.last = after, nobs
        if not self.all:
            if dynare_stops:
                raise EstimationError("The endogenous_prior-option does not support your missing data. (There are too many missing "
                                      "observations: it needs a consistent sample of at least 10 full observations at the end)"
                                      + ("" if replicate else ". endogenous_prior_observations = 'all' uses the observations there are"))
            if not replicate and after > nobs / 4:
                gaps = [i for i in range(len(self.names)) if (~seen[:, i]).any()]
                last = {i: int(np.flatnonzero(~seen[:, i])[-1]) + 1 for i in gaps}
                late = [f"{self.names[i]} (missing in period {last[i]})" for i in gaps if last[i] > nobs / 4]
                self.warn(f"endogenous_prior: only the {nobs - after} periods after the last missing observation are used, of {nobs} (Dynare's "
                          f"way). The reason: {', '.join(late)}. endogenous_prior_observations = 'all' uses every observation.")
        elif len(rows):
            some = np.flatnonzero(seen.any(axis=1))
            self.first, self.last = (int(some[0]), int(some[-1]) + 1) if len(some) else (0, 0)
        self.seen = seen[self.first:self.last]
        self.n = self.seen.sum(axis=0)
        self.complete = bool(self.seen.all())
        T = self.last - self.first
        few = [f"{v} ({k})" for v, k in zip(self.names, self.n) if k < MIN_OBSERVATIONS and len(rows)]
        if few:
            raise EstimationError(f"endogenous_prior needs at least {MIN_OBSERVATIONS} observations of every series: {', '.join(few)}")
        if self.lags != "andrews" and self.lags >= max(T, 3):
            raise EstimationError(f"endogenous_prior_lags = {self.lags}: must be below the number of periods ({T})")
        if self.all and not (self.complete and self.first == after and self.last == nobs):
            uses = f"all {T} periods" if self.complete else ", ".join(f"{v} {k}" for v, k in zip(self.names, self.n))
            text = (f"endogenous_prior with missing observations: the sample variances use every observation ({uses}). Dynare 7.2 "
                    + ("would stop with these data" if dynare_stops else f"would use only the {nobs - after} periods after the last missing observation")
                    + ("." if dynare_stops else ". For Dynare's way: endogenous_prior_observations = 'after_last_gap'."))
            if self.lags != "andrews" and self.lags > 0:
                sparse = [v for i, v in enumerate(self.names)
                          if not any((self.seen[k:, i] & self.seen[:-k, i]).any() for k in range(1, self.lags + 1))]
                if sparse:
                    text += (f" {', '.join(sparse)}: no two observations within {self.lags} periods, so that endogenous_prior_lags = {self.lags} "
                             "sees no autocorrelation of this series.")
            self.warn(text)
        self._counts = None

    # ---------------------------------------------------------------------------------------------------------- the data
    def sample_moments(self, Y):
        """``(T, Fhat, Shat)`` for the data ``Y`` (series x periods, the whole sample).  ``Shat / T`` is the covariance matrix of the sample
        variances ``Fhat``: with ``h`` zero where a series is missing, ``sum_l w_l T/(T-l) sum_t h_it h_j,t-l / (n_i n_j)``; without gaps that
        is Dynare's formula."""
        Y = np.asarray(Y, float)[:, self.first:self.last]
        T = Y.shape[1]
        h = None
        if self.complete and self.lags != "andrews":
            _, Fhat, Shat = _dynare_moments(Y, self.lags)
            q, scale = self.lags, 1.0
        else:
            y = np.where(self.seen, Y.T, 0.0)
            d = np.where(self.seen, y - y.sum(axis=0) / self.n, 0.0)
            Fhat = np.sum(d * d, axis=0) / self.n
            h = np.where(self.seen, d * d - Fhat, 0.0)
            q = andrews_lags(h, self.seen) if self.lags == "andrews" else self.lags
            if self.complete:
                _, Fhat, Shat = _dynare_moments(Y, q)
            else:
                Shat = _newey_west(h, q, True) * (T / self.n)[:, None] * (T / self.n)
        if not self.replicate and not _positive_definite(Shat):
            if h is None:
                d = Y.T - Y.T.mean(axis=0)
                h = d * d - Fhat
            Shat = _newey_west(h, q, False) * (T / self.n)[:, None] * (T / self.n)
            if not _positive_definite(Shat):
                from .estimation import EstimationError
                raise EstimationError("endogenous_prior: the covariance matrix of the sample variances is singular. A series is constant, two series "
                                      "are the same up to scale, or there are too few observations for so many series")
            if not self._fallback:
                self._fallback = True
                self.warn("endogenous_prior: the covariance matrix of the sample variances is not positive definite with Dynare's divisors (periods "
                          "minus lags). The divisor of all terms is now the number of periods: that matrix is always positive semidefinite, and its "
                          "lag terms are slightly smaller. Dynare 7.2 would go on with the first matrix, or stop with a complex likelihood.", key="divisors")
        return T, Fhat, Shat

    # --------------------------------------------------------------------------------------------------------- the model
    def expected(self, model, noise):
        """The expected sample variances given the :mod:`pydyn.pruned_moments` ``model`` (with ``increments``)."""
        from .pruned_moments import expected_sample_variance, pair_counts
        if self._counts is None:
            self._counts = pair_counts(self.seen)
        return expected_sample_variance(model, self._counts, self.n, noise)

    def log_density(self, Y, variances, model, H):
        """The term of the log posterior: ``variances()`` gives the model's covariance matrix of the series, ``model()`` the object for
        :meth:`expected`, ``H`` the covariance matrix of the measurement errors."""
        from . import reflapack as _rl
        from .estimation import EstimationError
        from .pruned_moments import NotDefined
        k = len(self.names)
        noise = np.diag(np.asarray(H, float) * np.ones((k, k)))
        if self.finite_sample:
            try:
                Ftheta = self.expected(model(), noise)
            except NotDefined as exc:
                raise EstimationError(f"endogenous_prior_finite_sample: the expected sample variance is not defined: {exc}") from None
        else:
            V = variances()
            if _rl.exact() and self.complete and self.lags == 2 and not self.all:
                value = self._octave(Y, V, H)
                if value is not None:
                    self._advise(V, model, noise)
                    return value
            Ftheta = np.diag(V + np.asarray(H, float) * np.ones((k, k)))
            self._advise(V, model, noise)
        T, Fhat, Shat = self.sample_moments(Y)
        value = _log_density(T, Fhat - Ftheta, Shat)
        if self.replicate and value != value and np.linalg.det(Shat) < 0:
            raise EstimationError(COMPLEX % np.linalg.det(Shat))
        return value

    def _octave(self, Y, V, H):
        from .estimation import EstimationError
        try:
            return lnpriormom(Y[:, self.first:self.last], V, np.arange(len(V)), H)
        except EstimationError:
            if self.replicate:
                raise
            return None                          # not positive definite: as in the default mode, with the note

    def _advise(self, V, model, noise):
        """Once: the option endogenous_prior_finite_sample where the sample variance is expected far below the model's."""
        if self._advised:
            return
        self._advised = True
        from .pruned_moments import NotDefined
        try:
            ratio = self.expected(model(), noise) / (np.diag(V) + noise)
        except (NotDefined, np.linalg.LinAlgError, ValueError):
            return
        low = [f"{v} {r:.2f}" for v, r in zip(self.names, ratio) if r < ADVICE_BELOW]
        if low:
            self.warn("endogenous_prior: at the first parameter values the expected variance of a sample of this length is far below the variance "
                      f"of the model, which is the target (ratio: {', '.join(low)}). These series are persistent. "
                      "endogenous_prior_finite_sample = true makes the expected sample variance the target.", key="advice")


def _newey_west(h, q, dynare_divisors):
    """``1/T sum_t h_t h_t' + ...`` with Bartlett weights; ``T - l`` in place of ``T`` in the term of lag ``l`` with ``dynare_divisors``."""
    T = len(h)
    S = h.T @ h / T
    for k in range(1, min(q, T - 1) + 1):
        C = h[k:].T @ h[:T - k] / (T - k if dynare_divisors else T)
        S = S + (1 - k / (q + 1)) * (C + C.T)
    return S


def _positive_definite(S):
    """Whether the correlation matrix of ``S`` is positive definite (smallest eigenvalue above 1e-14)."""
    d = np.diag(S)
    if not (np.isfinite(S).all() and (d > 0).all()):
        return False
    s = np.sqrt(d)
    return bool(np.linalg.eigvalsh(S / s[:, None] / s)[0] > 1e-14)
