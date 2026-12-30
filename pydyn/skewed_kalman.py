# This file is part of pydyn.
#
# The algorithms are ports of Dynare 7.2's matlab/kalman/likelihood/kalman_filter_pruned_skewed.m and
# matlab/kalman/kalman_smoother_pruned_skewed.m, Copyright (C) 2024-2025 Gaygysyz Guljanov, Willi Mutschler, Mark Trede,
# 2025 Dynare Team; GPL-3.0-or-later.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The pruned skewed Kalman filter and smoother of Dynare 7.2 (``kalman_algo = 5``; Guljanov, Mutschler and Trede).

``x(t) = T x(t-1) + R eta(t)``, ``y(t) = Z x(t) + eps(t)`` with closed skew normal ``eta`` (:mod:`pydyn.skew_normal`) and normal
``eps``.  The state vector holds ALL endogenous variables in decision-rule order (``dynare_resolve`` without 'restrict'), not the
restricted vector of the Gaussian filters.

* :func:`kalman_filter`: ``kalman_filter_pruned_skewed.m``, minus the log likelihood and the densities by period;
* :func:`kalman_smoother`: ``kalman_smoother_pruned_skewed.m``.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg.lapack import dtrtrs as _trtrs

from . import _ckernel
from . import reflapack as _rl
from . import skew_normal as _sn
from .dynare_bugs import dynare_bug

LOG2PI = math.log(2 * math.pi)

def warn_ignored(model, what, estimated=False):
    """A warning where Dynare 7.2 (and so pydyn) takes no account of the skewness of the shocks, without a word in Dynare."""
    if estimated or len(getattr(model, "Skew_e", ())):
        from .dynare_bugs import warn_outer
        warn_outer(f"{what}: the skewness of the shocks (M_.Skew_e) is not taken into account, as in Dynare 7.2; the results are those for "
                   "normal shocks", UserWarning, stacklevel=3)


class SkewedFilterError(ValueError):
    """An error of dynare_estimation_init.m."""


def _set(v):
    if isinstance(v, str):
        return v.strip().lower() not in ("", "false", "0", "[]")
    v = np.asarray(v if v is not None else False)
    return bool(v.size and (v != 0).any())


def check_options(get, skewed, estimated):
    """The checks of ``dynare_estimation_init.m``: ``get(name)`` returns an option, ``skewed``: M_.Skew_e is not empty, ``estimated``:
    estim_params_.skew_exo is not empty."""
    algo = get("kalman_algo")
    algo = int(np.ravel(algo)[0]) if algo is not None and np.size(algo) else 0
    if algo == 5:
        for name in ("smoother_redux", "smoothed_state_uncertainty", "forecast", "filter_covariance", "filter_decomposition", "filtered_vars",
                     "filter_step_ahead", "heteroskedastic_filter"):
            v = get(name)
            if (v is not None and np.size(v) > 0) if name == "filter_step_ahead" else _set(v):
                raise SkewedFilterError(f"dynare_estimation_init: pruned skewed Kalman filter is not yet compatible with the {name} option.")
    elif skewed:
        raise SkewedFilterError("dynare_estimation_init: Skewed shocks have been declared (M_.Skew_e \u2260 0), but estimation with skewed shocks is "
                                "only supported with the pruned skewed Kalman filter. You need to set kalman_algo=5.")
    elif estimated:
        raise SkewedFilterError("dynare_estimation_init: Skewness parameters have been declared in the estimated_params block, but estimation of "
                                "skewness parameters is only supported with the pruned skewed Kalman filter. You need to set kalman_algo=5.")


def filter_options(o):
    """``options_.skewed_kalman`` as arguments of :func:`kalman_filter`."""
    o = o or {}
    f = str(o.get("mvnlogcdf", _sn.MENDELL))
    if f not in (_sn.MENDELL, _sn.MVNCDF):
        raise SkewedFilterError(f"skewed_kalman_mvnlogcdf = '{f}': the possible values are '{_sn.MENDELL}' and '{_sn.MVNCDF}' (Dynare 7.2 stops with an "
                                "undefined variable)")
    return dict(prune_tol=float(o.get("prune_tol", 0.01)), mvnlogcdf=f, transform=_set(o.get("rank_deficiency_transform", False)))


def _finite_rcond(al, A):
    return al.rcond(A) if np.isfinite(A).all() else math.nan


def _innovation(al, Omega, kalman_tol, rescale):
    """``(log(det(Omega)), inv(Omega))`` as steps 2/6 of the filter take them, or None for a badly conditioned matrix."""
    d = np.diag(Omega)
    with np.errstate(all="ignore"):
        plain = not rescale and not _finite_rcond(al, Omega) < kalman_tol
        if plain:
            det = _det(al, Omega)
            return _sn._log(det), _inv(al, Omega)
        s = np.sqrt(d)
        ss = s[:, None] * s
        C = Omega / ss
        if (d < kalman_tol).any() or _finite_rcond(al, C) < kalman_tol:
            return None
        return _sn._log(_det(al, C)) + 2 * float(_sn._seq(_rl.log(s))), _inv(al, C) / ss


def _whiten(Omega, PZ):
    """``(L, U)``: the Cholesky factor of ``Omega`` and ``L^-1 PZ'``, so that ``PZ Omega^-1 PZ' = U'U``.  With a large initial variance (lik_init 2 and 5) the
    explicit inverse costs digits in the covariance of the updated state that the difference with ``U'U`` keeps."""
    L = np.linalg.cholesky(Omega)
    return L, _forward(L, PZ.T)


def _forward(L, B):
    """``L^-1 B``."""
    return _trtrs(L, B, lower=1)[0] if B.size else B.copy()


def _backward(L, B):
    """``L'^-1 B``."""
    return _trtrs(L, B, lower=1, trans=1)[0] if B.size else B.copy()


def _det(al, A):
    if not al.exact:
        return float(np.linalg.det(A))
    if A.size == 1:
        return float(A[0, 0])
    from . import octave_la as _ola
    return float(_ola.inv_det_rcond(A, False)[1]) if np.isfinite(A).all() else math.nan


def _inv(al, A):
    if A.size == 1:
        return 1.0 / A
    return _rl.inv(A, warn=False) if al.exact else np.linalg.inv(A)


def _log_cdf(cov, x, nu, mvnlogcdf, rng, replicate=False):
    """``log(P(N(nu, cov) <= x))``, 0 without skewness dimensions."""
    if mvnlogcdf == _sn.MENDELL:
        return _sn.log_mvncdf_mendell_elston(*_sn.standardised(cov, x - nu)) if len(nu) else 0.0
    if len(nu) > 1:
        _stop_at_columns(replicate)
    return _sn._log(_sn.mvncdf(x, nu, cov, rng, replicate))


def _stop_at_columns(replicate):
    """kalman_filter_pruned_skewed.m gives mvncdf the columns x and nu; Octave's package reads a column as univariate points, and stops."""
    if dynare_bug("skew-mvncdf-columns", replicate):
        raise _sn.CSNError("mvncdf: MU must be a scalar if SIGMA is a vector.")


def shock_parameters(al, R, csn, transform):
    """The parameters of ``R * eta``."""
    mu, S, G, nu, D = csn
    if transform:
        return mu, S, G, nu, D
    S_ = al.mul(R, S, R.T)
    G_ = al.mul(al.rdiv(G, al.mul(R.T, R)), R.T)
    return al.mul(R, mu[:, None]).ravel(), S_, G_, nu, D


def _predict(al, T, mu, Sigma, Gamma, nu, Delta, eta, GS_eta, D22, pinv):
    """The state prediction without the rank deficiency transform."""
    mu_eta, S_eta, _, nu_eta, _ = eta
    GS = al.mul(Gamma, Sigma)
    GST = al.mul(GS, T.T)
    m = al.mul(T, mu[:, None]).ravel() + mu_eta
    P = al.mul(T, Sigma, T.T) + S_eta
    P = 0.5 * (P + P.T)
    iP = pinv(P)
    q = len(nu)
    G = al.mul(np.vstack([GST, GS_eta]), iP)
    D = np.empty((q + len(nu_eta),) * 2)
    A = al.mul(GST, iP)
    D[:q, :q] = Delta + al.mul(GS, Gamma.T) - al.mul(A, GST.T)
    D[q:, q:] = D22 - al.mul(GS_eta, iP, GS_eta.T)
    D[:q, q:] = al.mul(-GST, iP, GS_eta.T)
    D[q:, :q] = D[:q, q:].T
    return m, P, G, np.concatenate([nu, nu_eta]), 0.5 * (D + D.T)


def first_prediction(lik_init, P, T, QQ, z, H, harvey, replicate, run=None, smoother=False):
    """``(P, predicted)`` for :func:`kalman_filter` and :func:`kalman_smoother`, from the initial covariance matrix ``P`` that Dynare builds
    for ``lik_init``.  For ``lik_init`` 2, 4 and 5 that matrix belongs to the prediction for period 1, as in the ordinary filter, but
    this filter starts with a prediction and so makes it twice (bug skew-lik-init-double-prediction).

    ``lik_init=4``: the filter starts in period 0 from the covariance of the steady state's updated state, whose prediction is ``P``;
    ``lik_init=2`` with ``harvey`` (Harvey_scale_factor) 0: from a known state (the smoother does so in Dynare too); otherwise the state in
    period 1 is normal with covariance ``P`` (``predicted``), and the shocks of period 1 count as normal."""
    known = lik_init == 2 and harvey == 0
    if lik_init == 1 or (known and smoother):
        return P, False
    if lik_init == 5:                                      # without a unit root the prediction leaves P as it is
        s = np.sqrt(np.abs(np.diag(P)))
        if np.all(np.abs(T @ P @ T.T + QQ - P) <= 1e-8 * np.outer(s, s) + 1e-14 * np.max(s, initial=0.0) ** 2):
            return P, False
    if dynare_bug("skew-lik-init-double-prediction", replicate, run):
        return P, False
    if known:
        return np.zeros_like(P), False
    if lik_init == 4:
        from .kalman import updated_covariance
        return updated_covariance(P, z, H), False
    return P, True


def _stream(rng, mvnlogcdf):
    """The random stream of mvncdf with four and more dimensions: that of the run, else a new one."""
    if rng is None and mvnlogcdf == _sn.MVNCDF:
        from .octave_rng import OctaveRandom
        return OctaveRandom(0)
    return rng


def _without_inverse(al, a, P, T, S_e, predicted, mvnlogcdf, transform, replicate):
    """Whether to work with the joint moments.  Dynare's formulas invert the variance of all endogenous variables in every period; with more of
    them than states and shocks it is singular, and the rounding errors grow (bug skew-filter-singular-inverse)."""
    if transform or mvnlogcdf != _sn.MENDELL:
        return False
    V = np.asarray(P, float) if predicted else T @ P @ T.T + S_e
    singular = False
    if np.isfinite(V).all():
        s = np.linalg.svd(V, compute_uv=False)
        singular = bool((s <= 1e-10 * s[0]).any())
    if singular and dynare_bug("skew-filter-singular-inverse", replicate):
        return False
    return not replicate and (singular or bool(_rl.regroup()))


def kalman_filter(Y, a, P, T, R, z, csn, H, *, presample=0, kalman_tol=1e-10, rescale=False, prune_tol=0.01, mvnlogcdf=_sn.MENDELL,
                  transform=False, rng=None, predicted=False, replicate=False):
    """``[LIK, LIKK]`` of ``kalman_filter_pruned_skewed.m`` started from a normal state at ``(a, P)`` in period 0: minus the log
    likelihood without the first ``presample`` periods, and minus the log density of each period; ``(inf, None)`` where Dynare leaves
    the filter.  With ``predicted``, ``(a, P)`` is instead the normal prediction for period 1.

    NaN in ``Y`` is a missing observation (Dynare has no such filter, bug skew-missing-data).  A closed skew normal vector stays one when some
    of its elements are left out, so that each period uses the rows of ``Z`` and ``H`` of the variables observed in it; a period without
    observations is a prediction only, with a density of 1.

    ``z``: positions of the observed variables in the state vector; ``H`` the covariance matrix of the measurement errors
    (0 or a matrix); ``transform``: ``rank_deficiency_transform``; ``replicate``: Dynare's bugs."""
    al = _sn.algebra()
    pp, smpl = Y.shape
    n = T.shape[0]
    seen = ~np.isnan(Y)
    if seen.all():
        seen = None
    eta = shock_parameters(al, R, csn, transform)
    mu_e, S_e, G_e, nu_e, D_e = eta
    if transform:
        Tb = np.hstack([T, R])
    else:
        GS_e = al.mul(G_e, S_e)
        D22 = D_e + al.mul(GS_e, G_e.T)
    moments = _without_inverse(al, a, P, T, S_e, predicted, mvnlogcdf, transform, replicate)
    if not transform and mvnlogcdf in (_sn.MENDELL, _sn.MVNCDF):
        cdf = 0 if mvnlogcdf == _sn.MENDELL else 5 if replicate else 2
        out = _ckernel.skewed_filter(Y, a, P, T, z, H, mu_e, S_e, GS_e, D22, nu_e, kalman_tol, rescale, prune_tol, cdf, _rl.regroup(), seen,
                                     predicted, moments)
        if isinstance(out, str):
            dynare_bug("skew-mvncdf-columns", replicate)
            out = False
        if out is not None:
            return (math.inf, None) if out is False else (-1 * float(_sn._seq(out[presample:])), -1 * out)
    if moments:
        return _filter_moments(Y, a, P, T, z, np.zeros((pp, pp)) + H, mu_e, S_e, GS_e, D22, nu_e, presample, kalman_tol, rescale, prune_tol, seen, predicted)
    rng = _stream(rng, mvnlogcdf)
    Zall, Hall = np.zeros((pp, n)), np.zeros((pp, pp)) + H
    Zall[np.arange(pp), z] = 1.0
    Z, H, const = Zall, Hall, -0.5 * pp * LOG2PI
    if predicted:
        Gamma0, nu0, Delta0 = np.zeros((0, n)), np.zeros(0), np.zeros((0, 0))
    mu, Sigma, Gamma, nu, Delta = np.asarray(a, float), P, np.zeros((n, n)), np.zeros(n), np.eye(n)
    lik = np.zeros(smpl)
    for t in range(smpl):
        if t == 0 and predicted:
            m, P_, G, v, D = np.asarray(a, float), P, Gamma0, nu0, Delta0
        elif transform:
            q = len(nu)
            Sb, Db = _blkdiag(Sigma, S_e), _blkdiag(Delta, D_e)
            Gb = np.zeros((q + len(nu_e), n + len(mu_e)))
            Gb[:q, :n], Gb[q:, n:] = Gamma, G_e
            m, P_, G, v, D = _sn.statespace_linear_transform(Tb, np.concatenate([mu, mu_e]), Sb, Gb, np.concatenate([nu, nu_e]), Db)
        else:
            m, P_, G, v, D = _predict(al, T, mu, Sigma, Gamma, nu, Delta, eta, GS_e, D22, al.pinv)
        if prune_tol > 0:
            P_, G, v, D = _sn.prune(P_, G, v, D, prune_tol)
        y = Y[:, t]
        if seen is not None:                               # the rows of the variables observed in this period
            o = seen[:, t]
            if not o.any():
                mu, Sigma, Gamma, nu, Delta = m, 0.5 * (P_ + P_.T), G, v, 0.5 * (D + D.T)
                continue
            y, Z, H, const = y[o], Zall[o], Hall[np.ix_(o, o)], -0.5 * int(o.sum()) * LOG2PI
        # Gaussian part
        e = y - al.mul(Z, m[:, None]).ravel()
        Omega = al.mul(Z, P_, Z.T) + H
        inn = _innovation(al, Omega, kalman_tol, rescale)
        if inn is None:
            return math.inf, None
        logdet, iO = inn
        K = al.mul(P_, Z.T, iO)
        Ks = al.mul(G, K)
        # the two distribution functions
        tmp = al.mul(G, P_)
        Dy = D + al.mul(tmp, G.T) - al.mul(Ks, Z, tmp.T)
        Dy = 0.5 * (Dy + Dy.T)
        Db_ = Dy + al.mul(Ks, Omega, Ks.T)
        Db_ = 0.5 * (Db_ + Db_.T)
        Ke = al.mul(Ks, e[:, None]).ravel()
        try:
            bottom = _log_cdf(Db_, np.zeros(len(v)), v, mvnlogcdf, rng, replicate)
            top = _log_cdf(Dy, Ke, v, mvnlogcdf, rng, replicate)
        except _sn.CSNError:
            return math.inf, None
        lik[t] = top - bottom + (const - 0.5 * logdet - float(al.mul((0.5 * e)[None, :], iO, e[:, None])[0, 0]))
        # update
        mu = m + al.mul(K, e[:, None]).ravel()
        Sigma = P_ - al.mul(K, Z, P_)
        Sigma = 0.5 * (Sigma + Sigma.T)
        Gamma, nu, Delta = G, v - Ke, 0.5 * (D + D.T)
    return -1 * float(_sn._seq(lik[presample:])), -1 * lik


def _filter_moments(Y, a, P, T, z, H, mu_e, S_e, W, Ce, nu_e, presample, kalman_tol, rescale, prune_tol, seen, predicted):
    """:func:`kalman_filter` of the default mode, what ``_ckernels/csn_ss.c`` calculates with structured matrices: the skewness dimensions as normal
    variables ``w`` next to the state ``x``, in terms of ``M = cov(w, x)`` (``Gamma*Sigma``) and ``C = var(w)`` (``Delta + Gamma*Sigma*Gamma'``), both
    given the data.  The pseudo-inverse of the variance of ``x`` that Dynare's formulas take cancels in these; with a singular variance (more variables
    than shocks and states) it amplifies rounding errors from period to period."""
    al, n = _sn._NUMPY, len(a)
    used = np.flatnonzero(W.any(axis=1) | (Ce - np.diag(np.diag(Ce))).any(axis=1))      # a normal shock has the same factor in both functions
    W, Ce, nu_e = W[used], Ce[np.ix_(used, used)], nu_e[used]
    m, S, M, C, nu = np.asarray(a, float), P, np.zeros((0, n)), np.zeros((0, 0)), np.zeros(0)
    lik = np.zeros(Y.shape[1])
    for t in range(Y.shape[1]):
        if t or not predicted:
            m, scale = T @ m + mu_e, (T @ S) * T
            S = T @ S @ T.T + S_e
            S = 0.5 * (S + S.T)
            M, C, nu = np.vstack([M @ T.T, W]), _blkdiag(C, Ce), np.concatenate([nu, nu_e])
            if prune_tol > 0:
                d = np.diag(S)
                varies = d > 1e-14 * (np.abs(scale).sum(axis=1) + np.abs(np.diag(S_e)))        # a constant has no correlations
                with np.errstate(all="ignore"):
                    top = np.max(np.abs(M[:, varies]) / np.sqrt(d[varies]), axis=1, initial=0.0)
                k = ~(top < prune_tol * np.sqrt(np.abs(np.diag(C))))
                M, C, nu = M[k], C[np.ix_(k, k)], nu[k]
        o = np.arange(len(z)) if seen is None else np.flatnonzero(seen[:, t])
        if not o.size:
            continue
        zo = z[o]
        e = Y[o, t] - m[zo]
        Omega = S[np.ix_(zo, zo)] + H[np.ix_(o, o)]
        inn = _innovation(al, Omega, kalman_tol, rescale)
        if inn is None:
            return math.inf, None
        PZ, MZ = S[:, zo], M[:, zo]
        try:
            L, U = _whiten(Omega, PZ)
        except np.linalg.LinAlgError:                       # not positive definite
            return math.inf, None
        logdet = 2 * float(np.log(np.diag(L)).sum())
        E, V = _forward(L, e), _forward(L, MZ.T)
        Cy = C - V.T @ V
        nuy = nu - V.T @ E
        try:
            top, bottom = (_log_cdf(0.5 * (c + c.T), np.zeros(len(v)), v, _sn.MENDELL, None) for c, v in ((Cy, nuy), (C, nu)))
        except _sn.CSNError:
            return math.inf, None
        lik[t] = top - bottom - 0.5 * o.size * LOG2PI - 0.5 * logdet - 0.5 * float(E @ E)
        m, M, C, nu = m + U.T @ E, M - V.T @ U, 0.5 * (Cy + Cy.T), nuy
        S = S - U.T @ U
        S = 0.5 * (S + S.T)
    return -1 * float(_sn._seq(lik[presample:])), -1 * lik


def _smoother_moments(Y, mu0, S0, T, R, z, csn, H, eta, W, Ce, prune_tol, seen, Q, note):
    """:func:`kalman_smoother` of the default mode in terms of the moments of :func:`_filter_moments`.

    The skewness dimensions ``w`` of all periods have one mean and one covariance matrix given all the data, and a smoothed expectation is that of the normal
    smoother plus ``cov(x(t), w) * psi``, where ``psi`` (the gradient of the distribution function over its value) depends only on which dimensions
    ``csn_prune_distribution`` keeps for period ``t``.  Few sets occur (27 for the 400 expectations of 200 periods of the Smets-Wouters model), so
    ``psi`` is calculated once for each.  ``r``, ``N``, ``L``: de Jong's backward recursion."""
    al = _sn._NUMPY
    pp, smpl = Y.shape
    n, neta = T.shape[0], len(csn.mu)
    mu_e, S_e, _, nu_e, _ = eta
    used = np.flatnonzero(W.any(axis=1) | (Ce - np.diag(np.diag(Ce))).any(axis=1))
    W, Ce, nu_e = W[used], Ce[np.ix_(used, used)], nu_e[used]
    ne, off = len(used), 0 if Q is None else 1                            # with Q the shocks of period 1 count as normal
    to_eta = np.linalg.solve(R.T @ R, R.T)
    m, S = mu0, S0
    mp, Sp, Ls, news = [], [], [], []
    for t in range(smpl):
        if t == 0 and Q is not None:
            m = T @ mu0
        else:
            m, S = T @ m + mu_e, T @ S @ T.T + S_e
            S = 0.5 * (S + S.T)
        mp.append(m)
        Sp.append(S)
        o = np.arange(pp) if seen is None else np.flatnonzero(seen[:, t])
        zo = z[o]
        if o.size:
            e = Y[o, t] - m[zo]
            try:
                F, U = _whiten(S[np.ix_(zo, zo)] + H[np.ix_(o, o)], S[:, zo])
            except np.linalg.LinAlgError:
                raise _sn.CSNError(f"kalman_smoother_pruned_skewed: the covariance matrix of the prediction errors of period {t + 1} is not "
                                   "positive definite") from None
            iF = _forward(F, np.eye(o.size))
            L = T.copy()
            L[:, zo] -= T @ _backward(F, U).T
            news.append((zo, _backward(F, _forward(F, e)), iF.T @ iF))
            m, S = m + U.T @ _forward(F, e), S - U.T @ U
            S = 0.5 * (S + S.T)
        else:
            L = T
            news.append((zo, np.zeros(0), np.zeros((0, 0))))
        Ls.append(L)
    r, N = [None] * smpl, [None] * smpl                                   # what the data from period t on say about the state of t
    rt, Nt = np.zeros(n), np.zeros((n, n))
    for t in range(smpl - 1, -1, -1):
        zo, ie, iO = news[t]
        rt, Nt = Ls[t].T @ rt, Ls[t].T @ Nt @ Ls[t]
        rt[zo] += ie
        Nt[np.ix_(zo, zo)] += iO
        r[t], N[t] = rt, 0.5 * (Nt + Nt.T)
    q = ne * (smpl - off)
    at = [slice(ne * (t - off), ne * (t - off + 1)) for t in range(smpl)]
    nu, C = np.empty(q), np.empty((q, q))
    WN = [W @ N_ for N_ in N]
    st = np.flatnonzero(T.any(axis=0))                                    # the states: the columns of T that are not zero
    Ts = T[:, st]
    A, old = np.zeros((0, n)), [None] * smpl                              # A = cov(w, x(t) | data before t) for the w up to period t = [old[t] * Ts', W]
    for t in range(off, smpl):
        i = at[t]
        if t > off:
            zo, _, iO = news[t - 1]
            old[t] = A[:, st] - (A[:, zo] @ iO) @ Sp[t - 1][np.ix_(zo, st)]
            A = np.vstack([old[t] @ Ts.T, W])
        else:
            A = W
        nu[i] = nu_e - W @ r[t]
        C[i, i] = Ce - WN[t] @ W.T
        C[:i.start, i] = -A[:i.start] @ WN[t].T
        C[i, :i.start] = C[:i.start, i].T
    C = 0.5 * (C + C.T)
    # the same covariances through the states: transition given the data, cov(state after the period, w), the vectors q_k of _ckernels/csn_ss.c
    periods, after = range(off, smpl), []
    trans = np.zeros((smpl - off, len(st), len(st)))
    for t in periods:
        zo, _, iO = news[t]
        G = Sp[t][np.ix_(st, zo)] @ iO
        trans[t - off] = T[np.ix_(st, st)] - G @ T[np.ix_(zo, st)]
        after.append(W[:, st].T - G @ W[:, zo].T)
    groups = (trans, np.array(after), np.array([Ts.T @ WN[t].T for t in periods]), np.array([C[at[t], at[t]] for t in periods]), -nu.reshape(-1, ne)) if ne else None
    psi = {}

    def weights(keep):
        key = keep.tobytes()
        v = psi.get(key)
        if v is None:
            v = _ckernel.csn_gradient_groups(*groups, C, keep) if len(st) and np.count_nonzero(keep) > 2 * len(st) else None
            if v is None:
                v = np.zeros(q)
                k = np.flatnonzero(keep)
                if len(k):
                    v[k] = _sn.gradient_ratio(C[np.ix_(k, k)], nu[k])
            psi[key] = v
        return v

    def expect(m, var, cov, scale):
        """``m`` plus the effect of the skewness: ``var`` the variances, ``cov`` the covariances with w (q x variables)."""
        if prune_tol > 0:
            varies = ~(var < 1e-10 * scale)
            with np.errstate(all="ignore"):
                top = np.fmax.reduce(np.abs(cov[:, varies]) / np.sqrt(np.abs(var[varies])), axis=1, initial=0.0) if varies.any() else np.zeros(q)
            kept = ~(top < prune_tol * np.sqrt(np.abs(np.diag(C))))
        else:
            kept = np.ones(q, bool)
        return m + weights(kept) @ cov, kept
    scale_x = np.max([np.diag(s) for s in ([S0] + Sp if Q is None else Sp[1:])], axis=0)
    scale_e = np.diag(csn.Sigma)
    alphahat, etahat, alphahat0 = np.empty((n, smpl)), np.empty((neta, smpl)), None
    ES, noted = to_eta @ S_e, False
    B = np.zeros((q, n))                                                  # cov(w, x(t) | data) = -B * var(x(t) | data before t) for the w after period t
    for t in range(smpl - 1, -1, -1):
        upto = ne * max(t - off + 1, 0)
        if t < smpl - 1:
            B[at[t + 1]] = WN[t + 1]
            B[upto:] = B[upto:] @ Ls[t]
        cov, cu = np.empty((q, n)), np.empty((q, neta))
        cov[upto:], cu[upto:] = -B[upto:] @ Sp[t], -B[upto:] @ ES.T
        if t >= off:
            A = W if t == off else np.vstack([old[t] @ Ts.T, W])
            AN = A @ N[t]
            cov[:upto], cu[:upto] = A - AN @ Sp[t], -AN @ ES.T
            cu[at[t]] += W @ to_eta.T
        ms = mp[t] + Sp[t] @ r[t]
        SN = Sp[t] @ N[t]
        noted = noted or note(Sp[t]) or note(ES @ to_eta.T - ES @ N[t] @ ES.T)
        alphahat[:, t], kept = expect(ms, np.diag(Sp[t]) - np.einsum("ij,ij->i", SN, Sp[t]), cov, scale_x)
        if t or Q is None:
            var = np.einsum("ij,ij->i", ES, to_eta) - np.einsum("ij,ij->i", ES @ N[t], ES)
            etahat[:, t] = expect(to_eta @ (mu_e + S_e @ r[t]), var, cu, scale_e)[0]
    rho = None
    if Q is None:
        TS = S0 @ T.T
        B[at[0]] = WN[0]
        alphahat0 = expect(mu0 + TS @ r[0], np.diag(S0) - np.einsum("ij,ij->i", TS @ N[0], TS), -B @ TS.T, scale_x)[0]
    else:                                                                 # smoothed state 1 = mp[0] + Sp[0] @ rho: no inverse of Sp[0]
        rho = r[0] - weights(kept) @ B
    return alphahat, etahat, alphahat0, rho


def _blkdiag(A, B):
    out = np.zeros((A.shape[0] + B.shape[0], A.shape[1] + B.shape[1]))
    out[:A.shape[0], :A.shape[1]] = A
    out[A.shape[0]:, A.shape[1]:] = B
    return out


def kalman_smoother(Y, a, P, T, R, z, csn, H, *, kalman_tol=1e-10, prune_tol=0.01, mvnlogcdf=_sn.MENDELL, rng=None, replicate=False,
                    Q=None):
    """``kalman_smoother_pruned_skewed.m``: ``(alphahat, epsilonhat, etahat, alphahat0)``, the expectations of the smoothed states (all
    endogenous variables, decision-rule order), measurement errors, shocks, and of the initial state.  ``prune_tol`` prunes the
    distributions only where their expectations are taken.

    NaN in ``Y`` is a missing observation: the forward pass is that of :func:`kalman_filter`, and the backward pass does not use the
    observations; the measurement error of a missing observation is NaN.  With ``replicate`` every result is NaN then, as in Dynare (bug
    skew-missing-data), and singular values and variances that are rounding errors count (bug skew-smoother-rounding); otherwise those
    below 1e-10 of their scale are zero.

    ``Q``, the covariance matrix of the shocks: ``(a, P)`` gives the prediction ``(T a, P)`` for period 1, as in
    :func:`kalman_filter` with ``predicted``, and the shocks of period 1 and the initial state are the projections of the ordinary
    smoother."""
    al = _sn.algebra()
    pp, smpl = Y.shape
    n = T.shape[0]
    Z = np.zeros((pp, n))
    Z[np.arange(pp), z] = 1.0
    if smpl < 2:
        raise _sn.CSNError("kalman_smoother_pruned_skewed needs two observations or more")
    missing = np.isnan(Y)
    if missing.any():
        dynare_bug("skew-missing-data", replicate)
    seen = ~missing if missing.any() and not replicate else None
    rng = _stream(rng, mvnlogcdf)
    if replicate:
        dynare_bug("skew-smoother-rounding", replicate)
        pinv = al.pinv
    else:
        def pinv(A):
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
            k = s > 1e-10 * s[0]
            if (s[~k] > max(A.shape) * s[0] * _sn.EPS).any():            # those that Dynare inverts
                dynare_bug("skew-smoother-rounding", replicate)
            return (Vt[k].T / s[k]) @ U[:, k].T

    def note(A):
        """Says that Dynare's result depends on rounding: a singular value of a rounding error's size that its pinv inverts, or nearly."""
        s = np.linalg.svd(A, compute_uv=False)
        near = (s <= 1e-10 * s[0]) & (s > 0.1 * len(s) * s[0] * _sn.EPS)
        if near.any():
            dynare_bug("skew-smoother-rounding", replicate)
        return bool(near.any())
    inverse = pinv if al.rcond(T) < kalman_tol else (lambda A: _rl.inv(A, warn=False) if al.exact else np.linalg.inv(A))
    eta = shock_parameters(al, R, csn, False)
    _, S_e, G_e, nu_e, D_e = eta
    ne = G_e.shape[0]
    GS_e = al.mul(G_e, S_e)
    D22 = D_e + al.mul(GS_e, G_e.T)
    iRR = _inv(al, al.mul(R.T, R))
    A = np.hstack([al.mul(-iRR, R.T, T), al.mul(iRR, R.T)])
    if _without_inverse(al, a, P, T, S_e, Q is not None, mvnlogcdf, False, replicate):
        alphahat, etahat, alphahat0, r = _smoother_moments(Y, np.asarray(a, float), np.asarray(P, float), T, R, z, csn, np.zeros((pp, pp)) + H, eta,
                                                                GS_e, D22, prune_tol, seen, Q, note)
        if Q is not None:
            etahat[:, 0], alphahat0 = Q @ (R.T @ r), np.asarray(a, float) + P @ (T.T @ r)
        return alphahat, Y - al.mul(Z, alphahat), etahat, alphahat0
    mu0, S0, G0, n0, D0 = np.asarray(a, float), np.asarray(P, float), np.zeros((n, n)), np.zeros(n), np.eye(n)
    m_p, S_p, m_f, S_f, G_f, D_f = [], [], [], [], [], []
    Zall, Hall = Z, np.zeros((pp, pp)) + H
    mu, Sigma, Gamma, nu, Delta = mu0, S0, G0, n0, D0
    for t in range(smpl):                                  # (Dynare makes one more prediction, which nothing uses)
        if t == 0 and Q is not None:
            m, S, G, v, D = al.mul(T, mu0[:, None]).ravel(), S0, np.zeros((0, n)), np.zeros(0), np.zeros((0, 0))
        else:
            m, S, G, v, D = _predict(al, T, mu, Sigma, Gamma, nu, Delta, eta, GS_e, D22, inverse)
        m_p.append(m)
        S_p.append(S)
        o = slice(None) if seen is None else seen[:, t]
        if seen is not None:
            if not o.any():
                mu, Sigma, Gamma, nu, Delta = m, S, G, v, D
                m_f.append(mu)
                S_f.append(Sigma)
                G_f.append(Gamma)
                D_f.append(Delta)
                continue
            Z, H = Zall[o], Hall[np.ix_(o, o)]
        K = al.mul(S, Z.T, _inv(al, al.mul(Z, S, Z.T) + H))
        Ks = al.mul(G, K)
        e = Y[o, t] - al.mul(Z, m[:, None]).ravel()
        mu = m + al.mul(K, e[:, None]).ravel()
        Sigma = S - al.mul(K, Z, S)
        Sigma = 0.5 * (Sigma + Sigma.T)
        Gamma, nu, Delta = G, v - al.mul(Ks, e[:, None]).ravel(), 0.5 * (D + D.T)
        m_f.append(mu)
        S_f.append(Sigma)
        G_f.append(Gamma)
        D_f.append(Delta)

    def expect(m, S, G, v, D, scale):
        zero = None if replicate else np.diag(S) < 1e-10 * scale
        return _sn.mean(m, *_sn.prune(S, G, v, D, prune_tol, zero), mvnlogcdf, rng, replicate)
    # the scale of each variable; the arbitrary variances of lik_init=2 and 5 say nothing about it
    scale_x, scale_e = np.max([np.diag(S) for S in ([S0] + S_p if Q is None else S_p[1:])], axis=0), np.diag(csn.Sigma)
    alphahat, etahat = np.empty((n, smpl)), np.empty((len(csn.mu), smpl))
    nu_T = nu
    m1, S1 = m_f[-1], S_f[-1]                              # smoothed, period t + 1
    alphahat[:, -1] = expect(m1, S1, G_f[-1], nu_T, D_f[-1], scale_x)
    O = np.zeros((0, n))                                   # O_t{t+1} and Delta_tilde_t{t+1}
    Dt = np.zeros((0, 0))
    alphahat0 = None
    for t in range(smpl - 2, -2 if Q is None else -1, -1):  # t = -1: the initial state and the first shocks
        mf, Sf, Gf, Df = (m_f[t], S_f[t], G_f[t], D_f[t]) if t >= 0 else (mu0, S0, G0, D0)
        J = al.mul(Sf, T.T, pinv(S_p[t + 1]))
        ms = mf + al.mul(J, (m1 - m_p[t + 1])[:, None]).ravel()
        S = Sf + al.mul(J, S1 - S_p[t + 1], J.T)
        JS, SJ = al.mul(J, S1), al.mul(S1, J.T)
        Sj = np.block([[S, JS], [SJ, S1]])
        M = al.mul(SJ, pinv(S))
        N = al.mul(-G_e, T) + al.mul(G_e, M)
        W = S1 - al.mul(M, S, M.T)
        X = np.vstack([G_e, O]) if len(O) else G_e
        Dtn = (_blkdiag(D_e, Dt) if len(O) else D_e) + al.mul(X, W, X.T)
        q = Gf.shape[0]
        Gj = np.zeros((q + ne + len(O), 2 * n))
        Gj[:q, :n] = Gf
        Gj[q:q + ne, :n], Gj[q:q + ne, n:] = al.mul(-G_e, T), G_e
        Gj[q + ne:, n:] = O
        Dj = _blkdiag(_blkdiag(Df, D_e), Dt)
        On = np.vstack([N, al.mul(O, M)]) if len(O) else N
        Gs, Ds = np.vstack([Gf, On]), _blkdiag(Df, Dtn)
        my = al.mul(A, np.concatenate([ms, m1])[:, None]).ravel()
        Sy = al.mul(A, Sj, A.T)
        GSA = al.mul(Gj, Sj, A.T)
        iSy = pinv(Sy)
        Gy = al.mul(GSA, iSy)
        Dy = Dj + al.mul(Gj, Sj, Gj.T) - al.mul(GSA, iSy, GSA.T)
        state = expect(ms, S, Gs, nu_T, Ds, scale_x)
        if t >= 0:
            alphahat[:, t] = state
        else:
            alphahat0 = state
        etahat[:, t + 1] = expect(my, Sy, Gy, nu_T, Dy, scale_e)
        m1, S1, O, Dt = ms, S, On, Dtn
    if Q is not None:
        r = pinv(S_p[0]) @ (alphahat[:, 0] - m_p[0])
        etahat[:, 0], alphahat0 = Q @ (R.T @ r), mu0 + S0 @ (T.T @ r)
    return alphahat, Y - al.mul(Zall, alphahat), etahat, alphahat0
