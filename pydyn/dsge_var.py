# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 2006-2026 Dynare Team,
# https://www.dynare.org), modified in 2026: matlab/estimation/dsge_var_likelihood.m,
# matlab/estimation/var_sample_moments.m, matlab/estimation/check_dsge_var_model.m and the DSGE-VAR
# set-up of matlab/estimation/dynare_estimation_1.m and dynare_estimation_init.m.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""DSGE-VAR (Del Negro and Schorfheide, 2004): Dynare's ``dsge_var`` and ``dsge_varlag`` options.

The likelihood of a VAR(``dsge_varlag``) with a constant whose prior is centred on the DSGE model,
with weight ``dsge_prior_weight`` (a model parameter the preprocessor adds; calibrated with
``dsge_var=VALUE``, estimated with ``dsge_var`` and an ``estimated_params`` line). As in Dynare:

* the sample moments use ``dsge_varlag`` observations before ``first_obs`` as initial conditions, and
  the sample size ``T`` in the formulas is ``nobs`` (the number of observations the VAR is fitted on). Dynare uses
  ``nobs + dsge_varlag`` (``dataset_.nobs`` after ``makedataset`` added the initial conditions): pydyn does so only with
  ``replicate_dynare_bugs=True`` (``dsge-var-sample-size`` in docs/DYNARE_BUGS.md);
* measurement errors, correlated shocks, observation trends, missing observations and ``presample``
  are refused; the VAR always has a constant (``dynare_estimation_init.m`` sets ``noconstant = 0``).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

from .dynare_bugs import dynare_bug


def _kron(a, b):
    """``np.kron`` of two matrices (the same products), without its handling of other dimensions."""
    return (a[:, None, :, None] * b[None, :, None, :]).reshape(a.shape[0] * b.shape[0], a.shape[1] * b.shape[1])


def weight_value(model, params):
    if "dsge_prior_weight" not in model._ip:
        raise ValueError("dsge_var: the model has no dsge_prior_weight parameter (the preprocessor adds it "
                         "when the estimation command has the dsge_var option)")
    return float(params[model._ip["dsge_prior_weight"]])


def sample_moments(data, nlag):
    """``var_sample_moments.m`` with a constant: ``(mYY, mYX, mXX)`` from ``data`` (T_all, n), whose
    first ``nlag`` rows are the initial conditions."""
    data = np.asarray(data, float)
    Y = data[nlag:]
    N, n = Y.shape
    X = np.ones((N, n * nlag + 1))
    for lag in range(1, nlag + 1):
        X[:, (lag - 1) * n:lag * n] = data[nlag - lag:nlag - lag + N]
    from . import reflapack as _rl
    if _rl.exact():                         # Y'*Y and X'*X: dsyrk in Octave; Y'*X: dgemm
        return (_rl.mtimes(Y, Y, ta=True, same=True), _rl.mtimes(Y, X, ta=True),
                _rl.mtimes(X, X, ta=True, same=True))
    return Y.T @ Y, Y.T @ X, X.T @ X


def minus_loglik(T, R, Q, mf, constant, lam, nobs, nlag, moments, qz_criterium, complex_threshold=1e-15, extras=None):
    """Minus the DSGE-VAR log likelihood (``dsge_var_likelihood.m`` without the prior). Returns
    ``(lik, code, penalty)``: ``code`` is Dynare's info(1) when the likelihood is not defined
    (51: weight below (k + n) / T, 52 or 53: a covariance matrix is not positive definite), else 0.
    ``extras`` (a dict) receives dsge_var_likelihood.m's ``PHI_tilde``, ``SIGMA_u_tilde``, ``iXX`` and ``prior`` outputs (``prior``:
    ``SIGMA_u_star``, ``PHI_star``, ``ArtificialSampleSize = fix(lambda T)``, ``DF = ArtificialSampleSize - k - n``, ``iGXX_star``)."""
    from . import reflapack as _rl
    if _rl.exact():
        return _minus_loglik_octave(T, R, Q, mf, constant, lam, nobs, nlag, moments, qz_criterium, complex_threshold, extras)
    from .kalman import lyapunov_symm
    mYY, mYX, mXX = moments
    n = len(mf)
    k = n * nlag + 1
    TT = nobs
    if lam < (k + n) / TT:
        return np.inf, 51, abs(TT * lam - (k + n))
    c = np.asarray(constant, float)
    cc = np.outer(c, c)
    tmp0 = lyapunov_symm(T, R @ Q @ R.T, qz_criterium, complex_threshold)
    acov = [tmp0[np.ix_(mf, mf)] + cc]
    for _ in range(nlag):
        tmp0 = T @ tmp0
        acov.append(tmp0[np.ix_(mf, mf)] + cc)
    GYX = np.zeros((n, k))
    for i in range(nlag):
        GYX[:, i * n:(i + 1) * n] = acov[i + 1]
    GYX[:, -1] = c
    GXX = _kron(np.eye(nlag), acov[0])
    for i in range(1, nlag):
        GXX = GXX + _kron(np.diag(np.ones(nlag - i), i), acov[i]) + _kron(np.diag(np.ones(nlag - i), -i), acov[i].T)
    GXX = np.block([[GXX, _kron(np.ones((nlag, 1)), c[:, None])], [_kron(np.ones((1, nlag)), c[None, :]), np.ones((1, 1))]])
    GYY = acov[0]
    iGXX = np.linalg.inv(GXX)
    PHI_star = iGXX @ GYX.T
    SIGMA_u_star = GYY - GYX @ PHI_star
    ok, pen = _ispd(SIGMA_u_star)
    if not ok:
        return np.inf, 53, pen
    if np.isfinite(lam):
        t0 = lam * TT * acov[0] + mYY
        t1 = lam * TT * GYX + mYX
        t2 = np.linalg.inv(lam * TT * GXX + mXX)
        S = t0 - t1 @ t2 @ t1.T
        ok, pen = _ispd(S)
        if not ok:
            return np.inf, 52, pen
        S = S / (TT * (1 + lam))
        if extras is not None:
            extras.update(PHI_tilde=t2 @ t1.T, SIGMA_u_tilde=S, iXX=t2, prior=_prior_output(SIGMA_u_star, PHI_star, lam, TT, k, n, iGXX))
        j = np.arange(1, n + 1)
        prodlng1 = np.sum(gammaln(0.5 * ((1 + lam) * TT - k + 1 - j)))
        prodlng2 = np.sum(gammaln(0.5 * (lam * TT - k + 1 - j)))
        ld = lambda A: np.log(np.linalg.det(A))  # noqa: E731
        lik = (0.5 * n * ld(lam * TT * GXX + mXX)
               + 0.5 * ((lam + 1) * TT - k) * ld((lam + 1) * TT * S)
               - 0.5 * n * ld(lam * TT * GXX)
               - 0.5 * (lam * TT - k) * ld(lam * TT * SIGMA_u_star)
               + 0.5 * n * TT * np.log(2 * np.pi)
               - 0.5 * np.log(2) * n * ((lam + 1) * TT - k)
               + 0.5 * np.log(2) * n * (lam * TT - k)
               - prodlng1 + prodlng2)
    else:
        iS = np.linalg.inv(SIGMA_u_star)
        lik = TT * (np.log(np.linalg.det(SIGMA_u_star)) + n * np.log(2 * np.pi)
                    + np.trace(iS @ (mYY - (mYX @ PHI_star).T - mYX @ PHI_star + PHI_star.T @ mXX @ PHI_star) / TT))
        lik = 0.5 * lik
        if extras is not None:
            extras.update(PHI_tilde=PHI_star, SIGMA_u_tilde=SIGMA_u_star, iXX=iGXX,
                          prior=_prior_output(SIGMA_u_star, PHI_star, lam, TT, k, n, iGXX))
    if np.isinf(lik):
        return np.inf, 50, 0.1
    if np.isnan(lik):
        return np.inf, 45, 0.1
    if np.iscomplexobj(lik) and np.imag(lik) != 0:
        return np.inf, 46, 0.1
    return float(np.real(lik)), 0, 0.0


def _prior_output(SIGMA_u_star, PHI_star, lam, TT, k, n, iGXX):
    """The ``prior`` output of dsge_var_likelihood.m (nargout == 11)."""
    size = float(np.trunc(lam * TT)) if np.isfinite(lam) else float(lam * TT)       # fix(Inf) is Inf
    return dict(SIGMA_u_star=SIGMA_u_star, PHI_star=PHI_star, ArtificialSampleSize=size, DF=size - k - n, iGXX_star=iGXX)


def _minus_loglik_octave(T, R, Q, mf, constant, lam, nobs, nlag, moments, qz_criterium, complex_threshold, extras):
    """dsge_var_likelihood.m statement for statement with Octave's operations (reference BLAS products in the m-file's order,
    Octave's inv and det (pydyn.octave_la), the C library's log and lgamma, sequential sums)."""
    from . import octave_la as _ola, reflapack as _rl
    from .kalman import lyapunov_symm_octave, _seqsum
    mt = _rl.mtimes
    mYY, mYX, mXX = moments
    mf = np.asarray(mf, int)
    n = len(mf)
    k = n * nlag + 1
    TT = nobs
    if lam < (k + n) / TT:
        return np.inf, 51, abs(TT * lam - (k + n))
    c = np.asarray(constant, float).reshape(1, -1)              # constant is a row vector
    cc = mt(c, c, ta=True)                                       # constant'*constant
    tmp0 = lyapunov_symm_octave(T, mt(mt(R, Q), R, tb=True), qz_criterium, complex_threshold)
    acov = [tmp0[np.ix_(mf, mf)] + cc]
    for _ in range(nlag):
        tmp0 = mt(T, tmp0)
        acov.append(tmp0[np.ix_(mf, mf)] + cc)
    GYX = np.zeros((n, k))
    for i in range(nlag):
        GYX[:, i * n:(i + 1) * n] = acov[i + 1]
    GYX[:, -1] = c.ravel()
    GXX = _kron(np.eye(nlag), acov[0])
    for i in range(1, nlag):
        GXX = GXX + _kron(np.diag(np.ones(nlag - i), i), acov[i])
        GXX = GXX + _kron(np.diag(np.ones(nlag - i), -i), acov[i].T)
    GXX = np.block([[GXX, _kron(np.ones((nlag, 1)), c.T)], [_kron(np.ones((1, nlag)), c), np.ones((1, 1))]])
    GYY = acov[0]
    iGXX = _ola.inv(GXX)
    PHI_star = mt(iGXX, GYX, tb=True)
    SIGMA_u_star = GYY - mt(GYX, PHI_star)
    ok, pen = _ispd(SIGMA_u_star)
    if not ok:
        return np.inf, 53, pen
    lg = _rl.lgamma
    if np.isfinite(lam):
        w = lam * TT
        t0 = w * acov[0] + mYY
        t1 = w * GYX + mYX
        t2 = _ola.inv(w * GXX + mXX)
        S = t0 - mt(mt(t1, t2), t1, tb=True)
        ok, pen = _ispd(S)
        if not ok:
            return np.inf, 52, pen
        S = S / (TT * (1 + lam))
        if extras is not None:
            extras.update(PHI_tilde=mt(t2, t1, tb=True), SIGMA_u_tilde=S, iXX=t2,
                          prior=_prior_output(SIGMA_u_star, PHI_star, lam, TT, k, n, iGXX))
        j = np.arange(1, n + 1, dtype=float)
        prodlng1 = _seqsum([lg(v) for v in (0.5 * ((1 + lam) * TT - k + 1 - j))])
        prodlng2 = _seqsum([lg(v) for v in (0.5 * (lam * TT - k + 1 - j))])

        def ld(A):
            d = float(_ola.det(A))
            return math.log(d) if d > 0 else (complex(math.log(-d), math.pi) if d < 0 else -math.inf)
        lik = (0.5 * n * ld(w * GXX + mXX)
               + 0.5 * ((lam + 1) * TT - k) * ld((lam + 1) * TT * S)
               - 0.5 * n * ld(w * GXX)
               - 0.5 * (w - k) * ld(w * SIGMA_u_star)
               + 0.5 * n * TT * math.log(2 * math.pi)
               - 0.5 * math.log(2) * n * ((lam + 1) * TT - k)
               + 0.5 * math.log(2) * n * (w - k)
               - prodlng1 + prodlng2)
    else:
        iS = _ola.inv(SIGMA_u_star)
        mYXP = mt(mYX, PHI_star)
        M = mYY - mYXP.T - mYXP + mt(mt(PHI_star, mXX, ta=True), PHI_star)
        tr = _seqsum(np.diag(mt(iS, M) / TT))
        d = float(_ola.det(SIGMA_u_star))
        lik = TT * ((math.log(d) if d > 0 else complex(math.log(-d), math.pi) if d < 0 else -math.inf)
                    + n * math.log(2 * math.pi) + tr)
        lik = 0.5 * lik
        if extras is not None:
            extras.update(PHI_tilde=PHI_star, SIGMA_u_tilde=SIGMA_u_star, iXX=iGXX,
                          prior=_prior_output(SIGMA_u_star, PHI_star, lam, TT, k, n, iGXX))
    if np.isinf(lik):                        # dsge_var_likelihood.m: isinf, isnan, then imag
        return np.inf, 50, 0.1
    if np.isnan(lik):
        return np.inf, 45, 0.1
    if np.iscomplexobj(lik) and np.imag(lik) != 0:
        return np.inf, 46, 0.1
    return float(np.real(lik)), 0, 0.0


def _ispd(A):
    """``ispd.m``: (is positive definite, penalty = sum of the absolute negative eigenvalues)."""
    try:
        np.linalg.cholesky(A)
        return True, 0.0
    except np.linalg.LinAlgError:
        ev = np.linalg.eigvalsh((A + A.T) / 2)
        return False, float(np.sum(np.abs(ev[ev < 0])))


def check_model(est):
    """``check_dsge_var_model.m`` and the other refusals of Dynare."""
    m, o = est.model, est.options
    if getattr(est, "_groups", {}).get("vn") or getattr(est, "_groups", {}).get("cn") or m.measurement_errors or getattr(m, "me_cov", None):
        raise ValueError("Estimation::DsgeVarLikelihood: Measurement errors are not allowed!")
    S = m.Sigma_e
    if getattr(est, "_groups", {}).get("cx") or (S.shape[0] > 1 and np.any(np.tril(S, -1) != 0)):
        raise ValueError("Estimation::DsgeVarLikelihood: Structural innovations cannot be correlated using "
                         "Dynare's interface! Introduce the correlations in the model block instead.")
    if getattr(est, "_trend_expr", None) is not None:
        raise ValueError("Estimation::DsgeVarLikelihood: Linear trend is not yet implemented!")
    if int(o["presample"]) != 0:
        raise ValueError("DSGE-VAR does not support the presample option.")
    if est.missing:
        raise ValueError("Estimation::DsgeVarLikelihood: I cannot estimate a DSGE-VAR model with missing observations!")
    if o.get("heteroskedastic_filter") and not dynare_bug("heteroskedastic-filter-ignored", getattr(m, "_replicate_dynare_bugs", False), m):
        raise ValueError("Estimation::DsgeVarLikelihood: heteroskedastic_filter cannot be used with dsge_var: the DSGE-VAR takes the model's "
                         "unconditional moments, which are those of constant shock variances. Leave out heteroskedastic_filter, or "
                         "estimate without dsge_var")
    if m.declared.initial_state is not None:
        if not getattr(m, "_replicate_dynare_bugs", False):
            raise ValueError("Estimation::DsgeVarLikelihood: filter_initial_state cannot be used with dsge_var: the DSGE-VAR takes the model's "
                             "unconditional moments and has no initial state. Leave out the block, or estimate without dsge_var (Dynare 7.2 "
                             "ignores the block without a message)")
        from .dynare_bugs import warn_outer
        warn_outer("filter_initial_state has no effect with dsge_var, as in Dynare 7.2 (replicate_dynare_bugs)", UserWarning)
    if int(o["lik_init"]) != 1:
        raise NotImplementedError("DSGE-VAR needs a stationary model (lik_init=1)")
