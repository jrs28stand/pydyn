# This file is part of pydyn.
#
# It follows, and in places is a Python port of, matlab/estimation/dsge_likelihood.m (its analytic_derivation branch and
# compute_analytic_derivation_info), matlab/kalman/likelihood/{kalman_filter, kalman_filter_ss, computeDLIK,
# univariate_kalman_filter, univariate_kalman_filter_ss, univariate_computeDLIK, univariate_computeDstate}.m and
# matlab/optimization/{analytic_gradient_wrapper, penalty_objective_function}.m from Dynare 7.2
# (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Analytic score of the likelihood for estimation (the ``analytic_derivation`` option, order 1).

``Estimation.objective_score(theta)`` returns what Dynare's ``dsge_likelihood`` returns with ``options_.analytic_derivation``:
the objective (minus the log posterior kernel), Dynare's ``info`` code and penalty, the gradient of the objective (the
score of the likelihood minus the derivative of the log prior) and, with ``hessian='opg'``, the outer product of the
per-period scores.  The score follows Dynare's derivative Kalman filters recursion by recursion:

* the derivatives of the solution (``DT``, ``DYss``, ``DOm``) come from :mod:`pydyn.params_derivs`
  (``get_perturbation_params_derivs.m``) and are arranged as ``compute_analytic_derivation_info`` does (parameter order
  stderr of shocks, stderr of measurement errors, corr of shocks, corr of measurement errors, model parameters; zero slices for the
  measurement errors; ``DYss`` padded with zero columns), together with ``DH`` and the derivative ``DP`` of the initial
  covariance (Lyapunov equations);
* the multivariate filter is ``kalman_filter.m`` + ``computeDLIK.m`` (then ``kalman_filter_ss.m`` once the gain has
  converged), the univariate one ``univariate_kalman_filter.m`` + ``univariate_computeDLIK.m`` +
  ``univariate_computeDstate.m`` (+ ``_ss``), with the augmented state of Dynare 7.2 when the measurement errors are
  correlated.

The value of the objective is that of the ordinary likelihood (``Estimation._minus_loglik``), so a run with the analytic
gradient evaluates exactly the same objective as one without.  The ``full`` analytic Hessian of Dynare 7.2, which needs the
second derivatives of the solution, is replaced by central differences of the analytic score (see
:meth:`Estimation.analytic_hessian`).

Dynare mistakes corrected here (reproduced with ``replicate_dynare_bugs``): see the README, section "Dynare bugs pydyn
corrects" (the steady-state part of the filters accumulates the score of the presample periods, the initial covariance of
``lik_init=2`` with ``Harvey_scale_factor=0`` is taken as constant, csminwel and the other optimisers' re-evaluation of the
gradient is done at the wrong point).
"""
from __future__ import annotations

import re

import numpy as np

from . import _ckernel, kalman
from .kalman import _forecast_error_inverse
from .dynare_bugs import dynare_bug
from .reflapack import regroup as _regroup


#: subclasses of Estimation that keep the linear Gaussian likelihood (none yet)
SUPPORTED_CLASSES = ()


class AnalyticDerivationError(RuntimeError):
    """``analytic_derivation`` cannot be honoured (Dynare's own error message where Dynare refuses it too)."""


# ---------------------------------------------------------------------------------------------------- restrictions
def check_options(est):
    """Dynare's refusals (dynare_estimation_init.m, dsge_likelihood.m, dsge_conditional_likelihood_1.m) and pydyn's
    refusals of what Dynare handles wrongly or not at all.  Raises :class:`AnalyticDerivationError`."""
    from .estimation import EstimationError
    o = est.options
    if o["loglinear"]:
        raise EstimationError("The analytic_derivation and loglinear options are not compatible")
    if o["endogenous_prior"]:
        raise EstimationError("The analytic_derivation and endogenous_prior options are not compatible")
    if o["kalman_algo"] == 5:
        raise EstimationError("analytic derivation is incompatible with pruned skewed Kalman filter")
    if o["lik_init"] == 3:
        raise EstimationError("analytic derivation is incompatible with diffuse filter")
    if o["fast_kalman_filter"]:
        raise EstimationError("estimation option conflict: analytic_derivation isn't available for fast_kalman_filter")
    if o["heteroskedastic_filter"]:
        raise EstimationError("estimation option conflict: analytic_derivation isn't available for heteroskedastic_filter")
    if o.get("estimate_initial_states_endogenous_prior"):
        raise EstimationError("estimation option conflict: estimate_initial_states_endogenous_prior isn't available "
                              "for analytic_derivation")
    from . import options as _opt
    hess = _opt.matlab_option(est.model, "analytic_Hessian", default="")
    if not (isinstance(hess, str) and hess in ("", "full", "opg", "asymptotic")) and np.size(hess):
        # the four values give the same estimates in Dynare 7.2; only an unknown one matters
        raise EstimationError("options_.analytic_Hessian must be one of: '', 'full', 'opg', 'asymptotic'")
    if o["conditional_likelihood"]:
        raise EstimationError("The analytic_derivation and conditional_likelihood are not compatible!")
    if o["dsge_var"] is not None and o["dsge_var"] is not False:
        raise AnalyticDerivationError("analytic_derivation with dsge_var: Dynare's dsge_var_likelihood has no analytic score")
    if o["lik_init"] == 4:
        raise AnalyticDerivationError(
            "analytic_derivation with lik_init=4 is not supported: Dynare 7.2's score takes the initial covariance (the solution of the "
            "Riccati equation, which depends on the parameters) as constant, so it is wrong; use lik_init=1, or leave analytic_derivation out")
    if o["lik_init"] not in (1, 2):
        raise AnalyticDerivationError(f"analytic_derivation with lik_init={o['lik_init']} is not supported")


def check_data(est):
    """Refusals that depend on the data and the model (checked when the score is first needed)."""
    if est.missing and est.options["kalman_algo"] != 2:
        raise AnalyticDerivationError(
            "analytic_derivation with missing observations: Dynare's missing_observations_kalman_filter has no derivative "
            "recursion (Dynare stops with an indexing error), pydyn refuses it as well; kalman_algo=2 has one")
    if any(e is not None and set(re.findall(r"[A-Za-z_]\w*", str(e))) & set(est.model.param_names)
           for e in getattr(est, "_trend_expr", None) or ()):
        raise AnalyticDerivationError(
            "analytic_derivation with observation_trends whose slopes depend on parameters: Dynare ignores the dependence of the "
            "trends on the parameters (a wrong score), pydyn refuses it")


# ---------------------------------------------------------------------------------------------------- derivative inputs
def _bug(est):
    return bool(getattr(est.model, "_replicate_dynare_bugs", False))


def _numerical_mode(est):
    """``analytic_derivation_mode = -2`` (dynare_estimation_init.m): the steady state function changes parameter values
    when the estimated parameters are scaled by 1.01, so the derivatives of the steady state and of the Jacobian are
    numerical."""
    flag = getattr(est, "_ad_numerical", None)
    if flag is None:
        flag = False
        g = est._groups
        if g["p"]:
            from .steady import steady_state
            p = est.model_params(est.x0)
            idx = [k for _, k, _ in g["p"]]
            p[idx] = p[idx] * 1.01
            try:
                _, p2 = steady_state(est.model, p)
                flag = bool(np.any(np.asarray(p2) - p != 0) and np.any(np.asarray(p2)[np.isfinite(p2)] != p[np.isfinite(p2)]))
            except Exception:                              # noqa: BLE001  (Dynare would stop there as well)
                flag = False
        est._ad_numerical = flag
    return flag


def derivative_inputs(est, theta, ys, params, T, R, Q, H, Pstar_fn):
    """``compute_analytic_derivation_info``: DT, DYss, DOm, DH, DP, with the parameter index first (``(k, ...)`` arrays)."""
    from .params_derivs import perturbation_params_derivs, ParamsDerivsError
    from .perturbation import dr_ordering
    m = est.model
    g = est._groups
    nvx, nvn, ncx, ncn, npar = (len(g[s]) for s in ("vx", "vn", "cx", "cn", "p"))
    k = nvx + nvn + ncx + ncn + npar
    offset = nvx + nvn + ncx + ncn
    indp = [kk for _, kk, _ in g["p"]]
    indx = [kk for _, kk, _ in g["vx"]]
    indc = [pair for _, pair, _ in g["cx"]]
    Q_, Hm = est.covariances(theta)
    old = m.Sigma_e
    m.Sigma_e = np.array(Q_, float)
    try:
        D = perturbation_params_derivs(m, indp, indx, indc, ys=ys, params=params, order=1,
                                       qz_criterium=est.options["qz_criterium"], numerical=_numerical_mode(est))
    except ParamsDerivsError as exc:
        raise AnalyticDerivationError(f"analytic_derivation: {exc}") from None
    finally:
        m.Sigma_e = old
    order_var, _, counts = dr_ordering(m.lead_lag_incidence)
    n = m.n_endo
    inv = np.empty(n, int)
    inv[order_var] = np.arange(n)
    iv = inv[est._restrict]                                  # dr.restrict_var_list (DR positions, ascending)
    nstatic, nspred = counts["nstatic"], D["dghx"].shape[1]
    ntot_d = D["dghx"].shape[2]                              # nvx + ncx + npar
    DTfull = np.zeros((n, n, ntot_d))
    DTfull[:, nstatic:nstatic + nspred, :] = D["dghx"]
    DT_d = DTfull[np.ix_(iv, iv, np.arange(ntot_d))]
    DOm_d = D["dOm"][np.ix_(iv, iv, np.arange(ntot_d))]
    DYss_d = D["dYss"][iv, :]
    mm = len(iv)
    # estimation order: [vx, vn, cx, cn, p]; zero slices for the measurement errors
    DT = np.zeros((k, mm, mm))
    DOm = np.zeros((k, mm, mm))
    DYss = np.zeros((k, mm))
    DT[:nvx] = np.moveaxis(DT_d[:, :, :nvx], 2, 0)
    DOm[:nvx] = np.moveaxis(DOm_d[:, :, :nvx], 2, 0)
    DT[nvx + nvn:nvx + nvn + ncx] = np.moveaxis(DT_d[:, :, nvx:nvx + ncx], 2, 0)
    DOm[nvx + nvn:nvx + nvn + ncx] = np.moveaxis(DOm_d[:, :, nvx:nvx + ncx], 2, 0)
    DT[offset:] = np.moveaxis(DT_d[:, :, nvx + ncx:], 2, 0)
    DOm[offset:] = np.moveaxis(DOm_d[:, :, nvx + ncx:], 2, 0)
    DYss[offset:] = DYss_d.T
    if (est._calibrated_cov and nvx
            and any(k1 != k2 and kk in (k1, k2) for _, kk, _ in g["vx"] for k1, k2 in est._calibrated_cov)
            and not dynare_bug("ad-calibrated-shock-covariance", _bug(est), est.model)):
        # With estimated correlations set_all_parameters keeps the calibrated covariances of the shocks constant, whereas
        # get_perturbation_params_derivs differentiates the covariance matrix at constant correlations (Dynare mistake: the
        # derivative with respect to a standard deviation then counts a covariance that does not move)
        ghu = D["ghu"]
        for i, (_, kk, _) in enumerate(g["vx"]):
            S = D["dSigma_e"][:, :, i].copy()
            for k1, k2 in est._calibrated_cov:
                if k1 != k2 and kk in (k1, k2):
                    S[k1, k2] = S[k2, k1] = 0.0
            DOm[i] = (ghu @ S @ ghu.T)[np.ix_(iv, iv)]
    pp = len(est._mf)
    DH = np.zeros((k, pp, pp))
    o = nvx
    for i, (_, kk, _) in enumerate(g["vn"]):                 # standard deviations of measurement errors
        s = np.sqrt(Hm[kk, kk])
        DH[o + i, kk, :] = Hm[kk, :] / s
        DH[o + i, :, kk] = Hm[:, kk] / s
        DH[o + i, kk, kk] = 2 * s
        # calibrated covariances of the errors do not move (see above)
        if (any(k1 != k2 and kk in (k1, k2) for k1, k2 in est._calibrated_cov_ME)
                and not dynare_bug("ad-measurement-error-score", _bug(est), est.model)):
            for k1, k2 in est._calibrated_cov_ME:
                if k1 != k2 and kk in (k1, k2):
                    DH[o + i, k1, k2] = DH[o + i, k2, k1] = 0.0
    o += nvn + ncx
    for i, (_, (k1, k2), _) in enumerate(g["cn"]):           # correlations of measurement errors
        dh = np.sqrt(Hm[k1, k1]) * np.sqrt(Hm[k2, k2])
        DH[o + i, k1, k2] = dh
        DH[o + i, k2, k1] = dh
    # derivative of the initial covariance
    DP = np.zeros((k, mm, mm))
    lik_init = est.options["lik_init"]
    qz, ct = est.options["qz_criterium"], est.options["lyapunov_complex_threshold"]
    if lik_init == 1:
        Pstar = Pstar_fn()
        for i in range(nvx):
            DP[i] = kalman.lyapunov_symm(T, DOm[i], qz, ct)
        for i in range(ncx):
            DP[nvx + nvn + i] = kalman.lyapunov_symm(T, DOm[nvx + nvn + i], qz, ct)
        for j in range(npar):
            Dj = DT[offset + j]
            DP[offset + j] = kalman.lyapunov_symm(T, Dj @ Pstar @ T.T + T @ Pstar @ Dj.T + DOm[offset + j], qz, ct)
    elif lik_init == 2 and est.options["Harvey_scale_factor"] == 0 \
            and not dynare_bug("ad-initial-covariance", _bug(est), est.model):
        # Pstar = R Q R' (Dynare keeps DP at zero here: the derivative of the initial covariance is dropped)
        DP[:] = DOm
    return dict(k=k, DT=DT, DYss=DYss, DOm=DOm, DH=DH, DP=DP, mm=mm, pp=pp)


# ---------------------------------------------------------------------------------------------------- filters
def _failed(res):
    return res is None


def multivariate_filter(Y, a, P, T, QQ, H, z, D, kalman_tol, riccati_tol, presample, rescale, ss_presample_bug=False):
    """``kalman_filter.m`` (+ ``computeDLIK.m``, ``kalman_filter_ss.m``) with ``analytic_derivation``.  Returns
    ``(singular, DLIK, dlik)``: the score of minus the log likelihood (sum over the periods after the presample) and the
    ``(periods, k)`` scores of each period."""
    pp, smpl = Y.shape
    if not rescale:                                       # the code below, compiled (_ckernels/analytic_derivation.c)
        from . import _ckernel
        res = _ckernel.ad_filter_np(Y, a, P, T, QQ, H, z, D, kalman_tol, riccati_tol, presample,
                                    lambda: dynare_bug("ad-presample-score", ss_presample_bug), False)
        if res is not None:
            return False, res[0], res[1]
    k, mm = D["k"], D["mm"]
    DT, DYss, DOm, DH, DP = D["DT"], D["DYss"], D["DOm"], D["DH"], D["DP"].copy()
    z = np.asarray(z, int)
    Da = np.zeros((k, mm))
    DLIK = np.zeros(k)
    dlik = np.zeros((smpl, k))
    notsteady = True
    oldK = np.inf
    t = 0
    F_singular = True
    zz = np.ix_(z, z)
    K = iF = None
    DK = DF = None
    Tt = T.T
    while notsteady and t < smpl:
        v = Y[:, t] - a[z]
        F = P[zz] + H
        res = _forecast_error_inverse(F, kalman_tol, rescale)
        if res is None:
            return True, DLIK, dlik
        F_singular = False
        _, iF = res
        K = P[:, z] @ iF
        Ptmp = T @ (P - K @ P[z, :]) @ Tt + QQ
        tmp = a + K @ v
        # computeDKalman
        tmpP = P - K @ P[z, :]
        DF = DP[:, z][:, :, z] + DH
        DiF = -(iF @ DF @ iF)
        DK = DP[:, :, z] @ iF + P[:, z] @ DiF
        Dtmp = DP - DK @ P[z, :] - K @ DP[:, z, :]
        DP = DT @ tmpP @ Tt + T @ Dtmp @ Tt + T @ tmpP @ np.swapaxes(DT, 1, 2) + DOm
        DLt, Da = _dlik_step(v, tmp, T, K, iF, Da, DYss, DT, DK, DF, z)
        if t >= presample:
            DLIK = DLIK + DLt
        dlik[t] = DLt
        a = T @ tmp
        P = Ptmp
        notsteady = bool(np.max(np.abs(K.ravel() - oldK)) > riccati_tol)
        oldK = K.ravel()
        t += 1
    if F_singular:
        return True, DLIK, dlik
    s = t
    while t < smpl:                                       # kalman_filter_ss.m
        v = Y[:, t] - a[z]
        tmp = a + K @ v
        DLt, Da = _dlik_step(v, tmp, T, K, iF, Da, DYss, DT, DK, DF, z)
        if t >= presample or dynare_bug("ad-presample-score", ss_presample_bug):
            DLIK = DLIK + DLt
        dlik[t] = DLt
        a = T @ tmp
        t += 1
    return False, DLIK / 2, dlik / 2


def _dlik_step(v, tmp, T, K, iF, Da, DYss, DT, DK, DF, z):
    """The common part of computeDLIK.m (score of one period and update of the derivative of the state)."""
    Dv = -Da[:, z] - DYss[:, z]                                           # (k, pp)
    dtmp = Da + DK @ v + Dv @ K.T                                         # (k, mm)
    iFv = iF @ v
    tr = np.einsum("ij,kji->k", iF, DF)
    DL = tr + 2 * (Dv @ iFv) - np.einsum("i,kij,j->k", iFv, DF, iFv)      # v'(iF DF iF)v = (iF v)' DF (iF v) (iF symmetric)
    Da = DT @ tmp + dtmp @ T.T
    return DL, Da


def univariate_filter(Y, a, P, T, QQ, H1, Z, Zflag, D, kalman_tol, riccati_tol, presample, ss_presample_bug=False,
                      data_index=None, no_more_missing=0):
    """``univariate_kalman_filter.m`` (+ ``univariate_computeDLIK.m``, ``univariate_computeDstate.m``, ``_ss``) with
    ``analytic_derivation``.  ``Z`` is the index vector (``Zflag`` False) or the matrix (augmented state, ``Zflag`` True);
    ``D["DH"]`` is ``(k, pp)``.  Returns ``(nan, DLIK, dlik)``."""
    pp, smpl = Y.shape
    k = D["k"]
    mm = T.shape[0]
    if not Zflag and data_index is None and no_more_missing == 0 and _regroup():
        res = _ckernel.ad_univariate(Y, a, P, T, QQ, H1, Z, D, kalman_tol, riccati_tol, presample,
                                     lambda: dynare_bug("ad-presample-score", ss_presample_bug), False)
        if res is not None:
            return 0.0, res[0], res[1]
    DT, DYss, DOm, DH, DP = D["DT"], D["DYss"], D["DOm"], D["DH"], D["DP"].copy()
    C = Z
    DLIK = np.zeros(k)
    dlik = np.zeros((smpl, k))
    Da = np.zeros((k, mm))
    DDK = np.zeros((pp, k, mm))
    DDF = np.zeros((pp, k))
    K = np.full((mm, pp), np.nan)
    oldK = np.inf
    notsteady = True
    t = 0
    Tt = T.T
    P = np.array(P)
    a = np.array(a)
    while notsteady and t < smpl:
        P = (P + P.T) / 2
        for i, obs in enumerate(range(pp) if data_index is None else data_index[t]):       # d_index(i)
            if Zflag:
                zi = C[obs]
                pe = Y[obs, t] - zi @ a
                PZ = P @ zi
                Fi = zi @ PZ + H1[obs]
            else:
                zi = int(C[obs])
                pe = Y[obs, t] - a[zi]
                PZ = P[:, zi]
                Fi = PZ[zi] + H1[obs]
            if Fi > kalman_tol:
                Ki = PZ / Fi
                if t >= no_more_missing:
                    K[:, i] = Ki
                if Zflag:
                    Dv = -(Da @ zi) - DYss @ zi
                    DF = np.einsum("a,kab,b->k", zi, DP, zi) + DH[:, obs]
                    DK = (DP @ zi) / Fi - np.outer(DF, PZ) / Fi ** 2
                else:
                    Dv = -Da[:, zi] - DYss[:, zi]
                    DF = DP[:, zi, zi] + DH[:, obs]
                    DK = DP[:, :, zi] / Fi - np.outer(DF, PZ) / Fi ** 2
                DDK[i] = DK
                DDF[i] = DF
                DLt = DF / Fi + 2 * Dv / Fi * pe - pe ** 2 / Fi ** 2 * DF
                if t >= presample:
                    DLIK = DLIK + DLt
                dlik[t] += DLt
                Da = Da + DK * pe + Dv[:, None] * Ki[None, :]
                if Zflag:
                    DPz = DP @ zi
                else:
                    DPz = DP[:, :, zi]
                DP = DP - DPz[:, :, None] * Ki[None, None, :] - PZ[None, :, None] * DK[:, None, :]
                a = a + Ki * pe
                P = P - np.outer(PZ, Ki)
                P = (P + P.T) / 2
            elif Fi < 0:
                return np.nan, DLIK, dlik
        # univariate_computeDstate (notsteady)
        Da1 = Da @ Tt + DT @ a                                             # T*Da(:,j) + DT(:,:,j)*a
        DP = T @ DP @ Tt + DT @ P @ Tt + T @ P @ np.swapaxes(DT, 1, 2) + DOm
        Da = Da1
        a = T @ a
        P = T @ P @ Tt + QQ
        if t >= no_more_missing:
            diff = np.abs(K.ravel() - oldK)
            notsteady = bool(np.nanmax(diff) > riccati_tol) if not np.all(np.isnan(diff)) else False
            oldK = K.ravel().copy()
        t += 1
    while t < smpl:                                       # univariate_kalman_filter_ss.m
        PP = P
        for i in range(pp):
            if Zflag:
                zi = C[i]
                pe = Y[i, t] - zi @ a
                PPZ = PP @ zi
                Fi = zi @ PPZ + H1[i]
            else:
                zi = int(C[i])
                pe = Y[i, t] - a[zi]
                PPZ = PP[:, zi]
                Fi = PPZ[zi] + H1[i]
            if Fi > kalman_tol:
                Ki = PPZ / Fi
                a = a + Ki * pe
                PP = PP - np.outer(PPZ, Ki)
                # computeDLIK with notsteady = 0: the derivatives of F and K are those of the last non-steady period
                DK, DF = DDK[i], DDF[i]
                if Zflag:
                    Dv = -(Da @ zi) - DYss @ zi
                else:
                    Dv = -Da[:, zi] - DYss[:, zi]
                DLt = DF / Fi + 2 * Dv / Fi * pe - pe ** 2 / Fi ** 2 * DF
                # NB the update of a uses the pre-update prediction error, as in univariate_computeDLIK (Da = Da + DK*v + K*Dv)
                Da = Da + DK * pe + Dv[:, None] * Ki[None, :]
                if t >= presample or dynare_bug("ad-presample-score", ss_presample_bug):
                    DLIK = DLIK + DLt
                dlik[t] += DLt
        Da = Da @ Tt + DT @ a
        a = T @ a
        t += 1
    return 0.0, DLIK / 2, dlik / 2


# ---------------------------------------------------------------------------------------------------- the score
def score(est, theta, want_opg=False):
    """``(grad, hess_opg)`` of the objective at ``theta`` (the objective is defined there: ``_minus_loglik`` succeeded),
    ``grad`` a 1-d array.  ``hess_opg`` is None unless ``want_opg``."""
    check_data(est)
    o = est.options
    theta = np.asarray(theta, float)
    from . import reflapack as _rl
    if _rl.exact():
        from . import analytic_derivation_octave as _ado
        try:
            _ado.available(est.model)
            if _numerical_mode(est):
                raise _ado.NotPorted("analytic_derivation_mode = -2")
            return _score_octave(est, theta, want_opg)
        except _ado.NotPorted:
            pass                       # the general routines below: the same derivatives up to rounding
    Q, Hm = est.covariances(theta)
    ys, G, Hs, params = est.solve(theta)
    r = est._restrict
    T, R, z = G[np.ix_(r, r)], Hs[r, :], est._mf
    if est._filter_initial_state(ys, params) is not None:
        raise AnalyticDerivationError("analytic_derivation with a filter_initial_state block is not supported")
    const = ys[est._obs_decl]
    Y = est._observed(const, params)
    QQ = R @ Q @ R.T
    mm = T.shape[0]
    pp = len(z)
    qz, ct = o["qz_criterium"], o["lyapunov_complex_threshold"]
    cache = {}

    def Pstar_fn():
        if "P" not in cache:
            cache["P"] = kalman.lyapunov_symm(T, QQ, qz, ct)
        return cache["P"]

    D = derivative_inputs(est, theta, ys, params, T, R, Q, Hm, Pstar_fn)
    if o["lik_init"] == 1:
        P0 = Pstar_fn()
    else:
        P0 = o["Harvey_scale_factor"] * np.eye(mm)
        if o["Harvey_scale_factor"] == 0:
            P0 = T @ P0 @ T.T + QQ
    a0 = np.zeros(mm)
    a0 = T @ a0
    pre = int(o["presample"])
    kt, rt = o["kalman_tol"], o["riccati_tol"]
    bug = _bug(est)
    filt = est.last_filter
    if filt == "multivariate":
        singular, DLIK, dlik = multivariate_filter(Y, a0, P0, T, QQ, Hm, z, D, kt, rt, pre,
                                                   bool(o["rescale_prediction_error_covariance"]), bug)
        if singular:
            raise AnalyticDerivationError("the multivariate filter hit a singular forecast-error covariance during the score")
    else:
        correlated = bool(np.any(np.abs(Hm - np.diag(np.diag(Hm))) >= 1e-14))
        if est._groups["cn"] and not correlated and not dynare_bug("ad-univariate-correlation", bug, est.model):
            # Dynare takes the diagonal-H branch whenever the covariance matrix is diagonal at the evaluation point, which
            # drops the derivative with respect to an estimated correlation of the errors that happens to be exactly zero
            # (its score is then 0 instead of the true value); use the augmented state whenever such a parameter exists
            correlated = True
        k = D["k"]
        if np.all(Hm == 0):
            H1 = np.zeros(pp)
            Du = dict(D, DH=np.zeros((k, pp)))
            Zi, Zflag, Tu, QQu, Pu, au = z, False, T, QQ, P0, a0
        elif not correlated:
            H1 = np.diag(Hm).copy()
            Du = dict(D, DH=np.stack([np.diag(D["DH"][j]) for j in range(k)]))
            Zi, Zflag, Tu, QQu, Pu, au = z, False, T, QQ, P0, a0
        else:
            Z1 = np.zeros((pp, mm))
            Z1[np.arange(pp), z] = 1.0
            Zi, Zflag = np.hstack([Z1, np.eye(pp)]), True
            Tu = np.zeros((mm + pp, mm + pp))
            Tu[:mm, :mm] = T
            QQu = np.zeros((mm + pp, mm + pp))
            QQu[:mm, :mm] = QQ
            QQu[mm:, mm:] = Hm
            Pu = np.zeros((mm + pp, mm + pp))
            Pu[:mm, :mm] = P0
            Pu[mm:, mm:] = Hm
            au = np.zeros(mm + pp)
            H1 = np.zeros(pp)
            DTa = np.zeros((k, mm + pp, mm + pp))
            DTa[:, :mm, :mm] = D["DT"]
            DYa = np.zeros((k, mm + pp))
            DYa[:, :mm] = D["DYss"]
            DOa = np.zeros((k, mm + pp, mm + pp))
            DOa[:, :mm, :mm] = D["DOm"]
            DOa[:, mm:, mm:] = D["DH"]
            DPa = np.zeros((k, mm + pp, mm + pp))
            DPa[:, :mm, :mm] = D["DP"]
            DPa[:, mm:, mm:] = D["DH"]
            Du = dict(D, DT=DTa, DYss=DYa, DOm=DOa, DP=DPa, DH=np.zeros((k, pp)), mm=mm + pp)
        nan, DLIK, dlik = univariate_filter(Y, au, Pu, Tu, QQu, H1, Zi, Zflag, Du, kt, rt, pre, bug,
                                            data_index=est._data_index, no_more_missing=est._no_more_missing)
        if np.isnan(nan):
            raise AnalyticDerivationError("the univariate filter found a negative forecast-error variance during the score")
    dlnprior = est.prior.dlogpdf(theta)
    grad = DLIK - dlnprior
    hess = None
    if want_opg:
        dl = np.vstack([-dlnprior[None, :], dlik[pre:]])
        hess = dl.T @ dl
    return grad, hess


def _score_octave(est, theta, want_opg):
    """:func:`score` in Octave mode: dsge_likelihood.m's analytic derivation with Octave's operations
    (:mod:`pydyn.analytic_derivation_octave`), bit for bit."""
    from . import reflapack as _rl
    from . import analytic_derivation_octave as _ado
    from .perturbation import dr_ordering
    o = est.options
    Q, Hm = est.covariances(theta)
    ys, G, Hs, params = est.solve(theta)
    r = est._restrict
    T, R, z = G[np.ix_(r, r)], Hs[r, :], est._mf
    if est._filter_initial_state(ys, params) is not None:
        raise AnalyticDerivationError("analytic_derivation with a filter_initial_state block is not supported")
    order_var, state_var, _ = dr_ordering(est.model.lead_lag_incidence)
    ghx = G[np.ix_(order_var, state_var)]
    ghu = Hs[order_var, :]
    const = ys[est._obs_decl]
    Y = est._observed(const, params)
    QQ = _rl.mtimes(_rl.mtimes(R, Q), R.T)
    mm = T.shape[0]
    pp = len(z)
    if o["lik_init"] == 1:
        hit = est.__dict__.get("_ad_lik_P")
        if hit is not None and hit[0] == theta.tobytes():
            P0 = hit[1]
        else:
            P0 = kalman.lyapunov_solver(est.model, T, R, Q, o, QQ=QQ)
    else:
        P0 = o["Harvey_scale_factor"] * np.eye(mm)
        if o["Harvey_scale_factor"] == 0:
            P0 = T @ P0 @ T.T + QQ
    D = _ado.derivative_info(est, theta, ys, params, ghx, ghu, T, P0, Q, Hm)
    a0 = np.zeros(mm)
    pre = int(o["presample"])
    kt, rt = o["kalman_tol"], o["riccati_tol"]
    bug = _bug(est)
    k = D["k"]
    if est.last_filter == "multivariate":
        singular, DLIK, dlik = _ado.multivariate_filter(Y, a0, P0, T, QQ, Hm, z, D, kt, rt, pre,
                                                        bool(o["rescale_prediction_error_covariance"]), bug)
        if singular:
            raise AnalyticDerivationError("the multivariate filter hit a singular forecast-error covariance during the score")
    else:
        correlated = not bool(np.all(np.abs(Hm - np.diag(np.diag(Hm))) < 1e-14))
        if est._groups["cn"] and not correlated and not dynare_bug("ad-univariate-correlation", bug, est.model):
            correlated = True
        if np.all(Hm == 0):
            H1 = np.zeros(pp)
            Du = dict(D, DH=np.zeros((pp, k)))
            Zi, Zflag, Tu, QQu, Pu, au = z, False, T, QQ, P0, a0
        elif not correlated:
            H1 = np.diag(Hm).copy()
            Du = dict(D, DH=np.stack([D["DH"][j, j, :] for j in range(pp)]))
            Zi, Zflag, Tu, QQu, Pu, au = z, False, T, QQ, P0, a0
        else:
            Z1 = np.zeros((pp, mm))
            Z1[np.arange(pp), z] = 1.0
            Zi, Zflag = np.hstack([Z1, np.eye(pp)]), True
            Tu = np.zeros((mm + pp, mm + pp))
            Tu[:mm, :mm] = T
            QQu = np.zeros((mm + pp, mm + pp))
            QQu[:mm, :mm] = QQ
            QQu[mm:, mm:] = Hm
            Pu = np.zeros((mm + pp, mm + pp))
            Pu[:mm, :mm] = P0
            Pu[mm:, mm:] = Hm
            au = np.zeros(mm + pp)
            H1 = np.zeros(pp)
            n2 = mm + pp
            DTa = np.zeros((n2, n2, k))
            DTa[:mm, :mm] = D["DT"]
            DYa = np.zeros((n2, k))
            DYa[:mm] = D["DYss"]
            DOa = np.zeros((n2, n2, k))
            DOa[:mm, :mm] = D["DOm"]
            DOa[mm:, mm:] = D["DH"]
            DPa = np.zeros((n2, n2, k))
            DPa[:mm, :mm] = D["DP"]
            DPa[mm:, mm:] = D["DH"]
            Du = dict(D, DT=DTa, DYss=DYa, DOm=DOa, DP=DPa, DH=np.zeros((pp, k)), mm=n2)
        nan, DLIK, dlik = _ado.univariate_filter(Y, au, Pu, Tu, QQu, H1, Zi, Zflag, Du, kt, rt, pre, bug,
                                            data_index=est._data_index, no_more_missing=est._no_more_missing)
        if np.isnan(nan):
            raise AnalyticDerivationError("the univariate filter found a negative forecast-error variance during the score")
    dlnprior = est.prior.dlogpdf(theta)
    grad = DLIK - dlnprior
    hess = None
    if want_opg:
        dl = np.vstack([-dlnprior[None, :], dlik[pre:]])
        hess = _rl.mtimes(dl, dl, ta=True, same=True)
    return grad, hess
