# This file is part of pydyn.
#
# It follows matlab/+mom/*.m of Dynare 7.2 (Copyright (C) 2020-2026 Dynare Team, GPL-3.0-or-later; Willi Mutschler,
# Johannes Pfeifer), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Method of moments estimation: the numbers of Dynare's ``+mom`` toolbox (GMM, SMM and IRF matching).

=========================================  ==============================================================
this module                                m-file
=========================================  ==============================================================
:class:`MomentsEstimation`                 ``mom.objective_function`` (and what ``dynare_minimize_objective``,
                                           ``posterior_sampler`` and ``mode_check`` need of an objective)
:func:`matched_irfs_blocks`                ``mom.matched_irfs_blocks``
:func:`matched_moments_block`              ``mom.matched_moments_block``
:func:`get_data_moments`                   ``mom.get_data_moments``
:func:`optimal_weighting_matrix`           ``mom.optimal_weighting_matrix``
:func:`transform_prior_to_laplace_prior`   ``mom.transform_prior_to_laplace_prior``
:func:`standard_errors`, :func:`j_test`    ``mom.standard_errors``, ``mom.Jtest``
=========================================  ==============================================================

The statement ``method_of_moments`` (``mom.run`` with its options, results, files and figures) is
:mod:`pydyn.results_mom`.
"""
from __future__ import annotations

import collections
import contextlib
import math

import numpy as np

from . import reflapack as _rl
from .dynare_bugs import dynare_bug
from .estimation import (Estimation, EstimationError, _Rejected, _consistent_covariances, _info_penalty, _ispd, _pd_penalty,
                         nanmean0, steady_state_introduced_nan)
from .perturbation import BlanchardKahnError, SolverOptionError, dr_ordering
from .priors import Prior
from .steady import SteadyStateError, steady_state

__all__ = ["MomentsEstimation", "MomError", "matched_irfs_blocks", "matched_moments_block", "get_data_moments",
           "optimal_weighting_matrix", "transform_prior_to_laplace_prior", "standard_errors", "j_test"]


class MomError(EstimationError):
    """An ``error()`` of the toolbox; the text is Dynare's."""


# ====================================================================================== small linear algebra
def _mul(a, b):
    """``a*b`` (Octave's operators in Octave mode)."""
    return _rl.mtimes(a, b) if _rl.exact() else np.asarray(a) @ np.asarray(b)


def _mldivide_eye(a):
    """``a\\eye(n)``."""
    a = np.asarray(a, float)
    n = a.shape[0]
    if _rl.exact():
        from .matlab import mldivide
        return np.asarray(mldivide(a if n > 1 else np.float64(a[0, 0]), np.eye(n) if n > 1 else np.float64(1.0)), float).reshape(n, n)
    try:
        return np.linalg.solve(a, np.eye(n))
    except np.linalg.LinAlgError:
        return np.full((n, n), np.inf)


def chol_upper(a):
    """``chol(a)``: the upper factor, or None where Octave's ``chol`` stops (not positive definite)."""
    a = np.atleast_2d(np.asarray(a, float))
    if _rl.exact():
        r, flag = _rl.chol(a)
        return None if flag else np.atleast_2d(np.asarray(r, float))
    if not np.isfinite(a).all():
        return None
    try:
        return np.linalg.cholesky(a).T
    except np.linalg.LinAlgError:
        return None


# ====================================================================================== IRF matching blocks
def _vals(x):
    return np.asarray(x, float).ravel(order="F")


def matched_irfs_blocks(matched_irfs, matched_irfs_weights, varobs_id, exo_nbr, endo_names, exo_names,
                        replicate_dynare_bugs=False):
    """``[data_irfs, weight_mat, irf_index, max_irf_horizon] = mom.matched_irfs_blocks(...)``.

    ``matched_irfs``: a list of ``(variable, shock, rows)``, ``rows`` a list of ``(periods, values, weights)``;
    ``matched_irfs_weights``: a list of ``(var1, periods1, shock1, var2, periods2, shock2, values)``; ``varobs_id``: 0-based indices of
    the observed variables.  ``irf_index`` is 0-based and counts column by column in the array (horizon, observed variable, shock)."""
    err = "method_of_moments: "
    endo_names, exo_names, varobs_id = list(endo_names), list(exo_names), [int(v) for v in varobs_id]
    T = int(max(np.max(_vals(p)) for _, _, rows in matched_irfs for p, _, _ in rows))
    nobs = len(varobs_id)
    data = np.full((T, nobs, exo_nbr), np.nan)
    weight = {}

    def position(period, obs, shock):
        if period != int(period) or period < 1:
            raise MomError(f"{err}the 'periods' of matched_irfs must be positive integers")
        return int(period) - 1 + T * (obs + nobs * shock)
    for var, shock, rows in matched_irfs:
        iv, ishock = endo_names.index(var), exo_names.index(shock)
        if iv not in varobs_id:
            raise MomError(f"{err}You specified an IRF matching involving variable {var}, but it is not declared as a varobs!")
        io = varobs_id.index(iv)
        head = f"{err}You specified an IRF matching involving variable {var} and shock {shock}, but "
        allp, allv, allw = [], [], []
        for p, v, w in rows:
            p, v, w = _vals(p), _vals(v), _vals(w)
            if len(np.unique(p)) < len(p):
                raise MomError(head + "there were duplicate 'periods' in the specification!")
            v = np.repeat(v, len(p)) if len(v) == 1 else v
            if len(v) != len(p):
                raise MomError(head + "the length of 'periods' does not match the length of 'values'!")
            w = np.repeat(w, len(p)) if len(w) == 1 else w
            if len(w) != len(p):
                raise MomError(head + "the length of 'periods' does not match the length of 'weights'!")
            allp.append(p), allv.append(v), allw.append(w)
        allp, allv, allw = (np.concatenate(x) for x in (allp, allv, allw))
        # the m-file's "overall check" looks at the last row of periods only
        if len(np.unique(allp)) < len(allp) and not dynare_bug("mom-duplicate-irf-periods", replicate_dynare_bugs):
            raise MomError(head + "there were duplicate 'periods' in the specification!")
        for p, v, w in zip(allp, allv, allw):
            k = position(p, io, ishock)
            data[int(p) - 1, io, ishock] = v
            if w != 1:
                weight[k, k] = float(w)
    for var1, p1, shock1, var2, p2, shock2, vals in matched_irfs_weights:
        i1, i2 = endo_names.index(var1), endo_names.index(var2)
        for i, name in ((i1, var1), (i2, var2)):
            if i not in varobs_id:
                raise MomError(f"{err}You specified a weight for an IRF matching involving variable {name}, but it is not a varobs!")
        o1, o2, s1, s2 = varobs_id.index(i1), varobs_id.index(i2), exo_names.index(shock1), exo_names.index(shock2)
        p1, p2, vals = _vals(p1), _vals(p2), _vals(vals)
        head = f"{err}You specified a 'matched_irfs_weights' entry for an IRF matching involving {var1}/{shock1} and {var2}/{shock2},\n" + " " * 19
        if len(p1) != len(p2):
            raise MomError(head + "but the horizons do not have the same length!")
        if max(p1.max(), p2.max()) > T:
            raise MomError(head + "but the horizon is larger than the maximum one declared in the 'matched_irfs' block!")
        if len(vals) == 1 and len(p1) > 1:
            vals = np.repeat(vals, len(p1))
        if len(vals) != len(p1):
            raise MomError(head + "but the horizons do not match the length of 'weights'!")
        for a, b, w in zip(p1, p2, vals):
            k1, k2 = position(a, o1, s1), position(b, o2, s2)
            weight[k1, k2] = weight[k2, k1] = float(w)
    flat = data.ravel(order="F")
    index = np.flatnonzero(~np.isnan(flat))
    where = {int(k): j for j, k in enumerate(index)}
    W = np.eye(len(index))
    for (a, b), w in weight.items():
        if a in where and b in where:
            W[where[a], where[b]] = w
    return flat[index], W, index, T


# ====================================================================================== moments blocks
def matched_moments_block(moments, method, log=print):
    """``matched_moments = mom.matched_moments_block(matched_moments, mom_method)``: ``moments`` is a list of
    ``(variables, leads/lags, powers)`` (1-based declaration indices).  Duplicates are removed; for GMM the transformed form (powers
    written out, the latest period at 0, the period-0 variable first) is returned, for SMM the original one."""
    orig = [tuple(np.atleast_1d(np.asarray(x, float)).ravel() for x in m) for m in moments]
    if method == "GMM" and any(p.sum() > 2 for _, _, p in orig):
        raise MomError("method_of_moments: GMM does not yet support product moments higher than 2. Change your 'matched_moments' block!")
    new = []
    for v, lag, p in orig:
        if np.any(p > 1):
            r = p.astype(int)
            v, lag, p = np.repeat(v, r), np.repeat(lag, r), np.ones(int(r.sum()))
        lag = lag - lag.max()
        k = np.argsort(-lag, kind="stable")                      # sort(..., 'descend'): stable
        new.append((v[k], lag[k], p[k]))
    powers = np.array([p.sum() for _, _, p in new])
    keep = []
    for power in np.unique(powers):
        idx = np.flatnonzero(powers == power)
        rows = np.array([np.concatenate(new[i]) for i in idx])
        first = {}                                # unique(A, 'rows'): the index of the first of several equal rows
        for r, i in zip(rows.tolist(), idx):
            first.setdefault(tuple(r), i)
        keep += list(first.values())
    dup = np.setdiff1d(np.arange(len(orig)), keep)
    if dup.size:
        log("Duplicate declared moments found and removed in 'matched_moments' block in rows:\n %s." % "  ".join(str(d + 1) for d in dup))
        log("Dynare will continue with remaining moment conditions")
    src = orig if method == "SMM" else new
    return [src[i] for i in sorted(keep)]


def _omitnan_mean(y):
    """``mean(y, 'omitnan')`` of a column."""
    if _rl.exact():
        return float(nanmean0(y[:, None])[0])
    ok = ~np.isnan(y)
    n = int(np.count_nonzero(ok))
    return float(y[ok].sum() / n) if n else np.nan


def get_data_moments(data, obs_var, inv_order_var, moments, full=True):
    """``[data_moments, m_data] = mom.get_data_moments(data, obs_var, inv_order_var, matched_moments_)``.  ``obs_var``: the
    decision-rule positions (0-based) of the columns of ``data``; ``inv_order_var``: declaration index -> decision-rule position."""
    data = np.asarray(data, float)
    T = data.shape[0]
    n = len(moments)
    out, m_data = np.full(n, np.nan), np.full((T, n), np.nan) if full else None
    column = {int(v): k for k, v in enumerate(obs_var)}
    for jm, (v, lags, powers) in enumerate(moments):
        tmp = None
        for v1, lag, power in zip(v, lags, powers):
            x = data[:, column[int(inv_order_var[int(v1) - 1])]]
            lag, power = int(lag), int(power)
            y = np.full(T, np.nan)
            a, b = -min(lag, 0), T - max(lag, 0)
            src = x[max(lag, 0):T + min(lag, 0)]
            if a < b:
                y[a:b] = src if power == 1 else src * src if power == 2 else _pow(src, power)
            tmp = y if tmp is None else tmp * y
        out[jm] = _omitnan_mean(tmp)
        if full:
            tmp = tmp.copy()
            tmp[np.isnan(tmp)] = out[jm]
            m_data[:, jm] = tmp
    return out, m_data


def _pow(x, p):
    """``x.^p`` of an array with an integer exponent as Octave computes it (std::pow of each element; 2 and 3 are products)."""
    if _rl.exact() and p == 3:
        return x * x * x
    if _rl.exact():
        return np.array([math.pow(float(v), p) if v == v else np.nan for v in x])
    return x ** p


def moments_covariance(m_data, moments, q_lag):
    """The Newey-West (Bartlett kernel) covariance matrix of the moment conditions, ``S`` of ``mom.optimal_weighting_matrix``."""
    m_data = np.asarray(m_data, float)
    h = m_data - np.asarray(moments, float)[None, :]
    T, n = h.shape
    q = int(q_lag)

    def corr(v):
        if _rl.exact():
            # gamma = gamma + h(t-v,:)'*h(t,:), t = 1+v:T: a running sum of rank-one products
            a, b = h[:T - v], h[v:]
            if a.size * n < 1e7:
                return np.cumsum(a[:, :, None] * b[:, None, :], axis=0)[-1] / T
            acc = np.zeros((n, n))
            for t in range(a.shape[0]):
                acc = acc + a[t][:, None] * b[t][None, :]
            return acc / T
        return h[:T - v].T @ h[v:] / T
    S = corr(0)
    for i in range(1, q + 1):
        g = corr(i) if i < T else np.zeros((n, n))
        S = S + (1 - i / (q + 1)) * (g + g.T)
    return S


def optimal_weighting_matrix(m_data, moments, q_lag):
    """``W_opt = mom.optimal_weighting_matrix(m_data, moments, q_lag)``: the inverse of :func:`moments_covariance`."""
    W = _mldivide_eye(moments_covariance(m_data, moments, q_lag))
    return (W + W.T) / 2


def transform_prior_to_laplace_prior(prior, log=print):
    """``bayestopt_ = mom.transform_prior_to_laplace_prior(bayestopt_)``: non-normal priors become normal ones with the same mean and
    standard deviation (penalised estimation)."""
    shape = np.asarray(prior.shape).copy()
    if np.any((shape != 0) & (shape != 3)):
        log("\nNon-normal priors specified. Penalized estimation uses a Laplace type of approximation:"
            "\nOnly the prior mean and standard deviation are relevant, all other shape information, except for the parameter bounds, is ignored.\n\n")
        k = shape != 3
        shape[k] = 3
        p3, p4 = np.array(prior.p3, float), np.array(prior.p4, float)
        p3[k], p4[k] = -np.inf, np.inf
        prior = Prior(shape, np.array(prior.p1, float), np.array(prior.p2, float), p3, p4, names=prior.names,
                      replicate_dynare_bugs=getattr(prior, "replicate_dynare_bugs", False))
    inf = [n for n, s in zip(prior.names, prior.p2) if np.isinf(s)]
    if inf:
        log(f"The parameter(s) {', '.join(inf)} have infinite prior variance. This implies a flat prior.\n"
            "Dynare disables the matrix singularity warning")
    return prior


# ====================================================================================== the objective function
class MomentsEstimation(Estimation):
    """The estimation problem of ``method_of_moments``: :class:`~pydyn.estimation.Estimation` with ``mom.objective_function`` as the
    objective.  Its optimisers, samplers and posterior analyses are inherited.

    ``method`` is ``'GMM'``, ``'SMM'`` or ``'IRF_MATCHING'``; ``mom`` a dict with what ``mom.run`` puts together (see
    :mod:`pydyn.results_mom`): ``order``, ``pruning``, ``k_order_solver``, ``qz_criterium``, and for

    * IRF matching ``data_moments``, ``W``, ``Winv_logdet``, ``irf_index``, ``irf``, ``varobs_id``, ``relative_irf``, ``drop``, ``replic``,
      ``add_tiny_number_to_cholesky``, ``rng`` and ``transform`` (the ``irf_matching_file``: ``(irfs, params, Sigma_e, ys, theta) -> (irfs,
      error flag)`` with ``irfs`` of shape (horizon, endogenous, shocks));
    * GMM and SMM ``matched_moments``, ``prefilter``, ``ar`` and the weighting matrix's factor (:attr:`Sw`)."""
    checks_skewness = False           # mom/run.m does not call dynare_estimation_init.m
    ignores_skewness = "method_of_moments"

    handles_occbin = False
    #: the objective has no per-period contributions: newrat's outer product of gradients does as with ``df = []``
    no_contributions = True

    def __init__(self, model, method, mom, **options):
        self.method, self.mom = method, mom
        self.replicate = bool(getattr(model, "_replicate_dynare_bugs", False))     # for dynare_bug()
        self._irf_draws = {}
        self.moment_order = int(mom.get("order", 1))
        qz = mom.get("qz_criterium", 1 - 1e-6)
        # the samplers' fields that default_option_mom_values.m fills with their defaults: no request of the user
        given = model.options.get("estimation", {})
        model.options["estimation"] = {k: v for k, v in given.items() if not k.startswith(_SAMPLER_FIELDS)}
        super().__init__(model, None, **{**options, "order": 1, "qz_criterium": None, "lik_init": 1, "loglinear": False, "diffuse_filter": False,
                                         "kalman_algo": 0, "analytic_derivation": False, "prefilter": False, "endogenous_prior": False,
                                         "dsge_var": None, "heteroskedastic_filter": False, "conditional_likelihood": False,
                                         "fast_kalman_filter": False, "estimate_initial_states_endogenous_prior": False,
                                         "use_penalized_objective_for_hessian": False})
        model.options["estimation"] = given
        self.options["qz_criterium"] = float(qz)
        order_var, state_var, cnt = dr_ordering(model.lead_lag_incidence)
        self.order_var, self.state_var = np.asarray(order_var, int), np.asarray(state_var, int)
        # stochastic_solvers.m and irf.m: the rules of a linear model are those of order 1, whatever the order asked for
        from .optimal_policy import _hessian_eq_zero
        self.linear = self.moment_order > 1 and _hessian_eq_zero(model)
        if self.linear:
            if method != "IRF_MATCHING":             # IRF matching keeps the shock sizes of the higher orders (objective_function.m)
                self.moment_order = 1
        self.inv_order_var = np.empty(model.n_endo, int)
        self.inv_order_var[self.order_var] = np.arange(model.n_endo)
        self._state_rows = cnt["nstatic"] + np.arange(cnt["npred"] + cnt["nboth"])
        self.obs_var = self.inv_order_var[self._obs_decl]             # options_mom_.mom.obs_var (0-based)
        #: numbers of the last evaluation that computed the moments: ``Q``, ``model_moments``, ``irf_model_varobs``, ``params``
        self.last = {}
        self._rules_kept = collections.OrderedDict()                  # solutions of order 2 and 3 (_solution)
        self.vector_output = self.compute_derivs = False
        self.Sw = None

    # ------------------------------------------------------------------ data: none of the likelihood's
    def _setup_data(self, data):
        if self.method != "IRF_MATCHING":                          # makedataset.m
            self.options["prefilter"] = bool(self.mom.get("prefilter"))
            super()._setup_data(data)
            self.options["prefilter"] = False                       # (the likelihood's test of the steady state does not apply)
            return
        self.options_first_obs = self.options["first_obs"]
        self.first_date = None
        n = len(self.varobs)
        self.data = self.rawdata = self._alldata = np.zeros((0, n))
        self.nobs, self.missing, self._data_index, self._no_more_missing = 0, False, None, 0

    def jscale(self, mh_jscale=None):
        js, base = super().jscale(mh_jscale)
        if self.options["posterior_sampling_method"] == "slice":      # run.m sets bayestopt_.jscale for the other samplers only
            js = self.jscale_individual.copy()
        return js, base

    def _parallel_blocker(self):
        if self.method == "IRF_MATCHING" and (self.moment_order > 1 or self.mom.get("transform") is not None):
            return "the impulse responses use random numbers or a user's irf_matching_file"
        return super()._parallel_blocker()

    # ------------------------------------------------------------------ the model solution
    def _solution(self, theta, Q):
        """``compute_decision_rules``: ``(ys, params, dr)`` with ``dr`` in Dynare's layout; raises :class:`_Rejected` with the codes and
        penalties of ``mom.objective_function``."""
        try:
            if self.moment_order == 1 or self.linear:
                ys, G, H, params = self._solve_kept(theta)
                ov = self.order_var
                return ys, params, {"ys": ys, "ghx": G[np.ix_(ov, self.state_var)], "ghu": H[ov], "order_var": ov,
                                    "state_var": self.state_var, "order": 1, "pruning": False}
            m = self.model
            p_in = self.model_params(theta)
            # only the shocks' parameters moved (finite differences) or the point was solved before: the steady state and the rules
            # stay, but for the correction for risk
            key = None if self._reuse_plan() is None else (self._ss_context_key(), p_in.tobytes())
            hit = self._rules_kept.get(key) if key is not None else None
            if hit is not None:
                self._rules_kept.move_to_end(key)
                ys, params, dr, Q0, parts = hit
                if np.array_equal(Q, Q0):
                    return ys, params, dr
                if parts:
                    from .second_order import risk_correction
                    return ys, params, {**dr, **risk_correction(parts["LHS"], parts["RHS"], Q)}
            else:
                ys, params = steady_state(m, p_in)
                params = np.array(params, float)
                if steady_state_introduced_nan(m, p_in, params):
                    raise SteadyStateError("the steady-state computation made a parameter NaN (Dynare's info 24)", 24)
            parts = {}
            dr = self._higher_order_rules(ys, params, Q, parts)
            if key is not None:
                self._rules_kept[key] = ys, params, dr, np.array(Q, float), parts
                if len(self._rules_kept) > 16:
                    self._rules_kept.popitem(last=False)
            return ys, params, dr
        except SteadyStateError as exc:
            code = getattr(exc, "code", 20)
            i2 = getattr(exc, "info2", np.nan)
            raise _Rejected(f"steady state: {exc}", code, _info_penalty(code, i2), info=(code, i2)) from None
        except BlanchardKahnError as exc:
            info = getattr(exc, "info", None)
            code, pen = (int(info[0]), _info_penalty(int(info[0]), info[1])) if info is not None else self._bk_penalty(theta)
            raise _Rejected(f"solution: {exc}", code, pen, info=tuple(info) if info is not None else (code, pen)) from None

    def _higher_order_rules(self, ys, params, Q, parts=None):
        from .korder import KOrderError, k_order
        m, qz = self.model, self.options["qz_criterium"]
        korder = bool(self.mom.get("k_order_solver")) or self.moment_order > 2
        try:
            if self.moment_order == 2:
                kw = dict(ys=np.asarray(ys, float), params=params, pruning=bool(self.mom.get("pruning")), loglinear=False, qz_criterium=qz,
                          Sigma_e=Q)
                if not korder:                     # dyn_second_order_solver.m; the pruning tensors of the k-order library are not needed
                    from .second_order import second_order
                    return second_order(m, reduction=getattr(m, "_reduction_default", None), parts=parts, **kw)
                return k_order(m, order=2, **kw)
            return k_order(m, order=self.moment_order, ys=np.asarray(ys, float), params=params, pruning=bool(self.mom.get("pruning")),
                           loglinear=False, qz_criterium=qz, Sigma_e=Q)
        except SolverOptionError:
            raise
        except KOrderError as exc:
            # k_order_pert.m: every failure of the k-order library is info 9
            info = exc.info
            if korder or info is None:
                raise _Rejected(f"solution: {exc}", 9, 0.1) from None
            i2 = float(info[1]) if len(info) > 1 else np.nan
            raise _Rejected(f"solution: {exc}", int(info[0]), _info_penalty(int(info[0]), i2), info=tuple(info)) from None

    # ------------------------------------------------------------------ mom.objective_function
    def _minus_loglik(self, theta, return_lik=False, per_observation=False):
        """``fval`` of ``mom.objective_function`` without the log prior density of IRF matching (which :meth:`log_posterior` adds)."""
        if return_lik:
            raise NotImplementedError("method_of_moments: the objective has no per-period contributions (newrat's outer product of "
                                      "gradients, optim = ('Hessian', 0 or 2))")
        theta = np.asarray(theta, float)
        Q, H = self.covariances(theta)
        g = self._groups
        k = self._Q_check
        if g["cx"] and not _ispd(Q[np.ix_(k, k)]):
            raise _Rejected("covariance matrix of the structural shocks is not positive definite (info 43)", 43,
                            _pd_penalty(Q[np.ix_(k, k)]))
        k = self._H_check
        if (g["cn"] or self._calibrated_cov_ME) and not _ispd(H[np.ix_(k, k)]):
            raise _Rejected("covariance matrix of the measurement errors is not positive definite (info 44)", 44,
                            _pd_penalty(H[np.ix_(k, k)]))
        if self._calibrated_cov_ME and not _consistent_covariances(H):
            raise _Rejected("the calibrated covariances of the measurement errors are inconsistent with their variances (info 72)", 72,
                            float(sum(H[i, j] ** 2 for i, j in self._calibrated_cov_ME) * 2))
        ys, params, dr = self._solution(theta, Q)
        if self.method == "IRF_MATCHING":
            return self._irf_distance(theta, ys, params, dr, Q)
        return self._moment_distance(theta, ys, params, dr, Q, H)

    def log_prior(self, theta):
        """The log prior density for IRF matching; GMM and SMM use the prior as a penalty inside the objective."""
        return super().log_prior(theta) if self.method == "IRF_MATCHING" else 0.0

    def penalty_or_prior(self, theta):
        """``lnprior`` of ``mode_check.m``: the log prior density (IRF matching) or the penalty of the penalised GMM/SMM."""
        if self.method != "IRF_MATCHING" and self.mom.get("penalized"):
            d = np.asarray(theta, float) - self.prior.p1
            return _dot(d / np.asarray(self.prior.p2, float) ** 2, d)
        return float(self.prior.logpdf(theta))

    # -- IRF matching
    def model_irfs(self, ys, dr, Q, shocks=None):
        """The IRFs of ``mom.objective_function`` before the ``irf_matching_file``: (horizon, endogenous, shocks)."""
        from .moments import get_lower_cholesky_covariance
        from .simulate import irf, simulate_batch
        o, m = self.mom, self.model
        T, order = int(o["irf"]), self.moment_order
        cs = np.asarray(get_lower_cholesky_covariance(Q, o["add_tiny_number_to_cholesky"]), float)
        out = np.full((T, m.n_endo, m.n_exo), np.nan)
        shocks = list(range(m.n_exo)) if shocks is None else list(shocks)
        relative = bool(o["relative_irf"])
        with np.errstate(all="ignore"):
            if order == 1:
                ex = np.zeros((len(shocks), T, m.n_exo))
                for r, i in enumerate(shocks):
                    ex[r, 0] = cs[:, i]
                y = simulate_batch(dr, ex, order=1) - ys
                for r, i in enumerate(shocks):
                    out[:, :, i] = 100 * y[r] / cs[i, i] if relative else y[r]
                return out
            if self.linear:                          # irf.m at local_order 1: one deterministic response per shock
                ex = np.zeros((len(shocks), T, m.n_exo))
                for r, i in enumerate(shocks):
                    ex[r, 0] = cs[:, i] / cs[i, i] / 100 if relative else cs[:, i]
                y = simulate_batch(dr, ex, order=1) - ys
                for r, i in enumerate(shocks):
                    out[:, :, i] = y[r]
                return out
            drop, replic = int(o["drop"]), int(o["replic"])
            active = np.flatnonzero(np.diag(Q) != 0)
            # irf.m draws from the global stream at every call, so that two evaluations at the same parameters differ; the corrected
            # objective uses one set of draws, taken as SMM takes its own (run.m: a generator seeded with options_mom_.mom.seed)
            common = not dynare_bug("mom-irf-new-shocks-each-evaluation", self.replicate)
            kept = self._common_draws(T + drop, replic) if common else None
            for i in shocks:
                e1 = cs[:, i] / cs[i, i] / 100 if relative else cs[:, i]
                if common:
                    draws = kept[i][:, active, :]
                else:
                    # irf.m: replic draws randn(long+drop, nxs), one after the other
                    draws = np.stack([o["rng"].randn((T + drop, len(active))) for _ in range(replic)], axis=2)
                y = irf(dr, e1, Sigma_e=Q, periods=T, order=order, pruning=bool(o["pruning"]), drop=drop, replic=replic, draws=draws)
                if np.isnan(y).any() and not o["pruning"]:
                    raise _Rejected("simulations of the IRFs explode (info 181)", 181, 0.1)
                out[:, :, i] = y
        return out

    def _common_draws(self, periods, replic):
        """The shocks of every evaluation: for each shock of the model ``replic`` draws (periods, shocks), in the order in which the
        first evaluation would draw them.  A shock without variance keeps its column, so the draws of the others do not depend on it."""
        key = periods, replic
        if key not in self._irf_draws:
            from .octave_rng import OctaveRandom
            rng, n = OctaveRandom(float(self.mom["seed"])), self.model.n_exo
            self._irf_draws[key] = [np.stack([rng.randn((periods, n)) for _ in range(replic)], axis=2) for _ in range(n)]
        return self._irf_draws[key]

    def _irf_distance(self, theta, ys, params, dr, Q):
        o = self.mom
        transform = o.get("transform")
        # without a transformation and at order 1 only the matched shocks are needed
        full = transform is not None or self.moment_order > 1 or self.__dict__.get("want_all_irfs", False)
        irfs = self.model_irfs(ys, dr, Q, None if full else o["matched_shocks"])
        if transform is not None:
            irfs, check = transform(irfs, params, Q, ys, theta)
            if check:
                raise _Rejected("method_of_moments: the irf_matching_file reported an error (info 182)", 182, 0.1)
        varobs = irfs[:, o["varobs_id"], :]
        model_moments = varobs.ravel(order="F")[o["irf_index"]]
        d = o["data_moments"] - model_moments
        if o.get("W_diagonal") is not None:
            left = d * o["W_diagonal"]
        elif _rl.exact():
            left = _sequential_left_product(d, o["W"])
        else:
            left = d @ o["W"]
        q = _dot(left, d)
        self.last = dict(Q=q, model_moments=model_moments, irf_model_varobs=varobs, params=params, ys=ys)
        lnlik = o["mom_nbr"] / 2 * _LOG_HALF_PI - 1 / 2 * o["Winv_logdet"] - 1 / 2 * q
        if np.iscomplexobj(lnlik) and lnlik.imag != 0:
            raise _Rejected("the likelihood is a complex number (info 46)", 46, 0.1)
        if np.isinf(lnlik):
            raise _Rejected("the likelihood is Inf (info 50)", 50, 0.1)
        if np.isnan(lnlik):
            raise _Rejected("the likelihood is NaN (info 45)", 45, 0.1)
        return -float(lnlik)

    # -- GMM and SMM
    def _filter(self, y):
        """``get_filtered_time_series(y, zeros(1, n), options_mom_)``, the band-pass filter's lost rows as NaN."""
        from .moments import get_filtered_time_series
        o = self.mom["filter"]
        y = get_filtered_time_series(y, 0.0, o)
        if o["bandpass"]:
            pad = np.full((int(o["bandpass_K"]), y.shape[1]), np.nan)
            y = np.vstack([pad, y, pad])
        return y

    def set_data_moments(self):
        """``oo_.mom.data_moments`` and ``oo_.mom.m_data`` of run.m: first moments of the raw data, the others of the filtered (or
        demeaned) data."""
        mom = self.mom["matched_moments"]
        first = self.mom["first"] = np.array([np.abs(p).sum() == 1 for _, _, p in mom], bool)
        d, md = np.full(len(mom), np.nan), np.full((self.nobs, len(mom)), np.nan)
        groups = self.mom["groups"] = [[m for m, f in zip(mom, first) if f], [m for m, f in zip(mom, first) if not f]]
        for k, data, rows in ((first, self.rawdata, groups[0]), (~first, self._filter(self.data), groups[1])):
            d[k], md[:, k] = get_data_moments(data, self.obs_var, self.inv_order_var, rows)
        self.data_moments, self.m_data = d, md
        return d, md

    def simulated_model_moments(self, ys, dr, Q, H):
        """The SMM part of ``mom.objective_function``: the moments of one long simulation."""
        from .simulate import simulate
        o = self.mom
        shocks = o["shock_series"]
        active = np.flatnonzero(np.diag(Q) != 0)
        ex = np.zeros_like(shocks)
        ex[:, active] = _mul(shocks[:, active], self._chol_or_stop(Q[np.ix_(active, active)]))
        y = simulate(dr, ex, order=self.moment_order, pruning=bool(o["pruning"]))
        if not np.isfinite(y).all():
            raise _Rejected("simulated moments: the simulation contains NaN or Inf (info 180)", 180, 0.1)
        y = y[-o["long"]:, self._obs_decl]
        h = np.diag(H)
        if h.size and np.any(h != 0):
            k = np.flatnonzero(h != 0)
            me = np.zeros((o["long"], h.size))
            me[:, k] = _mul(o["ME_shock_series"][:, k], self._chol_or_stop(H[np.ix_(k, k)]))
            y = y + me
        out = np.full(o["mom_nbr"], np.nan)
        first, groups = o["first"], o["groups"]
        out[first] = get_data_moments(y, self.obs_var, self.inv_order_var, groups[0], full=False)[0]
        if o["prefilter"]:
            from .moments import _mean
            y = y - _mean(y)
        out[~first] = get_data_moments(self._filter(y), self.obs_var, self.inv_order_var, groups[1], full=False)[0]
        return out

    @staticmethod
    def _chol_or_stop(a):
        r = chol_upper(a)
        if r is None:
            raise MomError("chol: input matrix must be positive definite")
        return r

    def _lyapunov_options(self):
        o = self.mom
        return {"qz_criterium": self.options["qz_criterium"], "lyapunov_complex_threshold": o["lyapunov_complex_threshold"],
                "lyapunov_doubling_tol": o["lyapunov_doubling_tol"], "schur_vec_tol": o["schur_vec_tol"], "ar": int(o["ar"])}

    def pruned_moments(self, ys, dr, Q):
        """``pruned_SS.pruned_state_space_system`` for the observed variables: ``E_y``, ``Var_y`` and ``Var_yi`` (a list by lag)."""
        opt = self._lyapunov_options()
        nlags = opt["ar"]
        if _rl.exact():
            from .pruned_octave import pruned_system
            r = pruned_system(dr, Q, self._state_rows, self.obs_var, self.moment_order, nlags, opt,
                              replicate_dynare_bugs=bool(getattr(self.model, "_replicate_dynare_bugs", False)))
            return r["E_y"], r["Var_y"], r["Var_yi"]
        from . import moments as MO
        from .pruned_ss import PrunedStateSpaceMixin
        R = MO._Rules(self.model, dr)
        if self.moment_order == 1:
            r = PrunedStateSpaceMixin._pruned_first_order(R, Q, self.obs_var, opt, nlags, False)
            return r["E_y"], r["Var_y"], [r["Var_yi"][:, :, i] for i in range(nlags)]
        out = {}
        (MO._pruned_order3 if self.moment_order == 3 else MO._pruned_order2)(R, Q, self._obs_decl, opt, out)
        return out["E_y"], out["Var_y"], out["Var_yi"]

    def theoretical_model_moments(self, ys, dr, Q, H=None):
        """The GMM part of ``mom.objective_function``: the matched moments from the (pruned) state space."""
        E, V, Vi = self.pruned_moments(ys, dr, Q)
        o = self.mom
        pos = {int(v): k for k, v in enumerate(self._obs_decl)}
        out = np.empty(o["mom_nbr"])
        noise = np.zeros(o["mom_nbr"])              # the calibrated measurement errors' part of contemporaneous second moments
        for j, (v, lags, powers) in enumerate(o["matched_moments"]):
            i1 = pos[int(v[0]) - 1]
            if powers.sum() == 1:
                out[j] = E[i1]
                continue
            i2 = pos[int(v[1]) - 1]
            lag = -int(lags[1])
            c = V[i1, i2] if not np.any(lags) else Vi[lag - 1][i1, i2]
            out[j] = c if o["prefilter"] else c + E[i1] * E[i2]
            if H is not None and not np.any(lags):
                noise[j] = H[i1, i2]
        # measurement errors are independent over time and of the states: they are in no mean, lagged product or derivative.
        # Dynare 7.2 leaves M_.H out of GMM's model moments (SMM adds simulated errors to its simulation)
        if np.any(noise != 0) and not dynare_bug("mom-gmm-calibrated-measurement-error", self.replicate, self.model):
            out = out + noise
        return out

    def _moment_distance(self, theta, ys, params, dr, Q, H):
        o = self.mom
        try:
            model = self.theoretical_model_moments(ys, dr, Q, H) if self.method == "GMM" else self.simulated_model_moments(ys, dr, Q, H)
        except np.linalg.LinAlgError as exc:
            raise _Rejected(f"model moments: {exc}", 178, 0.1) from None
        derivs = None
        if self.compute_derivs:
            derivs = self.model_moments_params_derivs(theta, ys, params, dr, Q)
        r = _mul(self._scaled_Sw(), (self.data_moments - model)[:, None]).ravel()
        q = _dot(r, r)
        self.last = dict(Q=q, model_moments=model, params=params, ys=ys, model_moments_params_derivs=derivs)
        self._residuals = np.array([np.inf])
        self._residuals_jacobian = None
        if np.isinf(q):
            raise _Rejected("method_of_moments: the sum of squared residuals is Inf (info 177)", 177, 0.1)
        if np.isnan(q):
            raise _Rejected("method_of_moments: the sum of squared residuals is NaN (info 178)", 178, 0.1)
        fval = q
        if o["penalized"]:
            d, p2 = theta - self.prior.p1, np.asarray(self.prior.p2, float)
            r = np.concatenate([r, d / p2])
            fval = fval + self.penalty_or_prior(theta)
        self._residuals = r
        if derivs is not None and o["analytic_jacobian"]:
            Sw = self._scaled_Sw()
            J = np.column_stack([_mul(Sw, -derivs[:, k:k + 1]) for k in range(derivs.shape[1])])
            # df(jp) = dresiduals'*residuals + residuals'*dresiduals, with the penalty's derivative
            self._gradient = 2.0 * np.array([_dot(J[:, k], self._residuals[:len(J)]) for k in range(J.shape[1])])
            if o["penalized"]:
                J = np.vstack([J, np.diag(1.0 / p2)])
                self._gradient = self._gradient + 1.0 / p2 ** 2 * d + d / p2 ** 2
            self._residuals_jacobian = J
        return fval

    def model_moments_params_derivs(self, theta, ys, params, dr, Q):
        """Derivatives of the model moments with respect to the estimated parameters (GMM): the perturbation solution's
        (:mod:`pydyn.perturbation_params_derivs`) carried through the pruned state space (:mod:`pydyn.pruned_octave`)."""
        from .analytic_derivation import _bug
        from .perturbation_params_derivs import ParamsDerivsError
        from .pruned_octave import pruned_system
        o = self.mom
        try:
            D = self._solution_derivatives(theta, ys, params, dr, Q)
        except ParamsDerivsError as exc:
            raise MomError(f"analytic_standard_errors/analytic_jacobian: {exc}") from None
        r = pruned_system(dr, Q, self._state_rows, self.obs_var, self.moment_order, int(o["ar"]), self._lyapunov_options(), derivs=D,
                          replicate_dynare_bugs=_bug(self))
        E, dE, dV, dVi = np.asarray(r["E_y"]).ravel(), np.asarray(r["dE_y"]), r["dVar_y"], r["dVar_yi"]
        dE = dE.reshape(len(E), -1)
        pos = {int(v): k for k, v in enumerate(self._obs_decl)}
        out = np.empty((o["mom_nbr"], dE.shape[1]))
        for j, (v, lags, powers) in enumerate(o["matched_moments"]):
            a = pos[int(v[0]) - 1]
            if powers.sum() == 1:
                out[j] = dE[a]
                continue
            b = pos[int(v[1]) - 1]
            out[j] = dVi[-int(lags[1]) - 1][a, b] if np.any(lags) else dV[a, b]
            if not o["prefilter"]:
                out[j] = out[j] + dE[a] * E[b] + E[a] * dE[b]
        return out

    def _solution_derivatives(self, theta, ys, params, dr, Q):
        from .analytic_derivation import _bug
        from .perturbation_params_derivs import hold_covariances, solution_derivatives
        g = self._groups
        shocks, corr, pars = [k for _, k, _ in g["vx"]], [k for _, k, _ in g["cx"]], [k for _, k, _ in g["p"]]
        D, held = None, ()
        if not dynare_bug("ad-calibrated-shock-covariance", _bug(self), self.model):
            held = self._calibrated_cov
        numerical = self.mom["analytic_derivation_mode"] == -2
        if _rl.exact() and self.moment_order <= 2 and self.mom["analytic_derivation_mode"] != -1 and not (self.moment_order == 2 and held):
            from . import analytic_derivation_octave as AO       # the port of the m-file with Octave's operators
            with contextlib.suppress(AO.NotPorted):
                C = np.array(self._corr0, float)
                for i, (a, b) in enumerate(corr):
                    C[a, b] = C[b, a] = theta[len(shocks) + i]
                D = AO.perturbation_params_derivs(self.model, ys, params, dr["ghx"], dr["ghu"], np.asarray(Q, float), C, pars, shocks, corr,
                                                  numerical=numerical)
                if self.moment_order == 2:
                    D = AO.second_order_derivatives(self.model, D, dr, _numerical_dg2(self.model, D["_work"]) if numerical else None)
                D["n_shock_params"], D["indpstderr"], D["indpcorr"] = len(shocks) + len(corr), shocks, corr
                D["octave"] = True
                hold_covariances(D, held)
        if D is None:
            D = solution_derivatives(self.model, dr, Q, pars, shocks, corr, order=self.moment_order, params=params,
                                     mode=self.mom["analytic_derivation_mode"], qz_criterium=self.options["qz_criterium"], held_covariances=held,
                                     replicate_dynare_bugs=_bug(self))
        # dYss with the shocks' parameters (zero) in front
        D["dYss"] = np.hstack([np.zeros((D["dYss"].shape[0], D["n_shock_params"])), D["dYss"]])
        return D

    def objective_score(self, theta, hessian=""):
        """``mom.objective_function`` with ``compute_derivs`` and ``analytic_jacobian``: ``(fval, code, penalty, gradient, None)``; the gradient
        is NaN where the objective is not defined."""
        self.compute_derivs = True
        self._residuals_jacobian = None
        try:
            f, code, pen = self.objective(theta)
        finally:
            self.compute_derivs = False
        if code or self._residuals_jacobian is None:
            return f, code, pen, np.full(self.n, np.nan), None
        return f, code, pen, self._gradient, None

    def residuals_jacobian(self, theta):
        """``df`` with ``vector_output``: the Jacobian of :meth:`residuals`."""
        self.objective_score(theta)
        J = self._residuals_jacobian
        if J is None:
            return np.full((self.mom["mom_nbr"] + (self.n if self.mom["penalized"] else 0), self.n), np.nan)
        return J

    def _scaled_Sw(self):
        kept = self.__dict__.get("_Sw_kept")
        if kept is None or kept[0] is not self.Sw:
            kept = self._Sw_kept = (self.Sw, math.sqrt(self.mom["weighting_matrix_scaling_factor"]) * self.Sw)
        return kept[1]

    def residuals(self, theta):
        """``fval`` with ``options_mom_.mom.vector_output`` (lsqnonlin): the weighted moment differences, with the penalised estimator
        followed by the scaled deviations from the prior mean; ``huge_number`` in ``mom_nbr`` elements where the objective is not defined."""
        self._residuals = None
        _f, code, _p = self.objective(theta)
        huge = float(self.options["huge_number"])
        # objective_function.m gives mom_nbr numbers where the model cannot be solved, without those of the penalty
        if code and self.mom["penalized"] and not dynare_bug("mom-simplex-penalized", self.replicate):
            return np.full(self.mom["mom_nbr"] + self.n, huge)
        if code and (self._residuals is None or code not in (177, 178)):
            return np.full(self.mom["mom_nbr"], huge)
        return self._residuals


def _numerical_dg2(model, w):
    """``dg2`` of ``analytic_derivation_mode = -2`` (``fjaco``) for :func:`pydyn.analytic_derivation_octave.second_order_derivatives`."""
    from .analytic_derivation_octave import legacy_terms
    from .perturbation_params_derivs import _finite_differences
    rows, cols, _ = model.dynamic_sparse_derivs(2, w["y3n"], w["x"], w["params"], w["ys"])
    dg = _finite_differences(model, w["indpmodel"], w["params"], w["x"], 1e-5, 2)[1]
    return [legacy_terms(w, rows, cols, d[1]) for d in dg]


def sqrt_diag(V):
    """``sqrt(diag(V))``: complex where a variance is negative, as in Octave."""
    d = np.diag(np.asarray(V))
    with np.errstate(all="ignore"):
        if np.iscomplexobj(d) or np.any(d < 0):
            s = np.sqrt(d.astype(complex))
            s[np.isnan(d)] = np.nan
            return s if np.any(s.imag) else s.real
        return np.sqrt(d)


def standard_errors(est, theta, model_moments, model_moments_params_derivs, log=print, warn=None):
    """``[stderr_values, asympt_cov_mat] = mom.standard_errors(...)`` at ``theta``."""
    o = est.mom
    n = est.n
    nan = np.full(n, np.nan), np.full((n, n), np.nan)
    how = "" if _rl.exact() else o.get("standard_errors_method", "")
    if how == "adaptive":
        return adaptive_standard_errors(est, theta, model_moments, log, warn)
    if o.get("analytic_standard_errors"):
        log("\nComputing standard errors using analytical derivatives of moments")
        D = model_moments_params_derivs
        bad = np.flatnonzero(np.isnan(D).any(axis=0))
        if bad.size:
            for i in bad:
                log(f"No standard errors available for parameter {est.dynare_names()[i]}")
            warn("There are NaN in the analytical Jacobian of Moments. Check your bounds and/or priors, or use a different optimizer.")
            return nan
    else:
        log("\nComputing standard errors using numerical derivatives of moments")
        eps = float(o["se_tolx"])
        D = np.empty((len(model_moments), n))
        for i in range(n):
            val, info = [], []
            for step in (eps, -eps):
                x = np.array(theta, float)
                x[i] = x[i] + step
                est.last = {}
                code = est.objective(x)[1]
                info.append(code)
                val.append(est.last.get("model_moments"))
            if any(info):
                from .dynare_errors import get_error_message
                name = est.dynare_names()[i]
                head = f"method_of_moments: Cannot compute the Jacobian using finite differences for parameter {name}"
                if info[0] == 42:
                    warn(head + " due to hitting the upper bound - no standard errors available.")
                if info[1] == 41:
                    warn(head + " due to hitting the lower bound - no standard errors available.")
                if info[0] != 42 and info[1] != 41:
                    text = " ".join(get_error_message((c,), {}, []) if c else "" for c in info)
                    warn(f"{head} - no standard errors available\n {text}\nCheck your priors or use a different optimizer.")
                return nan
            D[:, i] = (val[0] - val[1]) / (2 * eps)
        if how == "check":
            kept = est.last
            with contextlib.suppress(EstimationError, np.linalg.LinAlgError, ArithmeticError):              # a check never stops a run
                _check_step(est, theta, D, model_moments, eps, warn)
            est.last = kept
    est.moments_jacobian = D
    T = float(est.nobs)
    # run.m stores SMM's factor 1+1/tau in options_mom_.mom, standard_errors.m looks for it in options_mom_ (and would multiply T by it)
    if est.method == "SMM" and not dynare_bug("mom-smm-variance-factor", est.replicate):
        T = T / o["variance_correction_factor"]
    Dt, Sw = D.T, est.Sw
    WW = _rl.mtimes(Sw, Sw, ta=True, same=True) if _rl.exact() else Sw.T @ Sw
    A = _mldivide_eye(_mul(_mul(Dt, WW), D))
    if est.Woptflag:
        cov = 1 / T * A
    else:
        S = _mldivide_eye(optimal_weighting_matrix(est.m_data, model_moments, o["bartlett_kernel_lag"]))
        cov = 1 / T * A
        for x in (Dt, WW, S, WW, D, A):
            cov = _mul(cov, x)
    return sqrt_diag(cov), cov


# ---- standard errors with steps chosen from the numbers (pydyn's own: options_.mom_standard_errors_method)
#: relative steps of :func:`adaptive_jacobian`, and the step's floor for a parameter near zero
_STEPS, _FLOOR = (1e-3, 1e-4, 1e-5, 1e-6), 1e-3
#: a standard error that moves by more than this (relative) with the error of the derivatives is reported as unreliable
_UNRELIABLE = 0.05


def _moments_at(est, x):
    est.last = {}
    return None if est.objective(x)[1] else np.array(est.last["model_moments"], float)


def _sandwich(est, D, model_moments, S=None):
    """The covariance matrix of ``standard_errors.m`` from a QR factorisation of the weighted Jacobian with columns of length one: ``D'WD`` is
    not formed (its condition number is the square) and the covariance of the moments is used as it is, not as the inverse of its inverse."""
    T = float(est.nobs)
    if est.method == "SMM" and not dynare_bug("mom-smm-variance-factor", est.replicate):
        T = T / est.mom["variance_correction_factor"]
    M = est.Sw @ D
    size = np.linalg.norm(M, axis=0)
    size[size == 0] = 1.0
    q, r = np.linalg.qr(M / size)
    try:
        G = np.linalg.solve(r, q.T) / size[:, None]
    except np.linalg.LinAlgError:
        return np.full((est.n, est.n), np.inf)
    if est.Woptflag:
        return G @ G.T / T
    G = G @ est.Sw
    return G @ (moments_covariance(est.m_data, model_moments, est.mom["bartlett_kernel_lag"]) if S is None else S) @ G.T / T


def adaptive_jacobian(est, theta):
    """``(D, E)``: the Jacobian of the model moments by central differences with four relative steps, a Richardson step between
    neighbours and, for each parameter, the pair that agrees best; ``E`` is the difference between the two.  A column is NaN where fewer than three of
    the steps have a solution on both sides."""
    theta = np.asarray(theta, float)
    D = E = None
    for i in range(est.n):
        d = []
        for r in _STEPS:
            h = r * max(abs(theta[i]), _FLOOR)
            up, down = theta.copy(), theta.copy()
            up[i] += h
            down[i] -= h
            a = _moments_at(est, up)
            b = None if a is None else _moments_at(est, down)
            d.append(None if b is None else (a - b) / (up[i] - down[i]))              # the step as it is in floating point
        rich = [(100 * b - a) / 99 for a, b in zip(d, d[1:]) if a is not None and b is not None]
        if D is None:
            D = np.full((est.mom["mom_nbr"], est.n), np.nan)
            E = D.copy()
        if len(rich) < 2:
            continue
        gap = [np.linalg.norm(est.Sw @ (a - b)) for a, b in zip(rich, rich[1:])]
        k = int(np.argmin(gap))
        D[:, i], E[:, i] = rich[k], rich[k + 1] - rich[k]
    return D, E


def adaptive_standard_errors(est, theta, model_moments, log=print, warn=None):
    """:func:`standard_errors` with :func:`adaptive_jacobian` and :func:`_sandwich`, whatever ``se_tolx`` and
    ``analytic_standard_errors`` say; warns where the result still moves with the error of the derivatives."""
    log("\nComputing standard errors using numerical derivatives of moments with adaptive steps")
    D, E = adaptive_jacobian(est, theta)
    est.moments_jacobian = D
    names = est.dynare_names()
    bad = np.flatnonzero(np.isnan(D).any(axis=0))
    if bad.size:
        warn("method_of_moments: no standard errors: the model cannot be solved on both sides of the estimate (or a bound is too close) for "
             + ", ".join(names[i] for i in bad))
        return np.full(est.n, np.nan), np.full((est.n, est.n), np.nan)
    cov = _sandwich(est, D, model_moments)
    se = sqrt_diag(cov)
    with np.errstate(all="ignore"):
        move = np.max([np.abs(sqrt_diag(_sandwich(est, D + s * E, model_moments)) / se - 1) for s in (1, -1)], axis=0)
    _warn_unreliable(names, move, warn, "The moments may not identify these parameters.")
    return se, cov


def _warn_unreliable(names, move, warn, advice):
    bad = [i for i in np.argsort(-np.nan_to_num(move, nan=np.inf)) if not move[i] <= _UNRELIABLE]
    if bad:
        warn("method_of_moments: numerical error in the derivatives of the moments makes standard errors unreliable, by roughly "
             + ", ".join(f"{100 * move[i]:.0f}% ({names[i]})" if np.isfinite(move[i]) and move[i] < 10 else f"more than 1000% ({names[i]})"
                         for i in bad) + f". {advice}")


def _check_step(est, theta, D, model_moments, eps, warn, points=8, draws=40):
    """Warns when ``se_tolx`` is too small (the default of the default mode; ``options_.mom_standard_errors_method = 'off'`` leaves it out).
    It does so for the rounding error of the moments.  That error is seen at ``points`` parameter vectors a few units in
    the last place away; the standard errors are then recomputed (linear algebra only) with random combinations of those errors in the
    columns of the Jacobian.  A step that is too large is not seen."""
    rng = np.random.default_rng(1)
    theta = np.asarray(theta, float)
    V = []
    for _ in range(points):
        x = theta * (1 + np.finfo(float).eps * rng.integers(-3, 4, est.n))
        v = _moments_at(est, x)
        if v is not None:
            V.append(v - D @ (x - theta))                                             # without what the parameters' change explains
    if len(V) < 2:
        return
    V = np.array(V)
    noise = (V - V.mean(0)).T / np.sqrt(len(V) - 1) / (np.sqrt(2) * eps)               # noise*N(0, I) has their covariance
    wrong = np.array([((x + eps) - (x - eps)) / (2 * eps) - 1 for x in theta])             # the step that was not taken exactly
    cov = None if est.Woptflag else moments_covariance(est.m_data, model_moments, est.mom["bartlett_kernel_lag"])
    with np.errstate(all="ignore"):
        se = sqrt_diag(_sandwich(est, D, model_moments, cov))
        if not np.all(np.isfinite(se) & (se != 0)):
            return                                                                    # singular: NaN or Inf in the table say so
        S = np.array([sqrt_diag(_sandwich(est, D * (1 + wrong) + noise @ rng.standard_normal((len(V), est.n)), model_moments, cov))
                      for _ in range(draws)])
        move = np.median(np.abs(S / se - 1), axis=0) / 0.6745
    adaptive = "options_.mom_standard_errors_method = 'adaptive'; before the statement (steps chosen for each parameter)"
    _warn_unreliable(est.dynare_names(), move, warn, (
        f"The step se_tolx={eps:g} is too small for the rounding error of the moments: use se_tolx=1e-5 (Dynare's default) or {adaptive}." if eps < 1e-5
        else f"Use {adaptive}; if the warning stays, the moments may not identify these parameters.")
        + " options_.mom_standard_errors_method = 'off'; leaves this check out.")


def j_test(est, theta, Q, model_moments):
    """``J_test = mom.Jtest(...)``: Hansen's test of the overidentifying restrictions (None when there are none)."""
    from scipy.special import gammaincc
    o = est.mom
    n = o["mom_nbr"] - est.n
    if n <= 0:
        return None
    fval = Q
    if not est.Woptflag:
        keep = est.Sw
        U = chol_upper(optimal_weighting_matrix(est.m_data, model_moments, o["bartlett_kernel_lag"]))
        if U is None:
            raise MomError("chol: input matrix must be positive definite")
        est.Sw = U
        try:
            est.last = {}
            fval, code = est.objective(theta)[:2]
            # fval is the minimised function: with a penalised estimator the distance of the parameters from the prior is in it
            if o["penalized"] and not code and not dynare_bug("mom-j-test-includes-penalty", est.replicate):
                fval = est.last["Q"]
        finally:
            est.Sw = keep
    factor = o.get("variance_correction_factor", 1.0)
    if est.method == "SMM" and not dynare_bug("mom-smm-variance-factor", est.replicate):
        factor = 1 / factor                  # the simulated moments add variance: the statistic is divided by 1+1/tau
    j = est.nobs * factor * fval / o["weighting_matrix_scaling_factor"]
    if _rl.exact():
        from .octave_specfun import gammainc
        p = 1 - float(np.ravel(gammainc(j / 2, n / 2))[0])          # 1-chi2cdf(j_stat, n)
    else:
        p = float(gammaincc(n / 2, j / 2))
    return dict(j_stat=float(j), degrees_freedom=float(n), p_val=p)


_SAMPLER_FIELDS = tuple(f"posterior_sampler_options.{k}." for k in ("rwmh", "tarb", "slice", "imh", "current_options"))
#: ``log(1/2/pi)``
_LOG_HALF_PI = math.log(1 / 2 / math.pi)


def _dot(a, b):
    if _rl.exact():
        return float(_rl.mtimes(np.asarray(a, float)[None, :], np.asarray(b, float)[:, None]).ravel()[0])
    return float(np.dot(a, b))


def _sequential_left_product(d, W):
    """``transpose(d)*W`` with a sparse ``W``: each column's nonzeros in turn."""
    out = np.zeros(W.shape[1])
    for j in range(W.shape[1]):
        s = 0.0
        for i in np.flatnonzero(W[:, j]):
            s += d[i] * W[i, j]
        out[j] = s
    return out
