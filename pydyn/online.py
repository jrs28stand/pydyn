# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The online particle sampler of Liu and West (2001), ``posterior_sampling_method='online'``: a port of Dynare 7.2's
``matlab/estimation/online/online_auxiliary_filter.m`` and ``matlab/nonlinear-filters/solve_model_for_online_filter.m``.

One cloud of particles carries states and parameters together and goes through the sample once, one observation at a
time.  The final cloud of parameters stands for the posterior.  It is an approximation whose error does not vanish as the
sample grows and is not measured by anything the run reports: see docs/ONLINE.md before using its results."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import _parallel
from . import nonlinear_filters as nlf
from . import nonlinear_options as nlo
from .nonlinear_filters_corrected import _first_stage_scale, semidefinite_root, student_log_density
from . import reflapack as _rl
from .dynare_bugs import dynare_bug, scoped, warn_outer
from .octave_rng import OctaveRandom

class _Kept(dict):
    """A dictionary that works out what it does not have."""

    def __init__(self, f):
        self.f = f

    def __missing__(self, k):
        self[k] = v = self.f(k)
        return v


#: default_option_values.m (posterior_sampler_options.online)
DEFAULTS = dict(particles=5000, liu_west_delta=0.99, liu_west_max_resampling_tries=5000, second_resampling=False)


_LGAMMA = _Kept(lambda p: math.lgamma((3 + p) / 2) - math.lgamma(1.5))
_LOG3PI = math.log(3 * math.pi)


class OnlineError(Exception):
    pass


class OnlineSpreadAdvice(UserWarning):
    """Advice, not a fault of Dynare: the particles carry too little information for the spread that the online sampler reports."""


#: the run stops once the standard deviation of a parameter over the particles is not above this share of its value in the prior cloud
COLLAPSED = 1e-6
_ADVICE = "Use more particles, or another sampler (docs/ONLINE.md, \"When the particles collapse\")"


def _check_cloud(names, std, prior_std, neff, t, rep):
    """After period ``t`` (from 0): stop if the cloud of a parameter has shrunk to a point; advice if the effective number of particles is
    not above the number of parameters (their weighted covariance is then singular, or nearly)."""
    if not rep:
        for k in np.flatnonzero((prior_std > 0) & ~(std > COLLAPSED * prior_std)):
            raise OnlineError(f"online: after period {t + 1} the standard deviation of {names[k]} over the particles is {std[k]:.2g}, less than "
                              f"one millionth of the {prior_std[k]:.2g} at the start: the particles have collapsed to (almost) one point. {_ADVICE}")
    if not neff > len(names):
        warn_outer(f"online: in period {t + 1} the effective number of particles is {neff:.1f}, not above the number of parameters ({len(names)}). "
                   f"The standard deviations and intervals of this run are unreliable, usually far too small. {_ADVICE}. The run goes on.",
                   OnlineSpreadAdvice, stacklevel=3, key="spread")


@dataclass
class OnlineResult:
    """``particles`` (particles, parameters): ``param`` of Dynare's ``online/parameters_particles_final.mat``.  The
    trajectories (parameters, periods) are those Dynare prints and plots."""
    particles: np.ndarray
    names: list
    mean_trajectory: np.ndarray
    median_trajectory: np.ndarray
    std_trajectory: np.ndarray
    lower_trajectory: np.ndarray
    upper_trajectory: np.ndarray
    history: list                    # xparam (parameters, particles) after each period
    weights: np.ndarray
    frozen_at: int = 0               # replicate_dynare_bugs: the period after which the proposal covariance stopped moving
    final_rng: object = None
    method: str = "online"

    def as_mcmc(self):
        from .estimation import MCMCResult
        n = self.particles.shape[0]
        return MCMCResult(draws=self.particles[None].copy(), log_posterior=np.full((1, n), np.nan),
                          acceptance_rate=np.array([np.nan]), names=list(self.names), x0=self.particles[:1].copy(),
                          drop=0.0, accepted=np.ones((1, n), bool))

    def mean(self):
        return self.particles.mean(axis=0)

    def std(self):
        return self.particles.std(axis=0, ddof=1)


def _mt(A, B, **kw):
    return _rl.mtimes(A, B, **kw) if _rl.exact() else (A.T if kw.get("ta") else A) @ (B.T if kw.get("tb") else B)


def _seqsum(v):
    return float(np.add.accumulate(v)[-1])


def _chol_lower(A, what):
    """``chol(A)'``."""
    A = np.atleast_2d(np.asarray(A, float))
    if _rl.exact():
        R, p = _rl.chol(A)
        if p:
            raise OnlineError(f"chol: input matrix must be positive definite ({what})")
        return np.array(R.T)
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        raise OnlineError(f"chol: input matrix must be positive definite ({what})") from None


class _Solver:
    """``solve_model_for_online_filter.m``: the reduced form at a parameter vector, or None where Dynare's ``info(1)`` is
    not zero."""

    def __init__(self, est, order, lb, ub, extensions):
        from .perturbation import dr_ordering
        self.shocks, self.permanent = extensions.shocks, extensions.permanent
        self.trends = extensions.trends
        self.est, self.order, self.lb, self.ub = est, order, lb, ub
        m = est.model
        order_var, _, counts = dr_ordering(m.lead_lag_incidence)
        inv = np.empty(m.n_endo, int)
        inv[order_var] = np.arange(m.n_endo)
        obs_dr = inv[np.array([m.endo_names.index(v) for v in est.varobs])]
        state_dr = np.arange(counts["nstatic"], counts["nstatic"] + counts["npred"] + counts["nboth"])
        self.k2 = np.union1d(obs_dr, state_dr)
        self.mf0 = np.searchsorted(self.k2, state_dr)
        self.mf1 = np.searchsorted(self.k2, obs_dr)
        self.order_var = order_var
        self.last_error = ""
        #: the default mode at order 1: the solver of the estimation (kept steady states, one compiled call) and only the rows that are read
        self.quick = order == 1 and not _rl.exact() and _rl.regroup()
        self.states, self.obs = order_var[state_dr], est._obs_decl
        self._H = self._Q = None

    def linear(self, theta, t):
        """At order 1: ``(ys, params, G, H, Q, V)``, the rules in declaration order, the covariance matrices of the shocks in period ``t`` and of the
        measurement errors; or None.  The same tests in the same order as :meth:`__call__`."""
        from .estimation import _Rejected
        from .perturbation import BlanchardKahnError
        from .steady import SteadyStateError
        est = self.est
        if (theta < self.lb).any() or (theta > self.ub).any():
            self.last_error = "a parameter is outside its bounds"
            return None
        try:
            Q, V = est.covariances(theta)
            if not self._definite(Q, V):
                return None
            ys, G, H, params = est._solve_kept(theta)
        except (_Rejected, SteadyStateError, BlanchardKahnError) as exc:
            self.last_error = str(exc)
            return None
        return ys, params, G, H, Q if t is None or self.shocks is None else nlo.shock_covariance(Q, self.shocks, t), V

    def _definite(self, Q, H):
        est = self.est
        if est._groups["cx"] or est._groups["cn"] or est._calibrated_cov_ME:                      # check_bounds_and_definiteness_estimation.m
            for M_ in (Q, H):
                on = np.flatnonzero(np.diag(M_))
                if on.size and np.linalg.eigvalsh(M_[np.ix_(on, on)])[0] < 0:
                    self.last_error = "a covariance matrix is not positive definite"
                    return False
        return True

    def solvable(self, theta):
        return (self.linear(np.asarray(theta, float), None) if self.quick else self(theta)) is not None

    def look_ahead(self, theta, x, y, t):
        """The first stage at order 1: the log of the Student density (3 degrees of freedom) of the prediction errors, or None."""
        s = self.linear(theta, t)
        if s is None:
            return None
        ys, params, G, H, Q, V = s
        o, st = self.obs, self.states
        e = (y - self.est._trend(params, self.est.nobs)[:, t] if self.trends else y) - (ys[o] + G[o].take(st, axis=1) @ (x - ys[st]))
        Hs = H[o]
        S = Hs @ Q @ Hs.T + V
        try:
            L = np.linalg.cholesky(0.5 * (S + S.T))
        except np.linalg.LinAlgError as exc:
            from scipy.linalg import LinAlgError
            raise LinAlgError(str(exc)) from None
        u = np.linalg.solve(L, e)
        p = len(e)
        return _LGAMMA[p] - 0.5 * p * _LOG3PI - float(np.log(L.diagonal()).sum()) - 0.5 * (3.0 + p) * math.log1p(float(u @ u) / 3.0)

    def forward(self, s, x, z, y, t):
        """The second stage at order 1 from :meth:`linear`'s ``s``: the states after the period and ``-0.5 * (log det + quadratic form)`` of the
        measurement errors."""
        ys, params, G, H, Q, V = s
        o, st = self.obs, self.states
        if self._Q is None or not np.array_equal(self._Q[0], Q):
            self._Q = Q, _chol_lower(Q, "the shock covariance") if self.shocks is None else nlf._period_root(np.atleast_2d(Q))
        if self._H is None or not np.array_equal(self._H[0], V):
            det = nlf._octave_det(np.atleast_2d(V))
            self._H = V, math.log(det) if det > 0 else float(np.log(det))
        eps, dx = self._Q[1] @ z, x - ys[st]
        e = (y - self.est._trend(params, self.est.nobs)[:, t] if self.trends else y) - (ys[o] + G[o].take(st, axis=1) @ dx + H[o] @ eps)
        return ys[st] + G[st].take(st, axis=1) @ dx + H[st] @ eps, self._H[1], float(e @ np.linalg.solve(V, e))

    def __call__(self, theta, t=None):
        """``t``: the period, whose shock variances and trend are used (heteroskedastic_filter, observation_trends)."""
        from .estimation import _Rejected
        from .korder import KOrderError
        from .perturbation import BlanchardKahnError, first_order
        from .steady import SteadyStateError, steady_state
        est, m = self.est, self.est.model
        theta = np.asarray(theta, float)
        if np.any(theta < self.lb) or np.any(theta > self.ub):
            self.last_error = "a parameter is outside its bounds"
            return None
        try:
            Q, H = est.covariances(theta)
            if not self._definite(Q, H):
                return None
            ys, params = steady_state(m, est.model_params(theta))
            params = np.array(params, float)
            Qt = Q if t is None or self.shocks is None else nlo.shock_covariance(Q, self.shocks, t)
            if self.order == 1:
                dr = first_order(m, params=params, qz_criterium=est.options["qz_criterium"]).as_dr()
                dr = dict(dr, ys=ys)
            else:
                dr = est._rules(theta, ys, params, Qt if self.permanent else Q)
            self.dr, self.ys = dr, ys
        except (_Rejected, SteadyStateError, BlanchardKahnError, KOrderError) as exc:
            self.last_error = str(exc)
            return None
        k2, mf0 = self.k2, self.mf0
        ghx, ghu = np.asarray(dr["ghx"], float)[k2], np.asarray(dr["ghu"], float)[k2]
        yss = np.asarray(ys, float).ravel()[self.order_var[k2]]
        n = len(k2)
        extra = {}
        if self.order == 2:
            extra = {k: np.asarray(dr[k], float)[k2] for k in ("ghxx", "ghuu", "ghxu")}
            ghs2 = np.asarray(dr["ghs2"], float).ravel()[k2]
            constant = yss + 0.5 * ghs2
        else:
            ghs2 = np.zeros(n)
            constant = yss
            extra = dict(ghxx=np.zeros((n, ghx.shape[1] ** 2)), ghuu=np.zeros((n, ghu.shape[1] ** 2)),
                         ghxu=np.zeros((n, ghx.shape[1] * ghu.shape[1])))
        rf = nlf.ReducedForm(ghx=ghx, ghu=ghu, ghs2=ghs2, steadystate=yss, constant=constant,
                             state_variables_steady_state=yss[mf0], mf0=mf0, mf1=self.mf1, Q=np.atleast_2d(Qt),
                             H=np.atleast_2d(H), order=self.order, **extra)
        rf.params = params
        if self.order >= 3:                                          # use_k_order_solver from order 3 on
            try:
                est._k_order_reduced_form(rf, dr)
            except _Rejected as exc:
                self.last_error = str(exc)
                return None
            if rf.k_udr is None:
                rf.k_udr = nlf.unfolded_dr(rf.k_dr, rf.k_M, rf.k_options)
            rf.k_dr = {k: v for k, v in rf.k_dr.items() if k[:2] != "g_"}
        return rf

    def observed(self, rf, y, t):
        """The data ``y`` of period ``t`` without the trend at the parameters of ``rf``."""
        return y - self.est._trend(rf.params, self.est.nobs)[:, t] if self.trends else y

    def shock_root(self, rf):
        if self.shocks is None:
            return _chol_lower(rf.Q, "the shock covariance")
        return nlf._period_root(rf.Q)                               # may be singular in a period

    def initial_variance(self, rf, theta, rng, settings):
        """``options_.particle.initialization``; the mean is the steady state of the states at every order.  ``settings``:
        ``(initialization, initial_state_prior_std)``; 2 draws the shocks of a simulation from ``rng``, before the
        particles are drawn."""
        init, std = settings
        if init == 3:
            return std * np.eye(len(self.mf0))
        if init == 2:
            return self._simulated_variance(rf, rng)
        if init != 1:
            raise OnlineError(f"online: nonlinear_filter_initialization={init} is not 1, 2 or 3")
        from . import kalman
        A = np.zeros((len(self.k2), len(self.k2)))
        A[:, self.mf0] = rf.ghx
        qz, lct = self.est.options["qz_criterium"], self.est.options["lyapunov_complex_threshold"]
        if _rl.exact():
            V = kalman.lyapunov_symm_octave(A, _rl.mtimes(_rl.mtimes(rf.ghu, rf.Q), rf.ghu, tb=True), qz, lct)
        else:
            V = kalman.lyapunov_symm(A, rf.ghu @ rf.Q @ rf.ghu.T, qz, lct)
        return V[np.ix_(self.mf0, self.mf0)]

    def _simulated_variance(self, rf, rng):
        """``simult`` over 5000 periods from the steady state at these parameters and ``cov`` of the states over periods
        2001:5000."""
        from .estimation import _Rejected
        from .nonlinear_estimation import NonlinearEstimation, _octave_cov
        if self.order > 1:
            est = self.est
            est.global_rng = rng
            try:
                return NonlinearEstimation._simulated_state_variance(
                    est, rf, rf.Q, self.dr, start=rf.state_variables_steady_state,
                    start_full=np.asarray(self.dr["ys"], float) if self.order >= 3 else None)
            except _Rejected as exc:
                raise OnlineError(f"online: {exc}") from None
        # simult_.m at order 1: all the shocks' effects first, then the recursion in deviations from the steady state
        mf0, Q, periods = rf.mf0, rf.Q, 5000
        iv = np.flatnonzero(np.diag(Q))
        ex = np.zeros((periods, Q.shape[0]))
        if iv.size:
            L, p = _rl.chol(Q[np.ix_(iv, iv)])
            if p:
                raise OnlineError("online: chol: the covariance matrix of the shocks is not positive definite")
            ex[:, iv] = _mt(np.asarray(rng.randn((iv.size, periods)), float).T, L)
        shocks = _mt(rf.ghu[mf0], ex, tb=True)
        ghx = rf.ghx[mf0]
        y = np.zeros((len(mf0), periods + 1))
        for t in range(1, periods + 1):
            y[:, t] = _mt(ghx, y[:, t - 1:t])[:, 0] + shocks[:, t - 1]
        y = y[:, 2001:] + rf.state_variables_steady_state[:, None]
        return np.atleast_2d(_octave_cov(y) if _rl.exact() else np.cov(y))


def _move(rf, x, x_, eps, pruning):
    """One particle one period forward: ``(restricted variables, pruned state or None)``."""
    yhat = (x - rf.state_variables_steady_state).reshape(-1, 1)
    eps = eps.reshape(-1, 1)
    if rf.use_k_order_solver:
        y = nlf._mex("local_state_space_iteration_k", 1, yhat, eps, rf.k_dr, rf.k_M, rf.k_options, rf.k_udr)[0]
        return np.asarray(y, float).ravel(), None
    if rf.order == 1:
        y = rf.constant + _mt(rf.ghx, yhat).ravel()
        if np.any(eps):
            y = y + _mt(rf.ghu, eps).ravel()
        return y, None
    if pruning:
        yhat_ = (x_ - rf.state_variables_steady_state).reshape(-1, 1)
        y, y_ = nlf.local_state_space_iteration_2(yhat, eps, rf.ghx, rf.ghu, rf.constant, rf.ghxx, rf.ghuu, rf.ghxu,
                                                  yhat_, rf.steadystate)
        return np.asarray(y, float).ravel(), np.asarray(y_, float).ravel()
    y = nlf.local_state_space_iteration_2(yhat, eps, rf.ghx, rf.ghu, rf.constant, rf.ghxx, rf.ghuu, rf.ghxu)
    y = y[0] if isinstance(y, tuple) else y
    return np.asarray(y, float).ravel(), None


def _quad(H, e):
    """``sum(e .* (H\\e), 1)``."""
    v = _rl.mldivide(H, e.reshape(-1, 1)).ravel() if _rl.exact() else np.linalg.solve(H, e)
    return _seqsum(e * v)


def _kitagawa(w, noise):
    from .samplers import kitagawa
    n = len(w)
    cw = np.cumsum(w)
    if not cw[-1] >= (n - 1 + noise) * (1.0 / n):
        raise OnlineError("kitagawa: the weights do not add up (all particles have zero weight: out of bound)")
    return kitagawa(w, noise)


@scoped
def online_filter(est, theta0, opts=None, rng=None, pruning=False, threshold=0.5, verbose=False, on_period=None,
                  initialization=None):
    """Run the filter on the data of ``est`` (an :class:`~pydyn.estimation.Estimation` at order 1, a
    :class:`~pydyn.nonlinear_estimation.NonlinearEstimation` above).  ``theta0`` sets the distribution of the initial
    states; ``opts`` are the sampler's options; ``rng`` defaults to Octave's generators at seed 0, as Dynare sets them.
    ``on_period(t, xparam)`` is called after each period."""
    from .samplers import _point_workers, prior_draw
    o = dict(DEFAULTS, **(opts or {}))
    model = est.model
    order = int(getattr(est, "order", 1))
    pruning = bool(pruning) and order > 1
    if initialization is None:                                     # options_.particle of a NonlinearEstimation
        po = getattr(est, "particle", None)
        initialization = (1, 0.1) if po is None else (po.initialization, po.initial_state_prior_std)
    if pruning and order > 3:
        raise OnlineError("Pruning is not available for orders > 3")
    N = int(o["particles"])
    rep = bool(getattr(model, "_replicate_dynare_bugs", False))
    delta = float(o["liu_west_delta"])
    tries = int(o["liu_west_max_resampling_tries"])
    second = bool(o["second_resampling"])
    log = print if verbose else (lambda *_: None)
    r = rng if rng is not None else OctaveRandom(0)
    gen = np.random.default_rng(0)
    exact = _rl.exact()

    lb, ub = (np.asarray(v, float) for v in est.prior.bounds(est.options["prior_trunc"]))
    ext = getattr(est, "extensions", None)
    if ext is None:                                                    # order 1: an Estimation
        from .estimation import note_unused_lik_init
        note_unused_lik_init(est.options, "the online sampler", "nonlinear_filter_initialization sets its initial covariance matrix")
        ext = nlo.Extensions(est, order, online=True)
    solve = _Solver(est, order, lb, ub, ext)
    theta0 = np.asarray(theta0, float).ravel()
    npar = theta0.size
    rf = solve(theta0)
    if rf is None:
        raise OnlineError(f"online: the model cannot be solved at the initial parameters: {solve.last_error}")
    if est.options["prefilter"] and order > 1:          # initial_estimation_checks.m
        raise OnlineError("initial_estimation_checks:: particle filtering does not support the prefilter option")
    Y = np.asarray(est.data, float)
    T = Y.shape[0]
    if np.isnan(Y).any():
        raise OnlineError("online: the data have missing observations; Dynare 7.2's filter does not handle them")
    H0 = np.atleast_2d(np.asarray(est.covariances(theta0)[1], float))
    without = [v for v, h in zip(est.varobs, np.diag(H0)) if not h > 0]
    if without:
        raise OnlineError(f"online: this sampler weighs its particles with the density of the measurement errors, and {', '.join(without)} "
                          f"{'has' if len(without) == 1 else 'have'} none: give every observed variable a measurement error, for example "
                          f"shocks; var {without[0]}; stderr 0.01; end; (Dynare 7.2 stops too)")
    nobs = len(solve.mf1)
    q = rf.Q.shape[0]

    S = solve.initial_variance(rf, theta0, r, initialization)
    try:
        S = _chol_lower(S, "the variance of the initial states")
    except OnlineError:                       # states that obey exact relations: a singular matrix, whose last digits decide whether chol stops
        S = None if exact else semidefinite_root(S)
        if S is None:
            raise
    mean0 = rf.state_variables_steady_state
    if ext.initial_state:                     # filter_initial_state, at the initial parameters for all particles, as the steady state and the variance
        start = nlo.initial_state(est, solve.ys, rf.params, solve.states, np.zeros(len(solve.states)))
        mean0 = mean0 if start is None else mean0 + start[0]
    X = _mt(S, np.asarray(r.randn((S.shape[1], N)), float)) + mean0[:, None]
    X_ = X.copy() if pruning and order == 2 else None

    a = (3 * delta - 1) / (2 * delta)
    b2 = 1 - a * a

    xparam = np.zeros((npar, N))
    for i in range(N):
        while True:
            cand = prior_draw(est.prior, lb, ub, r, gen)
            if solve.solvable(cand):
                xparam[:, i] = cand
                break

    prior_std = xparam.std(axis=1)                    # (rounding leaves a little where all draws are equal)
    prior_std[prior_std <= 1e-12 * np.abs(xparam).max(axis=1)] = 0.0
    weights = np.ones(N) / N
    if ext.endogenous_prior:                  # the particles come from the declared prior: weighted by the endogenous one
        lw = np.array([est._endogenous_prior(xparam[:, i]) for i in range(N)])
        top = np.max(lw)
        if not np.isfinite(top):
            raise OnlineError("online: the endogenous prior is not finite at any particle drawn from the prior")
        weights = np.exp(lw - top)
        weights = weights / _seqsum(weights)
    const_lik = math.log(2 * math.pi) * nobs
    mean_t, med_t, std_t, lo_t, up_t = (np.zeros((npar, T)) for _ in range(5))
    history = []
    update, frozen, chol_sigma = True, 0, None
    cst = math.exp(_rl.lgamma(2.0) - _rl.lgamma(1.5))                  # gammaln: the C library's, as Octave's

    def stage(p):
        """The solution at one particle and what the first (0) or the second stage (1) takes from it."""
        which, theta, x, z, t = p
        if not which:
            return solve.look_ahead(theta, x, Y[t], t)
        s1 = solve.linear(theta, t)
        return None if s1 is None else solve.forward(s1, x, z, Y[t], t)
    with _parallel.Points(stage, _point_workers(est, 2 * N * T, r) if solve.quick else 1) as points:
        for t in range(T):
            log(f"Subsample with {t + 1} first observations." if t else "Subsample with only the first observation.")
            m_bar = _mt(xparam, weights.reshape(-1, 1)).ravel()
            temp = xparam - m_bar[:, None]
            sigma = _mt(weights[None, :] * temp, temp, tb=True)
            if update:
                try:
                    chol_sigma = _chol_lower(b2 * sigma, "the covariance of the parameter particles")
                except OnlineError as exc:
                    raise OnlineError(f"{exc}: in period {t + 1} the particles have collapsed to (almost) one point. {_ADVICE}") from None
            fore = ((1 - a) * m_bar)[:, None] + a * xparam
            squared = dynare_bug("online-student-weights", rep, model)
            tau = np.zeros(N) if squared else np.full(N, -np.inf)          # corrected: in logarithms
            quick = solve.quick and not squared
            if quick:                                                      # a particle without weight cannot be chosen: its solution is not needed
                on = np.flatnonzero(weights > 0)
                for i, d in zip(on, points.map([(0, fore[:, i], X[:, i], None, t) for i in on])):
                    if d is not None:
                        tau[i] = math.log(weights[i]) + d
            for i in () if quick else range(N):
                rf = solve(fore[:, i], t)
                if rf is None:
                    continue
                y, _ = _move(rf, X[:, i], None if X_ is None else X_[:, i], np.zeros(q), pruning and order == 2)
                e = solve.observed(rf, Y[t], t) - y[rf.mf1]
                if squared:
                    z = _quad(rf.H, e)
                    s2 = 1 + (z * z) / 3
                    dens = cst / (math.sqrt(3 * math.pi) * (s2 * s2))
                    tau[i] = weights[i] * (dens + 1e-99)
                elif weights[i] > 0:          # as the corrected auxiliary particle filter: Student in nobs dimensions, scale ghu Q ghu' + H
                    scale = _first_stage_scale(rf, rf.H)
                    tau[i] = math.log(weights[i]) + float(student_log_density(e[:, None], scale, 3.0)[0])
            if not squared:
                top = np.max(tau)
                if not np.isfinite(top):
                    raise OnlineError(f"online: period {t + 1}: the model cannot be solved at any particle of the first stage")
                tau = np.exp(tau - top)
            tau = tau / _seqsum(tau)
            idx = _kitagawa(tau, float(r.rand()))
            X = X[:, idx]
            xparam = fore[:, idx]
            if X_ is not None:
                X_ = X_[:, idx]
            stage1 = weights[idx] / tau[idx]
            wt = np.zeros(N)
            def one(i, t=t, stage1=stage1, chol_sigma=chol_sigma, wt=wt):
                count, ok = 0, False
                while not ok and count < tries:
                    count += 1
                    z = np.asarray(r.randn(npar), float)
                    cand = xparam[:, i] + _mt(chol_sigma, z.reshape(-1, 1)).ravel()
                    if np.all(cand >= lb) and np.all(cand <= ub):
                        if solve.quick:
                            s1 = solve.linear(cand, t)
                            if s1 is not None:
                                ok = True
                                xparam[:, i] = cand
                                X[:, i], logdet, quad = solve.forward(s1, X[:, i], np.asarray(r.randn(q), float), Y[t], t)
                                ex = -0.5 * (const_lik + logdet + quad)
                                wt[i] = stage1[i] * math.exp(ex) if ex < 709 else math.inf
                            continue
                        rf = solve(cand, t)
                        if rf is not None:
                            ok = True
                            xparam[:, i] = cand
                            eps = _mt(solve.shock_root(rf), np.asarray(r.randn(q), float).reshape(-1, 1)).ravel()
                            y, y_ = _move(rf, X[:, i], None if X_ is None else X_[:, i], eps, pruning and order == 2)
                            X[:, i] = y[rf.mf0]
                            if X_ is not None and not dynare_bug("online-pruning-states-stuck", rep, model):
                                X_[:, i] = y_[rf.mf0]
                            e = solve.observed(rf, Y[t], t) - y[rf.mf1]
                            det = nlf._octave_det(rf.H)
                            ex = -0.5 * (const_lik + (math.log(det) if det > 0 else float(np.log(det))) + _quad(rf.H, e))
                            wt[i] = stage1[i] * math.exp(ex) if ex < 709 else math.inf
                if count == tries:                                   # (Dynare stops even when the last try succeeded)
                    raise OnlineError(f"Liu & West online filter: unable to solve the model in {tries} tries. The last error "
                                      f"message was: {solve.last_error}")
            def draw(i, t=t, chol_sigma=chol_sigma):
                for _ in range(tries - 1):                                 # the first candidate inside the bounds, taken as one that has a solution
                    cand = xparam[:, i] + _mt(chol_sigma, np.asarray(r.randn(npar), float).reshape(-1, 1)).ravel()
                    if np.all(cand >= lb) and np.all(cand <= ub):
                        return (1, cand, X[:, i], np.asarray(r.randn(q), float), t), cand
                return (1, lb - 1.0, X[:, i], np.zeros(q), t), None        # not valid: the serial step says what Dynare says

            def accept(i, cand, value, stage1=stage1, wt=wt):
                xparam[:, i] = cand
                X[:, i], logdet, quad = value
                ex = -0.5 * (const_lik + logdet + quad)
                wt[i] = stage1[i] * math.exp(ex) if ex < 709 else math.inf
            if points.workers > 1:
                _parallel.speculate(N, r, points, draw, lambda v: v is not None, accept, one)
            else:
                for i in range(N):
                    one(i)
            total = _seqsum(wt)
            if not total > 0 or not np.isfinite(total):
                raise OnlineError(f"online: the weights of period {t + 1} are all zero (or not finite): no particle is compatible "
                                  "with the observation. Use more particles or larger measurement errors.")
            weights = wt / total
            ww = float(_mt(weights[None, :], weights[:, None])[0, 0])
            # Liu and West never freeze the kernel's variance; Dynare does, once neff is below threshold * periods
            if update and t < T - 1 and 1 / ww < threshold * T and dynare_bug("online-resampling-threshold", rep, model):
                update, frozen = False, t + 1
            if second:
                idx = _kitagawa(weights, float(r.rand()))
                X = X[:, idx]
                if X_ is not None:
                    X_ = X_[:, idx]
                xparam = xparam[:, idx]
                weights = np.ones(N) / N
                mean_t[:, t] = np.add.accumulate(xparam, axis=1)[:, -1] / N
                D = xparam - mean_t[:, t][:, None]
                std_t[:, t] = np.sqrt(np.diag(_mt(D, D, tb=True, same=True) / (N - 1)))
                pos = []
                for p in (0.025, 0.5, 0.975):
                    k = p * N
                    if k != math.floor(k) and dynare_bug("online-percentile-index", rep, model):
                        raise OnlineError(f"online: index ({k:g}): subscripts must be integers. Dynare 7.2 with "
                                          "second_resampling needs particles to be a multiple of 40")
                    pos.append(max(int(math.ceil(k - 1e-9)), 1) - 1)          # the first order statistic at or above p*N
                srt = np.sort(xparam, axis=1)
                lo_t[:, t], med_t[:, t], up_t[:, t] = (srt[:, k] for k in pos)
            else:
                mean_t[:, t] = _mt(xparam, weights.reshape(-1, 1)).ravel()
                D = xparam - mean_t[:, t][:, None]
                std_t[:, t] = np.sqrt(np.diag(_mt(D, weights[None, :] * D, tb=True)))
                for k in range(npar):
                    order_ = np.argsort(xparam[k], kind="stable")
                    v, cw = xparam[k, order_], np.cumsum(weights[order_])
                    for arr, p in ((lo_t, 0.025), (med_t, 0.5), (up_t, 0.975)):
                        j = int(np.searchsorted(cw, p, side="left"))
                        arr[k, t] = v[j] if j < N else 0.0
            _check_cloud(est.names, std_t[:, t], prior_std, 1 / ww, t, rep)
            if t == T - 1:
                param = xparam.copy() if second else xparam[:, _kitagawa(weights, float(r.rand()))]
            history.append(xparam.copy())
            if on_period is not None:
                on_period(t, xparam)
            for k, name in enumerate(est.names):
                log(f"  {name:20s} {lo_t[k, t]:10.6f} {mean_t[k, t]:10.6f} {up_t[k, t]:10.6f}")
    return OnlineResult(particles=param.T.copy(), names=list(est.names), mean_trajectory=mean_t, median_trajectory=med_t,
                        std_trajectory=std_t, lower_trajectory=lo_t, upper_trajectory=up_t, history=history, weights=weights,
                        frozen_at=frozen, final_rng=r if isinstance(r, OctaveRandom) else None)
