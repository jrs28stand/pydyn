# This file is part of pydyn.
#
# It follows matlab/+occbin/+ppf/{engine, state_importance_sampling, conditional_data_density, draw_particles, compute_weights,
# state_priordens, joint_density, mcmc_draws, marginal_density, simulated_density, graphs}.m, matlab/+occbin/pkf_conditional_density.m,
# matlab/distributions/qmc_scrambled.m and the OccBin branch of matlab/kalman/likelihood/missing_observations_kalman_filter.m of Dynare 7.2
# (Copyright (C) 2025-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's piecewise-linear particle filter for OccBin models ("ppf": ``options_.occbin.filter.particle.status``).

The piecewise Kalman filter (PKF) runs over the sample as usual.  In every period the particle filter then replaces the PKF's likelihood
term: it draws the state of the period before (from the PKF's smoothed distribution, or from its own particles), updates every
particle with the regime found for it, and weights the particles.  When all particles stay in one regime the result is the PKF's own.
The PKF's recursion itself never uses the particles.

:func:`particle_filter` is the loop over the periods, :class:`_Period` one call of ``occbin.ppf.engine``.  The update of the particles and the slice
sampler are compiled (``_ckernels/occbin.c``); without the compiler numpy and :mod:`pydyn.occbin_filter` do the same.  Random numbers
are Octave's in both modes: Dynare sets both seeds to 0 at the start of every likelihood evaluation, so the likelihood is a fixed
function of the parameters.  docs/OCCBIN_PPF.md describes the method, the options and the comparison with ``obc_filter='particle'``."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import occbin_filter as _of
from . import reflapack as _rl
from .estimation import EstimationError
from .octave_rng import OctaveRandom

LOG2PI = math.log(2 * math.pi)

#: set_default_options.m
DEFAULTS = {
    "draw_states_from_empirical_density": True, "empirical_data_density.kernel_density": True, "empirical_data_density.status": False,
    "ensemble_kalman_filter": False, "state_importance_sampling.logpost_crit_threshold": 5, "state_importance_sampling.pkf_init": True,
    "state_importance_sampling.slice_override_iteration": 100, "state_importance_sampling.slice_burnin": 10,
    "initial_state_ergodic_simul": False, "diagnostics.status": False, "diagnostics.graph_periods": [], "diagnostics.nograph": True,
    "number_of_particles": 127, "number_of_shocks_per_particle": 1, "state_draws": [], "status": False, "tobit": False,
    "use_pkf_updated_state_threshold": 1}

#: Places where Dynare 7.2 looks wrong and no ruling has been given yet: pydyn does as Dynare in both modes.  A key taken out of this set
#: gives the default mode the corrected behaviour; with ``replicate_dynare_bugs`` Dynare's behaviour stays.
AS_DYNARE = {
    "ppf_harmonic_mean_jacobian",     # slice branch: the marginal likelihood misses the determinant of the change of variables
    "ppf_updated_state_is_a_mean",    # a particle's updated state is its conditional mean: the uncertainty about the period's shocks is lost
    "ppf_redraw_keeps_weights",       # a particle drawn again after a failed update keeps the weight terms of the first draw
    "ppf_two_constraints_stop",       # state_importance_sampling.m stops with two constraints (ismember(.., .., 2))
    "ppf_no_state_uncertainty_stops",  # qmc_scrambled(0, ..) when the state is known exactly but the particles were not switched off
    "ppf_diagnostics_never_stop",     # diagnostics.status: the particles are not switched off when the state is known exactly
    "ppf_first_period_update",        # first_period_occbin_update > 1: 'StateVector' undefined
    "ppf_setup_not_copied",           # occbin.setup does not copy the particle filter's options: occbin_setup(particle_filtering) does nothing
}

#: a guard that Dynare does not have: its loops have no limit
MAX_ITERATIONS = 20000


class ParticleFilterError(EstimationError):
    """Dynare's filter stops here with an error (a stop of the run, not a rejected parameter vector)."""


def as_dynare(key, ctx):
    return as_dynare_model(key, ctx.ob.model)


def as_dynare_model(key, model):
    return key in AS_DYNARE or bool(getattr(model, "_replicate_dynare_bugs", False))


def requested(o) -> bool:
    return bool(o.get("filter.particle.status")) or bool(o.get("filter.init_periods_using_particles"))


# ====================================================================== arithmetic
def _mt(A, B, ta=False, tb=False, same=False):
    if _rl.exact():
        return _rl.mtimes(A, B, ta=ta, tb=tb, same=same)
    return (A.T if ta else A) @ (B.T if tb else B)


def _svd(P):
    """``[U, X] = svd (P)``: the singular vectors carry the draws, so both modes take Octave's routine (dgesvd of the reference LAPACK)."""
    if not np.isfinite(P).all():
        raise ParticleFilterError("svd: cannot take SVD of matrix containing Inf or NaN values")
    if _rl.available():
        U, s, _ = _rl.svd_full(P)
    else:
        from scipy.linalg import svd
        U, s, _ = svd(P, lapack_driver="gesvd")
    return (U, s) if SIGNS is None else (SIGNS(U, s), s)


#: tests only: a function (U, s) -> U that gives the singular vectors the signs of a recorded Octave run.  Rounding decides these signs when the state
#: has variables without variance, and with a sign the draws change (docs/OCCBIN_PPF.md)
SIGNS = None


def _log(x):
    return _rl.log(np.asarray(x, float)) if _rl.exact() else np.log(x)


def _exp(x):
    return _rl.exp(np.asarray(x, float)) if _rl.exact() else np.exp(x)


def _sum(x, axis=-1):
    """Octave's ``sum``: from left to right (numpy's is pairwise)."""
    if x.shape[axis] == 0:
        return np.zeros(np.delete(x.shape, axis))
    return np.take(np.cumsum(x, axis=axis), -1, axis=axis) if _rl.exact() else np.sum(x, axis=axis)


def _logdet_diag(s):
    """``log (det (S))`` of a diagonal matrix (the product can underflow to 0, as Dynare's)."""
    if len(s) == 0:
        return 0.0
    if _rl.exact():
        from . import octave_la as _ola
        d = _ola.det(np.diag(s)) if len(s) <= _ola.KMAX else float(np.prod(s))
    else:
        d = float(np.prod(s))
    with np.errstate(divide="ignore"):
        return float(_log(np.array([d]))[0])


def _mean(X):
    """``mean (X, 2)``"""
    return _sum(X, 1) / X.shape[1]


def _cov(X):
    """``cov (X')`` of Octave 8.4 (variables in rows)."""
    n = X.shape[1]
    if n == 1:                             # cov of one row: the row is taken as one variable
        if X.shape[0] == 1:
            return np.zeros((1, 1))
        x = X[:, 0] - _mean(X.T)[0]
        return np.array([[float(np.sum(x * x)) / (len(x) - 1)]])
    x = X - _mean(X)[:, None]
    return np.asarray(_mt(x, x, tb=True, same=True)) / (n - 1)


def _chi2inv(p, n):
    from .posterior import _chi2inv as f
    return _chi2inv_kept(f, float(p), int(n), _rl.exact())


@lru_cache(maxsize=512)
def _chi2inv_kept(f, p, n, exact):
    return f(p, n)


@lru_cache(maxsize=32)
def _sobol_normals(dim, n):
    """``norminv (qmc_sequence (dim, int64 (1), 0, n)')`` (n x dim)"""
    from .octave_specfun import norminv
    from .sobol import qmc_sequence
    x = qmc_sequence(dim, 1, 0, n)[0].T
    out = np.array([norminv(v) for v in x.ravel()]).reshape(x.shape)
    out.setflags(write=False)
    return out


def qmc_normals(dim, n, scramble, rng):
    """``norminv (qmc_scrambled (dim, n, scramble))`` (n x dim); ``scramble`` 1 permutes rows and columns, -1 does not."""
    if dim < 1:
        raise ParticleFilterError("qmc_sequence:: First input (dimension) has to be a positive integer! (the particle filter found no state "
                                  "uncertainty)")
    x = _sobol_normals(int(dim), int(n))
    if scramble == 1:
        rows = np.asarray(rng.randperm(n), int)
        cols = np.asarray(rng.randperm(dim), int)
        x = x[:, cols][rows]
    return x


def _is_two(M):
    return len(M) == 2


# ====================================================================== distributions of the state
@dataclass
class States:
    """Dynare's ``StateVector`` structure: ``Mean`` (mm x r) and ``Variance`` (list of r matrices) of a mixture with weights ``proba``."""
    Draws: np.ndarray
    Mean: np.ndarray
    Variance: list
    proba: np.ndarray = field(default_factory=lambda: np.ones(1))
    Variance_rank: int = 0
    use_pkf_distribution: bool = True
    use_modified_harmonic_mean: bool = False
    stop_particles: bool = False


class _Factors:
    """The factorised components of a mixture (draw_particles.m, and ``PriorStateInfo`` of state_importance_sampling.m)."""

    def __init__(self, mean, variance, proba, tol):
        self.mean, self.proba, self.tol = mean, np.asarray(proba, float).ravel(), tol
        self.parts = []
        for V in variance:
            U, s = _svd(0.5 * (V + V.T))
            on = s > tol
            self.parts.append((U[:, on], U[:, ~on], s[on]))
        self.r = len(variance)

    def quadratic(self, r, Y):
        """``vv' * iS * vv`` for the columns of Y, and the columns outside the null space of component r."""
        UR, UN, s = self.parts[r]
        D = Y - self.mean[:, [r]]
        q = None
        if len(s):
            vv = np.asarray(_mt(UR, D, ta=True))
            q = _sum((1.0 / s)[:, None] * vv ** 2, 0) if self.square_first else _sum(vv * (1.0 / s)[:, None] * vv, 0)
        out = np.zeros(Y.shape[1], bool)
        if UN.shape[1]:
            out = np.any(np.asarray(_mt(UN, D, ta=True)) ** 2 > 3 * self.tol, axis=0)
        return q, out

    square_first = False

    def log_p0(self, r):
        return float(_log(np.array([self.proba[r]]))[0]) if self.r > 1 else 0.0

    def log_det(self, r):
        return _logdet_diag(self.parts[r][2])

    def minus2log(self, Y):
        """state_priordens.m: minus two times the log density of the columns of Y; also whether they lie outside the null space."""
        L = np.zeros((self.r, Y.shape[1]))
        info = np.zeros(Y.shape[1], bool)
        for r in range(self.r):
            s = self.parts[r][2]
            q, out = self.quadratic(r, Y)
            L[r] = 0.0 - self.log_p0(r) if q is None else self.log_det(r) + q + len(s) * LOG2PI - self.log_p0(r)
            L[r, out] += 100
            info |= out
        return (_mix(L) if self.r > 1 else L[0]), info


def _mix(L):
    mn = np.min(L, axis=0)
    return -2 * _log(_sum(_exp(-(L - mn) / 2.0), 0)) + mn


def _round(x):
    return math.floor(abs(x) + 0.5) * (1 if x >= 0 else -1)


def draw_particles(qmc_base, mean, variance, proba, prior: _Factors | None, N, tol, want=True):
    """draw_particles.m: ``(yhat (mm x N), lpost, lprior)``."""
    f = _Factors(mean, variance, proba, tol)
    f.square_first = True
    Y = []
    for r in range(f.r):
        UR, _, s = f.parts[r]
        k = len(s)
        if k > qmc_base.shape[1]:
            qmc_base = qmc_normals(k, N, -1, None)
        if f.r > 1:
            nd = N - int(sum(_round(p * N) for p in f.proba[1:])) if r == 0 else int(_round(f.proba[r] * N))
        else:
            nd = N
        base = qmc_base[:nd, :k]
        if k:
            Y.append(np.asarray(_mt(np.asarray(_mt(UR, np.diag(np.sqrt(s)))), base, tb=True)) + mean[:, [r]])
        else:
            Y.append(np.repeat(mean[:, [r]], nd, axis=1))
    Y = np.hstack(Y) if len(Y) > 1 else Y[0]
    if not want:
        return Y, None, None
    L = np.zeros((f.r, Y.shape[1]))
    for r in range(f.r):
        q, out = f.quadratic(r, Y)
        s = f.parts[r][2]
        L[r] = 0.0 - f.log_p0(r) if q is None else f.log_det(r) + q + len(s) * LOG2PI - f.log_p0(r)
        if out.any():
            L[r, out] = np.max(L[r]) + 100
    lpost = _mix(L) if f.r > 1 else L[0]
    return Y, lpost, None if prior is None else prior.minus2log(Y)[0]


def compute_weights(lnw0, scale, N, success):
    """compute_weights.m: weights of all particles and the effective sample size."""
    lnw = lnw0 * scale
    lnw = lnw - np.nanmax(lnw)
    w = np.zeros(N)
    n = len(lnw)
    w0 = np.ones(n) / n * _exp(lnw)
    w[success] = w0 / _sum(w0)
    return w, float(1.0 / _sum(w ** 2))


def _resample(weights, rng):
    from .nonlinear_filters import traditional_resampling
    return np.asarray(traditional_resampling(None, weights, rng.rand()), int)


# ====================================================================== the update of the particles
@dataclass
class Sample:
    """``updated_sample`` and ``updated_regimes``: ``gid`` numbers the regime of the period (``regimes[gid]``)."""
    lik: np.ndarray
    ok: np.ndarray
    gid: np.ndarray
    y11: np.ndarray
    eta: np.ndarray


class _Updater:
    """conditional_data_density.m for many particles of one period: the update from a known state (no covariance), starting at the
    PKF's regime, and with kalman_update_engine.m where that fails."""

    def __init__(self, ctx, table, i, Y, data_index, regimesy, regimes0, rule2, shared=None):
        self.ctx, self.i, self.di, self.y2 = ctx, i, data_index[i], Y[:, i]
        self.regimesy, self.regimes0, self.rule2 = regimesy, regimes0, rule2
        self.table = table                                   # regime -> number, over the whole run
        mm = ctx.mm
        self.zero = np.zeros((mm, mm))
        self.kernel = None
        self.cycled = None                                   # (periods,): particle updates whose regime search cycled
        if shared is not None:
            from . import occbin_kernel as _ok
            try:
                self.kernel = _ok.Particles(shared, ctx, i, regimesy[0], regimes0, rule2)
            except _ok.GiveUp:
                pass

    def number(self, regime):
        return self.table.setdefault(regime, len(self.table))

    def one(self, yhat):
        """One particle in Python: (lik, error, regime, y11, eta)."""
        ctx = self.ctx
        none = np.zeros(0, int)
        pp = ctx.Z.shape[0]
        step = _of._Step(ctx, yhat, yhat, self.zero, self.zero, none, self.di, self.y2, *self.rule2, np.zeros(pp))
        step.P1_t = self.zero
        res = _of._algo(ctx, step, regimes0=list(self.regimesy[:2]), guess_regime=True)
        if res.error_flag:
            step.P1_t = self.QQ()
            res = _of._engine(ctx, self.t, step, self.regimes0)
        if res.error_flag:
            return np.nan, res.error_flag, None, None, None
        if res.cycled and self.cycled is not None:
            self.cycled[self.i] += 1
        return res.lik, 0, res.regimes[0], res.a[:, 0], res.etahat

    @property
    def t(self):
        return self.i + 1

    def QQ(self):
        R = self.rule2[1]
        return R @ self.ctx.Q @ R.T

    def __call__(self, yhat) -> Sample:
        N = yhat.shape[1]
        mm = self.ctx.mm
        out = Sample(np.full(N, np.nan), np.zeros(N, bool), np.full(N, -1), np.zeros((mm, N)), np.zeros((self.ctx.nexo, N)))
        todo = range(N)
        if self.kernel is not None:
            todo = self.kernel.run(yhat, out, self.number)
        for k in todo:
            lik, err, reg, y11, eta = self.one(yhat[:, k].copy())
            if not err:
                out.lik[k], out.ok[k], out.gid[k], out.y11[:, k], out.eta[:, k] = lik, True, self.number(reg), y11, eta
        return out


class _Period:
    """One call of ``occbin.ppf.engine``."""

    def __init__(self, run, i, updater, pkf):
        self.run, self.i, self.t, self.update = run, i, i + 1, updater
        self.ctx, self.o, self.rng = run.ctx, run.ctx.o, run.rng
        self.N = run.N
        self.tol = run.kalman_tol
        self.likpkf, self.a, self.P, self.Py, self.alphahat, self.V1 = pkf
        self.pkf_id = updater.number(updater.regimesy[0])
        self.base_id = updater.number(run.ctx.base)
        self.info = {}

    def opt(self, name):
        return self.run.opt(name)

    # -------------------------------------------------------------- the PKF's updated distribution
    def _pkf_draws(self, scramble):
        """``StateVectorsPKF``, the kept directions of the updated covariance matrix and their variances."""
        U, s = _svd(0.5 * (self.Py + self.Py.T))
        on = s > 1.0e-12
        mean = self.alphahat[:, 1]
        if on.any():
            q = qmc_normals(int(on.sum()), self.N, scramble, self.rng)
            D = np.asarray(_mt(np.asarray(_mt(U[:, on], np.diag(np.sqrt(s[on])))), q, tb=True)) + mean[:, None]
        else:
            q = qmc_normals(len(mean), self.N, scramble, self.rng)
            D = 0 * q.T + mean[:, None]
        return D, U[:, on], s[on]

    def _chi2(self, X, U, s):
        vv = np.asarray(_mt(U, X - self.alphahat[:, [1]], ta=True))
        return _sum(vv * (1.0 / s)[:, None] * vv, 0)

    def _updated(self, sample, indx):
        """``StateVectorsPPF``: the updated states of the drawn particles.  Dynare takes the mean of each given its state of the period before and
        the data; corrected, a draw from that normal distribution (the regime's covariance matrix of the state given the data)."""
        X = sample.y11[:, indx]
        if as_dynare("ppf_updated_state_is_a_mean", self.ctx):
            return X
        ctx, di = self.ctx, self.update.di
        Z = ctx.Z[di]
        names = list(self.update.table)
        X = X.copy()
        z = np.asarray(self.rng.randn((ctx.mm, X.shape[1])), float)
        for g in np.unique(sample.gid[indx]):
            _, R, _ = ctx.rule(ctx.solver.regime_rule(names[g], ctx.sim))
            V = R @ ctx.Q @ R.T
            if len(di):
                K = np.linalg.solve(Z @ V @ Z.T + ctx.H[np.ix_(di, di)], Z @ V).T
                V = V - K @ Z @ V
            U, s = _svd(0.5 * (V + V.T))
            s = np.where(s > 1.0e-12 * max(s[0], 1e-300), s, 0.0)
            on = sample.gid[indx] == g
            X[:, on] += (U * np.sqrt(s)) @ z[:, on]
        return X

    def _pkf_share(self, sample, indx):
        """``any(is_pkf_regime) && share of the drawn particles in the PKF's regime >= threshold``"""
        on = sample.ok & (sample.gid == self.pkf_id)
        return bool(on.any()) and float(np.sum(on[indx])) / self.N >= float(self.opt("use_pkf_updated_state_threshold"))

    # -------------------------------------------------------------- pkf_conditional_density.m
    def conditional(self, S0):
        yhat = S0.Draws
        N = yhat.shape[1]
        sample = self.update(yhat)
        if not sample.ok.any():
            raise ParticleFilterError(f"the particle filter found no particle that can be updated in period {self.t}")
        lik = sample.lik[sample.ok]
        w, ess = compute_weights(-lik / 2, 1, N, sample.ok)
        indx = _resample(w, self.rng)
        X = self._updated(sample, indx)
        PKF, U, s = self._pkf_draws(1)
        mn = np.min(lik)
        liky = float(-_log(np.array([_sum(_exp(-lik / 2 + mn / 2)) / len(lik)]))[0] * 2 + mn)
        ns = len(s)
        if ns == 0:
            same = self.pkf_id == self.base_id
        else:
            chi2 = self._chi2(X, U, s)
            same = bool(np.max(chi2) < _chi2inv(1 - 1 / N / 2, ns))
            self._qqplot(chi2, ns)
        if same and self._pkf_share(sample, indx):
            S = States(PKF, self.alphahat[:, [1]], [self.Py], use_pkf_distribution=True)
        else:
            V = _cov(X)
            mean = _mean(X)[:, None]
            U1, s1 = _svd(0.5 * (V + V.T))
            D = X
            if not self.opt("draw_states_from_empirical_density"):
                on = s1 > 1.0e-12
                if on.any():
                    q = qmc_normals(int(on.sum()), N, 1, self.rng)
                    D = np.asarray(_mt(np.asarray(_mt(U1[:, on], np.diag(np.sqrt(s1[on])))), q, tb=True)) + mean
                else:
                    D = 0 * qmc_normals(X.shape[0], N, 1, self.rng).T + mean
            S = States(D, mean, [V], use_pkf_distribution=False)
        S.Variance_rank = ns
        self.info.update(ess=ess, iterations=1, proposal="previous particles", regimes=self._regimes(sample, indx), failed=int(N - sample.ok.sum()))
        return S, liky, sample, indx

    def _regimes(self, sample, indx):
        ids, n = np.unique(sample.gid[indx], return_counts=True)
        names = list(self.update.table)
        return {names[j]: int(c) for j, c in zip(ids, n) if j >= 0}

    # -------------------------------------------------------------- state_importance_sampling.m
    def importance(self, S0: States, slice_override=None):
        N, tol = self.N, self.tol
        override = max(2, self.opt("state_importance_sampling.slice_override_iteration") if slice_override is None else slice_override)
        prior = _Factors(S0.Mean, S0.Variance, S0.proba, tol)
        prior_mixture = prior.r > 1
        ns = max(len(p[2]) for p in prior.parts)
        known = ns == 0
        if known:
            if as_dynare("ppf_no_state_uncertainty_stops", self.ctx):
                qmc_normals(0, N, -1, self.rng)
            qmc = np.zeros((N, 0))
        else:
            qmc = qmc_normals(ns, N, -1, self.rng)
        niter = 0
        from_pkf = True
        lprior = None
        if S0.use_pkf_distribution and not known:
            info = (self.alphahat[:, [0]], [self.V1], np.ones(1))
            yhat, lpost, lprior = draw_particles(qmc, *info, prior, N, tol)
        elif not known:
            niter = 1
            from_pkf = False
            info = (S0.Mean, S0.Variance, S0.proba)
            yhat, lpost, lprior = draw_particles(qmc, *info, prior, N, tol)
        else:
            info = (self.alphahat[:, [0]], [np.zeros_like(self.P)], np.ones(1))
            yhat = np.repeat(self.alphahat[:, [0]], N, axis=1)
            lpost = lprior = np.zeros(N)
        ESS, scale = 0.0, 1.0
        kernel_at_mode, ymode = -np.inf, None
        mhm = False
        qmc_sample = True
        again = False
        slices = 0
        while ESS < 0.5 * N or again:
            niter += 1
            if niter > MAX_ITERATIONS:
                raise ParticleFilterError(f"the particle filter did not reach an effective sample of half the particles in period {self.t} after "
                                          f"{MAX_ITERATIONS} rounds (Dynare would go on without end)")
            sample = self.update(yhat)
            if not sample.ok.all():
                yhat, lpost, lprior = self._redraw(sample, yhat, lpost, lprior, info, prior, ns)
            lik = sample.lik
            if qmc_sample:
                again = False
                post = -lik / 2 - lprior / 2
                im = int(np.nanargmax(post)) if not np.isnan(post).all() else 0
                if post[im] > kernel_at_mode:
                    kernel_at_mode, ymode = post[im], yhat[:, im].copy()
                lnw0 = post + lpost / 2
                w, ess1 = compute_weights(lnw0, 1, N, sample.ok)
                if ess1 > 0.5 * N:
                    scale = 1.0
                several = len(np.unique(sample.gid)) > 1
                ESS = 0.0
                while ESS < 0.5 * N:
                    w, ESS = compute_weights(lnw0, scale, N, sample.ok)
                    if ESS < 0.5 * N or (niter == 1 and several):
                        again = True
                        if niter == 1:
                            if several:
                                ESS = 0.0
                            break
                        if scale == 1.0e-6:
                            break
                        scale = max(1.0e-6, scale * 0.98)
                if not again and scale < 1:
                    if ESS > 0.5 * N:
                        scale = min(1.0, scale * 1.1)
                        w, ESS = compute_weights(lnw0, scale, N, sample.ok)
                    while ESS < 0.5 * N:
                        scale = scale * 0.98
                        w, ESS = compute_weights(lnw0, scale, N, sample.ok)
                    again = True
                indx = _resample(w, self.rng)
            else:
                indx = np.arange(N)
                ESS = float(N)
                again = not mhm
            cases = self._cases(sample, indx, ns)
            if again:
                if niter == 1:
                    info = (S0.Mean, S0.Variance, np.ones(1))
                else:
                    qmc_sample = True
                    if cases:
                        p = np.array([len(c) for c in cases], float) / N
                        Y = yhat[:, indx]
                        info = (np.column_stack([_mean(Y[:, c]) for c in cases]), [_cov(Y[:, c]) for c in cases], p / _sum(p))
                    else:
                        info = (_mean(yhat[:, indx])[:, None], [_cov(yhat[:, indx])], np.ones(1))
                if known:
                    info = (S0.Mean, [np.zeros_like(self.P)], np.ones(1))
                if prior_mixture or not np.isfinite(override) or niter % override:
                    yhat, lpost, lprior = draw_particles(qmc, *info, prior, N, tol)
                else:
                    qmc_sample = False
                    slices += 1
                    xsim, fsim = self._slice(S0, prior, ymode)
                    log_ml, flag = harmonic_mean(xsim.T, fsim, 2 / N)
                    yhat, lpost, lprior = draw_particles(xsim.T, S0.Mean, S0.Variance, S0.proba, prior, N, tol)
                    info = info if prior_mixture else (info[0], info[1], info[2])
                    scale = 1.0
                    mhm = flag == 0
                    if flag:
                        override = np.inf
        # updated state
        PKF, U, s = self._pkf_draws(-1)
        X = self._updated(sample, indx)
        if mhm:
            liky = -log_ml * 2
            if not as_dynare("ppf_harmonic_mean_jacobian", self.ctx):
                liky -= prior.log_det(0)
        else:
            terms = lik + lprior - lpost
            mn = np.nanmin(terms)
            liky = float(-2 * _log(np.array([_sum(_exp(-lik / 2 - lprior / 2 + lpost / 2 + mn / 2)) / N]))[0] + mn)
        nu = len(s)
        chi2 = None
        if nu == 0:
            _, sx = _svd(_cov(X))
            same = not np.any(sx > 1.0e-12)
        else:
            chi2 = self._chi2(X, U, s)
            same = bool(np.max(chi2) < _chi2inv(1 - 1 / N / 2, nu))
        if ((self.pkf_id == self.base_id or (abs(ESS - N) < (1 / N) ** 2 and niter == 1 and from_pkf) or same)
                and self._pkf_share(sample, indx)):
            S = States(PKF, self.alphahat[:, [1]], [self.Py], use_pkf_distribution=True)
        else:
            if cases:
                parts = [X[:, c] for c in cases]
                p = np.array([len(c) for c in cases], float) / N
                S = States(X, np.column_stack([_mean(c) for c in parts]), [_cov(c) for c in parts], p / _sum(p), use_pkf_distribution=False)
            else:
                S = States(X, _mean(X)[:, None], [_cov(X)], use_pkf_distribution=False)
            if not self.opt("draw_states_from_empirical_density"):
                S.Draws = draw_particles(qmc, S.Mean, S.Variance, S.proba, None, N, tol, want=False)[0]
        S.Variance_rank = nu
        S.use_modified_harmonic_mean = mhm
        if nu:
            self._qqplot(chi2, nu)
        self.info.update(ess=ESS, iterations=niter, proposal="PKF" if niter == 1 and from_pkf else "prior and resampled draws",
                         regimes=self._regimes(sample, indx), slices=slices, harmonic_mean=mhm)
        return S, liky, sample, indx

    def _redraw(self, sample, yhat, lpost, lprior, info, prior, ns):
        """The ``while infox(1)`` loop: a particle without a solution is drawn again from the current proposal."""
        yhat, lpost, lprior = yhat.copy(), lpost.copy(), lprior.copy()
        keep = as_dynare("ppf_redraw_keeps_weights", self.ctx)
        for k in np.flatnonzero(~sample.ok):
            for tries in range(MAX_ITERATIONS):
                base = np.asarray(self.rng.randn((1, ns)), float).reshape(1, ns)
                y, lp, lq = draw_particles(base, *info, prior, 1, self.tol)
                yhat[:, k] = y[:, 0]
                one = self.update(y)
                if one.ok[0]:
                    break
            else:
                raise ParticleFilterError(f"the particle filter found no state that can be updated in period {self.t} after {MAX_ITERATIONS} draws "
                                          "(Dynare would go on without end)")
            if not keep:
                lpost[k], lprior[k] = lp[0], lq[0]
            sample.lik[k], sample.ok[k], sample.gid[k] = one.lik[0], True, one.gid[0]
            sample.y11[:, k], sample.eta[:, k] = one.y11[:, 0], one.eta[:, 0]
        self.info["redrawn"] = self.info.get("redrawn", 0) + int(0 if keep is None else 1)
        return yhat, lpost, lprior

    def _cases(self, sample, indx, ns):
        """The drawn particles (positions in ``indx``) by regime of the period, when a mixture can be fitted (else None)."""
        names = list(self.update.table)
        on = np.array([[bool(r[0]) for r, _ in names[g]] for g in sample.gid[indx]]) if self.ctx.k > 1 else None
        if self.ctx.k == 1:
            bind = np.array([bool(r[0][0][0]) for r in names])[sample.gid[indx]]
            cases = [np.flatnonzero(~bind), np.flatnonzero(bind)]
        else:
            if self.ctx.k > 2 or as_dynare("ppf_two_constraints_stop", self.ctx):
                raise ParticleFilterError("the particle filter stops with two constraints: state_importance_sampling.m sorts the "
                                          "particles by regime with misplaced arguments of find and ismember. options_.occbin.filter.particle.state_importance_sampling.pkf_init=false "
                                          "takes the other algorithm, which does work")
            a, b = on[:, 0], on[:, 1]
            cases = [np.flatnonzero(c) for c in (~a & ~b, a & ~b, b & ~a, a & b)]
        n = np.array([len(c) for c in cases])
        half = ns * (ns + 1) / 2
        use = (n < min(self.N - half, 0.9 * self.N)) & (n > max(half, 0.1 * self.N))
        if use.any() and np.array_equal(use, n > 0) and use.sum() > 1:
            return [c for c, u in zip(cases, use) if u]
        return None

    # -------------------------------------------------------------- mcmc_draws.m
    def _slice(self, S0, prior, ymode):
        """Slice sampler of the state of the period before, in the units of its standard normal draws: (ns x N, N)."""
        from .octave_specfun import norminv
        from .samplers import slice_iteration
        UR, _, s = prior.parts[0]
        x = (np.asarray(_mt(UR, (ymode - S0.Mean[:, 0])[:, None], ta=True)).ravel()) * np.sqrt(1.0 / s)
        burn = int(self.opt("state_importance_sampling.slice_burnin"))
        n = self.N + burn
        lb, ub = norminv(1.0e-10), norminv(1 - 1.0e-10)
        ns = len(s)
        W = np.full(ns, 0.8 * (ub - lb))
        L, H = np.full(ns, lb), np.full(ns, ub)
        B = np.asarray(_mt(UR, np.diag(np.sqrt(s))))
        mean = S0.Mean[:, [0]]

        def density(z):
            y = np.asarray(_mt(B, z.reshape(-1, 1))) + mean
            one = self.update(y)
            if not one.ok[0]:
                return -1.0e8
            return float(-(one.lik[0] / 2 + prior.minus2log(y)[0][0] / 2))

        def draw():
            while True:
                p = np.asarray(self.rng.randn(ns), float).ravel()
                if np.all((p >= L) & (p <= H)):
                    return p
        X, F = np.empty((ns, n)), np.empty(n)
        kernel, (_, UN, _) = self.update.kernel, prior.parts[0]
        k, tried = 0, -1
        while k < n:
            if kernel is not None and not _rl.exact() and k > tried:
                done = kernel.slices(x, n, L, H, W, B, mean[:, 0], prior.log_det(0), 1.0 / s, UR, UN, self.tol, self.rng, X, F, k)
                if done > k:
                    x, k = X[:, done - 1].copy(), done
                    continue
                tried = k                        # this iteration in Python, then the kernel again
            x, f, _, _ = slice_iteration(density, x, L, H, W, self.rng, draw)
            X[:, k], F[k] = x, f
            k += 1
        return X[:, burn:], F[burn:]

    # -------------------------------------------------------------- engine.m
    def filter(self, S0: States | None):
        run, N = self.run, self.N
        if S0 is None:
            U, s = _svd(0.5 * (self.P + self.P.T))
            on = s > 1.0e-12
            if on.any():
                q = qmc_normals(int(on.sum()), N, 1, self.rng)
                D = np.asarray(_mt(np.asarray(_mt(U[:, on], np.diag(np.sqrt(s[on])))), q, tb=True)) + self.a[:, None]
            else:
                D = np.repeat(self.a[:, None], N, axis=1)
            S0 = States(D, self.a[:, None], [self.P], Variance_rank=int(on.sum()))
        diagnostics = bool(self.opt("diagnostics.status")) or bool(self.opt("empirical_data_density.status"))
        shocks = None
        if diagnostics:
            U, s = _svd(self.ctx.Q)
            on = np.sqrt(np.abs(s)) > 1.0e-10
            q = qmc_normals(int(on.sum()), N, 1, self.rng)
            shocks = np.asarray(_mt(np.asarray(_mt(U[:, on], np.diag(np.sqrt(s[on])))), q, tb=True))
        periods = np.ravel(np.asarray(self.opt("diagnostics.graph_periods"), float)) if np.size(self.opt("diagnostics.graph_periods")) else []
        self.graphs = (bool(self.opt("diagnostics.status")) and not bool(self.opt("diagnostics.nograph"))
                       and (len(periods) == 0 or self.t in periods))
        start = self.rng.u.mark(), self.rng.n.mark()
        crit = float(self.opt("state_importance_sampling.logpost_crit_threshold"))

        def rewind():
            self.rng.u.rewind(start[0])
            self.rng.n.rewind(start[1])
        if self.opt("state_importance_sampling.pkf_init") and (S0.use_pkf_distribution or not self.opt("draw_states_from_empirical_density")):
            res = self.importance(S0)
            liky = res[1]
            if abs(liky - self.likpkf) > crit:
                liky1 = liky
                new = None
                if not res[0].use_modified_harmonic_mean:
                    rewind()
                    tmp = self.importance(S0, 1)
                    if abs(tmp[1] - self.likpkf) < crit or np.isinf(liky):
                        new = tmp
                if new is None:
                    rewind()
                    liky1 = self.conditional(S0)[1]
                if abs(liky1 - self.likpkf) < crit and new is None:
                    tol0 = self.tol
                    for factor in (10, 100, 0.1):
                        self.tol = tol0 * factor
                        rewind()
                        tmp = self.importance(S0)
                        if abs(tmp[1] - self.likpkf) < crit:
                            new = tmp
                            break
                    self.tol = tol0
                if new is not None:
                    res = new
        else:
            res = self.conditional(S0)
        S, liky, sample, indx = res
        if diagnostics:
            if (not len(periods) and S0.use_pkf_distribution and S.use_pkf_distribution and not self.o.get("debug", False)):
                self.graphs = False
            if self.graphs:
                run.predictive_graph(self, S0, shocks)
            if not as_dynare("ppf_diagnostics_never_stop", self.ctx) and S.Variance_rank == 0:
                S.stop_particles = True
        elif S.Variance_rank == 0:
            S.stop_particles = True
        return S, liky

    def _qqplot(self, chi2, ns):
        """The figure of state_importance_sampling.m and pkf_conditional_density.m (kept for the results layer to draw)."""
        if getattr(self, "graphs", False):
            N = self.N
            x = np.array([_chi2inv(0.5 * 1 / N + j / N, ns) for j in range(N)])
            self.run.figures[("state", self.t)] = dict(x=x, y=np.sort(chi2))


# ====================================================================== marginal_density.m
def harmonic_mean(x2, logpo2, tolerance):
    """marginal_density.m of +ppf: Geweke's modified harmonic mean of the draws ``x2`` (n x npar); ``(value, crit_flag)``."""
    n, npar = x2.shape
    mode = float(np.max(logpo2))
    mu = _mean(x2.T)
    S = _cov(x2.T)
    with np.errstate(all="ignore"):
        try:
            if _rl.exact():
                R, fail = _rl.chol(S)
                if fail:
                    raise np.linalg.LinAlgError
            else:
                R = np.linalg.cholesky(S)
            logdet = 2 * float(_sum(_log(np.diag(R))))
        except np.linalg.LinAlgError:
            logdet = np.nan
        iS = np.asarray(_rl.inv(S)) if _rl.exact() else (np.linalg.inv(S) if np.linalg.matrix_rank(S) == npar else np.full(S.shape, np.inf))
    D = x2 - mu
    dev0 = _sum(np.asarray(_mt(D, iS)) * D, 1)
    increase, flag = 1.0, 0
    checks, values = [], []
    probs = [0.1 + 0.1 * k for k in range(9)]                    # Octave's range 0.1:0.1:0.9
    while True:
        dev = dev0 / increase
        m = np.empty(9)
        for k, p in enumerate(probs):
            on = dev <= _chi2inv(p, npar)
            lf = -math.log(p) - (npar * LOG2PI + (npar * math.log(increase) + logdet) + dev[on]) / 2
            with np.errstate(all="ignore"):
                tmp = float(_sum(_exp(lf - logpo2[on] + mode))) if on.any() else 0.0
                m[k] = mode - (math.log(tmp / n) if tmp > 0 else (-np.inf if tmp == 0 else np.nan))
        with np.errstate(all="ignore"):
            checks.append(abs((m[8] - m[0]) / m[8]))
        values.append(float(_sum(m) / 9))
        if checks[-1] > tolerance or np.isinf(m[0]):
            first = increase == 1
            increase = 1.2 * increase
            if not first and increase > 20:
                flag = 1
                break
        else:
            break
    c = np.array(checks)
    im = 0 if np.isnan(c).all() else int(np.nanargmin(c))
    return values[im], flag


# ====================================================================== the loop over the periods
class ParticleRun:
    def __init__(self, ctx, kalman_tol, python=False):
        self.ctx, self.kalman_tol, self.python = ctx, float(kalman_tol), python
        self.rng = OctaveRandom(0)
        self.N = int(self.opt("number_of_particles"))
        self.figures = {}
        self.history = []
        self.table = {}

    def opt(self, name):
        v = self.ctx.o.get("filter.particle." + name)
        return DEFAULTS[name] if v is None else v

    def predictive_graph(self, period, S0, shocks):
        """The figure of graphs.m that Dynare draws under Octave: the simulated observations against the PKF's predictive density."""
        ctx, di = self.ctx, period.update.di
        Z = ctx.Z[di]
        ob = ctx.ob
        Y10 = []
        for k in range(self.N):
            init = np.zeros(ctx.n)
            init[ctx.r] = S0.Draws[:, k]
            flag, out = ctx.solver.solve(shocks[:, k][None, :], init, ctx.sim)
            if not flag:
                Y10.append(Z @ (out.piecewise[0, ctx.r] - ob.ys[ctx.r]))
        z10 = np.array(Y10).T
        n = z10.shape[1]
        PZ = Z @ self.P1y @ Z.T + ctx.H[np.ix_(di, di)]
        mean = Z @ self.a1y
        y = period.update.y2[di]
        U, s = _svd(0.5 * (PZ + PZ.T))
        on = s > 1.0e-12
        if not on.any():
            return
        UP, iS = U[:, on], 1.0 / s[on]
        Uz, sz = _svd(_cov(z10))
        oz = sz > 1.0e-12
        UZ, iSZ = Uz[:, oz], 1.0 / sz[oz]

        def q(B, w, v):
            return np.sum((B.T @ v) ** 2 * w[:, None], axis=0)
        chi2 = q(UP, iS, z10 - mean[:, None])
        chi2y = float(q(UP, iS, (y - mean)[:, None])[0])
        chi2z = float(q(UZ, iSZ, (y - z10.mean(axis=1))[:, None])[0])
        i1, i2 = int(np.argmin(q(UP, iS, z10 - y[:, None]))), int(np.argmin(q(UZ, iSZ, z10 - y[:, None])))
        x = np.array([_chi2inv(0.5 * 1 / n + j / n, int(on.sum())) for j in range(n)])
        self.figures[("predictive", period.t)] = dict(x=x, y=np.sort(chi2), data=[(chi2y, chi2z), (chi2y, float(chi2[i1])), (chi2y, float(chi2[i2]))])


def _smoothed(ctx, res, i, Y, data_index):
    """The PKF's ``alphahaty`` and ``V(:,:,1)`` of period i + 1 (occbin_kalman_update0 with the final regime's matrices)."""
    mm, pp = ctx.mm, ctx.Z.shape[0]
    none = np.zeros(0, int)
    T, R, C = res.TT[i], res.RR[i], res.CC[i]
    if i == 0:
        step = _of._Step(ctx, res.ainit, res.ainit, res.Pinit, res.Pinit, none, data_index[0], Y[:, 0], T, R, C, np.zeros(pp))
    else:
        step = _of._Step(ctx, res.a0[:, i - 1], res.a1[:, i - 1], res.P0[i - 1], res.P1[i - 1], data_index[i - 1], data_index[i], Y[:, i],
                         T, R, C, res.v[:, i - 1])
    up = step.update(T, R, C)
    P1, P2 = step.P1_1, up["P1_2"]
    N2 = np.zeros((mm, mm))
    if len(step.di2):
        Z2 = ctx.Z[step.di2]
        F = Z2 @ P2 @ Z2.T + ctx.H[np.ix_(step.di2, step.di2)]
        if ctx.o.get("rescale_prediction_error_covariance", False):
            sg = np.sqrt(np.diag(F))
            iF = np.linalg.inv(F / np.outer(sg, sg)) / np.outer(sg, sg)
        else:
            iF = np.linalg.inv(F)
        N2 = Z2.T @ iF @ Z2
    N1 = step.L1.T @ (T.T @ N2 @ T) @ step.L1
    if len(step.di1):
        Z1 = ctx.Z[step.di1]
        N1 = Z1.T @ step.iF1 @ Z1 + N1
    return step, up, P1 - P1 @ N1 @ P1


def particle_filter(ctx, Y, a, P, data_index=None, presample=0, kalman_tol=1e-10, base_value=None, lik_init=1, harvey=10.0, riccati_tol=1e-6,
                    no_more_missing=1, python=False, first_date=None, final=False):
    """missing_observations_kalman_filter.m with ``options_.occbin.filter.particle.status`` or ``.init_periods_using_particles``: the piecewise
    Kalman filter's :class:`~pydyn.occbin_filter.PKFResult` with the particle filter's likelihood terms.  Also: ``particles`` (per period: likelihood
    terms, effective sample, iterations, regimes of the particles), ``use_pkf`` and ``figures``."""
    o = ctx.o
    pp, last = Y.shape
    if data_index is None:
        data_index = [np.flatnonzero(~np.isnan(Y[:, t])) for t in range(last)]
    fpou = int(o["likelihood.first_period_occbin_update"])
    if o.get("filter.particle.ensemble_kalman_filter"):
        raise ParticleFilterError(ENKF_MESSAGE)
    if fpou > 1 and as_dynare("ppf_first_period_update", ctx) and fpou <= last:
        raise ParticleFilterError("Dynare's particle filter needs options_.occbin.likelihood.first_period_occbin_update = 1 (with a later "
                                  "period Dynare stops: 'StateVector' undefined)")
    trace = [None] * last
    ctx.kalman_tol = float(kalman_tol)
    res = _of._pkf_forward(ctx, Y, a, P, data_index, presample, trace=trace, check_inf=False,
                           regimes_init=_of.initial_regimes(ctx, "likelihood", Y.shape[1]))
    use_updated = bool(o["likelihood.use_updated_regime"])
    stop = res.error_period if res.error_code else last + 1
    raw = 2.0 * np.asarray(res.lik) if not res.error_code else np.asarray(res.lik).copy()
    run = ParticleRun(ctx, kalman_tol, python)
    lik = raw.copy()
    likUB = None
    if base_value is not None:
        likUB = _of._max_data_density(ctx, P, data_index, fpou, lik_init, harvey, riccati_tol, no_more_missing)
    status, init = bool(o.get("filter.particle.status")), bool(o.get("filter.init_periods_using_particles"))
    first_binding = int(o["likelihood.first_period_binding_regime_allowed"])
    use_pkf = np.zeros(last, bool)
    S = None
    base = ctx.base

    cycled = np.zeros(last, int)            # particle updates whose regime search cycled, per period (compiled ones: shared.cyc)
    shared = None
    if not python and (status or init):
        from . import occbin_kernel as _ok
        try:
            shared = _ok.Particles.shared(ctx, Y, data_index)
        except _ok.GiveUp:                       # numpy does the same
            pass

    def fail(t):
        out = _of.PKFResult(np.inf, 0.5 * lik, res.a0, res.a1, res.P0, res.P1, res.regimes, 320, t, res.TT, res.RR, res.CC, res.v)
        out.particles, out.use_pkf, out.figures = run.history, use_pkf, run.figures
        return out
    for i in range(last):
        t = i + 1
        if t == stop:
            return fail(t)
        if t >= fpou:
            regy = trace[i][0]
            likx = np.inf if t < first_binding and regy[0] != base else raw[i]
            if status or init:
                if i == 0:
                    reg0, rule2 = (base, base), (ctx.T0, ctx.R0, np.zeros(ctx.mm))
                else:
                    prev = trace[i - 1]
                    reg0 = prev[0][1:3] if prev is not None else (base, base)
                    rule2 = ((ctx.T0, ctx.R0, np.zeros(ctx.mm)) if prev is None else ctx.rule(prev[1]) if len(prev) == 2 else prev[1:])
                step, up, V1 = _smoothed(ctx, res, i, Y, data_index)
                updater = _Updater(ctx, run.table, i, Y, data_index, regy, reg0, rule2, shared)
                updater.cycled = cycled
                period = _Period(run, i, updater, (likx, step.a_prev, step.P_prev, res.P0[i], up["alphahat"], V1))
                run.a1y, run.P1y = up["a1"][:, 1], up["P1_2"]
                with np.errstate(all="ignore"):
                    S, liky = period.filter(S)
                likx = liky
                use_pkf[i] = S.use_pkf_distribution
                run.history.append(dict(period=t, pkf=0.5 * raw[i], ppf=0.5 * liky, use_pkf=S.use_pkf_distribution, **period.info))
                run.last_state = S
                if S.stop_particles:
                    status = False
                if S.use_pkf_distribution:
                    init = False
            if np.isinf(likx):
                return fail(t)
            if use_updated:
                lik[i] = likx
        if likUB is not None:
            likUB[i] = lik[i]
            bound = -_of._seqsum_half(likUB, presample)
            if bound < base_value:
                out = _of.PKFResult(-bound, 0.5 * likUB, res.a0, res.a1, res.P0, res.P1, res.regimes, 0, 0, res.TT, res.RR, res.CC, res.v)
                out.rejected_at, out.particles, out.use_pkf, out.figures = t, run.history, use_pkf, run.figures
                return out
    res.lik = 0.5 * lik
    res.LIK = _of._seqsum_half(lik, presample) if _rl.exact() else float(np.sum(res.lik[presample:]))
    res.regimes = res.regimes[:last]
    res.particles, res.use_pkf, res.figures, res.states = run.history, use_pkf, run.figures, S
    if shared is not None:
        cycled += shared.cyc
    res.periodic_periods = np.union1d(res.periodic_periods, np.flatnonzero(cycled) + 1).astype(int)
    if np.isfinite(res.LIK):
        _of.periodic_solution_warning(ctx.ob.model, res.periodic_periods, first_date, ctx.o, ppf=True, final=final)
    return res


ENKF_MESSAGE = ("options_.occbin.filter.particle.ensemble_kalman_filter=true is refused: Dynare 7.2 stops in this branch (its state structure lacks "
                "the field graph_info; under Octave already cov(.., 'partialrows') fails). pydyn's own ensemble Kalman filter for models with "
                "occbin constraints is options_.occbin.obc_filter = 'enkf';")
