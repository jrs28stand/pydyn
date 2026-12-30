# This file is part of pydyn.
#
# It is a Python port of matlab/nonlinear-filters/{sequential_importance_particle_filter,
# auxiliary_particle_filter, conditional_particle_filter, gaussian_filter, gaussian_filter_bank,
# nonlinear_kalman_filter, iterate_law_of_motion, measurement_equations, resample,
# traditional_resampling, multivariate_smooth_resampling, univariate_smooth_resampling, neff,
# probability2, reduced_rank_cholesky, unscented_sigma_points, spherical_radial_sigma_points}.m,
# matlab/estimation/qr2.m and matlab/missing/mex/local_state_space_iterations/
# local_state_space_iteration_2.m (with mex/sources/local_state_space_iterations/
# local_state_space_iteration_2.cc) of Dynare 7.2 (Copyright (C) 2009-2025 Dynare Team,
# https://www.dynare.org, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's nonlinear filters for models approximated at order 2 and above.

``gf``, ``gmf``, ``nlkf``, ``cpf`` and ``apf`` of Dynare 7.2 have defects in their likelihoods (docs/DYNARE_BUGS.md; docs/NONLINEAR_FILTERS.md). By default the corrected filters of :mod:`pydyn.nonlinear_filters_corrected` run; with
``replicate_bugs`` the functions of this file whose names start with ``_dynare_`` reproduce Dynare 7.2. ``sis`` is one function.

Missing observations (``NaN`` in ``Y``) are accepted by all the filters, except with ``replicate_bugs`` (Dynare 7.2 refuses them).

The state space is the reduced form of ``non_linear_dsge_likelihood.m``: the rows of the decision
rule restricted to the union of the state and observed variables (``dr.restrict_var_list``),
``mf0`` the positions of the state variables and ``mf1`` those of the observed variables in it.
Particles are columns (``n`` state variables x ``N`` particles), as in Dynare.

Every filter returns ``(LIK, lik)``: minus the log likelihood summed from period ``start`` (1-based)
and the log density of every period (``NaN``/``-inf`` where Dynare stops early). Random numbers come
from a stream (:mod:`pydyn.octave_rng`) with MATLAB's ``randn(r, c)``/``rand(r, c)`` calls, so the
filters consume them in Dynare's order; with :class:`~pydyn.octave_rng.OctaveRandomStream` they
reproduce Dynare under Octave exactly.

``resampling_method=smooth`` cannot be reproduced bit for bit: Dynare orthogonalises the particles
with ``eig(P'*(P/N))``, and MATLAB/Octave pick the symmetric or the general eigensolver (different
order and signs of the eigenvectors, hence a different use of the uniform numbers) according to
whether the computed product happens to be exactly symmetric, which depends on the rounding of the
BLAS. pydyn applies the same rule to its own product; given the same decomposition the result is
Dynare's.

What looks like a slip in Dynare's code is corrected by default and reproduced with ``replicate_dynare_bugs`` (what remains in
``DYNARE_QUIRKS`` is reproduced); configurations where Dynare's code stops with an error raise :class:`NonlinearFilterError` with the
reason.
"""
from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass

import math

import numpy as np
from scipy import linalg

from .dynare_bugs import dynare_bug
from scipy.special import gammaln

__all__ = ["ReducedForm", "ParticleOptions", "NonlinearFilterError", "local_state_space_iteration_2",
           "iterate_law_of_motion", "measurement_equations", "unscented_sigma_points",
           "spherical_radial_sigma_points", "reduced_rank_cholesky", "probability2", "neff", "resample",
           "traditional_resampling", "multivariate_smooth_resampling", "univariate_smooth_resampling",
           "sequential_importance_particle_filter", "auxiliary_particle_filter", "conditional_particle_filter",
           "initial_particles", "gaussian_filter", "nonlinear_kalman_filter", "gaussian_mixture_filter", "FILTERS", "DYNARE_QUIRKS"]

#: behaviour of Dynare 7.2 that pydyn reproduces by default, without a switch: judged possibly intended (needs the owner's decision)
#: or intended. The defects of the filters are corrected by default and registered (``pydyn.dynare_bugs``: the entries ``particle-*``,
#: ``gf-*``, ``gmf-*``, ``nlkf-*`` and ``cpf-*``).
DYNARE_QUIRKS = (
    "gf and nlkf with sigma points: no resampling options are used (the nodes are deterministic: intended)",
)


class NonlinearFilterError(Exception):
    """A configuration or state where Dynare's code stops with an error."""


@dataclass
class ParticleOptions:
    """``options_.particle`` (the fields the filters use), with Dynare's defaults."""
    filter_algorithm: str = "sis"
    number_of_particles: int = 5000
    resampling: str = "systematic"          # systematic | none | generic
    resampling_threshold: float = 0.5
    resampling_method: str = "kitagawa"     # kitagawa | stratified | smooth
    proposal_approximation: str = "unscented"      # unscented | cubature | montecarlo
    distribution_approximation: str = "unscented"  # unscented | cubature | montecarlo
    unscented_alpha: float = 1.0
    unscented_beta: float = 2.0
    unscented_kappa: float = 1.0
    pruning: bool = False                   # options_.particle.pruning
    cpf_weights: str = "amisanotristani"    # amisanotristani | murrayjonesparslow
    initialization: int = 1
    initial_state_prior_std: float = 0.1
    mixture_state_variables: int = 5        # options_.particle.mixture_state_variables (gmf)
    mixture_structural_shocks: int = 1      # options_.particle.mixture_structural_shocks (gmf)
    mixture_measurement_shocks: int = 1     # options_.particle.mixture_measurement_shocks: Dynare 7.2 reads it nowhere
    move_without_resampling: bool = False   # options_.particle.resampling.status.none beside generic (sis: no particle stays behind)
    replicate_bugs: bool = False            # replicate_dynare_bugs: the particle-filter defects of Dynare 7.2 (see the registry)

    def must_resample(self, weights, sample_size):
        """Resample? ``systematic``: always; ``generic``: when the effective number of particles is below ``resampling_threshold``
        times the number of particles. Dynare multiplies by ``sample_size``, the number of PERIODS (``sequential_importance_particle_filter.m``
        line 113 and the other filters), against the manual (``particle-resampling-threshold`` in docs/DYNARE_BUGS.md): reproduced with
        ``replicate_dynare_bugs``."""
        if self.resampling == "systematic":
            return True
        if self.resampling != "generic":
            return False
        e = neff(weights)
        dynare, fixed = e < self.resampling_threshold * sample_size, e < self.resampling_threshold * len(weights)
        if dynare != fixed and dynare_bug("particle-resampling-threshold", self.replicate_bugs):
            return dynare
        return fixed


@dataclass
class ReducedForm:
    """Second-order reduced form (rows: ``dr.restrict_var_list``, decision-rule order)."""
    ghx: np.ndarray
    ghu: np.ndarray
    ghxx: np.ndarray
    ghuu: np.ndarray
    ghxu: np.ndarray
    ghs2: np.ndarray
    steadystate: np.ndarray
    constant: np.ndarray
    state_variables_steady_state: np.ndarray
    mf0: np.ndarray                 # 0-based positions of the state variables
    mf1: np.ndarray                 # 0-based positions of the observed variables
    Q: np.ndarray
    H: np.ndarray
    StateVectorMean: np.ndarray = None
    StateVectorVariance: np.ndarray = None
    #: the part of StateVectorMean that belongs to the first-order component of the pruned state space (a filter_initial_state block), as a
    #: level; None: the steady state
    first_order_mean: np.ndarray = None
    # order 3 (local_state_space_iteration_3) and above (local_state_space_iteration_k), non_linear_dsge_likelihood.m
    order: int = 2
    ghxxx: np.ndarray = None
    ghuuu: np.ndarray = None
    ghxxu: np.ndarray = None
    ghxuu: np.ndarray = None
    ghxss: np.ndarray = None
    ghuss: np.ndarray = None
    use_k_order_solver: bool = False
    k_dr: dict = None              # the fields of dr local_state_space_iteration_k reads (order_var, ys, restrict_var_list)
    k_udr: dict = None             # folded_to_unfolded_dr(dr, M_, options_), or None: made when it is needed
    k_M: dict = None               # nstatic, npred, nboth, nfwrd, exo_nbr
    k_options: dict = None         # order, threads.local_state_space_iteration_k
    replicate_bugs: bool = False   # replicate_dynare_bugs: iterate_law_of_motion's shocks at order > 3
    params: np.ndarray = None      # the parameters after the steady state (observation trends)
    #: heteroskedastic_filter (pydyn.nonlinear_options): the reduced form of every period, one object per different covariance matrix
    #: of the shocks; None: this one in all periods.  The initial distribution is always that of this one.
    path: list = None

    def pruned_state_rows(self):
        """``mf0_`` of the particle filters: the rows of the pruned output that hold the state variables (order 3: the three
        blocks of local_state_space_iteration_3's pruned state, each with the rows of ``ghx``)."""
        if self.order == 3:
            m = self.ghx.shape[0]
            return np.concatenate([self.mf0, self.mf0 + m, self.mf0 + 2 * m])
        return self.mf0

    def pruned_initial(self, StateVectors):
        """``StateVectors_`` of the particle filters at the start (order 3: ``repmat(StateVectors, 3, 1)``)."""
        if self.order == 3:
            return np.tile(StateVectors, (3, 1))
        return StateVectors.copy()


# ====================================================================== state space
def _kron_cols(a, b):
    """Column-wise Kronecker products: column j is kron(a[:, j], b[:, j])."""
    return (a[:, None, :] * b[None, :, :]).reshape(a.shape[0] * b.shape[0], a.shape[1])


def local_state_space_iteration_2(yhat, epsilon, ghx, ghu, constant, ghxx, ghuu, ghxu, yhat_=None, ss=None):
    """Second-order transition (Dynare's local_state_space_iteration_2): with ``yhat_`` and ``ss`` the
    pruned version, returning ``(y, y_)`` where ``y_`` is the first-order (pruned) state plus ``ss``."""
    from . import _ckernel, reflapack as _rl
    out = None
    if not _rl.exact():
        out = _ckernel.lssi2_np(yhat, epsilon, ghx, ghu, constant, ghxx, ghuu, ghxu, yhat_, ss)      # the lines below, compiled
    elif yhat_ is None or ghx.shape[1] >= epsilon.shape[0]:
        out = _ckernel.lssi2(yhat, epsilon, ghx, ghu, constant, ghxx, ghuu, ghxu, yhat_, ss)         # the MEX's loops, in its order
    if out is not None:
        return out
    yq = yhat if yhat_ is None else yhat_
    y = (constant[:, None] + ghx @ yhat + ghu @ epsilon + 0.5 * (ghxx @ _kron_cols(yq, yq))
         + 0.5 * (ghuu @ _kron_cols(epsilon, epsilon)) + ghxu @ _kron_cols(yq, epsilon))
    if yhat_ is None:
        return y
    return y, ghx @ yhat_ + ghu @ epsilon + ss[:, None]


def _mex(name, nlhs, *args):
    from . import korder
    try:
        return korder.mex_call(name, nlhs, *args)
    except korder.MexError as exc:
        raise NonlinearFilterError(f"{name}: {exc}") from None


def unfolded_dr(k_dr, k_M, k_options):
    """``folded_to_unfolded_dr(dr, M_, options_)``."""
    return _mex("folded_to_unfolded_dr", 1, k_dr, k_M, k_options)[0]


def _in_blocks(X, epsilon, rf, pruning, X_):
    """:func:`iterate_law_of_motion` by :mod:`pydyn._pfold`, or None."""
    from . import _pfold, reflapack
    if not reflapack.regroup() or X.shape[1] != epsilon.shape[1]:
        return None
    if rf.use_k_order_solver:
        if dynare_bug("particle-iterate-law-of-motion", rf.replicate_bugs):
            return None
        y = _pfold.iterate_k(rf, X, epsilon)
        return None if y is None else (y, None)
    if rf.order == 2:
        return _pfold.iterate_2(rf, X, epsilon, X_) if _pfold.worthwhile_2(rf, X.shape[1]) and pruning == (X_ is not None) else None
    if not pruning:
        y = _pfold.iterate_3(rf, X, epsilon, False)
        return None if y is None else (y, None)
    if X_ is None or X_.shape[1] != epsilon.shape[1]:
        return None
    return _pfold.iterate_3(rf, X_, epsilon, True)


def iterate_law_of_motion(StateVectors, epsilon, rf: ReducedForm, pruning=False, StateVectors_=None):
    """Particles at t+1 (all restricted variables, levels); with ``pruning`` also the pruned states.

    ``iterate_law_of_motion.m``: order 2 local_state_space_iteration_2, order 3 Dynare's local_state_space_iteration_3 MEX
    file (pruned: on the three-block state), above 3 (``use_k_order_solver``) local_state_space_iteration_k. Dynare 7.2
    passes ``zeros(exo_nbr, 1)`` as the shocks there, so that the MEX file stops ("epsilon and yhat don't have the same
    number of columns") with more than one particle and ignores the shocks with one: pydyn passes the shocks
    (``replicate_dynare_bugs`` reproduces Dynare's call). The default mode takes the particles in blocks (:mod:`pydyn._pfold`; at order
    2 where that is faster)."""
    out = _in_blocks(StateVectors, epsilon, rf, pruning, StateVectors_)     # equal up to rounding
    if out is not None:
        return out
    ssv = rf.state_variables_steady_state[:, None]
    yhat = StateVectors - ssv
    if yhat.shape[1] == 1 and epsilon.shape[1] > 1:
        yhat = np.repeat(yhat, epsilon.shape[1], axis=1)
    if rf.use_k_order_solver:
        eps = np.zeros((epsilon.shape[0], 1)) if dynare_bug("particle-iterate-law-of-motion", rf.replicate_bugs) else epsilon
        if rf.k_udr is None:
            rf.k_udr = unfolded_dr(rf.k_dr, rf.k_M, rf.k_options)
        dr = {k: v for k, v in rf.k_dr.items() if k[:2] != "g_"}         # (the MEX file reads the tensors from k_udr)
        x = _mex("local_state_space_iteration_k", 1, yhat, eps, dr, rf.k_M, rf.k_options, rf.k_udr)[0]
        return x, None
    if rf.order == 3:
        args = (rf.ghx, rf.ghu, rf.ghxx, rf.ghuu, rf.ghxu, rf.ghs2.reshape(-1, 1), rf.ghxxx, rf.ghuuu, rf.ghxxu,
                rf.ghxuu, rf.ghxss, rf.ghuss, rf.steadystate.reshape(-1, 1), 1.0)
        if pruning:
            if StateVectors_ is None:
                raise NonlinearFilterError("iterate_law_of_motion: with pruning, the components of the augmented "
                                           "pruned state space are an required input")
            yhat_ = StateVectors_ - np.tile(ssv, (3, 1))
            if yhat_.shape[1] == 1 and epsilon.shape[1] > 1:
                yhat_ = np.repeat(yhat_, epsilon.shape[1], axis=1)
            x, x_ = _mex("local_state_space_iteration_3", 2, yhat_, epsilon, *args, True)
            return x, x_
        return _mex("local_state_space_iteration_3", 1, yhat, epsilon, *args, False)[0], None
    if pruning:
        if StateVectors_ is None:
            raise NonlinearFilterError("iterate_law_of_motion: with pruning, the components of the augmented "
                                       "pruned state space are an required input")
        yhat_ = StateVectors_ - ssv
        if yhat_.shape[1] == 1 and epsilon.shape[1] > 1:
            yhat_ = np.repeat(yhat_, epsilon.shape[1], axis=1)
        return local_state_space_iteration_2(yhat, epsilon, rf.ghx, rf.ghu, rf.constant, rf.ghxx, rf.ghuu,
                                             rf.ghxu, yhat_, rf.steadystate)
    return local_state_space_iteration_2(yhat, epsilon, rf.ghx, rf.ghu, rf.constant, rf.ghxx, rf.ghuu,
                                         rf.ghxu), None


def measurement_equations(StateVectors, rf: ReducedForm):
    q = rf.Q.shape[0]
    y, _ = iterate_law_of_motion(StateVectors, np.zeros((q, StateVectors.shape[1])), rf)
    return y[rf.mf1, :]


# ====================================================================== numerical helpers
def unscented_sigma_points(n, alpha=1.0, beta=2.0, kappa=1.0):
    """Nodes ((2n+1) x n) and the weights W_m, W_c of the unscented transform (kept between calls: read-only arrays)."""
    return _unscented_sigma_points(n, float(alpha), float(beta), float(kappa))


@functools.lru_cache(maxsize=64)
def _unscented_sigma_points(n, alpha, beta, kappa):
    lam = alpha ** 2 * (n + kappa) - n
    nodes = np.hstack([np.zeros((n, 1)), np.sqrt(n + lam) * np.hstack([np.eye(n), -np.eye(n)])]).T
    w0 = lam / (n + lam)
    temp = np.ones(2 * n) / (2 * (n + lam))
    W_m = np.concatenate([[w0], temp])
    W_c = np.concatenate([[w0 + (1 - alpha ** 2 + beta)], temp])
    for a in (nodes, W_m, W_c):
        a.flags.writeable = False
    return nodes, W_m, W_c


def spherical_radial_sigma_points(n):
    """Nodes (2n x n) and the (scalar) weight of the spherical-radial cubature rule."""
    return (np.sqrt(n) * np.hstack([np.eye(n), -np.eye(n)])).T, 1.0 / (2 * n)


def _chol_upper(X):
    """MATLAB's ``chol(X)`` (upper factor, from the upper triangle); LinAlgError if not PD."""
    X = np.atleast_2d(np.asarray(X, float))
    if not np.all(np.isfinite(X)):
        raise np.linalg.LinAlgError("not finite")
    from . import reflapack as _rl
    if _rl.exact():                               # Octave's chol (reference dpotrf 'U')
        R, p_ = _rl.chol(X)
        if p_:
            raise np.linalg.LinAlgError("not positive definite")
        return R
    return linalg.cholesky(X, lower=False, check_finite=False)


def _chol_lower_from_lower(X):
    """MATLAB's ``chol(X, 'lower')`` (from the lower triangle)."""
    X = np.atleast_2d(np.asarray(X, float))
    if not np.all(np.isfinite(X)):
        raise np.linalg.LinAlgError("not finite")
    return linalg.cholesky(X, lower=True, check_finite=False)


def reduced_rank_cholesky(X):
    """Dynare's reduced_rank_cholesky: ``T`` with ``T'T = X`` (upper Cholesky factor, or a reduced-rank
    factor from the eigen decomposition when X is only semi-definite). Returns NaN (1 x 1) when X is not
    positive semi-definite, as Dynare."""
    X = np.atleast_2d(np.asarray(X, float))
    try:
        return _chol_upper(X)
    except np.linalg.LinAlgError:
        pass
    if not np.all(np.isfinite(X)):
        return np.full((1, 1), np.nan)
    n = X.shape[0]
    D, U = np.linalg.eigh(X, UPLO="U")
    imax = np.argmax(np.abs(U), axis=0)
    neg = U[imax, np.arange(n)] < 0
    U[:, neg] = -U[:, neg]
    tol = np.sqrt(np.spacing(np.max(D)) * len(D) * 10)
    t = np.abs(D) > tol
    D = D[t]
    if np.any(D < 0):
        return np.full((1, 1), np.nan)
    return np.diag(np.sqrt(D)) @ U[:, t].T


def qr2_r(A):
    """R factor of ``qr2(A, 0)`` (economy QR with a non-negative diagonal)."""
    R = np.linalg.qr(A, mode="r")
    neg = np.diag(R) < 0
    R[neg, :] = -R[neg, :]
    return R


def _is_triangular(S):
    return np.array_equal(S, np.tril(S)) or np.array_equal(S, np.triu(S))


_dtrtrs = linalg.get_lapack_funcs(("trtrs",), dtype=np.float64)[0]


def solve_triangular(S, B, lower, check_finite=False):
    """``scipy.linalg.solve_triangular(S, B, lower=lower, check_finite=check_finite)`` of float64 arrays: the same call of dtrtrs without
    scipy's checks of the arguments."""
    if check_finite and not (np.isfinite(S).all() and np.isfinite(B).all()):
        return linalg.solve_triangular(S, B, lower=lower)                            # (gives the error)
    if type(S) is not np.ndarray or type(B) is not np.ndarray or S.dtype != np.float64 or B.dtype != np.float64 or S.ndim != 2 \
            or not B.size or S.shape != (B.shape[0],) * 2 or B.ndim > 2:
        return linalg.solve_triangular(S, B, lower=lower, check_finite=False)
    if S.flags.f_contiguous:
        x, info = _dtrtrs(S, B, lower=lower, trans=0)
    else:
        x, info = _dtrtrs(S.T, B, lower=not lower, trans=1)
    if info:
        return linalg.solve_triangular(S, B, lower=lower, check_finite=False)         # (gives the error)
    return x


def _mldivide(S, B):
    S = np.atleast_2d(S)
    if S.shape == (1, 1):
        return B / S[0, 0]
    if np.array_equal(S, np.tril(S)):
        return solve_triangular(S, B, True)
    if np.array_equal(S, np.triu(S)):
        return solve_triangular(S, B, False)
    return np.linalg.solve(S, B)


def probability2(mu, S, X, dynare=False):
    """Gaussian densities N(mu, S S') of the columns of X (Dynare's probability2, with its 1e-99).  ``dynare``: ``sum(foo.*foo)`` of
    probability2.m has no dimension argument, so for a variable of one dimension it adds up over the columns, and all of them get the same
    number (probability2-one-variable)."""
    X = np.atleast_2d(X)
    dim = X.shape[0]
    S = np.atleast_2d(np.asarray(S, float))
    mu = np.asarray(mu, float).reshape(-1, 1) if np.ndim(mu) == 1 else np.asarray(mu, float)
    foo = _mldivide(S, X - mu)
    quad = np.sum(foo * foo, axis=0) if dim > 1 or not dynare else np.full(X.shape[1], np.cumsum(foo * foo)[-1])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return np.exp(-0.5 * quad) / np.abs((2 * np.pi) ** (dim / 2) * np.prod(np.diag(S))) + 1e-99


def _one_dimension(rf, opts, states=True):
    """probability2-one-variable: which filters reach it is known before they run (Dynare's own versions always replicate it)."""
    if len(rf.mf1) == 1 or states and len(rf.mf0) == 1:
        dynare_bug("probability2-one-variable", opts.replicate_bugs)


def neff(w):
    """``neff.m``: 1/dot(w, w) (the reference ddot: the squares summed in order)."""
    from .refblas import ddot
    return 1.0 / ddot(w, w)


def _rcond(H):
    H = np.atleast_2d(H)
    if not np.all(np.isfinite(H)):
        return 0.0
    try:
        return 1.0 / np.linalg.cond(H, 1)
    except np.linalg.LinAlgError:
        return 0.0


# ====================================================================== resampling
def traditional_resampling(particles, weights, noise, replicate_bugs=False):
    """Kitagawa's systematic resampling (scalar ``noise``) or the "stratified" variant (one uniform per particle; sorted uniforms by
    the cumulative products of ``noise.^(1./(N:-1:1))``). In Dynare ``noise`` is a column, so that power broadcasts to an N x N matrix and the sorted
    uniforms are the cumulative products of the uniforms (nearly all particles get index 1; ``particle-stratified-resampling`` in docs/DYNARE_BUGS.md):
    ``replicate_bugs`` reproduces that. ``particles=None`` returns the 0-based indices."""
    weights = np.asarray(weights, float).ravel()
    noise = np.asarray(noise, float).ravel()
    N = len(weights)
    if noise.size == 1:
        from . import _ckernel
        indx = _ckernel.kitagawa(weights, noise[0])           # the lines below, compiled
        if indx is not None:
            return indx if particles is None else particles[indx, :]
    c = np.cumsum(weights)
    if noise.size == 1:
        randvec = (np.arange(N) + noise[0]) / N
        indx = np.searchsorted(c, randvec, side="left")   # first j with randvec(i) <= c(j)
    elif noise.size == N:
        # randvec = fliplr(cumprod(noise.^(1./(N:-1:1)))); with noise a column (Dynare) the power broadcasts to N x N and the first N
        # elements are the cumulative products of noise
        if dynare_bug("particle-stratified-resampling", replicate_bugs):
            randvec = np.cumprod(noise)
        else:
            randvec = np.cumprod(noise ** (1.0 / np.arange(N, 0, -1)))[::-1]
        indx = np.searchsorted(c, randvec, side="left")   # sum(randvec(i) > c), 0-based
    else:
        raise NonlinearFilterError("particle::resampling: Unknown method! The size of the second argument is wrong.")
    if np.any(indx >= N):
        raise NonlinearFilterError("resampling: index out of bound (the cumulated weights do not reach the "
                                   "resampling threshold; Dynare stops here too)")
    if particles is None:
        return indx
    return particles[indx, :]


def univariate_smooth_resampling(weights, particles, number_of_new_particles, u):
    M = len(particles)
    lt = np.concatenate([[0.5 * weights[0]], 0.5 * (weights[:-1] + weights[1:]), [0.5 * weights[-1]]])
    lb = np.cumsum(lt)
    uj = (np.arange(number_of_new_particles) + u) / number_of_new_particles
    rj = np.searchsorted(lb, uj, side="left")          # 1-based index of the last lambda_bar < u_j
    if np.any(rj > M):
        raise NonlinearFilterError("univariate_smooth_resampling: index out of bound")
    out = np.empty(number_of_new_particles)
    first, last = rj == 0, rj == M
    mid = ~(first | last)
    out[first] = particles[0]
    out[last] = particles[M - 1]
    r = rj[mid]
    ustar = (uj[mid] - lb[r - 1]) / lt[r]
    out[mid] = (particles[r] - particles[r - 1]) * ustar + particles[r - 1]
    return out


def multivariate_smooth_resampling(particles, weights, rng, symmetric=None):
    """Dynare 7.2's ``multivariate_smooth_resampling.m`` (components paired by rank, uncentred unweighted moments:
    ``particle-smooth-resampling`` in docs/DYNARE_BUGS.md); ``symmetric`` forces the choice of eigensolver (default:
    the symmetric one if the product is exactly symmetric, as MATLAB/Octave)."""
    N = len(weights)
    s = particles.shape[1]
    A = particles.T @ (particles * (1.0 / N))
    if (np.array_equal(A, A.T) if symmetric is None else symmetric):
        # MATLAB/Octave's eig uses the symmetric solver (ascending eigenvalues) only for an exactly
        # symmetric matrix, the general one otherwise; which one Dynare gets depends on the rounding of
        # this product (see the module docstring)
        D, P = linalg.eigh(A, driver="ev")
    else:
        D, P = np.linalg.eig(A)
    if np.iscomplexobj(D) or np.iscomplexobj(P):
        if np.max(np.abs(np.imag(D))) > 0 or np.max(np.abs(np.imag(P))) > 0:
            raise NonlinearFilterError("multivariate_smooth_resampling: complex eigenvalues")
        D, P = np.real(D), np.real(P)
    vectors = P * np.sqrt(D)[None, :]
    orth = (particles @ vectors) / D[None, :]
    new = np.zeros((N, s))
    for j in range(s):
        order = np.argsort(orth[:, j], kind="stable")
        new[:, j] = univariate_smooth_resampling(weights[order], orth[order, j], N, rng.rand(1, 1)[0, 0])
    return new @ vectors.T


def resample(particles, weights, opts: ParticleOptions, rng):
    """``resample.m``: particles are rows (N x s); ``particles=None`` returns indices (0-based)."""
    weights = np.asarray(weights, float).ravel()
    m = opts.resampling_method
    if m == "kitagawa":
        return traditional_resampling(particles, weights, rng.rand(1, 1))
    if m == "stratified":
        return traditional_resampling(particles, weights, rng.rand(len(weights), 1), opts.replicate_bugs)
    if m == "smooth":
        if particles is None:
            raise NonlinearFilterError("Particle = 0 is incompatible with the resampling_method=smooth method!")
        if np.shape(particles)[1] > 1 and not dynare_bug("particle-smooth-resampling", opts.replicate_bugs):
            from .nonlinear_filters_corrected import whitened_smooth_resampling
            return whitened_smooth_resampling(particles, weights, rng)
        return multivariate_smooth_resampling(particles, weights, rng)
    raise NonlinearFilterError("Unknown sampling method!")


# ====================================================================== particle filters
def _H_or_zero(rf):
    H = np.atleast_2d(np.asarray(rf.H, float)) if rf.H is not None and np.size(rf.H) else np.zeros((1, 1))
    return H


def _lower_chol(X, what):
    try:
        return _chol_upper(X).T
    except np.linalg.LinAlgError:
        raise NonlinearFilterError(f"chol: {what} is not positive definite (Dynare stops with an error)") from None


def _period_root(Q):
    """The factor of the shock covariance matrix of a period, which may be singular (a shock switched off)."""
    try:
        return _chol_upper(Q).T
    except np.linalg.LinAlgError:
        from .nonlinear_filters_corrected import semidefinite_root
        L = semidefinite_root(Q)
        if L is None:
            raise NonlinearFilterError("the covariance matrix of the shocks of a period is not positive semi-definite") from None
        return L


def _refuse_missing(Y, replicate):
    if replicate and np.isnan(Y).any():
        raise NonlinearFilterError("initial_estimation_checks:: particle filtering does not support missing observations "
                                   "(Dynare 7.2; pydyn's default, without replicate_dynare_bugs, handles them)")


def initial_particles(rf, S0, N, rng, pruning, replicate_bugs=False, mm=np.matmul):
    """The initial particles N(StateVectorMean, S0 S0') and, with ``pruning``, the components of their pruned state space.

    The components must add up to the state: first-order part = the Gaussian deviation (mean zero), second-order part = the
    constant ``StateVectorMean - steady state``, third-order part = 0. The values of a ``filter_initial_state`` block are the mean of the
    first-order part (``first_order_mean``), and the second-order part of these states is 0. Dynare 7.2 sets every component to the whole state
    (``particle-pruned-initial-state`` in docs/DYNARE_BUGS.md): at order 3 the pruned system then starts at three times the deviation."""
    dev = mm(S0, rng.randn(S0.shape[1], N))
    X = dev + rf.StateVectorMean[:, None]
    if not pruning:
        return X, None
    ss = rf.state_variables_steady_state[:, None]
    if ((rf.order == 3 or np.any(rf.StateVectorMean != rf.state_variables_steady_state))
            and dynare_bug("particle-pruned-initial-state", replicate_bugs)):
        return X, rf.pruned_initial(X)
    first = dev + (ss if rf.first_order_mean is None else rf.first_order_mean[:, None])
    if rf.order == 3:
        second = rf.StateVectorMean if rf.first_order_mean is None else rf.StateVectorMean - (rf.first_order_mean - rf.state_variables_steady_state)
        return X, np.concatenate([first, np.tile(second[:, None], (1, N)), np.tile(ss, (1, N))])
    return X, first


def _initial_root(rf, replicate_bugs):
    """The factor of the initial covariance: ``chol`` in Dynare 7.2, which stops if it is singular; it may be singular here."""
    try:
        return _chol_upper(rf.StateVectorVariance).T
    except np.linalg.LinAlgError:
        from .nonlinear_filters_corrected import semidefinite_root
        S = semidefinite_root(rf.StateVectorVariance)
        if S is None or dynare_bug("nonlinear-singular-initial-covariance", replicate_bugs):
            raise NonlinearFilterError("chol: the initial state variance is not positive definite (Dynare stops with an "
                                       "error)") from None
        return S


def sequential_importance_particle_filter(rf: ReducedForm, Y, start, opts: ParticleOptions, rng):
    """``sequential_importance_particle_filter.m`` (``filter_algorithm = sis``), with missing observations."""
    start = 1 if start is None else int(start)
    _refuse_missing(Y, opts.replicate_bugs)
    missing = np.isnan(Y)
    patterns = {} if missing.any() else None          # observed rows -> (rows, H[i, i], constant)
    T = Y.shape[1]
    mf0, mf1 = rf.mf0, rf.mf1
    n, p, q = len(mf0), len(mf1), rf.Q.shape[0]
    N = int(opts.number_of_particles)
    H = _H_or_zero(rf)
    lik = np.full(T, np.nan)
    if _rcond(H) < 1e-12:
        return np.nan, lik
    from . import reflapack as _rl
    octave = _rl.exact()                          # Octave's operators (reference BLAS/LAPACK, C-library exp/log, sums in order)
    def constant(H, p):
        with np.errstate(divide="ignore"):
            if octave:
                return math.log(2 * math.pi) * p + float(_rl.log(np.array([_octave_det(H)]))[0])
            return np.log(2 * np.pi) * p + np.log(np.linalg.det(H))
    const_lik, allobs, Hfull = constant(H, p), np.asarray(mf1), H
    S0 = _initial_root(rf, opts.replicate_bugs)
    path, current = rf.path, None
    Qc = _period_root(rf.Q) if path is None else None           # (noted bug particle-zero-variance-shock: a shock with stderr 0)
    mm = _rl.mtimes if octave else (lambda a, b: a @ b)
    weights = np.ones(N) / N
    pruning = bool(opts.pruning)
    StateVectors, StateVectors_ = initial_particles(rf, S0, N, rng, pruning, opts.replicate_bugs, mm)
    mf0_ = rf.pruned_state_rows()
    from . import _ckernel
    compiled = _ckernel.lib() is not None and N > 1
    from . import _pfold
    blocks = rf.order == 2 and _rl.regroup() and _pfold.worthwhile_2(rf, N)             # iterate_law_of_motion then takes them in blocks
    step = _ckernel.particle_step(rf, N, Qc, octave, pruning) if compiled and not blocks and path is None else None
    work = np.empty(2 * p * N)
    uniform = weights
    for t in range(T):
        if path is not None and path[t] is not current:
            current = rf = path[t]             # the model of period t (heteroskedastic_filter)
            Qc = _period_root(rf.Q)
            step = _ckernel.particle_step(rf, N, Qc, octave, pruning) if compiled and not blocks else None
        z = rng.randn(q, N)
        out = None if step is None else step.move(z, StateVectors, StateVectors_)
        tmp, tmp_ = iterate_law_of_motion(StateVectors, mm(Qc, z), rf, pruning, StateVectors_) if out is None else out
        rows = allobs
        if patterns is not None:
            key = missing[:, t].tobytes()
            if key not in patterns:
                i = np.flatnonzero(~missing[:, t])
                patterns[key] = (i, Hfull[np.ix_(i, i)], constant(Hfull[np.ix_(i, i)], i.size) if i.size else 0.0)
            i, H, const_lik = patterns[key]
            if i.size == 0:                       # nothing observed: the particles move, no weighting, no resampling
                lik[t] = 0.0
                StateVectors = tmp[mf0, :]
                if pruning:
                    StateVectors_ = tmp_[mf0_, :]
                continue
            rows = allobs[i]
        out = _ckernel.pf_weigh(tmp, Y[:, t] if patterns is None else Y[i, t], rows, H, const_lik, octave, work) if compiled else None
        if out is None:
            PE = (Y[:, t:t + 1] if patterns is None else Y[i, t:t + 1]) - tmp[rows, :]
        if octave and out is not None:
            sw, weights = _ckernel.pf_weights(weights, *out)
            lik[t] = (math.log(sw) if sw > 0 else float(np.log(sw))) + out[1]
        elif octave:
            lnw = -0.5 * (const_lik + np.cumsum(PE * _rl.mldivide(H, PE), axis=0)[-1])
            dfac = np.max(lnw)
            wtilde = weights * _rl.exp(lnw - dfac)
            sw = float(np.cumsum(wtilde)[-1])
            lik[t] = (math.log(sw) if sw > 0 else float(np.log(sw))) + dfac      # log(0) = -Inf as Octave's
            weights = wtilde / sw
        else:
            if out is not None:
                lnw, dfac = out
            else:
                lnw = -0.5 * (const_lik + np.sum(PE * _solve(H, PE), axis=0))
                dfac = np.max(lnw)
            wtilde = weights * np.exp(lnw - dfac)
            sw = np.sum(wtilde)
            lik[t] = np.log(sw) + dfac
            weights = wtilde / sw
        if opts.must_resample(weights, T):
            if compiled and opts.resampling_method == "kitagawa":
                u = rng.rand(1, 1)
                indx = _ckernel.kitagawa(weights, u[0, 0])
                if indx is None:                 # (gives the error)
                    indx = traditional_resampling(None, weights, u)
                StateVectors = _ckernel.pf_gather(tmp, mf0, indx)
                if pruning:
                    StateVectors_ = _ckernel.pf_gather(tmp_, mf0_, indx)
            elif pruning:
                temp = resample(np.hstack([tmp[mf0, :].T, tmp_[mf0_, :].T]), weights, opts, rng)
                StateVectors, StateVectors_ = temp[:, :n].T, temp[:, n:].T
            else:
                StateVectors = resample(tmp[mf0, :].T, weights, opts, rng).T
            weights = uniform
        elif opts.resampling == "none" or opts.move_without_resampling or (opts.resampling == "generic" and
                                           not dynare_bug("particle-sis-generic-no-resampling", opts.replicate_bugs)):
            # sequential_importance_particle_filter.m moves the particles only when ``resampling.status.none``: with ``generic`` and no
            # resampling in the period the state vectors stay those of the previous period
            StateVectors = tmp[mf0, :]
            if pruning:
                StateVectors_ = tmp_[mf0_, :]
    if octave:
        return -float(np.cumsum(lik[start - 1:])[-1]) if T >= start else -0.0, lik
    return -np.sum(lik[start - 1:]), lik


def _octave_det(H):
    """Octave's det of a (small) matrix (pydyn.octave_la)."""
    from . import octave_la as _ola
    H = np.atleast_2d(np.asarray(H, float))
    if H.shape == (1, 1):
        return float(H[0, 0])
    return float(_ola.det(H))


def _solve(H, B):
    if H.shape == (1, 1):
        return B / H[0, 0]
    return np.linalg.solve(H, B)


def auxiliary_particle_filter(rf: ReducedForm, Y, start, opts: ParticleOptions, rng):
    """``auxiliary_particle_filter.m`` (``filter_algorithm = apf``)."""
    start = 1 if start is None else int(start)
    _refuse_missing(Y, opts.replicate_bugs)
    if opts.resampling_method == "smooth":
        raise NonlinearFilterError("auxiliary_particle_filter: resampling_method=smooth is not supported.")
    if dynare_bug("particle-apf-student-weights", opts.replicate_bugs):
        return _dynare_auxiliary_particle_filter(rf, Y, start, opts, rng)
    if opts.pruning and rf.order == 3:
        dynare_bug("particle-auxiliary-pruning", False)              # Dynare 7.2 stops there
    from . import nonlinear_filters_corrected as nlc
    return nlc.auxiliary_particle_filter(rf, Y, start, opts, rng)


def _dynare_auxiliary_particle_filter(rf, Y, start, opts, rng):
    """Dynare 7.2's ``auxiliary_particle_filter.m``."""
    T = Y.shape[1]
    mf0, mf1 = rf.mf0, rf.mf1
    n, p, q = len(mf0), len(mf1), rf.Q.shape[0]
    N = int(opts.number_of_particles)
    S0 = _lower_chol(rf.StateVectorVariance, "the initial state variance")
    Qc = _lower_chol(rf.Q, "Q")
    lik = np.full(T, np.nan)
    H = _H_or_zero(rf)
    if _rcond(H) < 1e-12:
        return np.nan, lik
    with np.errstate(divide="ignore"):
        const_lik = np.log(2 * np.pi) * p + np.log(np.linalg.det(H))
    weights = np.ones(N) / N
    pruning = bool(opts.pruning)
    if pruning and rf.order == 3 and dynare_bug("particle-auxiliary-pruning", True):
        # auxiliary_particle_filter.m: mf0_(mask2) = mf0_(mask2)+size(ghx,1), with no variable ghx in the function
        raise NonlinearFilterError("'ghx' undefined (Dynare 7.2's auxiliary_particle_filter.m at order 3 with pruning)")
    StateVectors, StateVectors_ = initial_particles(rf, S0, N, rng, pruning, True)
    mf0_ = rf.pruned_state_rows()
    ddl = 3.0
    cst = np.exp(gammaln((ddl + 1) / 2) - gammaln(ddl / 2))
    for t in range(T):
        tmp, _ = iterate_law_of_motion(StateVectors, np.zeros((q, N)), rf, pruning, StateVectors_)
        PE = Y[:, t:t + 1] - tmp[mf1, :]
        z = np.sum(PE * _solve(H, PE), axis=0)
        # auxiliary_particle_filter.m: z is already a squared Mahalanobis distance but the Student-t density squares it again
        zt = z ** 2
        tau_tilde = weights * (cst / (np.sqrt(ddl * np.pi) * (1 + zt / ddl) ** ((ddl + 1) / 2)) + 1e-99)
        tau_tilde = tau_tilde / np.sum(tau_tilde)
        indx = resample(None, tau_tilde, opts, rng)
        weights_stage_1 = weights[indx] / tau_tilde[indx]
        eps = Qc @ rng.randn(q, N)
        tmp, tmp_ = iterate_law_of_motion(StateVectors[:, indx], eps, rf, pruning,
                                          StateVectors_[:, indx] if pruning else None)
        if pruning:
            StateVectors_ = tmp_[mf0_, :]
        StateVectors = tmp[mf0, :]
        PE = Y[:, t:t + 1] - tmp[mf1, :]
        with np.errstate(over="ignore"):
            weights_stage_2 = weights_stage_1 * (np.exp(-0.5 * (const_lik + np.sum(PE * _solve(H, PE), axis=0))) + 1e-99)
        lik[t] = np.log(np.mean(weights_stage_2))
        weights = weights_stage_2 / np.sum(weights_stage_2)
        if opts.must_resample(weights, T):
            if pruning:
                temp = resample(np.hstack([StateVectors.T, StateVectors_.T]), weights, opts, rng)
                StateVectors, StateVectors_ = temp[:, :n].T, temp[:, n:].T
            else:
                StateVectors = resample(StateVectors.T, weights, opts, rng).T
            weights = np.ones(N) / N
    return -np.sum(lik[start - 1:]), lik


def _batched_lower_chol(A):
    """Lower Cholesky factors of a stack of matrices, from their lower triangles; None if one fails."""
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return None


def _batched_probability2_zero_mean(S, E):
    """probability2(0, S_i, E_i) for stacks S (N x p x p, lower triangular) and E (N x p)."""
    p = E.shape[1]
    from . import _ckernel
    foo = _ckernel.trtrs_stack(S, E) if S.ndim == 3 else None
    if foo is None:
        foo = linalg.solve_triangular(S, E[:, :, None], lower=True, check_finite=False)[:, :, 0] \
            if S.ndim == 2 else np.stack([linalg.solve_triangular(S[i], E[i], lower=True, check_finite=False)
                                          for i in range(S.shape[0])])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return np.exp(-0.5 * np.sum(foo * foo, axis=1)) / np.abs((2 * np.pi) ** (p / 2) *
                                                                  np.prod(np.diagonal(S, axis1=-2, axis2=-1), axis=-1)) + 1e-99


def _batched_lower_solve(S, B):
    """Solve S_i x_i = b_i for lower triangular S_i (stack) and vectors/matrices B_i."""
    out = np.empty_like(B)
    for i in range(S.shape[0]):
        out[i] = linalg.solve_triangular(S[i], B[i], lower=True, check_finite=False)
    return out


def conditional_particle_filter(rf: ReducedForm, Y, start, opts: ParticleOptions, rng, model_pruning=False):
    """``conditional_particle_filter.m`` (``filter_algorithm = cpf``)."""
    if opts.pruning:
        raise NonlinearFilterError("conditional_particle_filter: pruning is not yet implemented.")
    if model_pruning:
        raise NonlinearFilterError("iterate_law_of_motion: with pruning, the components of the augmented pruned "
                                   "state space are an required input (Dynare's cpf passes options_.pruning "
                                   "without the pruned states)")
    start = 1 if start is None else int(start)
    _refuse_missing(Y, opts.replicate_bugs)
    if opts.cpf_weights == "murrayjonesparslow":
        dynare_bug("cpf-murrayjonesparslow-timing", opts.replicate_bugs)
    if dynare_bug("cpf-proposal-state-space", opts.replicate_bugs):
        return _dynare_conditional_particle_filter(rf, Y, start, opts, rng)
    from . import nonlinear_filters_corrected as nlc
    return nlc.conditional_particle_filter(rf, Y, start, opts, rng)


def _dynare_conditional_particle_filter(rf, Y, start, opts, rng):
    """Dynare 7.2's ``conditional_particle_filter.m``, vectorised over particles; the random numbers are drawn in Dynare's order
    (particle by particle)."""
    T = Y.shape[1]
    N = int(opts.number_of_particles)
    mf0, mf1 = rf.mf0, rf.mf1
    ns, p, q = len(mf0), len(mf1), rf.Q.shape[0]
    H = _H_or_zero(rf)
    Hc = _lower_chol(H, "H")
    S0 = _lower_chol(rf.StateVectorVariance, "the initial state variance")
    Qc = _lower_chol(rf.Q, "Q")
    prop = opts.proposal_approximation
    if prop == "montecarlo":
        if N % 10:
            raise NonlinearFilterError("cpf with proposal_approximation=montecarlo needs number_of_particles "
                                       "divisible by 10 (randn(number_of_particles/10, ...) in Dynare)")
        npts = N // 10
        weights = 1.0 / npts
        weights_c = weights
    elif prop == "cubature":
        nodes, weights = spherical_radial_sigma_points(q)
        weights_c = weights
        npts = nodes.shape[0]
    elif prop == "unscented":
        nodes, weights, weights_c = unscented_sigma_points(q, opts.unscented_alpha, opts.unscented_beta,
                                                           opts.unscented_kappa)
        npts = nodes.shape[0]
    else:
        raise NonlinearFilterError("Estimation: This approximation for the proposal is not implemented or unknown!")
    mjp = opts.cpf_weights == "murrayjonesparslow"
    if mjp and prop != "unscented":
        raise NotImplementedError("cpf_weights=murrayjonesparslow with proposal_approximation=cubature or "
                                  "montecarlo: Dynare 7.2 uses an (points x points) matrix as the predicted state "
                                  "variance there (dState*dState' with dState points x states); not reproduced")
    if prop in ("cubature", "montecarlo") and npts < ns:
        raise NonlinearFilterError("conditional_particle_filter: index out of bound: fewer nodes than state variables, so that the "
                                   "triangular factor has too few rows (Dynare stops with this error)")
    lik = np.full(T, np.nan)
    StateParticles = S0 @ rng.randn(S0.shape[1], N) + rf.StateVectorMean[:, None]
    SampleWeights = np.ones(N) / N
    sigma_branch = prop in ("cubature", "montecarlo")
    for t in range(T):
        y = Y[:, t]
        if prop == "montecarlo":
            draws = rng.randn(npts * q + ns, N)           # per particle: nodes, then the proposal draw
            nodes_i = draws[:npts * q, :].T.reshape(N, q, npts).transpose(0, 2, 1)   # (N, npts, q), column-major
            eps = np.einsum("ab,ikb->iak", Qc, nodes_i)    # (N, q, npts)
            prop_draw = draws[npts * q:, :]
        else:
            eps = np.broadcast_to((Qc @ nodes.T)[None], (N, q, npts))
            prop_draw = None
        X = np.repeat(StateParticles, npts, axis=1)       # particle-major columns
        E = eps.transpose(1, 0, 2).reshape(q, N * npts)
        tmp, _ = iterate_law_of_motion(X, E, rf)
        tS = tmp[mf0, :].reshape(ns, N, npts).transpose(1, 0, 2)    # (N, ns, npts)
        tO = tmp[mf1, :].reshape(p, N, npts).transpose(1, 0, 2)     # (N, p, npts)
        if np.ndim(weights) == 0:
            PSM = np.sum(tS * weights, axis=2)
            POM = np.sum(tO * weights, axis=2)
        else:
            PSM = tS @ weights
            POM = tO @ weights
        Err = y[None, :] - POM                                       # (N, p)
        if sigma_branch:
            sw = np.sqrt(weights)
            dState = (tS - PSM[:, :, None]).transpose(0, 2, 1) * sw    # (N, npts, ns)
            dObs = (tO - POM[:, :, None]).transpose(0, 2, 1) * sw      # (N, npts, p)
            top = np.concatenate([dObs, dState], axis=2)
            bottom = np.broadcast_to(np.hstack([Hc, np.zeros((p, ns))])[None], (N, p, p + ns))
            big = np.concatenate([top, bottom], axis=1)
            R = np.linalg.qr(big, mode="r")
            d = np.diagonal(R, axis1=1, axis2=2)
            R = R * np.where(d < 0, -1.0, 1.0)[:, :, None]
            mat = R.transpose(0, 2, 1)
            POVSR = mat[:, :p, :p]
            COSSR = mat[:, p:p + ns, :p]
            SVVSR = mat[:, p:p + ns, p:p + ns]
            # StateVectorMean = PSM + (COSSR / POVSR) * Err
            gain = np.linalg.solve(POVSR.transpose(0, 2, 1), COSSR.transpose(0, 2, 1)).transpose(0, 2, 1)
            SVM = PSM + np.einsum("ijk,ik->ij", gain, Err)
            W = SampleWeights * _batched_probability2_zero_mean(POVSR, Err)
        else:
            wc = np.asarray(weights_c)
            dState = tS - PSM[:, :, None]
            dObs = tO - POM[:, :, None]
            PSV = np.einsum("iak,k,ibk->iab", dState, wc, dState)
            POV = np.einsum("iak,k,ibk->iab", dObs, wc, dObs) + H[None]
            PSOC = np.einsum("iak,k,ibk->iab", dState, wc, dObs)
            K = np.linalg.solve(POV.transpose(0, 2, 1), PSOC.transpose(0, 2, 1)).transpose(0, 2, 1)
            SVM = PSM + np.einsum("ijk,ik->ij", K, Err)
            SVV = PSV - K @ POV @ K.transpose(0, 2, 1)
            SVV = 0.5 * (SVV + SVV.transpose(0, 2, 1))
            SVVSR = _batched_lower_chol(SVV)
            if SVVSR is None:
                lik[t] = -np.inf
                return -np.inf, lik
            if not mjp:
                POVc = _batched_lower_chol(_upper_to_sym(POV))      # chol(POV)' reads the upper triangle
                if POVc is None:
                    raise NonlinearFilterError("chol: the predicted observation variance is not positive definite")
                W = SampleWeights * _batched_probability2_zero_mean(POVc, Err)
        if prop_draw is None:
            prop_draw = rng.randn(ns, N)
        Prop = np.einsum("iab,bi->ai", SVVSR, prop_draw) + SVM.T     # (ns, N)
        if mjp:
            PSVs = 0.5 * (PSV + PSV.transpose(0, 2, 1))
            PSVc = _batched_lower_chol(PSVs)
            if PSVc is None:
                lik[t] = -np.inf
                return -np.inf, lik
            Prior = _batched_probability2_zero_mean(PSVc, Prop.T - PSM)
            Post = _batched_probability2_zero_mean(SVVSR, Prop.T - SVM)
            Like = probability2(y, Hc, measurement_equations(Prop, rf))
            W = SampleWeights * Like * (Prior / Post)
        StateParticles = Prop
        SampleWeights = W
        s = np.sum(SampleWeights)
        lik[t] = np.log(s)
        SampleWeights = SampleWeights / s
        if opts.must_resample(SampleWeights, T):
            StateParticles = resample(StateParticles.T, SampleWeights, opts, rng).T
            SampleWeights = np.ones(N) / N
    return -np.sum(lik[start - 1:]), lik


def _upper_to_sym(A):
    """Symmetric matrices made of the upper triangles of a stack (what MATLAB's chol(A) reads)."""
    return np.triu(A) + np.triu(A, 1).transpose(0, 2, 1)


# ====================================================================== Gaussian filters
def _proposal_nodes(opts: ParticleOptions, dim, rng, N):
    prop = opts.proposal_approximation
    if prop == "montecarlo":
        nodes = rng.randn(N, dim)
        return nodes, 1.0 / N, 1.0 / N
    if prop == "cubature":
        nodes, w = spherical_radial_sigma_points(dim)
        return nodes, w, w
    if prop == "unscented":
        return unscented_sigma_points(dim, opts.unscented_alpha, opts.unscented_beta, opts.unscented_kappa)
    raise NonlinearFilterError("This approximation for the proposal is not implemented or unknown!")


def _weighted_mean(X, w):
    return X @ w if np.ndim(w) else np.sum(X * w, axis=1)


def _sigma_propagate(rf, mean, S, Qc, nodes):
    n, q = len(rf.mf0), rf.Q.shape[0]
    if S.shape != (n, n) or Qc.shape != (q, q):
        raise NonlinearFilterError(f"vertical dimensions mismatch ({S.shape[0]}x{S.shape[1]} vs "
                                   f"{q}x{n}): the state (or shock) covariance matrix has reduced rank "
                                   "(Dynare stops with this error)")
    xbar = np.concatenate([mean, np.zeros(q)])
    sqr_Px = linalg.block_diag(S, Qc)
    sp = xbar[:, None] + sqr_Px @ nodes.T
    tmp, _ = iterate_law_of_motion(sp[:n, :], sp[n:, :], rf)
    return tmp


def gaussian_filter_bank(rf, obs, mean, S, Qc, Hc, H, opts, rng):
    """One step of ``gaussian_filter_bank.m``: predicted state mean and variance square root, updated
    state mean and variance square root."""
    mf0, mf1 = rf.mf0, rf.mf1
    n, p, q = len(mf0), len(mf1), rf.Q.shape[0]
    nodes, w, wc = _proposal_nodes(opts, n + q, rng, int(opts.number_of_particles))
    tmp = _sigma_propagate(rf, mean, S, Qc, nodes)
    PSM = _weighted_mean(tmp[mf0, :], w)
    POM = _weighted_mean(tmp[mf1, :], w)
    if opts.proposal_approximation in ("cubature", "montecarlo"):
        dState = (tmp[mf0, :] - PSM[:, None]).T * np.sqrt(w)
        dObs = (tmp[mf1, :] - POM[:, None]).T * np.sqrt(w)
        PSVSR = _lower_chol(dState.T @ dState, "the predicted state variance")
        if Hc.shape != (p, p):
            raise NonlinearFilterError("dimensions mismatch: H has reduced rank")
        big = np.vstack([np.hstack([dObs, dState]), np.hstack([Hc, np.zeros((p, n))])])
        mat = qr2_r(big).T
        POVSR = mat[:p, :p]
        COSSR = mat[p:p + n, :p]
        SVVSR = mat[p:p + n, p:p + n]
        PE = obs - POM
        SVM = PSM + np.linalg.solve(POVSR.T, COSSR.T).T @ PE
    else:
        dState = tmp[mf0, :] - PSM[:, None]
        dObs = tmp[mf1, :] - POM[:, None]
        PSV = (dState * wc) @ dState.T
        POV = (dObs * wc) @ dObs.T + H
        PSOC = (dState * wc) @ dObs.T
        PSVSR = _lower_chol(PSV, "the predicted state variance")
        PE = obs - POM
        K = np.linalg.solve(POV.T, PSOC.T).T
        SVM = PSM + K @ PE
        SVV = PSV - K @ POV @ K.T
        SVV = 0.5 * (SVV + SVV.T)
        SVVSR = reduced_rank_cholesky(SVV).T
    return PSM, PSVSR, SVM, SVVSR


def gaussian_filter(rf: ReducedForm, Y, start, opts: ParticleOptions, rng):
    """``gaussian_filter.m`` (``filter_algorithm = gf``): Gaussian proposal from a sigma-point (or Monte
    Carlo) Kalman step, density and moments by importance sampling at sigma points or draws."""
    if opts.pruning:
        raise NonlinearFilterError("gaussian_filter: pruning is not yet implemented.")
    start = 1 if start is None else int(start)
    _refuse_missing(Y, opts.replicate_bugs)
    _one_dimension(rf, opts)
    dynare_bug("gf-weight-floor", opts.replicate_bugs)
    if dynare_bug("gf-measurement-timing", opts.replicate_bugs):
        return _dynare_gaussian_filter(rf, Y, start, opts, rng)
    from . import nonlinear_filters_corrected as nlc
    return nlc.gaussian_filter(rf, Y, start, opts, rng)


def _dynare_gaussian_filter(rf, Y, start, opts, rng):
    """Dynare 7.2's ``gaussian_filter.m``."""
    T = Y.shape[1]
    mf0 = rf.mf0
    n = len(mf0)
    N = int(opts.number_of_particles)
    da = opts.distribution_approximation
    if da == "cubature":
        nodes2, weights2 = spherical_radial_sigma_points(n)
    elif da == "unscented":
        nodes2, weights2, _ = unscented_sigma_points(n, opts.unscented_alpha, opts.unscented_beta, opts.unscented_kappa)
    elif da != "montecarlo":
        raise NonlinearFilterError("This approximation for the distribution is unknown!")
    if rf.H is None or np.size(rf.H) == 0:
        H, Hc = np.zeros((1, 1)), np.zeros((1, 1))
    else:
        H = np.atleast_2d(np.asarray(rf.H, float))
        if np.any(H != np.diag(np.diag(H))):
            raise NotImplementedError("gaussian_filter with correlated measurement errors: Dynare takes sqrt(H) "
                                      "element by element (complex numbers); not reproduced")
        Hc = reduced_rank_cholesky(H).T
    mean = np.asarray(rf.StateVectorMean, float).copy()
    S = reduced_rank_cholesky(rf.StateVectorVariance).T
    Qc = reduced_rank_cholesky(rf.Q).T
    lik = np.full(T, np.nan)
    sqrtH = np.sqrt(H)
    for t in range(T):
        obs = Y[:, t]
        PSM, PSVSR, mean, S = gaussian_filter_bank(rf, obs, mean, S, Qc, Hc, H, opts, rng)
        if S.shape != (n, n) or not np.all(np.isfinite(S)):
            raise NonlinearFilterError("gaussian_filter: the updated state variance has reduced rank or is not "
                                       "positive semi-definite (Dynare stops with a dimension error)")
        if da == "montecarlo":
            SP = S @ rng.randn(S.shape[1], N) + mean[:, None]
        else:
            SP = mean[:, None] + S @ nodes2.T
        proposal = probability2(mean, S, SP, dynare=True)
        prior = probability2(PSM, PSVSR, SP, dynare=True)
        like = probability2(obs, sqrtH, measurement_equations(SP, rf), dynare=True)
        IW = like * prior / proposal
        SW = IW / N if da == "montecarlo" else weights2 * IW
        if da == "montecarlo" and n == 1 and len(obs) == 1:         # all three densities are one number, and so is the vector of weights
            raise NonlinearFilterError("gaussian_filter.m with distribution_approximation=montecarlo, one state and one observed variable: "
                                       "the weights are one number instead of a vector, and Dynare 7.2 cannot go on "
                                       "(probability2-one-variable; pydyn's default mode runs)")
        # gaussian_filter.m line 118 adds 1e-6 to every weight, which enters the likelihood (log of the sum) and dominates it
        # where the predictive density is small (Dynare bug gf-weight-floor, found by JDyn's review, 8 Dec)
        SW = SW + 1e-6
        s = np.sum(SW)
        lik[t] = np.log(s)
        SW = SW / s
        if da == "montecarlo" and opts.must_resample(SW, T):
            SP = resample(SP.T, SW, opts, rng).T
            SW = np.ones(N) / N
        mean = SP @ SW
        temp = SP - mean[:, None]
        S = reduced_rank_cholesky((temp * SW) @ temp.T).T
        if not np.all(np.isfinite(S)):
            raise NonlinearFilterError("reduced_rank_cholesky:: Input matrix is not semidefinite positive!")
    return -np.sum(lik[start - 1:]), lik


def nonlinear_kalman_filter(rf: ReducedForm, Y, start, opts: ParticleOptions, rng):
    """``nonlinear_kalman_filter.m`` (``filter_algorithm = nlkf``): sigma-point (or Monte Carlo) Kalman
    filter; the density of period t is the Gaussian predictive density of the update."""
    if opts.pruning:
        raise NonlinearFilterError("nonlinear_kalman_filter: pruning is not yet implemented.")
    start = 1 if start is None else int(start)
    _refuse_missing(Y, opts.replicate_bugs)
    _one_dimension(rf, opts, states=False)
    if dynare_bug("nlkf-predictive-density", opts.replicate_bugs):
        return _dynare_nonlinear_kalman_filter(rf, Y, start, opts, rng)
    from . import nonlinear_filters_corrected as nlc
    return nlc.nonlinear_kalman_filter(rf, Y, start, opts, rng)


def _dynare_nonlinear_kalman_filter(rf, Y, start, opts, rng):
    """Dynare 7.2's ``nonlinear_kalman_filter.m``: the density of period t is the sigma-point mixture of N(y_t; y_i, H)."""
    mf0, mf1 = rf.mf0, rf.mf1
    T = Y.shape[1]
    n, p, q = len(mf0), len(mf1), rf.Q.shape[0]
    nodes, w, wc = _proposal_nodes(opts, n + q, rng, int(opts.number_of_particles))
    H = _H_or_zero(rf)
    Hc = _lower_chol(H, "H")
    Qc = _lower_chol(rf.Q, "Q")
    mean = np.asarray(rf.StateVectorMean, float).copy()
    S = _lower_chol(rf.StateVectorVariance, "the initial state variance")
    lik = np.full(T, np.nan)
    for t in range(T):
        tmp = _sigma_propagate(rf, mean, S, Qc, nodes)
        PSM = _weighted_mean(tmp[mf0, :], w)
        POM = _weighted_mean(tmp[mf1, :], w)
        if opts.proposal_approximation in ("cubature", "montecarlo"):
            dState = (tmp[mf0, :] - PSM[:, None]).T * np.sqrt(w)
            dObs = (tmp[mf1, :] - POM[:, None]).T * np.sqrt(w)
            big = np.vstack([np.hstack([dObs, dState]), np.hstack([Hc, np.zeros((p, n))])])
            mat = qr2_r(big).T
            POVSR = mat[:p, :p]
            COSSR = mat[p:p + n, :p]
            S = mat[p:p + n, p:p + n]
            mean = PSM + np.linalg.solve(POVSR.T, COSSR.T).T @ (Y[:, t] - POM)
        else:
            dState = tmp[mf0, :] - PSM[:, None]
            dObs = tmp[mf1, :] - POM[:, None]
            PSV = (dState * wc) @ dState.T
            POV = (dObs * wc) @ dObs.T + H
            PSOC = (dState * wc) @ dObs.T
            K = np.linalg.solve(POV.T, PSOC.T).T
            mean = PSM + K @ (Y[:, t] - POM)
            SVV = PSV - K @ POV @ K.T
            try:
                S = _chol_lower_from_lower(SVV)
                _chol_lower_from_lower(POV)
            except np.linalg.LinAlgError:
                lik[t] = -np.inf
                return -np.inf, lik
        dens = probability2(Y[:, t], Hc, tmp[mf1, :], dynare=True)
        # (Monte Carlo draws: Dynare's weight is the number 1/N, and one density times one weight is not added up over the draws)
        s = dens[0] * np.ravel(w)[0] if p == 1 and opts.proposal_approximation == "montecarlo" else np.sum(dens * w)
        if s < 0:                     # log of a negative number: Dynare's LIK is complex (info 46)
            return complex(np.nan, np.pi), lik
        with np.errstate(divide="ignore"):
            lik[t] = np.log(s)
    return -np.sum(lik[start - 1:]), lik


# ====================================================================== Gaussian mixture filter
def _gm_likelihood(mu, sqrtP, X):
    """The component densities of ``probability.m`` (``likelihood``, with its 1e-99): ``M x N``."""
    dim, nov = X.shape
    M = mu.shape[1]
    lik = np.zeros((M, nov))
    normfact = (2 * np.pi) ** (dim / 2)
    from . import _ckernel
    quad = _ckernel.gm_quad(mu, sqrtP, X)                  # foo and the sums of its squares, compiled
    if quad is not None:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scale = np.abs(normfact * np.prod(np.diagonal(sqrtP), axis=1))
            return np.exp(-0.5 * quad) / scale[:, None] + 1e-99
    for k in range(M):
        S = sqrtP[:, :, k]
        foo = _mldivide(S, X - mu[:, [k]])
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            lik[k, :] = np.exp(-0.5 * np.sum(foo * foo, axis=0)) / np.abs(normfact * np.prod(np.diag(S)))
    return lik + 1e-99


def _gm_density(mu, sqrtP, weights, X):
    """The mixture density ``C`` of ``probability.m``: ``weights * likelihood + 1e-99`` (length N)."""
    return np.asarray(weights, float).reshape(1, -1) @ _gm_likelihood(mu, sqrtP, X) + 1e-99


def gaussian_mixture_densities(obs, MuPrior, SqrtPPrior, WPrior, MuPost, SqrtPPost, WPost, particles, H, rf):
    """``gaussian_mixture_densities.m``: the incremental weights (prior x likelihood / proposal) of the particles."""
    prior = _gm_density(MuPrior, SqrtPPrior, WPrior, particles).ravel()
    proposal = _gm_density(MuPost, SqrtPPost, WPost, particles).ravel()
    yt = measurement_equations(particles, rf)
    likelihood = probability2(obs, np.sqrt(H), yt, dynare=True)
    return likelihood * prior / proposal


def gaussian_mixture_filter_bank(rf, obs, mu, sqrtP, weight, ss_mu, ss_sqrtP, ss_weight, os_weight, H, Hc, normfactO, opts):
    """``gaussian_mixture_filter_bank.m`` (sigma-point proposals only: cubature or unscented)."""
    mf0, mf1 = rf.mf0, rf.mf1
    n, p, q = len(mf0), len(mf1), rf.Q.shape[0]
    pa = opts.proposal_approximation
    if pa == "cubature":
        nodes3, w3 = spherical_radial_sigma_points(n + q)
        wc3 = w3
    elif pa == "unscented":
        nodes3, w3, wc3 = unscented_sigma_points(n + q, opts.unscented_alpha, opts.unscented_beta, opts.unscented_kappa)
    elif pa == "montecarlo":
        raise NonlinearFilterError("The montecarlo approximation for the proposal is not implemented.")
    else:
        raise NonlinearFilterError("This approximation for the proposal is unknown.")
    eps = ss_sqrtP @ nodes3[:, n:n + q].T + ss_mu.reshape(-1, 1)
    sv = sqrtP @ nodes3[:, :n].T + mu.reshape(-1, 1)
    tmp, _ = iterate_law_of_motion(sv, eps, rf)
    if pa == "cubature":
        PSM = np.sum(tmp[mf0, :] * w3, axis=1)
        POM = np.sum(tmp[mf1, :] * w3, axis=1)
        dState = (tmp[mf0, :] - PSM[:, None]).T * np.sqrt(w3)
        dObs = (tmp[mf1, :] - POM[:, None]).T * np.sqrt(w3)
        PSV = dState.T @ dState
        big = np.vstack([np.hstack([dObs, dState]), np.hstack([Hc, np.zeros((p, n))])])
        mat = qr2_r(big).T
        POVSR = mat[:p, :p]
        COSSR = mat[p:p + n, :p]
        SVVSR = mat[p:p + n, p:p + n]
        iPOVSR = np.linalg.inv(POVSR)
        iPOV = iPOVSR.T @ iPOVSR
        sqrdet = 1.0 / np.sqrt(_octave_det(iPOV))
        PE = obs - POM
        SVM = PSM + COSSR @ iPOVSR @ PE
    else:
        PSM = tmp[mf0, :] @ w3
        POM = tmp[mf1, :] @ w3
        dState = tmp[mf0, :] - PSM[:, None]
        dObs = tmp[mf1, :] - POM[:, None]
        PSV = (dState * wc3) @ dState.T
        POV = (dObs * wc3) @ dObs.T + H
        PSOC = (dState * wc3) @ dObs.T
        sqrdet = np.sqrt(_octave_det(POV))
        iPOV = np.linalg.inv(POV)
        PE = obs - POM
        K = PSOC @ iPOV
        SVM = PSM + K @ PE
        SVV = PSV - K @ POV @ K.T
        SVV = 0.5 * (SVV + SVV.T)
        SVVSR = reduced_rank_cholesky(SVV).T
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        dlik = np.exp(-0.5 * PE @ iPOV @ PE) / np.abs(normfactO * sqrdet) + 1e-99
    WPrior = weight * ss_weight
    return PSM, reduced_rank_cholesky(PSV).T, WPrior, SVM, SVVSR, WPrior * os_weight * dlik


def gaussian_mixture_filter(rf: ReducedForm, Y, start, opts: ParticleOptions, rng):
    """``gaussian_mixture_filter.m`` (``filter_algorithm = gmf``)."""
    if opts.pruning:
        raise NonlinearFilterError("gaussian_mixture_filter: pruning is not yet implemented.")
    start = 1 if start is None else int(start)
    _refuse_missing(Y, opts.replicate_bugs)
    if opts.mixture_structural_shocks:
        dynare_bug("gmf-shock-mixture-variance", opts.replicate_bugs)
    dynare_bug("gmf-component-covariances", opts.replicate_bugs)
    if dynare_bug("gmf-measurement-timing", opts.replicate_bugs):
        return _dynare_gaussian_mixture_filter(rf, Y, start, opts, rng)
    if int(opts.mixture_structural_shocks) > 1:
        raise NonlinearFilterError("gaussian_mixture_filter: mixtures for the structural shocks are not implemented (Dynare 7.2's do "
                                   "not have the covariance matrix of the shocks: gmf-shock-mixture-variance in docs/DYNARE_BUGS.md)")
    _one_dimension(rf, opts, states=False)
    from . import nonlinear_filters_corrected as nlc
    return nlc.gaussian_mixture_filter(rf, Y, start, opts, rng)


def _dynare_gaussian_mixture_filter(rf, Y, start, opts, rng):
    """Dynare 7.2's ``gaussian_mixture_filter.m`` with the sigma-point (cubature, unscented) approximation of the distribution; the
    Monte Carlo one (importance sampling and EM fit of the mixture; an error in Dynare 7.2) is not ported."""
    da = opts.distribution_approximation
    if da == "montecarlo":
        raise NotImplementedError("gaussian_mixture_filter with distribution_approximation=montecarlo (importance sampling "
                                  "and the EM fit of the mixture) is not implemented")
    _one_dimension(rf, opts, states=False)
    mf0, mf1 = rf.mf0, rf.mf1
    T = Y.shape[1]
    n, p, q = len(mf0), len(mf1), rf.Q.shape[0]
    G = int(opts.mixture_state_variables)
    if da == "cubature":
        nodes, weights = spherical_radial_sigma_points(n)
    elif da == "unscented":
        nodes, weights, _ = unscented_sigma_points(n, opts.unscented_alpha, opts.unscented_beta, opts.unscented_kappa)
    elif da == "montecarlo":
        raise NotImplementedError("gaussian_mixture_filter with distribution_approximation=montecarlo (importance sampling "
                                  "and the EM fit of the mixture) is not implemented")
    else:
        raise NonlinearFilterError("This approximation for the distribution is unknown.")
    Q = np.atleast_2d(rf.Q)
    if rf.H is None or np.size(rf.H) == 0:
        H, Hc = np.zeros((1, 1)), np.zeros((1, 1))
    else:
        H = np.atleast_2d(np.asarray(rf.H, float))
        if np.any(H != np.diag(np.diag(H))):
            raise NotImplementedError("gaussian_mixture_filter with correlated measurement errors: Dynare takes sqrt(H) "
                                      "element by element (complex numbers); not reproduced")
        Hc = reduced_rank_cholesky(H).T
    Qc = reduced_rank_cholesky(Q).T
    StateWeights = np.ones(G) / G
    temp = reduced_rank_cholesky(rf.StateVectorVariance).T
    StateMu = np.asarray(rf.StateVectorMean, float).reshape(-1, 1) + (np.diag(temp).reshape(-1, 1) * np.arange(-(G - 1) / 2, (G - 1) / 2 + 1)[None, :]) / 10
    StateSqrtP = np.repeat((temp / np.sqrt(G))[:, :, None], G, axis=2)
    mix = int(opts.mixture_structural_shocks)
    if not mix:
        SSMu = (Qc @ np.zeros((1, q)).T)
        SSW = np.ones(1)
        SSSqrt = Qc[:, :, None].copy()
    else:
        pa = opts.proposal_approximation
        if pa == "cubature":
            nd, w = spherical_radial_sigma_points(q)
            SSW = np.ones(nd.shape[0]) * w
        elif pa == "unscented":
            nd, SSW, _ = unscented_sigma_points(q, opts.unscented_alpha, opts.unscented_beta, opts.unscented_kappa)
        elif pa == "montecarlo":
            raise NonlinearFilterError("The montecarlo approximation for the proposal is not implemented.")
        else:
            raise NonlinearFilterError("This approximation for the proposal is unknown.")
        SSMu = Qc @ nd.T
        SSSqrt = np.stack([Qc if mix == 1 else Qc / np.sqrt(SSW[i]) for i in range(len(SSW))], axis=2)
    I = len(SSW)
    Gp = G * I
    Gs = Gp
    SampleWeights = np.ones(Gs) / Gs
    WPrior = np.zeros(Gp)
    MuPrior = np.zeros((n, Gp))
    SqrtPPrior = np.zeros((n, n, Gp))
    WPost = np.zeros(Gs)
    MuPost = np.zeros((n, Gs))
    SqrtPPost = np.zeros((n, n, Gs))
    const_lik = (2 * np.pi) ** (0.5 * p)
    lik = np.full(T, np.nan)
    for t in range(T):
        for i in range(I):
            for g in range(G):
                gp = g + i * G
                (MuPrior[:, gp], SqrtPPrior[:, :, gp], WPrior[gp], MuPost[:, gp], SqrtPPost[:, :, gp], WPost[gp]) = \
                    gaussian_mixture_filter_bank(rf, Y[:, t], StateMu[:, g], StateSqrtP[:, :, g], StateWeights[g],
                                                 SSMu[:, i], SSSqrt[:, :, i], SSW[i], 1.0, H, Hc, const_lik, opts)
        WPrior = WPrior / np.sum(WPrior)
        WPost = WPost / np.sum(WPost)
        for i in range(Gs):
            particles = MuPost[:, [i]] + SqrtPPost[:, :, i] @ nodes.T
            IW = gaussian_mixture_densities(Y[:, t], MuPrior, SqrtPPrior, WPrior, MuPost, SqrtPPost, WPost, particles, H, rf)
            SampleWeights[i] = np.sum(WPost[i] * weights * IW)
        tot = np.sum(SampleWeights)
        with np.errstate(divide="ignore", invalid="ignore"):
            lik[t] = np.log(tot)
        SampleWeights = SampleWeights / tot
        order = np.argsort(rng.rand(1, Gs).ravel(), kind="stable")[:G]
        indx = resample(None, SampleWeights, opts, rng)
        indx = indx[order]
        StateMu = MuPost[:, indx]
        StateSqrtP = SqrtPPost[:, :, indx]
        StateWeights = np.ones(G) / G
    return -np.sum(lik[start - 1:]), lik


#: Dynare's filter_algorithm names
FILTERS = {"sis": sequential_importance_particle_filter, "apf": auxiliary_particle_filter,
           "cpf": conditional_particle_filter, "gf": gaussian_filter, "nlkf": nonlinear_kalman_filter,
           "gmf": gaussian_mixture_filter}


def warn_mex_pruning(q, n):
    if q > n:
        warnings.warn("pruning with more shocks than state variables: Dynare's MEX "
                      "local_state_space_iteration_2 computes the pruned first-order part wrongly in this case "
                      "(its loops assume q <= n); pydyn uses the formula of Dynare's MATLAB version", stacklevel=3)
