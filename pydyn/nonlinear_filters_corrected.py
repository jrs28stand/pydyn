# This file is part of pydyn.
#
# The Gaussian proposal on (previous state, innovations), its importance weights, the Gaussian sum filter built on them, the
# conditional particle filter in the space of the innovations, the predictive density of the nonlinear Kalman filter, the scale of
# the auxiliary filter's first stage and the whitened smooth resampling follow the design of Stephane Adjemian's draft merge request
# "Fixes and improvements for nonlinear filters" (https://git.dynare.org/Dynare/dynare/-/merge_requests/2672, head 290f0fc0;
# matlab/nonlinear-filters/{gaussian_proposal, gaussian_importance_weights, gaussian_filter, gaussian_mixture_filter,
# conditional_particle_filter, nonlinear_kalman_filter, auxiliary_particle_filter, multivariate_smooth_resampling}.m,
# Copyright (C) 2009-2026 Dynare Team, https://www.dynare.org, GPL-3.0-or-later), written anew in Python in 2026 with other
# numerics (square-root updates) and with missing observations, which the merge request does not have.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The corrected nonlinear filters (pydyn's default; :mod:`pydyn.nonlinear_filters` dispatches to them).

In Dynare's reduced form the observed variables of period t are functions of the state of t-1 and of the innovations of t::

    s_t = g_s(s_{t-1}, e_t),   y_t = g_y(s_{t-1}, e_t) + v_t,   e_t ~ N(0, Q),   v_t ~ N(0, H)

so a proposal, and the density of y_t, live in the space of z = (z1, z2), with ``s_{t-1} = m + S z1`` and ``e_t = L z2``.

Missing observations (NaN): in each period only the observed rows of the data, of g_y and of H are used (``H[i, i]`` is factorised
for each pattern: the factor of a submatrix is not the submatrix of the factor). A period without any observation propagates the
state distribution with shocks, adds exactly 0 to the log likelihood and neither weights nor resamples. See
docs/NONLINEAR_FILTERS.md.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import linalg
from scipy.special import gammaln

from . import _ckernel

_LOG2PI = math.log(2 * math.pi)
_BLOCK = 200_000                      # most columns passed to the law of motion at once by the conditional particle filter


# ====================================================================== observed rows
class ObservedSets:
    """The observed rows of each period of ``Y`` (p x T, NaN = missing) with the matching ``H[i, i]``, its lower Cholesky factor and
    ``p_i log(2 pi) + log det H[i, i]``, computed once per pattern."""

    def __init__(self, Y, H, factor=True):
        self.Y = Y
        self.seen = ~np.isnan(Y)
        self.H, self.factor, self._cache = H, factor, {}

    def __call__(self, t):
        """``(rows, H_ii, L_ii, constant)`` of period ``t``; ``rows`` is None when nothing is observed."""
        m = self.seen[:, t]
        key = m.tobytes()
        if key not in self._cache:
            i = np.flatnonzero(m)
            if i.size == 0:
                self._cache[key] = (None, None, None, 0.0)
            else:
                Hi = self.H[np.ix_(i, i)]
                L = linalg.cholesky(Hi, lower=True) if self.factor else None
                c = i.size * _LOG2PI + (2 * float(np.sum(np.log(np.diag(L)))) if self.factor else 0.0)
                self._cache[key] = (i, Hi, L, c)
        return self._cache[key]


def _regular(H):
    from .nonlinear_filters import _rcond
    return _rcond(H) >= 1e-12


# ====================================================================== square roots
def _solve_lower(L, B, check_finite=False):
    from .nonlinear_filters import solve_triangular
    return solve_triangular(L, B, True, check_finite)


def _triangular_factor(A):
    """Upper triangular ``R`` with a non-negative diagonal and ``R'R = A'A`` (stacks allowed); as many rows as columns."""
    k, m = A.shape[-2:]
    if k < m:
        A = np.concatenate([A, np.zeros(A.shape[:-2] + (m - k, m))], axis=-2)
    out = _ckernel.qr_factor(A) if A.ndim == 2 else None      # the lines below, compiled
    if out is not None:
        return out
    R = np.linalg.qr(A, mode="r")
    d = np.diagonal(R, axis1=-2, axis2=-1)
    return R * np.where(d < 0, -1.0, 1.0)[..., :, None]


def semidefinite_root(P):
    """``S`` (n x n, lower triangular) with ``S S' = P`` for a positive semi-definite ``P``: the Cholesky factor, with a zero column
    where the pivot vanishes (its continuous extension: the sigma points keep their number and orientation). None if ``P`` is not
    finite or has a negative direction beyond rounding."""
    P = np.atleast_2d(np.asarray(P, float))
    if not np.all(np.isfinite(P)):
        return None
    try:
        return linalg.cholesky(P, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        pass
    d = np.diag(P)
    if np.any(d < 0):
        return None
    s = np.where(d > 0, np.sqrt(d), 1.0)                      # work on the correlations: the tolerances do not depend on the units
    C = P / s[:, None] / s[None, :]
    n = len(d)
    if np.linalg.eigvalsh(0.5 * (C + C.T))[0] < -1e-9 * n:
        return None
    L = np.zeros((n, n))
    for j in range(n):
        piv = C[j, j] - L[j, :j] @ L[j, :j]
        if piv > 1e-13 * n:
            L[j, j] = math.sqrt(piv)
            L[j + 1:, j] = (C[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L * s[:, None]


def _moments(X, w, wc=None):
    """Mean and lower triangular square root of the covariance of the nodes ``X`` (n x K) with weights ``w`` (``wc`` for the
    covariance); None as root if the covariance is not positive semi-definite (only possible with a negative weight)."""
    wc = w if wc is None else wc
    if wc is w:
        out = _ckernel.gs_moments(X, w)                        # the lines below, compiled
        if out is not None:
            return out
    m = X @ w
    D = X - m[:, None]
    if not np.all(np.isfinite(D)):
        return m, None
    if np.all(wc >= 0):
        return m, _triangular_factor((D * np.sqrt(wc)).T).T
    P = (D * wc) @ D.T
    return m, semidefinite_root(0.5 * (P + P.T))


def _nodes(kind, dim, opts, rng, draws, what):
    """Nodes (dim x K) of the ``dim``-variate standard normal, weights for means and for covariances."""
    from .nonlinear_filters import NonlinearFilterError, spherical_radial_sigma_points, unscented_sigma_points
    if kind == "montecarlo":
        w = np.full(draws, 1.0 / draws)
        return rng.randn(dim, draws), w, w
    if kind == "cubature":
        x, w = spherical_radial_sigma_points(dim)
        w = np.full(x.shape[0], w)
        return x.T, w, w
    if kind == "unscented":
        x, w, wc = unscented_sigma_points(dim, opts.unscented_alpha, opts.unscented_beta, opts.unscented_kappa)
        return x.T, w, wc
    raise NonlinearFilterError(f"This approximation for the {what} is not implemented or unknown!")


def _law(rf, states, shocks):
    from .nonlinear_filters import iterate_law_of_motion
    return iterate_law_of_motion(states, shocks, rf)[0]


# ====================================================================== Gaussian filter and Gaussian sum filter
def _joint_update(dO, dZ, wc, L, Hi, err):
    """The Gaussian update of a vector z from its nodes: deviations ``dO`` (p x K) of the observables and ``dZ`` (r x K) of z.
    Returns the correction of the mean, the lower triangular square root of the updated covariance and the log predictive density
    of the prediction error ``err``, or None if a covariance is not positive definite."""
    p, r = dO.shape[0], dZ.shape[0]
    out = _ckernel.joint_update(dO, dZ, wc, L, err)            # the square-root form below, compiled
    if out is not None:
        cu, Rq, uu = out
        return cu, Rq[p:, p:].T, -0.5 * (p * _LOG2PI + uu) - float(np.sum(np.log(np.diag(Rq)[:p])))
    if not (np.all(np.isfinite(dO)) and np.all(np.isfinite(err)) and np.all(np.isfinite(dZ))):
        return None
    if np.all(wc >= 0):                                        # square-root form: no cancellation with small measurement errors
        sw = np.sqrt(wc)
        top = np.hstack([(dO * sw).T, (dZ * sw).T])
        M = _triangular_factor(np.vstack([top, np.hstack([L.T, np.zeros((p, r))])])).T
        F, C, S = M[:p, :p], M[p:, :p], M[p:, p:]
        d = np.diag(F)
        if np.any(d <= 0):
            return None
    else:
        F = semidefinite_root((dO * wc) @ dO.T + Hi)
        if F is None or np.any(np.diag(F) <= 0):
            return None
        C = _solve_lower(F, (dO * wc) @ dZ.T, True).T
        V = (dZ * wc) @ dZ.T - C @ C.T
        S = semidefinite_root(0.5 * (V + V.T))
        if S is None:
            return None
        d = np.diag(F)
    u = _solve_lower(F, err, True)
    return C @ u, S, -0.5 * (p * _LOG2PI + float(u @ u)) - float(np.sum(np.log(d)))


class SigmaPointCollapseWarning(UserWarning):
    """The importance weights of gf or gmf fell on a single sigma point: the filtered covariance collapses."""


def _report_collapse(name, k):
    if k:
        from .dynare_bugs import warn_outer
        warn_outer(f"{name}: in some periods one sigma point has more than 95% of the importance weight, so the filtered covariance "
                   "collapses and the likelihood is unreliable (it can be wrong by many log points when the model is not close to "
                   "linear). Use " + ("" if name == "gaussian_mixture_filter" else "distribution_approximation=montecarlo, or ")
                   + "filter_algorithm=nlkf, sis or apf. See "
                   "docs/NONLINEAR_FILTERS.md.", SigmaPointCollapseWarning, stacklevel=3)


def _gaussian_step(rf, y, obs, mean, S, Lq, opts, rng, N, cloud=None, collapse=None):
    """One period of the Gaussian filter from N(mean, SS'): ``(log density of y, mean, root, cloud)`` of the state of t, or None.

    A Gaussian proposal for z given y_t is built with a Kalman update, and the density of y_t and the moments of s_t are computed by
    importance sampling at the nodes (or draws) of ``distribution_approximation``: with ``z = mu + R x``, the weight is
    ``p(y_t | z) phi(z) / q(z)``. In a linear model the weights are constant and equal to the exact predictive density.

    With ``distribution_approximation=montecarlo`` the draws of a period without observations are returned as ``cloud`` and moved on
    in the next one: refitting a normal distribution in every empty period loses the dependence between a persistent state and its
    quadratic effects, and with it much of the variance (docs/NONLINEAR_FILTERS.md)."""
    i, Hi, L, const = obs
    n = len(rf.mf0)
    r = n + Lq.shape[0]
    mu, R, lw, X = np.zeros(r), None, None, None
    from . import reflapack
    compiled = i is not None and not reflapack.exact()
    if i is not None:
        x, w, wc = _nodes(opts.proposal_approximation, r, opts, rng, N, "proposal")
        step = _ckernel.gaussian_step(rf, Lq, x.shape[1]) if compiled else None
        out = None if step is None else step.propose(mean, S, x, w, wc, y[i], rf.mf1[i], L)
        if out is not None:                                    # the lines below, compiled
            mu, Rq = out
            R = Rq[len(i):, len(i):].T
        else:
            O = _law(rf, mean[:, None] + S @ x[:n], Lq @ x[n:])[rf.mf1[i], :]
            zm, om = x @ w, O @ w                              # the moments of z are those of the nodes (Monte Carlo draws)
            up = _joint_update(O - om[:, None], x - zm[:, None], wc, L, Hi, y[i] - om)
            if up is None or np.any(np.diag(up[1]) <= 0):
                return None
            mu, R = zm + up[0], up[1]
            compiled = False
    x, w, _ = _nodes(opts.distribution_approximation, r, opts, rng, N, "distribution")
    ld = None if R is None else float(np.sum(np.log(np.diag(R))))
    if compiled:
        step = _ckernel.gaussian_step(rf, Lq, x.shape[1])
        out = None if step is None else step.weigh(mean, S, x, mu, Rq, y[i], rf.mf1[i], L, const, ld)
        if out is not None:                                    # the lines below, compiled
            lw, _, X = out
    if X is None:
        z = x if R is None else mu[:, None] + R @ x
        tmp = _law(rf, mean[:, None] + S @ z[:n] if R is not None or cloud is None else cloud, Lq @ z[n:])
        X = tmp[rf.mf0, :]
    ll = 0.0
    if R is not None:
        if lw is None:
            u = _solve_lower(L, y[i][:, None] - tmp[rf.mf1[i], :])
            lw = -0.5 * (np.sum(u * u, axis=0) + np.sum(z * z, axis=0) - np.sum(x * x, axis=0) + const) + ld
        top = np.max(lw)
        if not np.isfinite(top):
            return None
        w = w * np.exp(lw - top)
        s = float(np.sum(w))
        if not s > 0:                                          # a negative node weight (small unscented_alpha) can do this
            return None
        ll = top + math.log(s)
        w = w / s
        if collapse is not None and np.max(np.abs(w)) > 0.95 and opts.distribution_approximation != "montecarlo":
            collapse.append(1)
    mean, S = _moments(X, w)
    cloud = X if R is None and opts.distribution_approximation == "montecarlo" else None
    return None if S is None else (ll, mean, S, cloud)


def _period_forms(rf):
    """``[(reduced form, root of the shock covariance matrix)]`` of every period with ``heteroskedastic_filter``, else None."""
    if rf.path is None:
        return None
    from .nonlinear_filters import NonlinearFilterError
    made = {}
    for r in rf.path:
        if id(r) not in made:
            L = semidefinite_root(r.Q)
            if L is None:
                raise NonlinearFilterError("the covariance matrix of the shocks of a period is not positive semi-definite")
            made[id(r)] = (r, L)
    return [made[id(r)] for r in rf.path]


def _setup(rf, Y, opts):
    from .nonlinear_filters import NonlinearFilterError, _H_or_zero
    H = _H_or_zero(rf)
    if not _regular(H):
        return None
    S0, Lq = semidefinite_root(rf.StateVectorVariance), semidefinite_root(rf.Q)
    if S0 is None or Lq is None:
        raise NonlinearFilterError("the covariance matrix of the initial states or of the shocks is not positive semi-definite")
    return ObservedSets(Y, H), S0, Lq


def gaussian_filter(rf, Y, start, opts, rng):
    lik = np.full(Y.shape[1], np.nan)
    st = _setup(rf, Y, opts)
    if st is None:
        return np.nan, lik
    obs, S, Lq = st
    mean, collapse, cloud = np.asarray(rf.StateVectorMean, float), [], None
    forms = _period_forms(rf)
    for t in range(Y.shape[1]):
        if forms is not None:
            rf, Lq = forms[t]
        out = _gaussian_step(rf, Y[:, t], obs(t), mean, S, Lq, opts, rng, int(opts.number_of_particles), cloud, collapse)
        if out is None:
            _report_collapse("gaussian_filter", len(collapse))
            return np.nan, lik
        lik[t], mean, S, cloud = out
    _report_collapse("gaussian_filter", len(collapse))
    return -np.sum(lik[start - 1:]), lik


def gaussian_mixture_filter(rf, Y, start, opts, rng):
    """Gaussian sum filter: each of the ``mixture_state_variables`` components runs the Gaussian filter, its weight is multiplied by
    its density of y_t. The initial mixture has the mean and the covariance of the initial distribution."""
    lik = np.full(Y.shape[1], np.nan)
    st = _setup(rf, Y, opts)
    if st is None:
        return np.nan, lik
    obs, S0, Lq = st
    G, n = int(opts.mixture_state_variables), len(rf.mf0)
    lw = np.full(G, -math.log(G))
    spread = np.arange(-(G - 1) / 2, (G - 1) / 2 + 1) / 10
    share = n * np.sum(spread ** 2) / G                       # of the variance along the direction of the spread
    if share > 0.5:
        spread = spread * math.sqrt(0.5 / share)
    direction = S0 @ np.ones(n)
    comp = [[np.asarray(rf.StateVectorMean, float) + direction * d, None, None] for d in spread]
    root = S0 @ linalg.cholesky(np.eye(n) - np.sum(spread ** 2) / G * np.ones((n, n)), lower=True)
    for c in comp:
        c[1] = root
    collapse = []
    forms = _period_forms(rf)
    for t in range(Y.shape[1]):
        o = obs(t)
        if forms is not None:
            rf, Lq = forms[t]
        for g in range(G):
            if lw[g] == -np.inf:
                continue
            out = _gaussian_step(rf, Y[:, t], o, comp[g][0], comp[g][1], Lq, opts, rng, int(opts.number_of_particles),
                                 comp[g][2], collapse)
            if out is None:                                    # the component is dropped
                lw[g] = -np.inf
            else:
                lw[g] += out[0]
                comp[g] = list(out[1:])
        top = np.max(lw)
        if not np.isfinite(top):
            return np.nan, lik
        lik[t] = 0.0 if o[0] is None and np.all(np.isfinite(lw)) else top + math.log(np.sum(np.exp(lw - top)))
        lw = lw - lik[t]
    _report_collapse("gaussian_mixture_filter", len(collapse))
    return -np.sum(lik[start - 1:]), lik


# ====================================================================== nonlinear (sigma-point) Kalman filter
def nonlinear_kalman_filter(rf, Y, start, opts, rng):
    from .nonlinear_filters import NonlinearFilterError, _H_or_zero
    T, n = Y.shape[1], len(rf.mf0)
    lik = np.full(T, np.nan)
    H = _H_or_zero(rf)
    S, Lq = semidefinite_root(rf.StateVectorVariance), semidefinite_root(rf.Q)
    if S is None or Lq is None or semidefinite_root(H) is None:
        raise NonlinearFilterError("a covariance matrix (initial states, shocks or measurement errors) is not positive semi-definite")
    obs = ObservedSets(Y, H, factor=False)                     # H may be singular: only the predictive variance must be regular
    roots = {}
    mean = np.asarray(rf.StateVectorMean, float)
    x, w, wc = _nodes(opts.proposal_approximation, n + Lq.shape[0], opts, rng, int(opts.number_of_particles), "proposal")
    forms = _period_forms(rf)
    for t in range(T):
        i, Hi, _, _ = obs(t)
        if forms is not None:
            rf, Lq = forms[t]
        tmp = _law(rf, mean[:, None] + S @ x[:n], Lq @ x[n:])
        X = tmp[rf.mf0, :]
        if i is None:
            mean, S = _moments(X, w, wc)
            if S is None:
                lik[t] = -np.inf
                return np.inf, lik
            lik[t] = 0.0
            continue
        key = i.tobytes()
        if key not in roots:
            roots[key] = semidefinite_root(Hi)
        O = tmp[rf.mf1[i], :]
        sm, om = X @ w, O @ w
        up = _joint_update(O - om[:, None], X - sm[:, None], wc, roots[key], Hi, Y[i, t] - om)
        if up is None:
            lik[t] = -np.inf
            return np.inf, lik
        mean, S, lik[t] = sm + up[0], up[1], up[2]
    return -np.sum(lik[start - 1:]), lik


# ====================================================================== particle filters
def _propose(rf, M, Lq, nodes, w, wc, y, obs):
    """For each particle (column of ``M``, state of t-1) the Gaussian approximation of the innovations of t given y_t, in units of
    ``Lq``: ``(means q x N, roots N x q x q, log predictive densities N, ok N)``. ``nodes``: q x K, or q x K x N."""
    i, Hi, L, _ = obs
    q, K = nodes.shape[:2]
    N, p = M.shape[1], len(i)
    if nodes.ndim == 2:
        x = np.broadcast_to(nodes.T[None], (N, K, q))
    else:
        x = nodes.transpose(2, 1, 0)
    tmp = _law(rf, np.repeat(M, K, axis=1), Lq @ x.reshape(N * K, q).T)
    from . import reflapack
    if reflapack.regroup():
        from . import _pfold
        out = _pfold.propose(tmp, rf.mf1[i], nodes, w, wc, y[i], Hi)            # the lines below in C, equal up to rounding
        if out is not None:
            return (*out, np.ones(N, bool))
    O = tmp[rf.mf1[i], :].T.reshape(N, K, p)
    om, zm = np.einsum("nkp,k->np", O, w), np.einsum("nkq,k->nq", x, w)
    dO, dZ = O - om[:, None, :], x - zm[:, None, :]
    err = y[i] - om
    ok = np.isfinite(dO).all(axis=(1, 2)) & np.isfinite(err).all(axis=1)
    dO = np.where(ok[:, None, None], dO, 0.0)
    err = np.where(ok[:, None], err, 0.0)
    wO = dO * wc[None, :, None]
    V = np.einsum("nka,nkb->nab", wO, dO) + Hi
    C = np.einsum("nka,nkb->nab", wO, dZ)
    F, good = _stack_cholesky(V)
    ok &= good
    A = np.linalg.solve(F, C)
    u = np.linalg.solve(F, err[:, :, None])
    W = np.einsum("nka,k,nkb->nab", dZ, wc, dZ) - np.einsum("nka,nkb->nab", A, A)
    R, good = _stack_cholesky(0.5 * (W + W.transpose(0, 2, 1)))
    if not good.all() and np.all(wc >= 0):                     # small measurement errors: the difference lost its digits
        b = np.flatnonzero(~good & ok)
        if b.size:
            sw = np.sqrt(wc)[None, :, None]
            low = np.broadcast_to(np.hstack([L.T, np.zeros((p, q))])[None], (b.size, p, p + q))
            big = np.concatenate([np.concatenate([dO[b] * sw, dZ[b] * sw], axis=2), low], axis=1)
            R[b] = _triangular_factor(big).transpose(0, 2, 1)[:, p:, p:]
            good[b] = (np.diagonal(R[b], axis1=1, axis2=2) > 0).all(axis=1)
    ok &= good
    R[~ok] = np.eye(q)
    ld = -0.5 * (p * _LOG2PI + np.sum(u[:, :, 0] ** 2, axis=1)) - np.sum(np.log(np.diagonal(F, axis1=1, axis2=2)), axis=1)
    return (zm + np.einsum("nab,na->nb", A, u[:, :, 0])).T, R, ld, ok


def _stack_cholesky(V):
    """Lower Cholesky factors of a stack; ``(factors, ok)``, the identity where a matrix is not positive definite."""
    try:
        return np.linalg.cholesky(V), np.ones(V.shape[0], bool)
    except np.linalg.LinAlgError:
        F, ok = np.empty_like(V), np.ones(V.shape[0], bool)
        for k in range(V.shape[0]):
            try:
                F[k] = np.linalg.cholesky(V[k])
            except np.linalg.LinAlgError:
                F[k], ok[k] = np.eye(V.shape[1]), False
        return F, ok


def conditional_particle_filter(rf, Y, start, opts, rng):
    """Proposal for the innovations of each particle given y_t. ``amisanotristani``: weights = the Gaussian approximation of
    p(y_t | s_{t-1}), exact in a linear model only; ``murrayjonesparslow``: the exact importance weights."""
    from .nonlinear_filters import resample
    T, N = Y.shape[1], int(opts.number_of_particles)
    lik = np.full(T, np.nan)
    st = _setup(rf, Y, opts)
    if st is None:
        return np.nan, lik
    obs, S0, Lq = st
    q = Lq.shape[0]
    X = S0 @ rng.randn(S0.shape[0], N) + np.asarray(rf.StateVectorMean, float)[:, None]
    lw = np.full(N, -math.log(N))
    mc = opts.proposal_approximation == "montecarlo"
    K = int(math.ceil(N / 10))
    if not mc:
        nodes, w, wc = _nodes(opts.proposal_approximation, q, opts, rng, K, "proposal")
        K = nodes.shape[1]
    else:
        w = wc = np.full(K, 1.0 / K)
    step = max(1, _BLOCK // K)
    forms = _period_forms(rf)
    for t in range(T):
        o = obs(t)
        if forms is not None:
            rf, Lq = forms[t]
        i, _, L, const = o
        xi = None
        if i is None:
            X = _law(rf, X, Lq @ rng.randn(q, N))[rf.mf0, :]
            lik[t] = 0.0
            continue
        parts = []
        for a in range(0, N, step):
            b = min(a + step, N)
            nd = rng.randn(q, K * (b - a)).reshape((q, K, b - a), order="F") if mc else nodes
            parts.append(_propose(rf, X[:, a:b], Lq, nd, w, wc, Y[:, t], o))
        mu = np.concatenate([p[0] for p in parts], axis=1)
        R, ld, ok = (np.concatenate([p[k] for p in parts], axis=0) for k in (1, 2, 3))
        xi = rng.randn(q, N)
        z = mu + np.einsum("nab,bn->an", R, xi)
        tmp = _law(rf, X, Lq @ z)
        if opts.cpf_weights == "murrayjonesparslow":
            u = _solve_lower(L, Y[i, t][:, None] - tmp[rf.mf1[i], :])
            inc = (-0.5 * (np.sum(u * u, axis=0) + np.sum(z * z, axis=0) - np.sum(xi * xi, axis=0) + const)
                   + np.sum(np.log(np.diagonal(R, axis1=1, axis2=2)), axis=1))
        else:
            inc = ld
        X = tmp[rf.mf0, :]
        lw = np.where(ok, lw + inc, -np.inf)
        top = np.max(lw)
        if not np.isfinite(top):
            return np.nan, lik
        W = np.exp(lw - top)
        s = np.sum(W)
        lik[t] = top + math.log(s)
        W = W / s
        if opts.must_resample(W, T):
            X = resample(X.T, W, opts, rng).T
            lw = np.full(N, -math.log(N))
        else:
            with np.errstate(divide="ignore"):
                lw = np.log(W)
    return -np.sum(lik[start - 1:]), lik


def student_log_density(E, V, nu):
    """Log density of the multivariate Student distribution (scale ``V``, ``nu`` degrees of freedom) at the columns of ``E``."""
    p = E.shape[0]
    L = linalg.cholesky(V, lower=True)
    u = _solve_lower(L, E)
    return (gammaln((nu + p) / 2) - gammaln(nu / 2) - 0.5 * p * math.log(nu * math.pi) - np.sum(np.log(np.diag(L)))
            - 0.5 * (nu + p) * np.log1p(np.sum(u * u, axis=0) / nu))


def _first_stage_scale(rf, H):
    G = np.asarray(rf.ghu, float)[rf.mf1, :]
    scale = G @ rf.Q @ G.T + H
    return 0.5 * (scale + scale.T)


def auxiliary_particle_filter(rf, Y, start, opts, rng):
    """Auxiliary particle filter: the first stage selects the particles with a Student density (3 degrees of freedom) of the
    prediction errors at zero innovations, whose scale is the covariance of the observables given the state (first order in the
    innovations, plus H); any positive first-stage weight leaves the likelihood estimator unbiased, this one keeps its variance
    low. A period without observations has no first stage."""
    from .nonlinear_filters import NonlinearFilterError, initial_particles, iterate_law_of_motion, resample
    T, N, n = Y.shape[1], int(opts.number_of_particles), len(rf.mf0)
    lik = np.full(T, np.nan)
    st = _setup(rf, Y, opts)
    if st is None:
        return np.nan, lik
    obs, S0, Lq = st
    q = Lq.shape[0]
    pruning = bool(opts.pruning)
    if pruning and rf.order > 3:
        raise NonlinearFilterError("Pruning is not available for orders > 3")
    X, X_ = initial_particles(rf, S0, N, rng, pruning, opts.replicate_bugs)
    rows_ = rf.pruned_state_rows()
    forms, current = _period_forms(rf), None
    if forms is None:
        scale = _first_stage_scale(rf, obs.H)
    lw = np.full(N, -math.log(N))
    zero = np.zeros((q, N))
    # (at order 2 the memory layout of the states decides which BLAS calls the law of motion makes: left as it is)
    gather = rf.order >= 3 and _ckernel.lib() is not None
    every, every_ = np.arange(n), np.arange(3 * n)
    for t in range(T):
        i, _, L, const = obs(t)
        if forms is not None and forms[t] is not current:
            current = rf, Lq = forms[t]
            scale = _first_stage_scale(rf, obs.H)
        eps = None
        if i is not None:
            tmp, _ = iterate_law_of_motion(X, zero, rf, pruning, X_)
            l1 = lw + student_log_density(Y[i, t][:, None] - tmp[rf.mf1[i], :], scale[np.ix_(i, i)], 3.0)
            tau = np.exp(l1 - np.max(l1))
            tau = tau / np.sum(tau)
            if not np.all(np.isfinite(tau)):
                return np.nan, lik
            idx = resample(None, tau, opts, rng)
            lw = lw[idx] - np.log(tau[idx])
            if gather:                                         # the same numbers
                X, X_ = _ckernel.pf_gather(X, every, idx), (_ckernel.pf_gather(X_, every_, idx) if pruning else None)
            else:
                X, X_ = X[:, idx], (X_[:, idx] if pruning else None)
        eps = Lq @ rng.randn(q, N)
        tmp, tmp_ = iterate_law_of_motion(X, eps, rf, pruning, X_)
        X, X_ = tmp[rf.mf0, :], (tmp_[rows_, :] if pruning else None)
        if i is None:
            lik[t] = 0.0
            continue
        u = _solve_lower(L, Y[i, t][:, None] - tmp[rf.mf1[i], :])
        lw = lw - 0.5 * (const + np.sum(u * u, axis=0))
        top = np.max(lw)
        if not np.isfinite(top):
            return np.nan, lik
        W = np.exp(lw - top)
        lik[t] = top + math.log(np.mean(W))
        W = W / np.sum(W)
        if opts.must_resample(W, T):
            if pruning:
                both = resample(np.hstack([X.T, X_.T]), W, opts, rng)
                X, X_ = both[:, :n].T, both[:, n:].T
            else:
                X = resample(X.T, W, opts, rng).T
            lw = np.full(N, -math.log(N))
        else:
            with np.errstate(divide="ignore"):
                lw = np.log(W)
    return -np.sum(lik[start - 1:]), lik


# ====================================================================== smooth resampling
def whitened_smooth_resampling(particles, weights, rng):
    """Smooth resampling of N x n particles: they are whitened with their weighted mean and covariance (directions without variance
    are dropped, the sign of each eigenvector is fixed), each component is resampled with Pitt's smoothed distribution function and
    the components are paired at random (by rank, as in Dynare 7.2, all the new particles lie on one monotone curve)."""
    from .nonlinear_filters import univariate_smooth_resampling
    X = np.asarray(particles, float)
    N, n = X.shape
    w = np.asarray(weights, float).ravel()
    w = w / np.sum(w)
    m = w @ X
    D = X - m
    s = np.sqrt(w @ (D * D))
    s = np.where(s > 0, s, 1.0)                                # principal components of the correlations: free of the units
    D = D / s
    lam, P = np.linalg.eigh(D.T @ (w[:, None] * D))
    lam, P = lam[::-1], P[:, ::-1]
    P = P * np.where(P[np.argmax(np.abs(P), axis=0), np.arange(n)] < 0, -1.0, 1.0)
    keep = lam > 1e-12 * n
    if not np.any(keep):
        return np.tile(m, (N, 1))
    r = np.sqrt(lam[keep])
    Z = (D @ P[:, keep]) / r
    new = np.empty((N, Z.shape[1]))
    for j in range(Z.shape[1]):
        o = np.argsort(Z[:, j], kind="stable")
        c = univariate_smooth_resampling(w[o], Z[o, j], N, rng.rand(1, 1)[0, 0])
        new[:, j] = c if j == 0 else c[np.argsort(rng.rand(N, 1).ravel(), kind="stable")]
    return (new * r) @ P[:, keep].T * s + m
