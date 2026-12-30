# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
#
# The filter follows the transposed ensemble Kalman filter of G. Boehl and F. Strobel, "Estimation of DSGE models with the
# effective lower bound" (JEDC 2023), as implemented in their package econsieve (tenkf.py): a Gaussian likelihood of each
# forecast ensemble, an update of the members, and an ensemble Rauch-Tung-Striebel smoother.  econsieve is under the MIT
# licence:
#
#     Copyright (c) Gregor Boehl
#     Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#     documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
#     rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
#     persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice
#     and this permission notice shall be included in all copies or substantial portions of the Software.
#     THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
#
# The code here is written anew (batched transition, missing data, square-root update, failure handling); see
# docs/OBC_ENKF.md for what differs.
"""Ensemble Kalman filter and smoother for state-space models that can only be simulated.

A *transition* advances N members side by side:

``dim``                  number of carried state rows
``obs_rows``             rows of the carried state that are observed (deviations)
``initial(draws)``       (dim, N): the ensemble before the first period
``step(X, U)``           (X_new (dim, N), failed (N,) bool); ``U`` (n_exo, N) are the shocks
``state_of(X)``          optional: the rows the next period depends on (default: all)

:func:`enkf_filter` runs the filter on it, :func:`enkf_smoother` the backward pass, :func:`particle_filter` a bootstrap
particle filter on the same transition (the reference used in the checks and as a diagnostic).
"""
from __future__ import annotations

import warnings
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.special import gammaln, ndtri
from scipy.stats import qmc

from . import obc_options as _op
from . import reflapack as _rl
from .obc import OBCError

UPDATES = ("perturbed", "sqrt")
DRAWS = ("lhs", "sobol", "random")
DENSITIES = ("gaussian", "importance")

#: name -> default of the filter's options (``obc_enkf_<name>`` for OBC models, ``enkf_<name>`` for smooth ones)
DEFAULTS = dict(members=400, update="sqrt", draws="lhs", moment_matching=True, orthogonal=True, seed=0, unbiased=False,
                rotation=False, burnin=0, max_failures=0.05, density="gaussian", clip=0.0, initial_scale=1.0,
                guided_start=True, start_periods=200)


class EnKFError(Exception):
    """The filter is not defined at this point (singular forecast covariance, too many failed members, ...)."""

    def __init__(self, message, cause, period=None):
        super().__init__(message)
        self.cause, self.period = cause, period


def settings(given: dict, prefix: str = "obc_enkf_") -> dict:
    """Validated options from ``{prefix + name: value}``; unknown names and values are errors."""
    out = dict(DEFAULTS)
    known = [k for k in DEFAULTS if k != "initial_scale" or prefix == "obc_enkf_"]            # (models with a bound only)
    for key, v in given.items():
        name = key[len(prefix):] if key.startswith(prefix) else key
        if name not in known:
            raise ValueError(f"unknown ensemble Kalman filter option {key!r}: use " + ", ".join(prefix + k for k in known))
        if name == "members":
            out[name] = _op.parse_int(v, key, 2)
        elif name == "start_periods":
            out[name] = _op.parse_int(v, key, 1)
        elif name == "update":
            out[name] = _op.parse_string(v, key, UPDATES)
        elif name == "draws":
            out[name] = _op.parse_string(v, key, DRAWS)
        elif name == "density":
            out[name] = _op.parse_string(v, key, DENSITIES)
        elif name in ("seed", "burnin"):
            out[name] = _op.parse_int(v, key, 0)
        elif name == "initial_scale":
            out[name] = _op.parse_float(v, key, 0.0, 1.0)
        elif name == "guided_start":
            out[name] = _op.parse_flag(v, key)
        elif name == "clip":
            out[name] = _op.parse_float(v, key)
        elif name == "max_failures":
            out[name] = _op.parse_float(v, key, 0.0, 1.0, open_hi=True)
        else:
            out[name] = _op.parse_flag(v, key)
    if out["density"] != "importance" and any(k in given for k in ("guided_start", prefix + "guided_start")):
        warnings.warn(f"{prefix}guided_start is used with {prefix}density = 'importance' only", UserWarning, stacklevel=3)
    return out


# ------------------------------------------------------------------------------------------------------ draws
def cov_root(S):
    """``R`` with ``R @ R.T = S`` for a positive semi-definite matrix: ``D`` (standard deviations) times the symmetric square root of the
    correlation matrix.  It is unique, so continuous in the parameters, and does not depend on the units of the variables: the symmetric root
    of ``S`` itself loses the digits of variables that are small beside others.  (Until 30 December 2026 it was that root: same distribution
    of the draws, other draws.)"""
    S = np.asarray(S, float)
    d = np.diag(S)
    if not S.size or np.count_nonzero(S - np.diag(d)) == 0:
        return np.diag(np.sqrt(np.maximum(d, 0.0)))
    sd = np.sqrt(np.maximum(d, 0.0))
    by = np.where(sd > 0, sd, 1.0)
    C = S / np.outer(by, by)
    w, V = np.linalg.eigh((C + C.T) / 2)
    return sd[:, None] * ((V * np.sqrt(np.maximum(w, 0.0))) @ V.T)


def _basis(A, lam=1e-7):
    """(r, N) matrix ``W`` with ``W.T @ W`` the projector on the row space of the centred ensemble rows ``A`` (d, N),
    damped smoothly for directions of relative variance near ``lam``.

    A rank cut-off would make the draws, and so the likelihood, jump when a direction crosses it, which happens as
    members start or stop binding (an identity between two state variables then holds only nearly).  A direction of
    relative variance ``w`` gets the weight ``w^2 / (w^2 + lam^2)``: 1 to within 1e-8 above 1e-3, 0 for rounding noise,
    continuous in between.  The draws depend on this matrix and the next ensemble on the draws, so ``A`` should hold
    state variables only, not quantities that are nearly functions of one another (second-order terms)."""
    sd = np.sqrt((A * A).sum(axis=1))
    keep = sd > 1e-12 * max(1.0, float(sd.max(initial=0.0)))    # rows with rounding noise only
    if not keep.any():
        return np.zeros((0, A.shape[1]))
    B = A[keep] / sd[keep, None]
    _, s, Vt = np.linalg.svd(B, full_matrices=False)     # not the Gram matrix: its small eigenvalues are inaccurate
    w = s * s                                             # relative variances of the directions
    f = w * w / (w * w + (lam * w[0]) ** 2)
    keep = f > 1e-12
    return np.sqrt(f[keep])[:, None] * Vt[keep]


def _orthogonalise(Z, V):
    """The draws ``Z`` (k, N) made orthogonal to the directions of ``V`` (from ``_basis``) and to
    the constant, with sample covariance I: the draws then have, in the sample, exactly the zero correlation with the
    ensemble that they have in the model."""
    k, N = Z.shape
    if not k or N <= k + V.shape[0] + 1:
        return Z
    Z = Z - Z.mean(axis=1, keepdims=True)
    for _ in range(2):
        Z = Z - (Z @ V.T) @ V
    w, E = np.linalg.eigh(Z @ Z.T / (N - 1))
    if w[0] <= 1e-10 * w[-1]:
        return Z
    return (E / np.sqrt(w)) @ E.T @ Z


_kept_draws = {}


def _draws_of(s):
    """``Draws(s)``, kept for the next filter with the same settings (they do not depend on the parameters)."""
    key = (s["members"], s["draws"], s["moment_matching"], s["seed"])
    got = _kept_draws.get(key)
    if got is None:
        _kept_draws.clear()
        got = _kept_draws[key] = Draws(dict(s))
    got.s = dict(s)
    return got


def _normals(dim, N, kind, key, match):
    """(dim, N) standard normals of the stream ``key`` (a tuple of non-negative integers)."""
    if dim == 0:
        return np.zeros((0, N))
    rng = np.random.default_rng(np.random.SeedSequence(list(key)))
    if kind == "random":
        Z = rng.standard_normal((dim, N))
    else:
        eng = qmc.LatinHypercube(dim, rng=rng) if kind == "lhs" else qmc.Sobol(dim, scramble=True, rng=rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # Sobol: N not a power of two
            u = eng.random(N)
        if kind == "sobol":                              # a member must not keep its place in the sequence over periods
            u = u[rng.permutation(N)]
        Z = ndtri(np.clip(u, 1e-12, 1 - 1e-12)).T
    if match and N > dim + 1:                            # sample mean 0, sample covariance I, exactly
        Z = Z - Z.mean(axis=1, keepdims=True)
        w, V = np.linalg.eigh(Z @ Z.T / (N - 1))
        Z = (V / np.sqrt(w)) @ V.T @ Z
    return Z


_DOF = 5.0                                               # degrees of freedom of the guided proposal


class Draws:
    """The fixed standard normals of one filter set-up: they depend on the settings and dimensions only, never on the
    parameters, and the draws of period t do not depend on the sample length."""

    def __init__(self, s: dict):
        self.s = s
        self.N = s["members"]
        self._cache = {}

    def get(self, stream, t, dim):
        key = (stream, t, dim)
        Z = self._cache.get(key)
        if Z is None:
            Z = self._cache[key] = _normals(dim, self.N, self.s["draws"], (self.s["seed"], stream, t, dim),
                                            self.s["moment_matching"])
        return Z

    def initial(self, dim):
        return self.get(0, 0, dim)

    def period(self, t, n_exo, n_obs):
        """Shock and observation-perturbation draws of period t, drawn jointly (so they are independent)."""
        Z = self.get(1, t, n_exo + n_obs)
        return Z[:n_exo], Z[n_exo:]

    def burnin(self, t, n_exo):
        return self.get(2, t, n_exo)

    def proposal(self, t, k):
        """Fixed draws of the importance-sampling density of period t: standard normals (k, N), the chi-square mixing of
        the Student proposal and the uniforms that choose the defensive members."""
        key = ("proposal", t, k)
        got = self._cache.get(key)
        if got is None:
            rng = np.random.default_rng(np.random.SeedSequence([self.s["seed"], 4, t, k]))
            eta = _normals(k, self.N, self.s["draws"], (self.s["seed"], 5, t, k), self.s["moment_matching"])
            chi = rng.chisquare(_DOF, self.N) / _DOF
            got = self._cache[key] = (eta, chi, rng.random(self.N))
        return got

    def rotation(self):
        """A fixed N x N orthogonal matrix that keeps the vector of ones (so it preserves mean and covariance)."""
        Om = self._cache.get("rotation")
        if Om is None:
            N = self.N
            rng = np.random.default_rng(np.random.SeedSequence([self.s["seed"], 3, N]))
            B = np.linalg.qr(np.column_stack([np.ones(N), rng.standard_normal((N, N - 1))]))[0][:, 1:]
            R, T = np.linalg.qr(rng.standard_normal((N - 1, N - 1)))
            R = R * np.sign(np.diag(T))
            Om = self._cache["rotation"] = B @ R @ B.T + np.full((N, N), 1.0 / N)
        return Om


# ------------------------------------------------------------------------------------------------------ transitions
class LinearTransition:
    """``y_t = T y_{t-1} + R u_t`` (deviations).  Initial ensemble N(0, P0)."""

    def __init__(self, T, R, P0, obs_rows):
        self.T, self.R, self.obs_rows = np.asarray(T, float), np.asarray(R, float), np.asarray(obs_rows, int)
        self.dim, self.n_exo = self.T.shape[0], self.R.shape[1]
        self._root0 = cov_root(P0)

    def initial(self, draws: Draws):
        return self._root0 @ draws.initial(self.dim)

    def step(self, X, U):
        return self.T @ X + self.R @ U, None

    def state_of(self, X):
        return X[np.any(self.T != 0, axis=0)]


class SecondOrderTransition:
    """The pruned second-order rule of a model without constraints.  Carried rows: ``y1``, ``y2`` (DR order of ``dr``)
    and ``total = y1 + y2`` in declaration order, all deviations from the deterministic steady state."""

    def __init__(self, ghx, ghu, ghxx, ghxu, ghuu, ghs2, state_rows, order_var, Sigma_e, obs_decl, P0_states, burnin=200):
        self.ghx, self.ghu, self.ist = ghx, ghu, np.asarray(state_rows, int)
        self.ghxx, self.ghxu, self.ghuu, self.ghs2 = ghxx, ghxu, ghuu, np.asarray(ghs2, float).ravel()
        self.ov = np.asarray(order_var, int)
        self.n, self.n_exo = ghx.shape[0], ghu.shape[1]
        self.dim = 3 * self.n
        self.obs_rows = 2 * self.n + np.asarray(obs_decl, int)
        self.Sigma = np.asarray(Sigma_e, float)
        self.P0s, self.nburn = P0_states, int(burnin)
        ns = len(self.ist)
        self._iu, self._ju = np.triu_indices(ns)
        A = ghxx.reshape(self.n, ns, ns)
        F = A[:, self._iu, self._ju] + A[:, self._ju, self._iu]
        F[:, self._iu == self._ju] *= 0.5
        self._ghxx = F

    # what ``obc_pf._guided_start`` needs, as in EngineTransition
    order, blocks, nburn_obc, initial_scale = 2, 3, 0, 1.0
    #: filter_initial_state: (deviations of the states, which states the block names); the unconditional distribution moves to this mean, all of
    #: it in the first-order part
    start = None

    def start_model(self):
        gu = self.ghu[self.ist]
        return SimpleNamespace(ghx=self.ghx, ghu=self.ghu, ghxs=self.ghx[self.ist], ghus=gu, ist=self.ist, ov=self.ov, Sigma=self.Sigma,
                               SigS=gu @ self.Sigma @ gu.T, order=2)

    def first_periods(self):
        return max(self.nburn, 1)

    def start_mean(self):
        m = np.zeros(self.n)
        m[self.ov] = self.mean2()[1]
        if self.start is not None:
            sv = self.ov[self.ist]
            m[sv] = self.start[0] + np.where(self.start[1], 0.0, m[sv])
        return m

    def _step(self, x1, x2, U):
        R = U.shape[1]
        quad = self._ghxx @ (x1[self._iu] * x1[self._ju])
        quad += self.ghuu @ (U[:, None, :] * U[None, :, :]).reshape(self.n_exo * self.n_exo, R)
        quad += 2 * self.ghxu @ (x1[:, None, :] * U[None, :, :]).reshape(x1.shape[0] * self.n_exo, R)
        y2 = self.ghx @ x2 + 0.5 * (quad + self.ghs2[:, None])
        y1 = self.ghx @ x1 + self.ghu @ U
        return y1, y2

    def mean2(self):
        """Unconditional mean of the second-order component (DR order): (states, all variables)."""
        ns = len(self.ist)
        c2 = 0.5 * (self.ghxx.reshape(self.n, ns * ns) @ self.P0s.ravel() + self.ghuu @ self.Sigma.ravel() + self.ghs2)
        m2s = np.linalg.solve(np.eye(ns) - self.ghx[self.ist], c2[self.ist]) if ns else np.zeros(0)
        return m2s, self.ghx @ m2s + c2

    def initial_components(self, draws: Draws):
        """(y1, y2) from the unconditional distribution of the pruned system: the first-order states from the Lyapunov
        equation, the mean second-order states, then ``burnin`` periods of the pruned recursion."""
        N, ns = draws.N, len(self.ist)
        x1 = cov_root(self.P0s) @ draws.initial(ns)
        x2 = np.repeat(self.mean2()[0][:, None], N, axis=1)
        root = cov_root(self.Sigma)
        y1 = y2 = None
        last = max(self.nburn, 1) - 1
        from . import enkf_kernel as _ek
        got = _ek.burnin(self, x1, x2, root, draws, last) if last else None
        if got is not None:
            x1, x2 = got
        elif _rl.regroup() and last:                    # only the state variables matter before the last period
            G, H, i = self.ghx[self.ist], self.ghu[self.ist], self.ist
            Q = np.hstack([self._ghxx[i], self.ghuu[i], 2 * self.ghxu[i]])
            c, a, b, ne = self.ghs2[i][:, None], self._iu, self._ju, self.n_exo
            for t in range(last):
                U = root @ draws.burnin(t, ne)
                z = np.vstack([x1[a] * x1[b], (U[:, None, :] * U[None, :, :]).reshape(ne * ne, N), (x1[:, None, :] * U[None, :, :]).reshape(ns * ne, N)])
                x1, x2 = G @ x1 + H @ U, G @ x2 + 0.5 * (Q @ z + c)
        else:
            last = 0
        for t in range(last, max(self.nburn, 1)):
            y1, y2 = self._step(x1, x2, root @ draws.burnin(t, self.n_exo))
            x1, x2 = y1[self.ist], y2[self.ist]
        if self.start is not None:
            y1[self.ist] += self.start[0][:, None]
            y2[self.ist] -= np.where(self.start[1], self.mean2()[0], 0.0)[:, None]
        return y1, y2

    def _stack(self, y1, y2):
        total = np.empty_like(y1)
        total[self.ov] = y1 + y2
        return np.vstack([y1, y2, total])

    def initial(self, draws: Draws):
        return self._stack(*self.initial_components(draws))

    def step(self, X, U):
        n = self.n
        y1, y2 = self._step(X[:n][self.ist], X[n:2 * n][self.ist], U)
        return self._stack(y1, y2), None

    def total(self, X):
        return X[2 * self.n:]

    def state_of(self, X):
        return X[self.ist]


class _LeanSecondOrder:
    """:class:`SecondOrderTransition` for the likelihood only: the states of both components and the observed variables are carried, nothing else."""

    def __init__(self, full, rows):
        inv = np.empty(full.n, int)
        inv[full.ov] = np.arange(full.n)
        self.full, self.ns, self.n_exo = full, len(full.ist), full.n_exo
        i, o = full.ist, inv[rows - 2 * full.n]
        both = np.concatenate([i, o])
        self.gx, self.gu = full.ghx[both], full.ghu[both]
        Q = 0.5 * np.hstack([full._ghxx[both], full.ghuu[both], 2 * full.ghxu[both]])
        ns, ne = self.ns, self.n_exo                      # each column's product, as rows of [states; shocks]
        a = np.concatenate([full._iu, ns + np.repeat(np.arange(ne), ne), np.repeat(np.arange(ns), ne)])
        b = np.concatenate([full._ju, ns + np.tile(np.arange(ne), ne), ns + np.tile(np.arange(ne), ns)])
        k = np.flatnonzero(Q.any(axis=0))                 # most products do not occur in a large model
        self.Q, self.a, self.b = Q[:, k], a[k], b[k]
        self.c = 0.5 * full.ghs2[both][:, None]
        self.dim = 2 * self.ns + len(o)
        self.obs_rows = 2 * self.ns + np.arange(len(o))

    def initial(self, draws):
        i, (y1, y2) = self.full.ist, self.full.initial_components(draws)
        return np.vstack([y1[i], y2[i], np.zeros((self.dim - 2 * self.ns, y1.shape[1]))])         # (nothing is observed in the start period)

    def state_of(self, X):
        return X[:self.ns]

    def step(self, X, U):
        ns = self.ns
        x1, x2, w = X[:ns], X[ns:2 * ns], np.vstack([X[:ns], U])
        z = w[self.a] * w[self.b]
        y1, y2 = self.gx @ x1 + self.gu @ U, self.gx @ x2 + self.Q @ z + self.c
        return np.vstack([y1[:ns], y2[:ns], y1[ns:] + y2[ns:]]), None


class _Batched:
    """Common to the OBC transitions: a batch that fails is split until the failing members are found."""

    _last_error = ""
    shift = shift2 = None

    @property
    def last_error(self):
        """Why the last member without a solution has none (worked out when it is read, see ``obc_irf._Postponed``)."""
        if callable(self._last_error):
            self._last_error = self._last_error(self)
        return self._last_error

    @last_error.setter
    def last_error(self, value):
        self._last_error = value

    def _advance(self, X, U):                             # (X_new, binding (N, n_c))
        raise NotImplementedError

    def step(self, X, U):
        N = U.shape[1]
        if isinstance(self, EngineTransition) and self.eng.unsettled is None:
            from . import enkf_kernel as _ek
            got = _ek.step(self, X, U)
            if got is not None:
                Xn, failed, self.binding, error = got
                if failed is not None:
                    self.last_error = error
                return Xn, failed
        eng = getattr(self, "eng", None) if _rl.regroup() else None      # (the products of the parts of a batch round differently)
        try:
            if eng is not None:                           # the engine names the members without a solution
                eng.failures, eng.failure_limit = {}, self.max_failed
            Xn, flags = self._advance(X, U)
            self.binding = flags
            if eng is None or not eng.failures:
                return Xn, None
            failed = np.zeros(N, bool)
            failed[list(eng.failures)] = True
            err = eng.failures[max(eng.failures)]
            if isinstance(err, OBCError):
                eng.h.annotate_horizon(err)
            self.last_error = str(err) if isinstance(err, Exception) else err.error
            Xn[:, failed], flags[failed] = 0.0, False
            return Xn, failed
        except (OBCError, np.linalg.LinAlgError) as exc:
            self.last_error = str(exc)
        finally:
            if eng is not None:
                eng.failures = None
        Xn, flags, failed = np.zeros((self.dim, N)), np.zeros((N, self.n_c), bool), np.zeros(N, bool)
        budget = self.max_failed
        todo = [np.arange(N)]
        nfail = 0
        while todo:
            ix = todo.pop()
            try:
                Xn[:, ix], flags[ix] = self._advance(X[:, ix], U[:, ix])
                continue
            except (OBCError, np.linalg.LinAlgError) as exc:
                self.last_error = str(exc)
            if ix.size == 1:
                failed[ix] = True
                nfail += 1
                if nfail > budget:                        # the point is rejected anyway: stop solving
                    for rest in todo:
                        failed[rest] = True
                    break
            else:
                todo += [ix[ix.size // 2:], ix[:ix.size // 2]]
        self.binding = flags
        return Xn, failed


class EngineTransition(_Batched):
    """The news-shock method (``obc_method='news'``), orders 1 and 2, through :class:`pydyn.obc_irf.Engine`.

    ``shift`` (n,) moves the mean of the starting states (declaration order, zero elsewhere; ``filter_initial_state``), ``shift2`` that of
    their second-order part (order 2: minus its unconditional mean, so that the mean of the state is the stated value).
    Carried rows: ``y1`` (DR order), ``y2`` (order 2 only, DR order), ``o`` (effect of past news shocks) and ``total``
    (both declaration order), deviations from the deterministic steady state.  ``initial_scale``: standard deviations of the
    starting distribution relative to the unconditional one (its mean stays)."""

    def __init__(self, engine, P0_states=None, burnin=200, constrained_burnin=0, initial_scale=1.0):
        self.eng, h = engine, engine.h
        self.h, self.n, self.order, self.n_c, self.n_exo = h, h.n, h.order, engine.n_c, engine.nx
        self.blocks = 4 if h.order == 2 else 3
        self.dim = self.blocks * self.n
        self.max_failed = np.inf
        ns = len(h.ist)
        if P0_states is None:
            from scipy.linalg import solve_discrete_lyapunov
            P0_states = solve_discrete_lyapunov(h.ghxs, h.SigS) if ns else np.zeros((0, 0))
        self.P0s = (P0_states + P0_states.T) / 2
        self.nburn, self.nburn_obc, self.initial_scale = int(burnin), int(constrained_burnin), float(initial_scale)
        self.binding = None

    def start_model(self):
        """The model's first-order rule and what goes with it, for ``obc_pf._guided_start``."""
        return self.h

    def first_periods(self):
        """Number of unconstrained periods that ``initial`` simulates."""
        return max(self.nburn, 1) if self.order == 2 else 1

    def _second_order(self):
        h = self.h
        return SecondOrderTransition(h.ghx, h.ghu, h.ghxx, h.ghxu, h.ghuu, h.ghs2, h.ist, h.ov, h.Sigma, [], self.P0s, self.nburn)

    def start_mean(self):
        """Mean (n,) of the starting distribution, declaration order."""
        m = np.zeros(self.n)
        if self.order == 2:
            m[self.h.ov] = self._second_order().mean2()[1]
        return m

    def obs_rows_of(self, obs_decl):
        return (self.blocks - 1) * self.n + np.asarray(obs_decl, int)

    def total(self, X):
        return X[(self.blocks - 1) * self.n:]

    def state_of(self, X):
        """The rows the shocks are drawn orthogonal to: the state variables only, of the total at order 1 and of the
        first-order component at order 2 (see ``_basis``)."""
        if self.order == 1:
            return X[(self.blocks - 1) * self.n + self.h.ov[self.h.ist]]
        return X[self.h.ist]

    def _unpack(self, X):
        n = self.n
        y1 = X[:n]
        y2 = X[n:2 * n] if self.order == 2 else np.zeros_like(y1)
        return y1, y2, np.zeros_like(y1), X[-2 * n:-n], X[-n:]          # Engine's state; no third-order component here

    def _pack(self, state):
        y1, y2, _y3, o, prev = state
        return np.vstack([y1, y2, o, prev] if self.order == 2 else [y1, o, prev])

    def _advance(self, X, U):
        state, _tot, _base, flags = self.eng.step(self._unpack(X), U)
        return self._pack(state), flags

    def initial(self, draws: Draws):
        h, n, N = self.h, self.n, draws.N
        ns = len(h.ist)
        root = cov_root(h.Sigma)
        if h.order == 1:
            # first-order states from their unconditional distribution, one unconstrained period for the rest
            x1 = cov_root(self.P0s) @ draws.initial(ns)
            y1 = h.ghx @ x1 + h.ghu @ (root @ draws.burnin(0, self.n_exo))
            y2 = np.zeros((n, N))
        else:
            y1, y2 = self._second_order().initial_components(draws)
        if self.initial_scale != 1:                       # (the second-order component is quadratic in the shocks, around its mean)
            m2 = self._second_order().mean2()[1][:, None] if h.order == 2 else 0.0
            y1, y2 = self.initial_scale * y1, m2 + self.initial_scale ** 2 * (y2 - m2)
        if self.shift is not None:                        # filter_initial_state: the mean of the states of period 0
            y1 = y1.copy()
            y1[h.ist] += self.shift[h.ov[h.ist], None]
            if self.shift2 is not None:
                y2 = y2.copy()
                y2[h.ist] += self.shift2[h.ov[h.ist], None]
        total = np.empty((n, N))
        total[h.ov] = y1 + y2
        X = self._pack((y1, y2, None, np.zeros((n, N)), total))
        for t in range(self.nburn_obc):
            Xn, failed = self.step(X, root @ draws.burnin((self.nburn if self.order == 2 else 0) + 1 + t, self.n_exo))
            if failed is not None and failed.any():
                Xn = _replace_failed(Xn, failed)
            X = Xn
        return X


class OccbinTransition(_Batched):
    """OccBin's own solver (``obc_method='occbin'``, order 1), one member at a time.  Carried rows: ``total``
    (declaration order, deviations)."""

    def __init__(self, ob, sim: dict, P0, Sigma_e, state_var, burnin=0, initial_scale=1.0):
        from .occbin_filter import _Solver
        self.ob, self.sim = ob, sim
        if "max_rule_size" in sim:
            ob.set_max_rule_size(sim["max_rule_size"])
        self.solver = _Solver(ob)
        self.n = self.dim = ob.n
        self.n_exo, self.n_c, self.order = ob.n_exo, ob.k, 1
        self.max_failed = np.inf
        self.Sigma = np.asarray(Sigma_e, float)
        self.sv = np.asarray(state_var, int)
        self._root0 = cov_root(np.asarray(P0)[np.ix_(self.sv, self.sv)])
        self.nburn_obc, self.initial_scale = int(burnin), float(initial_scale)
        self.binding = None

    def obs_rows_of(self, obs_decl):
        return np.asarray(obs_decl, int)

    def total(self, X):
        return X

    def state_of(self, X):
        return X[self.sv]

    def _advance(self, X, U):
        N = U.shape[1]
        Xn, flags = np.empty((self.n, N)), np.zeros((N, self.n_c), bool)
        for i in range(N):
            code, res = self.solver.solve(U[:, i], X[:, i], self.sim)
            if code:
                raise OBCError(f"OccBin solver: error {code}", "no_solution")
            Xn[:, i] = res.piecewise[0] - self.ob.ys
            flags[i] = [bool(res.regimes[0][c][0][0]) for c in range(self.n_c)]
        return Xn, flags

    def initial(self, draws: Draws):
        root = cov_root(self.Sigma)          # the same initial ensemble as the news transition at order 1
        X = self.ob.P[:, self.sv] @ (self._root0 @ draws.initial(self.sv.size)) + self.ob.Q @ (root @ draws.burnin(0, self.n_exo))
        if self.initial_scale != 1:
            X = self.initial_scale * X
        if self.shift is not None:
            X = X.copy()
            X[self.sv] += self.shift[self.sv, None]
        for t in range(self.nburn_obc):
            Xn, failed = self.step(X, root @ draws.burnin(1 + t, self.n_exo))
            X = _replace_failed(Xn, failed) if failed is not None and failed.any() else Xn
        return X


def _replace_failed(X, failed):
    ok = np.flatnonzero(~failed)
    if not ok.size:
        raise EnKFError("no member of the ensemble has a solution", "solve_failure")
    bad = np.flatnonzero(failed)
    X[:, bad] = X[:, ok[np.arange(bad.size) % ok.size]]
    return X


def _clip_members(X, rows, c):
    """Outlying members are pulled towards the mean: the whole carried state of a member is scaled towards the ensemble
    mean (so linear identities survive) until no observable is further than ``c`` robust standard deviations from the
    median.  The robust standard deviation is the 2.5% - 97.5% range divided by 3.92: a few extreme members do not move
    it, while a sizeable minority off a bound (where a median absolute deviation would be near zero) does."""
    Y = X[rows]
    lo, med, hi = np.percentile(Y, [2.5, 50.0, 97.5], axis=1)
    scale = (hi - lo) / 3.92
    ok = scale > 1e-12 * np.maximum(1.0, np.abs(med))
    if not ok.any():
        return X
    d = (np.abs(Y[ok] - med[ok, None]) / scale[ok, None]).max(axis=0)
    if not np.any(d > c):
        return X
    lam = np.minimum(1.0, c / np.maximum(d, c))
    mean = X.mean(axis=1, keepdims=True)
    return mean + lam * (X - mean)


# ------------------------------------------------------------------------------------------------------ filter
@dataclass
class EnKFResult:
    LIK: float                              # minus the log likelihood after the presample
    lik: np.ndarray                         # minus the log density of each period (0 where nothing is observed)
    predicted: np.ndarray                   # (T, dim) forecast means of the carried state
    filtered: np.ndarray                    # (T, dim) means after the update
    failed_members: int = 0                 # members whose solve failed, summed over periods
    failed_periods: list = field(default_factory=list)          # [(period, members)]
    min_eig: float = np.inf                 # smallest eigenvalue of the correlation matrix of the innovation covariance
    near_singular: list = field(default_factory=list)           # periods with that eigenvalue below 1e-8
    max_mahalanobis: float = 0.0            # largest v' S^-1 v / number observed
    binding_share: np.ndarray = None        # (T, n_c) share of members at the bound (forecast)
    last_error: str = ""
    store: dict = None                      # ensembles for the smoother
    route: str = ""                         # which code ran: "compiled" or "Python: <why>"

    @property
    def log_likelihood(self):
        return -self.LIK


class _Lean(EnKFResult):
    """The result of a run for the likelihood only: the means of the carried state come from a second run when they are asked for."""
    _again = _means = None

    def _get(self, k):
        if self._means is None:
            res = self._again()
            self._means = res.predicted, res.filtered
        return self._means[k]

    predicted = property(lambda self: self._get(0), lambda self, v: None)
    filtered = property(lambda self: self._get(1), lambda self, v: None)


def _error_text(self):
    if callable(self.__dict__["_error"]):
        self._error = self._error()
    return self._error


#: a function here is called when the text is read (what a member without a solution lacks is worked out then)
EnKFResult.last_error = property(_error_text, lambda self, v: setattr(self, "_error", v))
EnKFResult.__getstate__ = lambda self: dict(self.__dict__, _error=self.last_error)


_LOG2PI = float(np.log(2 * np.pi))


def _log_c(k, v):
    return -0.5 * k * v * np.log(2.0) - 0.25 * k * (k - 1) * np.log(np.pi) - gammaln(0.5 * (v - np.arange(k))).sum()


def _unbiased_logpdf(v, W, N):
    """Ghurye and Olkin (1969) unbiased estimator of N(y; mu, Sigma) from N draws: ``v = y - mean``, ``W`` the centred
    draws (p, N).  None if the estimate is zero (or N is too small)."""
    p = v.size
    if N <= p + 3:
        return None
    M = W @ W.T
    s1, ld1 = np.linalg.slogdet(M)
    s2, ld2 = np.linalg.slogdet(M - np.outer(v, v) / (1 - 1.0 / N))
    try:
        np.linalg.cholesky(M - np.outer(v, v) / (1 - 1.0 / N))
    except np.linalg.LinAlgError:
        return None
    if s1 <= 0 or s2 <= 0:
        return None
    return float(-0.5 * p * _LOG2PI + _log_c(p, N - 2) - _log_c(p, N - 1) - 0.5 * p * np.log1p(-1.0 / N)
                 - 0.5 * (N - p - 2) * ld1 + 0.5 * (N - p - 3) * ld2)


def enkf_filter(trans, Y, H, Sigma_e, s: dict, *, draws: Draws = None, presample=0, store=False, injected=None,
                obs_rows=None, singular_tol=1e-13, path=None, means=True):
    """The ensemble Kalman filter.

    ``Y`` (p, T): data in deviations, NaN = missing.  ``H`` (p, p): measurement-error covariance (may be zero).
    ``s``: :func:`settings`.  ``presample``: periods left out of the likelihood.  ``injected``: dict ``initial``
    (dim, N), ``shocks`` (T, n_exo, N), ``perturbations`` (T, p, N), used instead of the filter's own draws (tests).  ``path``:
    ``[(trans, Sigma_e)]`` of every period (heteroskedastic_filter); the initial ensemble is that of ``trans``.  ``means=False``: the
    likelihood is enough (``predicted`` and ``filtered`` are then computed when they are read)."""
    Y = np.atleast_2d(np.asarray(Y, float))
    p, T = Y.shape
    H = np.asarray(H, float)
    draws = draws or _draws_of(s)
    injected = injected or {}
    rows = np.asarray(trans.obs_rows if obs_rows is None else obs_rows, int)
    rootQ, rootH = cov_root(Sigma_e), cov_root(H)
    n_exo = rootQ.shape[0]
    same = path is None or all(x[0] is trans for x in path)                   # one model, at most the shocks' variances change
    if (isinstance(trans, EngineTransition) and same and not injected and singular_tol == 1e-13 and s["update"] == "sqrt"
            and s["density"] == "gaussian" and not s["clip"] > 0 and not s["unbiased"] and not s["rotation"]):
        res = _compiled_filter(trans, Y, H, rootQ if path is None else _roots(path), s, draws, rows, presample, store, means)
        if res is not None:
            res.route = "compiled"
            if type(res) is _Lean:
                res._again = lambda: enkf_filter(trans, Y, H, Sigma_e, s, draws=draws, presample=presample, obs_rows=obs_rows, path=path)
            return res
    why = _why_python(trans, s, same, injected)
    lean = (not means and not store and not injected and s["density"] == "gaussian" and s["update"] == "sqrt" and not s["unbiased"]
            and _rl.regroup() and type(trans) is SecondOrderTransition
            and rows.size > 0 and rows.min() >= 2 * trans.n and all(type(x[0]) is SecondOrderTransition for x in path or ()))
    if lean:
        full, kept_path = trans, path
        trans, every = _LeanSecondOrder(trans, rows), rows
        if path is not None:
            made = {id(x[0]): _LeanSecondOrder(x[0], rows) for x in path}
            pairs = {id(x): (made[id(x[0])], x[1]) for x in path}
            path = [pairs[id(x)] for x in path]
        rows = trans.obs_rows
    X = np.array(injected["initial"], float) if "initial" in injected else trans.initial(draws)
    N = X.shape[1]
    max_failed = int(np.floor(s["max_failures"] * N + 1e-9))
    if hasattr(trans, "max_failed"):
        trans.max_failed = max_failed
    dim = X.shape[0]
    lik = np.zeros(T)
    res = (_Lean if lean else EnKFResult)(0.0, lik, np.empty((T, dim)), np.empty((T, dim)))
    res.route = "Python: " + why
    if lean:
        res._again = lambda: enkf_filter(full, Y, H, Sigma_e, s, draws=draws, presample=presample, obs_rows=every, singular_tol=singular_tol, path=kept_path)
    share = np.zeros((T, getattr(trans, "n_c", 0)))
    st = dict(initial=X.copy(), prior=np.empty((T, dim, N)), post=np.empty((T, dim, N)),
              shocks_prior=np.empty((T, n_exo, N)), shocks=np.empty((T, n_exo, N))) if store else None
    guide = own = None                               # density='importance': the members whose mean is the first period's density
    if s["density"] == "importance" and s.get("guided_start", True) and "initial" not in injected:
        guide, own = _density_start(trans, draws, Y, H, rows, None if path is None else [x[1] for x in path])
    Ut = np.zeros((n_exo, N))                          # last period's shocks (updated), for the orthogonal draws
    current = None
    for t in range(T):
        if path is not None and path[t] is not current:
            current = path[t]
            trans, rootQ = current[0], cov_root(current[1])
        zu, ze = draws.period(t, n_exo, p)
        if s["orthogonal"] and "shocks" not in injected:
            A = trans.state_of(X) if hasattr(trans, "state_of") else X
            V = _basis(np.vstack([A - A.mean(axis=1, keepdims=True), Ut - Ut.mean(axis=1, keepdims=True)]))
            zu = _orthogonalise(zu, V)
        U = np.asarray(injected["shocks"][t], float) if "shocks" in injected else rootQ @ zu
        o = np.flatnonzero(np.isfinite(Y[:, t]))
        lp_is = None
        if s["density"] == "importance" and o.size:
            Ho = H[np.ix_(o, o)]
            try:
                np.linalg.cholesky(Ho)
            except np.linalg.LinAlgError:
                raise EnKFError("obc_enkf_density = 'importance' needs measurement error on every observed series",
                                "density", t + 1) from None
            Xd, lwd, total = (X, None, 0.0) if guide is None else guide
            lp_is = total + _importance_logpdf(trans, Xd, Y[o, t], rows[o], Ho, rootQ,
                                               draws.proposal(t, _shock_basis(rootQ).shape[1]), logw=lwd)
            guide = None
        elif guide is not None:                           # nothing observed yet
            Xd, lost = trans.step(guide[0], rootQ @ own.period(t, n_exo, 0)[0])
            guide = Xd, guide[1] if lost is None else np.where(lost, -np.inf, guide[1]), guide[2]
        X, failed = trans.step(X, U)
        if failed is not None and failed.any():
            nf = int(failed.sum())
            if nf > max_failed:
                raise EnKFError(f"period {t + 1}: the solver failed for more than {max_failed} of {N} members "
                                f"(obc_enkf_max_failures = {s['max_failures']:g}); last error: {trans.last_error}",
                                "solve_failure", t + 1)
            res.failed_members += nf
            res.failed_periods.append((t + 1, nf))
            X = _replace_failed(X, failed)
        if s["clip"] > 0:
            X = _clip_members(X, rows, s["clip"])
        if share.shape[1]:
            share[t] = trans.binding.mean(axis=0)
        mean = X.mean(axis=1)
        if not np.all(np.isfinite(mean)):
            raise EnKFError(f"period {t + 1}: the ensemble is not finite (explosive simulation)", "not_finite", t + 1)
        if not lean:
            res.predicted[t] = mean
        if store:
            st["prior"][t] = X
            st["shocks_prior"][t] = U
        if "perturbations" in injected:
            E = np.asarray(injected["perturbations"][t], float)
        else:
            if s["orthogonal"] and np.any(H) and (s["update"] == "perturbed" or s["unbiased"]):
                ze = _orthogonalise(ze, _basis(np.vstack([X - mean[:, None], U - U.mean(axis=1, keepdims=True)])))
            E = rootH @ ze
        Ut = U
        if o.size:
            Yf = X[rows[o]]
            ym = mean[rows[o]]
            Z = Yf - ym[:, None]
            Ho = H[np.ix_(o, o)]
            S = Z @ Z.T / (N - 1) + Ho
            v = Y[o, t] - ym
            d = np.sqrt(np.diag(S))
            scale_y = np.maximum(np.abs(ym), 1.0)
            if np.any(d <= 1e-13 * scale_y):
                raise EnKFError(f"period {t + 1}: the forecast ensemble of observable {int(o[np.argmin(d / scale_y)]) + 1} has no "
                                "spread and no measurement error (a variable pinned at its bound, or no shock moves it): add "
                                "measurement error", "singular", t + 1)
            w, V = np.linalg.eigh(S / np.outer(d, d))
            res.min_eig = min(res.min_eig, float(w[0]))
            if w[0] < 1e-8:
                res.near_singular.append(t + 1)
            if w[0] < singular_tol:
                raise EnKFError(f"period {t + 1}: the forecast covariance of the observables is singular (smallest eigenvalue "
                                f"of the correlation matrix {w[0]:.1e}): more observables than sources of variation; add "
                                "measurement error", "singular", t + 1)
            Li = (V / np.sqrt(w)).T / d                       # Li' Li = S^-1
            a = Li @ v
            maha = float(a @ a)
            res.max_mahalanobis = max(res.max_mahalanobis, maha / o.size)
            logdet = float(np.log(w).sum() + 2 * np.log(d).sum())
            lp = -0.5 * (o.size * _LOG2PI + logdet + maha)
            if s["unbiased"]:
                W = Z
                if np.any(Ho):
                    W = Z + E[o]
                    W = W - W.mean(axis=1, keepdims=True)
                lp = _unbiased_logpdf(v, W, N)
                if lp is None:
                    raise EnKFError(f"period {t + 1}: the unbiased density estimate is zero (the observation is outside the "
                                    "ensemble's range): use obc_enkf_unbiased = false or more members", "unbiased_zero", t + 1)
            lik[t] = -(lp if lp_is is None else lp_is)
            # ---- update: every carried row (and the shocks, for the smoother) by the same linear map
            G = X - mean[:, None]
            Gu = U - U.mean(axis=1, keepdims=True)
            ZL = Li @ Z                                        # whitened observation anomalies (q, N)
            if s["update"] == "perturbed":
                innov = Li @ (Y[o, t][:, None] - Yf - E[o])                          # (q, N)
                X = X + (G @ ZL.T) @ innov / (N - 1)
                Ut = U + (Gu @ ZL.T) @ innov / (N - 1)
            else:
                b = ZL.T @ a / (N - 1)                        # (N,) mean shift in member space
                if lean:                                      # the same symmetric map from the product with q rows: Vt'*c*Vt = ZL'*M*ZL
                    s2, E_ = np.linalg.eigh(ZL @ ZL.T / (N - 1))
                    root = np.sqrt(np.where(1.0 - s2 < 1e-12, 0.0, 1.0 - s2))
                    M = (E_ * (-1.0 / (1.0 + root))) @ E_.T / (N - 1)
                    X = (mean + G @ b)[:, None] + G + ((G @ ZL.T) @ M) @ ZL
                    Ut = (U.mean(axis=1) + Gu @ b)[:, None] + Gu + ((Gu @ ZL.T) @ M) @ ZL
                    if s["rotation"]:
                        X, Ut = _rotated(X, Ut, draws)
                    continue
                _u, sv, Vt = np.linalg.svd(ZL / np.sqrt(N - 1), full_matrices=False)
                c = np.sqrt(np.maximum(1.0 - sv * sv, 0.0)) - 1.0
                c[1.0 - sv * sv < 1e-12] = -1.0               # exactly observed direction: no spread left
                G2 = G + ((G @ Vt.T) * c) @ Vt
                X = (mean + G @ b)[:, None] + G2
                Ut = (U.mean(axis=1) + Gu @ b)[:, None] + Gu + ((Gu @ Vt.T) * c) @ Vt
        if s["rotation"]:
            X, Ut = _rotated(X, Ut, draws)
        if not lean:
            res.filtered[t] = X.mean(axis=1)
        if store:
            st["post"][t] = X
            st["shocks"][t] = Ut
    if res.failed_members:
        res.last_error = lambda: trans.last_error
    res.LIK = float(lik[presample:].sum())
    if not np.isfinite(res.LIK):
        raise EnKFError("the likelihood is NaN or Inf", "not_finite")
    res.binding_share = share if share.shape[1] else None
    res.store = st
    return res


def _rotated(X, Ut, draws):
    Om = draws.rotation()
    m, mu = X.mean(axis=1), Ut.mean(axis=1)
    return m[:, None] + (X - m[:, None]) @ Om, mu[:, None] + (Ut - mu[:, None]) @ Om


def _roots(path):
    """The symmetric roots (T, n_exo, n_exo) of the periods' shock covariance matrices."""
    made = {}
    for x in path:
        if id(x) not in made:
            made[id(x)] = cov_root(x[1])
    return np.array([made[id(x)] for x in path])


def _why_python(trans, s, same, injected) -> str:
    """Why ``enkf_filter`` does not run ``enkf_kernel``."""
    if type(trans) is OccbinTransition:
        return "obc_method = 'occbin' solves every member separately"
    if not isinstance(trans, EngineTransition):
        return "there is no compiled filter for a model without constraints"
    from .obc_kernel import off
    if not _rl.regroup():
        return off()
    left = [text for text, on in (("enkf_update = 'perturbed'", s["update"] != "sqrt"), (f"enkf_density = '{s['density']}'", s["density"] != "gaussian"),
                                  (f"enkf_clip = {s['clip']:g}", s["clip"] > 0), ("enkf_unbiased is on", s["unbiased"]), ("enkf_rotation is on", s["rotation"]),
                                  ("the decision rules change between periods", not same), ("random numbers from outside", bool(injected))) if on]
    if left:
        return "obc_" * left[0].startswith("enkf_") + left[0]
    return getattr(trans, "declined", "") or "the observed series are not among the variables that it follows"


def _compiled_filter(trans, Y, H, rootQ, s, draws, rows, presample, store, means):
    """``enkf_filter`` through ``enkf_kernel``, or None."""
    from . import enkf_kernel as _ek
    first = trans.dim - trans.n                          # the observed rows are rows of the total
    if not _rl.regroup() or rows.min(initial=first) < first:
        return None
    trans.max_failed = int(np.floor(s["max_failures"] * draws.N + 1e-9))
    got = _ek.run(trans, Y, H, rootQ, s, draws, rows - first, means or store, store)
    if got is None:
        return None
    low, maha = got["stats"].T
    lik, seen = got["lik"], np.isfinite(low)
    res = EnKFResult(0.0, lik, got["predicted"], got["filtered"]) if means or store else _Lean(0.0, lik, None, None)
    res.LIK = float(lik[presample:].sum())
    if not np.isfinite(res.LIK):
        raise EnKFError("the likelihood is NaN or Inf", "not_finite")
    res.failed_periods, res.failed_members, res.last_error = got["failed"], sum(k for _, k in got["failed"]), got["last_error"]
    res.min_eig, res.max_mahalanobis = float(low[seen].min(initial=np.inf)), float(maha[seen].max(initial=0.0))
    res.near_singular = (np.flatnonzero(low < 1e-8) + 1).tolist()
    res.binding_share = got["share"] if got["share"].shape[1] else None
    if store:
        res.store = {k: got[k] for k in ("initial", "prior", "post", "shocks_prior", "shocks")}
    return res


def enkf_smoother(res: EnKFResult, rcond=1e-9):
    """Ensemble Rauch-Tung-Striebel pass on the stored ensembles of :func:`enkf_filter` (``store=True``): smoothed
    carried states (T, dim, N), smoothed shocks (T, n_exo, N) and the smoothed period-0 ensemble (dim, N).  The shocks of
    period t are carried with the period-t state, so they are smoothed by the same regression."""
    st = res.store
    if st is None:
        raise ValueError("enkf_smoother needs enkf_filter(store=True)")
    post, prior, shocks = st["post"], st["prior"], st["shocks"]
    T, dim, N = post.shape
    Xs, Us = post.copy(), shocks.copy()
    X0 = st["initial"].copy()
    for t in range(T - 2, -2, -1):
        Af = prior[t + 1] - prior[t + 1].mean(axis=1, keepdims=True)
        D = (Xs[t + 1] if t + 1 < T else post[t + 1]) - prior[t + 1]
        sd = np.sqrt((Af * Af).mean(axis=1))
        keep = sd > 1e-12 * max(1.0, float(sd.max()))
        U_, sv, Vt = np.linalg.svd(Af[keep] / sd[keep, None], full_matrices=False)
        r = sv > rcond * sv[0] if sv.size else sv > 0
        W = (U_[:, r].T @ (D[keep] / sd[keep, None])) / sv[r, None]          # Af^+ D = Vt[r]' W
        base = post[t] if t >= 0 else st["initial"]
        A = base - base.mean(axis=1, keepdims=True)
        if t >= 0:
            Xs[t] = base + (A @ Vt[r].T) @ W
            Us[t] = shocks[t] + ((shocks[t] - shocks[t].mean(axis=1, keepdims=True)) @ Vt[r].T) @ W
        else:
            X0 = base + (A @ Vt[r].T) @ W
    return Xs, Us, X0


# ------------------------------------------------------------------------------------------------ particle filter
def particle_filter(trans, Y, H, Sigma_e, particles=20000, seed=0, presample=0, chunk=5000, obs_rows=None,
                    initial_settings=None, proposal="bootstrap", defensive=0.1, scale=1.2, newton=4, return_lik=False,
                    guided_start=True, Qs=None):
    """Particle filter (systematic resampling) on the same transition: the reference of the checks and a
    diagnostic for the ensemble filter.  Needs measurement error on every observed series.  Returns (log likelihood,
    filtered means (T, dim), smallest effective sample size).

    ``proposal='bootstrap'``: shocks from their distribution (collapses when the measurement error is small).
    ``guided_start`` (with ``'guided'``): the start of ``obc_pf._guided_start``, chosen with the first data in view.
    ``'guided'``: for each particle, ``newton`` Gauss-Newton steps (finite-difference Jacobian of the observables with
    respect to the shocks) find the shocks that explain the period's data, and shocks are drawn around them, mixed with
    a share ``defensive`` of draws from the shock distribution; the weights correct for the proposal exactly, so the
    likelihood estimate stays unbiased.  Two steps are too few where the bound starts to bind (errors up to 60 log points at
    3,000 particles on nk_occ.mod); four are enough there (docs/OBC_PARTICLE.md).  Costs about ``newton * (n_exo + 1) + 2`` transitions per particle.
    ``Qs``: the shocks' covariance matrix of every period (heteroskedastic_filter); ``Sigma_e`` is then that of the time before the sample."""
    Y = np.atleast_2d(np.asarray(Y, float))
    p, T = Y.shape
    H = np.asarray(H, float)
    rows = np.asarray(trans.obs_rows if obs_rows is None else obs_rows, int)
    rng = np.random.default_rng(seed)
    rootQ = cov_root(Sigma_e)
    s = dict(DEFAULTS, members=particles, draws="random", moment_matching=False, seed=seed, **(initial_settings or {}))
    draws = Draws(s)
    start = None
    if proposal == "guided" and guided_start:
        from .obc_pf import _guided_start
        start = _guided_start(trans, draws, Y, H, rows, defensive, Qs=Qs)
    X = trans.initial(draws) if start is None else start[0]
    draws._cache.clear()
    N = particles
    if hasattr(trans, "max_failed"):
        trans.max_failed = N
    ll, ess_min = 0.0, float(N)
    per = np.zeros(T)
    means = np.empty((T, X.shape[0]))
    w = None
    for t in range(T):
        o = np.flatnonzero(np.isfinite(Y[:, t]))
        if Qs is not None:
            rootQ = cov_root(Qs[t])
        ne = rootQ.shape[0]
        lq = 0.0
        if proposal == "guided" and o.size:
            U, lq = _guided(trans, X, Y[o, t], rows[o], H[np.ix_(o, o)], rootQ, rng, defensive, scale, newton, chunk)
        else:
            U = rootQ @ rng.standard_normal((ne, N))
        Xn = np.empty_like(X)
        alive = np.ones(N, bool)
        for a in range(0, N, chunk):
            Xn[:, a:a + chunk], failed = trans.step(X[:, a:a + chunk], U[:, a:a + chunk])
            if failed is not None:
                alive[a:a + chunk] = ~failed
        X = Xn
        u0 = rng.random()
        lw = np.zeros(N)
        if o.size:
            L = np.linalg.cholesky(H[np.ix_(o, o)])
            e = np.linalg.solve(L, Y[o, t][:, None] - X[rows[o]])
            lw = -0.5 * ((e * e).sum(axis=0) + o.size * _LOG2PI) - np.log(np.diag(L)).sum() + lq
        lw[~alive] = -np.inf
        if start is not None:                              # the weights of the start: kept, without resampling, until there are data
            lw = lw + start[1] + np.log(N)
            if not o.size:
                w = np.exp(start[1])
                means[t], start = X @ w, (None, lw - np.log(N), start[2])
                continue
            lw, start = lw + start[2], None
        mx = lw.max()
        if not np.isfinite(mx):
            return -np.inf, means, 0.0
        w = np.exp(lw - mx)
        if t >= presample and o.size:
            ll += mx + np.log(w.mean())
        per[t] = mx + np.log(w.mean())
        w /= w.sum()
        means[t] = X @ w
        ess_min = min(ess_min, float(1.0 / (w @ w)))
        idx = np.minimum(np.searchsorted(np.cumsum(w), (u0 + np.arange(N)) / N), N - 1)
        X = X[:, idx]
    return (float(ll), means, ess_min, per) if return_lik else (float(ll), means, ess_min)


def _guided(trans, X, y, rows, H, rootQ, rng, defensive, scale, newton, chunk, fixed=None):
    """Shocks (n_exo, N) from the guided proposal and log p(u) - log q(u) (N,).  The shocks are written u = rootQ z with
    z standard normal (shocks without variance stay zero)."""
    N, p = X.shape[1], y.size
    B = _shock_basis(rootQ)                                     # u = B z
    k = B.shape[1]
    Hi = np.linalg.inv(H)

    fast = _compiled_observables(trans, X, rows, B)

    def obs(z):
        U = B @ z
        if fast is not None:
            out, ok = fast.observe(z)
            left = np.flatnonzero(~ok)
            if left.size <= trans.max_failed:
                if left.size:                                   # the complete solver decides
                    out[:, left] = trans.step(X[:, left], U[:, left])[0][rows]
                return out                                      # (with more failures `step` gives up members that have a solution: below)
        out = np.empty((p, N))
        for a in range(0, N, chunk):
            out[:, a:a + chunk] = trans.step(X[:, a:a + chunk], U[:, a:a + chunk])[0][rows]
        return out

    m = np.zeros((k, N))
    step = 1e-4
    for _ in range(newton):
        h0 = obs(m)
        J = np.empty((N, p, k))
        for i in range(k):
            d = np.zeros((k, 1))
            d[i] = step
            J[:, :, i] = ((obs(m + d) - h0) / step).T
        A = np.eye(k) + np.einsum("npi,pq,nqj->nij", J, Hi, J, optimize=True)
        g = np.einsum("npi,pq,qn->ni", J, Hi, y[:, None] - h0, optimize=True) - m.T
        m = m + np.linalg.solve(A, g[:, :, None])[:, :, 0].T
    L = np.linalg.cholesky(np.linalg.inv(A)) * scale            # (N, k, k)
    if fixed is None:
        eta, chi, un = rng.standard_normal((k, N)), rng.chisquare(_DOF, N) / _DOF, rng.random(N)
    else:
        eta, chi, un = fixed
    prior = un < defensive
    z = m + np.einsum("nij,jn->in", L, eta / np.sqrt(chi), optimize=True)       # multivariate Student around m
    z[:, prior] = eta[:, prior]
    lp = -0.5 * (z * z).sum(axis=0) - 0.5 * k * _LOG2PI
    e = np.linalg.solve(L, (z - m).T[:, :, None])[:, :, 0]
    lg = (gammaln(0.5 * (_DOF + k)) - gammaln(0.5 * _DOF) - 0.5 * k * np.log(_DOF * np.pi)
          - np.log(np.abs(np.diagonal(L, axis1=1, axis2=2))).sum(axis=1)
          - 0.5 * (_DOF + k) * np.log1p((e * e).sum(axis=1) / _DOF))
    lq = np.logaddexp(np.log1p(-defensive) + lg, np.log(defensive) + lp) if defensive > 0 else lg
    return B @ z, lp - lq


def _compiled_observables(trans, X, rows, B):
    """The observables of the members ``X`` as functions of the shocks (``obc_kernel.Search``), or None."""
    h = getattr(trans, "h", None)
    if not _rl.regroup() or h is None or not isinstance(trans, EngineTransition) or trans.n_c != 1 or h.order > 2 or h.cubature:
        return None
    from .obc_pf import _Local
    kept = trans.__dict__.setdefault("_locals", {})
    key = (tuple(rows.tolist()), B.tobytes())
    loc = kept.get(key)
    if loc is None:
        loc = kept[key] = _Local(trans, rows, B)
        loc.tr = weakref.proxy(trans)                                    # (trans keeps it)
    loc.prepare(X)
    return loc.search


def _shock_basis(rootQ):
    w, V = np.linalg.eigh(rootQ @ rootQ.T)
    k = int((w > 1e-14 * max(w.max(), 1e-300)).sum())
    return V[:, -k:] * np.sqrt(w[-k:])


def _density_start(trans, draws, Y, H, rows, Qs=None):
    """((members, log weights, log of their sum), their draws) for the first period's density, or (None, None).
    They are drawn with these data in view (``obc_pf._guided_start``), independently of the ensemble, which stays a sample from the
    unconditional distribution: the Gaussian update needs that, a mean over its few members near the data does not work."""
    from .obc_pf import _guided_start
    own = draws.__dict__.get("_density_draws")
    if own is None:
        own = draws._density_draws = Draws(dict(draws.s, draws="random", moment_matching=False, seed=draws.s["seed"] + 7919))
    got = _guided_start(trans, own, Y, H, rows, 0.1, Qs=Qs)
    return (None, None) if got is None else (got, own)


def _importance_logpdf(trans, X, y, rows, H, rootQ, fixed, chunk=5000, logw=None):
    """log of the period's predictive density given the members ``X`` of the previous period, by importance sampling of
    the shocks (one draw per member): mean over members of N(y; h(x_i, u_i), H) p(u_i) / q_i(u_i)."""
    U, lq = _guided(trans, X, y, rows, H, rootQ, None, 0.1, 1.2, 4, chunk, fixed=fixed)
    Xn, failed = trans.step(X, U)
    L = np.linalg.cholesky(H)
    e = np.linalg.solve(L, y[:, None] - Xn[rows])
    lw = -0.5 * ((e * e).sum(axis=0) + y.size * _LOG2PI) - np.log(np.diag(L)).sum() + lq
    if failed is not None:
        lw[failed] = -np.inf
    if logw is not None:                                       # normalised log weights of the members
        lw = lw + logw + np.log(lw.size)
    mx = lw.max()
    if not np.isfinite(mx):
        raise EnKFError("the importance-sampling density is zero", "density")
    return float(mx + np.log(np.exp(lw - mx).mean()))
