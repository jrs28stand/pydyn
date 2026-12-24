# This file is part of pydyn.
#
# It follows matlab/+bvar/{density,forecast,irf,toolbox}.m and matlab/distributions/{rand_inverse_wishart,rand_matrix_normal}.m of
# Dynare 7.2 (Copyright (C) 2003-2007 Christopher Sims, Copyright (C) 2007-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Bayesian VARs a la Sims: the numbers of Dynare's toolbox ``matlab/+bvar``.

==============================  ==============================================================================
here                            m-file
==============================  ==============================================================================
``dummy_observations``          ``varprior`` in ``toolbox.m`` (the Minnesota prior and the prior on the variances)
``regression``                  ``rfvar3`` in ``toolbox.m`` (OLS with the "unit root" dummy observations)
``posterior``                   ``toolbox.m``, from the data matrix on
``log_density``                 ``density.m`` with ``matrictint`` and ``ggammaln``
``rand_inverse_wishart``        ``rand_inverse_wishart.m``
``rand_matrix_normal``          ``rand_matrix_normal.m``
``forecast_draws``              the loop of ``forecast.m``
``rmse``                        the root mean squared errors of ``forecast.m``
``irf_draws``                   the loop of ``irf.m``
``moments_of_draws``            the means, medians, variances and bounds of ``forecast.m`` and ``irf.m``
==============================  ==============================================================================

``draws`` arguments: ``rng`` with ``randn(shape)`` (:class:`pydyn.octave_rng.OctaveRandom`; the numbers are drawn in Dynare's order
in both modes).  In Octave mode every product, factorisation and sum is Octave's (:mod:`pydyn.reflapack`); otherwise all the draws are
computed at once with numpy.  The commands are in :mod:`pydyn.results_bvar`."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import reflapack as _rl
from .matlab import MatlabError

__all__ = ["Prior", "Posterior", "dummy_observations", "regression", "posterior", "log_density", "rand_inverse_wishart",
           "rand_matrix_normal", "forecast_draws", "rmse", "irf_draws", "moments_of_draws"]


@dataclass
class Prior:
    """``options_.bvar_prior_*``."""
    tau: float = 3.0
    decay: float = 0.5
    lambda_: float = 5.0
    mu: float = 2.0
    omega: int = 1
    flat: float = 0.0
    train: int = 0


@dataclass
class Posterior:
    """``posterior`` and ``prior`` of ``toolbox.m``: degrees of freedom and scale of the inverse Wishart, ``inv(X'X)``, coefficients."""
    df: float
    S: np.ndarray
    XXi: np.ndarray
    PhiHat: np.ndarray


# ------------------------------------------------------------------------------------------------ Octave's or numpy's operators
def _mul(a, b, ta=False, tb=False, same=False):
    if _rl.exact():
        return _rl.mtimes(a, b, ta=ta, tb=tb, same=same)
    return (a.T if ta else a) @ (b.T if tb else b)


def _sum(a):
    """``sum`` along the first dimension, from the first element on in Octave mode."""
    return np.cumsum(a, axis=0)[-1] if _rl.exact() and len(a) else a.sum(axis=0)


def _mean(a):
    return _sum(a) / a.shape[0]


def _svd(X):
    """``[U, s, V] = svd(X, 0)``."""
    if not np.isfinite(X).all():
        raise MatlabError("svd: cannot take SVD of matrix containing Inf or NaN values")
    U, s, Vt = _rl.svd_econ(X) if _rl.exact() else np.linalg.svd(X, full_matrices=False)
    return U, s, Vt.T


def _chol(A, what="chol: input matrix must be positive definite"):
    """``chol(A)``: the upper factor."""
    if _rl.exact():
        R, p = _rl.chol(A)
        if p:
            raise MatlabError(what)
        return R
    try:
        return np.linalg.cholesky(A).T
    except np.linalg.LinAlgError:
        raise MatlabError(what) from None


def _inv(A):
    return _rl.inv(A) if _rl.exact() else np.linalg.inv(A)


# ============================================================================================================== toolbox.m
def dummy_observations(ny, nx, nlags, tau, decay, sig, omega):
    """``[ydum, xdum, breaks] = varprior(...)``: blocks of ``nlags + 1`` rows, one per variable and lag (the Minnesota prior), then
    ``omega`` times one per variable (the prior on the variances)."""
    n = nlags + 1
    block = np.zeros((n, ny, nlags, ny))
    D = np.diag(sig)
    for il in range(1, nlags + 1):
        block[il, :, il - 1, :] = _power(il, decay) * D
    block[0, :, 0, :] = D
    y = tau * block.reshape((n, ny, nlags * ny), order="F")[::-1]
    blocks = [y[:, :, j] for j in range(y.shape[2])]
    if omega > 0:
        for _ in range(int(omega)):
            for j in range(ny):
                b = np.zeros((n, ny))
                b[-1] = D[:, j]
                blocks.append(b)
    ydum = np.vstack(blocks)
    return ydum, np.zeros((len(ydum), nx)), n * np.arange(1, len(blocks))


def _power(x, y):
    if _rl.exact():
        from .octave_specfun import _pow
        return _pow(x, y)
    return float(x) ** float(y)


def regression(ydata, nlags, xdata, breaks, lambda_, mu):
    """``var = rfvar3(...)``: ``(B, u, inv(X'X))`` of the regression on ``nlags`` lags and ``xdata``; ``breaks``: the numbers of rows after
    which a new sample starts (its first ``nlags`` rows are initial conditions only)."""
    T, ny = ydata.shape
    nx = xdata.shape[1]
    ends = np.concatenate([[0], np.asarray(breaks, int), [T]])
    smpl = np.concatenate([np.arange(a + nlags, b) for a, b in zip(ends[:-1], ends[1:])] or [np.zeros(0, int)]).astype(int)
    X = np.hstack([ydata[smpl - j] for j in range(1, nlags + 1)] + [xdata[smpl]])
    y = ydata[smpl]
    if lambda_ != 0 or mu > 0:
        ybar, xbar = _mean(ydata[:nlags]), _mean(xdata[:nlags])
        if lambda_ != 0:
            lam = abs(lambda_)
            X = np.vstack([X, lam * np.concatenate([np.tile(ybar, nlags), xbar if lambda_ > 0 else np.zeros(nx)])])
            y = np.vstack([y, lam * ybar])
        if mu > 0:
            X = np.vstack([X, np.hstack([np.tile(np.diag(ybar), nlags), np.zeros((ny, nx))]) * mu])
            y = np.vstack([y, mu * np.diag(ybar)])
    if X.shape[0] < X.shape[1]:                       # svd(X,0) of a wide matrix gives a square V
        raise MatlabError(f"product: nonconformant arguments (op1 is {X.shape[1]}x{X.shape[1]}, op2 is {X.shape[1]}x{X.shape[0]})")
    U, d, V = _svd(X)
    with np.errstate(divide="ignore", invalid="ignore"):
        W = V * (1.0 / d)[None, :]
    B = _mul(_mul(W, U, tb=True), y)
    return B, y - _mul(X, B), _mul(W, W, tb=True, same=True)


def posterior(data, first_obs, nobs, nlags, prior, presample=0, constant=True, prefilter=False):
    """``toolbox.m`` from the data matrix (periods x variables, logs taken) on: ``(posterior, prior, initial values, data)``; ``data`` is the
    matrix after the prefilter."""
    data = np.array(data, float)
    train = int(prior.train)
    if first_obs + presample <= nlags:
        raise MatlabError("first_obs+presample should be > nlags (for initializing the VAR)")
    if first_obs + presample - train <= nlags:
        raise MatlabError("first_obs+presample-train should be > nlags (for initializating the VAR)")
    idx = slice(first_obs + presample - train - nlags - 1, first_obs + nobs - 1)
    if prefilter:
        data[idx] = data[idx] - _mean(data[idx])
    s = data[first_obs + presample - nlags - 1:first_obs + presample]
    c = s - _mean(s)
    sig = np.sqrt(_sum(c * c) / (len(s) - 1))
    ny = data.shape[1]
    nx = 1 if constant and not prefilter else 0
    ydum, xdum, breaks = dummy_observations(ny, nx, nlags, prior.tau, prior.decay, sig, prior.omega)
    if ny == 1 and nlags == 1 and not prior.omega > 0:
        # varprior: size(ydum) has two elements for one block
        raise MatlabError("dimy(3): out of bound 2 (dimensions are 1x2)")
    ydata = data[idx]

    def fit(rows):
        B, u, XXi = regression(np.vstack([ydata[:rows], ydum]), nlags, np.vstack([np.ones((min(rows, len(ydata)), nx)), xdum]),
                               np.concatenate([[rows], rows + breaks]), prior.lambda_, prior.mu)
        df = len(u) - ny * nlags - nx - float(prior.flat) * (ny + 1)
        return Posterior(float(df), _mul(u, u, ta=True, same=True), XXi, B)
    if train + nlags > len(ydata):
        raise MatlabError(f"{'xdata' if nx else 'ydata'}({train + nlags},_): out of bound {len(ydata)} (dimensions are {len(ydata)}x{nx or ny})")
    post, pri = fit(len(ydata)), fit(train + nlags)
    if pri.df < ny:
        raise MatlabError("Too few degrees of freedom in the inverse-Wishart part of prior distribution. You should increase training "
                          "sample size.")
    return post, pri, ydata[len(ydata) - nlags:].copy(), data


# ============================================================================================================== density.m
def _log(x):
    if _rl.exact():
        return _rl.log(np.asarray(x, float))
    return np.log(x)


def _matrix_integral(p):
    """``matrictint``: the log of the integral of the kernel of a normal-inverse-Wishart distribution."""
    k, ny = p.XXi.shape[0], p.S.shape[0]
    cx, cs = _partial_chol(p.XXi), _partial_chol(p.S)
    eps = np.finfo(float).eps
    if np.any(np.diag(cx) < 100 * eps):
        raise MatlabError("singular XXi")
    if np.any(np.diag(cs) < 100 * eps):
        raise MatlabError("singular S")
    w1 = 0.5 * k * ny * float(_log(2 * math.pi)) + ny * float(_sum(_log(np.diag(cx))))
    if p.df <= ny - 1:
        raise MatlabError("too few df in ggammaln")
    arg = 0.5 * (p.df + np.arange(0.0, -ny, -1.0))
    if _rl.exact():
        from .octave_specfun import gammaln
        lg = np.array([gammaln(v) for v in arg])
    else:
        from scipy.special import gammaln
        lg = gammaln(arg)
    w2 = (-p.df * float(_sum(_log(np.diag(cs)))) + 0.5 * p.df * ny * float(_log(2.0)) + ny * (ny - 1) * 0.25 * float(_log(math.pi))
          + float(_sum(lg)))
    return w1 + w2


def _partial_chol(A):
    """``[R, p] = chol(A)``: the factor, or its leading part where ``A`` is not positive definite."""
    if _rl.exact():
        return _rl.chol(A)[0]
    for n in range(len(A), 0, -1):
        try:
            return np.linalg.cholesky(A[:n, :n]).T
        except np.linalg.LinAlgError:
            continue
    return np.zeros((0, 0))


def log_density(post, prior):
    """The log marginal data density of the BVAR."""
    ny = post.S.shape[0]
    return _matrix_integral(post) - _matrix_integral(prior) - 0.5 * ny * (post.df - prior.df) * float(_log(2 * math.pi))


# ============================================================================================================== random matrices
def _from_square_roots(X):
    """``inv(X'X)`` by the singular value decomposition, for a matrix or a stack of matrices."""
    if X.ndim == 2:
        _, s, V = _svd(X)
        return _mul(V * (1.0 / (s * s))[None, :], V, tb=True)
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    return (np.swapaxes(Vt, 1, 2) / (s * s)[:, None, :]) @ Vt


def rand_inverse_wishart(rng, m, v, H_inv_upper_chol):
    """A draw of an ``m x m`` inverse Wishart matrix with ``v`` degrees of freedom."""
    return _from_square_roots(_mul(_randn(rng, v, m), H_inv_upper_chol))


def rand_matrix_normal(rng, n, p, M, Omega_lower_chol, Sigma_lower_chol):
    """A draw of an ``n x p`` matrix with mean ``M`` and ``vec`` covariance ``kron(Omega, Sigma)``."""
    b = _mul(np.kron(Omega_lower_chol, Sigma_lower_chol), _randn(rng, n * p, 1))
    return np.reshape(b, (n, p), order="F") + M


def _randn(rng, n, m):
    return np.asarray(rng.randn((int(n), int(m))), float).reshape(int(n), int(m))


class _Draws:
    """The posterior draws ``(Sigma_lower_chol, Phi)`` one by one (Octave mode) or all at once, with ``extra`` normal numbers after each."""

    def __init__(self, post, ny, nlags, n, rng, extra=0):
        self.k, self.ny, self.nlags, self.n = post.PhiHat.shape[0], ny, nlags, n
        self.explosive = 0
        if post.df != int(post.df):
            raise MatlabError("randn: dimensions must be integers")
        self.H = _chol(_inv(post.S))
        self.Lx = _chol(post.XXi).T.copy()
        self.post, self.rng, self.extra = post, rng, extra

    def one(self):
        """``(Sigma, its lower factor, Phi)``."""
        S = rand_inverse_wishart(self.rng, self.ny, self.post.df, self.H)
        L = _chol(S).T.copy()
        Phi = rand_matrix_normal(self.rng, self.k, self.ny, self.post.PhiHat, L, self.Lx)
        self._roots(Phi[None])
        return S, L, Phi

    def all(self):
        """``(Sigma, factors, Phi, extra)`` stacked over the draws, from the same random numbers in the same order."""
        ny, k, v = self.ny, self.k, int(self.post.df)
        a, b = v * ny, k * ny
        sigmas, factors, phis, extras = [], [], [], []
        chunk = max(1, int(4e6 // (a + b + self.extra)))
        for start in range(0, self.n, chunk):
            m = min(chunk, self.n - start)
            z = np.asarray(self.rng.randn((m * (a + b + self.extra), 1)), float).reshape(m, -1)
            X = np.swapaxes(z[:, :a].reshape(m, ny, v), 1, 2) @ self.H
            S = _from_square_roots(X)
            try:
                L = np.linalg.cholesky(S)
            except np.linalg.LinAlgError:
                raise MatlabError("chol: input matrix must be positive definite") from None
            Z = np.swapaxes(z[:, a:a + b].reshape(m, ny, k), 1, 2)
            Phi = self.Lx @ Z @ np.swapaxes(L, 1, 2) + self.post.PhiHat         # kron(L, Lx) * vec(Z) = vec(Lx Z L')
            self._roots(Phi)
            sigmas.append(S)
            factors.append(L)
            phis.append(Phi)
            extras.append(z[:, a + b:])
        return tuple(np.concatenate(x) for x in (sigmas, factors, phis, extras))

    def _roots(self, Phi):
        """Counts the draws with an eigenvalue of the companion matrix outside the unit circle."""
        ny, p = self.ny, self.nlags * self.ny
        C = np.zeros((len(Phi), p, p))
        C[:, :ny] = np.swapaxes(Phi[:, :p], 1, 2)
        C[:, ny:, :p - ny] = np.eye(p - ny)
        self.explosive += int(np.sum(np.any(np.abs(np.linalg.eigvals(C)) > 1.0000000000001, axis=1)))


# ============================================================================================================== forecast.m
def forecast_draws(post, initval, horizon, n, rng, constant=True):
    """``(sims_no_shock, sims_with_shocks, number of explosive draws)``: arrays (draws, horizon, variables) of ``n`` posterior draws."""
    nlags, ny = initval.shape
    exact = _rl.exact()
    d = _Draws(post, ny, nlags, n, rng, extra=horizon * ny)
    plain, shocked = np.empty((n, horizon, ny)), np.empty((n, horizon, ny))
    start = initval[::-1].ravel()                                        # y(t-1), y(t-2), ...
    tail = np.ones(1 if constant else 0)
    if exact:
        for i in range(n):
            _, L, Phi = d.one()
            for out, shocks in ((plain, False), (shocked, True)):
                lags = start
                for t in range(horizon):
                    x = np.concatenate([lags, tail]).reshape(1, -1)
                    if shocks:
                        e = _mul(L, _randn(rng, ny, 1)).ravel()
                    y = _mul(x, Phi).ravel()
                    if shocks:
                        y = y + e
                    lags = np.concatenate([y, lags[:-ny]])
                    out[i, t] = y
        return plain, shocked, d.explosive
    _, L, Phi, z = d.all()
    e = z.reshape(n, horizon, ny) @ np.swapaxes(L, 1, 2)
    for out, shocks in ((plain, 0.0), (shocked, e)):
        x = np.tile(np.concatenate([start, tail]), (n, 1))
        for t in range(horizon):
            y = (x[:, None, :] @ Phi)[:, 0]
            if shocks is e:
                y = y + e[:, t]
            x[:, ny:nlags * ny] = x[:, :(nlags - 1) * ny].copy()
            x[:, :ny] = y
            out[:, t] = y
    return plain, shocked, d.explosive


def rmse(PhiHat, initval, realized, constant=True):
    """The root mean squared errors of the dynamic forecast at the posterior mean over the observations after the sample."""
    lags, tail, total = initval[::-1].ravel(), np.ones(1 if constant else 0), np.zeros(realized.shape[1])
    for row in realized:
        y = _mul(np.concatenate([lags, tail]).reshape(1, -1), PhiHat).ravel()
        lags = np.concatenate([y, lags[:-len(y)]])
        e = y - row
        total = total + e * e
    return np.sqrt(total / len(realized))


# ============================================================================================================== irf.m
def irf_draws(post, ny, nlags, horizon, n, rng, identification="Cholesky", by_shock=False):
    """``(sampled_irfs, number of explosive draws)``: an array (draws, ny, ny, horizon).

    The recursion carries on the ROWS of the first response, so a row has to be the impact response of all the variables to one shock: a
    column of the lower Cholesky factor.  Dynare 7.2 starts from the factor itself (``by_shock=False``); ``by_shock=True`` transposes it."""
    kind = identification.lower()
    if kind not in ("cholesky", "squareroot"):
        raise MatlabError("Unknown identification option. Valid choices are 'Cholesky' and 'SquareRoot'.")
    p, exact = ny * nlags, _rl.exact()
    d = _Draws(post, ny, nlags, n, rng)
    out = np.empty((n, ny, ny, horizon))
    if exact:
        for i in range(n):
            S, L, Phi = d.one()
            A = L if kind == "cholesky" else _rl.sqrtm(S)
            A = A.T.copy() if by_shock else A
            lags = np.zeros((ny, p))
            out[i, :, :, 0] = lags[:, :ny] = A
            for t in range(1, horizon):
                y = _mul(lags, Phi[:p])
                lags = np.hstack([y, lags[:, :p - ny]])
                out[i, :, :, t] = y
        return out, d.explosive
    S, L, Phi, _ = d.all()
    if kind == "cholesky":
        A = L
    else:
        w, V = np.linalg.eigh(S)
        A = (V * np.sqrt(w)[:, None, :]) @ np.swapaxes(V, 1, 2)
    lags = np.zeros((n, ny, p))
    out[..., 0] = lags[:, :, :ny] = np.swapaxes(A, 1, 2) if by_shock else A
    for t in range(1, horizon):
        y = lags @ Phi[:, :p]
        lags = np.concatenate([y, lags[:, :, :p - ny]], axis=2)
        out[..., t] = y
    return out, d.explosive


# ============================================================================================================== summaries
def moments_of_draws(sims, conf_sig, replic, ddof=1, name="sims_no_shock_sort(_,_,%d)"):
    """Mean, median (Octave's ``median`` and the draw Dynare takes for it), variance and the bounds of the confidence band over the
    first dimension.  ``replic``: ``options_.bvar_replic``, by which Dynare picks the ordered draws; ``name``: the m-file's name of the
    sorted array, for the message where there are too few draws."""
    n = len(sims)
    s = np.sort(sims, axis=0)
    where = [_round((0.5 + v / 2) * replic) for v in (-conf_sig, conf_sig, 0.0)]
    for k in where:
        if k < 1:
            raise MatlabError(name % k + ": subscripts must be either integers 1 to (2^63)-1 or logicals")
        if k > n:
            raise MatlabError(name % k + f": out of bound {n}")
    m = _mean(sims)
    c = sims - m
    return {"mean": m, "median": (s[(n - 1) // 2] + s[n // 2]) / 2 if n % 2 == 0 else s[n // 2],
            "variance": _sum(c * c) / (n - ddof) if n > 1 else np.zeros_like(m), "down": s[where[0] - 1], "up": s[where[1] - 1],
            "middle": s[where[2] - 1]}


def _round(x):
    """Octave's ``round``: halves away from zero."""
    return int(math.copysign(math.floor(abs(x) + 0.5), x))
