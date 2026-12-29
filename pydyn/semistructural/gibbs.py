# This file is part of pydyn.
#
# It follows matlab/{olsgibbs, surgibbs, mh_optimal_bandwidth, kernel_density_estimate}.m and
# matlab/distributions/{rand_multivariate_normal, rand_inverse_wishart}.m of Dynare 7.2 (Copyright (C) 2010-2025 Dynare
# Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Gibbs samplers: ``olsgibbs`` (one equation, independent normal-gamma prior) and ``surgibbs`` (SUR).

Normal draws are those of the run's ``randn`` stream in Dynare's order.  The gamma draws of ``olsgibbs`` are ``randg``,
which Dynare does not seed: they come from :mod:`pydyn.replay` (a recording of an Octave run, else numpy's generator).

The default mode computes the same draws to rounding with less work: ``olsgibbs`` factorises one ``k x k`` matrix per
draw and takes the residual statistics from a QR factorisation made once; ``surgibbs`` computes the cross-products of
the regressors once."""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import lapack

from .. import replay
from ..matlab import Cell, MatlabError
from ..posterior import _grid_steps, kernel_density_estimate
from . import kde
from . import numerics as num
from . import ols as _ols
from . import parse as P
from ..dynare_bugs import dynare_bug
from .context import Context, table

DSeries = P.DSeries
error = P.error


def _isint(x):
    try:
        v = np.asarray(x, float)
    except (TypeError, ValueError):
        return False
    return v.size == 1 and abs(np.fix(v) - v).max() < 1e-15


def _tags_select(ctx, eqtags):
    """Whether ``eqtags`` asks for something else than all the equations of the model in their order."""
    if eqtags is None or len(eqtags) == 0:
        return False
    try:
        return P.get_ast(ctx.json_dir, _ols._names(eqtags, "eqtags not passed correctly")) != P.get_ast(ctx.json_dir, None)
    except MatlabError:                                     # a tag that does not exist
        return True


def _bandwidth(xx):
    """mh_optimal_bandwidth.m, Silverman's rule with its correction for repeated draws, on ``xx`` in the order given."""
    n = xx.size
    d = xx.tolist()
    tol, total = 2 * np.finfo(float).eps, 0
    for i in range(n):
        j, di = i, d[i]
        while j < n and d[j] - di < tol:
            j += 1
        total += 2 * (j - i) - 1
    correction = total / n
    sigma = math.sqrt(float(num.var(xx)))
    mu02, mu21 = 1 / (2 * math.sqrt(math.pi)), 1.0
    h = 2 * sigma * (math.sqrt(math.pi) * mu02 / (12 * (mu21 ** 2) * n)) ** (1 / 5)
    return h * correction ** (1 / 5)


def density(ctx, xx):
    """``[abscissa f]`` of a column of draws (512 points)."""
    h, given = _bandwidth(np.sort(xx)), _bandwidth(xx)            # Dynare: on the draws as they come
    if given != h and dynare_bug("gibbs-density-unsorted", ctx.replicate_bugs, ctx.model):
        h = given
    with np.errstate(all="ignore"):
        found = (kde.kernel_density_estimate(xx, h, steps=_grid_steps(512, ctx.replicate_bugs, ctx.model))
                 if num._rl.exact() else None)
        if found is None:
            found = kernel_density_estimate(xx, h, 512, "gaussian", ctx.replicate_bugs, ctx.model)
        x, f = found
    return np.column_stack([x, f])


# ====================================================================== olsgibbs
def olsgibbs(ws, ds, eqtag, BetaPriorExpectation, BetaPriorVariance, s2, nu, ndraws, discarddraws=None, thin=None,
             fitted_names_dict=None, model_name=None, param_names=None, ds_range=None):
    """Bayesian linear regression of one equation by Gibbs sampling.  Returns ``ds`` with the fitted values; fills
    ``oo_.olsgibbs.<model_name>``, ``M_.params`` (posterior means) and writes ``<fname>/model/olsgibbs/*.inc``."""
    ctx = Context(ws)
    _ols.check_data(ds, "The 1st argument must be a dseries")
    if not isinstance(eqtag, str):
        error("The 2nd argument must be a string")
    prior = np.asarray(BetaPriorExpectation, float)
    if prior.ndim > 1 and min(prior.shape) > 1:
        error("The 3rd argument must be a vector")
    prior = prior.reshape(1, -1)
    V0 = np.atleast_2d(np.asarray(BetaPriorVariance, float))
    if V0.shape[0] != V0.shape[1] or prior.size != max(V0.shape):
        error("The 4th argument (BetaPriorVariance) must be a square matrix with the same dimension as the third argument "
              "(BetaPriorExpectation)")
    if not np.isrealobj(np.asarray(s2)):
        error("The 5th argument (s2) must be a double")
    s2 = float(np.asarray(s2, float).reshape(-1)[0])
    if not _isint(nu):
        error("The 6th argument (nu) must be an integer")
    if not _isint(ndraws):
        error("The 7th argument (ndraws) must be an integer")
    nu, ndraws = float(nu), int(ndraws)
    if discarddraws is None:
        discarddraws = 0
    elif not _isint(discarddraws):
        error("The 8th argument (discardeddraws), if provided, must be an integer")
    elif discarddraws >= ndraws:
        error("The 8th argument (discardeddraws) must be smaller than the 7th argument (ndraws)")
    discarddraws = int(discarddraws)
    if thin is None:
        thin = 1
    elif not _isint(thin):
        error("The 9th argument, must be an integer")
    thin = int(thin)
    if thin < 1:
        error("olsgibbs: thin must be a positive integer")
    fitted = _ols.check_fitted(fitted_names_dict, "The 10th argument must be an Nx2 or Nx3 cell array")
    if model_name is None:
        model_name = eqtag
    elif not _ols._is_name(model_name):
        error("The 11th argument must be a valid string")
    if not _ols._is_name(model_name):
        error(f"olsgibbs: '{model_name}' is not a valid field name; pass model_name")
    param_names = _ols._names(param_names, "The 12th argument, if provided, must be a cellstr")
    data = _ols.check_range(ds, ds_range, "13th")

    ast = P.get_ast(ctx.json_dir, [eqtag])
    Y, lhssub, X, fp, lp, _ = P.common_parsing(_ols.parser_for(ctx, data), ast, True, param_names)
    lhsname, y = list(Y[0].names), Y[0].data[:, [0]]
    X, fp, lp = X[0], fp[0], lp[0]
    pnames = list(X.names)
    X = X.data
    N, n = X.shape[0], len(pnames)
    if n != prior.size:
        error("the length prior mean for beta must be the same as the number of parameters in the equation to be estimated.")

    # eye(n)/V0: elementwise for a diagonal prior variance (an infinite variance is a zero precision)
    d = np.diag(V0)
    if n == 1 or not np.any(V0 - np.diag(d)):
        with np.errstate(divide="ignore"):
            Bi = np.diag(np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), np.inf if n == 1 else 0.0))
    else:
        Bi = num.rsolve(np.eye(n), V0)
    df = N + nu
    kept = (ndraws - discarddraws) // thin
    draws = np.zeros((kept, n + 3))
    sampler = _ols_draws_exact if num._rl.exact() else _ols_draws_fast
    sampler(ws.rng, y, X, prior, Bi, s2, nu, df, ndraws, discarddraws, thin, draws)

    o = f"olsgibbs.{model_name}."
    mean_beta = num.mean(draws[:, :n]).reshape(-1, 1)
    ctx.set_oo(o + "draws", draws)
    ctx.set_oo(o + "posterior.mean.beta", mean_beta)
    ctx.set_oo(o + "posterior.mean.h", num.mean(draws[:, n]))
    Vb = num.cov(draws[:, :n])
    ctx.set_oo(o + "posterior.variance.beta", Vb)
    ctx.set_oo(o + "posterior.variance.h", num.var(draws[:, n]))
    s2m, R2 = num.mean(draws[:, n + 1]), num.mean(draws[:, n + 2])
    ctx.set_oo(o + "s2", s2m)
    ctx.set_oo(o + "R2", R2)

    yhatname, fn = _ols.fitted_entry(fitted, eqtag, f"{eqtag}_olsgibbs_FIT")
    Yhat = DSeries(num.mul(X, mean_beta), [yhatname], fp)
    for key, val in (("Yhat", Yhat), ("YhatOrig", Yhat), ("Yobs", DSeries(y, lhsname, fp)),
                     ("resid", DSeries(y - Yhat.data, [yhatname], fp))):
        ctx.set_oo(o + key, val)
    Yhat = _ols.transform(fn, P.add(Yhat, lhssub[0]))
    ctx.set_oo(o + "Yhat", Yhat)
    ds = P.assign(ds, Yhat.names[0], Yhat)

    for i, nm in enumerate(pnames):
        ctx.set_oo(o + "posterior.density." + nm, density(ctx, draws[:, i]))
    idxs = [ctx.param_index(nm) for nm in pnames]
    ctx.set_params(idxs, mean_beta[:, 0])
    ctx.set_oo(o + "pnames", pnames)
    ctx.write_inc("olsgibbs", model_name, idxs, mean_beta)
    if not ctx.opt_flag("noprint"):
        table(f"Bayesian estimation (with Gibbs sampling) of equation '{eqtag}'",
              [f"Dependent Variable: {', '.join(lhsname)}", f"No. Independent Variables: {n}",
               f"Observations: {N} from {fp} to {lp}\n"], [f"s^2: {s2m:f}", f"R^2: {R2:f}"], pnames,
              ["Posterior mean", "Posterior std."], 4, np.hstack([mean_beta, np.sqrt(np.diag(np.atleast_2d(Vb))).reshape(-1, 1)]))
    return ds


def _ols_draws_exact(rng, y, X, prior, Bi, s2, nu, df, ndraws, discard, thin, out):
    """The loop of olsgibbs.m operation by operation."""
    n = X.shape[1]
    XtX = num.mul(X, X, ta=True, same=True)
    YtX = num.mul(y, X, ta=True)
    mB = num.mul(prior, Bi)
    I = np.eye(n)
    vy = float(num.var(y)[0])
    h = 1.0 / s2 * nu
    period, line = 1, 0
    a = np.full((1, 1), df / 2.0)
    for i in range(ndraws):
        P_ = Bi + h * XtX
        U = num.chol_upper(num.solve(P_, I))
        mean = num.rsolve(mB + h * YtX, P_)
        beta = mean + num.mul(np.asarray(rng.randn((1, n)), float).reshape(1, n), U)
        e = y - num.mul(X, beta.T)
        s2_ = (num.dot(e[:, 0], None) + nu * s2) / df
        h = float((2.0 / (df * s2_)) * replay.randg(a, (1, 1), "double")[0, 0])
        if i < discard:
            continue
        if period == thin:
            out[line, :n] = beta
            out[line, n:] = h, s2_, 1 - float(num.var(e)[0]) / vy
            period, line = 1, line + 1
        else:
            period += 1


def _ols_draws_fast(rng, y, X, prior, Bi, s2, nu, df, ndraws, discard, thin, out):
    """The same draws: with ``J`` the order reversal, ``chol(J P J) = R`` gives ``P^-1 = U'U`` with ``U = J R^-1 J``; the
    residual sum of squares is that of the least-squares fit plus ``|R_x (beta - b)|^2``."""
    N, n = X.shape
    XtX = X.T @ X
    Xty = (X.T @ y)[:, 0]
    mB = (prior @ Bi)[0]
    Q, Rx = np.linalg.qr(X)
    bols = np.linalg.lstsq(Rx, Q.T @ y[:, 0], rcond=None)[0]
    e0 = y[:, 0] - X @ bols
    ssr0 = float(e0 @ e0)
    e0bar, xbar = float(e0.mean()), X.mean(axis=0)
    vy = float(np.var(y, ddof=1))
    Z = np.asarray(rng.randn((n, ndraws)), float).reshape(n, ndraws, order="F").T
    if replay.current() is None:
        gam = replay.randg(np.full((ndraws, 1), df / 2.0))[:, 0]
    else:
        gam = None
    h = 1.0 / s2 * nu
    period, line = 1, 0
    a = np.full((1, 1), df / 2.0)
    BiF, XtXF, mBF, XtyF = Bi[::-1, ::-1], XtX[::-1, ::-1], mB[::-1], Xty[::-1]
    for i in range(ndraws):
        L, info = lapack.dpotrf(BiF + h * XtXF, lower=0)          # J P J = L'L
        if info:
            raise MatlabError("chol: input matrix must be positive definite")
        Li, info = lapack.dtrtri(L, lower=0)                        # (J P J)^-1 = Li Li'
        W = Li[::-1, ::-1]                                         # P^-1 = W W', W lower, so U = W'
        b = mBF + h * XtyF
        mean = (Li @ (Li.T @ b))[::-1]
        beta = mean + W @ Z[i]
        db = beta - bols
        r = Rx @ db
        ssr = ssr0 + float(r @ r)
        s2_ = (ssr + nu * s2) / df
        g = gam[i] if gam is not None else replay.randg(a, (1, 1), "double")[0, 0]
        h = float((2.0 / (df * s2_)) * g)
        if i < discard:
            continue
        if period == thin:
            ebar = e0bar - float(xbar @ db)
            out[line, :n] = beta
            out[line, n:] = h, s2_, 1 - (ssr - N * ebar * ebar) / (N - 1) / vy
            period, line = 1, line + 1
        else:
            period += 1


# ====================================================================== surgibbs
def surgibbs(ws, ds, param_names, beta0, A, ndraws, discarddraws=None, thin=None, eqtags=None, model_name=None):
    """Gibbs sampling of a seemingly unrelated regression.  Returns ``ds`` with ``<model_name>_FIT``; fills
    ``oo_.surgibbs.<model_name>``, ``M_.params`` (posterior means) and writes ``<fname>/model/surgibbs/*.inc``."""
    ctx = Context(ws)
    if not isinstance(ds, DSeries):
        error("The 1st argument must be a dseries")
    shape = None                                       # oo_.surgibbs.<model>.pnames = param_names: the caller's shape, a list is a row
    if isinstance(param_names, Cell):
        shape, param_names = param_names.shape, param_names.items
    if not param_names or isinstance(param_names, str) or not all(isinstance(p, str) for p in param_names):
        error("The 2nd argument must be a cellstr")
    param_names = list(param_names)
    k = len(param_names)
    beta0 = np.asarray(beta0, float)
    if (beta0.ndim > 1 and min(beta0.shape) > 1) or beta0.size != k:
        error("The 3rd argument must be a vector with the same length as param_names and the same ")
    beta0 = beta0.reshape(-1, 1)
    A = np.atleast_2d(np.asarray(A, float))
    if A.shape != (k, k) or not np.array_equal(A, A.T):
        error("The 4th argument must be a symmetric matrix with the same dimension as beta0")
    if not _isint(ndraws):
        error("The 5th argument must be an integer")
    if discarddraws is None:
        discarddraws = 0
        if thin is None and not eqtags and model_name is None:
            if dynare_bug("surgibbs-five-arguments", ctx.replicate_bugs, ctx.model):
                error("'thin' undefined")
            thin = 1
    elif not _isint(discarddraws):
        error("The 6th argument, if provided, must be an integer")
    if thin is None:
        thin = 1
    elif not _isint(thin):
        error("The 7th argument, if provided, must be an integer")
    ndraws, discarddraws, thin = int(ndraws), int(discarddraws), int(thin)
    if thin < 1 or not 0 <= discarddraws < ndraws:
        error("surgibbs: needs thin >= 1 and 0 <= discarddraws < ndraws")
    if model_name is not None:
        if not _ols._is_name(model_name):
            error("The 9th argument must be a valid string")
        if _tags_select(ctx, eqtags) and dynare_bug("surgibbs-tags-ignored", ctx.replicate_bugs, ctx.model):
            eqtags = None
    else:
        model_name = f"surgibbs_model_number_{ctx.oo_count('surgibbs') + 1}"
    eqtags = _ols._names(eqtags, "eqtags not passed correctly")

    Y, lhssub, Xs, fp, _, residnames, _, m, nobs = _ols.sur_data(ws, ds, param_names, eqtags)
    X = Xs.extract(param_names).data
    y = Y.data[:, 0]
    o = f"surgibbs.{model_name}."
    ctx.set_oo(o + "dof", nobs)
    A = num.inv(A)
    kept = (ndraws - discarddraws) // thin
    betadraws = np.zeros((kept, k))
    if not ctx.opt_flag("noprint"):
        print("surgibbs: estimating, please wait...")
    sampler = _sur_draws_exact if num._rl.exact() else _sur_draws_fast
    residsum = sampler(ws.rng, y, X, m, nobs, beta0[:, 0], A, ndraws, discarddraws, thin, betadraws,
                       dynare_bug("surgibbs-wishart-scale", ctx.replicate_bugs, ctx.model))

    mean_beta = (num.seq_sum(betadraws) / kept).reshape(-1, 1)
    V = num.cov(betadraws)
    ctx.set_oo(o + "betadraws", betadraws)
    ctx.set_oo(o + "posterior.mean.beta", mean_beta)
    ctx.set_oo(o + "posterior.variance.beta", V)
    Yhat = num.mul(X, mean_beta)[:, 0]
    resid = y - Yhat
    full = Yhat + lhssub.data[:, 0]
    ctx.set_oo(o + "Yhat", full)
    ctx.set_oo(o + "YhatOrig", Yhat)
    ctx.set_oo(o + "Yobs", y)
    ctx.set_oo(o + "resid", resid)
    ds = P.assign(ds, f"{model_name}_FIT", DSeries(full, [f"{model_name}_FIT"], fp))
    for i, nm in enumerate(param_names):
        ctx.set_oo(o + "posterior.density." + nm, density(ctx, betadraws[:, i]))
    positions = np.zeros(k)
    for i, nm in enumerate(param_names):
        if nm != "intercept":
            j = ctx.param_index(nm)
            positions[i] = j + 1
            ctx.set_params([j], [mean_beta[i, 0]])
    ctx.set_oo(o + "param_idxs", positions.reshape(-1, 1))
    ctx.set_oo(o + "pnames", Cell(param_names, shape or (1, len(param_names))))
    ctx.set_oo(o + "neqs", m)
    s2 = num.dot(resid, None) / nobs
    ctx.set_oo(o + "s2", s2)
    mr = (residsum / kept).reshape(nobs, m, order="F")
    Sigma = num.mul(mr, mr, ta=True, same=True) / nobs
    # an equation without residual has no place in Sigma_e
    if all(r in ctx.exo_names for r in residnames) and not dynare_bug("surgibbs-sigma-not-stored", ctx.replicate_bugs, ctx.model):
        ctx.set_sigma_e(ctx.residual_positions(residnames), Sigma)
    R2 = _ols.system_r2(resid, y, num.inv(Sigma), m, nobs)
    ctx.set_oo(o + "R2", R2)
    if np.any(positions == 0):
        error("index (0): out of bound; value 0 out of bound " + str(len(ctx.param_names)))
    ctx.write_inc("surgibbs", model_name, [int(p) - 1 for p in positions], mean_beta)
    if not ctx.opt_flag("noprint"):
        table("Gibbs Sampling on SUR", [f"Model name: {model_name}", f"No. Equations: {m}", f"No. Independent Variables: {k}",
                                        f"Observations: {nobs}"], [f"s^2: {s2:f}", f"R^2: {R2:f}"], param_names,
              ["Posterior mean", "Posterior std."], 4, np.hstack([mean_beta, np.sqrt(np.diag(np.atleast_2d(V))).reshape(-1, 1)]))
    return ds


def _sur_draws_exact(rng, y, X, m, nobs, beta0, A, ndraws, discard, thin, out, dynare_scale):
    """The loop of surgibbs.m operation by operation; returns the sum of the kept residuals."""
    k = X.shape[1]
    y, beta = y.reshape(-1, 1), beta0.reshape(-1, 1).copy()
    b0 = beta0.reshape(-1, 1)
    residsum = np.zeros(nobs * m)
    thinidx, line = 1, 0
    for i in range(ndraws):
        resid = (y - num.mul(X, beta)).reshape(nobs, m, order="F")
        S = num.mul(resid, resid, ta=True, same=True)
        H = num.chol_upper(num.inv(S / nobs if dynare_scale else S))
        Z = np.asarray(rng.randn((nobs, m)), float).reshape(nobs, m)
        G = num.mul(Z, H)
        _, s, Vt = num._rl.svd_econ(G)
        V = np.asarray(Vt).T
        Omega = num.mul(V * (1.0 / s ** 2)[None, :], V, tb=True)
        W0 = num.inv(Omega)
        tmp1 = num.mul(num.kron_left(W0.T, X).T, X)
        Ob = num.inv(tmp1 + A)
        W = num.solve(tmp1, X.T)
        betahat = num.mul(num.kron_left(W0.T, W.T).T, y)
        betabar = num.mul(Ob, num.mul(tmp1, betahat) + num.mul(A, b0))
        U = num.chol_upper(Ob)
        beta = (betabar.T + num.mul(np.asarray(rng.randn((1, k)), float).reshape(1, k), U)).T
        if i >= discard:
            if thinidx == thin:
                out[line] = beta[:, 0]
                residsum = residsum + resid.reshape(-1, order="F")
                thinidx, line = 1, line + 1
            else:
                thinidx += 1
    return residsum


def _sur_draws_fast(rng, y, X, m, nobs, beta0, A, ndraws, discard, thin, out, dynare_scale):
    """The same draws.  ``inv(Omega) = G'G`` with ``G = Z chol(inv(S))``, so no inverse of ``Omega`` is formed, and the
    cross-products of the regressors are computed once."""
    k = X.shape[1]
    Xb = X.reshape(m, nobs, k)
    yb = y.reshape(m, nobs)
    XX = np.einsum("ita,jtb->ijab", Xb, Xb, optimize=True)
    Xy = np.einsum("ita,jt->ija", Xb, yb, optimize=True)
    Ab0 = A @ beta0
    beta = beta0.copy()
    residsum = np.zeros(nobs * m)
    thinidx, line = 1, 0
    for i in range(ndraws):
        resid = y - X @ beta
        E = resid.reshape(m, nobs)
        S = E @ E.T
        H = num.chol_upper(np.linalg.inv(S / nobs if dynare_scale else S))
        G = np.asarray(rng.randn((nobs, m)), float).reshape(nobs, m) @ H
        W = G.T @ G
        tmp1 = np.einsum("ij,ijab->ab", W, XX)
        Ob = np.linalg.inv(tmp1 + A)
        betabar = Ob @ (np.einsum("ij,ija->a", W, Xy) + Ab0)
        U = num.chol_upper(Ob)
        beta = betabar + np.asarray(rng.randn((1, k)), float).reshape(k) @ U
        if i >= discard:
            if thinidx == thin:
                out[line] = beta
                residsum += resid
                thinidx, line = 1, line + 1
            else:
                thinidx += 1
    return residsum
