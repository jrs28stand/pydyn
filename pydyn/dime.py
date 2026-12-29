# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""DIME, the Differential-Independence Mixture Ensemble sampler of Boehl (2022)
(``posterior_sampling_method='dime_mcmc'``): a port of Dynare 7.2's ``matlab/estimation/smc/dime.m`` and ``logsumexp.m``
(the starting ensemble is ``smc_samplers_initialization.m``, shared with the SMC samplers of :mod:`pydyn.samplers`).

An ensemble of ``nchain`` chains moves by differential-evolution steps (the difference of two chains of the other half of
the ensemble) and, with probability ``aimh_prob``, by independent Metropolis-Hastings draws from a Student distribution
fitted to the history of the ensemble.  See docs/DIME.md."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import _parallel
from . import reflapack as _rl
from .dynare_bugs import dynare_bug
from .octave_rng import OctaveRandom

@dataclass
class DIMEResult:
    """``chains`` (niter, nchain, parameters) and ``lprobs`` (niter, nchain) as Dynare's ``dime/chains.mat``; ``tune``."""
    chains: np.ndarray
    lprobs: np.ndarray
    tune: int
    names: list
    particles: np.ndarray            # the starting ensemble, (nchain, parameters)
    first: int                       # the first kept iteration (0-based)
    final_rng: object = None
    method: str = "dime_mcmc"
    log_prior0: np.ndarray = None    # the starting ensemble's log prior and log likelihood
    log_likelihood0: np.ndarray = None

    def kept(self):
        """``reshape(chains(end-tune:end,:,:), [], npar)``: (draws, parameters), the iterations running fastest."""
        return self.chains[self.first:].reshape(-1, self.chains.shape[2], order="F")

    def as_mcmc(self):
        """The kept draws as one chain without burn-in (GetAllPosteriorDraws.m), for :mod:`pydyn.posterior`."""
        from .estimation import MCMCResult
        d = self.kept()
        return MCMCResult(draws=d[None].copy(), log_posterior=self.lprobs[self.first:].ravel(order="F")[None].copy(),
                          acceptance_rate=np.array([np.nan]), names=list(self.names), x0=d[:1].copy(), drop=0.0,
                          accepted=np.ones((1, len(d)), bool))

    def mean(self):
        return self.kept().mean(axis=0)

    def std(self):
        return self.kept().std(axis=0, ddof=1)


def _exp(x):
    if _rl.exact():
        return _rl.exp(np.asarray(x, float))
    with np.errstate(over="ignore"):
        return np.exp(x)


def _log(x):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _rl.log(x) if _rl.exact() else np.log(x)


def logsumexp(x):
    """``logsumexp.m``."""
    x = [float(v) for v in np.ravel(x)]
    k = int(np.nanargmax(x))
    a = x[k]
    s = 0.0
    for i, v in enumerate(x):
        if i != k:
            d = v - a
            s += math.exp(d) if d == d else math.nan
    return a + math.log1p(s)


def randi(r, imax, n):
    """``randi([1 imax], 1, n)`` as Octave 8.4's randi.m draws it (it may draw one number more than it returns)."""
    if imax < 1:
        raise ValueError("randi: require IMIN <= IMAX")
    flint = 2.0 ** 53
    k = math.floor((flint + 1) / imax)
    p = (k * imax) / (flint + 1)
    while True:
        m = math.ceil(n / p + 10 * math.sqrt(n / p - n))
        prim = np.floor(np.atleast_1d(r.rand(m)) * (flint + 1))
        prim = prim[prim < k * imax]
        if prim.size >= n:
            return (1 + np.floor(prim[:n] / k)).astype(int)


def check_bounds(prior, lb, ub):
    """``check_bounds`` of dime.m: a finite bound at which the prior density does not vanish is widened by 0.01."""
    nlb, nub = np.array(lb, float), np.array(ub, float)
    mean = np.asarray(prior.p1, float)
    at_mean = prior.density(mean)
    for j in range(len(mean)):
        if not np.isinf(ub[j]):                              # (both tests sit inside this one, as in dime.m)
            x = mean.copy()
            x[j] = ub[j]
            if prior.density(x - 1e-16) - at_mean > math.log(1e-16):
                nub[j] = nub[j] + 1e-2
            x = mean.copy()
            x[j] = lb[j]
            if prior.density(x + 1e-16) - at_mean > math.log(1e-16):
                nlb[j] = nlb[j] - 1e-2
    return nlb, nub


def ptransform(x, lb, ub, con2unc):
    """``ptransform`` of dime.m: columns with a bound to the unconstrained space (``con2unc``) or back."""
    x = np.array(x, float)
    for j in range(x.shape[1]):
        lo, hi = lb[j], ub[j]
        if not np.isinf(lo) and np.isinf(hi):
            if con2unc:
                x[:, j] = _log(x[:, j] - lo)
            else:
                x[:, j] = lo + _exp(x[:, j])
        elif not np.isinf(lo) and not np.isinf(hi):
            if con2unc:
                y = (x[:, j] - lo) / (hi - lo)
                x[:, j] = _log(y / (1 - y))
            else:
                x[:, j] = lo + (hi - lo) / (1 + _exp(-x[:, j]))
    return x


def log_jacobian(x, lb, ub):
    """``log |d theta / d x|`` of ``ptransform(x, lb, ub, False)``, for each row of ``x``."""
    out = np.zeros(x.shape[0])
    for j in range(x.shape[1]):
        lo, hi = lb[j], ub[j]
        if np.isinf(lo):
            continue                                       # not transformed
        if np.isinf(hi):
            out += x[:, j]
        else:
            a = np.abs(x[:, j])
            out += math.log(hi - lo) - a - 2 * np.log1p(np.exp(-a))
    return out


def _mean_cov(x):
    """Octave's ``mean(x)`` and ``cov(x)`` of the columns (sums from the first row on)."""
    n = x.shape[0]
    if _rl.exact():
        mean = np.add.accumulate(x, axis=0)[-1] / n
        z = x - mean
        return mean, _rl.mtimes(z, z, ta=True, same=True) / (n - 1)
    mean = x.mean(axis=0)
    z = x - mean
    return mean, z.T @ z / (n - 1)


def dime(est, opts, seed=0, rng="octave", random=None, initial=None, verbose=False):
    """Run the sampler on ``est``; ``opts`` from :func:`pydyn.samplers.sampler_options`.  ``initial`` (nchain x parameters)
    replaces the draws of the starting ensemble from the priors."""
    from . import samplers as S
    model = est.model
    ndim = est.n
    g0 = float(opts["gamma"]) if opts.get("gamma") is not None else 2.38 / math.sqrt(2 * ndim)
    nchain = int(opts["nchain"]) if opts.get("nchain") is not None else 5 * ndim
    niter = int(opts["niter"])
    tune = int(opts["tune"]) if opts.get("tune") is not None else math.ceil(50000 / nchain)
    dft, sigma, aimh, rho = opts["df_proposal_dist"], float(opts["sigma"]), float(opts["aimh_prob"]), float(opts["rho"])
    if nchain < 6:
        raise S.SamplerError(f"check_posterior_sampler_options:: DIME requires nchain to be at least 6 (got {nchain}). The "
                             "algorithm needs at least 2 chains per half-ensemble for differential evolution proposals.")
    if tune > niter:
        raise S.SamplerError(f"dime: number of ensemble iterations to keep (tune={tune}) exceeds number of iterations "
                             f"(niter={niter})!")
    rep = getattr(model, "_replicate_dynare_bugs", False)
    if dynare_bug("dime-tune-one-more", rep, model):
        if tune >= niter:
            raise S.SamplerError(f"dime: tune={tune} with niter={niter}: Dynare 7.2 keeps the iterations niter-tune to niter and "
                                 "stops with an index out of bound (GetAllPosteriorDraws.m); use tune < niter")
        first = niter - tune - 1
    else:
        if tune < 1:
            raise S.SamplerError(f"dime: tune={tune}: tune is the number of iterations to keep and has to be at least 1")
        first = niter - tune
    log = print if verbose else (lambda *_: None)

    # mh_bounds: the prior's support; Dynare's are cut by the estimated_params bounds, in the kernel and in the change of variables
    plb_, pub_ = est.support
    mlb, mub = np.asarray(est.lb, float), np.asarray(est.ub, float)
    if not (np.array_equal(mlb, plb_) and np.array_equal(mub, pub_)):
        if not dynare_bug("smc-estimated-params-bounds", bool(getattr(model, "_replicate_dynare_bugs", False)), model):
            mlb, mub = plb_, pub_
    plb, pub, tempered, r, gen = S._smc_setup(est, rng, random, seed, nchain, "dime")

    def kernel(x, bounds=(mlb, mub)):
        return float(est.log_posterior(x, bounds=bounds))

    def start(x, lam):
        lpk = S._safe(kernel, x)
        if lpk == -np.inf:
            return lpk, lpk
        lprior = est.prior.density(x)
        return lam * (lpk - lprior) + lprior, lpk - lprior

    lb, ub = check_bounds(est.prior, mlb, mub)
    parts, lprior, ll = S._smc_init(est, nchain, plb, pub, start, gen, seed, rng, initial)
    x = ptransform(parts, lb, ub, True)
    lprob = np.array(ll, float)
    start_lp = lprob + lprior                                      # the log posterior kernel, as at every later point
    if np.any(start_lp != lprob) and not dynare_bug("dime-initial-log-posterior", rep, model):
        lprob = start_lp

    # the chains move in x: their target there is the posterior times |d theta / d x| (dime.m leaves the factor out)
    jacobian = bool(np.any(~np.isinf(lb))) and not dynare_bug("dime-missing-jacobian", rep, model)
    prop_cov = np.eye(ndim)
    prop_mean = np.zeros(ndim)
    fix = 1e-16 * np.eye(ndim)
    naccepted = 1
    cumlw = -math.inf
    chains = np.zeros((niter, nchain, ndim))
    lprobs = np.zeros((niter, nchain))
    isplit = nchain // 2 + 1
    exact = _rl.exact()
    with _parallel.Points(kernel, S._point_workers(est, niter * nchain, r)) as points:
        for it in range(niter):
            for comp in (False, True):
                if comp:
                    idcur, idref = np.arange(0, isplit), np.arange(isplit, nchain)
                else:
                    idcur, idref = np.arange(isplit, nchain), np.arange(0, isplit)
                cur, ref = len(idcur), nchain - len(idcur)
                try:
                    i1 = np.arange(cur) + randi(r, cur - 1, cur)
                    i2 = np.arange(cur) + randi(r, cur - 2, cur)
                except ValueError as exc:
                    raise S.SamplerError(f"dime: nchain={nchain}: {exc} (dime.m draws an index among cursize-2 = {cur - 2}; use "
                                         "nchain of 7 or more)") from None
                i2[i2 >= i1] += 1
                f = sigma * np.atleast_1d(r.randn(cur))
                q = x[idcur] + g0 * (x[idref[i1 % ref]] - x[idref[i2 % ref]]) + f[:, None]
                factors = np.zeros(cur)
                xch = np.atleast_1d(r.rand(cur)) <= aimh
                scaled = prop_cov * (dft - 2) / dft
                if exact:
                    R, p = _rl.chol(scaled + fix)
                else:
                    try:
                        R, p = np.linalg.cholesky(scaled + fix).T, 0
                    except np.linalg.LinAlgError:
                        R, p = None, 1
                if p:
                    log(f"dime: proposal covariance is not positive definite at iteration {it + 1}; chol_SE is used")
                    R = S.chol_SE(scaled)[0]
                k = int(xch.sum())
                if k:
                    z = np.asarray(r.randn((k, ndim)), float)
                    z = _rl.mtimes(z, R) if exact else z @ R
                    w = np.asarray(r.randn((k, int(dft))), float)
                    ss = np.add.accumulate(w * w, axis=1)[:, -1]
                    cand = prop_mean + z * np.sqrt(dft / ss)[:, None]
                    old = [S.multivariate_student_pdf(x[i], prop_mean, R, dft) for i in idcur[xch]]
                    new = [S.multivariate_student_pdf(c, prop_mean, R, dft) for c in cand]
                    q[xch] = cand
                    factors[xch] = _log(old) - _log(new)
                xc = ptransform(q, lb, ub, False)
                newlp = np.array(points.map(xc))
                with np.errstate(invalid="ignore"):
                    diff = factors + newlp - lprob[idcur]
                    if jacobian:
                        diff = diff + log_jacobian(q, lb, ub) - log_jacobian(x[idcur], lb, ub)
                acc = diff > _log(np.atleast_1d(r.rand(cur)))
                naccepted += int(acc.sum())
                x[idcur[acc]] = q[acc]
                lprob[idcur[acc]] = newlp[acc]

            chains[it] = ptransform(x, lb, ub, False)
            lprobs[it] = lprob
            # (the weight of the ensemble in the proposal: the density of what is sampled, that of x)
            lw = logsumexp(lprob + log_jacobian(x, lb, ub) if jacobian else lprob) + (math.log(naccepted) if naccepted else -math.inf) - math.log(nchain)
            nmean, ncov = _mean_cov(x)
            new = logsumexp([cumlw, lw])
            a, b = float(_exp([cumlw - new])[0]), float(_exp([lw - new])[0])
            prop_cov = a * prop_cov + b * ncov
            prop_mean = a * prop_mean + b * nmean
            cumlw = new + math.log(rho)
            if it == 0 or not (it + 1) % 15:
                log("     #iter.      post.mode     post.std    %accept")
            log(f"{f'{it + 1}/{niter}':>11s}     {np.max(lprob):10.3f}     {np.std(lprob, ddof=1):1.2e}     "
                f"{100 * naccepted / nchain:5.2f}%")
            naccepted = 0
    return DIMEResult(chains=chains, lprobs=lprobs, tune=tune, names=list(est.names), particles=np.array(parts),
                      first=first, final_rng=r if isinstance(r, OctaveRandom) else None, log_prior0=lprior,
                      log_likelihood0=np.array(ll))


def save(res, write_mat, dname):
    """``<dname>/dime/chains.mat`` (dime.m) and ``particles-1-<niter>.mat`` (smc_samplers_initialization.m), written with
    ``write_mat(stem, variables)`` (pydyn.gfx.Gfx.write_mat, which leaves files pydyn did not write alone)."""
    write_mat(f"{dname}/dime/chains", {"chains": res.chains, "lprobs": res.lprobs, "tune": float(res.tune)})
    write_mat(f"{dname}/dime/particles-1-{res.chains.shape[0]}",
              {"particles": res.particles.T, "tlogpostkernel": np.asarray(res.log_prior0).reshape(-1, 1),
               "loglikelihood": np.asarray(res.log_likelihood0).reshape(-1, 1)})
