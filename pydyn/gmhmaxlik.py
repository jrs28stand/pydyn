# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of Dynare 7.2's matlab/optimization/gmhmaxlik.m and gmhmaxlik_core.m (Copyright (C) 2006-2023 Dynare Team,
# GPL-3.0-or-later), ``mode_compute=6``: the posterior mode by Metropolis-Hastings.  Modified in 2026 for Python.
"""``mode_compute=6``: ``[PostMode, HessianMatrix, Scale, ModeValue, fcount] = gmhmaxlik (...)``, statement for statement.

The random numbers are Octave's (``rand`` for the acceptance test, ``randn (npar, 1)`` for the proposal, in Dynare's order), drawn
from ``rng`` (a :class:`pydyn.octave_rng.OctaveRandom`, the run's), so that the sequence of draws, and with it the mode, the
covariance matrix, the scale and the number of evaluations, are Dynare's under Octave when :func:`pydyn.reflapack.exact` is on.

``optim`` options (``dynare_minimize_objective`` passes ``options_.optim_opt`` to ``gmhmaxlik``): ``NumberOfMh`` (the number of
calls of the core, ``options_.gmhmaxlik.iterations``, default 3), ``ncov-mh`` (draws that estimate the covariance, 20000),
``nscale-mh`` (draws of a tuning phase, 200000), ``nclimb-mh`` (draws of the climbing phase, 200000),
``InitialCovarianceMatrix`` (``'previous'``, ``'prior'`` or ``'identity'``) and ``AcceptanceRateTarget`` (1/3); another name is
Dynare's warning ``gmhmaxlik: Unknown option (...)!``.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from . import reflapack as _rl

DEFAULTS = {"iterations": 3, "number": 20000, "nclimb": 200000, "nscale": 200000, "target": 1 / 3}


class GmhmaxlikError(Exception):
    """An ``error`` of gmhmaxlik.m."""


def _inv(A):
    return _rl.inv(A) if _rl.exact() else np.linalg.inv(A)


def _matvec(M, z):
    if M.shape[1] != z.size:                          # e.g. the prior information of a whole problem for a block of it
        raise GmhmaxlikError(f"operator *: nonconformant arguments (op1 is {M.shape[0]}x{M.shape[1]}, op2 is {z.size}x1)")
    return _rl.mtimes(M, z).reshape(-1) if _rl.exact() else M @ z


def _chol_lower(A):
    """``transpose (chol (A))``; ``None`` where ``chol`` fails (Octave's error)."""
    A = np.asarray(A, float)
    if np.isnan(A).any():
        return None                                  # dpotrf stops at a NaN pivot: not positive definite
    if _rl.exact():
        R, p = _rl.chol(A)
        return None if p else np.array(R).T
    U = np.triu(A)
    try:
        return np.linalg.cholesky(U + np.triu(U, 1).T)
    except np.linalg.LinAlgError:
        return None


def _log(v):
    return math.log(v)


def gmhmaxlik_core(fun, xparam1, bounds, opts, iscale, info, mean_par, var_cov, rng):
    """``gmhmaxlik_core.m``: returns ``(PostMod, PostVar, Scale, PostMean, fcount)``.  ``bounds`` is the ``npar x 2`` array of
    lower and upper bounds, ``opts`` a dict with ``number``, ``nscale``, ``nclimb`` and ``target``."""
    fcount = 0
    xparam1 = np.array(xparam1, float).reshape(-1)
    npar = xparam1.size
    number_of_iterations = opts["number"]
    max_tuning = opts["nscale"]
    max_climbing = opts["nclimb"]
    target = opts["target"]
    lb, ub = bounds[:, 0], bounds[:, 1]
    cov_jump = np.array(var_cov, float)
    mode_par = xparam1.copy()
    mean_par = np.array(mean_par, float).reshape(-1)

    def inside(p):
        return bool(np.all(p > lb) and np.all(p < ub))

    def propose(scale, dd, center):
        z = rng.randn((npar, 1)).reshape(-1)
        return _matvec(scale * dd, z) + center

    j = 1
    jj = 1
    jsux = 0
    test = 0
    ix2 = mode_par.copy()                                     # initial condition!
    ilogpo2 = -fun(ix2)                                       # initial posterior density
    fcount += 1
    mlogpo2 = ilogpo2
    dd = _chol_lower(cov_jump)
    if dd is None:
        dd = np.eye(cov_jump.shape[0])
    while j <= max_tuning:
        proposal = propose(iscale, dd, ix2)
        if inside(proposal):
            logpo2 = -fun(proposal)
            fcount += 1
        else:
            logpo2 = -math.inf
        if logpo2 > -math.inf and _log(float(rng.rand())) < logpo2 - ilogpo2:
            ix2 = proposal
            if logpo2 > mlogpo2:
                mode_par = proposal
                mlogpo2 = logpo2
            ilogpo2 = logpo2
            jsux += 1
        if j % 500 == 0:
            test1 = jsux / jj
            cfactor = test1 / target
            if cfactor > 0:
                iscale = iscale * cfactor
            else:
                iscale = iscale / 10
            jsux = 0
            jj = 0
            if cfactor > 0.90 and cfactor < 1.10:
                test += 1
            if test > 4:
                break
        j += 1
        jj += 1

    j = 1
    ilogpo2 = -fun(ix2)
    fcount += 1
    while j <= number_of_iterations:
        j += 1
        proposal = propose(iscale, dd, ix2)
        if inside(proposal):
            logpo2 = -fun(proposal)
            fcount += 1
        else:
            logpo2 = -math.inf
        if logpo2 > -math.inf and _log(float(rng.rand())) < logpo2 - ilogpo2:
            ix2 = proposal
            if logpo2 > mlogpo2:
                mode_par = proposal
                mlogpo2 = logpo2
            ilogpo2 = logpo2
            jsux += 1
        old_mean = mean_par
        mean_par = old_mean + (1 / j) * (ix2 - old_mean)
        # CovJump + oldMeanPar*oldMeanPar' - MeanPar*MeanPar' + (1/j)*(ix2*ix2' - CovJump - oldMeanPar*oldMeanPar')
        oo = np.outer(old_mean, old_mean)
        cov_jump = cov_jump + oo - np.outer(mean_par, mean_par) + (1 / j) * (np.outer(ix2, ix2) - cov_jump - oo)
    post_var = cov_jump
    post_mean = mean_par
    if info.lower() == "lastcall":
        j = 1
        jj = 1
        jsux = 0
        test = 0
        ilogpo2 = -fun(ix2)                                   # initial posterior density
        fcount += 1
        dd = _chol_lower(cov_jump)
        if dd is None:
            raise GmhmaxlikError("chol: input matrix must be positive definite")
        while j <= max_tuning:
            proposal = propose(iscale, dd, ix2)
            if inside(proposal):
                logpo2 = -fun(proposal)
                fcount += 1
            else:
                logpo2 = -math.inf
            if logpo2 > -math.inf and _log(float(rng.rand())) < logpo2 - ilogpo2:
                ix2 = proposal
                if logpo2 > mlogpo2:
                    mode_par = proposal
                    mlogpo2 = logpo2
                ilogpo2 = logpo2
                jsux += 1
            if j % 1000 == 0:
                test1 = jsux / jj
                cfactor = test1 / target
                iscale = iscale * cfactor
                jsux = 0
                jj = 0
                if cfactor > 0.90 and cfactor < 1.10:
                    test += 1
                if test > 4:
                    break
            j += 1
            jj += 1
        scale = iscale
        if max_climbing:
            j = 1
            jj = 1
            jsux = 0
            test = 0
            while j <= max_climbing:
                proposal = propose(iscale, dd, mode_par)
                if inside(proposal):
                    logpo2 = -fun(proposal)
                    fcount += 1
                else:
                    logpo2 = -math.inf
                if logpo2 > mlogpo2:                         # I move if the proposal is higher...
                    mode_par = proposal
                    mlogpo2 = logpo2
                    jsux += 1
                if j % 200 == 0:
                    if jsux <= 1:
                        test += 1
                    else:
                        test = 0
                    jsux = 0
                    jj = 0
                    if test > 4:                             # if I do not progress enough I reduce the scale parameter
                        iscale = iscale / 1.10
                    dg = np.diag(iscale * cov_jump)
                    mx = float(np.nanmax(dg)) if not np.all(np.isnan(dg)) else math.nan
                    # sqrt of a negative maximum is imaginary; Octave's `<` compares complex numbers by their modulus
                    step = math.sqrt(-mx) if mx < 0 else math.sqrt(mx) if mx == mx else math.nan
                    if step < 10 ** (-4):
                        break                                # steps are too small!
                j += 1
                jj += 1
    else:
        scale = iscale
    return mode_par, post_var, scale, post_mean, fcount


def gmhmaxlik(fun, xinit, hinit, iscale, bounds, priorstd, optim, rng, silent=True):
    """``gmhmaxlik.m``.  ``fun(x)`` is the objective (minus the log posterior), ``hinit`` the Hessian read from a mode file
    (``None`` if there is none), ``iscale`` the starting scale (``options_.mh_jscale``), ``bounds`` the ``npar x 2`` bounds,
    ``priorstd`` the prior standard deviations (``bayestopt_.p2``), ``optim`` the parsed ``optim`` options.  Returns
    ``(PostMode, HessianMatrix, Scale, ModeValue, fcount)``."""
    opts = dict(DEFAULTS)
    fcount = 0
    varinit = "previous" if hinit is not None and np.size(hinit) else "prior"
    for name, value in (optim or {}).items():
        if name == "NumberOfMh":
            opts["iterations"] = float(value)
        elif name == "ncov-mh":
            opts["number"] = float(value)
        elif name == "nscale-mh":
            opts["nscale"] = float(value)
        elif name == "nclimb-mh":
            opts["nclimb"] = float(value)
        elif name == "InitialCovarianceMatrix":
            if value == "previous":
                if hinit is None or not np.size(hinit):
                    raise GmhmaxlikError("gmhmaxlik: No previous estimate of the Hessian matrix available! You cannot use the "
                                         "InitialCovarianceMatrix option!")
                varinit = "previous"
            elif value in ("prior", "identity"):
                varinit = value
            else:
                raise GmhmaxlikError("gmhmaxlik: Unknown value for option 'InitialCovarianceMatrix'!")
        elif name == "AcceptanceRateTarget":
            opts["target"] = float(value)
            if opts["target"] > 1 or opts["target"] < np.finfo(float).eps:
                raise GmhmaxlikError("gmhmaxlik: The value of option AcceptanceRateTarget should be a double between 0 and 1!")
        else:
            warnings.warn(f"gmhmaxlik: Unknown option ({name})!")

    xinit = np.array(xinit, float).reshape(-1)
    old_mode_value = fun(xinit)
    fcount += 1
    mean_par = xinit.copy()

    if varinit == "previous":
        cov_jump = _inv(np.asarray(hinit, float))
    elif varinit == "prior":
        stdev = np.array(priorstd, float).reshape(-1)
        stdev[np.isinf(stdev)] = math.sqrt(10)
        cov_jump = np.diag(stdev * stdev)
    else:                                                    # 'identity'
        cov_jump = np.diag(np.ones(len(priorstd)) * 0.1)

    old_post_variance = cov_jump
    # Every pass starts from xinit and the initial mean: as in gmhmaxlik.m, old_post_mode and mean_par are never updated in the
    # loop below; only the jump covariance and the scale carry over from one pass to the next.  This was examined on 16 Dec 2026
    # (JDyn proposed it as a Dynare bug, "gmhmaxlik-restarts-from-initial-point") and deliberately NOT registered as a bug (Jacob's
    # decision, 05:44): we read it as Dynare's design, not an oversight.  The reasons:
    #   * The routine's main product is the tuned jump covariance and scale for a later MCMC run (Dynare calls it a "(dirty)
    #     global minimization routine"); restarting each tuning pass from the same point is a legitimate way to estimate that
    #     covariance, and each pass is a long random walk (`number` draws), so its starting point matters little.
    #   * The mode is not lost: each pass keeps the best point it visits, and the final 'LastCall' pass hill-climbs (`nclimb`
    #     draws) from that pass's best point.  What is lost is only a better point found in an EARLIER pass.
    #   * OldPostMean, which is updated in the loop, is used for the printed "Change in the posterior mean", not as an input,
    #     so its being updated is not evidence that OldPostMode was meant to be.  MeanPar enters the recursive mean of
    #     gmhmaxlik_core with weight ~1/number, so restarting it changes almost nothing.
    #   * The name "OldPostMode" and the printed "Mode improvement" between passes do suggest an intent to restart from the
    #     previous mode, so the reading is not certain.  A trial of the alternative (start pass i+1 from pass i's mode and mean)
    #     on the short fs2000 mode_compute=6 test found a slightly LOWER log density at the mode (1100.9 against Dynare's
    #     1104.5); one stochastic run proves little, but it gives no reason to depart from Dynare.
    old_post_mode = xinit
    scale = iscale
    post_mode = post_variance = mode_value = None
    i = 1
    while i <= opts["iterations"]:
        flag = "" if i < opts["iterations"] else "LastCall"
        post_mode, post_variance, scale, post_mean, fc = gmhmaxlik_core(
            fun, old_post_mode, bounds, opts, scale, flag, mean_par, old_post_variance, rng)
        fcount += fc
        mode_value = fun(post_mode)
        fcount += 1
        old_post_variance = post_variance
        i += 1
    if post_variance is None:                                # NumberOfMh < 1: the loop does not run
        raise GmhmaxlikError("'PostVariance' undefined near line 149, column 21")
    hessian = _inv(post_variance)
    return post_mode, hessian, scale, mode_value, fcount
