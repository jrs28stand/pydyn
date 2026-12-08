# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of matlab/optimization/cmaes.m of Dynare 7.2 (cmaes.m, version 3.56.beta, February 2012, Copyright (C) 2001-2012
# Nikolaus Hansen, GPL-3.0-or-later; as modified by the Dynare Team, Copyright (C) 2014-2026 Dynare Team, GPL-3.0-or-later)
# and of the mode_compute = 9 branch of matlab/optimization/dynare_minimize_objective.m (Copyright (C) 2014-2026 Dynare
# Team, GPL-3.0-or-later).  Modified in 2026 for Python (this file keeps the algorithm, the defaults, the order of the
# random draws and the stopping rules of the original).
"""Dynare's CMA-ES (``mode_compute = 9``, ``osr(opt_algo=9)``) with Dynare's default options (``options_.cmaes``).

The population is drawn exactly as ``cmaes.m`` draws it under Octave: ``arz(:,k) = randn(N,1)`` for the offspring
``k = 1 .. lambda``, one after the other, interleaved with the evaluations, from the *normal* stream of an
:class:`pydyn.octave_rng.OctaveRandom` passed in (the results' ``rng``), so that the stream that the later code of the
run (for instance the Monte Carlo IRFs of the ``stoch_simul`` that ``osr`` ends with) draws from is in Octave's state.

Supported: everything ``options_.cmaes`` and the ``optim`` keys of ``dynare_minimize_objective`` reach (``MaxIter``,
``TolFun``, ``TolX``, ``MaxFunEvals``, ``verbosity``, ``SaveFiles``), bounds with the boundary handling of cmaes.m,
``DiagonalOnly``.  Not supported (refused): ``Resume`` (``CMAESResume``), noise handling, active CMA, restarts, parallel
evaluation; no file is written (Dynare sets ``SaveVariables`` and ``LogModulo`` off) and nothing is displayed."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from .refblas import gemm, gemv_n, norm2, seqsum
from .lapack_ref import eigh_dsyev

__all__ = ["cmaes", "cmaes_options", "cmaes_minimize", "CMAESResult", "octave_mod"]


def octave_mod(x, y):
    """Octave's ``mod`` for real scalars (with its treatment of non-integer ``y`` whose ratio is an integer up to ``eps``)."""
    if y == 0:
        return x
    q = x / y
    nq = float(np.round(q)) if abs(q) % 1 != 0.5 else math.floor(abs(q) + 0.5) * np.sign(q)
    if float(np.round(y)) != y and nq != 0 and abs((q - nq) / nq) < np.finfo(float).eps:
        r = 0.0
    else:
        n = math.floor(q)
        tmp = y * n
        r = x - tmp
    if x != y and y != 0:
        r = abs(r) * (1.0 if y > 0 else -1.0) if r != 0 else 0.0
    return r


def cmaes_options(optim=None, silent=False, lbounds=None, ubounds=None) -> dict:
    """``options_.cmaes`` (default_option_values.m) modified by the ``optim`` keys as dynare_minimize_objective.m case 9
    does: ``MaxIter``, ``TolFun``, ``TolX``, ``MaxFunEvals``, ``verbosity``, ``SaveFiles``, ``CMAESResume``."""
    o = {"TolFun": 1e-7, "TolX": 1e-7, "MaxFunEvals": np.inf, "MaxIter": None, "LBounds": lbounds, "UBounds": ubounds,
         "DiagonalOnly": None}
    for k, v in dict(optim or {}).items():
        if k in ("MaxIter", "TolFun", "TolX", "MaxFunEvals"):
            o[k] = float(v)
        elif k in ("verbosity", "SaveFiles"):
            pass                                      # only silence displays / files, which pydyn never writes
        elif k == "CMAESResume":
            if float(v) == 1:
                raise NotImplementedError("optim: CMAESResume=1 (resuming a cmaes run from its variablescmaes.mat) is not supported")
        else:
            warnings.warn(f"cmaes: Unknown option ({k})!")
    return o


@dataclass
class CMAESResult:
    xmin: np.ndarray
    fmin: float
    counteval: int
    stopflag: list
    countiter: int
    bestever_x: np.ndarray
    bestever_f: float
    bestever_evals: int
    out: dict = field(default_factory=dict)


def _xintobounds(x, lb, ub):
    """``xintobounds``: x into [lb, ub] (column vector or matrix of columns); returns (x, idx) with idx = (above ub) - (below lb)."""
    x = np.array(x, float)
    two = x.ndim == 2
    lbx = lb[:, None] if two else lb
    ubx = ub[:, None] if two else ub
    below = x < lbx
    x = np.where(below, np.broadcast_to(lbx, x.shape), x)
    above = x > ubx
    x = np.where(above, np.broadcast_to(ubx, x.shape), x)
    return x, above.astype(float) - below.astype(float)


def _myprctile(inar, perc):
    sar = np.sort(np.asarray(inar, float))
    N = len(sar)
    res = []
    for p in perc:
        if p <= 100 * (0.5 / N):
            res.append(sar[0])
        elif p >= 100 * ((N - 0.5) / N):
            res.append(sar[N - 1])
        else:
            avail = 100 * (np.arange(1, N + 1) - 0.5) / N
            i = int(np.max(np.nonzero(p > avail)[0]))
            res.append(sar[i] + (sar[i + 1] - sar[i]) * (p - avail[i]) / (avail[i + 1] - avail[i]))
    return np.array(res)


def _myrange(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return np.max(x) - np.min(x) if x.size else np.nan


def _octave_median(x):
    x = np.asarray(x, float)
    return np.nan if np.any(np.isnan(x)) else float(np.median(x))


def cmaes(fitfun, xstart, insigma, opts, rng, trace=None) -> CMAESResult:
    """``cmaes (fitfun, xstart, insigma, opts)``: ``fitfun(x)`` returns a float for a column vector; ``opts`` as returned by
    :func:`cmaes_options`; ``rng`` an :class:`pydyn.octave_rng.OctaveRandom` (its normal stream is advanced);
    ``trace(countiter, counteval, sigma, best, xmean)``, if given, is called after every generation."""
    # cmaes.m sets its (unused) default inputs first: definput.xstart = rand(10,1) draws 10 numbers of the uniform stream,
    # which the later uses of that stream (csminwel's cliff perturbations, simult...) continue from
    if hasattr(rng, "rand"):
        rng.rand((10, 1))
    xmean = np.array(xstart, float).ravel()
    N = xmean.size
    insigma = np.array(insigma, float).ravel()
    lbounds = np.full(N, -np.inf) if opts.get("LBounds") is None else np.array(opts["LBounds"], float).ravel()
    ubounds = np.full(N, np.inf) if opts.get("UBounds") is None else np.array(opts["UBounds"], float).ravel()
    if lbounds.size == 1:
        lbounds = np.repeat(lbounds, N)
    if ubounds.size == 1:
        ubounds = np.repeat(ubounds, N)
    inf = np.inf
    # ---- options (defopts of cmaes.m) evaluated as cmaes.m does
    lam = int(math.floor(4 + math.floor(3 * math.log(N))))
    popsize = lam
    lambda_ = lam
    stopFitness = -inf
    stopMaxFunEvals = float(opts.get("MaxFunEvals", inf))
    stopMaxIter = float(opts["MaxIter"]) if opts.get("MaxIter") is not None else 1e3 * (N + 5) ** 2 / math.sqrt(popsize)
    stopFunEvals = inf
    stopIter = inf
    stopTolX = float(opts.get("TolX", 1e-7))
    stopTolUpX = 1e3 * np.max(insigma)
    stopTolFun = float(opts.get("TolFun", 1e-7))
    stopTolHistFun = 1e-11
    stopOnStagnation = True
    stopOnWarnings = True
    stopOnEqualFunctionValues = 2 + N / 3
    arrEqualFunvals = np.zeros(10 + N)
    flgDiagonalOnly = opts.get("DiagonalOnly")
    if flgDiagonalOnly is None:
        flgDiagonalOnly = 0 * (1 + 100 * N / math.sqrt(popsize)) + (1.0 if N >= 1000 else 0.0)
    maxdx = inf
    mindx = 0.0
    if np.any(insigma <= 0):
        raise ValueError("cmaes: Initial search volume (SIGMA) must be greater than zero")
    if np.max(insigma) / np.min(insigma) > 1e6:
        raise ValueError("cmaes: Initial search volume (SIGMA) badly conditioned")
    if insigma.size == 1:
        insigma = np.full(N, insigma[0])
    if insigma.size != N:
        raise ValueError(f"cmaes: input parameter SIGMA should be a scalar or a column vector of size {N}")
    sigma = float(np.max(insigma))
    pc = np.zeros(N)
    ps = np.zeros(N)
    diagD = insigma / np.max(insigma)
    diagC = diagD ** 2
    if flgDiagonalOnly != 1:
        B = np.eye(N)
        BD = B * diagD[None, :]
        C = np.diag(diagC)
    if flgDiagonalOnly:
        B = np.eye(N)                                  # the scalar 1 of cmaes.m: B*zmean = zmean
    fit_hist = np.full(10 + int(math.ceil(3 * 10 * N / lambda_)), np.nan)
    fit_histbest: list = []
    fit_histmedian: list = []
    # ---- boundary handling
    bnd_isactive = bool(np.any(lbounds > -inf) or np.any(ubounds < inf))
    if bnd_isactive:
        if np.any(lbounds > ubounds):
            raise ValueError("cmaes: lower bound found to be greater than upper bound")
        xmean, ti = _xintobounds(xmean, lbounds, ubounds)
        if np.any(ti):
            warnings.warn("Initial point was out of bounds, corrected")
        bnd_weights = np.zeros(N)
        bnd_flgscale = 0
        bnd_scale = np.ones(N)
        idx = (lbounds > -inf) | (ubounds < inf)
        bnd_isbounded = idx.astype(float)
        maxdx = np.minimum(maxdx, (ubounds - lbounds) / 2)
        if np.any(sigma * np.sqrt(diagC) > maxdx):
            fac = np.min(maxdx / np.sqrt(diagC)) / sigma
            sigma = float(np.min(maxdx / np.sqrt(diagC)))
            warnings.warn(f"Initial SIGMA multiplied by the factor {fac:g}, because it was larger than half of one of the "
                          "boundary intervals")
        idx = (lbounds > -inf) & (ubounds < inf)
        if np.any(5 * sigma * np.sqrt(diagC[idx]) < ubounds[idx] - lbounds[idx]):
            warnings.warn("Initial SIGMA is, in at least one coordinate, much smaller than the given boundary intervals. "
                          "For reasonable global search performance SIGMA should be between 0.2 and 0.5 of the bounded "
                          "interval in each coordinate. If all coordinates have lower and upper bounds SIGMA can be empty")
        bnd_dfithist = [1.0]
        bnd_validfitval = 0
        bnd_iniphase = 1
    # ---- initial evaluation (EvalInitialX = yes)
    counteval = 0
    bestever_x = xmean.copy()
    bestever_f = inf
    bestever_evals = counteval
    fit_hist[0] = float(fitfun(xmean))
    counteval += 1
    if fit_hist[0] < bestever_f:
        bestever_x, bestever_f, bestever_evals = xmean.copy(), fit_hist[0], counteval
    chiN = N ** 0.5 * (1 - 1 / (4 * N) + 1 / (21 * N ** 2))
    countiter = 0
    out = {"evals": counteval}
    stopflag: list = []
    lambda_last = None
    xold = xmean.copy()
    arx = np.zeros((N, lambda_))
    arz = np.zeros((N, lambda_))
    arxvalid = np.zeros((N, lambda_))
    ccov1 = ccovmu = 0.0
    fitness_raw = fitness_sel = None
    while not stopflag:
        if countiter == 0 or lambda_ != lambda_last:
            lambda_last = lambda_
            mu = int(math.floor(lambda_ / 2))
            weights = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
            mueff = seqsum(weights) ** 2 / seqsum(weights ** 2)
            weights = weights / seqsum(weights)
            if mueff == lambda_:
                raise ValueError("cmaes: Combination of values for PopSize, ParentNumber and RecombinationWeights is not reasonable")
            cc = (4 + mueff / N) / (N + 4 + 2 * mueff / N)
            cs = (mueff + 2) / (N + mueff + 3)
            ccov1 = 2 / ((N + 1.3) ** 2 + mueff)
            ccovmu = min(1 - ccov1, 2 * (mueff - 2 + 1 / mueff) / ((N + 2) ** 2 + mueff))
            if flgDiagonalOnly < 1:
                flgDiagonalOnly = 0
            if flgDiagonalOnly:
                ccov1_sep = min(1, ccov1 * (N + 1.5) / 3)
                ccovmu_sep = min(1 - ccov1_sep, ccovmu * (N + 1.5) / 3)
            damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (N + 1)) - 1) + cs
            noiseReevals = 0
        countiter += 1
        # ---- generate and evaluate lambda offspring (EvalParallel = no)
        fitness_raw = np.full(lambda_ + noiseReevals, np.nan)
        for k in range(lambda_):
            tries = 0
            while np.isnan(fitness_raw[k]):
                arz[:, k] = rng.randn(N)
                if flgDiagonalOnly:
                    arx[:, k] = xmean + sigma * diagD * arz[:, k]
                else:
                    arx[:, k] = xmean + sigma * gemv_n(BD, arz[:, k])
                if not bnd_isactive:
                    arxvalid[:, k] = arx[:, k]
                else:
                    arxvalid[:, k] = _xintobounds(arx[:, k], lbounds, ubounds)[0]
                fitness_raw[k] = float(fitfun(arxvalid[:, k].copy()))
                tries += 1
                if tries % 100 == 0:
                    warnings.warn(f"{tries} NaN objective function values at evaluation {counteval}")
            counteval += 1
        fitness_sel = fitness_raw.copy()
        # ---- handle boundaries
        if bnd_isactive:
            val = _myprctile(fitness_raw, [25, 75])
            with np.errstate(all="ignore"):
                val = (val[1] - val[0]) / N / (seqsum(diagC) / diagC.size) / sigma ** 2
            if not np.isfinite(val):
                val = max(bnd_dfithist)
            elif val == 0:
                pos = [v for v in bnd_dfithist if v > 0]
                val = min(pos)
            elif bnd_validfitval == 0:
                bnd_dfithist = []
                bnd_validfitval = 1
            if len(bnd_dfithist) < 20 + (3 * N) / lambda_:
                bnd_dfithist = bnd_dfithist + [val]
            else:
                bnd_dfithist = bnd_dfithist[1:] + [val]
            tx, ti = _xintobounds(xmean, lbounds, ubounds)
            if bnd_iniphase:
                if np.any(ti):
                    bnd_weights[bnd_isbounded != 0] = 2.0002 * _octave_median(bnd_dfithist)
                    if bnd_flgscale == 0:
                        dd = diagC
                        ib = np.nonzero(bnd_isbounded)[0]
                        dd = dd[ib] / np.mean(dd)
                        bnd_weights[ib] = bnd_weights[ib] / dd
                    if bnd_validfitval and countiter > 2:
                        bnd_iniphase = 0
            if np.any(ti):
                tx = xmean - tx
                idx = (ti != 0) & (np.abs(tx) > 3 * max(1, math.sqrt(N) / mueff) * sigma * np.sqrt(diagC))
                idx = idx & (np.sign(tx) == np.sign(xmean - xold))
                bnd_weights[idx] = 1.2 ** min(1, mueff / 10 / N) * bnd_weights[idx]
            if bnd_flgscale != 0:
                bnd_scale = np.exp(0.9 * (np.log(diagC) - np.mean(np.log(diagC))))
            bnd_arpenalty = (bnd_weights / bnd_scale) @ (arxvalid - arx) ** 2
            fitness_sel = fitness_raw + bnd_arpenalty
        # ---- sort by fitness
        fit_idx = np.argsort(fitness_raw, kind="stable")
        fitness_raw = fitness_raw[fit_idx]
        fit_idxsel = np.argsort(fitness_sel, kind="stable")
        fitness_sel = fitness_sel[fit_idxsel]
        fit_hist[1:] = fit_hist[:-1].copy()
        fit_hist[0] = fitness_raw[0]
        if len(fit_histbest) < 120 + int(math.ceil(30 * N / lambda_)) or (countiter % 5 == 0 and len(fit_histbest) < 2e4):
            fit_histbest = [fitness_raw[0]] + fit_histbest
            fit_histmedian = [_octave_median(fitness_raw)] + fit_histmedian
        else:
            fit_histbest[1:] = fit_histbest[:-1]
            fit_histmedian[1:] = fit_histmedian[:-1]
            fit_histbest[0] = fitness_raw[0]
            fit_histmedian[0] = _octave_median(fitness_raw)
        # ---- selection and recombination
        xold = xmean.copy()
        sel = fit_idxsel[:mu]
        xmean = gemv_n(arx[:, sel], weights)
        zmean = gemv_n(arz[:, sel], weights)
        fmean = fitness_sel[0] if mu == 1 else np.nan
        # ---- cumulation: update evolution paths
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (gemv_n(B, zmean) if not flgDiagonalOnly else zmean)
        hsig = float(norm2(ps) / math.sqrt(1 - (1 - cs) ** (2 * countiter)) / chiN < 1.4 + 2 / (N + 1))
        pc = (1 - cc) * pc + hsig * (math.sqrt(cc * (2 - cc) * mueff) / sigma) * (xmean - xold)
        # ---- adapt covariance matrix
        negccov = 0.0
        if ccov1 + ccovmu > 0:
            if flgDiagonalOnly:
                diagC = ((1 - ccov1_sep - ccovmu_sep + (1 - hsig) * ccov1_sep * cc * (2 - cc)) * diagC
                         + ccov1_sep * pc ** 2
                         + ccovmu_sep * (diagC * ((arz[:, sel] ** 2) @ weights)))
                diagD = np.sqrt(diagC)
            else:
                arpos = (arx[:, sel] - xold[:, None]) / sigma
                C = ((1 - ccov1 - ccovmu + (1 - hsig) * ccov1 * cc * (2 - cc)) * C
                     + np.outer(ccov1 * pc, pc)
                     + gemm(ccovmu * arpos, weights[:, None] * arpos.T))
                diagC = np.diag(C).copy()
        # ---- adapt sigma
        sigma = sigma * math.exp(min(1.0, (math.sqrt(seqsum(ps ** 2)) / chiN - 1) * cs / damps))
        # ---- update B and D from C
        if (not flgDiagonalOnly) and (ccov1 + ccovmu + negccov) > 0 and \
                octave_mod(float(countiter), 1 / (ccov1 + ccovmu + negccov) / N / 10) < 1:
            C = np.triu(C) + np.triu(C, 1).T
            evals, B = eigh_dsyev(C)                 # Octave's eig: reference LAPACK dsyev('V','U'), its eigenvector signs
            diagD = np.array(evals, float)
            if np.any(~np.isfinite(diagD)):
                raise ValueError(f"cmaes: function eig returned non-finite eigenvalues, cond(C)={np.linalg.cond(C):g}")
            if np.any(~np.isfinite(B)):
                raise ValueError(f"cmaes: function eig returned non-finite eigenvectors, cond(C)={np.linalg.cond(C):g}")
            if np.min(diagD) <= 0:
                if stopOnWarnings:
                    stopflag.append("warnconditioncov")
                else:
                    warnings.warn(f"Iteration {countiter}: Eigenvalue (smaller) zero")
                    diagD[diagD < 0] = 0
                    tmp = np.max(diagD) / 1e14
                    C = C + tmp * np.eye(N)
                    diagD = diagD + tmp
            if np.max(diagD) > 1e14 * np.min(diagD):
                if stopOnWarnings:
                    stopflag.append("warnconditioncov")
                else:
                    warnings.warn(f"Iteration {countiter}: condition of C at upper limit")
                    tmp = np.max(diagD) / 1e14 - np.min(diagD)
                    C = C + tmp * np.eye(N)
                    diagD = diagD + tmp
            diagC = np.diag(C).copy()
            diagD = np.sqrt(diagD)
            BD = B * diagD[None, :]
        # ---- align/rescale order of magnitude of scales of sigma and C
        if sigma > 1e10 * np.max(diagD):
            fac = sigma / np.max(diagD)
            sigma = sigma / fac
            pc = fac * pc
            diagD = fac * diagD
            if not flgDiagonalOnly:
                C = fac ** 2 * C
                BD = B * diagD[None, :]
            diagC = fac ** 2 * diagC
        if flgDiagonalOnly > 1 and countiter > flgDiagonalOnly:
            flgDiagonalOnly = 0
            B = np.eye(N)
            BD = np.diag(diagD)
            C = np.diag(diagC)
        # ---- numerical error management
        if np.any(sigma * np.sqrt(diagC) > maxdx):
            sigma = float(np.min(maxdx / np.sqrt(diagC)))
        if np.any(sigma * np.sqrt(diagC) < mindx):
            sigma = float(np.max(mindx / np.sqrt(diagC)) * math.exp(0.05 + cs / damps))
        if np.any(xmean == xmean + 0.2 * sigma * np.sqrt(diagC)):
            if stopOnWarnings:
                stopflag.append("warnnoeffectcoord")
            else:
                warnings.warn(f"Iteration {countiter}: coordinate axis std deviation too low")
                flat = (xmean == xmean + 0.2 * sigma * np.sqrt(diagC))
                if flgDiagonalOnly:
                    diagC = diagC + (ccov1_sep + ccovmu_sep) * (diagC * flat)
                else:
                    C = C + (ccov1 + ccovmu) * np.diag(diagC * flat)
                sigma = sigma * math.exp(0.05 + cs / damps)
        if flgDiagonalOnly:
            tmp = 0.1 * sigma * diagD
        else:
            tmp = 0.1 * sigma * BD[:, int(math.floor(octave_mod(float(countiter), float(N))))]
        if np.all(xmean == xmean + tmp):
            i = int(math.floor(octave_mod(float(countiter), float(N))))
            if stopOnWarnings:
                stopflag.append("warnnoeffectaxis")
            else:
                warnings.warn(f"Iteration {countiter}: main axis standard deviation {sigma * diagD[i]:g} has no effect")
                sigma = sigma * math.exp(0.2 + cs / damps)
        if fitness_sel[0] == fitness_sel[int(math.ceil(0.1 + lambda_ / 4))]:
            if stopOnEqualFunctionValues:
                arrEqualFunvals = np.concatenate([[countiter], arrEqualFunvals[:-1]])
                if arrEqualFunvals[-1] > countiter - 3 * len(arrEqualFunvals):
                    stopflag.append("equalfunvals")
            else:
                sigma = sigma * math.exp(0.2 + cs / damps)
        if countiter > 2 and _myrange(np.concatenate([fit_hist, [fitness_sel[0]]])) == 0:
            if stopOnWarnings:
                stopflag.append("warnequalfunvalhist")
            else:
                warnings.warn(f"Iteration {countiter}: equal function values in history at maximal main axis sigma "
                              f"{sigma * np.max(diagD):g}")
                sigma = sigma * math.exp(0.2 + cs / damps)
        # ---- keep overall best solution
        out["evals"] = counteval
        out["countiter"] = countiter
        if fit_hist[0] < bestever_f:
            bestever_x = arxvalid[:, fit_idx[0]].copy()
            bestever_f = float(fit_hist[0])
            bestever_evals = counteval + int(fit_idx[0] + 1) - lambda_
        # ---- set stop flag
        if fitness_raw[0] <= stopFitness:
            stopflag.append("fitness")
        if counteval >= stopMaxFunEvals:
            stopflag.append("maxfunevals")
        if countiter >= stopMaxIter:
            stopflag.append("maxiter")
        if np.all(sigma * np.maximum(np.abs(pc), np.sqrt(diagC)) < stopTolX):
            stopflag.append("tolx")
        if np.any(sigma * np.sqrt(diagC) > stopTolUpX):
            stopflag.append("tolupx")
        if sigma * np.max(diagD) == 0:
            stopflag.append("bug")
        if countiter > 2 and _myrange(np.concatenate([fitness_sel, fit_hist])) <= stopTolFun:
            stopflag.append("tolfun")
        if countiter >= len(fit_hist) and _myrange(fit_hist) <= stopTolHistFun:
            stopflag.append("tolhistfun")
        l = int(math.floor(len(fit_histbest) / 3))
        if (stopOnStagnation and countiter > N * (5 + 100 / lambda_) and len(fit_histbest) > 100
                and _octave_median(fit_histmedian[:l]) >= _octave_median(fit_histmedian[len(fit_histmedian) - l - 1:])
                and _octave_median(fit_histbest[:l]) >= _octave_median(fit_histbest[len(fit_histbest) - l - 1:])):
            stopflag.append("stagnation")
        if counteval >= stopFunEvals or countiter >= stopIter:
            stopflag.append("stoptoresume")
        out["stopflag"] = list(stopflag)
        if trace is not None:
            trace(countiter, counteval, sigma, float(fitness_raw[0]), xmean.copy())
    # ---- final procedures: evaluate xmean and return the best recent point
    fmin = float(fitness_raw[0])
    xmin = arxvalid[:, fit_idx[0]].copy()
    if len(stopflag) > sum(1 for s in stopflag if s == "stoptoresume"):
        xm = _xintobounds(xmean, lbounds, ubounds)[0]
        fmean_final = float(fitfun(xm.copy()))
        counteval += 1
        if fmean_final < fitness_raw[0]:
            fmin = fmean_final
            xmin = xm.copy()
        if fmean_final < bestever_f:
            bestever_x, bestever_f, bestever_evals = xm.copy(), fmean_final, counteval
    return CMAESResult(xmin=xmin, fmin=fmin, counteval=counteval, stopflag=stopflag, countiter=countiter,
                       bestever_x=bestever_x, bestever_f=bestever_f, bestever_evals=bestever_evals, out=out)


def cmaes_minimize(fun, start, bounds, optim, rng, silent=True, trace=None):
    """``dynare_minimize_objective`` case 9: CMA-ES from ``start`` with the initial standard deviations
    ``0.2 * (ub - lb)`` (0.01 where a bound is infinite, the largest ones scaled down by 0.9 until the ratio of the
    largest to the smallest is at most 1e6).  ``bounds`` is ``None`` or an ``n x 2`` array.  Returns
    ``(x, fval, exitflag, info)`` with ``info`` a dict of ``iterations``, ``funcCount`` and ``message``."""
    start = np.array(start, float).ravel()
    n = start.size
    if bounds is None:
        lb = np.full(n, -np.inf)
        ub = np.full(n, np.inf)
    else:
        b = np.asarray(bounds, float)
        lb, ub = b[:, 0].copy(), b[:, 1].copy()
    with np.errstate(invalid="ignore"):
        H0 = (ub - lb) * 0.2
    H0[~np.isfinite(H0)] = 0.01
    while np.max(H0) / np.min(H0) > 1e6:
        H0[H0 == np.max(H0)] = 0.9 * H0[H0 == np.max(H0)]
    opts = cmaes_options(optim, silent, lb, ub)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Initial SIGMA")
        res = cmaes(fun, start, H0, opts, rng, trace)
    msg = res.stopflag
    if "tolfun" in msg or "tolx" in msg:
        exitflag = 1
    elif "warnconditioncov" in msg:
        exitflag = 2
    else:
        exitflag = -1
    return (res.bestever_x, res.bestever_f, exitflag,
            {"iterations": res.countiter, "funcCount": res.out["evals"] + 1, "message": " ".join(msg)})
