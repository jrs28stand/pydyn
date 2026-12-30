# This file is part of pydyn.
#
# It is a Python port of matlab/optimization/{newrat, mr_hessian, mr_gstep}.m of Dynare 7.2 (Copyright (C) 2004-2026
# Dynare Team, https://www.dynare.org), modified in 2026. The line search and the BFGS
# update are those of pydyn.estimation (ports of csminit1.m and bfgsi1.m).
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's default optimiser ``mode_compute=5`` (newrat): Newton-like iterations with an
outer-product-of-gradients Hessian built from the contributions of every observation to the likelihood
(``mr_hessian.m``), line searches of csminwel, univariate gradient steps (``mr_gstep.m``) and Dynare's safeguards.

The objective ``fcn(x)`` returns ``(fval, code, penalty, contributions)``: minus the log posterior kernel, Dynare's
``info(1)`` and ``info(4)`` (where ``code`` is non-zero the value used is the current penalty plus ``penalty``,
``penalty_objective_function.m``) and the vector ``[-log prior; minus the log density of every observation]``
(``DLIK`` of ``dsge_likelihood.m``; ``None`` where the objective is not defined). :func:`estimation_objective` builds it
for an :class:`~pydyn.estimation.Estimation`.
"""
from __future__ import annotations

import numpy as np

__all__ = ["newrat", "mr_hessian", "mr_gstep", "estimation_objective", "default_hess_info"]

_EPS = np.finfo(float).eps


def _sum_sq(v):
    """check_bounds_and_definiteness_estimation.m: sum((lb(k)-x(k)).^2) as Octave computes it."""
    from .refblas import sum_sq_indexed
    return sum_sq_indexed(v)


def _per_obs(est):
    """The univariate filter's one density per observation (dsge_likelihood.m's DLIK) where the estimation class offers it."""
    fn = getattr(est._minus_loglik, "__func__", est._minus_loglik)
    has = _HAS_PER_OBS.get(fn)
    if has is None:
        import inspect
        has = _HAS_PER_OBS[fn] = "per_observation" in inspect.signature(fn).parameters
    return {"per_observation": True} if has else {}


_HAS_PER_OBS: dict = {}


def has_contributions(est):
    """Whether the objective is ``dsge_likelihood`` (which returns the per-period contributions DLIK).  The others return DLIK = []:
    dsge_conditional_likelihood_1.m, dsge_var_likelihood.m, non_linear_dsge_likelihood.m (pydyn.nonlinear_estimation, the particle
    filters) and IVF_posterior.m.  dsge_likelihood.m also gives those of OccBin's piecewise Kalman filter (and of the linear one)."""
    options = getattr(est, "options", {})
    d = options.get("dsge_var")
    if (d is not None and d is not False) or options.get("conditional_likelihood"):
        return False
    occbin_pkf = getattr(est, "linear_likelihood", False) or (
        getattr(est, "handles_occbin", False) and not getattr(est, "inversion_filter", True)
        and getattr(est, "obc_filter", None) in ("default", "piecewise_kalman"))
    return occbin_pkf or not hasattr(est, "run_filter")


def estimation_objective(est, bounds=None, counter=None):
    """``dsge_likelihood`` for newrat: ``x -> (fval, code, penalty, contributions)`` with ``contributions`` =
    ``[-log prior; minus the log density of each observation after the presample]``."""
    from .estimation import _Rejected

    if getattr(est, "_block", False):             # a TaRB block (estimation.BlockEstimation): its own objective
        def fb(theta):
            if counter is not None:
                counter[0] += 1
            if getattr(est, "_contributions", None) is not None:      # dsge_likelihood of the full vector, DLIK included
                return est._contributions(theta)
            fval, code, pen = est.objective(theta)
            return fval, code, pen, None
        return fb
    if getattr(est, "no_contributions", False):   # method_of_moments (pydyn.mom): mom.objective_function returns df = []
        def fm(theta):
            if counter is not None:
                counter[0] += 1
            fval, code, pen = est.objective(np.asarray(theta, float), bounds)
            return fval, code, pen, None
        return fm
    lb, ub = (est.lb, est.ub) if bounds is None else bounds
    d = est.options.get("dsge_var") if hasattr(est, "options") else None
    contributions = has_contributions(est)

    def f(theta):
        if counter is not None:
            counter[0] += 1
        theta = np.asarray(theta, float)
        if np.any(theta < lb):
            k = theta < lb
            return np.inf, 41, _sum_sq(lb[k] - theta[k]), None
        if np.any(theta > ub):
            k = theta > ub
            return np.inf, 42, _sum_sq(theta[k] - ub[k]), None
        try:
            with np.errstate(all="ignore"):
                if d is not None and d is not False:          # (it has no per-period likelihood at all)
                    LIK, lik = est._minus_loglik(theta), None
                else:
                    LIK, lik = est._minus_loglik(theta, return_lik=True, **_per_obs(est))
        except (_Rejected, FloatingPointError, np.linalg.LinAlgError) as exc:
            return np.inf, getattr(exc, "code", 45) or 45, getattr(exc, "penalty", 0.1), None
        lp = est.log_prior(theta)
        if not np.isfinite(lp):
            return np.inf, 40, 0.1, None
        fval = float(LIK) - lp
        if est.options.get("endogenous_prior"):   # dsge_likelihood: in fval, not in DLIK
            try:
                fval -= float(est._endogenous_prior(theta))
            except Exception as exc:              # noqa: BLE001 - as any other failure of the objective
                return np.inf, getattr(exc, "code", 45) or 45, getattr(exc, "penalty", 0.1), None
        if getattr(est, "prior_restrictions", None) is not None:      # dsge_likelihood: <fname>_prior_restrictions.m, in fval
            try:
                fval -= float(est.prior_restrictions(theta))
            except Exception as exc:              # noqa: BLE001 - as any other failure of the objective
                return np.inf, getattr(exc, "code", 45) or 45, getattr(exc, "penalty", 0.1), None
        if not contributions:
            return fval, 0, 0.0, None
        return fval, 0, 0.0, np.concatenate([[-lp], np.asarray(lik, float).ravel()])
    return f


def default_hess_info(n, gradient_epsilon=1e-6, gstep=(1e-2, 1.0), tol_gstep=np.nan, tol_gstep_rel=np.nan, crit=1e-5,
                      robust=False):
    """``hess_info`` as ``dynare_minimize_objective.m`` sets it for newrat."""
    return dict(gstep=gstep, htol=crit if np.isnan(tol_gstep) else tol_gstep, htol_rel=tol_gstep_rel,
                h1=gradient_epsilon * np.ones(n), robust=robust)


def _exact():
    from . import reflapack as _rl
    return _rl.exact()


def _norm(v):
    """Octave's ``norm`` of a vector (scaled sum of squares, ``refblas.norm2``)."""
    from .refblas import norm2
    return norm2(v)


def _octave_spd(A):
    return A.shape[0] == A.shape[1] and np.array_equal(A, A.T) and np.all(np.diag(A) > 0)


def _factor(A):
    """Octave's choice of factorisation for ``A \\ b`` and ``inv(A)``: Cholesky for a symmetric matrix with a positive
    diagonal when it succeeds, else LU; and whether Octave calls the matrix singular (``rcond + 1 == 1``)."""
    from scipy.linalg import lapack
    anorm = float(np.max(np.sum(np.abs(A), axis=0))) if A.size else 0.0
    if _octave_spd(A):
        c, info = lapack.dpotrf(A, lower=0)
        if info == 0:
            rc, _ = lapack.dpocon(c, anorm)
            return ("chol", c), (rc + 1.0 == 1.0 or np.isnan(rc))
    lu, piv, info = lapack.dgetrf(A)
    if info > 0:
        return ("lu", (lu, piv)), True
    rc, _ = lapack.dgecon(lu, anorm)
    return ("lu", (lu, piv)), (rc + 1.0 == 1.0 or np.isnan(rc))


def _mldivide(A, B):
    """MATLAB's ``A \\ B`` as Octave computes it: Cholesky (``dpotrf``/``dpotrs``) for a symmetric matrix with a positive
    diagonal when it is positive definite, LU otherwise; a matrix singular to machine precision gets a warning and the
    minimum-norm least-squares solution (``dgelsd``), as Octave's ``mldivide`` does.  With the reference LAPACK
    (``reflapack.exact()``) Octave's own routines and matrix-type probe are used, bit for bit."""
    from scipy.linalg import lapack
    from . import reflapack as _rl
    if _rl.exact():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _rl.OctaveSingularWarning)
            return _rl.mldivide(A, B)
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    (kind, fac), singular = _factor(A)
    if singular:
        import warnings
        warnings.warn("matrix singular to machine precision")
        return np.linalg.lstsq(A, B, rcond=-1)[0]
    if kind == "chol":
        x, _ = lapack.dpotrs(fac, B, lower=0)
        return x
    x, _ = lapack.dgetrs(fac[0], fac[1], B)
    return x


def _inv(A):
    """Octave's ``inv``: through the Cholesky factor (``dpotri``) for a symmetric positive definite matrix, LU otherwise;
    a matrix singular to machine precision gives a matrix of Inf (with a warning), as in Octave."""
    from scipy.linalg import lapack
    from . import reflapack as _rl
    A = np.asarray(A, float)
    if A.size == 0:
        return A.copy()
    if _rl.exact() and A.shape[0] < 64 and np.all(np.isfinite(A)):   # Octave's inv (pydyn.octave_la: reference LAPACK order)
        from . import octave_la as _ola
        iA = _ola.inv(A)
        return np.full(A.shape, np.inf) if iA is None else iA
    (kind, fac), singular = _factor(A)
    if singular:
        import warnings
        warnings.warn("matrix singular to machine precision")
        return np.full(A.shape, np.inf)
    if kind == "chol":
        inv, _ = lapack.dpotri(fac, lower=0)
        return np.triu(inv) + np.triu(inv, 1).T
    inv, _ = lapack.dgetri(fac[0], fac[1])
    return inv


def _pen(fcn, x, penalty):
    fval, code, pen, contrib = fcn(x)
    if code:
        return penalty + pen, False, None
    return fval, True, contrib


def _check_bounds(x, bounds, tiny):
    x = np.array(x, float)
    k = x >= bounds[:, 1]
    x[k] = bounds[k, 1] - tiny
    k = x <= bounds[:, 0]
    x[k] = bounds[k, 0] + tiny
    return x


def _csminit(fcn, x0, penalty, f0, g0, H0, log):
    from .estimation import _csminit as csminit1
    return csminit1(lambda x: _pen(fcn, x, penalty)[0], np.asarray(x0, float), f0, np.asarray(g0, float), False,
                    np.asarray(H0, float), log)


def mr_hessian(x, fcn, penalty, hflag, htol0, hess_info, bounds, prior_std):
    """``mr_hessian.m``: numerical gradient with adaptive steps and the outer-product-of-gradients Hessian.

    Returns ``(hessian_mat, gg, htol1, ihh, hh_mat0, hh1, hess_info, fcount)`` with ``hessian_mat`` flattened in
    MATLAB's (column-major) order, or ``None`` (and ``ihh``, ``hh_mat0``, ``hh1``) when the objective gives no
    contributions at ``x``."""
    hess_info = dict(hess_info)
    hess_info["h1"] = np.array(hess_info["h1"], float)
    x = np.asarray(x, float)
    n = x.size
    fcount = 1
    f0, _, ff0 = _pen(fcn, x, penalty)
    h2 = bounds[:, 1] - bounds[:, 0]
    hmax = np.minimum(bounds[:, 1] - x, x - bounds[:, 0])
    opg = ff0 is not None
    hess_info["h1"] = np.minimum(hess_info["h1"], 0.9 * hmax)
    if htol0 < hess_info["htol"]:
        hess_info["htol"] = htol0
    htol1 = None
    if not np.isnan(hess_info["htol_rel"]):
        htol1 = hess_info["htol"]
        hess_info["htol"] = abs(hess_info["htol_rel"] * f0)
    xh1 = x.copy()
    f1, f_1 = np.zeros(n), np.zeros(n)
    if opg:
        ggh = np.zeros((ff0.size, n))
        ff1 = ff_1 = np.zeros(ff0.size)
    hhtol = hess_info["htol"] * np.ones(n)
    h1 = hess_info["h1"]
    i = 0
    while i < n:
        i += 1
        k = i - 1
        hess_info["htol"] = hhtol[k]
        htol = hess_info["htol"]
        h10 = h1[k]
        hcheck = 0
        xh1[k] = x[k] + h1[k]
        fx, _, ffx = _pen(fcn, xh1, penalty)
        fcount += 1
        dx = [fx - f0]
        ic = 0
        icount = 0
        h0 = [h1[k]]
        istoobig = [False]
        istoosmall = [False]
        give_it_up = False
        it = 0                                    # 0-based index of the last entry of dx / h0
        while ((abs(dx[it]) < 0.5 * htol or abs(dx[it]) > 3 * htol) and icount < 10 and ic == 0
               and hmax[k] > 2 * 1e-10 and not give_it_up):
            icount += 1
            istoobig[it] = False
            istoosmall[it] = False
            if abs(dx[it]) < 0.5 * htol:
                istoosmall[it] = True
                if h1[k] == 0.9 * hmax[k]:
                    give_it_up = True
                htmp = 0.9 * htol / abs(dx[it]) * h1[k] if abs(dx[it]) != 0 else 2.1 * h1[k]
                htmp = min(htmp, 0.9 * hmax[k])
                big = [h for h, b in zip(h0, istoobig) if b]
                if any(h != 0 for h in big):
                    htmp = 0.5 * (min(big) + max(h for h, s in zip(h0, istoosmall) if s))
                h1[k] = max(htmp, 1e-10)
                xh1[k] = x[k] + h1[k]
                fx, _, ffx = _pen(fcn, xh1, penalty)
                fcount += 1
            if abs(dx[it]) > 3 * htol:
                istoobig[it] = True
                htmp = htol / abs(dx[it]) * h1[k]
                small = [h for h, s in zip(h0, istoosmall) if s]
                if any(h != 0 for h in small):
                    htmp = 0.5 * (min(h for h, b in zip(h0, istoobig) if b) + max(small))
                h1[k] = max(htmp, 1e-10)
                xh1[k] = x[k] + h1[k]
                fx, _, ffx = _pen(fcn, xh1, penalty)
                fcount += 1
                itr = 0
                while (fx - f0) == 0 and itr < 50:
                    h1[k] = h1[k] * 2
                    xh1[k] = x[k] + h1[k]
                    fx, _, ffx = _pen(fcn, xh1, penalty)
                    fcount += 1
                    ic = 1
                    itr += 1
            it += 1
            dx.append(fx - f0)
            h0.append(h1[k])
            istoobig.append(False)
            istoosmall.append(False)
            if h1[k] < 1e-12 * min(1, h2[k]) and h1[k] < 0.9 * hmax[k]:
                ic = 1
                hcheck = 1
        if icount == 10 or h1[k] == 1e-10:
            istoobig[it] = abs(dx[it]) > 3 * htol
            istoosmall[it] = abs(dx[it]) < 0.5 * htol
            if any(istoobig) and (istoosmall[it] or istoobig[it]):
                cand = [(d, j) for j, (d, b) in enumerate(zip(dx, istoobig)) if b]
                ddx = min(d for d, _ in cand)
                ij = [d for d, _ in cand].index(ddx)
                fx = f0 + ddx
                h1[k] = h0[ij]                    # Dynare indexes h0 with the position among the too-big steps
        f1[k] = fx
        if opg:
            ff1 = (np.ones(ff0.size) * fx / ff0.size) if (ffx is None or np.any(np.isnan(ffx))) else ffx
        xh1[k] = x[k] - h1[k]
        fx, _, ffx = _pen(fcn, xh1, penalty)
        fcount += 1
        f_1[k] = fx
        if opg:
            ff_1 = (np.ones(ff0.size) * fx / ff0.size) if (ffx is None or np.any(np.isnan(ffx))) else ffx
            ggh[:, k] = (ff1 - ff_1) / (2 * h1[k])
        xh1[k] = x[k]
        if hcheck and hess_info["htol"] < 1:
            hess_info["htol"] = min(1, max(min(abs(np.array(dx))) * 2, hess_info["htol"] * 10))
            h1[k] = h10
            hhtol[k] = hess_info["htol"]
            i -= 1
    hess_info["h1"] = h1
    gg = (f1 - f_1) / (2 * h1)
    if opg:
        if hflag == 2:
            raise NotImplementedError("mr_hessian with hflag=2 (mixed second-order Hessian) is not ported")
        hessian_mat = None
        if hflag == 1:
            hm = np.zeros(n * n)
            for i in range(n):
                dum = (f1[i] + f_1[i] - 2 * f0) / (h1[i] * h1[i])
                hm[i * n + i] = dum
                if dum <= _EPS:
                    hm[i * n + i] = max(_EPS, gg[i] ** 2)
            hessian_mat = hm
        gga = ggh * (2 * h1)[None, :]
        A = np.diag(2 * h1)
        if _exact():                      # gga'*gga and ggh'*ggh (dsyrk), A'*(hh_mat\A): Octave's operators
            from . import reflapack as _rl
            hh_mat = _rl.mtimes(gga, gga, ta=True, same=True)
            hh_mat0 = _rl.mtimes(ggh, ggh, ta=True, same=True)
            ihh = _rl.mtimes(A, _mldivide(hh_mat, A), ta=True)
        else:
            hh_mat = gga.T @ gga
            hh_mat0 = ggh.T @ ggh
            ihh = A.T @ _mldivide(hh_mat, A)
        if hflag > 0 and _exact() and np.min(np.linalg.eigvals(hessian_mat.reshape(n, n, order="F")).real) > 0:
            # the m-file's statements with Octave's operations: A = diag(2*h1) is a diagonal-matrix object (products with it
            # scale rows/columns, inv is the reciprocal), min ignores NaN, log10 and 10^x are the C library's, and
            # inv_A'/igg is mrdivide, (igg' \ inv_A')'
            import math
            from . import reflapack as _rl
            hh = hessian_mat.reshape(n, n, order="F")
            a2 = 2 * h1
            hh0 = (a2[:, None] * hh) * a2[None, :]
            sd0 = np.sqrt(np.diag(hh0))
            sd = np.sqrt(np.diag(hh_mat))
            hh_mat = hh_mat / np.outer(sd, sd) * np.outer(sd0, sd0)
            ihh = a2[:, None] * _mldivide(hh_mat, A)
            sd = np.sqrt(np.diag(ihh))
            sdh = np.sqrt(1 / np.diag(hh))
            ps = np.asarray(prior_std, float)
            sd0 = np.array(sd0, float)
            for j in range(len(sd)):
                pj, sj = float(ps[j]), float(sd[j])
                m_ = sj if pj != pj else (pj if sj != sj else min(pj, sj))           # Octave's min ignores NaN
                lg = (math.log10(m_) if m_ > 0 else float(np.log10(m_))) + (math.log10(sdh[j]) if sdh[j] > 0 else float(np.log10(sdh[j])))
                sd0[j] = 10.0 ** (0.5 * lg)
            inv_a = 1.0 / a2
            ihh = ihh / np.outer(sd, sd) * np.outer(sd0, sd0)
            igg = (inv_a[:, None] * ihh) * inv_a[None, :]
            hh_mat0 = _rl.mldivide(igg, np.diag(inv_a), trans=True).T * inv_a[None, :]     # xdiv: igg.solve(.., blas_trans)
        elif hflag > 0 and np.min(np.linalg.eigvals(hessian_mat.reshape(n, n, order="F")).real) > 0:
            hh = hessian_mat.reshape(n, n, order="F")
            hh0 = A @ hh @ A.T
            sd0 = np.sqrt(np.diag(hh0))
            sd = np.sqrt(np.diag(hh_mat))
            hh_mat = hh_mat / np.outer(sd, sd) * np.outer(sd0, sd0)
            ihh = A.T @ _mldivide(hh_mat, A)
            sd = np.sqrt(np.diag(ihh))
            sdh = np.sqrt(1 / np.diag(hh))
            sd0 = np.minimum(np.asarray(prior_std, float), sd)
            sd0 = 10 ** (0.5 * (np.log10(sd0) + np.log10(sdh)))
            inv_A = np.linalg.inv(A)
            ihh = ihh / np.outer(sd, sd) * np.outer(sd0, sd0)
            igg = inv_A.T @ ihh @ inv_A
            hh_mat0 = inv_A.T @ np.linalg.inv(igg) @ inv_A
        if hflag < 2:
            hessian_mat = hh_mat0.ravel(order="F")
        if np.any(np.isnan(hessian_mat)):
            hh_mat0 = np.eye(n)
            ihh = hh_mat0
            hessian_mat = hh_mat0.ravel(order="F")
        hh1 = h1.copy()
    else:
        hessian_mat = ihh = hh_mat0 = hh1 = None
    if np.isnan(hess_info["htol_rel"]):
        htol1 = hhtol
    return hessian_mat, gg, htol1, ihh, hh_mat0, hh1, hess_info, fcount


def mr_gstep(h1, x, bounds, fcn, penalty, htol0, gradient_epsilon, robust, log):
    """``mr_gstep.m``: a line search along every coordinate in turn. Returns ``(f0, x, ig, fcount)``."""
    x = np.array(x, float)
    n = x.size
    h1 = gradient_epsilon * np.ones(n) if h1 is None else np.asarray(h1, float)
    htol = 1e-6 * np.ones(n) if htol0 is None else np.asarray(htol0, float) * np.ones(n)
    fcount = 1
    f0 = _pen(fcn, x, penalty)[0]
    xh1 = x.copy()
    ig = np.zeros(n, int)
    for i in range(n):
        xh1[i] = x[i] + h1[i]
        f1 = _pen(fcn, xh1, penalty)[0]
        xh1[i] = x[i] - h1[i]
        f_1 = _pen(fcn, xh1, penalty)[0]
        fcount += 2
        gg = np.zeros(n)
        hh = np.zeros(n)
        gg[i] = (f1 - f_1) / (2 * h1[i])
        hh[i] = 1 / max(1e-9, abs((f1 + f_1 - 2 * f0) / (h1[i] * h1[i])))
        if gg[i] * (hh[i] * gg[i]) / 2 > htol[i]:
            ff, xx, fc, retcode = _csminit(fcn, x, penalty, f0, gg, np.diag(hh), log)
            fcount += fc
            if retcode and robust:
                if abs(x[i]) < 1e-6:
                    xa = np.linspace(x[i] / 2, np.sign(x[i]) * 1e-6 * 3 / 2, 7)
                else:
                    xa = np.linspace(x[i] / 2, x[i] * 3 / 2, 7)
                fa = np.full(7, np.nan)
                for k in range(7):
                    xh1[i] = xa[k]
                    fa[k] = _pen(fcn, xh1, penalty)[0]
                    fcount += 1
                b = np.linalg.lstsq(np.column_stack([np.ones(7), xa, xa * xa / 2]), fa, rcond=None)[0]
                gg[i] = x[i] * b[2] + b[1]
                hh[i] = 1 / b[2]
                ff2, xx2, fc, _ = _csminit(fcn, x, penalty, f0, gg, np.diag(hh), log)
                fcount += fc
                if ff2 < ff:
                    ff, xx = ff2, xx2
                if np.min(fa) < ff:
                    im = int(np.argmin(fa))
                    ff = fa[im]
                    xx = np.array(xx, float)
                    xx[i] = xa[im]
            ig[i] = 1
            if robust:
                if not np.array_equal(xx, _check_bounds(xx, bounds, 1e-10)):
                    xx = _check_bounds(xx, bounds, 1e-10)
                    xx[i] = min(xx[i] + h1[i], 0.5 * (xx[i] + x[i])) if xx[i] < x[i] else \
                        max(xx[i] - h1[i], 0.5 * (xx[i] + x[i]))
                    ff, ok, _ = _pen(fcn, xx, penalty)
                    fcount += 1
                    if not ok:
                        log("last step exited with bad status!")
                    elif ff < f0:
                        f0, x = ff, xx
                else:
                    if abs(f0 - ff) < abs(gg[i] * (hh[i] * gg[i]) / 2 / 100) or abs(x[i] - xx[i]) < 1e-10:
                        ff1, xx1, fc, _ = _csminit(fcn, x, penalty, f0, -gg, np.diag(hh), log)
                        fcount += fc
                        if not np.array_equal(xx1, _check_bounds(xx1, bounds, 1e-10)):
                            xx1 = _check_bounds(xx1, bounds, 1e-10)
                            xx1[i] = min(xx1[i] + h1[i], 0.5 * (xx1[i] + x[i])) if xx1[i] < x[i] else \
                                max(xx1[i] - h1[i], 0.5 * (xx1[i] + x[i]))
                            ff1, ok, _ = _pen(fcn, xx1, penalty)
                            fcount += 1
                            if not ok:
                                log("last step exited with bad status!")
                        if ff1 < ff:
                            ff, xx = ff1, xx1
                    f0, x = ff, np.array(xx, float)
            else:
                f0 = ff
                x = _check_bounds(xx, bounds, 1e-10)
        xh1 = x.copy()
    return f0, x, ig, fcount


def newrat(fcn, x, bounds, ftol0=1e-5, nit=1000, flagg=0, hess_info=None, prior_std=None, gradient_epsilon=1e-6,
           verbose=False):
    """``newrat.m`` without analytic derivatives. ``bounds``: (n, 2) array (lower, upper), the bounds of the mode
    search. Returns a dict: ``x``, ``f``, ``hh`` (outer-product Hessian), ``gg`` (gradient), ``igg``, ``hess_info``,
    ``iterations``, ``fcount``, ``exitflag``, ``message`` and ``fvals`` (the value after every iteration)."""
    from .estimation import _bfgsi
    log = print if verbose else (lambda *_: None)
    x = np.array(x, float)
    nx = x.size
    bounds = np.asarray(bounds, float)
    prior_std = np.full(nx, np.nan) if prior_std is None else np.asarray(prior_std, float)
    hess_info = default_hess_info(nx, gradient_epsilon) if hess_info is None else dict(hess_info)
    penalty = 1e8
    fcount = 0
    icount = 0
    xparam1 = x.copy()
    htol_base = max(1e-7, hess_info["htol"])
    flagit = 0
    ftol = ftol0
    gtol = 1e-3
    htol = htol_base
    out = dict(x=x, f=None, hh=None, gg=None, igg=None, hess_info=hess_info, iterations=0, fcount=0)
    fval0, ok, _ = _pen(fcn, x, penalty)
    fcount += 1
    if not ok:
        out.update(igg=np.full((nx, nx), np.nan), exitflag=-2, message="Bad initial parameter.", f=fval0, fcount=fcount)
        return out
    fval0 = [fval0]
    fval = fval0[0]
    opg = True
    penalty = fval0[0]
    dum, gg, htol0, igg, hhg, h1, hess_info, fc = mr_hessian(x, fcn, penalty, flagit, htol, hess_info, bounds, prior_std)
    fcount += fc
    if dum is None:
        opg = False
        igg = 1e-4 * np.eye(nx)
        hh = hhg = None
    else:
        hh0 = dum.reshape(nx, nx, order="F")
        hh = hhg
        if np.min(np.linalg.eigvals(hh0).real) < 0:
            hh0 = hhg
    if np.max(htol0) > htol:
        log("Numerical noise in the likelihood: tolerance has to be relaxed")
    H = igg
    gs = [np.array(gg)]
    xs = [x.copy()]
    check = 0
    igrad = 1
    inx = np.eye(nx)
    jit = 0
    ig = np.ones(nx, int)
    ggx = np.zeros(nx)
    message = ""
    exitflag = -3
    while _norm(gg) > gtol and check == 0 and jit < nit:
        jit += 1
        icount += 1
        penalty = fval0[icount - 1]
        log(f"Iteration {icount}")
        fval, x0, fc, _ = _csminit(fcn, xparam1, penalty, fval0[icount - 1], gg, H, log)
        fcount += fc
        if igrad:
            fval1, x01, fc, _ = _csminit(fcn, x0, penalty, fval, gg, inx, log)
            fcount += fc
            if (fval - fval1) > 1:
                log("Gradient step!!")
            else:
                igrad = 0
            fval, x0 = fval1, x01
        ig_pos = np.flatnonzero(ig)
        if ig_pos.size < nx:
            ggx = ggx * 0
            ggx[ig_pos] = gg[ig_pos]
            hhx = hh if not opg else dum.reshape(nx, nx, order="F")
            iggx = np.eye(nx)
            iggx[np.ix_(ig_pos, ig_pos)] = _inv(hhx[np.ix_(ig_pos, ig_pos)])
            _, x0, fc, _ = _csminit(fcn, x0, penalty, fval, ggx, iggx, log)
            fcount += fc
        x0 = np.asarray(x0, float)
        if not np.array_equal(x0, _check_bounds(x0, bounds, _EPS)):
            x0 = _check_bounds(x0, bounds, _EPS)
            fvala, ok, _ = _pen(fcn, x0, penalty)
            fcount += 1
            if ok:
                penalty = fvala
            else:
                log("last step exited with bad status!")
        fvala, x0, ig, fc = mr_gstep(h1, x0, bounds, fcn, penalty, htol0, gradient_epsilon, hess_info["robust"], log)
        fcount += fc
        if not np.array_equal(x0, _check_bounds(x0, bounds, _EPS)):
            x0 = _check_bounds(x0, bounds, _EPS)
            fvala, ok, _ = _pen(fcn, x0, penalty)
            fcount += 1
            if ok:
                penalty = fvala
            else:
                log("last step exited with bad status!")
        fval = fvala
        if (fval0[icount - 1] - fval) < ftol and flagit == 0:
            if hhg is None:          # no contributions and no improvement in the first iteration: newrat.m's diag(hhg) is empty
                from .estimation import EstimationError
                raise EstimationError("newrat: operator *: nonconformant arguments (no improvement in the first iteration and no "
                                      "Hessian yet: this objective function has no per-period contributions; use another mode_compute)")
            ihh = np.diag(1 / np.diag(hhg))
            fval2, x0, fc, _ = _csminit(fcn, x0, penalty, fval, gg, ihh, log)
            fcount += fc
            x0 = _check_bounds(x0, bounds, _EPS)
            fval = fval2
        if (fval0[icount - 1] - fval) < ftol and flagit == 0:
            ihh0 = inx * 1e-4
            fval3, x0, fc, _ = _csminit(fcn, x0, penalty, fval, gg, ihh0, log)
            fcount += fc
            x0 = _check_bounds(x0, bounds, _EPS)
            fval = fval3
        xparam1 = np.array(x0, float)
        xs.append(xparam1.copy())
        fval0.append(fval)
        if (fval0[icount - 1] - fval) < ftol:
            message = "No further improvement is possible!"
            log(message)
            check = 1
            if flagg > 0:
                dum, gg, htol0, igg, hhg, h1, hess_info, fc = mr_hessian(xparam1, fcn, penalty, flagg, htol_base,
                                                                         hess_info, bounds, prior_std)
                fcount += fc
                hh = dum.reshape(nx, nx, order="F") if flagg == 2 else hhg
            gs.append(np.array(gg))
        else:
            htol = htol_base
            if _norm(xs[icount - 1] - xparam1) > 1e-12:
                dum, gg, htol0, igg, hhg, h1, hess_info, fc = mr_hessian(xparam1, fcn, penalty, flagit, htol,
                                                                         hess_info, bounds, prior_std)
                fcount += fc
                if dum is None:
                    opg = False
                if np.max(htol0) > htol:
                    log("Numerical noise in the likelihood: tolerance has to be relaxed")
                if not opg:
                    H = _bfgsi(H, gg - gs[icount - 1], xparam1 - xs[icount - 1], log)
                    hh = _inv(H)
                    hhg = hh
                else:
                    hh0 = dum.reshape(nx, nx, order="F")
                    hh = hhg
                    H = igg
            gs.append(np.array(gg))
    if jit == nit:
        message = (message + " " if message else "") + "Maximum number of iterations reached."
        exitflag = 0
    if _norm(gg) <= gtol:
        message = (message + " " if message else "") + f"Estimation ended: Gradient norm < {gtol:g}"
        exitflag = -1
    if check == 1:
        message = (message + " " if message else "") + "Estimation successful."
        exitflag = 1
    out.update(x=xparam1, f=float(fval), hh=hh, gg=np.array(gg), igg=igg, hess_info=hess_info, iterations=jit,
               fcount=fcount, exitflag=exitflag, message=message, fvals=np.array(fval0))
    return out


def newrat_analytic(fcn, an, x, bounds, ftol0=1e-5, nit=1000, hess_info=None, gradient_epsilon=1e-6, verbose=False):
    """``newrat.m`` with ``analytic_derivation`` (``mode_compute=5``): the gradient and the Hessian (the outer product of the
    per-period analytic scores, ``analytic_Hessian='opg'``) come with the objective, ``an(x) -> (value, code, penalty,
    gradient, hessian)`` (``dsge_likelihood`` with five outputs); ``fcn`` is the value-only objective of :func:`newrat`.  No
    numerical Hessian is computed (``newratflag = 0``).  Returns the dict of :func:`newrat`."""
    from .estimation import _bfgsi, EstimationError             # noqa: F401
    log = print if verbose else (lambda *_: None)
    x = np.array(x, float)
    nx = x.size
    bounds = np.asarray(bounds, float)
    hess_info = default_hess_info(nx, gradient_epsilon) if hess_info is None else dict(hess_info)
    penalty = 1e8
    fcount = 0
    icount = 0
    xparam1 = x.copy()
    htol_base = max(1e-7, hess_info["htol"])
    flagit = 0
    ftol = ftol0
    gtol = 1e-3
    htol0 = htol_base

    def pen_an(xx, pen_):
        f_, code_, p_, g_, h_ = an(xx)
        if code_:
            return pen_ + p_, False, g_, h_
        return f_, True, g_, h_

    out = dict(x=x, f=None, hh=None, gg=None, igg=None, hess_info=hess_info, iterations=0, fcount=0)
    fval0, ok, gg, hh = pen_an(x, penalty)
    fcount += 1
    if not ok:
        out.update(igg=np.full((nx, nx), np.nan), exitflag=-2, message="Bad initial parameter.", f=fval0, fcount=fcount)
        return out
    fval0 = [fval0]
    gg = np.asarray(gg, float).ravel()
    hhg = hh
    igg = _inv(hh)
    H = igg
    g = [gg.copy()]
    xs = [x.copy()]
    check = 0
    igrad = 1
    inx = np.eye(nx)
    jit = 0
    ig = np.ones(nx, int)
    ggx = np.zeros(nx)
    message = ""
    exitflag = -3
    while _norm(gg) > gtol and check == 0 and jit < nit:
        jit += 1
        icount += 1
        penalty = fval0[icount - 1]
        log(f"Iteration {icount}")
        fval, x0, fc, _ = _csminit(fcn, xparam1, penalty, fval0[icount - 1], gg, H, log)
        fcount += fc
        if igrad:
            fval1, x01, fc, _ = _csminit(fcn, x0, penalty, fval, gg, inx, log)
            fcount += fc
            if (fval - fval1) > 1:
                log("Gradient step!!")
            else:
                igrad = 0
            fval, x0 = fval1, x01
        ig_pos = np.flatnonzero(ig)
        if ig_pos.size < nx:
            ggx = ggx * 0
            ggx[ig_pos] = gg[ig_pos]
            iggx = np.eye(nx)
            iggx[np.ix_(ig_pos, ig_pos)] = _inv(hh[np.ix_(ig_pos, ig_pos)])
            _, x0, fc, _ = _csminit(fcn, x0, penalty, fval, ggx, iggx, log)
            fcount += fc
        x0 = np.asarray(x0, float)
        if not np.array_equal(x0, _check_bounds(x0, bounds, _EPS)):
            x0 = _check_bounds(x0, bounds, _EPS)
            fvala, ok, _ = _pen(fcn, x0, penalty)
            fcount += 1
            if ok:
                penalty = fvala
            else:
                log("last step exited with bad status!")
        fvala, x0, ig, fc = mr_gstep(None, x0, bounds, fcn, penalty, htol0, gradient_epsilon, hess_info["robust"], log)
        fcount += fc
        if not np.array_equal(x0, _check_bounds(x0, bounds, _EPS)):
            x0 = _check_bounds(x0, bounds, _EPS)
            fvala, ok, _ = _pen(fcn, x0, penalty)
            fcount += 1
            if ok:
                penalty = fvala
            else:
                log("last step exited with bad status!")
        fval = fvala
        if (fval0[icount - 1] - fval) < ftol and flagit == 0:
            ihh = np.diag(1 / np.diag(hhg))
            fval2, x0, fc, _ = _csminit(fcn, x0, penalty, fval, gg, ihh, log)
            fcount += fc
            x0 = _check_bounds(x0, bounds, _EPS)
            fval = fval2
        if (fval0[icount - 1] - fval) < ftol and flagit == 0:
            ihh0 = inx * 1e-4
            fval3, x0, fc, _ = _csminit(fcn, x0, penalty, fval, gg, ihh0, log)
            fcount += fc
            x0 = _check_bounds(x0, bounds, _EPS)
            fval = fval3
        xparam1 = np.array(x0, float)
        xs.append(xparam1.copy())
        fval0.append(fval)
        stop = (fval0[icount - 1] - fval) < ftol
        if stop:
            message = "No further improvement is possible!"
            log(message)
            check = 1
        # in both branches Dynare evaluates the score and the Hessian at the new point
        _, okn, gg, hh = pen_an(xparam1, penalty)
        fcount += 1
        if not okn or hh is None:
            raise EstimationError("newrat with analytic_derivation: the objective is not defined at the new point "
                                  "(Dynare stops with an error on the empty Hessian)")
        gg = np.asarray(gg, float).ravel()
        hhg = hh
        H = _inv(hh)
        g.append(gg.copy())
    if jit == nit:
        message = (message + " " if message else "") + "Maximum number of iterations reached."
        exitflag = 0
    if _norm(gg) <= gtol:
        message = (message + " " if message else "") + f"Estimation ended: Gradient norm < {gtol:g}"
        exitflag = -1
    if check == 1:
        message = (message + " " if message else "") + "Estimation successful."
        exitflag = 1
    out.update(x=xparam1, f=float(fval), hh=hh, gg=np.array(gg), igg=H, hess_info=hess_info, iterations=jit,
               fcount=fcount, exitflag=exitflag, message=message, fvals=np.array(fval0))
    return out


def run_mode(est, x0, opt, counter=None, verbose=False):
    """``mode_compute=5`` for :meth:`Estimation.mode <pydyn.estimation.Estimation.mode>`, as
    ``dynare_minimize_objective.m`` calls newrat: tolerance ``TolFun`` (default 1e-5), ``MaxIter`` (1000),
    ``TolGstep``/``TolGstepRel`` (step-size tolerances of the numerical gradient; default: ``TolFun``), ``robust``,
    the bounds of the mode search and the prior standard deviations. ``Hessian`` (``newrat.hess``): 1 (default; the
    Hessian at the mode is then computed by ``hessian.m`` as for the other optimisers); 0 and 2 (the outer product of
    gradients with the univariate filter, ``mr_hessian.m`` after the optimisation, see :func:`newrat_hessian`) are applied by
    :meth:`Estimation.mode <pydyn.estimation.Estimation.mode>`; the optimisation itself is the same. ``verbosity`` and ``SaveFiles`` have no effect."""
    import warnings
    unknown = set(opt) - {"MaxIter", "Hessian", "robust", "TolFun", "TolGstep", "TolGstepRel", "verbosity", "SaveFiles"}
    if unknown:
        warnings.warn(f"newrat: Unknown option ({', '.join(sorted(unknown))})!")
    analytic = bool(getattr(est, "analytic_derivation", False))
    if analytic:
        if "Hessian" in opt and opt["Hessian"] != 0:
            from .estimation import EstimationError
            raise EstimationError("newrat: analytic_derivation is incompatible with numerical Hessian. Using analytic Hessian")
    elif int(opt.get("Hessian", 1)) not in (0, 1, 2):
        raise NotImplementedError(f"newrat: Hessian={opt.get('Hessian')} is not defined (0, 1 or 2)")
    crit = float(opt.get("TolFun", 1e-5 if not analytic else getattr(est, "_newrat_f_analytic", 1e-7)))
    gstep_crit = float(opt.get("TolGstep", np.nan))
    gstep_rel = float(opt.get("TolGstepRel", np.nan))
    o = est.options
    hess_info = dict(gstep=o["gstep"], htol=crit if np.isnan(gstep_crit) else gstep_crit, htol_rel=gstep_rel,
                     h1=float(o["gradient_epsilon"]) * np.ones(est.n), robust=bool(opt.get("robust", False)))
    fcn = estimation_objective(est, counter=counter)
    if analytic:
        def an(v):
            if counter is not None:
                counter[0] += 1
            return est.objective_score(v, hessian="opg")
        res = newrat_analytic(fcn, an, x0, np.column_stack([est.lb, est.ub]), ftol0=crit, nit=int(opt.get("MaxIter", 1000)),
                              hess_info=hess_info, gradient_epsilon=float(o["gradient_epsilon"]), verbose=verbose)
        if res["exitflag"] == -2:
            from .estimation import EstimationError
            raise EstimationError(f"newrat: bad initial parameter ({est.last_info})")
        return res
    res_flag = 0 if analytic else int(opt.get("Hessian", 1))
    # newrat.m reads prior_std(j) for j = 1 ... n: for a TaRB block (n parameters of the problem's full vector) the first n entries
    res = newrat(fcn, x0, np.column_stack([est.lb, est.ub]), ftol0=crit, nit=int(opt.get("MaxIter", 1000)), flagg=0,
                 hess_info=hess_info, prior_std=np.asarray(est.prior.p2, float)[:est.n], gradient_epsilon=float(o["gradient_epsilon"]),
                 verbose=verbose)
    if res["exitflag"] == -2:
        from .estimation import EstimationError
        raise EstimationError(f"newrat: bad initial parameter ({est.last_info})")
    res["newratflag"] = res_flag
    return res


def newrat_hessian(est, res, fval, verbose=False):
    """The Hessian ``dynare_estimation_1.m`` takes after ``mode_compute=5`` with ``optim=('Hessian',0 or 2)`` (and
    ``dsge_likelihood``): the outer product of gradients of ``mr_hessian.m`` with the univariate filter (``kalman_algo=2``, or 4 with
    ``lik_init=3``) so that every period contributes; ``Hessian=2`` ('mixed') has the diagonal from second differences. With
    ``Hessian=0`` and a run that already used ``kalman_algo`` 2 or 4 the outer-product Hessian of the optimiser is kept. Returns the
    (n, n) Hessian of minus the log posterior at ``res['x']``."""
    n = est.n
    flag = int(res["newratflag"])
    o = est.options
    algo0 = o["kalman_algo"]
    if algo0 not in (2, 4):
        o["kalman_algo"] = 4 if o["lik_init"] == 3 else 2
    elif flag == 0:
        return np.asarray(res["hh"], float).reshape(n, n)
    try:
        fcn = estimation_objective(est)
        crit = 1e-5                                  # options_.newrat.tolerance.f
        out = mr_hessian(res["x"], fcn, fval, int(flag > 0), crit, res["hess_info"], np.column_stack([est.lb, est.ub]),
                         est.prior.p2)
    finally:
        o["kalman_algo"] = algo0
    dum = out[0]
    if dum is None:
        raise RuntimeError("newrat: the objective gives no per-period contributions for the outer product Hessian")
    return np.asarray(dum, float).reshape(n, n, order="F")
