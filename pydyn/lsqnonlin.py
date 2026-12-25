# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of the optim package 1.6.2 (Octave Forge) lsqnonlin.m, private/__nonlin_residmin__.m and the backend private/__lm_svd__.m
# (Copyright (C) 1992-1994 Richard Shrager, Arthur Jutan, Ray Muzic; 2010-2019 Olaf Till; GPL-3.0-or-later) for bound constraints,
# the problems Dynare poses.  Modified in 2026 for Python; products and sums follow the order of the reference BLAS.
"""Dynare's ``mode_compute = 13`` (``method_of_moments``): the optim package's ``lsqnonlin`` as Octave runs it.

Dynare calls ``lsqnonlin (func, x0, lb, ub, optimset ('display', 'iter', 'MaxFunEvals', 5000, 'MaxIter', 5000, 'TolFun', 1e-6, 'TolX',
1e-6, <optim>))``: a Levenberg-Marquardt method on the singular value decomposition of the Jacobian (``lm_svd_feasible``) with Bard's
pivoting for active bounds and forward differences (step ``sqrt(eps)*max(abs(p), 1)``), or the user's Jacobian.  ``TolX`` and
``MaxFunEvals`` are accepted and not read, as in the package.  MATLAB's ``lsqnonlin`` is another algorithm."""
from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np

from . import refblas as _rb
from .fmincon import FminconError, _cpiv_bard, _Dfdp, _dot, _mm, _mtv, _mv

__all__ = ["lsqnonlin", "dynare_lsqnonlin_options", "LsqnonlinError"]

_EPS = np.finfo(float).eps


class LsqnonlinError(FminconError):
    """An error ``lsqnonlin`` raises in Octave (same message)."""


#: options of lsqnonlin (optimset names, lower case); tolx and maxfunevals are accepted and not read, as in the package
_KNOWN = {"findiffrelstep", "findifftype", "typicalx", "tolfun", "maxiter", "display", "jacobian", "tolx", "maxfunevals", "algorithm"}


def _svd_econ(a):
    from . import reflapack as _rl
    if _rl.exact():
        u, s, vt = _rl.svd_econ(a)
        return u, s, vt.T
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    return u, s, vt.T


def lsqnonlin(fun, x0, lb=None, ub=None, options=None, jacobian=None):
    """``[p, resid, cvg, outp]``: minimises ``sum(fun(p).^2)`` within the bounds.  ``options`` is the ``optimset`` structure as a dict;
    ``jacobian(p)`` returns the Jacobian (used with ``Jacobian='on'``)."""
    opts = {str(k).lower(): v for k, v in (options or {}).items()}
    bad = sorted(set(opts) - _KNOWN)
    if bad:
        raise NotImplementedError(f"lsqnonlin: option(s) {bad} are not options of the optim package's lsqnonlin")
    if str(opts.get("algorithm", "lm_svd_feasible")) not in ("lm_svd_feasible", "levenberg-marquardt", "trust-region-reflective"):
        raise NotImplementedError(f"lsqnonlin: Algorithm={opts['algorithm']!r} (only the package's lm_svd_feasible)")
    p = np.asarray(x0, float).ravel().copy()
    n = p.size
    lbound = np.full(n, -np.inf) if lb is None else np.asarray(lb, float).ravel().copy()
    ubound = np.full(n, np.inf) if ub is None else np.asarray(ub, float).ravel().copy()
    if np.any(lbound > ubound):
        raise LsqnonlinError("some lower bounds larger than upper bounds")
    kind = str(opts.get("findifftype") or "forward").lower()
    if kind not in ("forward", "central"):
        raise LsqnonlinError(f"unknown value of option 'FinDiffType': {kind}")
    rel = opts.get("findiffrelstep")
    rel = (math.sqrt(_EPS) if kind == "forward" else _EPS ** (1 / 3)) if rel is None or not np.size(rel) else rel
    rel = np.broadcast_to(np.asarray(rel, float).ravel(), (n,)).copy()
    onesided = np.full(n, kind == "forward")
    typical = opts.get("typicalx")
    typical = np.broadcast_to(np.asarray(1.0 if typical is None or not np.size(typical) else typical, float).ravel(), (n,)).copy()
    if not np.all(typical):
        raise LsqnonlinError("TypicalX must not be zero.")
    stol = float(opts.get("tolfun", 1e-6))
    niter = int(opts.get("maxiter", 400))
    if stol < 0:
        raise LsqnonlinError("'TolFun' negative")
    use_jac = str(opts.get("jacobian", "off")).lower() == "on" and jacobian is not None
    nev = [0]

    def F(q):
        nev[0] += 1
        return np.asarray(fun(np.asarray(q, float).copy()), float).ravel()
    dfdp = _Dfdp(rel if kind == "forward" else rel / 2, typical, onesided, lbound, ubound, vector=True)
    lidx, uidx = lbound != -np.inf, ubound != np.inf
    eye = np.eye(n)
    mc = np.column_stack([eye[:, lidx], -eye[:, uidx]]) if lidx.any() or uidx.any() else np.zeros((n, 0))
    vc = np.concatenate([-lbound[lidx], ubound[uidx]])
    ncs = vc.size
    f = F(p)                                              # f_pin, at the start as given
    fixed = lbound == ubound
    if fixed.any():
        warnings.warn("lower and upper bounds identical for some parameters, fixing the respective parameters")
    if fixed.all():
        raise LsqnonlinError("no free parameters")
    for out, bound, what in ((p < lbound, lbound, "lower"), (p > ubound, ubound, "upper")):
        if out.any():
            warnings.warn(f"some initial parameters set to {what} bound")
            p[out] = bound[out]
    nz = 200 * _EPS
    fbest, pbest = f, p.copy()
    m = f.size
    ss = _dot(f, f)
    sbest = ss
    chgprev = np.full(n, np.inf)
    cvg, epsLlast = 0, 1.0
    epstab = (.1, 1, 1e2, 1e4, 1e6)
    lam = np.zeros(ncs)
    it = 0

    def same_size(v):
        if v.size != m:
            raise LsqnonlinError(f"operator .*: nonconformant arguments (op1 is {m}x1, op2 is {v.size}x1)")
        return v
    for it in range(1, niter + 1):
        v_cstr = _mv(mc.T, p) + vc if ncs else np.zeros(0)
        c_act = v_cstr < nz
        if c_act.any():
            dcat = mc[:, c_act].T.copy()
            dcat[:, fixed] = 0
            dca = dcat.T
        pprev = pbest
        prt = np.array(jacobian(p.copy()), float).reshape(m, n) if use_jac else dfdp(F, p, fixed, f=fbest)
        prt[:, fixed] = 0
        r = -fbest
        sprev = sbest
        sgoal = (1 - stol) * sprev
        nrm = np.zeros(n)
        free = ~fixed
        for j in np.flatnonzero(free):
            nrm[j] = _rb.seqsum(prt[:, j] * prt[:, j])
        k = nrm > 0
        nrm[k] = 1.0 / np.sqrt(nrm[k])
        prt = prt * nrm[None, :]
        if not np.isfinite(prt).all():
            raise LsqnonlinError("svd: cannot take SVD of matrix containing Inf or NaN values")
        U, s, V = _svd_econ(prt)
        g = _mtv(U, r)
        skipped = False
        for eps_j in epstab:
            epsL = max(epsLlast * eps_j, 1e-7)
            ser = 1.0 / np.sqrt(s * s + epsL)
            tp1 = _mv(V, g * ser) * nrm
            if c_act.any():
                left = (nrm[:, None] * V) * (ser * ser)[None, :]
                mfc1 = _mm(left, V.T) * nrm[None, :]
                tp2 = _mm(mfc1, dca)
                lb_, bidx, _ridx, _tbl = _cpiv_bard(_mv(dcat, tp1), _mm(dcat, tp2), np.zeros(int(c_act.sum()), bool))
                chg = tp1 + (_mv(tp2[:, bidx], lb_) if bidx.any() else 0.0)
                c_inact = ~c_act
                lam = np.zeros(ncs)
                binding = np.zeros(ncs, bool)
                binding[c_act] = bidx
                lam[binding] = lb_
            else:
                chg = tp1
                c_inact = np.ones(ncs, bool)
            step = 1.0
            mcit, vci = mc[:, c_inact].T, vc[c_inact]
            if vci.size:
                h = _mv(mcit, chg)
                ix = h < 0
                if ix.any():
                    q = -(vci[ix] + _mv(mcit[ix], pprev)) / h[ix]
                    step = min(1.0, float(np.min(q)))
            chg = step * chg
            if not np.any(np.abs(chg) > 0):               # 0.1*aprec with fract_prec = 0
                skipped = True
                break
            p = chg + pprev
            lo, hi = p < lbound, p > ubound
            p[lo], p[hi] = lbound[lo], ubound[hi]
            chg[lo] = p[lo] - pprev[lo]
            chg[hi] = p[hi] - pprev[hi]
            f = same_size(F(p))
            ss = _dot(f, f)
            if ss < sbest:
                pbest, fbest, sbest = p.copy(), f, ss
            if ss < sgoal:
                break
        epsLlast = epsL
        if skipped:
            cvg = 2
            break
        if ss < _EPS or ss >= sgoal:
            cvg = 3
            break
        if np.all(np.abs(chg) <= 0) and np.all(np.abs(chgprev) <= 0):
            cvg = 2
            break
        chgprev = chg
    return pbest, fbest, cvg, SimpleNamespace(niter=it, nobjf=nev[0], lambda_=lam)


def dynare_lsqnonlin_options(optim, silent=False, analytic=False):
    """The ``optimset`` structure of ``dynare_minimize_objective.m``, ``case 13``, under Octave, with the user's ``optim`` pairs."""
    o = {"display": "iter", "maxfunevals": 5000, "maxiter": 5000, "tolfun": 1e-6, "tolx": 1e-6}
    for k, v in (optim or {}).items():
        key = str(k).lower()
        if key not in _KNOWN:
            raise NotImplementedError(f"optim: {k!r} is not an option of Octave's lsqnonlin (mode_compute=13)")
        o[key] = v
    if silent:
        o["display"] = "off"
    if analytic:
        o["jacobian"] = "on"
    return o
