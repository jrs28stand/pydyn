# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2's matlab/+identification (analysis.m, checks.m, checks_via_subsets.m,
# get_jacobians.m, get_minimal_state_representation.m, run.m, cosn.m, vnorm.m) and of the first-order part of
# matlab/+pruned_SS/pruned_state_space_system.m, Copyright (C) 2010-2026 Dynare Team, GPL-3.0-or-later.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The numerical core of Dynare's ``identification`` statement at orders 1 to 3 (:mod:`pydyn.params_derivs` supplies the
derivatives of the perturbation solution with respect to the parameters).

For one parameter point :func:`analysis` computes the Jacobians of the moments (Iskrev), of the spectrum (Qu and
Tkachenko), of the minimal system (Komunjer and Ng), of the reduced form and of the dynamic model, and the rank,
condition, collinearity and "weak identification" results that Dynare stores in ``ide_moments_point`` and friends
(:func:`checks`, :func:`checks_via_subsets`).  Matrices have Dynare's layout; indices inside the returned structures are
Dynare's (1-based, as the MAT-file holds them) where they are stored (``ind_dMOMENTS``...), and 0-based inside the code.

Unit roots (``diffuse_filter`` / ``lik_init=3``) are handled as Dynare does at first order: the moments of the non-stationary
observables are NaN (``lyapunov_symm`` with Schur_u), the spectrum at frequency 0 is the least-squares solution of a singular
system, the asymptotic Hessian falls back to the simulated moment uncertainty.
Not ported (refused with NotImplementedError): orders 2 and 3 and the other cases listed in NOTES.md.  ``analytic_derivation_mode`` -1 (finite differences of every Jacobian), -2, 0 and 1 (Kronecker products) are ported.
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
from scipy import linalg

from . import identification_display
from . import matlab as _ml
from . import reflapack as _rl
from .dynare_bugs import dynare_bug
from .moments import _dyntable

EPS = np.finfo(float).eps


# ---------------------------------------------------------------------------------------------------- small helpers
def vech_dyn(M):
    """``dyn_vech``: the upper triangle of a square matrix, column after column (rows 1..col of column col)."""
    M = np.asarray(M)
    n = M.shape[0]
    return np.concatenate([M[:c + 1, c] for c in range(n)]) if n else np.zeros(0)


def vec(M):
    return np.asarray(M).reshape(-1, order="F")


def rank(X, tol=None):
    """Octave's ``rank(X, tol)``: number of singular values above ``tol`` (default ``max(size) eps(max sv)``)."""
    X = np.asarray(X)
    if X.size == 0:
        return 0
    s = linalg.svdvals(X)
    if tol is None:
        tol = max(X.shape) * np.spacing(s.max())
    return int(np.sum(s > tol))


def cond(X, s=None):
    """2-norm condition number; ``s``: the singular values of ``X`` where they are known."""
    X = np.asarray(X)
    if X.size == 0:
        return 0.0
    if s is None:
        s = linalg.svdvals(X)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(s[0] / s[-1]) if s[-1] > 0 else float("inf")


def vnorm(A):
    """``identification.vnorm``: 2-norm of the columns of a matrix with more than one row."""
    return np.sqrt(np.sum(np.abs(np.asarray(A, float)) ** 2, axis=0))


def vnorm_matlab(A):
    """``identification.vnorm(A)`` exactly: the norm runs along the first non-singleton dimension, so a single-row matrix
    gives one number (the norm of the row), not the norms of its columns."""
    A = np.asarray(A, float)
    if A.shape[0] == 1 and A.shape[1] > 1:
        return np.sqrt(np.sum(np.abs(A) ** 2))
    return vnorm(A)


def prior_mc_norm(A, replicate, run=None):
    """The ``identification.vnorm(A)`` of the Monte Carlo part of ``identification/run.m`` (norms of the columns of the standardised
    derivatives).  Where only one derivative row is non-zero, Dynare's norm runs along the row (bug ident-prior-mc-one-row-norm), and with
    one parameter too it stops (ident-prior-mc-one-row-stop)."""
    A = np.asarray(A, float)
    if A.shape == (1, 1):
        if dynare_bug("ident-prior-mc-one-row-stop", replicate, run):
            raise ValueError("idx(1): out of bound 0 (dimensions are 1x0)")
    elif A.shape[0] == 1 and A.shape[1] > 1:
        if dynare_bug("ident-prior-mc-one-row-norm", replicate, run):
            return vnorm_matlab(A)
    return vnorm(A)


def _fast_lstsq_fn():
    """The LAPACK call behind ``scipy.linalg.lstsq`` of scipy 1.18, without the argument handling around it (several times the cost of
    a small problem); None for any other scipy."""
    try:
        import scipy
        from scipy.linalg import _batched_linalg
        if scipy.__version__.split(".")[:2] == ["1", "18"] and hasattr(_batched_linalg, "_lstsq"):
            return _batched_linalg._lstsq
    except Exception:                      # noqa: BLE001
        pass
    return None


_FAST_LSTSQ = _fast_lstsq_fn()


def _lstsq_vec(X, y):
    """``scipy.linalg.lstsq(X, y, cond=EPS / 2, lapack_driver="gelsd")[0]`` for a float matrix and vector."""
    if _FAST_LSTSQ is not None and X.size and X.flags.aligned and y.flags.aligned and np.isfinite(X).all() and np.isfinite(y).all():
        x, _, _, err = _FAST_LSTSQ(X, y[:, None], EPS / 2, "gelsd", False, False)
        if not err:
            return x[:X.shape[1], 0]
    return linalg.lstsq(X, y, cond=EPS / 2, lapack_driver="gelsd")[0]


# Octave's X\y (a rank-deficient least-squares problem) calls LAPACK dgelsd with rcond = -1, i.e. dlamch("E") = eps/2
def cosn(H):
    """Multiple cosine of the first column of ``H`` with the span of the others (``cosn.m``)."""
    H = np.asarray(H, float)
    y, X = H[:, 0], H[:, 1:]
    return _cosine(y, X, _lstsq_vec(X, y) if X.shape[1] else np.zeros(0))


def _cosine(y, X, b):
    """:func:`cosn` once the least-squares coefficients ``b`` of ``y`` on the columns of ``X`` are known."""
    if X.shape[1] and not np.isfinite(b).all():
        b = np.zeros_like(b)
    yhat = X @ b if X.shape[1] else np.zeros_like(y)
    big = np.abs(yhat).max() if yhat.size else 0.0
    if 1e-290 < big < 1e290 or rank(yhat.reshape(-1, 1)):            # the rank of one column is 1 unless it is zero
        return float(abs(y @ yhat / np.sqrt((y @ y) * (yhat @ yhat))))
    return 0.0


def cosn_many(Hs):
    """``[cosn(H) for H in Hs]`` for matrices of one shape, with all the least-squares problems given to LAPACK in one call (the same
    ``dgelsd`` of each, without the argument handling per problem)."""
    if _FAST_LSTSQ is not None and len(Hs) > 1 and Hs[0].shape[0] and Hs[0].shape[1] > 1:
        A, rhs = np.stack([H[:, 1:] for H in Hs]), np.stack([H[:, :1] for H in Hs])
        if np.isfinite(A).all() and np.isfinite(rhs).all():
            x, _, _, err = _FAST_LSTSQ(A, rhs, EPS / 2, "gelsd", False, False)
            if not err:
                n = A.shape[2]
                return [_cosine(H[:, 0], H[:, 1:], x[k, :n, 0].copy()) for k, H in enumerate(Hs)]
    return [cosn(H) for H in Hs]


def _row_compressed(J):
    """A matrix with the inner products of the columns of ``J``, with no more rows than columns (the triangular factor of its QR decomposition)."""
    return J if J.shape[0] <= J.shape[1] or not np.isfinite(J).all() else linalg.qr(J, mode="r", check_finite=False)[0][:J.shape[1]]


#: :func:`_cosines` answers for a least-squares problem only if its condition number is surely below this; the others go to LAPACK's dgelsd one by one
_COS_COND = 1e8


def _cosines(X, rest):
    """The two families of multiple cosines of ``checks.m`` from two QR decompositions: ``(one, pair)`` with ``one[i]`` that of column ``i`` of ``X`` with the span of
    the other columns and ``rest``, and ``pair[i, j]`` that of column ``i`` with the span of column ``j`` and ``rest``.  NaN where the problem may be badly
    conditioned: what LAPACK's cut-off and rounding do there is Dynare's answer, so :func:`cosn` has to give it.  None: no answer at all."""
    m, p, q = X.shape[0], X.shape[1], rest.shape[1]
    one, pair = np.full(p, np.nan), np.full((p, p), np.nan)
    if not (np.isfinite(X).all() and np.isfinite(rest).all()) or m <= q:
        return one, pair
    norm = vnorm(X)
    if q:
        (h, tau), R1 = linalg.qr(rest, mode="raw", check_finite=False)
        R1 = R1[:q]
        W = linalg.lapack.dormqr("L", "T", h, tau, X, max(1, 64 * p))[0]
        W, Z = W[:q], W[q:]
        d = np.abs(np.diag(R1))
        if not d.min() > 0:
            return one, pair
        inv1 = linalg.solve_triangular(R1, np.eye(q), check_finite=False)
        n1, s1 = np.sum(inv1 ** 2), np.sum(rest ** 2)                       # squared Frobenius norms: of the inverse, of the matrix
        t = np.sum((inv1 @ W) ** 2, axis=0) + 1
    else:
        W, Z, n1, s1, t = np.zeros((0, p)), X, 0.0, 0.0, np.ones(p)
    w2 = np.sum(W * W, axis=0)
    limit = _COS_COND ** 2
    with np.errstate(all="ignore"):
        zz = Z.T @ Z
        z2 = np.diag(zz)
        # the inverse of the triangular factor [R1 w; 0 z] is [inv(R1), -inv(R1) w/z; 0, 1/z]
        fine = (n1 + t / z2) * (s1 + norm ** 2) < limit
        pair = np.where(fine, np.sqrt(w2[:, None] + (zz / np.sqrt(z2)) ** 2) / norm[:, None], np.nan)
        if p == 1:
            if q and n1 * s1 < limit:
                one[0] = np.sqrt(w2[0]) / norm[0]
            return one, pair
        if m - q >= p:
            R2 = linalg.qr(Z, mode="r", check_finite=False)[0][:p]
            if np.abs(np.diag(R2)).min() > 0:
                inv2 = linalg.solve_triangular(R2, np.eye(p), check_finite=False)
                n2 = np.sum(inv2 ** 2) + (np.sum((inv1 @ (W @ inv2)) ** 2) if q else 0.0)
                if (n1 + n2) * (s1 + np.sum(norm ** 2)) < limit:
                    G = inv2 @ inv2.T
                    B = -G / np.diag(G)                                      # the coefficients on the other columns
                    np.fill_diagonal(B, 0.0)
                    one = np.sqrt(w2 + np.sum((R2 @ B) ** 2, axis=0)) / norm
    return one, pair


def mldivide(A, B):
    """Octave's ``A\\B`` for a square ``A``: an LU solve (LAPACK dgetrf/dgetrs), also where the matrix is singular to
    machine precision (Octave then only warns); the minimum-norm least-squares solution (dgelsd) only where dgetrf meets an
    exactly zero pivot."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if A.size == 0:
        return np.zeros((A.shape[1],) + B.shape[1:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lu, piv = linalg.lu_factor(A, check_finite=False)
    if np.any(np.diag(lu) == 0) or not np.all(np.isfinite(lu)):
        return linalg.lstsq(A, B, cond=EPS / 2, lapack_driver="gelsd")[0]
    return linalg.lu_solve((lu, piv), B)


def mldivide_c(A, B):
    """:func:`mldivide` for a complex ``A`` and a real ``B``."""
    A = np.asarray(A)
    if not np.iscomplexobj(A):
        return mldivide(A, B)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lu, piv = linalg.lu_factor(A, check_finite=False)
    if np.any(np.diag(lu) == 0) or not np.all(np.isfinite(lu)):
        return linalg.lstsq(A, np.asarray(B, complex), cond=EPS / 2, lapack_driver="gelsd")[0]
    return linalg.lu_solve((lu, piv), np.asarray(B, complex))


def minv(A):
    """Octave's ``inv``: a singular matrix gives Inf (with a warning), not an error."""
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.full(np.shape(A), np.inf)


def _find(mask):
    return np.flatnonzero(np.asarray(mask).ravel())


# ---------------------------------------------------------------------------------------------------- checks.m
def _right_vectors(M):
    """The right singular vectors of ``M`` as columns."""
    return linalg.svd(M, full_matrices=M.shape[0] < M.shape[1], lapack_driver="gesvd")[2].T


def checks(X, test_flag, tol_rank, tol_sv, param_nbr=None, stack=None):
    """``identification.checks``: returns a dict with cond, rank, ind0 (1 x p), indno (ixno x p), ino, Mco, Pco, jweak,
    jweak_pair (Dynare's names)."""
    X = np.asarray(X, float)
    if X.size == 0:
        return _empty_checks(param_nbr)
    K = None
    if stack is not None:                   # (K, tol): the rank and the null space come from K, the collinearity from the Gram matrix X
        K, stack_tol = stack
    sv = linalg.svdvals(X)                  # the condition number and the rank come from one decomposition, the vectors only where they are read
    if tol_rank is None or isinstance(tol_rank, str):
        tol_rank = max(X.shape) * np.spacing(sv[0] if _rl.regroup() else np.linalg.norm(X, 2))
    if tol_sv is None:
        tol_sv = 1e-3
    if param_nbr is None:
        param_nbr = X.shape[1]
    indno = [np.zeros(param_nbr)]
    rankrequired = X.shape[1]
    if test_flag == 2:
        Xpar, Xrest = X[:, :param_nbr], X[:, param_nbr:]
    else:
        Xpar, Xrest = X, np.zeros((X.shape[0], 0))
    if Xpar.shape[0] > 1:
        ind1 = _find(vnorm(Xpar) >= EPS)
    else:
        ind1 = _find(np.abs(Xpar) >= EPS)
    nonzero = (lambda ind: Xpar[np.ix_(ind, ind)]) if test_flag == 3 else (lambda ind: Xpar[:, ind])
    Xn = nonzero(ind1)
    M = Xn if Xrest.shape[1] == 0 else np.hstack([Xn, Xrest])
    condX = cond(M, sv if M.shape == X.shape else None)
    rankX = int(np.sum(sv > tol_rank)) if K is None else rank(K, stack_tol)
    icheck = False
    ee1 = None
    if param_nbr > 0 and rankX < rankrequired:
        ee1 = _right_vectors(M if K is None else K[:, ind1])
        ee0 = np.arange(rankX, M.shape[1])
        ind11 = np.ones(len(ind1))
        for j in ee0:
            if np.sum(np.abs(ee1[:, j]) > tol_sv) == 1:
                icheck = True
                temp = (np.abs(ee1[:, j]) <= tol_sv).astype(float)
                ind11 = ind11 * (temp[:len(temp) - Xrest.shape[1]] if test_flag == 2 else temp)
        ind1 = ind1[_find(ind11)]
    if icheck:
        Xn = nonzero(ind1)
        M = Xn if Xrest.shape[1] == 0 else np.hstack([Xn, Xrest])
        ee1 = _right_vectors(M if K is None else K[:, ind1])
        condX = cond(M)
    ind0 = np.zeros(param_nbr)
    ind0[ind1] = 1
    quick = None
    if test_flag not in (0, 3) and Xn.shape[1] > 1 and _rl.regroup():
        quick = _cosines(Xn if Xrest.shape[1] else _row_compressed(Xn), Xrest)
    if test_flag in (0, 3):
        # a Gram matrix: tildaX is its correlation-like normalisation; Octave's Mco(ind1,1) = ... makes a vector that
        # ends at the last index of ind1 (test_flag 0), Mco = NaN(param_nbr,1) before for test_flag 3
        Mco = np.full(param_nbr, np.nan) if test_flag == 3 else np.zeros(int(ind1.max()) + 1 if len(ind1) else 0)
        Xs = X[np.ix_(ind1, ind1)]
        deltaX = np.sqrt(np.diag(Xs))
        tildaX = Xs / np.outer(deltaX, deltaX)
        Mco[ind1] = 1 - 1 / np.diag(minv(tildaX))
        Pco = np.full((param_nbr, param_nbr), np.nan)
        Pco[np.ix_(ind1, ind1)] = minv(Xs)
        sd = np.sqrt(np.diag(Pco))
        with np.errstate(invalid="ignore", divide="ignore"):
            Pco = np.abs(Pco / np.outer(sd, sd))
    else:
        Mco = np.full(param_nbr, np.nan)
        cols = list(range(Xn.shape[1]))
        rest = [Xrest] if Xrest.shape[1] else []
        if quick is not None:
            Mco[ind1] = quick[0]
            cols = np.flatnonzero(np.isnan(quick[0])).tolist()
        if cols:
            Mco[ind1[cols]] = cosn_many([np.hstack([Xn[:, [ii]], np.delete(Xn, ii, axis=1)] + rest) for ii in cols])
    ixno = 0
    with np.errstate(invalid="ignore"):
        low = np.nanmin(1 - Mco) if np.any(~np.isnan(Mco)) else np.inf
    if param_nbr > 0 and (rankX < rankrequired or low < tol_rank):
        if ee1 is None:
            ee1 = _right_vectors(M if K is None else K[:, ind1])
        if len(ind1) < param_nbr:
            ixno += 1
            indno = [np.array([0.0 if k in set(ind1.tolist()) else 1.0 for k in range(param_nbr)])]
        ee0 = np.arange(rankX, M.shape[1])
        for j in ee0:
            ixno += 1
            row = np.zeros(param_nbr)
            temp = (np.abs(ee1[:, j]) > tol_sv).astype(float)
            if test_flag == 2:
                temp = temp[:len(temp) - Xrest.shape[1]]
            row[ind1] = temp
            while len(indno) < ixno:
                indno.append(np.zeros(param_nbr))
            indno[ixno - 1] = row
    indno = np.array(indno)
    jweak = np.zeros(param_nbr)
    jweak_pair = np.zeros((param_nbr, param_nbr))
    if test_flag != 0:
        Pco = np.full((param_nbr, param_nbr), np.nan)
        cols = list(range(Xn.shape[1]))
        rest = [Xrest] if Xrest.shape[1] else []
        pairs = [(ii, jj) for ii in cols for jj in range(ii + 1, len(cols))]
        for ii in cols:
            Pco[ind1[ii], ind1[ii]] = 1
        if quick is not None:
            for ii, jj in pairs:
                Pco[ind1[ii], ind1[jj]] = Pco[ind1[jj], ind1[ii]] = quick[1][ii, jj]
            pairs = [(ii, jj) for ii, jj in pairs if np.isnan(quick[1][ii, jj])]
        values = cosn_many([np.hstack([Xn[:, [ii]], Xn[:, [jj]]] + rest) for ii, jj in pairs]) if pairs else []
        for (ii, jj), v in zip(pairs, values):
            Pco[ind1[ii], ind1[jj]] = v
            Pco[ind1[jj], ind1[ii]] = v
        for j in range(param_nbr):
            if Mco[j] > 1 - tol_rank:
                jweak[j] = 1
                with np.errstate(invalid="ignore"):
                    for jx in _find(Pco[j, j + 1:] > 1 - tol_rank):
                        jweak_pair[j, jx + j + 1] = 1
                        jweak_pair[jx + j + 1, j] = 1
    return {"cond": condX, "rank": float(rankX), "ind0": ind0, "indno": indno, "ino": float(ixno),
            "Mco": Mco.reshape(-1, 1), "Pco": Pco, "jweak": jweak, "jweak_pair": vech_dyn(jweak_pair)}


# ---------------------------------------------------------------------------------------------------- minimal system
def _check_minimality(a, b, c):
    n = a.shape[0]
    CC, OO = b, c
    if n >= 2:
        for k in range(1, n):
            ak = np.linalg.matrix_power(a, k)
            CC = np.hstack([CC, ak @ b])
            OO = np.vstack([OO, c @ ak])
    return rank(CC) == n and rank(OO) == n


def _controllability_staircase(a, b, c, tol=None):
    ra = a.shape[0]
    cb = b.shape[1]
    ptjn1 = np.eye(ra)
    ajn1, bjn1 = a, b
    deltajn1 = 0
    k = np.zeros(ra)
    if tol is None:
        tol = ra * np.linalg.norm(a, 1) * EPS
    for jj in range(ra):
        uj, _, _ = linalg.svd(bjn1, lapack_driver="gesvd")
        rsj = bjn1.shape[0]
        uj = uj[:, ::-1]                              # uj*p with p the column-reversing permutation
        bb = uj.T @ bjn1
        roj = rank(bb, tol)
        sigmaj = bb.shape[0] - roj
        k[jj] = roj
        if roj == 0 or sigmaj == 0:
            break
        abxy = uj.T @ ajn1 @ uj
        aj = abxy[:sigmaj, :sigmaj]
        bj = abxy[:sigmaj, sigmaj:sigmaj + roj]
        ajn1, bjn1 = aj, bj
        ruj, cuj = uj.shape
        ptjn1 = ptjn1 @ np.block([[uj, np.zeros((ruj, deltajn1))], [np.zeros((deltajn1, cuj)), np.eye(deltajn1)]])
        deltajn1 += roj
    t = ptjn1.T
    return t @ a @ t.T, t @ b, c @ t.T, t, k


def _observability_staircase(a, b, c, tol):
    aa, bb, cc, t, k = _controllability_staircase(a.T, c.T, b.T, tol)
    return aa.T, cc.T, bb.T, t, k


def get_minimal_state_representation(SYS, derivs_flag=False, realsmall=1e-7):
    """``identification.get_minimal_state_representation``: returns ``(CheckCO, minns, minSYS)`` (``minSYS`` None if
    the reduction does not give a minimal system).  ``SYS`` is a dict with A, B, C, D and (derivs_flag) dA, dB, dC, dD
    (3-d arrays, parameters last)."""
    nspred, exo_nbr = SYS["B"].shape
    varobs_nbr = SYS["C"].shape[0]
    CheckCO = _check_minimality(SYS["A"], SYS["B"], SYS["C"])
    if CheckCO:
        return True, nspred, SYS
    a, b, c = SYS["A"], SYS["B"], SYS["C"]
    ns = b.shape[0]
    am, bm, cm, U, k = _controllability_staircase(a, b, c, realsmall)
    nu = ns - int(np.sum(k))
    am, bm, cm = am[nu:ns, nu:ns], bm[nu:ns, :], cm[:, nu:ns]
    ns = ns - nu
    if ns:
        am, bm, cm, _, k = _observability_staircase(am, bm, cm, realsmall)
        nu = ns - int(np.sum(k))
        am, bm, cm = am[nu:ns, nu:ns], bm[nu:ns, :], cm[:, nu:ns]
    minns = am.shape[0]
    if not _check_minimality(am, bm, cm):
        return False, None, None
    out = {"A": am, "B": bm, "C": cm, "D": SYS["D"]}
    if derivs_flag:
        tot = SYS["dA"].shape[2]
        out["dA"] = np.zeros((minns, minns, tot))
        out["dB"] = np.zeros((minns, exo_nbr, tot))
        out["dC"] = np.zeros((varobs_nbr, minns, tot))
        for jp in range(tot):
            out["dA"][:, :, jp] = (U @ SYS["dA"][:, :, jp] @ U.T)[:minns, :minns]
            out["dB"][:, :, jp] = (U @ SYS["dB"][:, :, jp])[:minns, :]
            out["dC"][:, :, jp] = (SYS["dC"][:, :, jp] @ U.T)[:, :minns]
        out["dD"] = SYS["dD"]
    return True, minns, out


# ---------------------------------------------------------------------------------------------------- pruned state space (order 1)
def _lyap(A, Q, qz=1 + 1e-6, ct=1e-15):
    """X = A X A' + Q as Dynare solves it: ``lyapunov_symm.m`` (Schur method, the roots above ``2 - qz`` projected out, so a unit
    root does not stop it), Octave's operations in Octave mode.  It was scipy's ``solve_discrete_lyapunov``."""
    from .kalman import lyapunov_symm, lyapunov_symm_octave
    from . import reflapack as _rl
    return (lyapunov_symm_octave if _rl.exact() else lyapunov_symm)(np.asarray(A, float), np.asarray(Q, float), qz, ct)


def _lyap_solver(A, qz=1 + 1e-6, ct=1e-15):
    """``solve(Q)`` for a fixed ``A``: the Schur factor is computed once (lyapunov_symm.m's ``method=2``)."""
    from .kalman import lyapunov_symm_reuse
    return lyapunov_symm_reuse(np.asarray(A, float), qz, ct)


def pruned_first_order(ghx, ghu, Sigma, Yss, indy, nlags, useautocorr, nstatic, nspred, derivs=None, qz_unit=1 - 1e-6,
                       schur_vec_tol=1e-11):
    """First-order part of ``pruned_SS.pruned_state_space_system``: the state space A, B, C, D of the predetermined
    variables and observables, the covariances/autocovariances (correlations with ``useautocorr``) of the observables
    and, with ``derivs`` (a dict with dghx, dghu, dSigma_e, dYss, stderr+corr parameter count ``nsc``), their Jacobians
    in all parameters (order: stderr, corr, model)."""
    n = ghx.shape[0]
    indx = nstatic + np.arange(nspred)
    A, B = ghx[indx, :], ghu[indx, :]
    C, D = ghx[indy, :], ghu[indy, :]
    ev = np.abs(np.linalg.eigvals(A)) if A.size else np.zeros(0)
    unit_roots = bool(ev.size and ev.max() >= qz_unit)
    Varinov = Sigma
    ny = len(indy)
    stationary = np.arange(ny)
    if unit_roots:
        # lyapunov_symm.m (Schur based, unit roots projected out) and its Schur_u: the observables whose loading on the
        # unit-root directions is not zero are non-stationary and get NaN moments (pruned_state_space_system.m)
        from .moments import lyapunov_symm as _dyn_lyap
        Var_z, Schur_u = _dyn_lyap(A, B @ Varinov @ B.T, 1 + 1e-6, 1e-15)
        stationary = np.flatnonzero(np.all(np.abs(C @ Schur_u) < schur_vec_tol, axis=1))
        lyap = lambda Q: _dyn_lyap(A, Q, 1 + 1e-6, 1e-15)[0]               # noqa: E731
    else:
        Var_z = _lyap(A, B @ Varinov @ B.T) if A.size else np.zeros((0, 0))
        lyap = _lyap_solver(A, 1 + 1e-6, 1e-15) if A.size else (lambda Q: np.zeros((0, 0)))
    st = np.ix_(stationary, stationary)
    out = {"indx": indx, "indy": indy, "A": A, "B": B, "C": C, "D": D, "Varinov": Varinov, "stationary_vars": stationary}
    Cs, Ds = C[stationary], D[stationary]                       # stationary_vars (all of them without unit roots)
    Var_y = np.full((ny, ny), np.nan)
    Var_y[st] = Cs @ Var_z @ Cs.T + Ds @ Varinov @ Ds.T
    Var_y[np.abs(Var_y) < 1e-12] = 0
    sdy = np.sqrt(np.diag(Var_y))
    sy = np.outer(sdy, sdy)
    tmp = A @ Var_z @ Cs.T + B @ Varinov @ Ds.T
    Var_yi = np.full((ny, ny, nlags), np.nan)
    Ai = np.eye(A.shape[0])
    for i in range(nlags):
        Var_yi[st + (i,)] = Cs @ Ai @ tmp
        Ai = Ai @ A
    out.update(Var_y=Var_y, Var_yi=Var_yi, E_y=Yss[indy].copy())
    if useautocorr:
        out["Corr_yi"] = Var_yi / sy[:, :, None]
        if unit_roots:
            out["Corr_yi"] = np.full((ny, ny, nlags), np.nan)
            out["Corr_yi"][st + (slice(None),)] = Var_yi[st + (slice(None),)] / sy[st][:, :, None]
    if derivs is None:
        return out
    dA, dB = derivs["dghx"][indx, :, :], derivs["dghu"][indx, :, :]
    dC, dD = derivs["dghx"][indy, :, :], derivs["dghu"][indy, :, :]
    dS = derivs["dSigma_e"]
    nsc = derivs["nsc"]
    tot = dA.shape[2]
    dVar_z = np.zeros((A.shape[0], A.shape[0], tot))
    for j in range(tot):
        if j < nsc:
            Q = B @ dS[:, :, j] @ B.T
        else:
            dOm = dB[:, :, j] @ Varinov @ B.T + B @ Varinov @ dB[:, :, j].T
            Q = dA[:, :, j] @ Var_z @ A.T + A @ Var_z @ dA[:, :, j].T + dOm
        dVar_z[:, :, j] = lyap(Q)
    sds = sdy[stationary]
    sys_ = sy[st]
    dVar_y = np.full((ny, ny, tot), np.nan)
    for j in range(tot):
        dCs, dDs = dC[stationary, :, j], dD[stationary, :, j]
        t = (dCs @ Var_z @ Cs.T + Cs @ dVar_z[:, :, j] @ Cs.T + Cs @ Var_z @ dCs.T
             + dDs @ Varinov @ Ds.T + Ds @ dS[:, :, j] @ Ds.T + Ds @ Varinov @ dDs.T)
        t[np.abs(t) < 1e-12] = 0
        dVar_y[st + (j,)] = t
    dVar_yi = np.full((ny, ny, nlags, tot), np.nan)
    dCorr_yi = np.full((ny, ny, nlags, tot), np.nan) if useautocorr else None
    tmps = tmp
    for j in range(tot):
        Ai = np.eye(A.shape[0])
        dAi = np.zeros_like(A)
        dCs, dDs = dC[stationary, :, j], dD[stationary, :, j]
        dtmp = (dA[:, :, j] @ Var_z @ Cs.T + A @ dVar_z[:, :, j] @ Cs.T + A @ Var_z @ dCs.T
                + dB[:, :, j] @ Varinov @ Ds.T + B @ dS[:, :, j] @ Ds.T + B @ Varinov @ dDs.T)
        for i in range(nlags):
            dv = dCs @ Ai @ tmps + Cs @ dAi @ tmps + Cs @ Ai @ dtmp
            dVar_yi[st + (i, j)] = dv
            if useautocorr:
                dsy = 0.5 / sds * np.diag(dVar_y[st + (j,)])
                dsy = np.outer(dsy, sds) + np.outer(sds, dsy)
                dCorr_yi[st + (i, j)] = (dv * sys_ - dsy * Var_yi[st + (i,)]) / (sys_ * sys_)
            dAi = dAi @ A + Ai @ dA[:, :, j]
            Ai = Ai @ A
    dE_y = np.zeros((ny, tot))
    dE_y[:, nsc:] = derivs["dYss"][indy, :]
    out.update(dA=dA, dB=dB, dC=dC, dD=dD, dVarinov=dS, dVar_y=dVar_y, dVar_yi=dVar_yi, dE_y=dE_y)
    if useautocorr:
        out["dCorr_yi"] = dCorr_yi
    return out


def commutation(n, m):
    """``pruned_SS.commutation(n, m)``: reshape(kron(vec(eye(n)), eye(m)), n*m, n*m) (column-major)."""
    return np.kron(np.eye(n).ravel(order="F")[:, None], np.eye(m)).reshape((n * m, n * m), order="F")


def duplication(p):
    """``pruned_SS.duplication``: duplication matrix and its Moore-Penrose inverse (the elimination matrix)."""
    a = np.tril(np.ones((p, p)))
    flat = a.ravel(order="F")
    ii = np.flatnonzero(flat)
    flat[ii] = np.arange(1, len(ii) + 1)
    a = flat.reshape((p, p), order="F")
    a = a + np.tril(a, -1).T
    j = a.ravel(order="F").astype(int) - 1
    Dp = np.zeros((p * p, p * (p + 1) // 2))
    Dp[np.arange(p * p), j] = 1
    return Dp, np.linalg.solve(Dp.T @ Dp, Dp.T)


# ---------------------------------------------------------------------------------------------------- get_jacobians.m
class IdentificationWarning(UserWarning):
    pass


def _white_spectrum(order, system, replicate_dynare_bugs):
    """At order 3 the innovations of Dynare's pruned state space are correlated with the lagged state, which get_jacobians.m and
    numerical_objective.m ignore in the spectrum: it does not integrate to the variance.  True: the state space with white innovations
    (:func:`pydyn.pruned_octave._white_innovations`)."""
    return order == 3 and bool(system) and not dynare_bug("pruned-order3-spectrum", replicate_dynare_bugs)


def pruned_higher_order(dr, Sigma, indy, nlags, useautocorr, nstatic, nspred, order, derivs=None, nsc=0, replicate_dynare_bugs=False,
                         system=True):
    """``pruned_SS.pruned_state_space_system`` at order 2 or 3 (:mod:`pydyn.pruned_octave`) in the form of :func:`pruned_first_order`;
    the matrices of the state space only with ``system`` (the spectrum reads them)."""
    from .pruned_octave import pruned_system
    indx = nstatic + np.arange(nspred)
    o = {"qz_criterium": 1 + 1e-6, "lyapunov_complex_threshold": 1e-15, "lyapunov_doubling_tol": 1e-16, "schur_vec_tol": 1e-11}
    if derivs is not None:
        derivs = dict(derivs, dYss=np.hstack([np.zeros((derivs["dYss"].shape[0], nsc)), derivs["dYss"]]), n_shock_params=nsc)
    r = pruned_system(dr, Sigma, indx, np.asarray(indy, int), order, nlags, o, derivs=derivs, replicate_dynare_bugs=replicate_dynare_bugs,
                      system=system, white=_white_spectrum(order, system, replicate_dynare_bugs))
    out = {**r, "indx": indx, "indy": indy}
    if system == "only":
        return out
    out["Var_yi"] = np.stack(r["Var_yi"], axis=2) if nlags else np.zeros((*r["Var_y"].shape, 0))
    sd = np.sqrt(np.diag(r["Var_y"]))
    sy = np.outer(sd, sd)
    if useautocorr:
        out["Corr_yi"] = out["Var_yi"] / sy[:, :, None]
    if derivs is not None:
        out["dVar_yi"] = np.stack(r["dVar_yi"], axis=2)
        if useautocorr:
            dsd = 0.5 / sd[:, None] * np.einsum("iij->ij", r["dVar_y"])
            dsy = dsd[:, None, :] * sd[None, :, None] + sd[:, None, None] * dsd[None, :, :]
            out["dCorr_yi"] = (out["dVar_yi"] * sy[:, :, None, None] - dsy[:, :, None, :] * out["Var_yi"][:, :, :, None]) / (sy * sy)[:, :, None, None]
    return out


def _legacy_second_derivatives(model_derivatives, cols, n, nm):
    """``vec(g2)`` and ``dg2`` (one column per model parameter) in Dynare's old layout: ``n x nz^2``, every symmetric entry."""
    g, dvals = model_derivatives
    rows, c, v = g[1]
    nz = len(cols)
    pos = np.full(max(cols) + 1, -1)
    pos[cols] = np.arange(nz)
    a, b = pos[c[:, 0]], pos[c[:, 1]]
    out = []
    for vals in [v] + [d[1] for d in dvals]:
        m = np.zeros(n * nz * nz)
        m[rows + n * (a * nz + b)] = vals
        m[rows + n * (b * nz + a)] = vals
        out.append(m)
    return out[0], np.stack(out[1:], axis=1) if nm else np.zeros((n * nz * nz, 0))


def _legacy_third_derivatives(model_derivatives, cols, n, derivatives=False):
    """``vec(g3)`` of ``legacy_dynamic_g3.m``: ``n x nz^3``, each symmetric entry once; with ``derivatives`` one column per model parameter."""
    g, dvals = model_derivatives
    rows, c, v = g[2]
    nz = len(cols)
    pos = np.full(max(cols) + 1, -1)
    pos[cols] = np.arange(nz)
    at = rows + n * ((pos[c[:, 0]] * nz + pos[c[:, 1]]) * nz + pos[c[:, 2]])
    m = np.zeros((n * nz**3, len(dvals) if derivatives else 1))
    for j, vals in enumerate([d[2] for d in dvals] if derivatives else [v]):
        m[at, j] = vals
    return m if derivatives else m[:, 0]


class _SpectrumStack:
    """The derivatives of the spectrum at all the frequencies stacked, ``K``, with ``K'K`` equal to Dynare's ``dSPECTRUM``: the rank is
    taken from ``K``, whose rounding errors are those of the derivatives, not from their summed product (bug
    ident-spectrum-rank-rounding).  Only the triangular factor of the QR decomposition of ``K`` is kept."""

    def __init__(self, tot, nf):
        self.nf, self.rows, self.R, self.parts, self.pending = nf, 0, np.zeros((0, tot)), [], 0

    def add(self, dO, ig):
        """``dOmega`` at frequency ``ig`` of the half grid: (elements, parameters); the other half of the circle is its conjugate."""
        w = 1.0 if ig == 0 else math.sqrt(2.0)
        part = np.concatenate([w * np.real(dO), w * np.imag(dO)])
        self.rows += len(part)
        self.pending += len(part)
        self.parts.append(part)
        if self.pending > 4000:
            self._fold()

    def _fold(self):
        self.R = np.linalg.qr(np.vstack([self.R] + self.parts), mode="r")
        self.parts, self.pending = [], 0

    def result(self, dE_y=None):
        """``(K, rows)`` of ``dSPECTRUM_NO_MEAN``, or with ``dE_y`` of ``dSPECTRUM`` (the derivatives of the mean added)."""
        self._fold()
        K, rows = self.R * math.sqrt(2 * np.pi / (2 * self.nf - 1)), self.rows
        if dE_y is not None:
            K, rows = np.linalg.qr(np.vstack([K, dE_y]), mode="r"), rows + len(dE_y)
        return K, rows


def _spectrum_gram(pr, nsc, grid_nbr, all_moves, stack=None):
    """``dSPECTRUM_NO_MEAN`` of get_jacobians.m for the pruned state space of order 2 or 3: the sum over the frequencies of
    ``dOmega'*dOmega``.  With ``analytic_derivation_mode`` 0 and -2 Dynare lets the standard deviations and correlations move the covariance
    of the innovations only; at order 3 the rules move as well (``ghxss``, ``ghuss``, ``ghs2``), which mode 1 (``all_moves``) and -1 have."""
    A, B, C, D, Sig = (pr[k] for k in ("A", "B", "C", "D", "Varinov"))
    dA, dB, dC, dD, dS = (np.moveaxis(pr[k], -1, 0) for k in ("dA", "dB", "dC", "dD", "dVarinov"))
    tot, ny, nx = len(dS), C.shape[0], A.shape[0]
    nf = grid_nbr // 2 + 1
    first = 0 if all_moves else nsc
    if stack is not None and _rl.regroup():
        return _spectrum_gram_schur(A, B, C, D, Sig, dA, dB, dC, dD, dS, first, nf, grid_nbr, stack)
    IA = np.eye(nx)
    S = np.zeros((tot, tot), complex)
    for ig in range(nf):
        z = np.exp(1j * (ig * (np.pi / (grid_nbr / 2))))
        inv = np.linalg.solve(z * IA - A, IA)
        CI, IB = C @ inv, inv @ B
        T = D + CI @ B
        Th = T.conj().T
        t = T @ (dS @ Th)
        dT = dD[first:] + dC[first:] @ IB + (CI @ dA[first:]) @ IB + CI @ dB[first:]
        m = dT @ (Sig @ Th)
        t[first:] += m + T @ Sig @ np.conj(np.swapaxes(dT, 1, 2))
        dO = np.swapaxes(t, 1, 2).reshape(tot, ny * ny).T / (2 * np.pi)
        S += (1.0 if ig == 0 else 2.0) * (dO.conj().T @ dO)
        if stack is not None:
            stack.add(dO, ig)
    return np.real(2 * np.pi * S / (2 * nf - 1))


#: state spaces up to this size have the derivatives of their transition matrix in the Schur basis as well
_SCHUR_ALL = 400


def _spectrum_gram_schur(A, B, C, D, Sig, dA, dB, dC, dD, dS, first, nf, grid_nbr, stack):
    """:func:`_spectrum_gram` with one Schur form ``A = U S U'`` for all the frequencies: ``C inv(z I - A)`` and the derivatives' rows
    ``(dC + C inv(z I - A) dA) inv(z I - A)`` are triangular solves, and the inverse itself is not needed."""
    tot, ny, nx = len(dS), C.shape[0], A.shape[0]
    S0, U = linalg.schur(A, output="complex")
    Cu, Bu, dCu = C @ U, U.conj().T @ B, dC[first:] @ U
    small = nx <= _SCHUR_ALL
    Uh = U.conj().T
    dAu = Uh @ dA[first:] @ U if small else None
    where = np.diag_indices(nx)
    trtrs = linalg.get_lapack_funcs("trtrs", (S0,))
    M = np.asfortranarray(-S0)
    diag = np.diag(S0).copy()
    m = tot - first
    S = np.zeros((tot, tot), complex)

    def right(X, M):
        """``X inv(M)`` for the triangular ``M``."""
        return trtrs(M, X.T, lower=0, trans=1)[0].T
    for ig in range(nf):
        z = np.exp(1j * (ig * (np.pi / (grid_nbr / 2))))
        M[where] = z - diag
        ci = right(Cu, M)
        T = D + ci @ Bu
        Th = T.conj().T
        t = T @ (dS @ Th)
        if m:
            c = ci @ Uh
            W = dCu + (ci @ dAu if small else (c @ dA[first:]) @ U)
            W = right(W.reshape(m * ny, nx), M)
            dT = dD[first:] + (W @ Bu).reshape(m, ny, -1) + c @ dB[first:]
            t[first:] += dT @ (Sig @ Th) + T @ Sig @ np.conj(np.swapaxes(dT, 1, 2))
        dO = np.swapaxes(t, 1, 2).reshape(tot, ny * ny).T / (2 * np.pi)
        S += (1.0 if ig == 0 else 2.0) * (dO.conj().T @ dO)
        stack.add(dO, ig)
    return np.real(2 * np.pi * S / (2 * nf - 1))


def get_jacobians(model, ghx, ghu, ys, pp, Sigma, derivs, indvobs, nstatic, nspred, nsc, opts, fd=None):
    """``identification.get_jacobians``.  ``derivs`` is the result of :func:`pydyn.params_derivs.perturbation_params_derivs` (order 1) or
    :func:`pydyn.perturbation_params_derivs.solution_derivatives` (orders 2 and 3, with the rules ``dr``); ``indvobs`` the 0-based positions of the observables in decision-rule order.  Returns a dict."""
    from .perturbation import dr_ordering
    order_var = derivs["order_var"]
    n, nexo = model.n_endo, model.n_exo
    nlags, useautocorr, grid_nbr = int(opts["ar"]), opts["useautocorr"], int(opts["grid_nbr"])
    totparam = derivs["dSigma_e"].shape[2]
    nm = derivs["dYss"].shape[1]
    obs_nbr = len(indvobs)
    Yss = ys[order_var]
    lli = model.lead_lag_incidence
    cols = [p * n + i for p in range(3) for i in range(n) if lli[i, p]] + list(3 * n + np.arange(nexo))
    order = int(opts.get("order", 1))
    J = model.dynamic_jac(np.tile(ys, 3), model.exo_steady(), pp, ys)
    g1 = J[:, cols]
    dg1 = derivs["dg1"][:, cols, :]
    r = {}
    dyn, ddyn = [Yss, vec(g1)], [derivs["dYss"], dg1.reshape(dg1.shape[0] * dg1.shape[1], nm, order="F")]
    ghxx = derivs["ghx"]
    red, dred = [vec(ghxx), vech_dyn(ghu @ Sigma @ ghu.T)], [("dghx", vec), ("dOm", vech_dyn)]
    if order > 1:
        from .perturbation_params_derivs import RULES
        dr = derivs["dr"]
        g2, dg2 = _legacy_second_derivatives(derivs["model_derivatives"], cols, n, nm)
        dyn.append(g2)
        ddyn.append(dg2)
        if order == 3:
            dyn.append(_legacy_third_derivatives(derivs["model_derivatives"], cols, n))
            replicate = bool(getattr(model, "_replicate_dynare_bugs", False))
            ddyn.append(dg2 if dynare_bug("ident-dynamic-rank-third-derivatives", replicate) else
                        _legacy_third_derivatives(derivs["model_derivatives"], cols, n, derivatives=True))
        for k in [k for q in range(2, order + 1) for k in RULES[q]]:
            red.append(np.asarray(dr[k], float).ravel(order="F"))
            dred.append(("d" + k, vec))
    r["DYNAMIC"], r["dDYNAMIC"] = np.concatenate(dyn), np.vstack(ddyn)
    r["REDUCEDFORM"] = np.concatenate([Yss] + red)
    dRF = np.zeros((len(r["REDUCEDFORM"]) - n, totparam))
    for j in range(totparam):
        dRF[:, j] = np.concatenate([f(np.asarray(derivs[k][..., j])) for k, f in dred])
    r["dREDUCEDFORM"] = np.vstack([np.hstack([np.zeros((n, nsc)), derivs["dYss"]]), dRF])
    if order == 1:
        pr = pruned_first_order(ghxx, ghu, Sigma, Yss, indvobs, nlags, useautocorr, nstatic, nspred,
                                dict(derivs, nsc=nsc))
    else:
        pr = pruned_higher_order(derivs["dr"], Sigma, indvobs, nlags, useautocorr, nstatic, nspred, order, derivs, nsc,
                                 bool(getattr(model, "_replicate_dynare_bugs", False)), system=not opts["no_identification_spectrum"])
    r["pruned"] = pr
    r["MEAN"], r["dMEAN"] = pr["E_y"], pr["dE_y"]
    if not opts["no_identification_moments"]:
        E_yyi = pr["Corr_yi"] if useautocorr else pr["Var_yi"]
        dE_yyi = pr["dCorr_yi"] if useautocorr else pr["dVar_yi"]
        mom = [pr["E_y"], vech_dyn(pr["Var_y"])] + [vec(E_yyi[:, :, i]) for i in range(nlags)]
        r["MOMENTS"] = np.concatenate(mom)
        nv = obs_nbr * (obs_nbr + 1) // 2
        d = np.zeros((obs_nbr + nv + nlags * obs_nbr ** 2, totparam))
        d[:obs_nbr] = pr["dE_y"]
        if opts["analytic_derivation_mode"] == -1:
            d[obs_nbr:] = fd(1, nlags, useautocorr, grid_nbr)
        for jp in range(totparam if opts["analytic_derivation_mode"] != -1 else 0):
            d[obs_nbr:obs_nbr + nv, jp] = vech_dyn(pr["dVar_y"][:, :, jp])
            for i in range(nlags):
                a = obs_nbr + nv + i * obs_nbr ** 2
                d[a:a + obs_nbr ** 2, jp] = vec(dE_yyi[:, :, i, jp])
        r["dMOMENTS"] = d
    else:
        r["MOMENTS"], r["dMOMENTS"] = np.zeros(0), np.zeros((0, totparam))
    # analytic derivatives only: the rounding of numerical ones (modes -1, -2) is far above what a rank test on them tolerates
    stack = _SpectrumStack(totparam, grid_nbr // 2 + 1) if opts["analytic_derivation_mode"] in (0, 1) else None
    if not opts["no_identification_spectrum"] and opts["analytic_derivation_mode"] == -1:
        nf = grid_nbr // 2 + 1
        dOm_all = fd(2, nlags, useautocorr, grid_nbr)
        S = np.zeros((totparam, totparam), complex)
        for ig in range(nf):
            dO = dOm_all[ig * obs_nbr ** 2:(ig + 1) * obs_nbr ** 2, :]
            S += (1.0 if ig == 0 else 2.0) * (dO.conj().T @ dO)
        S = np.real(2 * np.pi * S / (2 * nf - 1))
        r["dSPECTRUM_NO_MEAN"] = S
        r["dSPECTRUM"] = S + pr["dE_y"].T @ pr["dE_y"]
    elif not opts["no_identification_spectrum"] and order > 1:
        all_moves = opts["analytic_derivation_mode"] == 1
        if not all_moves and order == 3 and nsc:
            all_moves = not dynare_bug("ident-spectrum-shock-parameters", bool(getattr(model, "_replicate_dynare_bugs", False)))
        S = _spectrum_gram(pr, nsc, grid_nbr, all_moves, stack)
        r["dSPECTRUM_NO_MEAN"] = S
        r["dSPECTRUM"] = S + pr["dE_y"].T @ pr["dE_y"]
    elif not opts["no_identification_spectrum"] and opts["analytic_derivation_mode"] == 1 and \
            pr["A"].shape[0] ** 2 <= 6400:
        # kronflag == 1: Kronecker products (DerivABCD) with the transfer function at exp(-i w), as in get_jacobians.m
        nf = grid_nbr // 2 + 1
        freqs = np.arange(nf) * (np.pi / (grid_nbr / 2))
        A, B, C, D = pr["A"], pr["B"], pr["C"], pr["D"]
        nx = A.shape[0]
        IA = np.eye(nx)
        Sig, dSig = pr["Varinov"], pr["dVarinov"]
        dA, dB, dC, dD = (pr[k].reshape(pr[k].shape[0] * pr[k].shape[1], totparam, order="F") for k in ("dA", "dB", "dC", "dD"))
        dVarinov = dSig.reshape(dSig.shape[0] * dSig.shape[1], totparam, order="F")
        K_obs_exo = commutation(obs_nbr, Sig.shape[0])

        def deriv_abcd(X1, dX1, X2, dX2, X3, dX3):
            I1 = np.eye(X1.shape[0])
            return (np.kron(X3.T @ X2.T, I1) @ dX1 + np.kron(X3.T, X1) @ dX2 + np.kron(np.eye(X3.shape[1]), X1 @ X2) @ dX3)

        S = np.zeros((totparam, totparam), complex)
        for ig, w in enumerate(freqs):
            z = np.exp(-1j * w)
            zIA = z * IA - A
            zIAinv = np.linalg.solve(zIA, IA)
            Tf = D + C @ zIAinv @ B
            dzIA = -dA
            dzIAinv = np.kron(-np.linalg.solve(zIA.T, IA), zIAinv) @ dzIA
            dTf = dD + deriv_abcd(C, dC, zIAinv, dzIAinv, B, dB)
            dTf_conjt = K_obs_exo @ np.conj(dTf)
            dO = (1 / (2 * np.pi)) * deriv_abcd(Tf, dTf, Sig, dVarinov, Tf.conj().T, dTf_conjt)
            S += (1.0 if ig == 0 else 2.0) * (dO.conj().T @ dO)
            stack.add(dO, ig)
        S = np.real(2 * np.pi * S / (2 * nf - 1))
        r["dSPECTRUM_NO_MEAN"] = S
        r["dSPECTRUM"] = S + pr["dE_y"].T @ pr["dE_y"]
    elif not opts["no_identification_spectrum"]:
        nf = grid_nbr // 2 + 1
        freqs = np.arange(nf) * (np.pi / (grid_nbr / 2))
        A, B, C, D = pr["A"], pr["B"], pr["C"], pr["D"]
        IA = np.eye(A.shape[0])
        S = np.zeros((totparam, totparam), complex)
        Sig = pr["Varinov"]
        dSig = pr["dVarinov"]
        w = np.full(nf, 2.0)
        w[0] = 1.0
        chunk = max(1, int(2e6 // max(1, obs_nbr ** 2 * totparam)))
        for a in range(0, nf, chunk):
            z = np.exp(1j * freqs[a:a + chunk])
            Mz = z[:, None, None] * IA - A
            try:
                inv = np.linalg.solve(Mz, np.broadcast_to(IA, (len(z),) + IA.shape))  # (F, nx, nx), M\\I as in Octave
            except np.linalg.LinAlgError:
                # a unit root: I - A exp(-iw) is singular at w = 0; Octave warns and returns the minimum-norm least-squares
                # solution (dgelsd) for the exactly singular frequency, the LU solution for the others
                inv = np.array([mldivide_c(Mz[k], IA) for k in range(len(z))])
            T = D + C @ inv @ B                                           # transfer function (F, obs, nexo)
            Th = np.conj(np.swapaxes(T, 1, 2))
            dOm = np.zeros((len(z), obs_nbr ** 2, totparam), complex)
            for j in range(totparam):
                if j < nsc:
                    t = T @ dSig[:, :, j] @ Th
                else:
                    dinv = -inv @ (-pr["dA"][:, :, j]) @ inv
                    dT = pr["dD"][:, :, j] + pr["dC"][:, :, j] @ inv @ B + C @ dinv @ B + C @ inv @ pr["dB"][:, :, j]
                    t = dT @ Sig @ Th + T @ dSig[:, :, j] @ Th + T @ Sig @ np.conj(np.swapaxes(dT, 1, 2))
                dOm[:, :, j] = (1 / (2 * np.pi)) * np.swapaxes(t, 1, 2).reshape(len(z), -1)   # vec(), column-major
            wc = w[a:a + chunk]
            S += np.einsum("f,fpi,fpj->ij", wc, np.conj(dOm), dOm)
            if stack is not None:
                for k in range(len(z)):
                    stack.add(dOm[k], a + k)
        S = np.real(2 * np.pi * S / (2 * nf - 1))
        r["dSPECTRUM_NO_MEAN"] = S
        r["dSPECTRUM"] = S + pr["dE_y"].T @ pr["dE_y"]
    else:
        r["dSPECTRUM_NO_MEAN"] = r["dSPECTRUM"] = np.zeros((0, 0))
    r["SPECTRUM_STACK"] = None
    if stack is not None and not opts["no_identification_spectrum"]:
        r["SPECTRUM_STACK"] = stack.result(pr["dE_y"])
    r["dMINIMAL"] = None
    r["minimal_message"] = ""
    if not opts["no_identification_minimal"]:
        if obs_nbr < nexo:
            r["minimal_message"] = ("WARNING: Komunjer and Ng (2011) failed:\n       There are more shocks and measurement "
                                    "errors than observables, this is not implemented (yet).\n       Skip identification "
                                    "analysis based on minimal state space system.\n")
        else:
            SYS = {"A": ghxx[pr["indx"], :],
                   "dA": derivs["dghx"][pr["indx"], :, :], "B": ghu[pr["indx"], :], "dB": derivs["dghu"][pr["indx"], :, :],
                   "C": ghxx[indvobs, :], "dC": derivs["dghx"][indvobs, :, :], "D": ghu[indvobs, :],
                   "dD": derivs["dghu"][indvobs, :, :]}
            ok, minnx, mS = get_minimal_state_representation(SYS, True)
            if not ok:
                r["minimal_message"] = ("WARNING: Komunjer and Ng (2011) failed:\n         Conditions for minimality are not "
                                        "fullfilled:\n         Skip identification analysis based on minimal state space "
                                        "system.\n")
            else:
                tot = totparam
                dminA = mS["dA"].reshape(minnx * minnx, tot, order="F")
                dminB = mS["dB"].reshape(minnx * nexo, tot, order="F")
                dminC = mS["dC"].reshape(obs_nbr * minnx, tot, order="F")
                dminD = mS["dD"].reshape(obs_nbr * nexo, tot, order="F")
                dvechSig = derivs["dSigma_e"].reshape(nexo * nexo, tot, order="F")
                ind = np.flatnonzero(np.tril(np.ones((nexo, nexo))).ravel(order="F"))
                dvechSig = dvechSig[ind, :]
                Inx, Inu = np.eye(minnx), np.eye(nexo)
                Enu = duplication(nexo)[1]
                mA, mB, mC, mD = mS["A"], mS["B"], mS["C"], mS["D"]
                nv = nexo * (nexo + 1) // 2
                DL = np.vstack([dminA, dminB, dminC, dminD, dvechSig])
                DT = np.vstack([np.kron(mA.T, Inx) - np.kron(Inx, mA), np.kron(mB.T, Inx), -np.kron(Inx, mC),
                                np.zeros((obs_nbr * nexo, minnx ** 2)), np.zeros((nv, minnx ** 2))])
                DU = np.vstack([np.zeros((minnx ** 2, nexo ** 2)), np.kron(Inu, mB), np.zeros((obs_nbr * minnx, nexo ** 2)),
                                np.kron(Inu, mD), -2 * Enu @ np.kron(Sigma, Inu)])
                dM = np.hstack([DL, DT, DU])
                r["dMINIMAL"] = np.vstack([np.hstack([pr["dE_y"], np.zeros((obs_nbr, minnx ** 2 + nexo ** 2))]), dM])
    return r


# ---------------------------------------------------------------------------------------------------- asymptotic Hessian
class _NegativeVariance(Exception):
    """A negative prediction error variance in the univariate Kalman filter."""


class _SingularF(Exception):
    """kalman_filter.m returns an infinite likelihood where the prediction error covariance is badly conditioned; the
    caller then fails (dsge_likelihood indexes a cell with it) and identification.analysis falls back to simulation."""


def _initial_derivative(T, DT, DOm, Pstar, qz, ct):
    """The derivatives of the Lyapunov solution ``Pstar = T Pstar T' + Om`` (compute_analytic_derivation_info, lik_init = 1)."""
    lyap_T = _lyap_solver(T, qz, ct)                 # one Schur factor for all the parameters (lyapunov_symm.m, method 2)
    DP = np.zeros(DT.shape)
    for i in range(DT.shape[2]):
        DP[:, :, i] = lyap_T(DT[:, :, i] @ Pstar @ T.T + T @ Pstar @ DT[:, :, i].T + DOm[:, :, i])
    return DP


def univariate_asymptotic_hessian(Y, T, R, Q, Z, DT, DYss, DOm, Pstar, kalman_tol=1e-10, riccati_tol=1e-6, presample=0, qz=1 + 1e-6, ct=1e-15, a0=None, dPstar=None):
    """The ``asymptotic`` Hessian of ``univariate_kalman_filter.m`` (no measurement error), with
    ``univariate_computeDLIK``/``univariate_computeDstate`` and ``univariate_kalman_filter_ss``: the filter dsge_likelihood.m
    switches to where the prediction error covariance is singular.  Same arguments and result as
    :func:`asymptotic_hessian`."""
    mm, k = T.shape[0], DT.shape[2]
    Z = np.asarray(Z, int)
    pp = len(Z)
    QQ = R @ Q @ R.T
    nobs = Y.shape[1]
    a = np.zeros(mm) if a0 is None else T @ a0       # dsge_likelihood.m: a_0_given_tm1 = T*a
    P = Pstar.copy()
    DP = _initial_derivative(T, DT, DOm, Pstar, qz, ct) if dPstar is None else dPstar.copy()
    Da = np.zeros((mm, k))
    Hess = np.zeros((k, k))
    DDK = np.zeros((mm, pp, k))
    DDF = np.zeros((pp, k))
    K = np.full((mm, pp), np.nan)
    oldK = np.full(mm * pp, np.inf)

    def dstate(a, P, Da, DP, notsteady):
        Da1 = np.zeros_like(Da)
        DP1 = np.zeros_like(DP)
        for j in range(k):
            Da1[:, j] = T @ Da[:, j] + DT[:, :, j] @ a
            if notsteady:
                DP1[:, :, j] = T @ DP[:, :, j] @ T.T + DT[:, :, j] @ P @ T.T + T @ P @ DT[:, :, j].T
            else:
                DP1 = DP
        if notsteady:
            DP1 = DP1 + DOm
        return Da1, DP1

    notsteady, t = True, 0
    while notsteady and t < nobs:
        P = (P + P.T) / 2
        for i in range(pp):
            z = Z[i]
            pe = Y[i, t] - a[z]
            PZ = P[:, z].copy()
            Fi = PZ[z]
            if Fi > kalman_tol:
                Ki = PZ / Fi
                K[:, i] = Ki
                Dv = -Da[z, :] - DYss[z, :]
                DF = DP[z, z, :].copy()
                DK = DP[:, z, :] / Fi - np.outer(PZ, DF) / Fi ** 2
                DDK[:, i, :] = DK
                DDF[i, :] = DF
                Hesst = np.outer(DF, DF) / Fi ** 2 + 2 * np.outer(Dv, Dv) / Fi
                Da = Da + DK * pe + np.outer(Ki, Dv)
                DP1 = np.zeros_like(DP)
                for j in range(k):
                    DP1[:, :, j] = DP[:, :, j] - np.outer(DP[:, z, j], Ki) - np.outer(PZ, DK[:, j])
                DP = DP1
                if t + 1 > presample:
                    Hess = Hess + Hesst
                a = a + Ki * pe
                P = P - np.outer(PZ, Ki)
                P = (P + P.T) / 2
            elif Fi < 0:
                # pathological numerical case: univariate_kalman_filter.m returns LIK = {NaN, DLIK, Hess}; dsge_likelihood
                # then fails and analysis.m's catch branch (simulated moment uncertainty) runs
                raise _NegativeVariance()
        Da, DP = dstate(a, P, Da, DP, True)
        a = T @ a
        P = T @ P @ T.T + QQ
        Kv = K.ravel(order="F")
        diff = np.abs(Kv - oldK)
        notsteady = bool(np.any(~np.isnan(diff)) and np.nanmax(diff) > riccati_tol)
        oldK = Kv.copy()
        t += 1
    Hess = -Hess / 2
    if t < nobs:
        H2 = np.zeros((k, k))
        for tt in range(t, nobs):
            PP = P.copy()
            for i in range(pp):
                z = Z[i]
                pe = Y[i, tt] - a[z]
                PPZ = PP[:, z].copy()
                Fi = PPZ[z]
                if Fi > kalman_tol:
                    Ki = PPZ / Fi
                    a = a + Ki * pe
                    PP = PP - np.outer(PPZ, Ki)
                    Dv = -Da[z, :] - DYss[z, :]
                    DK, DF = DDK[:, i, :], DDF[i, :]
                    H2 = H2 + np.outer(DF, DF) / Fi ** 2 + 2 * np.outer(Dv, Dv) / Fi
                    Da = Da + DK * pe + np.outer(Ki, Dv)
            Da, _ = dstate(a, P, Da, DP, False)
            a = T @ a
        Hess = Hess + (-H2 / 2)
    return Hess


def _rcond(F):
    """Octave's rcond (reciprocal condition number in the 1-norm)."""
    try:
        return 1.0 / (np.linalg.norm(F, 1) * np.linalg.norm(np.linalg.inv(F), 1))
    except np.linalg.LinAlgError:
        return 0.0


def asymptotic_hessian(Y, T, R, Q, Z, DT, DYss, DOm, Pstar, kalman_tol=1e-10, riccati_tol=1e-6, presample=0, qz=1 + 1e-6, ct=1e-15, a0=None, dPstar=None):
    """The ``asymptotic`` Hessian of ``kalman_filter.m`` (``analytic_Hessian='asymptotic'``) as ``dsge_likelihood.m`` returns it
    (``Hess = LIK1{3}``, the negative of the information matrix): multivariate filter with analytic score and
    ``Hesst = 2 Dv' iF Dv + vec(DF)' (iF kron iF) vec(DF)`` each period, then the steady-state filter once the gain has
    converged.  ``Y`` [pp x T] (data minus the steady state of the observables), ``Z`` 0-based positions of the observables
    in the restricted state vector, ``DT``/``DOm`` [mm x mm x k], ``DYss`` [mm x k] (columns of all k parameters)."""
    mm, k = T.shape[0], DT.shape[2]
    pp = len(Z)
    Z = np.asarray(Z, int)
    QQ = R @ Q @ R.T
    nobs = Y.shape[1]
    a = np.zeros(mm) if a0 is None else T @ a0       # dsge_likelihood.m: a_0_given_tm1 = T*a
    P = Pstar.copy()
    # DP: derivatives of Pstar (lik_init=1): the first nsc are stderr/corr (no DT), the model ones have DT
    DP = _initial_derivative(T, DT, DOm, Pstar, qz, ct) if dPstar is None else dPstar.copy()
    Da = np.zeros((mm, k))
    Hess = np.zeros((k, k))
    DK = DF = None
    notsteady, oldK, t = True, np.full(1, np.inf), 0
    K = iF = None

    def step(Da, v, tmp, K, iF, DK, DF):
        Dv = -Da[Z, :] - DYss[Z, :]
        Dtmp = np.empty_like(Da)
        for ii in range(k):
            Dtmp[:, ii] = Da[:, ii] + DK[:, :, ii] @ v + K @ Dv[:, ii]
            Da[:, ii] = DT[:, :, ii] @ tmp + T @ Dtmp[:, ii]
        vecDF = DF.reshape(pp * pp, k, order="F")
        Hesst = 2 * Dv.T @ iF @ Dv + vecDF.T @ np.kron(iF, iF) @ vecDF
        return Da, Hesst

    while notsteady and t < nobs:
        v = Y[:, t] - a[Z]
        F = P[np.ix_(Z, Z)]
        rescale = False
        if _rcond(F) < kalman_tol:
            sig = np.sqrt(np.diag(F))
            if np.any(np.diag(F) < kalman_tol) or _rcond(F / np.outer(sig, sig)) < kalman_tol:
                raise _SingularF()
            rescale = True
        iF = np.linalg.inv(F / np.outer(sig, sig)) / np.outer(sig, sig) if rescale else np.linalg.inv(F)
        K = P[:, Z] @ iF
        Ptmp = T @ (P - K @ P[Z, :]) @ T.T + QQ
        tmp = a + K @ v
        # computeDKalman
        tmpP = P - K @ P[Z, :]
        DF = np.zeros((pp, pp, k))
        DK = np.zeros((mm, pp, k))
        DP1 = np.zeros_like(DP)
        for ii in range(k):
            DF[:, :, ii] = DP[np.ix_(Z, Z)][:, :, ii]
            DiF = -iF @ DF[:, :, ii] @ iF
            DK[:, :, ii] = DP[:, Z, ii] @ iF + P[:, Z] @ DiF
            Dtmp = DP[:, :, ii] - DK[:, :, ii] @ P[Z, :] - K @ DP[Z, :, ii]
            DP1[:, :, ii] = DT[:, :, ii] @ tmpP @ T.T + T @ Dtmp @ T.T + T @ tmpP @ DT[:, :, ii].T + DOm[:, :, ii]
        DP = DP1
        Da, Hesst = step(Da, v, tmp, K, iF, DK, DF)
        if t + 1 > presample:
            Hess = Hess + Hesst
        a = T @ tmp
        P = Ptmp
        notsteady = np.max(np.abs(K.ravel(order="F") - oldK)) > riccati_tol
        oldK = K.ravel(order="F")
        t += 1
    Hess = -Hess / 2
    if t < nobs:
        H2 = np.zeros((k, k))
        for tt in range(t, nobs):
            v = Y[:, tt] - a[Z]
            tmp = a + K @ v
            Da, Hesst = step(Da, v, tmp, K, iF, DK, DF)
            H2 = H2 + Hesst
            a = T @ tmp
        Hess = Hess + (-H2 / 2)
    return Hess


# ---------------------------------------------------------------------------------------------------- options
_FLAG_OPTIONS = ("no_identification_strength", "no_identification_reducedform", "no_identification_moments",
                 "no_identification_minimal", "no_identification_spectrum")
_COSMETIC = {"nodisplay", "nograph", "graph_format", "tex", "TeX", "prior_trunc", "gsa_sample_file", "load_ident_files",
             "diffuse_filter", "lik_init", "schur_vec_tol", "kalman_algo", "kalman_tol", "diffuse_kalman_tol",
             "use_univariate_filters_if_singularity_is_detected", "heteroskedastic_filter", "analytic_derivation",
             "periods", "replic", "prior_range"}
_KNOWN = {"parameter_set", "ar", "useautocorr", "normalize_jacobians", "tol_rank", "tol_deriv", "tol_sv",
          "checks_via_subsets", "max_dim_subsets_groups", "max_dim_cova_group", "grid_nbr", "advanced", "prior_mc", "order",
          "analytic_derivation_mode", *_FLAG_OPTIONS} | _COSMETIC


def identification_options(raw, totparam_nbr, prior_exist, default_mode=0):
    """``options_ident`` as run.m completes it (defaults of ``set_default_option``)."""
    raw = dict(raw or {})
    unknown = sorted(set(raw) - _KNOWN)
    if unknown:
        raise NotImplementedError("identification option(s) not supported: " + ", ".join(unknown))
    o = {"gsa_sample_file": 0, "parameter_set": "prior_mean", "load_ident_files": 0, "useautocorr": 0, "ar": 1,
         "prior_mc": 1, "prior_range": 0, "periods": 300, "replic": 100, "advanced": 0, "normalize_jacobians": 1,
         "grid_nbr": 5000, "tol_rank": "robust", "tol_deriv": 1e-8, "tol_sv": 1e-3, "schur_vec_tol": 1e-11}
    for k, v in raw.items():
        o[k] = v
    for k in ("ar", "grid_nbr", "prior_mc", "advanced", "useautocorr", "normalize_jacobians", "load_ident_files"):
        o[k] = int(o[k])
    if o["grid_nbr"] % 2:
        o["grid_nbr"] += 1
    for f in _FLAG_OPTIONS:
        o[f] = 1 if f in raw else 0
    if not o["no_identification_strength"] or o["advanced"] == 1:
        o["no_identification_reducedform"] = 0
        o["no_identification_moments"] = 0
    if o["gsa_sample_file"] or o["load_ident_files"]:
        raise NotImplementedError("identification: load_ident_files is not supported" if o["load_ident_files"] else
                                  "identification: gsa_sample_file needs a sensitivity command run by pydyn.dynare()")
    if "diffuse_filter" in raw:                    # run.m: options_ident.lik_init = 3 overwrites any other lik_init
        o["lik_init"] = 3
    o.setdefault("lik_init", 1)
    if o["lik_init"] == 3:                         # the diffuse filter is not compatible with analytic derivation
        o["analytic_derivation"] = 0
    o.setdefault("analytic_derivation", 1)
    o.setdefault("order", 1)
    o["order"] = int(o["order"])
    if o["order"] > 1:
        o["analytic_derivation"] = 0               # run.m: not compatible with the analytic derivatives of the likelihood
    o.setdefault("analytic_derivation_mode", default_mode)
    o["analytic_derivation_mode"] = int(o["analytic_derivation_mode"])
    if not prior_exist:
        o["prior_mc"], o["prior_range"] = 1, 0
    if totparam_nbr < 2:
        o["advanced"] = 0
    o["max_dim_cova_group"] = min(int(o.get("max_dim_cova_group", min(2, totparam_nbr - 1))), totparam_nbr - 1)
    o.setdefault("checks_via_subsets", 0)
    o["checks_via_subsets"] = int(o["checks_via_subsets"])
    o["max_dim_subsets_groups"] = int(o.get("max_dim_subsets_groups", min(4, totparam_nbr - 1)))
    return o


# ---------------------------------------------------------------------------------------------------- the analysis
def _rows_above(M, tol):
    """``find(max(abs(M'),[],1) > tol)``: rows of M with an element above tol (0-based)."""
    if M.size == 0:
        return np.zeros(0, int)
    return np.flatnonzero(np.max(np.abs(M), axis=1) > tol)


def _empty_checks(param_nbr):
    """``checks`` of an empty Jacobian (no parameter to study): what Octave returns."""
    return {"cond": 0.0, "rank": 0.0, "ind0": np.zeros((1, 0)), "indno": np.zeros((1, 0)), "ino": 0.0,
            "Mco": np.zeros((0, 1)), "Pco": np.zeros((0, 0)), "jweak": np.zeros((1, 0)), "jweak_pair": np.zeros((1, 0))}


def _norm_rows(M):
    if M.size == 0:
        return np.zeros((0, 0))
    return np.repeat(np.max(np.abs(M), axis=1)[:, None], M.shape[1], axis=1)


def _svd_SV(M, totparam_nbr):
    """``[~,S,V] = svd(M,0)`` padded as analysis.m does."""
    U, s, Vh = linalg.svd(M, full_matrices=M.shape[0] < M.shape[1], lapack_driver="gesvd")
    V = Vh.T
    S = np.concatenate([s, np.zeros(M.shape[1] - M.shape[0])]) if M.shape[0] < M.shape[1] else s
    if totparam_nbr > 8:
        sel = list(range(4)) + list(range(len(S) - 4, len(S)))
        return S[sel], V[:, sel]
    return S, V


def _remove_problematic(idx, problparset):
    """``RemoveProblematicParameterSets``: drop the subsets that contain an already known problematic set."""
    idx = [list(r) for r in idx]
    if not idx:
        return idx
    iset = len(idx[0])
    for iii in range(1, iset):
        sets = problparset[iii - 1]
        if sets is None or len(sets) == 0:
            continue
        if iii == 1:
            sets = [[v] for v in sets]
        for st in sets:
            ss = set(st)
            idx = [r for r in idx if sum(1 for x in r if x in ss) != iii]
    return idx


def _cosn_groups(J, ii, combos, block=20000):
    """NaN for a group with collinear columns, whose answer depends on LAPACK's cut-off; otherwise :func:`cosn` (to rounding) of column ``ii`` of ``J`` with the columns of every row of ``combos``, the products of all groups together."""
    y, out = J[:, ii], []
    for k in range(0, len(combos), block):
        A = np.ascontiguousarray(J[:, combos[k:k + block]].transpose(1, 0, 2))
        x, _, sv, err = _FAST_LSTSQ(A, np.broadcast_to(y[:, None], (len(A), len(y), 1)).copy(), EPS / 2, "gelsd", False, False)
        if err:
            return np.full(len(combos), np.nan)
        b = x[:, :A.shape[2], :]
        b[~np.isfinite(b).all(axis=(1, 2))] = 0.0
        yhat = (A @ b)[:, :, 0]
        with np.errstate(all="ignore"):
            c = np.abs(yhat @ y) / np.sqrt((y @ y) * np.sum(yhat * yhat, axis=1))
        c = np.where(yhat.any(axis=1), c, 0.0)
        c[~(sv[:, -1] * _COS_COND > sv[:, 0])] = np.nan
        out.append(c)
    return np.concatenate(out)


def bruteforce(J, max_dim_cova_group, tol_deriv):
    """``identification.bruteforce``: for every parameter the group of up to ``max_dim_cova_group`` other parameters whose
    Jacobian columns best reproduce its column (multiple cosine, largest over all groups of that size). Returns the cell
    ``pars`` (totparam x max_dim, 1-based indices, NaN for no collinearity, [] if not reached) and ``cosnJ``."""
    tot = J.shape[1]
    cosnJ = np.zeros((tot, max_dim_cova_group))
    pars = np.empty((tot, max_dim_cova_group), dtype=object)
    for r in range(tot):
        for c in range(max_dim_cova_group):
            pars[r, c] = np.zeros((0, 0))
    grouped = _rl.regroup() and _FAST_LSTSQ is not None and np.isfinite(J).all()
    small = _row_compressed(J) if grouped else None
    for ll in range(1, max_dim_cova_group + 1):
        for ii in range(tot):
            tmp = [k for k in range(tot) if k != ii]
            combos = list(itertools.combinations(tmp, ll))
            if grouped:                      # the groups that can be the largest are then evaluated as Dynare does: rounding decides between equal ones
                c2 = _cosn_groups(small, ii, np.array(combos))
                near = np.flatnonzero(~(c2 < np.nanmax(c2) - 1e-6)) if np.isfinite(c2).any() else np.arange(len(combos))
                combos = [combos[k] for k in near]
            c2 = np.array(cosn_many([np.hstack([J[:, [ii]], J[:, list(cm)]]) for cm in combos]))
            cosnJ[ii, ll - 1] = np.max(c2)
            if cosnJ[ii, ll - 1] > tol_deriv:
                if ll > 1 and (cosnJ[ii, ll - 1] - cosnJ[ii, ll - 2]) < tol_deriv:
                    pars[ii, ll - 1] = np.concatenate([np.ravel(pars[ii, ll - 2]), [np.nan]]).reshape(1, -1)
                    cosnJ[ii, ll - 1] = cosnJ[ii, ll - 2]
                else:
                    k = int(np.flatnonzero(c2 == np.max(c2))[0])
                    pars[ii, ll - 1] = (np.array(combos[k], float) + 1).reshape(1, -1)
            else:
                pars[ii, ll - 1] = np.full((1, ll), np.nan)
    return pars, cosnJ


def _grow(a, n):
    """MATLAB/Octave growth by assignment: a larger array with zeros in the new rows."""
    if a.shape[0] >= n:
        return a
    return np.vstack([a, np.zeros((n - a.shape[0], a.shape[1]))])


class _FDFailure(Exception):
    """compute_decision_rules fails at a finite-difference point."""


class IdentificationStop(Exception):
    """The model does not solve at the point tested (Dynare prints a message and returns)."""


class Identification:
    """One ``identification`` statement on a :class:`pydyn.Model`: the parameter set (``estimated_params`` or all stderr and
    model parameters), the solution and the Jacobians at a point (:meth:`analysis`) and the statement itself
    (:meth:`run_point`)."""

    def __init__(self, model, raw_options, estimation=None, rng=None, no_priors=False, posterior_getter=None, sample=None,
                 inherited=None):
        self.rng = rng
        #: the parameter names of the printed text, or None (nothing is printed); ``noprint`` silences dyntable's tables
        self.printer, self.noprint = None, False
        #: identification.run's argument pdraws0 (the sensitivity analysis) or the sample of gsa_sample_file: the draws of the Monte
        #: Carlo part, one per row
        self.sample = None if sample is None else np.atleast_2d(np.asarray(sample, float))
        if self.sample is not None:
            raw_options = {**dict(raw_options or {}), "prior_mc": self.sample.shape[0], "load_ident_files": 0, "gsa_sample_file": 0}
        self.max_bytes = 1e8                               # options_.MaxNumberOfBytes
        self.posterior_getter = posterior_getter           # get_posterior_parameters(type, est) of the running .mod file
        from .estimation import Estimation
        self.model = model
        #: fields of options_ that run.m leaves in force (set by options_ lines or by an estimation before the statement)
        self.inherited = dict(inherited or {})
        self.raw = dict(raw_options or {})
        leftover_messages = self._drop_leftovers()
        self.varobs = list(model.varobs)
        if not self.varobs:
            raise NotImplementedError("identification: the model has no varobs statement (Dynare stops there too)")
        self.est = estimation
        if estimation is None and not no_priors and model.estimated_entries():
            self.est = _IdentEstimation(model, order=1)
        self.prior_exist = self.est is not None
        n_exo = model.n_exo
        if self.prior_exist:
            g = self.est._groups
            if g["vn"] or g["cn"]:
                raise NotImplementedError("Identification does not (yet) support measurement errors. Instead, define them "
                                          "explicitly as varexo and provide measurement equations in the model definition.")
            self.indpmodel = np.array([k for _, k, _ in g["p"]], int)
            self.indpstderr = np.array([k for _, k, _ in g["vx"]], int)
            self.indpcorr = np.array([k for _, k, _ in g["cx"]], int).reshape(-1, 2)
            self.names = list(self.est.names)
        else:
            self.indpmodel = np.arange(len(model.param_names))
            self.indpstderr = np.arange(n_exo)
            self.indpcorr = np.zeros((0, 2), int)
            self.names = [f"SE_{e}" for e in model.exo_names] + list(model.param_names)
        self.nsc = len(self.indpstderr) + len(self.indpcorr)
        self.totparam_nbr = self.nsc + len(self.indpmodel)
        self.modparam_nbr = len(self.indpmodel)
        self.stderrparam_nbr = len(self.indpstderr)
        self.corrparam_nbr = len(self.indpcorr)
        from .perturbation import dr_ordering
        order_var, state_var, cnt = dr_ordering(model.lead_lag_incidence)
        self.order_var = order_var
        inv = np.empty(model.n_endo, int)
        inv[order_var] = np.arange(model.n_endo)
        self.indvobs = inv[[model._ie[v] for v in self.varobs]]
        self.nstatic, self.nspred = cnt["nstatic"], cnt["npred"] + cnt["nboth"]
        self.opts = identification_options(self.raw, self.totparam_nbr, self.prior_exist,
                                           int(self.inherited.get("analytic_derivation_mode", 0)))
        self._check_estimation_init()
        # run.m warns about diffuse_filter whatever follows; the other two matter only where Dynare would stop
        said = [m for m in leftover_messages if self.opts["analytic_derivation"] or m.startswith("WARNING")]
        self.messages_init = list(getattr(self, "messages_init", [])) + said
        self._check_skewed_shocks()
        self.tex_sink = None          # set by pydyn.dynare() when options_.TeX is on: called as tex_sink(ident, pars, cosnJ)
        self.tittxt = ""              # options_ident.tittxt: the title text of the analysis at hand
        self._pers = {}
        self._set_derivation_mode(default_mode_set="analytic_derivation_mode" in self.raw)
        from . import optimal_policy as _op
        if (_op.is_discretionary(model) or _op.is_ramsey(model)) and self.opts["analytic_derivation_mode"] != -1:
            # +identification/run.m
            self.opts["analytic_derivation_mode"] = -1
            self.messages_init = list(getattr(self, "messages_init", [])) + [
                "identification.run: discretionary_policy and ramsey_policy require analytic_derivation_mode=-1. Resetting the option."]
        if self.prior_exist and not self.est.prior.is_bayesian:
            self.opts["prior_mc"] = 1                 # only bounds in estimated_params: one single point
        if self.opts["order"] not in (1, 2, 3):
            raise NotImplementedError("identification: order must be 1, 2 or 3 (Dynare's pruned state space goes up to order 3)")
        if self.opts["analytic_derivation_mode"] not in (0, 1, -1, -2):
            raise NotImplementedError("identification: analytic_derivation_mode must be 0, 1, -1 or -2")
        if self.opts["order"] > 1:
            from .results_oo import _hessian_eq_zero
            if model.max_deriv_order < 2 or _hessian_eq_zero(model):
                raise ValueError(f"order={self.opts['order']}: the second derivatives of the model are all zero; Dynare 7.2 stops too "
                                 "(its solution has order 1 then): use order=1")
        if not self.prior_exist and (model.measurement_errors or model.me_cov):          # run.m prints this
            self.messages_init = list(getattr(self, "messages_init", [])) + [
                "identification.run:: Identification does not support measurement errors (yet) and will ignore them in the following. "
                "To test their identifiability, instead define them explicitly as varexo and provide measurement equations in the "
                "model definition."]
        unused = self._unused_options()
        if unused:
            self.messages_init = list(getattr(self, "messages_init", [])) + unused

    def _drop_leftovers(self):
        """Settings in ``options_`` that an estimation (or an ``options_`` line meant for one) left behind and with which
        dynare_estimation_init.m would stop (noted bug ident-leftover-filter-options): taken out of ``inherited``, with the
        messages about them.  What the identification statement itself says stays as in Dynare."""
        out = []
        if self.inherited.pop("diffuse_filter", False) and "diffuse_filter" not in self.raw:
            out.append("WARNING IDENTIFICATION: Previously the diffuse_filter option was used, but it was not passed to the "
                       "identification command. This may result in problems if your model contains unit roots.")    # run.m's text
        for k in ("fast_kalman_filter", "heteroskedastic_filter"):
            if self.inherited.pop(k, False) and k not in self.raw:
                out.append(f"options_.{k}, left by an estimation or an options_ line, is ignored by identification (Dynare 7.2 stops)")
        return out

    def option(self, name, default):
        """``options_.<name>`` inside run.m: the statement's value, else the one in force, else ``default``."""
        v = self.raw.get(name, self.inherited.get(name, default))
        return default if v is None or np.size(v) == 0 else v

    def _check_estimation_init(self):
        """The errors of ``dynare_estimation_init.m``, which +identification/run.m calls, about the statement's options and the
        initial values."""
        if self.opts["analytic_derivation"] and self.raw.get("heteroskedastic_filter"):
            raise ValueError("estimation option conflict: analytic_derivation isn't available for heteroskedastic_filter")
        if self.prior_exist and self.est.prior.is_bayesian:
            e = self.est
            lb, ub = e.prior.bounds(float(self.option("prior_trunc", 1e-10)))
            x = np.array(e.x0, float)
            bad = (x < np.fmax(lb, e.user_lb)) | (x > np.fmin(ub, e.user_ub))
            if bad.any():
                raise ValueError(f"Initial value(s) of {', '.join(n for n, b in zip(e.names, bad) if b)} are outside parameter bounds.")

    def _unused_options(self):
        """One message per reason for the options of the statement that this run does not read (Dynare 7.2 is silent)."""
        raw, o, said = self.raw, self.opts, {}

        def unused(why, *names):
            for k in names:
                if k in raw and not any(k in v for v in said.values()):
                    said.setdefault(why, []).append(k)
        if not self.prior_exist:
            unused("there is no estimated_params block", "parameter_set", "prior_mc", "prior_range", "prior_trunc")
        elif not self.est.prior.is_bayesian:
            unused("estimated_params has no priors", "parameter_set", "prior_mc", "prior_range", "prior_trunc")
        if o["prior_mc"] <= 1:
            unused("read only with prior_mc > 1 (and by the draws where the model does not solve)", "prior_range")
        if not o["advanced"]:
            unused("read only with advanced=1", "max_dim_cova_group")
        if not o["checks_via_subsets"]:
            unused("read only with checks_via_subsets=1", "max_dim_subsets_groups")
        for f in ("no_identification_reducedform", "no_identification_moments"):
            if f in raw and not o[f]:
                unused("the strength and advanced analyses need it: give no_identification_strength too, without advanced=1", f)
        filters = ("lik_init", "kalman_algo", "kalman_tol", "use_univariate_filters_if_singularity_is_detected")
        if o["order"] > 1 or o["no_identification_strength"] or not self.prior_exist or not self.est.prior.is_bayesian:
            unused("they concern the asymptotic Hessian, which is not computed here",
                   *(k for k in filters if not (k == "lik_init" and o["lik_init"] == 3)))
        unused("no filter of identification reads it", "diffuse_kalman_tol")
        if not o["analytic_derivation"]:                    # with it, _check_estimation_init has refused the option
            unused("identification has no filter with changing variances", "heteroskedastic_filter")
        return [f"{', '.join(v)}: no effect here ({why})" for why, v in said.items()]

    def _check_skewed_shocks(self):
        """The checks of ``dynare_estimation_init.m``, which +identification/run.m calls, for skewed shocks."""
        from .skewed_kalman import SkewedFilterError, check_options
        algo = self.raw.get("kalman_algo", getattr(self.model, "_kalman_algo", 0))
        estimated = self.prior_exist and bool(self.est._groups["sx"])
        try:
            check_options({"kalman_algo": algo}.get, len(self.model.Skew_e) > 0, estimated)
        except SkewedFilterError as exc:
            raise ValueError(str(exc)) from None
        if int(np.ravel(algo)[0] or 0) == 5 and self.opts["analytic_derivation"]:
            raise ValueError("analytic derivation is incompatible with pruned skewed Kalman filter")
        if self.opts["order"] > 1:
            from .skewed_kalman import warn_ignored
            warn_ignored(self.model, "identification at order > 1")
        if estimated:
            raise NotImplementedError("the skewness of a shock is not among the parameters that can be analysed (Dynare 7.2 stops with "
                                      "nonconformant arguments): take the skew lines out of estimated_params")

    def tex_names(self):
        """``options_ident.name_tex`` (run.m, get_the_name.m): the TeX names of the parameters studied."""
        raw = self.model.raw
        exo_tex = [d.get("texName", d["name"]) for d in raw.get("exogenous", [])]
        par_tex = [d.get("texName", d["name"]) for d in raw.get("parameters", [])]
        if not self.prior_exist:
            return [f"$ SE_{{{t}}} $" for t in exo_tex] + [f"$ {t} $" for t in par_tex]
        out = []
        for k in self.indpstderr:
            out.append(f"$ \\sigma_{{{exo_tex[k]}}} $")
        for a, b in self.indpcorr:
            out.append(f"$ \\rho_{{{exo_tex[a]},{exo_tex[b]}}} $")
        for k in self.indpmodel:
            out.append(f"$ {par_tex[k]} $")
        return out

    def _set_derivation_mode(self, default_mode_set):
        """dynare_estimation_init.m: where the steady-state file changes parameter values (or leaves some NaN) at the
        estimated parameters varied by 1 %, Dynare re-sets ``analytic_derivation_mode`` to -2 (numerical derivatives of
        the steady state and the dynamic Jacobian) unless the statement gives the mode itself."""
        from .steady import steady_state, SteadyStateError
        o = self.opts
        if not o["analytic_derivation"] or o["order"] != 1:
            return
        m = self.model
        if self.prior_exist:
            if len(self.indpmodel) == 0:
                return
            x0 = np.array(self.est.x0, float)
            pvec = np.array(self.est.calibration(x0)["params"], float)
            pvec[self.indpmodel] *= 1.01
        else:
            pvec = np.array(m.params, float) * 1.01
        try:
            _, pp = steady_state(m, pvec)
        except (SteadyStateError, NotImplementedError):
            return
        pp = np.asarray(pp, float)
        with np.errstate(invalid="ignore"):
            diff = pp - pvec
        if np.any(diff != 0):                                 # NaN differences count, as find() does
            if not default_mode_set:
                o["analytic_derivation_mode"] = -2
                self.messages_init = ["The steadystate file changed the values of parameters or left some NaN: the "
                                      "derivatives of the Jacobian and steady state are computed numerically "
                                      "(analytic_derivation_mode = -2)"]

    # ---------------------------------------------------------------------------------------- parameter vectors
    def calibration(self):
        """``get_all_parameters``: the model's own values of the parameters studied, in Dynare's order."""
        m = self.model
        if not self.prior_exist:
            return np.concatenate([np.sqrt(np.diag(np.asarray(m.Sigma_e, float))), np.asarray(m.params, float)])
        e = self.est
        sd = np.sqrt(np.diag(np.asarray(m.Sigma_e, float)))
        out = [sd[k] for k in self.indpstderr] + [e._corr0[a, b] for a, b in self.indpcorr] \
              + [m.params[k] for k in self.indpmodel]
        return np.array(out, float)

    def point(self):
        """The parameter vector and its label for the statement's ``parameter_set`` (run.m)."""
        ps = self.opts["parameter_set"]
        if not self.prior_exist:
            return self.calibration(), "Current_params"
        e = self.est
        if not e.prior.is_bayesian:
            return np.array(e.x0, float), "ML_Starting_value"
        if ps == "calibration":
            return self.calibration(), "calibration"
        if ps == "prior_mean":
            return np.array(e.prior.p1, float), "prior_mean"
        if ps == "prior_mode":
            from .smoother import prior_mode
            return prior_mode(e.prior), "prior_mode"      # NaN for a uniform prior: the model does not solve there
        if ps in ("posterior_mode", "posterior_mean", "posterior_median"):
            if self.posterior_getter is None:
                raise NotImplementedError(f"identification: parameter_set={ps} needs the results of an estimation in the .mod file")
            return np.array(self.posterior_getter(ps[10:], e), float), ps
        raise ValueError(f"The option 'parameter_set' has an invalid value ({ps})")

    # ---------------------------------------------------------------------------------------- solution
    def solve(self, theta):
        """Steady state, first-order solution and parameter derivatives at ``theta`` (``compute_decision_rules`` +
        ``get_perturbation_params_derivs``); raises :class:`IdentificationStop` where the model does not solve."""
        from .params_derivs import perturbation_params_derivs, ParamsDerivsError
        from .perturbation import BlanchardKahnError
        from .steady import steady_state, SteadyStateError
        m = self.model
        theta = np.asarray(theta, float)
        if self.prior_exist:
            cal = self.est.calibration(theta)
            pvec, Sigma = cal["params"], cal["Sigma_e"]
        else:
            pvec, Sigma = np.array(theta[m.n_exo:], float), np.array(m.Sigma_e, float)
        old_sigma = m.Sigma_e
        try:
            m.Sigma_e = Sigma
            try:
                ys, pp = steady_state(m, pvec)
                pp = np.asarray(pp, float)
                if not (np.all(np.isfinite(ys)) and np.all(np.isfinite(pp))):
                    raise SteadyStateError("steady state or parameters are not finite")
                if self.opts["analytic_derivation_mode"] == -1:
                    return self._solve_fd(theta, ys, pp, pvec, Sigma)
                numerical = self.opts["analytic_derivation_mode"] == -2
                if not numerical and np.any((pp != pvec) & ~(np.isnan(pp) & np.isnan(pvec))):
                    raise NotImplementedError("identification: the steady-state file changes parameter values although "
                                              "analytic_derivation_mode is 0 or 1 (Dynare's analytic derivatives are then "
                                              "wrong); use analytic_derivation_mode=-2")
                if self.opts["order"] > 1:
                    from .perturbation_params_derivs import solution_derivatives
                    dr = self._higher_rules(ys, pp, Sigma)
                    d = solution_derivatives(m, dr, Sigma, self.indpmodel, self.indpstderr, self.indpcorr, order=self.opts["order"], params=pp,
                                             mode=-2 if numerical else 0, replicate_dynare_bugs=bool(getattr(m, "_replicate_dynare_bugs", False)))
                    d["dr"], d["ghx"], d["ghu"] = dr, np.asarray(dr["ghx"], float), np.asarray(dr["ghu"], float)
                else:
                    d = perturbation_params_derivs(m, self.indpmodel, self.indpstderr, self.indpcorr, ys=ys, params=pp,
                                                   numerical=numerical,
                                                   kron=self.opts["analytic_derivation_mode"] == 1)
            except (SteadyStateError, BlanchardKahnError) as exc:
                from .dynare_errors import info_from_exception
                stop = IdentificationStop(str(exc))
                stop.info = info_from_exception(exc)          # Dynare's info, for get_error_message
                raise stop from None
            except ParamsDerivsError as exc:
                raise NotImplementedError(f"identification: {exc}") from None
        finally:
            m.Sigma_e = old_sigma
        return {"ys": ys, "pp": pp, "Sigma": Sigma, "derivs": d}

    def _higher_rules(self, ys, pp, Sigma):
        """``compute_decision_rules`` at order 2 (dyn_second_order_solver.m) or 3 (the k-order library)."""
        from .korder import KOrderError, k_order
        from .perturbation import BlanchardKahnError
        kw = dict(ys=np.asarray(ys, float), params=np.asarray(pp, float), pruning=True, loglinear=False, Sigma_e=Sigma)
        if self.opts["order"] == 2 and not self.model.options.get("stoch_simul", {}).get("k_order_solver"):
            from .second_order import second_order
            return second_order(self.model, **kw)
        from .second_order import _check_solvable
        _check_solvable(self.model, self.opts["order"])      # stochastic_solvers.m's error(), at order 3 too
        try:
            return k_order(self.model, order=self.opts["order"], **kw)
        except KOrderError as exc:
            err = BlanchardKahnError(str(exc))
            err.info = getattr(exc, "info", None) or (9,)
            raise err from None

    # ---------------------------------------------------------------------------------------- analytic_derivation_mode = -1
    def _fd_point(self, theta):
        """``compute_decision_rules`` at ``theta`` (stderr, corr, model parameters): steady state, parameters after the
        steady-state file, Sigma_e and the first-order solution matrices ghx, ghu in decision-rule order.  Raises
        :class:`_FDFailure` where the model does not solve (``info > 0`` in Dynare)."""
        from .perturbation import first_order, dr_ordering, BlanchardKahnError
        from .steady import steady_state, SteadyStateError
        m = self.model
        theta = np.asarray(theta, float)
        if self.prior_exist:
            cal = self.est.calibration(theta)
            pvec, Sigma = cal["params"], cal["Sigma_e"]
        else:
            # set_all_parameters: Sigma_e(k,k) = x^2, correlations kept; the calibrated covariance matrix otherwise
            n_exo = m.n_exo
            S0 = np.asarray(m.Sigma_e, float)
            sd0 = np.sqrt(np.diag(S0))
            with np.errstate(all="ignore"):
                corr = S0 / np.outer(sd0, sd0)
            corr[~np.isfinite(corr)] = 0.0
            np.fill_diagonal(corr, 1.0)
            sd = np.sqrt(theta[:n_exo] ** 2)
            Sigma = np.diag(sd) @ corr @ np.diag(sd)
            pvec = np.array(theta[n_exo:], float)
        old_sigma = m.Sigma_e
        try:
            m.Sigma_e = Sigma
            try:
                ys, pp = steady_state(m, pvec)
                ys, pp = np.asarray(ys, float), np.asarray(pp, float)
                if not (np.all(np.isfinite(ys)) and np.all(np.isfinite(pp))):
                    raise SteadyStateError("steady state or parameters are not finite")
                if self.opts["order"] > 1:
                    dr = self._higher_rules(ys, pp, Sigma)
                    return {"ys": ys, "pp": pp, "Sigma": np.asarray(Sigma, float), "ghx": np.asarray(dr["ghx"], float),
                            "ghu": np.asarray(dr["ghu"], float), "dr": dr}
                sol = first_order(m, ys=ys, params=pp, loglinear=False)
            except (SteadyStateError, BlanchardKahnError) as exc:
                raise _FDFailure(str(exc)) from None
        finally:
            m.Sigma_e = old_sigma
        order_var, state_var, _ = dr_ordering(m.lead_lag_incidence)
        return {"ys": ys, "pp": pp, "Sigma": np.asarray(Sigma, float), "ghx": sol.G[np.ix_(order_var, state_var)],
                "ghu": sol.H[order_var]}

    def _fjaco(self, f, x):
        """``identification.fjaco`` (two-sided differences, step ``dynatol.x * max(|x|, 1)``, ``dynatol.x = 1e-5``)."""
        x = np.asarray(x, float)
        h = 1e-5 * np.maximum(np.abs(x), 1.0)
        xh1, xh0 = x + h, x - h
        hh = xh1 - xh0
        cols = []
        for j in range(len(x)):
            vals = []
            for xv in (xh1[j], xh0[j]):
                xx = x.copy()
                xx[j] = xv
                try:
                    vals.append(f(xx))
                except _FDFailure as exc:
                    raise ValueError("fjaco.m: numerical two-sided difference method yields errors in solution algorithm"
                                     f" (cannot solve the model for {self.names[j]}: {exc})") from None
            cols.append((vals[0] - vals[1]) / hh[j])
        return np.stack(cols, axis=1)

    def _solve_fd(self, theta, ys, pp, pvec, Sigma):
        """``analytic_derivation_mode = -1``: every Jacobian by two-sided finite differences of ``compute_decision_rules``
        (``get_perturbation_params_derivs.m`` with ``get_perturbation_params_derivs_numerical_objective.m``)."""
        from .params_derivs import numerical_dys_dJ
        m = self.model
        n, nexo, nspred = m.n_endo, m.n_exo, self.nspred
        ns, nc, nm = self.stderrparam_nbr, self.corrparam_nbr, self.modparam_nbr
        tot = self.totparam_nbr
        theta = np.asarray(theta, float)
        x0 = theta.copy()
        x0[self.nsc:] = np.asarray(pp, float)[self.indpmodel]          # xparam1 = get_all_parameters(M_): M_.params after resol
        try:
            base = self._fd_point(x0)
        except _FDFailure as exc:
            raise IdentificationStop(str(exc)) from None
        ghx, ghu = base["ghx"], base["ghu"]
        Sigma = base["Sigma"]

        order = self.opts["order"]
        higher = []
        if order > 1:
            from .perturbation_params_derivs import RULES, _finite_differences
            higher = [k for q in range(2, order + 1) for k in RULES[q]]

        def f_sol(x):
            r = self._fd_point(x)
            return np.concatenate([r["Sigma"].ravel(order="F"), r["ghx"].ravel(order="F"), r["ghu"].ravel(order="F")]
                                  + [np.asarray(r["dr"][k], float).ravel(order="F") for k in higher])
        dSG = self._fjaco(f_sol, x0)
        a = nexo * nexo
        dSigma = dSG[:a].reshape((nexo, nexo, tot), order="F")
        dghx = dSG[a:a + n * nspred].reshape((n, nspred, tot), order="F")
        a += n * nspred
        dghu = dSG[a:a + n * nexo].reshape((n, nexo, tot), order="F")
        a += n * nexo
        dOm = np.zeros((n, n, tot))
        dCorr = np.zeros((nexo, nexo, tot))
        for jp in range(ns + nc):
            dOm[:, :, jp] = ghu @ dSigma[:, :, jp] @ ghu.T
        for jp, (i, k) in enumerate(self.indpcorr):
            dCorr[i, k, ns + jp] = dCorr[k, i, ns + jp] = 1.0
        for jp in range(nm):
            q = ns + nc + jp
            dOm[:, :, q] = dghu[:, :, q] @ Sigma @ ghu.T + ghu @ Sigma @ dghu[:, :, q].T
        # dynamic model: steady state and dynamic Jacobian, with respect to the model parameters only
        order_var = self.order_var
        pp = np.asarray(pp, float)
        dys, dJ = numerical_dys_dJ(m, self.indpmodel, pp, np.asarray(m.exo_steady(), float))
        d = {"indpmodel": self.indpmodel, "indpstderr": self.indpstderr, "indpcorr": self.indpcorr,
             "dYss": dys[np.ix_(order_var, self.indpmodel)], "dSigma_e": dSigma, "dCorrelation_matrix": dCorr,
             "dghx": dghx, "dghu": dghu, "dOm": dOm, "dg1": np.moveaxis(dJ, 0, 2), "ghx": ghx, "ghu": ghu,
             "order_var": order_var}
        if order > 1:
            for k in higher:
                size = np.asarray(base["dr"][k]).size
                d["d" + k] = dSG[a:a + size].reshape((n, tot) if k == "ghs2" else (n, size // n, tot), order="F")
                a += size
            xs = np.asarray(m.exo_steady(), float)
            g = [m.dynamic_sparse_derivs(k, np.tile(base["ys"], 3), xs, pp, base["ys"]) for k in range(1, order + 1)]
            d.update(dr=base["dr"], model_derivatives=(g, _finite_differences(m, self.indpmodel, pp, xs, 1e-5, order)[1]))
        return {"ys": base["ys"], "pp": base["pp"], "Sigma": Sigma, "derivs": d, "x0": x0}

    def _fd_for(self, sol):
        if self.opts["analytic_derivation_mode"] != -1:
            return None
        return lambda flag, nl, uac, gn: self.fd_objective(sol["x0"], flag, nl, uac, gn)

    def fd_objective(self, x0, flag, nlags, useautocorr, grid_nbr):
        """``identification.numerical_objective`` differentiated by ``fjaco`` (``analytic_derivation_mode = -1``): the
        Jacobian of vech(Var_y) and the autocovariances (``flag`` 1) or of the spectral density on the grid (``flag`` 2)."""
        def f(x):
            r = self._fd_point(x)
            Yss = r["ys"][self.order_var]
            if self.opts["order"] > 1:
                pr = pruned_higher_order(r["dr"], r["Sigma"], self.indvobs, nlags, useautocorr, self.nstatic, self.nspred, self.opts["order"],
                                         system=False if flag == 1 else "only", replicate_dynare_bugs=bool(getattr(self.model, "_replicate_dynare_bugs", False)))
            else:
                pr = pruned_first_order(r["ghx"], r["ghu"], r["Sigma"], Yss, self.indvobs, nlags, useautocorr, self.nstatic,
                                        self.nspred)
            if flag == 1:
                E = pr["Corr_yi"] if useautocorr else pr["Var_yi"]
                return np.concatenate([vech_dyn(pr["Var_y"])] + [vec(E[:, :, i]) for i in range(nlags)])
            freqs = np.arange(grid_nbr // 2 + 1) * (np.pi / (grid_nbr / 2))
            A, B, C, D = pr["A"], pr["B"], pr["C"], pr["D"]
            IA = np.eye(A.shape[0])
            T = D + C @ np.linalg.solve(np.stack([np.exp(1j * w) * IA - A for w in freqs]), B)      # one frequency per page
            g = (1 / (2 * np.pi)) * (T @ pr["Varinov"] @ T.conj().swapaxes(1, 2))
            return g.swapaxes(1, 2).reshape(-1)                                                      # column by column
        return self._fjaco(f, x0)

    # ---------------------------------------------------------------------------------------- analysis.m
    def analysis(self, theta, init=True):
        """``identification.analysis`` at one point: dicts ide_moments, ide_spectrum, ide_minimal, ide_hess,
        ide_reducedform, ide_dynamic and the error indicators."""
        o = self.opts
        tot, modn = self.totparam_nbr, self.modparam_nbr
        tol_deriv, tol_rank, tol_sv = o["tol_deriv"], o["tol_rank"], o["tol_sv"]
        nlags = o["ar"]
        sol = self.solve(theta)
        ghx, ghu = sol["derivs"]["ghx"], sol["derivs"]["ghu"]
        J = get_jacobians(self.model, ghx, ghu, sol["ys"], sol["pp"], sol["Sigma"], sol["derivs"], self.indvobs,
                          self.nstatic, self.nspred, self.nsc, o, fd=self._fd_for(sol))
        err = {"identification_strength": 0, "identification_reducedform": 0, "identification_moments": 0,
               "identification_minimal": 0, "identification_spectrum": 0}
        messages = [J["minimal_message"]] if J["minimal_message"] else []
        dMINIMAL = J["dMINIMAL"]
        if dMINIMAL is None:
            err["identification_minimal"] = 1
        MOMENTS, dMOMENTS = J["MOMENTS"], J["dMOMENTS"]
        dSPECTRUM = J["dSPECTRUM"]
        ind_dMOMENTS = ind_dSPECTRUM = ind_dMINIMAL = ind_dREDUCEDFORM = None
        if not init:
            # persistent indices of the first call (analysis.m): in a Monte Carlo loop the thresholds could give
            # vectors of different length
            ind_dMOMENTS, ind_dREDUCEDFORM, ind_dDYNAMIC = (self._pers.get(k) for k in
                                                            ("moments", "reducedform", "dynamic"))
            if not o["no_identification_moments"] and ind_dMOMENTS is None:
                raise ValueError("identification: no stored indices of the first analysis")
            beyond = [] if ind_dMOMENTS is None or o["no_identification_moments"] else ind_dMOMENTS[ind_dMOMENTS >= len(MOMENTS)]
            if len(beyond):
                # the first analysis raised ar until there were as many moments as parameters; the draws are computed with the
                # ar of the options, and the stored indices point beyond their moments
                if dynare_bug("ident-prior-mc-one-observable", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                    raise ValueError(f"MOMENTS({beyond[0] + 1}): out of bound {len(MOMENTS)} (dimensions are {len(MOMENTS)}x1)")
                nlags = self._pers["nlags"]
                Jl = get_jacobians(self.model, ghx, ghu, sol["ys"], sol["pp"], sol["Sigma"], sol["derivs"], self.indvobs, self.nstatic,
                                   self.nspred, self.nsc, dict(o, ar=nlags, no_identification_minimal=1, no_identification_spectrum=1),
                                   fd=self._fd_for(sol))
                MOMENTS, dMOMENTS = Jl["MOMENTS"], Jl["dMOMENTS"]
        if init:
            if not o["no_identification_moments"]:
                if np.any(np.isnan(MOMENTS)):
                    raise ValueError("There are NaN's in the theoretical moments.")
                ind_dMOMENTS = _rows_above(dMOMENTS, tol_deriv)
            if not o["no_identification_spectrum"]:
                ind_dSPECTRUM = _rows_above(dSPECTRUM, tol_deriv)
            if not o["no_identification_minimal"] and dMINIMAL is not None:
                ind_dMINIMAL = _rows_above(dMINIMAL, tol_deriv)
            if err["identification_moments"] and err["identification_minimal"] and err["identification_spectrum"]:
                raise ValueError("identification_analyis: Stationarity condition(s) failed")
            if not o["no_identification_moments"] and not err["identification_moments"]:
                opts_local = dict(o)
                while len(ind_dMOMENTS) < tot and nlags < 10:
                    messages.append("The number of moments with non-zero derivative is smaller than the number of parameters\n"
                                    f"Try increasing ar = {nlags + 1}")
                    nlags += 1
                    opts_local.update(no_identification_minimal=1, no_identification_spectrum=1, ar=nlags)
                    Jl = get_jacobians(self.model, ghx, ghu, sol["ys"], sol["pp"], sol["Sigma"], sol["derivs"], self.indvobs,
                                       self.nstatic, self.nspred, self.nsc, opts_local, fd=self._fd_for(sol))
                    MOMENTS, dMOMENTS = Jl["MOMENTS"], Jl["dMOMENTS"]
                    ind_dMOMENTS = _rows_above(dMOMENTS, tol_deriv)
                if len(ind_dMOMENTS) < tot:
                    messages.append("WARNING: Order condition for dMOMENTS failed: There are not enough moments and too many "
                                    "parameters.\n         Skip identification analysis based on moments.\n"
                                    "         Skip identification strength analysis.")
                    err["identification_moments"] = 1
                    err["identification_strength"] = 1
            if not o["no_identification_minimal"] and not err["identification_minimal"]:
                if len(ind_dMINIMAL) < dMINIMAL.shape[1]:
                    messages.append("WARNING: Order condition for dMINIMAL failed: There are too many parameters or too few "
                                    "observable variables.\n         Skip identification analysis based on minimal state "
                                    "space system.")
                    err["identification_minimal"] = 1
            if err["identification_moments"] and err["identification_minimal"] and err["identification_spectrum"]:
                raise ValueError("identification_analyis: Order condition(s) failed")
        dREDUCEDFORM, dDYNAMIC = J["dREDUCEDFORM"], J["dDYNAMIC"]
        if init:
            if not o["no_identification_reducedform"] and not err["identification_reducedform"]:
                ind_dREDUCEDFORM = _rows_above(dREDUCEDFORM, tol_deriv)
            ind_dDYNAMIC = _rows_above(dDYNAMIC, tol_deriv)
        DYNAMIC = J["DYNAMIC"][ind_dDYNAMIC]
        si_dDYNAMIC = dDYNAMIC[ind_dDYNAMIC, :]
        REDUCEDFORM, si_dREDUCEDFORM = J["REDUCEDFORM"], None
        if not o["no_identification_reducedform"] and not err["identification_reducedform"]:
            REDUCEDFORM = REDUCEDFORM[ind_dREDUCEDFORM]
            si_dREDUCEDFORM = dREDUCEDFORM[ind_dREDUCEDFORM, :]
        ide_hess, ide_dynamic, ide_moments, ide_reducedform = {}, {}, {}, {}
        ide_spectrum, ide_minimal = {}, {}
        if not o["no_identification_moments"] and not err["identification_moments"]:
            MOMENTS = MOMENTS[ind_dMOMENTS]
            si_dMOMENTS = dMOMENTS[ind_dMOMENTS, :]
            if not o["no_identification_strength"] and not err["identification_strength"] and init:
                st = self._strength(theta, sol, J, si_dMOMENTS, si_dREDUCEDFORM, si_dDYNAMIC, ind_dMOMENTS, ind_dREDUCEDFORM,
                                    ind_dDYNAMIC, nlags)
                ide_hess.update(st["ide_hess"])
                ind_dREDUCEDFORM, si_dREDUCEDFORM = st["ind_dREDUCEDFORM"], st["si_dREDUCEDFORM"]
                ind_dDYNAMIC, si_dDYNAMIC = st["ind_dDYNAMIC"], st["si_dDYNAMIC"]
                ide_dynamic["si_dDYNAMICnorm"] = st["si_dDYNAMICnorm"]
                ide_moments["si_dMOMENTSnorm"] = st["si_dMOMENTSnorm"]
                ide_reducedform["si_dREDUCEDFORMnorm"] = st["si_dREDUCEDFORMnorm"]
        if init:
            self._pers = {"moments": ind_dMOMENTS, "reducedform": ind_dREDUCEDFORM, "dynamic": ind_dDYNAMIC, "nlags": nlags}
        norm = o["normalize_jacobians"]
        norm_dDYNAMIC = _norm_rows(si_dDYNAMIC) if norm else 1
        ide_dynamic.update(ind_dDYNAMIC=ind_dDYNAMIC + 1, norm_dDYNAMIC=norm_dDYNAMIC, si_dDYNAMIC=si_dDYNAMIC,
                           dDYNAMIC=dDYNAMIC, DYNAMIC=DYNAMIC)
        if not o["no_identification_reducedform"] and not err["identification_reducedform"]:
            norm_dRF = _norm_rows(si_dREDUCEDFORM) if norm else 1
            ide_reducedform.update(ind_dREDUCEDFORM=ind_dREDUCEDFORM + 1, norm_dREDUCEDFORM=norm_dRF,
                                   si_dREDUCEDFORM=si_dREDUCEDFORM, dREDUCEDFORM=dREDUCEDFORM, REDUCEDFORM=REDUCEDFORM)
        if not o["no_identification_moments"] and not err["identification_moments"]:
            norm_dMOM = _norm_rows(si_dMOMENTS) if norm else 1
            ide_moments.update(ind_dMOMENTS=ind_dMOMENTS + 1, norm_dMOMENTS=norm_dMOM, si_dMOMENTS=si_dMOMENTS,
                               dMOMENTS=dMOMENTS, MOMENTS=MOMENTS)
            if o["advanced"]:
                # no normalisation: the OLS in bruteforce is very sensitive to norm_dMOMENTS
                ide_moments["pars"], ide_moments["cosndMOMENTS"] = bruteforce(dMOMENTS[ind_dMOMENTS, :],
                                                                              o["max_dim_cova_group"], tol_deriv)
                if self.tex_sink is not None:                      # bruteforce.m's TeX tables (options_.TeX)
                    self.tex_sink(self, ide_moments["pars"], ide_moments["cosndMOMENTS"])
            S, V = _svd_SV(dMOMENTS[ind_dMOMENTS, :], tot)
            ide_moments["S"], ide_moments["V"] = S, V
        if not o["no_identification_minimal"] and not err["identification_minimal"]:
            # the rows of this point; Dynare has them in a Monte Carlo draw only with normalize_jacobians (noted bug
            # ident-prior-mc-unnormalised)
            ind_dMINIMAL = _rows_above(dMINIMAL, tol_deriv)
            if norm:
                norm_dMIN = _norm_rows(dMINIMAL[ind_dMINIMAL, :])
            else:
                norm_dMIN = 1
            ide_minimal.update(ind_dMINIMAL=ind_dMINIMAL + 1, norm_dMINIMAL=norm_dMIN, dMINIMAL=dMINIMAL)
        if not o["no_identification_spectrum"] and not err["identification_spectrum"]:
            ind_dSPECTRUM = _rows_above(dSPECTRUM, tol_deriv)
            if norm:
                tilda = np.zeros(dSPECTRUM.shape)
                delta = np.sqrt(np.diag(dSPECTRUM[np.ix_(ind_dSPECTRUM, ind_dSPECTRUM)]))
                tilda[np.ix_(ind_dSPECTRUM, ind_dSPECTRUM)] = dSPECTRUM[np.ix_(ind_dSPECTRUM, ind_dSPECTRUM)] \
                    / np.outer(delta, delta)
                norm_dSPEC = _norm_rows(dSPECTRUM[ind_dSPECTRUM, :])
            else:
                tilda, norm_dSPEC = dSPECTRUM, 1
            ide_spectrum.update(ind_dSPECTRUM=ind_dSPECTRUM + 1, norm_dSPECTRUM=norm_dSPEC, tilda_dSPECTRUM=tilda,
                                dSPECTRUM=dSPECTRUM, dSPECTRUM_NO_MEAN=J["dSPECTRUM_NO_MEAN"])
        nd = lambda a: a / norm_dDYNAMIC if norm else a  # noqa: E731
        stack = None
        if J["SPECTRUM_STACK"] is not None and ide_spectrum:
            stack = self._spectrum_stack(J["SPECTRUM_STACK"], ide_spectrum, norm)
        if o["checks_via_subsets"]:
            self._checks_via_subsets(dDYNAMIC, ide_dynamic, ide_reducedform, ide_moments, ide_spectrum, ide_minimal, err, stack)
            ide_minimal["minimal_state_space"] = 0.0 if err["identification_minimal"] else 1.0
        else:
            ide_dynamic.update(checks(nd(dDYNAMIC[ind_dDYNAMIC, :]), 1, tol_rank, tol_sv, modn))
            if not o["no_identification_reducedform"] and not err["identification_reducedform"]:
                ide_reducedform.update(checks(dREDUCEDFORM[ind_dREDUCEDFORM, :] / ide_reducedform["norm_dREDUCEDFORM"], 1,
                                              tol_rank, tol_sv, tot))
            if not o["no_identification_moments"] and not err["identification_moments"]:
                ide_moments.update(checks(dMOMENTS[ind_dMOMENTS, :] / ide_moments["norm_dMOMENTS"], 1, tol_rank, tol_sv, tot))
            if not o["no_identification_minimal"]:
                if not err["identification_minimal"]:
                    ide_minimal.update(checks(dMINIMAL[ind_dMINIMAL, :] / ide_minimal["norm_dMINIMAL"], 2, tol_rank, tol_sv,
                                              tot))
                    ide_minimal["minimal_state_space"] = 1.0
                else:
                    ide_minimal["minimal_state_space"] = 0.0
            if not o["no_identification_spectrum"] and not err["identification_spectrum"]:
                ide_spectrum.update(checks(ide_spectrum["tilda_dSPECTRUM"], 3, tol_rank, tol_sv, tot, stack=stack))
        return {"ide_moments": ide_moments, "ide_spectrum": ide_spectrum, "ide_minimal": ide_minimal, "ide_hess": ide_hess,
                "ide_reducedform": ide_reducedform, "ide_dynamic": ide_dynamic, "error_indicator": err,
                "messages": messages, "ar": nlags}

    # ---------------------------------------------------------------------------------------- strength
    def _simulate_data(self, sol, periods):
        """``stoch_simul(M_, options_, oo_, varobs)`` with ``options_.periods = periods + 100``: the random draws and the
        observables of the last ``periods`` periods."""
        from .simulate import simulate
        if self.rng is None:
            raise NotImplementedError("identification: the identification strength measure draws random numbers; no "
                                      "random stream was given")
        m = self.model
        d = sol["derivs"]
        n_sim = periods + 100
        Sigma = sol["Sigma"]
        active = np.flatnonzero(np.diag(Sigma) != 0)
        shocks = np.zeros((n_sim, m.n_exo))
        if len(active):
            chol = np.linalg.cholesky(Sigma[np.ix_(active, active)]).T
            z = self.rng.randn((len(active), n_sim))
            shocks[:, active] = z.T @ chol
        from .perturbation import dr_ordering
        order_var, state_var, _ = dr_ordering(m.lead_lag_incidence)
        dr = {"ys": sol["ys"], "order_var": order_var, "state_var": state_var, "ghx": d["ghx"], "ghu": d["ghu"], "order": 1}
        y = simulate(dr, shocks, order=1, pruning=False, y0=sol["ys"])
        return y[100:, [m._ie[v] for v in self.varobs]]

    def _simulated_moment_uncertainty(self, sol, indx, periods, replic, nlags):
        """``identification.simulated_moment_uncertainty``: covariance matrix of the selected moments over ``replic``
        simulations of ``periods`` periods (``options_.drop`` = 100 dropped, the draws are Dynare's)."""
        from .simulate import simulate
        m = self.model
        d = sol["derivs"]
        Sigma = sol["Sigma"]
        active = np.flatnonzero(np.diag(Sigma) != 0)
        chol = np.linalg.cholesky(Sigma[np.ix_(active, active)]).T
        from .perturbation import dr_ordering
        order_var, state_var, _ = dr_ordering(m.lead_lag_incidence)
        dr = {"ys": sol["ys"], "order_var": order_var, "state_var": state_var, "ghx": d["ghx"], "ghu": d["ghu"], "order": 1}
        ivar = [m._ie[v] for v in self.varobs]
        mm = np.zeros((len(indx), replic))
        for j in range(replic):
            shocks = np.zeros((periods, m.n_exo))
            shocks[:, active] = self.rng.randn((len(active), periods)).T @ chol
            y = simulate(dr, shocks, order=1, pruning=False, y0=sol["ys"])[100:, ivar]
            N = y.shape[0]
            mean = y.mean(axis=0)
            y = y - mean
            var = y.T @ y / N
            s = np.sqrt(np.mean(y * y, axis=0))
            zero = np.abs(s) < 1e-10
            var[zero, :] = 0
            var[:, zero] = 0
            dum = [mean, vech_dyn(var)]
            sdv = np.sqrt(np.diag(var))
            for i in range(1, nlags + 1):
                a0, a1 = y[nlags:, :], y[nlags - i:N - i, :]
                ac = a0.T @ a1 / ((N - nlags) * np.outer(np.std(a0, axis=0, ddof=1), np.std(a1, axis=0, ddof=1)))
                ac[zero, :] = np.nan
                ac[:, zero] = np.nan
                dum.append(vec(ac * np.outer(sdv, sdv)))
            mm[:, j] = np.concatenate(dum)[indx]
        return np.cov(mm)

    def _try_asymptotic_hessian(self, theta, sol, J, data):
        """The ``try`` branch of analysis.m: ``dsge_likelihood`` with ``analytic_Hessian='asymptotic'`` on the simulated data.
        Returns the (negated) asymptotic Hessian or None where Dynare's code fails (the caller then simulates)."""
        from .perturbation import dr_ordering
        from .estimation import _ispd
        m = self.model
        o = self.opts
        if not self.prior_exist:
            return None                   # check_bounds_and_definiteness_estimation: empty bounds, an error in Octave
        est = self.est
        if not est.prior.is_bayesian:
            return None                   # prior_bounds.m: "unknown distribution shape (type 0)" for an ML estimation
        lb, ub = est.prior.bounds(float(self.option("prior_trunc", 1e-10)))
        theta = np.asarray(theta, float)
        if np.any(theta < lb) or np.any(theta > ub):
            return None
        lik_init = int(o["lik_init"])
        if lik_init == 3 or self.inherited.get("endogenous_prior"):
            return None                   # dsge_likelihood.m has no analytic derivatives for these: it fails
        Sigma = sol["Sigma"]
        if est._groups["cx"] and not _ispd(Sigma[np.ix_(est._Q_check, est._Q_check)]):
            return None
        d = sol["derivs"]
        n = m.n_endo
        iv = np.asarray(est._restrict_dr if hasattr(est, "_restrict_dr") else self._restrict_dr(), int)
        nst, nsp = self.nstatic, self.nspred
        Tfull = np.zeros((n, n))
        Tfull[:, nst:nst + nsp] = d["ghx"]
        T = Tfull[np.ix_(iv, iv)]
        R = d["ghu"][iv, :]
        Z = np.searchsorted(iv, self.indvobs)
        tot = self.totparam_nbr
        DTf = np.zeros((n, n, tot))
        DTf[:, nst:nst + nsp, :] = d["dghx"]
        DT = DTf[np.ix_(iv, iv)]
        DOm = d["dOm"][np.ix_(iv, iv)]
        DYss = np.hstack([np.zeros((len(iv), self.nsc)), d["dYss"][iv, :]])
        from . import reflapack as _rl
        QQt = R @ Sigma @ R.T

        def lyapunov(Tm, Rm, Q):
            if _rl.exact():               # dsge_likelihood.m: lyapunov_solver -> lyapunov_symm(T, R*Q*R'), Octave's arithmetic
                from .kalman import lyapunov_symm_octave
                return lyapunov_symm_octave(Tm, _rl.mtimes(_rl.mtimes(Rm, Q), Rm.T), float(o.get("qz_criterium", 1 + 1e-6)),
                                            float(o.get("lyapunov_complex_threshold", 1e-15)))
            return _lyap(Tm, Rm @ Q @ Rm.T, float(o.get("qz_criterium", 1 + 1e-6)), float(o.get("lyapunov_complex_threshold", 1e-15)))
        harvey = float(self.option("Harvey_scale_factor", 10))
        if lik_init == 2:
            Pstar = harvey * np.eye(len(iv))
            if harvey == 0:
                Pstar = T @ Pstar @ T.T + QQt
        elif lik_init == 4:
            from .kalman import kalman_steady_state, KalmanSteadyStateError
            try:
                Pstar = kalman_steady_state(T, QQt, Z)
            except KalmanSteadyStateError:
                lik_init, Pstar = 1, lyapunov(T, R, Sigma)
        elif lik_init == 5:
            from .kalman import unit_root_initial_covariance
            Pstar = unit_root_initial_covariance(T, R, Sigma, harvey, lyapunov)
            # as the likelihood does (estimation.py): DsgeSmoother.m's Harvey_scale_factor*eye(np) unless Dynare's is asked for
            corrected = unit_root_initial_covariance(T, R, Sigma, harvey, lyapunov, smoother=True)
            if not np.array_equal(Pstar, corrected) and not dynare_bug(
                    "lik-init-5-pstar-nunit", bool(getattr(m, "_replicate_dynare_bugs", False)), m):
                Pstar = corrected
            if Pstar.shape != T.shape:
                raise ValueError(f"lik_init=5: the initial covariance is {Pstar.shape[0]} x {Pstar.shape[1]} where the state vector "
                                 f"has {len(T)} elements (Dynare stops with a nonconformant-arguments error)")
        else:
            Pstar = lyapunov(T, R, Sigma)
        a0 = None
        if m.declared.initial_state is not None:          # set_Kalman_starting_values.m: filter_initial_state
            from .smoother import _initial_state
            from .perturbation import dr_ordering
            state_var = dr_ordering(m.lead_lag_incidence)[1]
            x = _initial_state(m, list(m.endo_names), state_var, sol["ys"], sol["pp"], bool(self.inherited.get("loglinear")))
            a0 = np.asarray(x, float)[self.order_var][iv]
        Yss_obs = sol["ys"][[m._ie[v] for v in self.varobs]]
        Y = data.T - Yss_obs[:, None]
        # compute_analytic_derivation_info: the derivative of the initial covariance is zero unless lik_init = 1 (None: computed)
        dPstar = None if lik_init == 1 else np.zeros(DT.shape)
        if lik_init == 5:
            from .kalman import unit_root_stable_states
            ix = unit_root_stable_states(T)[0]
            block = np.ix_(ix, ix)
            DPs = _initial_derivative(T[block], DT[block], DOm[block], Pstar[block], float(o.get('qz_criterium', 1 + 1e-6)),
                                      float(o.get('lyapunov_complex_threshold', 1e-15)))
            if np.any(DPs) and not dynare_bug("ident-lik-init5-initial-covariance-derivative",
                                              bool(getattr(m, "_replicate_dynare_bugs", False)), m):
                dPstar[block] = DPs
        kw = dict(qz=float(o.get('qz_criterium', 1 + 1e-6)), ct=float(o.get('lyapunov_complex_threshold', 1e-15)), a0=a0,
                  dPstar=dPstar, presample=int(self.option("presample", 0)),
                  kalman_tol=float(self.option("kalman_tol", 1e-10)), riccati_tol=float(self.option("riccati_tol", 1e-6)))
        univariate = int(self.option("kalman_algo", 0)) == 2
        try:
            if univariate:
                raise _SingularF()
            Hess = asymptotic_hessian(Y, T, R, Sigma, Z, DT, DYss, DOm, Pstar, **kw)
        except _SingularF:
            # kalman_filter.m returns an infinite likelihood: dsge_likelihood switches to the univariate filter
            if not univariate and not self.option("use_univariate_filters_if_singularity_is_detected", 1):
                raise NotImplementedError("identification: singular prediction error covariance with "
                                          "use_univariate_filters_if_singularity_is_detected=0 (not ported)") from None
            try:
                Hess = univariate_asymptotic_hessian(Y, T, R, Sigma, Z, DT, DYss, DOm, Pstar, **kw)
            except _NegativeVariance:
                return None
        return -Hess

    def _restrict_dr(self):
        return np.union1d(self.indvobs, self.nstatic + np.arange(self.nspred))

    def _strength(self, theta, sol, J, si_dMOMENTS, si_dREDUCEDFORM, si_dDYNAMIC, ind_dMOMENTS, ind_dREDUCEDFORM, ind_dDYNAMIC,
                  nlags):
        """The identification strength block of analysis.m (``ide_hess``, the normalised Jacobians)."""
        o = self.opts
        tot, sc, modn = self.totparam_nbr, self.nsc, self.modparam_nbr
        tol_rank, tol_deriv = o["tol_rank"], o["tol_deriv"]
        params = np.asarray(theta, float)
        if self.prior_exist:
            normaliz_prior_std = np.array(self.est.prior.p2, float)
        else:
            normaliz_prior_std = np.full(tot, np.nan)
        if o["order"] > 1:                # analysis.m: the asymptotic Hessian is for order 1 only; the moments' uncertainty is simulated at order 1
            AHess = None
        else:
            data = self._simulate_data(sol, o["periods"])
            AHess = self._try_asymptotic_hessian(theta, sol, J, data)
        ide_hess = {}
        if AHess is not None and not isinstance(tol_rank, str) and np.min(np.linalg.eigvalsh((AHess + AHess.T) / 2)) < -tol_rank:
            AHess = None                  # error('Analytic Hessian is not positive semi-definite!') -> catch
        uncert = np.full(tot, np.nan)
        if AHess is not None:
            flag_score = 1
            ide_hess["AHess"] = AHess
            deltaM = np.sqrt(np.diag(AHess))
            iflag = np.any(deltaM * deltaM == 0)
            tildaM = AHess / np.outer(deltaM, deltaM)
            use = AHess if (iflag or rank(AHess) > rank(tildaM)) else tildaM
            ch = checks(use, 0, tol_rank, o["tol_sv"], tot)
            ide_hess.update({k: ch[k] for k in ("cond", "rank", "ind0", "indno", "ino", "Mco", "Pco")})
            indok = np.flatnonzero(np.max(ch["indno"], axis=0) == 0)
            uncert[indok] = np.sqrt(np.diag(minv(AHess[np.ix_(indok, indok)])))
            ind1 = np.flatnonzero(ch["ind0"])
            sol_ = mldivide(AHess[np.ix_(ind1, ind1)], si_dMOMENTS[:, ind1].T)
            cmm = si_dMOMENTS[:, ind1] @ sol_
            temp1 = mldivide(AHess[np.ix_(ind1, ind1)], si_dREDUCEDFORM[:, ind1].T)
            diag_chh = np.sum(si_dREDUCEDFORM[:, ind1].T * temp1, axis=0)
            ind1_rf = ind1
            ind1 = ind1[ind1 >= sc]
            sd_ = si_dDYNAMIC[:, ind1 - sc]
            cdynamic = sd_ @ mldivide(AHess[np.ix_(ind1, ind1)], sd_.T)
        else:
            flag_score = 0
            replic = max(o["replic"], len(ind_dMOMENTS) * 3)
            cmm = self._simulated_moment_uncertainty(sol, ind_dMOMENTS, o["periods"], replic, nlags)
            sd = np.sqrt(np.diag(cmm))
            cc = cmm / np.outer(sd, sd)
            DD, VV = np.linalg.eigh((cc + cc.T) / 2)
            idd = np.flatnonzero(DD > tol_deriv)
            siTMP = si_dMOMENTS / sd[:, None]
            MIM = (siTMP.T @ VV[:, idd]) @ np.diag(1 / DD[idd]) @ (VV[:, idd].T @ siTMP)
            ide_hess["AHess"] = MIM
            deltaM = np.sqrt(np.diag(MIM))
            iflag = np.any(deltaM * deltaM == 0)
            tildaM = MIM / np.outer(deltaM, deltaM)
            use = MIM if (iflag or rank(MIM) > rank(tildaM)) else tildaM
            ch = checks(use, 0, tol_rank, o["tol_sv"], tot)
            ide_hess.update({k: ch[k] for k in ("cond", "rank", "ind0", "indno", "ino", "Mco", "Pco")})
            indok = np.flatnonzero(np.max(ch["indno"], axis=0) == 0)
            ind1 = np.flatnonzero(ch["ind0"])
            temp1 = mldivide(MIM[np.ix_(ind1, ind1)], si_dREDUCEDFORM[:, ind1].T)
            diag_chh = np.sum(si_dREDUCEDFORM[:, ind1].T * temp1, axis=0)
            ind1_rf = ind1
            ind1 = ind1[ind1 >= sc]
            sd_ = si_dDYNAMIC[:, ind1 - sc]
            cdynamic = sd_ @ mldivide(MIM[np.ix_(ind1, ind1)], sd_.T)
            if len(indok):
                uncert[indok] = np.sqrt(np.diag(minv(tildaM[np.ix_(indok, indok)]))) / deltaM[indok]
        strength = np.full(tot, np.nan)
        strength_prior = np.full(tot, np.nan)
        strength[indok] = 1.0 / (uncert[indok] / np.abs(params[indok]))
        strength_prior[indok] = 1.0 / (uncert[indok] / normaliz_prior_std[indok])
        sens_zero = np.flatnonzero(np.isinf(deltaM))
        deltaM_prior = deltaM * np.abs(normaliz_prior_std)
        deltaM = deltaM * np.abs(params)
        quant = si_dMOMENTS / np.sqrt(np.diag(cmm))[:, None]
        si_dMOMENTSnorm = np.abs(quant) * normaliz_prior_std if quant.shape[0] == 1 else vnorm(quant) * normaliz_prior_std
        # analysis.m: diag_chh = sum(si_dREDUCEDFORM(:,ind1)'.*temp1)', which for one parameter is a row vector and is summed
        # over its elements: one number, so only the first row of the reduced form Jacobian is kept
        if len(ind1_rf) == 1 and len(diag_chh) > 1 and dynare_bug(
                "ident-one-parameter-first-row", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
            diag_chh = np.array([diag_chh.sum()])
        iy = np.flatnonzero(diag_chh)
        ind_dREDUCEDFORM = ind_dREDUCEDFORM[iy]
        si_dREDUCEDFORM = si_dREDUCEDFORM[iy, :]
        if len(iy):
            quant = si_dREDUCEDFORM / np.sqrt(diag_chh[iy])[:, None]
            si_dREDUCEDFORMnorm = np.abs(quant) * normaliz_prior_std if quant.shape[0] == 1 else \
                vnorm(quant) * normaliz_prior_std
        else:
            si_dREDUCEDFORMnorm = np.zeros((0, 0))
        diag_cd = np.diag(cdynamic)
        iy = np.flatnonzero(diag_cd)
        ind_dDYNAMIC = ind_dDYNAMIC[iy]
        si_dDYNAMIC = si_dDYNAMIC[iy, :]
        if len(iy):
            quant = si_dDYNAMIC / np.sqrt(diag_cd[iy])[:, None]
            nps = normaliz_prior_std[sc:]
            si_dDYNAMICnorm = np.abs(quant) * nps if quant.shape[0] == 1 else vnorm(quant) * nps
        else:
            si_dDYNAMICnorm = np.zeros((0, 0))
        ide_hess.update(ide_strength_dMOMENTS=strength, ide_strength_dMOMENTS_prior=strength_prior, deltaM=deltaM,
                        deltaM_prior=deltaM_prior, sensitivity_zero_pos=(sens_zero + 1.0 if len(sens_zero) else np.zeros((0, 1))),
                        identified_parameter_indices=(indok + 1.0 if len(indok) else np.zeros((1, 0))), flag_score=flag_score)
        return {"ide_hess": ide_hess, "ind_dREDUCEDFORM": ind_dREDUCEDFORM, "si_dREDUCEDFORM": si_dREDUCEDFORM,
                "ind_dDYNAMIC": ind_dDYNAMIC, "si_dDYNAMIC": si_dDYNAMIC, "si_dDYNAMICnorm": si_dDYNAMICnorm,
                "si_dMOMENTSnorm": si_dMOMENTSnorm, "si_dREDUCEDFORMnorm": si_dREDUCEDFORMnorm}

    # ---------------------------------------------------------------------------------------- prior draws
    def _prior(self):
        """``dprior(bayestopt_, options_.prior_trunc, options_ident.prior_range)``: the prior, its truncation bounds and
        the prior used for sampling (uniform on the supports for ``prior_range``)."""
        import copy
        e = self.est
        lb, ub = e.prior.bounds(float(self.option("prior_trunc", 1e-10)))
        pr = e.prior
        if self.opts["prior_range"]:
            pr = copy.copy(pr)
            pr.shape = np.full(len(pr.shape), 5, int)
        return pr, lb, ub

    def prior_draw(self):
        """``Prior.draw()``: uniform and normal priors replay Octave's streams (``rand``/``randn``); the others cannot
        (Octave's ``gamrnd``/``betarnd`` use ``randg``, which Dynare does not seed) and come from a fixed numpy generator."""
        from .samplers import prior_draw
        if self.rng is None:
            raise NotImplementedError("identification: prior draws need a random stream")
        pr, lb, ub = self._prior()
        if self.opts["prior_range"]:            # dprior draws uniformly on (p3, p4) and repeats until inside: for ever if infinite
            bad = [n for n, a, b in zip(self.est.names, pr.p3, pr.p4) if not (np.isfinite(a) and np.isfinite(b))]
            if bad:
                raise ValueError(f"prior_range=1 draws uniformly between the third and fourth prior parameters (p3, p4), which are "
                                 f"not finite for {', '.join(bad)} (Dynare 7.2 never finishes): drop prior_range, or give finite p3 "
                                 "and p4 after the mean and standard deviation in estimated_params (gamma and inverse gamma: p3 is the "
                                 "lower shift, normally 0, and p4 only limits these draws; normal: p3 and p4 truncate the prior)")
        if not hasattr(self, "_gen"):
            self._gen = np.random.default_rng(0)
        if np.any(np.isin(pr.shape, (1, 2, 4, 6, 8))):
            self._not_replayed = True
        return prior_draw(pr, lb, ub, self.rng, self._gen)

    # ---------------------------------------------------------------------------------------- the statement
    def _say(self, *lines):
        if self.printer is not None:
            identification_display.say(*lines)

    def _display(self, sample_size, ides):
        if self.printer is not None:
            identification_display.display(sample_size, ides, self.printer, self.opts)

    @staticmethod
    def _ides(res):
        return {k: res[f"ide_{k}"] for k in ("reducedform", "moments", "spectrum", "minimal")}

    def run(self):
        """``identification.run`` for the statement: the point analysis (with up to 50 prior draws where the model does not
        solve there) and, for ``prior_mc > 1``, the Monte Carlo analysis over prior draws.  Returns None where the model does
        not solve; otherwise a dict with ``label``, ``point`` (the variables of ``<name>_identif.mat`` and of the file named
        by the label), ``extra`` (variables appended to ``<name>_identif.mat``), ``sto`` (the ``<name>_identif_<k>.mat``
        files, as a list of dicts), ``clear_sto`` (delete earlier ones) and ``messages``."""
        o = self.opts
        theta, label = self.point()
        messages = list(getattr(self, "messages_init", []))
        self._say(*messages)
        res = None
        self.tittxt = label
        self._say("", "======== Identification Analysis ========")
        if o["order"] > 1:
            self._say(f"Based on Pruned State Space System (order={o['order']})")
        self._say("")
        if self.totparam_nbr < 2:
            self._say("There is only one parameter to study for identitification. The advanced option is re-set to 0.")
        self._say("Testing " + {"ML_Starting_value": "ML Starting value", "calibration": "calibration",
                                "Current_params": "all current stderr and model parameter values"}.get(label,
                                                                                                      label.replace("_", " ")))
        try:
            if label == "prior_mode" and np.isnan(theta).any():
                stop = IdentificationStop(f"the prior has no mode for "
                                          f"{', '.join(n for n, x in zip(self.est.names, theta) if np.isnan(x))}")
                stop.info = [22, 0]                  # Dynare: "The steady state has NaNs or Inf."
                raise stop
            res = self.analysis(theta, init=True)
        except IdentificationStop as exc:
            # identification.run (line 492): 'The model does not solve for %s (info = %d: %s)' with get_error_message's text
            info = getattr(exc, "info", None)
            if info:
                from .dynare_errors import get_error_message
                messages.append(f"The model does not solve for {label} (info = {int(info[0])}: "
                                f"{get_error_message(info, None, list(self.model.param_names))})")
                if label == "prior_mode" and np.isnan(theta).any():
                    messages[-1] += f" ({exc}: a uniform prior has none)"
            else:
                messages.append(f"The model does not solve for {label}: {exc}")
            self._say("-----------", messages[-1], "-----------")
            if self.prior_exist and self.est.prior.is_bayesian:
                self._say("Try sampling up to 50 parameter sets from the prior.")
                self.tittxt = "Random_prior_params"
                for _ in range(50):
                    theta = self.prior_draw()
                    try:
                        res = self.analysis(theta, init=True)
                        break
                    except IdentificationStop:
                        continue
                if res is not None:
                    label = "Random_prior_params"
                    self._say("Found a random draw from the priors that solves the model:")
                    if self.printer is not None and not self.noprint:
                        identification_display.say(_dyntable("Feasible draw", ["Name", "Value"], self.printer,
                                                             np.asarray(theta, float).reshape(-1, 1),
                                                             max(map(len, self.printer)) + 2, 10, 6))
                    _ml._emit("Identification now continues for this draw." if self.printer is not None else "")
        if res is None:
            self._say("", "-----------", "Identification stopped:",
                      *(["The model did not solve for any of 50 attempts of random samples from the prior"]
                        if self.prior_exist and self.est.prior.is_bayesian else []), "-----------")
            return None
        for msg in res["messages"]:
            self._say(msg)
        messages += res["messages"]
        res["ide_hess"]["params"] = np.asarray(theta, float)
        store = {k: v for k, v in self.opts.items()}
        # run.m: with estimated_params the TeX names are filled in with options_.TeX only (tex_sink is set then)
        texs = self.tex_names() if not self.prior_exist or self.tex_sink is not None \
            else [np.zeros((0, 0))] * len(self.names)
        store["name_tex"] = np.empty((len(texs), 1), dtype=object)
        store["name_tex"][:, 0] = texs
        point = {"ide_moments_point": res["ide_moments"], "ide_spectrum_point": res["ide_spectrum"],
                 "ide_minimal_point": res["ide_minimal"], "ide_hess_point": res["ide_hess"],
                 "ide_reducedform_point": res["ide_reducedform"], "ide_dynamic_point": res["ide_dynamic"],
                 "store_options_ident": store}
        out = {"label": label, "point": point, "extra": {}, "sto": [], "clear_sto": False, "messages": messages}
        self._display(1, self._ides(res))
        if o["prior_mc"] > 1:
            self._say("", "Monte Carlo Testing")
            self._monte_carlo(out, res)
        self._say("", "==== Identification analysis completed ====", "")
        return out

    def run_point(self):
        """Compatibility: ``(label, variables, messages)`` of :meth:`run` for a single point."""
        out = self.run()
        if out is None:
            return None
        return out["label"], out["point"], out["messages"]

    def _monte_carlo(self, out, point_res):
        o = self.opts
        S = o["prior_mc"]
        tot, modn = self.totparam_nbr, self.modparam_nbr
        if o["checks_via_subsets"]:
            raise NotImplementedError("identification: prior_mc > 1 with checks_via_subsets=1 (Dynare's own Monte Carlo "
                                      "loop stops there, as checks_via_subsets does not return cond, ind0, ...)")
        if o["no_identification_reducedform"]:
            raise NotImplementedError("identification: prior_mc > 1 with no_identification_reducedform (Dynare's "
                                      "Monte Carlo loop needs the reduced form criterion)")
        opts_ident = dict(o)
        opts_mc = dict(o, advanced=0)
        no_rf, no_mom = opts_mc["no_identification_reducedform"], opts_mc["no_identification_moments"]
        no_spec, no_min = opts_mc["no_identification_spectrum"], opts_mc["no_identification_minimal"]
        # Dynare sets options_ident.checks_via_subsets = 0 after copying options_MC: the later reruns use it, the draws not
        opts_rerun = dict(opts_ident, checks_via_subsets=0)
        iteration = run_index = 0
        pdraws = np.zeros((S, tot))
        sto = {}
        shown = {"spectrum": []}                                   # per draw: what display.m reads
        files = []
        max_runs = None
        n_attempts = 0
        max_attempts = max(1000, 200 * S)
        self.opts = opts_mc
        try:
            while iteration < S:
                n_attempts += 1
                if n_attempts > max_attempts:
                    raise ValueError("identification: no admissible parameter draw (the model does not solve) in "
                                     f"{max_attempts} attempts")
                theta = self.prior_draw() if self.sample is None else self.sample[iteration]
                try:
                    res = self.analysis(theta, init=False)
                except IdentificationStop as exc:
                    if self.sample is not None:                  # Dynare 7.2 tries the same row again, for ever
                        raise ValueError(f"identification: draw {iteration + 1} of the external sample does not solve ({exc})") from None
                    continue
                ide_dyn, ide_rf, ide_mom = res["ide_dynamic"], res["ide_reducedform"], res["ide_moments"]
                ide_spec, ide_min, err = res["ide_spectrum"], res["ide_minimal"], res["error_indicator"]
                if iteration == 0:
                    out["clear_sto"] = True
                    rows_rf = ide_rf["si_dREDUCEDFORM"].shape[0]
                    max_runs = min(S, int(np.ceil(self.max_bytes / (rows_rf * tot) / 8)))
                    sto["si_dDYNAMIC"] = np.zeros((ide_dyn["si_dDYNAMIC"].shape[0], modn, max_runs))
                    sto["DYNAMIC"] = np.zeros((len(ide_dyn["DYNAMIC"]), S))
                    sto["IDE_DYNAMIC"] = self._ide_store(ide_dyn, S, modn, ind="ind_dDYNAMIC")
                    sto["si_dREDUCEDFORM"] = np.zeros((rows_rf, tot, max_runs))
                    sto["REDUCEDFORM"] = np.zeros((len(ide_rf["REDUCEDFORM"]), S))
                    sto["IDE_REDUCEDFORM"] = self._ide_store(ide_rf, S, tot, ind="ind_dREDUCEDFORM")
                    if not no_mom:
                        if not ide_mom:
                            raise NotImplementedError("identification: no moment criterion at the first draw")
                        sto["si_dMOMENTS"] = np.zeros((ide_mom["si_dMOMENTS"].shape[0], tot, max_runs))
                        sto["MOMENTS"] = np.zeros((len(ide_mom["MOMENTS"]), S))
                        sto["IDE_MOMENTS"] = self._ide_store(ide_mom, S, tot, ind="ind_dMOMENTS")
                        k8 = min(8, tot)
                        sto["IDE_MOMENTS"]["S"] = np.zeros((S, k8))
                        sto["IDE_MOMENTS"]["V"] = np.zeros((S, tot, k8))
                    if not no_spec:
                        if err["identification_spectrum"] or not ide_spec:
                            raise NotImplementedError("identification: no spectrum criterion at the first draw")
                        sto["dSPECTRUM"] = np.zeros((ide_spec["dSPECTRUM"].shape[0], ide_spec["dSPECTRUM"].shape[1],
                                                     max_runs))
                    if not no_min:
                        if err["identification_minimal"] or not ide_min or not ide_min.get("minimal_state_space"):
                            sto["dMINIMAL"] = None    # Dynare: STO_dMINIMAL = {} (saved as an empty cell)
                        else:
                            sto["dMINIMAL"] = np.zeros((ide_min["dMINIMAL"].shape[0], ide_min["dMINIMAL"].shape[1],
                                                        max_runs))
                iteration += 1
                run_index += 1
                shown["spectrum"].append({k: ide_spec[k] for k in ("ino", "ind0", "jweak", "jweak_pair") if k in ide_spec})
                pdraws[iteration - 1, :] = theta
                it = iteration - 1
                sto["DYNAMIC"][:, it] = ide_dyn["DYNAMIC"]
                sto["si_dDYNAMIC"][:, :, run_index - 1] = ide_dyn["si_dDYNAMIC"]
                self._ide_put(sto["IDE_DYNAMIC"], it, ide_dyn)
                sto["REDUCEDFORM"][:, it] = ide_rf["REDUCEDFORM"]
                sto["si_dREDUCEDFORM"][:, :, run_index - 1] = ide_rf["si_dREDUCEDFORM"]
                self._ide_put(sto["IDE_REDUCEDFORM"], it, ide_rf)
                if not no_mom:
                    sto["MOMENTS"][:, it] = ide_mom["MOMENTS"]
                    sto["si_dMOMENTS"][:, :, run_index - 1] = ide_mom["si_dMOMENTS"]
                    self._ide_put(sto["IDE_MOMENTS"], it, ide_mom)
                    sto["IDE_MOMENTS"]["S"][it, :] = np.ravel(ide_mom["S"])
                    sto["IDE_MOMENTS"]["V"][it, :, :] = ide_mom["V"]
                if not no_spec:
                    sto["dSPECTRUM"][:, :, run_index - 1] = ide_spec["dSPECTRUM"]
                if not no_min and not err["identification_minimal"]:
                    if sto["dMINIMAL"] is None:
                        raise NotImplementedError("identification: the minimal system is available at a later draw only "
                                                  "(Dynare's Monte Carlo loop fails there)")
                    sto["dMINIMAL"][:, :, run_index - 1] = ide_min["dMINIMAL"]
                if run_index == max_runs or iteration == S:
                    n = run_index
                    f = {"STO_si_dDYNAMIC": sto["si_dDYNAMIC"][:, :, :n].copy(),
                         "STO_si_dREDUCEDFORM": sto["si_dREDUCEDFORM"][:, :, :n].copy()}
                    if not no_mom:
                        f["STO_si_dMOMENTS"] = sto["si_dMOMENTS"][:, :, :n].copy()
                    if not no_spec:
                        f["STO_dSPECTRUM"] = sto["dSPECTRUM"][:, :, :n].copy()
                    if not no_min:
                        f["STO_dMINIMAL"] = (sto["dMINIMAL"][:, :, :n].copy() if sto["dMINIMAL"] is not None
                                             else np.empty((0, 0), dtype=object))
                    files.append(f)
                    for k in ("si_dDYNAMIC", "si_dREDUCEDFORM", "si_dMOMENTS", "dSPECTRUM", "dMINIMAL"):
                        if sto.get(k) is not None:
                            sto[k][:] = 0
                    run_index = 0
        finally:
            self.opts = opts_ident
        out["sto"] = files
        # --- normalisation by the standard deviation over the sample
        def std0(a, axis):
            return np.std(a, axis=axis, ddof=1) if a.shape[axis] > 1 else np.zeros(a.shape[1 - axis])
        norm_dyn = std0(sto["DYNAMIC"], 1)
        norm_rf = std0(sto["REDUCEDFORM"], 1)
        norm_mom = std0(sto["MOMENTS"], 1) if not no_mom else None
        normaliz1 = std0(pdraws, 0)
        nsc = self.nsc
        iter_ = 0
        res_dyn = res_rf = res_mom = None
        replicate = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        with np.errstate(all="ignore"):
            for f in files:
                runs = [f["STO_si_dDYNAMIC"].shape[2], f["STO_si_dREDUCEDFORM"].shape[2]]
                if not no_mom:
                    runs.append(f["STO_si_dMOMENTS"].shape[2])
                if not no_spec:
                    runs.append(f["STO_dSPECTRUM"].shape[2])
                if not no_min and f["STO_dMINIMAL"].ndim == 3:
                    runs.append(f["STO_dMINIMAL"].shape[2])
                nr = max(runs)
                # Dynare re-creates these NaN arrays for every file; assignments beyond the rows grow them with zeros
                res_dyn = np.full((nr, modn), np.nan)
                res_rf = np.full((nr, tot), np.nan)
                res_mom = np.full((nr, tot), np.nan) if not no_mom else None
                for irun in range(nr):
                    iter_ += 1
                    res_dyn = _grow(res_dyn, iter_)
                    res_rf = _grow(res_rf, iter_)
                    A = f["STO_si_dDYNAMIC"][:, :, irun] if irun < runs[0] else None
                    if A is not None:
                        res_dyn[iter_ - 1, :] = prior_mc_norm(A / norm_dyn[:, None], replicate, self.model) * normaliz1[nsc:]
                    if irun < runs[1]:
                        res_rf[iter_ - 1, :] = prior_mc_norm(f["STO_si_dREDUCEDFORM"][:, :, irun] / norm_rf[:, None], replicate, self.model) * normaliz1
                    if not no_mom:
                        res_mom = _grow(res_mom, iter_)
                        if irun < f["STO_si_dMOMENTS"].shape[2]:
                            res_mom[iter_ - 1, :] = prior_mc_norm(f["STO_si_dMOMENTS"][:, :, irun] / norm_mom[:, None], replicate, self.model) * normaliz1
        sto["IDE_DYNAMIC"]["si_dDYNAMICnorm"] = res_dyn
        extra = {"pdraws": pdraws, "IDE_DYNAMIC": sto["IDE_DYNAMIC"], "STO_DYNAMIC": sto["DYNAMIC"]}
        sto["IDE_REDUCEDFORM"]["si_dREDUCEDFORMnorm"] = res_rf
        extra.update(IDE_REDUCEDFORM=sto["IDE_REDUCEDFORM"], STO_REDUCEDFORM=sto["REDUCEDFORM"])
        if not no_mom:
            sto["IDE_MOMENTS"]["si_dMOMENTSnorm"] = res_mom
            extra.update(IDE_MOMENTS=sto["IDE_MOMENTS"], STO_MOMENTS=sto["MOMENTS"])
        out["extra"].update(extra)
        ides = {"reducedform": sto["IDE_REDUCEDFORM"], "moments": sto.get("IDE_MOMENTS")}
        # IDE_MINIMAL of the sample has no dMINIMAL field, so display.m says nothing about the minimal system
        full = [d for d in shown["spectrum"] if "ino" in d]
        if full:
            ides["spectrum"] = {k: np.vstack([np.ravel(d[k]) for d in full]) for k in ("ino", "ind0", "jweak", "jweak_pair")}
        self._say("", "Testing MC sample")
        advanced, self.opts = self.opts["advanced"], dict(self.opts)
        self.opts["advanced"] = 0
        self._display(S, ides)
        self.opts["advanced"] = advanced
        if getattr(self, "_not_replayed", False):
            out["messages"].append("prior draws of gamma, beta, inverse gamma and Weibull priors come from numpy's generator: "
                                   "Octave's gamrnd/betarnd use randg, which Dynare does not seed, so they cannot be replayed")
        # --- advanced: the draws with the highest and the lowest condition number, or the rank deficient ones
        if o["advanced"]:
            ino = np.ravel(sto["IDE_MOMENTS"]["ino"]) if not no_mom else np.zeros(S)
            jcrit = np.flatnonzero(ino)
            if len(jcrit) < S:
                if len(jcrit) == 0:
                    cond = np.ravel(sto["IDE_MOMENTS"]["cond"])
                    jmax, jmin = int(np.argmax(cond)), int(np.argmin(cond))
                    self.opts = opts_rerun
                    try:
                        for tag, j in (("max", jmax), ("min", jmin)):
                            self.tittxt = f"Draw with {'HIGHEST' if tag == 'max' else 'SMALLEST'} condition number"
                            self._say("", f"Testing {self.tittxt}.") if tag == "max" else self._say(f"Testing {self.tittxt}.")
                            r = self.analysis(pdraws[j, :], init=True)
                            self._display(1, self._ides(r))
                            out["extra"].update({f"ide_hess_{tag}": r["ide_hess"], f"ide_moments_{tag}": r["ide_moments"],
                                                 f"ide_spectrum_{tag}": r["ide_spectrum"],
                                                 f"ide_minimal_{tag}": r["ide_minimal"],
                                                 f"ide_reducedform_{tag}": r["ide_reducedform"],
                                                 f"ide_dynamic_{tag}": r["ide_dynamic"], f"j{tag}": float(j + 1)})
                    finally:
                        self.opts = opts_ident
                else:
                    raise NotImplementedError("identification: advanced=1 with rank deficient draws in the Monte Carlo "
                                              "sample (struct arrays of the analyses) is not ported")

    @staticmethod
    def _ide_store(ide, S, ncol, ind):
        d = {ind: ide[ind], "ino": np.zeros((S, ncol if ind == "ind_dDYNAMIC" else 1)), "ind0": np.zeros((S, ncol)), "jweak": np.zeros((S, ncol)),
             "jweak_pair": np.zeros((S, ncol * (ncol + 1) // 2)), "cond": np.zeros((S, 1)), "Mco": np.zeros((S, ncol))}
        return d

    @staticmethod
    def _ide_put(store, it, ide):
        store["cond"][it, 0] = ide["cond"]
        store["ino"][it, 0] = ide["ino"]
        store["ind0"][it, :] = np.ravel(ide["ind0"])
        store["jweak"][it, :] = np.ravel(ide["jweak"])
        store["jweak_pair"][it, :] = np.ravel(ide["jweak_pair"])
        store["Mco"][it, :] = np.ravel(ide["Mco"])

    def _spectrum_stack(self, stacked, ide_spectrum, norm):
        """The matrix from which the rank of the spectrum criterion is taken, ``(K, tolerance)``, where that rank differs from
        Dynare's (bug ident-spectrum-rank-rounding); None where Dynare's test stands."""
        K, rows = stacked
        tilda, tol_rank = ide_spectrum["tilda_dSPECTRUM"], self.opts["tol_rank"]
        if norm:                                                  # columns of unit length, as tilda_dSPECTRUM has
            ind = ide_spectrum["ind_dSPECTRUM"] - 1
            scale = np.zeros(K.shape[1])
            scale[ind] = 1 / np.sqrt(np.diag(ide_spectrum["dSPECTRUM"])[ind])
            K = K * scale
        if tol_rank is None or isinstance(tol_rank, str):
            old = rank(tilda, max(tilda.shape) * np.spacing(np.linalg.norm(tilda, 2)))
            tol = max(rows, K.shape[1]) * np.spacing(np.linalg.norm(K, 2))
        else:
            old, tol = rank(tilda, tol_rank), tol_rank
        replicate = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        if rank(K, tol) == old or dynare_bug("ident-spectrum-rank-rounding", replicate, self.model):
            return None
        return K, tol

    def _checks_via_subsets(self, dDYNAMIC, ide_dynamic, ide_reducedform, ide_moments, ide_spectrum, ide_minimal, err, stack=None):
        """``identification.checks_via_subsets``: ranks of the Jacobians and, by brute force, the parameter subsets (up to
        ``max_dim_subsets_groups`` elements) whose columns are collinear (``problpars``)."""
        o = self.opts
        tot, modn = self.totparam_nbr, self.modparam_nbr
        tol_rank = o["tol_rank"]
        maxdim = o["max_dim_subsets_groups"]
        rk = (lambda X: rank(X)) if isinstance(tol_rank, str) else (lambda X: rank(X, tol_rank))   # noqa: E731
        # spectrum: Dynare compares abs(dSPECTRUM(j,j)) with tol_rank without the 'robust' test (a char vector then)
        small = (lambda x: bool(np.all(x < np.array([ord(c) for c in tol_rank])))) if isinstance(tol_rank, str) \
            else (lambda x: x < tol_rank)    # noqa: E731
        use = {"dynamic": True, "reducedform": not o["no_identification_reducedform"] and not err["identification_reducedform"],
               "moments": not o["no_identification_moments"] and not err["identification_moments"],
               "spectrum": not o["no_identification_spectrum"] and not err["identification_spectrum"],
               "minimal": not o["no_identification_minimal"] and not err["identification_minimal"]}
        mats, need, fixed = {}, {}, 0
        ind = ide_dynamic["ind_dDYNAMIC"].astype(int) - 1
        D = dDYNAMIC.copy()
        D[ind, :] = D[ind, :] / ide_dynamic["norm_dDYNAMIC"]
        if tot > modn:
            D = np.hstack([np.zeros((D.shape[0], tot - modn)), D])
        mats["dynamic"], need["dynamic"] = D, tot
        if use["reducedform"]:
            D = ide_reducedform["dREDUCEDFORM"].copy()
            ind = ide_reducedform["ind_dREDUCEDFORM"].astype(int) - 1
            D[ind, :] = D[ind, :] / ide_reducedform["norm_dREDUCEDFORM"]
            mats["reducedform"], need["reducedform"] = D, tot
        if use["moments"]:
            D = ide_moments["dMOMENTS"].copy()
            ind = ide_moments["ind_dMOMENTS"].astype(int) - 1
            D[ind, :] = D[ind, :] / ide_moments["norm_dMOMENTS"]
            mats["moments"], need["moments"] = D, tot
        if use["spectrum"]:
            mats["spectrum"], need["spectrum"] = ide_spectrum["tilda_dSPECTRUM"], tot
        if use["minimal"]:
            D = ide_minimal["dMINIMAL"].copy()
            ind = ide_minimal["ind_dMINIMAL"].astype(int) - 1
            D[ind, :] = D[ind, :] / ide_minimal["norm_dMINIMAL"]
            mats["minimal"] = D
            fixed = D.shape[1] - tot
            need["minimal"] = tot + fixed
        ides = {"dynamic": ide_dynamic, "reducedform": ide_reducedform, "moments": ide_moments, "spectrum": ide_spectrum,
                "minimal": ide_minimal}
        probl = {k: [None] * maxdim for k in mats}
        for k in probl:
            probl[k][0] = []
        active, indparam, ranks = {}, {}, {}
        for k, D in mats.items():
            ranks[k] = rk(D) if k != "spectrum" or stack is None else rank(*stack)
            ides[k]["rank"] = float(ranks[k])
            active[k] = ranks[k] != need[k]
            indparam[k] = list(range(1, tot + 1)) if active[k] else []
        for j in range(tot):
            for k, D in mats.items():
                if not active[k]:
                    continue
                if k == "spectrum":
                    if small(abs(D[j, j])):
                        probl[k][0].append(j + 1)
                elif k == "minimal":
                    par, rest = D[:, :tot], D[:, tot:]
                    if rk(np.hstack([par[:, [j]], rest])) == fixed:
                        probl[k][0].append(j + 1)
                else:
                    if rk(D[:, [j]]) == 0:
                        probl[k][0].append(j + 1)
        for k in mats:
            if not active[k]:
                continue
            if len(probl[k][0]) == need[k] - ranks[k]:
                active[k] = False
            else:
                indparam[k] = [x for x in indparam[k] if x not in set(probl[k][0])]
        indtot = sorted(set().union(*[set(v) for v in indparam.values()]))
        for j in range(2, min(len(indtot), maxdim) + 1):
            if not any(active.values()):
                indexj = []
            else:
                indexj = [list(c) for c in itertools.combinations(indtot, j)]
            for k, D in mats.items():
                if not active[k]:
                    continue
                idx = _remove_problematic(indexj, probl[k])
                rj = np.zeros(len(idx))
                for r, row in enumerate(idx):
                    cols = [c - 1 for c in row]
                    if k == "spectrum":
                        rj[r] = rk(D[np.ix_(cols, cols)]) if stack is None else rank(stack[0][:, cols], stack[1])
                    elif k == "minimal":
                        rj[r] = rk(np.hstack([D[:, :tot][:, cols], D[:, tot:]]))
                    else:
                        rj[r] = rk(D[:, cols])
                thr = j + (fixed if k == "minimal" else 0)
                probl[k][j - 1] = [row for row, rv in zip(idx, rj) if rv < thr]
        probl["dynamic"][0] = [x for x in probl["dynamic"][0] if x > tot - modn]
        for k in ides:
            if k not in mats:
                # a criterion that is switched off keeps empty cells (Dynare initialises problpars for all of them)
                empty = np.empty((1, maxdim), dtype=object)
                for i in range(maxdim):
                    empty[0, i] = np.zeros((0, 0))
                ides[k]["problpars"] = empty
                continue
            cell = np.empty((1, maxdim), dtype=object)
            for i in range(maxdim):
                v = probl[k][i]
                if i == 0:
                    cell[0, i] = np.array(v, float).reshape(-1, 1) if len(v) else np.zeros((0, 0))
                elif v is None:
                    cell[0, i] = np.zeros((0, 0))
                else:
                    cell[0, i] = np.array(v, float).reshape(-1, i + 1) if len(v) else np.zeros((0, i + 1))
            ides[k]["problpars"] = cell


from .estimation import Estimation as _Estimation  # noqa: E402


class _IdentEstimation(_Estimation):
    """The parameter bookkeeping of :class:`pydyn.estimation.Estimation` (estimated_params, priors, calibration) without
    data: ``identification`` needs no datafile."""
    checks_skewness = False           # Identification._check_skewed_shocks

    def _setup_data(self, data):
        self.data = None
        self.rawdata = None
        self.nobs = 0
        self.missing = False
        self._data_index, self._no_more_missing = None, 0
