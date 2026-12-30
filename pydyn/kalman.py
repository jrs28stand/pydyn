# This file is part of pydyn.
#
# It follows, and in places is a Python port of, matlab/kalman/likelihood/*.m (standard, missing-observation, univariate and diffuse Kalman filters) and matlab/kalman/DsgeSmoother.m from Dynare 7.2
# (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Kalman filters for the likelihood of a linear Gaussian state space, after Dynare 7.2.

State space (deviations from steady state)::

    a_{t+1} = T a_t + R eps_{t+1},   eps ~ N(0, Q)
    y_t     = a_t[z] + eta_t,        eta ~ N(0, H)

``z`` is an index vector (the observed variables are elements of the state vector). All filters
return *minus* the log likelihood, like Dynare, and ``inf`` when the forecast-error covariance is
singular. Ported from ``kalman_filter.m``, ``kalman_filter_ss.m``,
``missing_observations_kalman_filter.m``, ``kalman_filter_d.m``,
``missing_observations_kalman_filter_d.m``, ``lyapunov_symm.m`` and ``compute_Pinf_Pstar.m``.
"""
from __future__ import annotations

import math
import warnings
from collections import OrderedDict

import numpy as np
from scipy import linalg
from . import _ckernel
from . import octave_la as _ola
from . import reflapack as _rl

LOG2PI = math.log(2 * math.pi)


def _signed_log_det(F, kalman_tol, rescale, iF):
    """(log |det F|, iF, det F < 0) for a forecast-error covariance whose determinant is negative (``_forecast_error_inverse``
    gave a NaN log): the determinant is recomputed by the same routine and its absolute value logged."""
    n = F.shape[0]
    if n == 1:
        f = float(F[0, 0])
        return (_clog(abs(f)), iF, f < 0)
    d = np.diag(F)
    if rescale or not (n <= _ola.KMAX and np.isfinite(F).all()):
        sig = np.sqrt(d)
        Fs = F / np.outer(sig, sig)
        _, det, _ = _ola.inv_det_rcond(Fs, True, False)
        return (_log_det_scaled(abs(det), sig), iF, bool(det < 0))
    rc, det, _ = _ola.inv_det_rcond(F, True, True)
    if not rc >= kalman_tol:                       # the rescaled branch was taken
        sig = np.sqrt(d)
        Fs = F / np.outer(sig, sig)
        _, det, _ = _ola.inv_det_rcond(Fs, True, False)
        return (_log_det_scaled(abs(det), sig), iF, bool(det < 0))
    return (_clog(abs(det)), iF, bool(det < 0))


def _complex_lik(LIK, lik, neg, start):
    """kalman_filter.m sums ``log(det(F))``: for a negative determinant Octave's log is complex (log |det F| + i*pi), so
    the likelihood is complex and dsge_likelihood.m rejects it with info 46 (NaN would be info 45).  The likelihood is then
    returned as a complex number (real part with log |det F|, imaginary part pi/2 per such period after the presample);
    ``lik`` keeps the real parts with NaN where the log is complex."""
    k = int(np.count_nonzero(neg[start:]))
    if not neg.any():
        return LIK
    lik[neg] = np.nan
    if k == 0:
        return LIK
    return complex(LIK, 0.5 * math.pi * k)


def _clog(x):
    """``log`` of a real scalar as Octave takes it (the C library's; numpy's vectorised log differs in the last bit for some
    arguments).  Non-positive arguments keep numpy's result (NaN / -Inf), which the callers reject."""
    x = float(x)
    return math.log(x) if x > 0 else float(np.log(x))


def _seqsum(x):
    """Octave's ``sum`` of a vector: left to right (numpy's pairwise summation rounds differently, by a few ulp of the total)."""
    x = np.asarray(x, float).ravel()
    return float(np.cumsum(x)[-1]) if x.size else 0.0


def _norm1(A):
    return np.abs(A).sum(axis=0).max()


def _inv_rcond(F):
    """Inverse and reciprocal condition number in the 1-norm (the quantity MATLAB's ``rcond``
    estimates). Returns (None, 0.0) for a singular or non-finite matrix."""
    if not np.isfinite(F).all():
        return None, 0.0
    if F.shape[0] == 1:
        if F[0, 0] == 0:
            return None, 0.0
        return 1.0 / F, 1.0
    try:
        iF = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        return None, 0.0
    if not np.isfinite(iF).all():
        return None, 0.0
    return iF, 1.0 / (_norm1(F) * _norm1(iF))


def _rcond(F):
    return _inv_rcond(F)[1]


_SCHUR_CACHE = OrderedDict()           # exact reuse: the same matrix (bit for bit) gives the same decomposition


_GEES_LWORK: dict = {}


def _schur_sorted(a, threshold):
    """``scipy.linalg.schur(a, output="real", sort=lambda re, im: hypot(re, im) > threshold)`` without scipy's wrapper work: the same
    ``dgees`` call with the same workspace size (scipy asks LAPACK for it on every call; it depends on n only, so it is asked once
    per n), hence the same bits.  Anything unusual (non-finite entries, n < 2, a failure) goes through scipy."""
    n = a.shape[0]
    if n >= 2 and a.ndim == 2:
        res = _ckernel.schur_sorted(a, threshold)            # the same dgees from C (_ckernels/perturbation.c)
        if res is not None:
            return res
    if n >= 2 and a.ndim == 2 and a.shape[1] == n and a.dtype == np.float64 and np.isfinite(a).all():
        lwork = _GEES_LWORK.get(n)
        if lwork is None:
            lwork = _GEES_LWORK[n] = linalg.lapack.dgees(lambda x, y=None: None, a, lwork=-1)[-2][0].real.astype(np.int_)
        res = linalg.lapack.dgees(lambda re, im: np.hypot(re, im) > threshold, a, lwork=lwork, overwrite_a=False, sort_t=1)
        if res[-1] == 0:
            return res[0], res[-3], res[1]
    return linalg.schur(a, output="real", sort=lambda re, im: np.hypot(re, im) > threshold)


def _schur_unit_first(a, threshold):
    """Real Schur form with the eigenvalues of modulus above ``threshold`` ordered first. The last few results are
    kept: during estimation the transition matrix is unchanged when only shock variances move."""
    U, T, k = _schur_kept(np.asarray(a, float), threshold)
    return U.copy(order="K"), T.copy(order="K"), k                      # keep the memory layout: it decides numpy's BLAS calls


def _schur_kept(a, threshold):
    """:func:`_schur_unit_first` without the copies: the arrays are the kept ones and must not be changed."""
    key = (a.shape, a.tobytes(), float(threshold))
    hit = _SCHUR_CACHE.get(key)
    if hit is not None:
        _SCHUR_CACHE.move_to_end(key)
        return hit
    T, U, k = _schur_sorted(a, threshold)
    hit = _SCHUR_CACHE[key] = (U, T, int(k))
    if len(_SCHUR_CACHE) > 8:
        _SCHUR_CACHE.popitem(last=False)
    return hit


def _lyap_backsub(ST, B, nk, exact_zero=False, complex_threshold=1e-15):
    """Solve X = S X S' + B on the trailing block of a quasi-triangular ``ST`` (rows/columns
    ``nk:``), by backward substitution. Returns a full-size matrix that is zero outside the block."""
    X = _ckernel.lyap_backsub_np(ST, B, nk, exact_zero, complex_threshold)       # the same operations in C, bit for bit
    if X is not None:
        return X
    n = ST.shape[0]
    X = np.zeros((n, n))
    i = n - 1                                   # 0-based index of the current column
    while i >= nk + 1:
        sub = ST[i, i - 1]
        real_block = (sub == 0) if exact_zero else (abs(sub) < complex_threshold)
        r = slice(nk, i + 1)
        if real_block:
            if i == n - 1:
                c = np.zeros(i + 1 - nk)
            else:
                c = ST[r, :] @ (X[:, i + 1:] @ ST[i, i + 1:]) + ST[i, i] * (ST[r, i + 1:] @ X[i + 1:, i])
            q = np.eye(i + 1 - nk) - ST[r, r] * ST[i, i]
            X[r, i] = np.linalg.solve(q, B[r, i] + c)
            X[i, nk:i] = X[nk:i, i]
            i -= 1
        else:
            if i == n - 1:
                c = np.zeros(i + 1 - nk)
                c1 = np.zeros(i + 1 - nk)
            else:
                c = (ST[r, :] @ (X[:, i + 1:] @ ST[i, i + 1:]) + ST[i, i] * (ST[r, i + 1:] @ X[i + 1:, i])
                     + ST[i, i - 1] * (ST[r, i + 1:] @ X[i + 1:, i - 1]))
                c1 = (ST[r, :] @ (X[:, i + 1:] @ ST[i - 1, i + 1:])
                      + ST[i - 1, i - 1] * (ST[r, i + 1:] @ X[i + 1:, i - 1])
                      + ST[i - 1, i] * (ST[r, i + 1:] @ X[i + 1:, i]))
            m = i + 1 - nk
            q = np.block([[np.eye(m) - ST[r, r] * ST[i, i], -ST[r, r] * ST[i, i - 1]],
                          [-ST[r, r] * ST[i - 1, i], np.eye(m) - ST[r, r] * ST[i - 1, i - 1]]])
            z = np.linalg.solve(q, np.concatenate([B[r, i] + c, B[r, i - 1] + c1]))
            X[r, i] = z[:m]
            X[r, i - 1] = z[m:]
            X[i, nk:i] = X[nk:i, i]
            X[i - 1, nk:i - 1] = X[nk:i - 1, i - 1]
            i -= 2
    if i == nk:
        c = ST[nk, :] @ (X[:, nk + 1:] @ ST[nk, nk + 1:]) + ST[nk, nk] * (ST[nk, nk + 1:] @ X[nk + 1:, nk])
        X[nk, nk] = (B[nk, nk] + c) / (1 - ST[nk, nk] * ST[nk, nk])
    return X


def lyapunov_symm(a, b, qz_criterium=1 - 1e-6, complex_threshold=1e-15):
    """Solve ``x = a x a' + b`` (``lyapunov_symm.m``, default method).

    Eigenvalues of ``a`` with modulus above ``2 - qz_criterium`` are treated as unit roots and the
    equation is solved on the complementary Schur subspace only, as Dynare does.
    """
    a = np.asarray(a, float)
    if a.shape[0] == 1:
        return b / (1 - a * a)
    U, T, k = _schur_kept(a, 2 - qz_criterium)
    n = a.shape[0] - k
    if n == 0:
        return np.zeros_like(a)
    x = _ckernel.lyapunov_np(U, T, k, np.asarray(b), complex_threshold)     # the steps below in C, bit for bit
    if x is not None:
        return x
    U2 = U[:, k:]
    x = _lyap_backsub(T[k:, k:], U2.T @ b @ U2, 0, complex_threshold=complex_threshold)
    return U2 @ x @ U2.T


def lyapunov_symm_reuse(a, qz_criterium=1 - 1e-6, complex_threshold=1e-15):
    """``lyapunov_symm.m`` with ``method=2`` (the Schur factor of the previous call is reused): returns ``solve(b)`` that solves
    ``x = a x a' + b`` for the same ``a`` and many ``b`` (the derivatives of Pstar in identification), computing the Schur
    decomposition once.  In Octave mode (:func:`pydyn.reflapack.exact`) the call is :func:`lyapunov_symm_octave`, whose Schur
    decomposition is deterministic, so every result is the same bit for bit."""
    a = np.asarray(a, float)
    if _rl.exact():
        return lambda b: lyapunov_symm_octave(a, b, qz_criterium, complex_threshold)
    if a.shape[0] == 1:
        return lambda b: b / (1 - a * a)
    U, T, k = _schur_unit_first(a, 2 - qz_criterium)
    n = a.shape[0] - k
    U2 = U[:, k:]
    Tn = T[k:, k:]

    def solve(b):
        if n == 0:
            return np.zeros_like(a)
        return U2 @ _lyap_backsub(Tn, U2.T @ b @ U2, 0, complex_threshold=complex_threshold) @ U2.T
    return solve


def lyapunov_symm_fp(owner, a, b, tol=1e-10, qz_criterium=1 - 1e-6, complex_threshold=1e-15, debug=False, schur=None):
    """``lyapunov_symm.m`` with ``method=3`` (fixed-point iterations ``X = a X a' + b``), with Dynare's persistent state.

    Dynare keeps ``X`` and ``method1`` in persistent variables of the function: the first call (or one with a matrix of another
    size) starts from ``X = b`` with at most 2000 iterations, every later call starts from the ``X`` the previous call left and
    is allowed 300; when the iterations do not converge the function prints a message, sets ``method1 = 0`` and from then on
    every ``method=3`` call is solved by the Schur method.  Dynare clears the persistent variables when a run starts
    (``clear_persistent_variables``), and all callers of method 3 (``lyapunov_solver``, ``evaluate_planner_objective``) share them;
    here they live in ``owner.__dict__['_lyap_fp']`` (``owner`` is the Model, one per run).  ``schur`` is the Schur solver of
    the fallback (default ``lyapunov_symm`` of this module).
    """
    state = owner.__dict__.setdefault("_lyap_fp", {"X": None, "method": 3})
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if state["method"] == 3:
        X = state["X"]
        if X is None or max(X.shape) != max(b.shape):          # isempty(X) || length(X)~=length(b)
            X, max_it = b.copy(), 2000
        else:
            max_it = 300
        it, evol = 0, 100.0
        at = a.T
        exact = _rl.exact()
        while evol > tol and it < max_it:
            X_old = X
            if exact:                               # X = a * X * at + b; max(sum(abs(X - X_old))) with Octave's operations
                X = _rl.mtimes(_rl.mtimes(a, X), at) + b
                evol = float(max(_seqsum(c) for c in np.abs(X - X_old).T))
            else:
                X = a @ X @ at + b
                evol = float(np.max(np.sum(np.abs(X - X_old), axis=0)))
            it += 1
        state["X"] = X
        state["last"] = (it, max_it, evol)
        if debug:
            print(f"lyapunov_symm:: lyapunov fixed_point iterations={it} norm={evol:g}")
        if it >= max_it:
            print(f"lyapunov_symm:: convergence not achieved in solution of Lyapunov equation after {it} "
                  "iterations, switching method from 3 to 0")
            state["method"] = 0
        else:
            return X
    return (schur or lyapunov_symm)(a, b, qz_criterium, complex_threshold)


def lyapunov_solver(owner, T, R, Q, o, QQ=None):
    """``lyapunov_solver.m`` (matrix_solver): ``P = T P T' + R Q R'`` by the algorithm the options select, in Dynare's order
    of precedence: ``lyapunov_fp`` (fixed point with Dynare's persistent state, :func:`lyapunov_symm_fp`), ``lyapunov_db``
    (the doubling algorithm of the ``disclyap_fast`` MEX file, tolerance ``lyapunov_doubling_tol``; the Schur method when it
    fails), ``lyapunov_srs`` (the square-root solver: ``R*chol(Q,'lower')``, the control package's ``dlyapchol`` = SLICOT
    SB03OD, ``P = R_P'*R_P``), else the Schur method (``lyapunov_symm.m``).  In Octave mode every step uses Octave's
    operations.  ``o`` holds the estimation options; ``owner`` (the Model) keeps the fixed point's persistent state.  ``QQ``:
    ``R*Q*R'`` when the caller has it (the same product)."""
    exact = _rl.exact()
    if QQ is None:
        QQ = _rl.mtimes(_rl.mtimes(R, Q), R.T) if exact else R @ Q @ R.T
    qz, thr = o["qz_criterium"], o["lyapunov_complex_threshold"]
    schur = lyapunov_symm_octave if exact else lyapunov_symm
    if o.get("lyapunov_fp"):
        return lyapunov_symm_fp(owner, T, QQ, o.get("lyapunov_fixed_point_tol", 1e-10), qz, thr, schur=schur)
    if o.get("lyapunov_db"):
        from .moments import disclyap_fast
        P, err = disclyap_fast(T, QQ, float(o.get("lyapunov_doubling_tol", 1e-16)))
        return schur(T, QQ, qz, thr) if err else P
    if o.get("lyapunov_srs"):
        return lyapunov_srs(T, R, Q)
    return schur(T, QQ, qz, thr)


class KalmanSteadyStateError(ValueError):
    """The ``kalman_steady_state`` MEX file's error (the message is the MEX file's)."""


def updated_covariance(P, z, H):
    """The covariance matrix of the state given its period's observations (rows ``z``, measurement error covariance ``H``), from that of
    its prediction ``P``."""
    PZ = P[:, z]
    Pf = P - PZ @ np.linalg.solve(P[np.ix_(z, z)] + H, PZ.T)
    return 0.5 * (Pf + Pf.T)


def smoothed_start(P, T, z, H, replicate, run):
    """The covariance matrix of the state of period 0 with which a smoother that starts from the Riccati equation's solution ``P`` (``lik_init=4``)
    smooths that state, or None for ``P`` itself, as in Dynare (bug smoothed-initial-state-lik-init-4)."""
    from .dynare_bugs import dynare_bug
    P0 = updated_covariance(P, np.asarray(z, int), H)
    if np.max(np.abs((P - P0) @ T.T), initial=0.0) <= 1e-13 * np.max(np.abs(P), initial=0.0) or not dynare_bug(
            "smoothed-initial-state-lik-init-4", replicate, run):
        return P0
    return None


def kalman_steady_state(T, QQ, z, H=None):
    """``P = kalman_steady_state(T', R*Q*R', build_selection_matrix(z,n,p)', H)`` (the MEX file of Dynare 7.2,
    ``mex/sources/kalman_steady_state``), with ``T`` and ``QQ`` in Dynare's orientation and ``z`` the observed positions (0-based):
    the stabilising solution of the discrete Riccati equation of the Kalman filter,
    ``P = T P T' + QQ - T P Z' (Z P Z' + H)^-1 Z P T'``, computed by SLICOT's SB02OD as the MEX file does (the system libslicot, as
    for ``lyapunov_srs``).  Without libslicot scipy's ``solve_discrete_are`` (the same stabilising solution, another algorithm)
    is used and the run says so once.  ``H=None`` is the three-argument call (no measurement error).  Raises
    :class:`KalmanSteadyStateError` with the MEX file's message where the MEX file stops."""
    T = np.asarray(T, float)
    n = T.shape[0]
    z = np.asarray(z, int).ravel()
    p = z.size
    Zs = np.zeros((n, p))
    Zs[z, np.arange(p)] = 1.0                                   # transpose(build_selection_matrix(z, n, p))
    Hm = np.zeros((p, p)) if H is None else np.asarray(H, float).reshape(p, p)
    QQ = np.asarray(QQ, float)
    out = _rl.sb02od_discrete(T.T, Zs, QQ, Hm)
    if out is not None:
        P, info = out
        if info:
            raise KalmanSteadyStateError(_rl.SB02OD_MESSAGES.get(info, "Unknown problem!"))
        return P
    from .dynare_bugs import warn_outer
    from .options import UnsupportedOptionWarning
    warn_outer("kalman_steady_state (lik_init=4): libslicot is not available here, so scipy's solve_discrete_are replaces SLICOT's "
               "SB02OD: the same stabilising solution of the Riccati equation, computed by another algorithm", UnsupportedOptionWarning,
               stacklevel=2)
    try:
        return linalg.solve_discrete_are(T.T, Zs, QQ, Hm)
    except (linalg.LinAlgError, ValueError) as exc:
        raise KalmanSteadyStateError(str(exc)) from None


def unit_root_stable_states(T):
    """``(stable, nunit)`` of ``lik_init=5``: the positions of the states no unit-root eigenvector loads on, and the number of
    eigenvalues on the unit circle."""
    w, V = np.linalg.eig(T)
    unit = np.abs(np.abs(w) - 1) < 1e-7
    nunit = len(w) - int(np.count_nonzero(np.abs(np.abs(w) - 1) > 1e-7))
    stable = np.flatnonzero(np.abs(V[:, unit]).sum(axis=1) < 1e-5) if unit.any() else np.arange(len(w))
    return stable, nunit


def unit_root_initial_covariance(T, R, Q, harvey_scale_factor, solve, smoother=False):
    """The initial state covariance of ``lik_init=5`` (dsge_likelihood.m): the "old diffuse" initialisation applied to the
    non-stationary part only.  ``stable`` are the states that no eigenvector of a unit root (``abs(abs(eig)-1) < 1e-7``) loads on
    (``sum(abs(V),2) < 1e-5``); ``Pstar`` is ``Harvey_scale_factor*eye(nunit)``, ``nunit`` = the number of eigenvalues on the unit
    circle, and ``Pstar(stable, stable)`` is overwritten with ``solve(T(stable,stable), R(stable,:), Q)`` (the Lyapunov solution),
    the matrix growing with zeros where the assignment reaches beyond it, as Matlab's indexed assignment does.  ``solve`` is the
    Lyapunov solver.  ``smoother=True`` is DsgeSmoother.m's version (``Harvey_scale_factor*eye(np)``, always n x n).  Returns Pstar (it is not n x n when Matlab's would not be: the caller checks)."""
    T = np.asarray(T, float)
    stable, nunit = unit_root_stable_states(T)
    Pstar = float(harvey_scale_factor) * np.eye(len(T) if smoother else nunit)     # DsgeSmoother.m: eye(np)
    Pt = np.asarray(solve(T[np.ix_(stable, stable)], np.asarray(R, float)[stable, :], Q), float)
    size = max(nunit, int(stable.max()) + 1 if stable.size else 0)
    if size > Pstar.shape[0]:
        grown = np.zeros((size, size))
        grown[:Pstar.shape[0], :Pstar.shape[1]] = Pstar
        Pstar = grown
    Pstar[np.ix_(stable, stable)] = Pt
    return Pstar


class LyapunovError(ValueError):
    """lyapunov=square_root_solver cannot run (Dynare/Octave would stop with an error)."""


def lyapunov_srs(T, R, Q):
    """lyapunov_solver.m with ``lyapunov_srs``: ``chol_Q = R*chol(Q,'lower'); R_P = dlyapchol(T,chol_Q); P = R_P'*R_P`` (Octave's
    control package: SLICOT SB03OD).  Raises LyapunovError where Octave errors (Q not positive definite, libslicot missing)."""
    Q = np.atleast_2d(np.asarray(Q, float))
    L, info = _rl._potrf_lower(Q) if _rl.available() else (None, 1)
    if L is None:                                   # no reference LAPACK: numpy's factor (same factor up to rounding)
        try:
            L, info = np.linalg.cholesky(Q), 0
        except np.linalg.LinAlgError:
            info = 1
    if info != 0:
        raise LyapunovError("chol: input matrix must be positive definite (lyapunov=square_root_solver)")
    L = np.tril(L)
    exact = _rl.exact()
    chol_Q = _rl.mtimes(R, L) if exact else np.asarray(R, float) @ L
    out = _rl.sb03od_discrete(T, chol_Q)
    if out is None:
        raise LyapunovError("lyapunov=square_root_solver needs SLICOT's SB03OD (the library libslicot of Octave's control "
                            "package), which was not found")
    U, scale, info = out
    if scale < 1:
        warnings.warn(f"dlyapchol: solution scaled by {scale:g} to prevent overflow")
    if info != 0:
        raise LyapunovError(f"dlyapchol: SB03OD returned info = {info}")
    return _rl.mtimes(U, U, ta=True, same=True) if exact else U.T @ U


def lyapunov_symm_octave(a, b, qz_criterium=1 - 1e-6, complex_threshold=1e-15, return_u=False):
    """``lyapunov_symm.m`` of Dynare 7.2 (method 0) statement for statement with Octave's operators
    (:mod:`pydyn.reflapack`: ``schur``, ``ordeig``, ``ordschur``, reference BLAS products, ``\\``), so that the result is
    Octave's bit for bit.  Same arguments and result as :func:`lyapunov_symm`; with ``return_u`` the pair ``(x, u)``,
    ``u = U(:,1:k)`` the Schur vectors of the ``k`` roots of modulus above ``2 - qz_criterium``."""
    if return_u:
        return _lyapunov_symm_octave(a, b, qz_criterium, complex_threshold)
    return _lyapunov_symm_octave(a, b, qz_criterium, complex_threshold)[0]


def _lyapunov_symm_octave(a, b, qz_criterium, complex_threshold):
    from . import reflapack as rl
    mt, ml = rl.mtimes, rl.mldivide
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape[0] == 1:
        return b / (1 - a * a), np.zeros((1, 0))
    U, T = rl.schur(a)
    e1 = np.abs(rl.ordeig(T)) > 2 - qz_criterium
    k = int(np.sum(e1))
    n = len(e1) - k
    if k > 0:
        U, T = rl.ordschur(U, T, e1)
        T = T[k:, k:]
    U2 = np.array(U[:, k:])
    u = np.array(U[:, :k])
    B = mt(mt(U2, b, ta=True), U2)
    xc = _ckernel.lyap_loop(np.asarray(T[:n, :n] if T.shape[0] != n else T, float), B, complex_threshold)
    if xc is not None:                      # the compiled loop (same operations)
        return mt(mt(U2, xc), U2, tb=True), u
    x = np.zeros((n, n))
    i = n                                   # 1-based as in the m-file
    while i >= 2:
        r = slice(0, i)
        if abs(T[i - 1, i - 2]) < complex_threshold:
            if i == n:
                c = np.zeros((n, 1))
            else:
                c = (mt(T[r, :], mt(x[:, i:], T[i - 1:i, i:], tb=True))
                     + mt(T[i - 1, i - 1] * T[r, i:], x[i:, i - 1:i]))
            q = np.eye(i) - T[r, r] * T[i - 1, i - 1]
            x[r, i - 1] = ml(q, B[r, i - 1:i] + c).ravel()
            x[i - 1, :i - 1] = x[:i - 1, i - 1]
            i -= 1
        else:
            if i == n:
                c = np.zeros((n, 1))
                c1 = np.zeros((n, 1))
            else:
                c = (mt(T[r, :], mt(x[:, i:], T[i - 1:i, i:], tb=True))
                     + mt(T[i - 1, i - 1] * T[r, i:], x[i:, i - 1:i])
                     + mt(T[i - 1, i - 2] * T[r, i:], x[i:, i - 2:i - 1]))
                c1 = (mt(T[r, :], mt(x[:, i:], T[i - 2:i - 1, i:], tb=True))
                      + mt(T[i - 2, i - 2] * T[r, i:], x[i:, i - 2:i - 1])
                      + mt(T[i - 2, i - 1] * T[r, i:], x[i:, i - 1:i]))
            Tr = T[r, r]
            q = np.block([[np.eye(i) - Tr * T[i - 1, i - 1], (-Tr) * T[i - 1, i - 2]],
                          [(-Tr) * T[i - 2, i - 1], np.eye(i) - Tr * T[i - 2, i - 2]]])
            z = ml(q, np.vstack([B[r, i - 1:i] + c, B[r, i - 2:i - 1] + c1])).ravel()
            x[r, i - 1] = z[:i]
            x[r, i - 2] = z[i:]
            x[i - 1, :i - 1] = x[:i - 1, i - 1]
            x[i - 2, :i - 2] = x[:i - 2, i - 2]
            i -= 2
    if i == 1:
        c = mt(T[0:1, :], mt(x[:, 1:], T[0:1, 1:], tb=True)) + mt(T[0, 0] * T[0:1, 1:], x[1:, 0:1])
        x[0, 0] = (B[0, 0] + float(np.asarray(c).ravel()[0])) / (1 - T[0, 0] * T[0, 0])
    return mt(mt(U2, x), U2, tb=True), u


def compute_Pinf_Pstar_octave(mf, T, R, Q, qz_criterium=1 + 1e-6, restrict_columns=None):
    """``compute_Pinf_Pstar.m`` of Dynare 7.2 statement for statement with Octave's operators (:mod:`pydyn.reflapack`:
    ``schur``, ``ordeig``, ``ordschur``, reference BLAS products, ``\\``, ``inv``, Octave's vector ``norm``), so that the
    result is Octave's bit for bit.  Same arguments and result as :func:`compute_Pinf_Pstar`."""
    from . import reflapack as rl
    from .refblas import norm2
    mt, ml = rl.mtimes, rl.mldivide
    T = np.asarray(T, float)
    R = np.asarray(R, float)
    Q = np.asarray(Q, float)
    npf = T.shape[0]
    if not np.any(Q):
        return T * 0, T * 0
    if restrict_columns is not None:
        indx = np.asarray(restrict_columns, int)
        indx0 = np.flatnonzero(~np.isin(np.arange(npf), indx))
    else:
        mx = np.max(np.abs(T), axis=0)
        indx = np.flatnonzero(mx >= 1e-10)
        indx0 = np.flatnonzero(mx < 1e-10)
    np0 = len(indx0)
    T0 = T[np.ix_(indx0, indx)]
    R0 = R[indx0, :]
    T = T[np.ix_(indx, indx)]
    R = R[indx, :]
    n = T.shape[0]
    QT, ST = rl.schur(T)
    e1 = np.abs(rl.ordeig(ST)) > 2 - qz_criterium
    QT, ST = rl.ordschur(QT, ST, e1)
    QT, ST = np.array(QT), np.array(ST)
    nk = int(np.count_nonzero(np.abs(rl.ordeig(ST)) > 2 - qz_criterium))
    Pstar = np.zeros((n, n))
    R1 = mt(QT, R, ta=True)
    B = mt(mt(R1, Q), R1, tb=True)
    i = n                                                     # 1-based, as in the m-file
    k0 = nk                                                   # 0-based start of nk1:i
    while i >= nk + 2:
        r = slice(k0, i)
        if ST[i - 1, i - 2] == 0:
            if i == n:
                c = np.zeros((n - nk, 1))
            else:
                c = (mt(ST[r, :], mt(Pstar[:, i:], ST[i - 1:i, i:], tb=True))
                     + mt(ST[i - 1, i - 1] * ST[r, i:], Pstar[i:, i - 1:i]))
            q = np.eye(i - nk) - ST[r, r] * ST[i - 1, i - 1]
            Pstar[r, i - 1] = ml(q, B[r, i - 1:i] + c).ravel()
            Pstar[i - 1, k0:i - 1] = Pstar[k0:i - 1, i - 1]
            i -= 1
        else:
            if i == n:
                c = np.zeros((n - nk, 1))
                c1 = np.zeros((n - nk, 1))
            else:
                c = (mt(ST[r, :], mt(Pstar[:, i:], ST[i - 1:i, i:], tb=True))
                     + mt(ST[i - 1, i - 1] * ST[r, i:], Pstar[i:, i - 1:i])
                     + mt(ST[i - 1, i - 2] * ST[r, i:], Pstar[i:, i - 2:i - 1]))
                c1 = (mt(ST[r, :], mt(Pstar[:, i:], ST[i - 2:i - 1, i:], tb=True))
                      + mt(ST[i - 2, i - 2] * ST[r, i:], Pstar[i:, i - 2:i - 1])
                      + mt(ST[i - 2, i - 1] * ST[r, i:], Pstar[i:, i - 1:i]))
            Sr = ST[r, r]
            m_ = i - nk
            q = np.block([[np.eye(m_) - Sr * ST[i - 1, i - 1], (-Sr) * ST[i - 1, i - 2]],
                          [(-Sr) * ST[i - 2, i - 1], np.eye(m_) - Sr * ST[i - 2, i - 2]]])
            zz = ml(q, np.vstack([B[r, i - 1:i] + c, B[r, i - 2:i - 1] + c1])).ravel()
            Pstar[r, i - 1] = zz[:m_]
            Pstar[r, i - 2] = zz[m_:]
            Pstar[i - 1, k0:i - 1] = Pstar[k0:i - 1, i - 1]
            Pstar[i - 2, k0:i - 2] = Pstar[k0:i - 2, i - 2]
            i -= 2
    if i == nk + 1:
        c = (mt(ST[nk:nk + 1, :], mt(Pstar[:, nk + 1:], ST[nk:nk + 1, nk + 1:], tb=True))
             + mt(ST[nk, nk] * ST[nk:nk + 1, nk + 1:], Pstar[nk + 1:, nk:nk + 1]))
        Pstar[nk, nk] = (B[nk, nk] + float(np.asarray(c).ravel()[0])) / (1 - ST[nk, nk] * ST[nk, nk])
    order = np.concatenate([indx0, indx])
    if np0:
        Pstar = _block_diag2(np.zeros((np0, np0)), Pstar)
        ST = np.hstack([np.zeros((np0 + n, np0)), np.vstack([mt(T0, QT), ST])])
        R1 = np.vstack([R0, R1])
        STinf = ST[np0:np0 + nk, np0:np0 + nk]
        iSTinf = rl.inv(STinf) if nk else np.zeros((0, 0))
        ST0 = ST.copy()
        ST0[:, :np0 + nk] = 0
        ST00 = ST[:np0, np0:np0 + nk]
        ST0[:np0, np0 + nk:] = ST[:np0, np0 + nk:] - mt(ST00, mt(iSTinf, ST[np0:np0 + nk, np0 + nk:]))
        R10 = R1.copy()
        R10[:np0, :] = R1[:np0, :] - mt(ST00, mt(iSTinf, R1[np0:np0 + nk, :]))
        ST0[np0:np0 + nk, :] = 0
        R10[np0:np0 + nk, :] = 0
        Pstar = mt(mt(ST0, Pstar), ST0, tb=True) + mt(mt(R10, Q), R10, tb=True)
    else:
        STinf = ST[np0:np0 + nk, np0:np0 + nk]
    Pinf = np.zeros((n, n))
    Pinf[:nk, :nk] = np.eye(nk)
    if np0:
        STtriu = STinf - np.eye(nk)
        STinf0 = mt(ST00, np.eye(nk) - mt(iSTinf, STtriu))
        Pinf = _block_diag2(np.zeros((np0, np0)), Pinf)
        QT = _block_diag2(np.eye(np0), QT)
        QTinf = QT.copy()
        QTinf[:np0, np0:np0 + nk] = STinf0
        tmp = np.empty_like(QTinf)
        tmp[order, :] = QTinf
        QTinf = tmp
        STinf1 = np.hstack([np.zeros((np0 + n, np0)),
                            np.vstack([STinf0, np.eye(nk), np.zeros((n - nk, nk))]),
                            np.zeros((np0 + n, n - nk))])
        obs = np.isin(order, mf)
        for k in range(nk):
            if norm2(mt(QTinf[obs, :], ST[order, k + np0][:, None])) < 1e-8:
                Pinf[k + np0, k + np0] = 0
        Pinf = mt(mt(STinf1, Pinf), STinf1, tb=True)
        tmp = np.empty_like(QT)
        tmp[order, :] = QT
        QT = tmp
    else:
        for k in range(nk):
            if norm2(mt(QT[np.asarray(mf, int), :], ST[:, k][:, None])) < 1e-8:
                Pinf[k + np0, k + np0] = 0
    return mt(mt(QT, Pstar), QT, tb=True), mt(mt(QT, Pinf), QT, tb=True)


def _not_in(npf, idx):
    """``np.setdiff1d(np.arange(npf), idx)`` for index sets inside ``range(npf)`` (a boolean mask instead of sorting)."""
    idx = np.asarray(idx)
    if idx.size == 0:
        return np.arange(npf)
    if idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= npf:
        return np.setdiff1d(np.arange(npf), idx)
    keep = np.ones(npf, bool)
    keep[idx] = False
    return np.flatnonzero(keep)


def _isin_range(values, members, npf):
    """``np.isin(values, members)`` for integer values and members inside ``range(npf)``."""
    values, members = np.asarray(values), np.asarray(members)
    if (values.dtype.kind not in "iu" or members.dtype.kind not in "iu" or (members.size and (members.min() < 0 or members.max() >= npf))
            or (values.size and (values.min() < 0 or values.max() >= npf))):
        return np.isin(values, members)
    flag = np.zeros(npf, bool)
    flag[members] = True
    return flag[values]


def _block_diag2(A, B):
    """``scipy.linalg.block_diag(A, B)`` of two 2-D float64 arrays (C order, zeros off the blocks) without scipy's wrapper."""
    out = np.zeros((A.shape[0] + B.shape[0], A.shape[1] + B.shape[1]))
    out[:A.shape[0], :A.shape[1]] = A
    out[A.shape[0]:, A.shape[1]:] = B
    return out


def compute_Pinf_Pstar(mf, T, R, Q, qz_criterium=1 + 1e-6, restrict_columns=None):
    """Initial covariance matrices of the diffuse filter (``compute_Pinf_Pstar.m``).

    ``mf`` indexes the observed variables in the state vector, ``restrict_columns`` the states
    that enter the transition matrix with a lag (0-based).  In Octave mode (:func:`pydyn.reflapack.exact`) the m-file's own
    operations (:func:`compute_Pinf_Pstar_octave`)."""
    if _rl.exact():
        return compute_Pinf_Pstar_octave(mf, T, R, Q, qz_criterium, restrict_columns)
    T = np.asarray(T, float)
    npf = T.shape[0]
    if not np.any(Q):
        return np.zeros_like(T), np.zeros_like(T)
    if restrict_columns is not None:
        indx = np.asarray(restrict_columns, int)
    else:
        indx = np.flatnonzero(np.max(np.abs(T), axis=0) >= 1e-10)
    if _rl.regroup():                          # the steps below in C (_ckernels/regroup.c), equal up to rounding
        res = _ckernel.pinf_pstar(mf, T, R, Q, indx, 2 - qz_criterium)
        if res is not None:
            return res
    indx0 = _not_in(npf, indx)
    np0 = len(indx0)
    T0 = T[np.ix_(indx0, indx)]
    R0 = R[indx0, :]
    T = T[np.ix_(indx, indx)]
    R = R[indx, :]
    n = T.shape[0]
    QT, ST, nk = _schur_unit_first(T, 2 - qz_criterium)
    R1 = QT.T @ R
    B = R1 @ Q @ R1.T
    Pstar = _lyap_backsub(ST, B, nk, exact_zero=True)
    order = np.concatenate([indx0, indx])
    obs = _isin_range(order, mf, npf)
    if np0:
        Pstar = _block_diag2(np.zeros((np0, np0)), Pstar)
        ST = np.hstack([np.zeros((np0 + n, np0)), np.vstack([T0 @ QT, ST])])
        R1 = np.vstack([R0, R1])
        STinf = ST[np0:np0 + nk, np0:np0 + nk]
        iSTinf = np.linalg.inv(STinf) if nk else np.zeros((0, 0))
        ST0 = ST.copy()
        ST0[:, :np0 + nk] = 0
        ST00 = ST[:np0, np0:np0 + nk]
        ST0[:np0, np0 + nk:] = ST[:np0, np0 + nk:] - ST00 @ (iSTinf @ ST[np0:np0 + nk, np0 + nk:])
        R10 = R1.copy()
        R10[:np0, :] = R1[:np0, :] - ST00 @ (iSTinf @ R1[np0:np0 + nk, :])
        ST0[np0:np0 + nk, :] = 0
        R10[np0:np0 + nk, :] = 0
        Pstar = ST0 @ Pstar @ ST0.T + R10 @ Q @ R10.T
    Pinf = np.zeros((n, n))
    Pinf[:nk, :nk] = np.eye(nk)
    if np0:
        STtriu = STinf - np.eye(nk)
        STinf0 = ST00 @ (np.eye(nk) - iSTinf @ STtriu)
        Pinf = _block_diag2(np.zeros((np0, np0)), Pinf)
        QT = _block_diag2(np.eye(np0), QT)
        QTinf = QT.copy()
        QTinf[:np0, np0:np0 + nk] = STinf0
        tmp = np.empty_like(QTinf)
        tmp[order, :] = QTinf
        QTinf = tmp
        STinf1 = np.hstack([np.zeros((np0 + n, np0)),
                            np.vstack([STinf0, np.eye(nk), np.zeros((n - nk, nk))]),
                            np.zeros((np0 + n, n - nk))])
        for k in range(nk):
            # sic: Dynare indexes the rows with a logical mask over [indx0; indx]
            if np.linalg.norm(QTinf[obs, :] @ ST[order, k + np0]) < 1e-8:
                Pinf[k + np0, k + np0] = 0
        Pinf = STinf1 @ Pinf @ STinf1.T
        tmp = np.empty_like(QT)
        tmp[order, :] = QT
        QT = tmp
    else:
        for k in range(nk):
            if np.linalg.norm(QT[np.asarray(mf, int), :] @ ST[:, k]) < 1e-8:
                Pinf[k, k] = 0
    return QT @ Pstar @ QT.T, QT @ Pinf @ QT.T


def _forecast_error_inverse(F, kalman_tol, rescale, signed=False):
    """Conditioning tests of kalman_filter.m. Returns (log det F, inverse of F), or None when F
    is treated as singular. ``rescale`` forces the computations on the correlation matrix.

    ``rcond``, ``det`` and ``inv`` are those of Octave 8.4 (:mod:`pydyn.octave_la`: LU or Cholesky factorisations of the
    reference LAPACK, in their operation order), applied to the one variable ``F`` as ``kalman_filter.m`` does.  The compiled
    kernel (``_ckernels/octave_la.c``) gives the same bits.

    ``signed``: return (log |det F|, inverse, det F < 0) instead: Octave's ``log(det(F))`` of a negative determinant is
    complex (real part log |det F|), which makes the likelihood complex (dsge_likelihood.m: info 46)."""
    if signed:
        res = _forecast_error_inverse(F, kalman_tol, rescale)
        if res is None or not np.isnan(res[0]):
            return None if res is None else (res[0], res[1], False)
        return _signed_log_det(F, kalman_tol, rescale, res[1])
    n = F.shape[0]
    if not rescale:
        if n == 1:
            f = F[0, 0]
            if f != 0 and np.isfinite(f):         # rcond of a non-zero scalar is one
                return _clog(f), np.array([[1.0 / f]])
        elif n <= _ola.KMAX and np.isfinite(F).all():
            rc, det, iF = _ola.inv_det_rcond(F, True, True)
            if iF is not None and rc >= kalman_tol:
                return _clog(det), iF
    d = np.diag(F)
    if np.any(d < kalman_tol) or not np.isfinite(d).all():
        return None
    sig = np.sqrt(d)
    ss = np.outer(sig, sig)
    Fs = F / ss
    rc, det, iFs = _ola.inv_det_rcond(Fs, True, False)
    if iFs is None or not rc >= kalman_tol:
        return None
    return _log_det_scaled(det, sig), iFs / ss


def _log_det_scaled(det, sig):
    """kalman_filter.m: ``log(det(F./(sig*sig')))+2*sum(log(sig))`` (Octave mode: the C library's log, a sequential sum)."""
    if _rl.exact():
        return _clog(det) + 2 * _seqsum(_rl.log(sig))
    return np.log(det) + 2 * np.sum(np.log(sig))


def _constant_tail(QQv, smpl):
    """First period t from which the covariance path QQv[:, :, u + 1] (u >= t) no longer changes."""
    last = QQv[:, :, smpl]
    t0 = smpl - 1
    while t0 - 1 >= 0 and np.array_equal(QQv[:, :, t0], last):
        t0 -= 1
    return max(t0, 0)


def _mm_numpy(A, B):
    return A @ B


def _mm_octave(A, B):
    """``A @ B`` with numpy's 1-D conventions, computed as Octave's ``*`` (reference BLAS order)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    r = _rl.mtimes(A.reshape(1, -1) if A.ndim == 1 else A, B.reshape(-1, 1) if B.ndim == 1 else B)
    if A.ndim == 1 and B.ndim == 1:
        return float(r[0, 0])
    if A.ndim == 1:
        return r.ravel()
    if B.ndim == 1:
        return r.ravel()
    return r


def kalman_filter(Y, a, P, T, QQ, H, z, kalman_tol=1e-10, riccati_tol=1e-6, presample=0,
                  rescale=False, diffuse_periods=0, data_index=None, no_more_missing=0,
                  return_lik=False, steady_tail=False, zflag=False):
    """Standard Kalman filter with a switch to the steady-state gain (``kalman_filter.m`` and
    ``missing_observations_kalman_filter.m``).

    ``Y`` is (n_obs_variables, periods) with the constant already removed; ``a``, ``P`` are the
    predicted state and covariance for the first period; ``QQ = R Q R'``; ``H`` is the
    measurement-error covariance (matrix). ``data_index`` (list of index arrays of the observed
    series in each period) selects the missing-observations filter; ``no_more_missing`` is the
    0-based first period from which no observation is missing.
    Returns minus the log likelihood summed after the presample (``inf`` if singular).
    ``QQ`` may be a (n, n, periods + 1) array (``heteroskedastic_filter``): period ``t`` (0-based) then
    uses ``QQ[:, :, t + 1]`` and the filter never switches to the steady-state gain, as in Dynare, unless
    ``steady_tail`` (pydyn extension): the switch is then allowed from the period after which the path stays constant
    to the end of the sample (it changes the likelihood by the steady-state approximation, as for a constant QQ).
    """
    pp, smpl = Y.shape
    z = np.asarray(z, int)
    qvec = np.ndim(QQ) == 3
    steady_from = _constant_tail(QQ, smpl) if (qvec and steady_tail) else (smpl if qvec else 0)
    octave = _rl.exact()                          # products in the reference BLAS order (Octave's)
    # zflag: the filter gets the selection matrix Z (dsge_likelihood.m sets Zflag after the diffuse initialisation), so the
    # covariance update K*Z*P sums over the states in their order, not over the observations in theirs: the same products,
    # accumulated in another order when the observed states are not in increasing order (Octave mode only)
    zorder = octave and zflag and np.any(np.diff(z) < 0)
    if not rescale and _ckernel.lib() is not None:
        # compiled recursion, bit for bit with the loop below (with ``regroup`` equal up to rounding: _ckernels/regroup.c); the logs (the C library's, as Octave) are taken here
        status, det, q, kk, ts, Fbad = _ckernel.kalman_filter(Y, a, P, T, QQ, H, z, kalman_tol, riccati_tol,
                                                        data_index, no_more_missing, steady_from, octave=octave, zorder=zorder,
                                                        regroup=_rl.regroup())
        if status == 2:
            raise FloatingPointError("the variance of the forecast error remains singular until the end of the sample")
        if status == 3 and _forecast_error_inverse(Fbad, kalman_tol, rescale, signed=True) is None:
            lik = np.zeros(smpl)                         # singular in period ts: what the loop below returns
            on = np.flatnonzero(kk[:ts])
            with np.errstate(invalid="ignore", divide="ignore"):
                lik[on] = _rl.log(np.where(det < 0, -det, det)[on]) + q[on] + kk[on] * LOG2PI
            return (np.inf, lik) if return_lik else np.inf
        if status == 0:
            start = presample - diffuse_periods if presample > diffuse_periods else 0
            res = _ckernel.kalman_lik(pp, det, q, kk, ts, start, LOG2PI)
            if res is not None:                          # all determinants positive: the sums below in C
                return res if return_lik else res[0]
            lik = np.zeros(smpl)
            on = np.flatnonzero(kk[:ts])
            dets = np.where(det < 0, -det, det)          # log(det(F)) of a negative determinant: complex in Octave
            with np.errstate(invalid="ignore", divide="ignore"):
                lik[on] = _rl.log(dets[on]) + q[on] + kk[on] * LOG2PI
                lik[:ts] *= 0.5
                if ts < smpl:
                    lik[ts:] = 0.5 * (q[ts:] + _clog(dets[ts - 1]) + pp * LOG2PI)
            LIK = _seqsum(lik[start:])
            neg = np.zeros(smpl, bool)
            neg[on] = det[on] < 0
            if ts < smpl and det[ts - 1] < 0:
                neg[ts:] = True
            LIK = _complex_lik(LIK, lik, neg, start)
            return (LIK, lik) if return_lik else LIK
    Tt = T.T
    mm = _mm_octave if octave else _mm_numpy
    lik = np.zeros(smpl)
    QQv = QQ
    notsteady, F_singular = True, True
    oldK = np.inf
    t = 0
    missing = data_index is not None
    if missing:
        P = np.tril(P) + np.tril(P, -1).T
    K = iF = log_dF = None
    neg_dF = False
    negs = np.zeros(smpl, bool)
    zz = np.ix_(z, z)
    while notsteady and t < smpl:
        if qvec:
            QQ = QQv[:, :, t + 1]
        if missing:
            d = data_index[t]
            if len(d) == 0:
                a = mm(T, a)
                P = mm(mm(T, P), Tt) + QQ
                t += 1
                continue
            zt = z[d]
            v = Y[d, t] - a[zt]
            F = P[np.ix_(zt, zt)] + H[np.ix_(d, d)]
        else:
            zt = z
            v = Y[:, t] - a[zt]
            F = P[zz] + H
        res = _forecast_error_inverse(F, kalman_tol, rescale, signed=True)
        if res is None:
            return (np.inf, lik) if return_lik else np.inf
        F_singular = False
        log_dF, iF, neg_dF = res
        negs[t] = neg_dF
        lik[t] = log_dF + mm(mm(v, iF), v) + len(zt) * LOG2PI
        K = mm(P[:, zt], iF)
        if zorder:                                # (K*Z)*P: the observed states in increasing order
            o_ = np.argsort(zt, kind="stable")
            P = mm(mm(T, P - mm(K[:, o_], P[zt[o_], :])), Tt) + QQ
        else:
            P = mm(mm(T, P - mm(K, P[zt, :])), Tt) + QQ
        a = mm(T, a + mm(K, v))
        if (not missing or t >= no_more_missing) and t >= steady_from:
            notsteady = np.max(np.abs(K.ravel() - oldK)) > riccati_tol
            oldK = K.ravel()
        t += 1
    if F_singular:
        raise FloatingPointError("the variance of the forecast error remains singular until the end of the sample")
    lik[:t] *= 0.5
    if t < smpl:                                  # steady-state filter for the remaining periods
        for s in range(t, smpl):
            v = Y[:, s] - a[z]
            lik[s] = mm(mm(v, iF), v)
            a = mm(T, a + mm(K, v))
        lik[t:] = 0.5 * (lik[t:] + log_dF + pp * LOG2PI)
        negs[t:] = neg_dF
    start = presample - diffuse_periods if presample > diffuse_periods else 0
    LIK = _seqsum(lik[start:])
    LIK = _complex_lik(LIK, lik, negs, start)
    return (LIK, lik) if return_lik else LIK


def kalman_filter_general_z(Y, a, P, T, QQ, H, Z, kalman_tol=1e-10, riccati_tol=1e-6, presample=0, rescale=False,
                            diffuse_periods=0, data_index=None, no_more_missing=0):
    """:func:`kalman_filter` with a general matrix ``Z`` (``kalman_filter.m`` with ``Zflag``): minus the log likelihood and the
    densities of the periods.  Used where Dynare runs the filter on a state vector that includes the measurement errors."""
    pp, smpl = Y.shape
    mm = _mm_octave if _rl.exact() else _mm_numpy
    lik, negs = np.zeros(smpl), np.zeros(smpl, bool)
    qvec, notsteady, oldK = np.ndim(QQ) == 3, True, np.inf
    K = iF = log_dF = None
    neg = False
    for t in range(smpl):
        d = np.arange(pp) if data_index is None else np.asarray(data_index[t], int)
        Qt = QQ[:, :, t + 1] if qvec else QQ
        if d.size == 0:
            a, P = mm(T, a), mm(mm(T, P), T.T) + Qt
            continue
        Zt = Z[d, :]
        v = Y[d, t] - mm(Zt, a)
        if notsteady:
            res = _forecast_error_inverse(mm(mm(Zt, P), Zt.T) + H[np.ix_(d, d)], kalman_tol, rescale, signed=True)
            if res is None:
                return np.inf, lik
            log_dF, iF, neg = res
            K = mm(mm(P, Zt.T), iF)
            P = mm(mm(T, P - mm(mm(K, Zt), P)), T.T) + Qt
            if not qvec and (data_index is None or t >= no_more_missing):
                notsteady = np.max(np.abs(K.ravel() - oldK)) > riccati_tol
                oldK = K.ravel()
        negs[t] = neg
        lik[t] = 0.5 * (log_dF + mm(mm(v, iF), v) + d.size * LOG2PI)
        a = mm(T, a + mm(K, v))
    start = presample - diffuse_periods if presample > diffuse_periods else 0
    return _complex_lik(_seqsum(lik[start:]), lik, negs, start), lik


def kalman_filter_fast(Y, a, P, T, H, z, kalman_tol=1e-10, presample=0, diffuse_periods=0):
    """``kalman_filter_fast.m`` (Herbst 2015, Chandrasekhar recursions; Z given as the index vector ``z``): minus the
    log likelihood and the per-period densities.  ``inf`` as soon as the forecast-error covariance is ill conditioned."""
    pp, smpl = Y.shape
    z = np.asarray(z, int)
    lik = np.zeros(smpl)
    K = T @ P[:, z]
    F = P[np.ix_(z, z)] + H
    W = K
    res = _ckernel.chandrasekhar(Y, a, K, T, F, z, kalman_tol) if _rl.regroup() else None
    if res is not None:
        m, det, q = res
        lik[:m] = np.log(det[:m]) + q[:m]
        if m < smpl:
            return np.inf, lik
        lik = 0.5 * (lik + pp * LOG2PI)
        return _seqsum(lik[presample - diffuse_periods:]) if presample > diffuse_periods else _seqsum(lik), lik
    iF = np.linalg.inv(F)
    Kg = K @ iF
    M = -iF
    for t in range(smpl):
        v = Y[:, t] - a[z]
        _, rc = _inv_rcond(F)
        if rc < kalman_tol:
            return np.inf, lik
        lik[t] = np.log(np.linalg.det(F)) + v @ iF @ v
        a = T @ a + Kg @ v
        ZWM = W[z, :] @ M
        ZWMWp = ZWM @ W.T
        M = M + ZWM.T @ iF @ ZWM
        F = F + ZWMWp[:, z]
        iF = np.linalg.inv(F)
        K = K + T @ ZWMWp.T
        Kg = K @ iF
        W = T @ W - Kg @ W[z, :]
    lik = 0.5 * (lik + pp * LOG2PI)
    LIK = _seqsum(lik[presample - diffuse_periods:]) if presample > diffuse_periods else _seqsum(lik)
    return LIK, lik


def _kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, H, z, kalman_tol, diffuse_kalman_tol, presample, data_index):
    """``kalman_filter_d.m`` / ``missing_observations_kalman_filter_d.m`` with Octave's operators (:mod:`pydyn.reflapack`:
    ``rank`` by ``dgesvd``, ``rcond``/``det``/``inv`` of one variable, reference BLAS products in the m-files' order, the C
    library's ``log``).  The selection matrix ``Z`` is applied by indexing (``Z*a``, ``Z*P*Z'`` and ``P*Z'`` of a 0/1 matrix
    are the selected entries exactly).  Same arguments and result as :func:`kalman_filter_d`."""
    mt = _rl.mtimes
    pp, smpl = Y.shape
    z = np.asarray(z, int)
    a = np.asarray(a, float)
    Pinf, Pstar = np.asarray(Pinf, float), np.asarray(Pstar, float)
    dlik = np.zeros(smpl)
    missing = data_index is not None
    qvec = np.ndim(QQ) == 3
    QQv = QQ
    t = s = 0
    while t < smpl and _rl.rank(Pinf if missing else Pinf[np.ix_(z, z)], diffuse_kalman_tol):
        s = t + 1
        if qvec:
            QQ = QQv[:, :, t + 1]
        if missing:
            d = data_index[t]
            if len(d) == 0:
                a = mt(T, a[:, None]).ravel()
                Pstar = mt(mt(T, Pstar), T, tb=True) + QQ
                Pinf = mt(mt(T, Pinf), T, tb=True)
                t += 1
                continue
            zt, Ht = z[d], H[np.ix_(d, d)]
            v = Y[d, t] - a[zt]
        else:
            zt, Ht = z, H
            v = Y[:, t] - a[zt]
        k = len(zt)
        Finf = Pinf[np.ix_(zt, zt)]
        rc, dt, iF = _ola.inv_det_rcond(Finf, True, True)
        if rc < diffuse_kalman_tol:
            if not np.all(np.abs(Finf) < diffuse_kalman_tol):
                return np.inf, dlik[:s], a, Pstar
            Fstar = Pstar[np.ix_(zt, zt)] + Ht
            rc2, dF, iFstar = _ola.inv_det_rcond(Fstar, True, True)
            if rc2 < kalman_tol:
                return np.inf, dlik[:s], a, Pstar
            Kstar = mt(Pstar[:, zt], iFstar)
            q = mt(mt(v[None, :], iFstar), v[:, None])[0, 0]
            dlik[t] = _clog(dF) + q + k * LOG2PI
            Pinf = mt(mt(T, Pinf), T, tb=True)
            Pstar = mt(mt(T, Pstar - mt(Pstar[:, zt], Kstar, tb=True)), T, tb=True) + QQ
            a = mt(T, (a + mt(Kstar, v[:, None]).ravel())[:, None]).ravel()
        else:
            dlik[t] = _clog(dt) + k * LOG2PI
            iFinf = iF
            Kinf = mt(Pinf[:, zt], iFinf)
            Fstar = Pstar[np.ix_(zt, zt)] + Ht
            Kstar = mt(Pstar[:, zt] - mt(Kinf, Fstar), iFinf)
            Pstar = mt(mt(T, (Pstar - mt(Pstar[:, zt], Kinf, tb=True)) - mt(Pinf[:, zt], Kstar, tb=True)), T, tb=True) + QQ
            Pinf = mt(mt(T, Pinf - mt(Pinf[:, zt], Kinf, tb=True)), T, tb=True)
            a = mt(T, (a + mt(Kinf, v[:, None]).ravel())[:, None]).ravel()
        t += 1
    if t >= smpl:
        return np.nan, dlik, a, Pstar
    dlik = 0.5 * dlik[:s]
    return _seqsum(dlik[presample:]), dlik, a, Pstar


def kalman_filter_d(Y, a, Pinf, Pstar, T, QQ, H, z, kalman_tol=1e-10, diffuse_kalman_tol=1e-6,
                    presample=0, data_index=None):
    """Diffuse stage of the filter (``kalman_filter_d.m`` / ``missing_observations_kalman_filter_d.m``).

    Returns ``(dLIK, dlik, a, Pstar)``: minus the log likelihood of the diffuse periods (after the
    presample), the per-period values, and the predicted state and covariance for the first
    non-diffuse period. ``dLIK`` is ``inf`` if a singularity stops the filter and ``nan`` if the
    diffuse stage never ends.  In Octave mode the m-files' operations (:func:`_kalman_filter_d_octave`).
    """
    if _rl.exact() and np.isfinite(Pinf).all() and np.isfinite(Pstar).all():
        return _kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, H, z, kalman_tol, diffuse_kalman_tol, presample,
                                       data_index)
    pp, smpl = Y.shape
    z = np.asarray(z, int)
    Tt = T.T
    dlik = np.zeros(smpl)
    missing = data_index is not None
    t = s = 0

    def diffuse_rank(M):
        if M.size == 0:
            return 0
        return int(np.sum(np.linalg.svd(M, compute_uv=False) > diffuse_kalman_tol))

    qvec = np.ndim(QQ) == 3
    QQv = QQ
    while t < smpl and diffuse_rank(Pinf if missing else Pinf[np.ix_(z, z)]):
        s = t + 1
        if qvec:
            QQ = QQv[:, :, t + 1]
        if missing:
            d = data_index[t]
            if len(d) == 0:
                a = T @ a
                Pstar = T @ Pstar @ Tt + QQ
                Pinf = T @ Pinf @ Tt
                t += 1
                continue
            zt, Ht = z[d], H[np.ix_(d, d)]
            v = Y[d, t] - a[zt]
        else:
            zt, Ht = z, H
            v = Y[:, t] - a[zt]
        const = len(zt) * LOG2PI
        Finf = Pinf[np.ix_(zt, zt)]
        if _rcond(Finf) < diffuse_kalman_tol:
            if not np.all(np.abs(Finf) < diffuse_kalman_tol):
                return np.inf, dlik[:s], a, Pstar
            Fstar = Pstar[np.ix_(zt, zt)] + Ht
            if _rcond(Fstar) < kalman_tol:
                return np.inf, dlik[:s], a, Pstar
            iFstar = np.linalg.inv(Fstar)
            Kstar = Pstar[:, zt] @ iFstar
            dlik[t] = np.log(np.linalg.det(Fstar)) + v @ iFstar @ v + const
            Pinf = T @ Pinf @ Tt
            Pstar = T @ (Pstar - Pstar[:, zt] @ Kstar.T) @ Tt + QQ
            a = T @ (a + Kstar @ v)
        else:
            dlik[t] = np.log(np.linalg.det(Finf)) + const
            iFinf = np.linalg.inv(Finf)
            Kinf = Pinf[:, zt] @ iFinf
            Fstar = Pstar[np.ix_(zt, zt)] + Ht
            Kstar = (Pstar[:, zt] - Kinf @ Fstar) @ iFinf
            Pstar = T @ (Pstar - Pstar[:, zt] @ Kinf.T - Pinf[:, zt] @ Kstar.T) @ Tt + QQ
            Pinf = T @ (Pinf - Pinf[:, zt] @ Kinf.T) @ Tt
            a = T @ (a + Kinf @ v)
        t += 1
    if t >= smpl:
        return np.nan, dlik, a, Pstar
    dlik = 0.5 * dlik[:s]
    return float(np.sum(dlik[presample:])), dlik, a, Pstar


def univariate_kalman_filter(Y, a, P, T, QQ, Hdiag, Z, kalman_tol=1e-10, riccati_tol=1e-6, presample=0,
                             diffuse_periods=0, data_index=None, no_more_missing=0, return_lik=False, lik_matrix=False):
    """Univariate (sequential) Kalman filter, ``univariate_kalman_filter.m`` and
    ``univariate_kalman_filter_ss.m``. ``Z`` is the (n_obs, n_states) measurement matrix and
    ``Hdiag`` the vector of measurement-error variances (the errors must be uncorrelated).
    Observations whose forecast-error variance is below ``kalman_tol`` are skipped.
    Returns minus the log likelihood (``nan`` if a variance is negative)."""
    pp, smpl = Y.shape
    mm = T.shape[0]
    Tt = T.T
    mm_ = _mm_octave if _rl.exact() else _mm_numpy       # T*a, T*P*T': Octave's products in Octave mode
    start = presample - diffuse_periods if presample > diffuse_periods else 0
    # the recursion below, compiled (_ckernels/kalman.c), bit for bit
    res = _ckernel.univariate_filter(Y, a, P, T, QQ, Hdiag, Z, kalman_tol, riccati_tol, data_index, no_more_missing, _rl.exact(),
                                     LOG2PI)
    if res is not None:
        if res[0]:
            return (np.nan, res[1]) if return_lik else np.nan
        return _univariate_likelihood(res[1], start, return_lik, lik_matrix)
    lik = np.zeros((smpl, pp))
    K = np.full((mm, pp), np.nan)
    oldK = np.inf
    notsteady = True
    full = np.arange(pp)
    t = 0
    qvec = np.ndim(QQ) == 3
    QQv = QQ
    while notsteady and t < smpl:
        if qvec:
            QQ = QQv[:, :, t + 1]
        d = full if data_index is None else data_index[t]
        P = (P + P.T) / 2
        for i, di in enumerate(d):
            Zi = Z[di]
            err = Y[di, t] - Zi @ a
            PZ = P @ Zi
            Fi = Zi @ PZ + Hdiag[di]
            if Fi > kalman_tol:
                Ki = PZ / Fi
                if t >= no_more_missing:
                    K[:, i] = Ki
                lik[t, i] = _clog(Fi) + err * err / Fi + LOG2PI
                a = a + Ki * err
                P = P - np.outer(PZ, Ki)
                P = (P + P.T) / 2
            elif Fi < 0:
                return (np.nan, lik) if return_lik else np.nan
        a = mm_(T, a)
        P = mm_(mm_(T, P), Tt) + QQ
        if t >= no_more_missing and not qvec:
            diff = np.abs(K.ravel() - oldK)
            notsteady = bool(np.nanmax(diff) > riccati_tol) if not np.all(np.isnan(diff)) else False
            oldK = K.ravel().copy()
        t += 1
    if t < smpl:                                  # the covariance matrix has converged
        for s in range(t, smpl):
            PP = P
            for i in range(pp):
                Zi = Z[i]
                err = Y[i, s] - Zi @ a
                PPZ = PP @ Zi
                Fi = Zi @ PPZ + Hdiag[i]
                if Fi > kalman_tol:
                    Ki = PPZ / Fi
                    a = a + Ki * err
                    PP = PP - np.outer(PPZ, Ki)
                    lik[s, i] = _clog(Fi) + err * err / Fi + LOG2PI
                # univariate_kalman_filter_ss.m skips an observation with Fi <= kalman_tol, a negative Fi included (only the
                # time-varying part, univariate_kalman_filter.m, returns NaN for a negative variance)
            a = mm_(T, a)
    return _univariate_likelihood(lik, start, return_lik, lik_matrix)


def _univariate_likelihood(lik, start, return_lik, lik_matrix):
    """The likelihood of :func:`univariate_kalman_filter` from the terms of the observations."""
    smpl = lik.shape[0]
    lik *= 0.5
    # sum(sum(lik)): the column sums (periods in order), then their sum (variables in order)
    LIK = _seqsum(np.cumsum(lik[start:], axis=0)[-1]) if smpl > start else 0.0
    if return_lik:
        return LIK, (lik if lik_matrix else lik.sum(axis=1))      # lik_matrix: one column per observed variable, as Dynare's lik
    return LIK


def univariate_kalman_filter_d(Y, a, Pinf, Pstar, T, QQ, Hdiag, Z, kalman_tol=1e-10,
                               diffuse_kalman_tol=1e-6, presample=0, data_index=None, lik_matrix=False):
    """Diffuse stage of the univariate filter (``univariate_kalman_filter_d.m``).
    Returns ``(dLIK, dlik, a, Pstar)`` like :func:`kalman_filter_d`: ``dlik`` has one density per diffuse period (the sum over
    the observed variables). With ``lik_matrix`` it is Dynare's second output, ``llik``: one column per *variable* (the density
    of observation ``Y[i, t]`` is in column ``i``, where the univariate filter after the diffuse stage puts the j-th observed
    variable of a period in column j), halved, ``s`` rows."""
    if _rl.exact():
        return _univariate_kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, Hdiag, Z, kalman_tol, diffuse_kalman_tol, presample,
                                                  data_index, lik_matrix)
    pp, smpl = Y.shape
    Tt = T.T
    dlik = np.zeros(smpl)
    llik = np.zeros((smpl, pp))
    full = np.arange(pp)

    def rank(M):
        return int(np.sum(np.linalg.svd(M, compute_uv=False) > diffuse_kalman_tol)) if M.size else 0

    new_rank = rank(Pinf)
    t = s = 0
    qvec = np.ndim(QQ) == 3
    QQv = QQ
    while new_rank and t < smpl:
        s = t + 1
        if qvec:
            QQ = QQv[:, :, t + 1]
        d = full if data_index is None else data_index[t]
        for di in d:
            Zi = Z[di]
            err = Y[di, t] - Zi @ a
            Fstar = Zi @ Pstar @ Zi + Hdiag[di]
            Finf = Zi @ Pinf @ Zi
            Kstar = Pstar @ Zi
            if Finf > diffuse_kalman_tol and new_rank:
                Kinf = Pinf @ Zi
                Kinf_Finf = Kinf / Finf
                a = a + Kinf_Finf * err
                Pstar = (Pstar + np.outer(Kinf, Kinf_Finf) * (Fstar / Finf) - np.outer(Kstar, Kinf_Finf)
                         - np.outer(Kinf_Finf, Kstar))
                Pinf = Pinf - np.outer(Kinf, Kinf_Finf)
                llik[t, di] = np.log(Finf) + LOG2PI
                dlik[t] += llik[t, di]
            elif Fstar > kalman_tol:
                llik[t, di] = np.log(Fstar) + err * err / Fstar + LOG2PI
                dlik[t] += llik[t, di]
                a = a + Kstar * (err / Fstar)
                Pstar = Pstar - np.outer(Kstar, Kstar) / Fstar
            elif Fstar < 0 or Finf < 0:
                return np.nan, dlik[:s], a, Pstar
        a = T @ a
        Pstar = T @ Pstar @ Tt + QQ
        Pinf = T @ Pinf @ Tt
        if new_rank:
            new_rank = rank(Z @ Pinf @ Z.T)
        t += 1
    if t >= smpl:
        return np.nan, dlik, a, Pstar
    dlik = 0.5 * dlik[:s]
    return float(np.sum(dlik[presample:])), (0.5 * llik[:s] if lik_matrix else dlik), a, Pstar


def _univariate_kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, Hdiag, Z, kalman_tol, diffuse_kalman_tol, presample, data_index,
                                       lik_matrix):
    """univariate_kalman_filter_d.m statement for statement with Octave's operations (reference BLAS products in the m-file's
    association order, ``rank`` by ``dgesvd``, the C library's log, sequential sums)."""
    mt = _rl.mtimes
    pp, smpl = Y.shape
    a = np.asarray(a, float).reshape(-1, 1)
    Pinf, Pstar, T, Z = (np.asarray(x, float) for x in (Pinf, Pstar, T, Z))
    dlik = np.zeros(smpl)
    llik = np.zeros((smpl, pp))
    full = np.arange(pp)
    new_rank = _rl.rank(Pinf, diffuse_kalman_tol)
    t = s = 0
    qvec = np.ndim(QQ) == 3
    QQv = QQ
    while new_rank and t < smpl:
        s = t + 1
        if qvec:
            QQ = QQv[:, :, t + 1]
        d = full if data_index is None else data_index[t]
        for di in d:
            Zi = Z[di:di + 1, :]                                   # 1 x m
            err = float(Y[di, t] - mt(Zi, a)[0, 0])
            Fstar = float(mt(mt(Zi, Pstar), Zi, tb=True)[0, 0]) + Hdiag[di]
            Finf = float(mt(mt(Zi, Pinf), Zi, tb=True)[0, 0])
            Kstar = mt(Pstar, Zi, tb=True)                          # m x 1
            if Finf > diffuse_kalman_tol and new_rank:
                Kinf = mt(Pinf, Zi, tb=True)
                Kinf_Finf = Kinf / Finf
                a = a + Kinf_Finf * err
                Pstar = (Pstar + mt(Kinf, Kinf_Finf.T * (Fstar / Finf)) - mt(Kstar, Kinf_Finf, tb=True)
                         - mt(Kinf_Finf, Kstar, tb=True))
                Pinf = Pinf - mt(Kinf, Kinf_Finf, tb=True)
                llik[t, di] = _clog(Finf) + LOG2PI
                dlik[t] = dlik[t] + llik[t, di]
            elif Fstar > kalman_tol:
                llik[t, di] = _clog(Fstar) + (err * err / Fstar) + LOG2PI
                dlik[t] = dlik[t] + llik[t, di]
                a = a + Kstar * (err / Fstar)
                Pstar = Pstar - mt(Kstar, Kstar.T / Fstar)
            elif Fstar < 0 or Finf < 0:
                return np.nan, dlik[:s], a.ravel(), Pstar
        a = mt(T, a)
        Pstar = mt(mt(T, Pstar), T, tb=True) + QQ
        Pinf = mt(mt(T, Pinf), T, tb=True)
        if new_rank:
            new_rank = _rl.rank(mt(mt(Z, Pinf), Z, tb=True), diffuse_kalman_tol)
        t += 1
    if t >= smpl:
        return np.nan, dlik, a.ravel(), Pstar
    dlik = 0.5 * dlik[:s]
    llik = 0.5 * llik[:s]
    return _seqsum(dlik[presample:]), (llik if lik_matrix else dlik), a.ravel(), Pstar


def kalman_smoother(Y, a, P, T, R, Q, H, z, data_index=None):
    """Kalman filter and fixed-interval smoother for the stationary case.

    Returns a dict with smoothed states ``alpha`` (n_states, periods), smoothed structural shocks
    ``eps`` (n_shocks, periods), smoothed measurement errors ``eta``, updated states ``a_upd``
    (E[a_t | y_1..t]) and the one-step-ahead predictions ``a_pred``. Recursions of Durbin and
    Koopman (2012, section 4.5), with Dynare's timing: the shock dated t enters the state dated t.
    """
    pp, smpl = Y.shape
    mm = T.shape[0]
    z = np.asarray(z, int)
    QQ = R @ Q @ R.T
    a_pred = np.zeros((mm, smpl + 1))
    a_upd = np.zeros((mm, smpl))
    P_pred = np.zeros((mm, mm, smpl + 1))
    vs, iFs, Ks, idx = [], [], [], []
    a_pred[:, 0], P_pred[:, :, 0] = a, P
    for t in range(smpl):
        d = np.arange(pp) if data_index is None else np.asarray(data_index[t], int)
        zt = z[d]
        a, P = a_pred[:, t], P_pred[:, :, t]
        if len(d):
            v = Y[d, t] - a[zt]
            iF = np.linalg.inv(P[np.ix_(zt, zt)] + H[np.ix_(d, d)])
            K = P[:, zt] @ iF
            au = a + K @ v
            Pu = P - K @ P[zt, :]
        else:
            v, iF, K, au, Pu = np.zeros(0), np.zeros((0, 0)), np.zeros((mm, 0)), a, P
        vs.append(v); iFs.append(iF); Ks.append(K); idx.append((d, zt))
        a_upd[:, t] = au
        a_pred[:, t + 1] = T @ au
        P_pred[:, :, t + 1] = T @ Pu @ T.T + QQ
    alpha = np.zeros((mm, smpl))
    eps = np.zeros((Q.shape[0], smpl))
    eta = np.full((pp, smpl), np.nan)            # NaN where the observation is missing, as Dynare
    r = np.zeros(mm)
    QRt = Q @ R.T
    for t in range(smpl - 1, -1, -1):
        d, zt = idx[t]
        L = T - (T @ Ks[t]) @ np.eye(mm)[zt, :] if len(d) else T
        u = iFs[t] @ vs[t]
        rz = np.zeros(mm)
        if len(d):
            rz[zt] = u
            eta[d, t] = H[np.ix_(d, d)] @ (u - (T @ Ks[t]).T @ r)
        r = rz + L.T @ r                         # r_{t-1}
        eps[:, t] = QRt @ r                      # shocks dated t enter a_t: E[eps_t | Y] = Q R' r_{t-1}
        alpha[:, t] = a_pred[:, t] + P_pred[:, :, t] @ r
    return {"alpha": alpha, "eps": eps, "eta": eta, "a_upd": a_upd, "a_pred": a_pred[:, :smpl]}
