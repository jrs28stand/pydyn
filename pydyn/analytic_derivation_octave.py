# This file is part of pydyn.
#
# It is a Python port of matlab/+identification/get_perturbation_params_derivs.m (order 1, analytic_derivation_mode 0),
# matlab/matrix_solver/{sylvester3, sylvester3a}.m, the analytic-derivation part of matlab/estimation/dsge_likelihood.m
# (compute_analytic_derivation_info) and matlab/kalman/likelihood/{kalman_filter, kalman_filter_ss, computeDLIK,
# univariate_kalman_filter, univariate_kalman_filter_ss, univariate_computeDLIK, univariate_computeDstate}.m from Dynare 7.2
# (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The analytic score of the likelihood as Octave computes it (Octave mode, :func:`pydyn.reflapack.exact`).

:mod:`pydyn.params_derivs` and :mod:`pydyn.analytic_derivation` compute the same derivatives by other routes (complex-step
derivatives of the model, a Kronecker-product Sylvester solve, vectorised filters): equal to Dynare's up to rounding.  This
module follows Dynare statement for statement with Octave's operators, so that the score is Octave's bit for bit:

* the derivatives of the model with respect to the parameters are those the preprocessor writes
  (``static_params_derivs`` ``rp``, ``dynamic_params_derivs`` ``g1p``; read from its JSON output ``params_derivs.json`` and
  ``static_params_derivs.json``, evaluated on scalars as Octave evaluates the generated files);
* ``dys = -g1_static\\rp_static`` with Octave's sparse solver (:func:`pydyn.reflapack.sparse_mldivide`: UMFPACK, banded or
  triangular solvers as Octave's ``MatrixType`` selects);
* ``dghx`` by ``sylvester3`` (real Schur form of ``ghx``, Octave 8's ``qz``: ``dggbal`` 'P', QR of ``B``, ``dgghrd``,
  ``dhgeqz``, ``dggbak``) and the fixed-point refinement ``sylvester3a``;
* every product with the reference BLAS (:func:`pydyn.reflapack.mtimes`, compound ``A*B'`` as ``dgemm('N','T')``), every
  ``\\`` and ``inv`` as Octave's;
* the Kalman filter recursions of ``kalman_filter.m``/``computeDLIK.m`` (and ``kalman_filter_ss.m``: Dynare halves the score
  of the time-varying part before adding that of the steady-state part) and of the univariate filters.

Order 1 with ``analytic_derivation_mode = 0`` or -2, and for method_of_moments the first derivatives at order 2
(:func:`second_order_derivatives`), are ported; :func:`available` says whether a model qualifies (the caller
uses the general routines otherwise).
"""
from __future__ import annotations

import ctypes
import json
import re

import numpy as np

from . import _ckernel
from . import reflapack as _rl
from .expr import Translator, safe_name, temp_name     # noqa: F401  (Translator: type of the model's translators)


# ---------------------------------------------------------------------------------------------------- operations
# Octave mode (pydyn.reflapack.exact()): Octave's operators (reference BLAS/LAPACK, Octave's solvers); otherwise numpy/scipy (the
# default path, used for the analytic Hessian Dynare computes with analytic_derivation: the same formulas, rounding apart).
def _mt(A, B, ta=False, tb=False, same=False):
    if _rl.exact():
        return _rl.mtimes(A, B, ta=ta, tb=tb, same=same)
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if A.ndim < 2:
        A = A.reshape(1, -1) if A.ndim == 1 else A.reshape(1, 1)
    if B.ndim < 2:
        B = B.reshape(-1, 1) if B.ndim == 1 else B.reshape(1, 1)
    Ae = A.T if ta else A
    Be = B.T if tb else B
    if A.size == 1 or B.size == 1:
        return Ae * Be
    return Ae @ Be


def _mldiv(A, B):
    if _rl.exact():
        return _rl.mldivide(A, B)
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if A.size == 1:
        return B / A.ravel()[0]
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]


def _inv(A):
    if _rl.exact():
        return _rl.inv(A)
    try:
        return np.linalg.inv(np.asarray(A, float))
    except np.linalg.LinAlgError:
        return np.full(np.shape(A), np.inf)


def _schur(A):
    if _rl.exact():
        return _rl.schur(A)
    from scipy import linalg
    T, U = linalg.schur(np.asarray(A, float), output="real")
    return U, T


def _qz(A, B):
    if _rl.exact():
        return qz_octave8(A, B)
    from scipy import linalg
    AA, BB, Q, Z = linalg.qz(np.asarray(A, float), np.asarray(B, float), output="real")
    return AA, BB, Q.T, Z


def _spsolve(S, B):
    """``S \\ B`` of a sparse matrix (Octave mode: Octave's MatrixType-dependent solvers); None where it is singular."""
    if _rl.exact():
        return _rl.sparse_mldivide(S, B)
    A = S.toarray() if hasattr(S, "toarray") else np.asarray(S, float)
    try:
        return np.linalg.solve(A, np.asarray(B, float))
    except np.linalg.LinAlgError:
        return None


def _lyap(T, b, qz, ct):
    from . import kalman
    if _rl.exact():
        return kalman.lyapunov_symm_octave(T, b, qz, ct)
    return kalman.lyapunov_symm(T, b, qz, ct)


class NotPorted(RuntimeError):
    """The Octave-exact path does not cover this case (the caller falls back to the general routines)."""


# ---------------------------------------------------------------------------------------------------- generated derivatives
def _read_json(path):
    """A params-derivatives JSON file of the preprocessor as ``[(key, value), ...]`` of its top block.  Dynare 7.2 writes one
    ``temporary_terms_all`` (and ``external_functions_temporary_terms_all``) list per derivative group, without the comma
    between a list and the next key, and empty elements where a group has no temporary terms: both are repaired here
    (duplicate keys kept in order)."""
    text = path.read_text()
    text = re.sub(r'\]\s*"', '], "', text)
    text = re.sub(r",\s*(?=[,\]}])", "", text)             # empty sections: "[], , ..." (no temporary terms)
    text = re.sub(r"([\[{])\s*,", r"\1", text)
    pairs = json.loads(text, object_pairs_hook=lambda p: p)
    return pairs[0][1]


def _compile(model, block, tr, name, groups):
    """Source of a function ``name(y, x, params, ss)`` returning, for each requested group, the list of entry values."""
    from . import external
    keys = [k for k, _ in block]
    if any(k.startswith("external_functions") and v for k, v in block):
        raise NotPorted("external functions in the parameter derivatives")
    temps = [d for k, v in block if k.startswith("temporary_terms") for d in v]
    # ss_param_deriv(i,j): derivative of a steady-state value that STEADY_STATE() brings in.  Terms with ss_param_2nd_deriv belong to
    # the second derivatives with respect to the parameters only
    ssd = set()

    def text(e):
        def name(m):
            ssd.add((int(m[1]), int(m[2])))
            return f"ssd_{m[1]}_{m[2]}"
        return re.sub(r"ss_param_deriv\((\d+),(\d+)\)", name, e)
    second = set()
    kept = []
    for d in temps:
        e = dict(d)
        if "ss_param_2nd_deriv" in e["value"] or second & set(re.findall(r"\w+", e["value"])):
            second.add(e["temporary_term"])
        else:
            kept.append(d)
    temps = [[(k, text(v) if k == "value" else v) for k, v in d] for d in kept]
    tr.temps = {dict(d)["temporary_term"] for d in temps} | external.term_names(dict(block)) | {f"ssd_{i}_{j}" for i, j in ssd}
    lines = [f"def {name}(y, x, params, ss, dys=None):", ""]
    for k, v in block:
        if k == "model_local_variables":
            for d in v:
                d = dict(d)
                lines.append(f"    {safe_name(d.get('variable', d.get('name')))} = {tr(d['value'])}")
    for d in temps:
        d = dict(d)
        lines.append(f"    {temp_name(d['temporary_term'])} = {tr(d['value'])}")
    out = []
    meta = {}
    blk = dict(block)
    for g in groups:
        entries = [dict(e) for e in dict(blk[g])["entries"]] if g in keys else []
        exprs = [text(e["val"]) for e in entries]
        if any("ss_param_2nd_deriv" in e or second & set(re.findall(r"\w+", e)) for e in exprs):
            raise NotPorted("second derivatives of STEADY_STATE() with respect to the parameters")
        tr.temps |= {f"ssd_{i}_{j}" for i, j in ssd}
        vals = [tr(e) for e in exprs]
        lines.append(f"    _g_{g} = [" + ", ".join(vals) + "]")
        out.append(f"_g_{g}")
        meta[g] = entries
    lines[1] = "    " + ("; ".join(f"{temp_name(f'ssd_{i}_{j}')} = dys[{i - 1}][{j - 1}]" for i, j in sorted(ssd)) or "pass")
    lines.append("    return [" + ", ".join(out) + "]\n")
    return "\n".join(lines), meta


def _fns(model):
    """The compiled ``rp`` of the static model and ``rp``/``g1p`` of the dynamic model (cached on the model)."""
    cached = model.__dict__.get("_octave_params_derivs")
    if cached is not None:
        if isinstance(cached, Exception):
            raise cached
        return cached
    try:
        jd = model.json_dir
        sta = _read_json(jd / "static_params_derivs.json")
        dyn = _read_json(jd / "params_derivs.json")
        src_s, meta_s = _compile(model, sta, model._tr_static(), "static_params_derivs", ["deriv_wrt_params"])
        src_d, meta_d = _compile(model, dyn, model._tr_dynamic(), "dynamic_params_derivs", ["deriv_jacobian_wrt_params"])
        ns = dict(model._ff)
        exec(compile(src_s + "\n" + src_d, f"<pydyn-params-derivs:{jd}>", "exec"), ns)  # noqa: S102 - generated from the model
        res = dict(static=ns["static_params_derivs"], dynamic=ns["dynamic_params_derivs"],
                   rp_entries=meta_s["deriv_wrt_params"], g1p_entries=meta_d["deriv_jacobian_wrt_params"])
    except (OSError, ValueError, KeyError, IndexError, NotPorted) as exc:
        err = exc if isinstance(exc, NotPorted) else NotPorted(f"parameter derivatives of the preprocessor unreadable ({exc})")
        model.__dict__["_octave_params_derivs"] = err
        raise err from None
    model.__dict__["_octave_params_derivs"] = res
    return res


def _fns2(model):
    """The second-order parameter derivatives the preprocessor writes (``static_params_derivs``: ``g1p``, ``rpp``;
    ``dynamic_params_derivs``: ``g1pp``, ``g2p``), compiled on first use (the analytic Hessian)."""
    cached = model.__dict__.get("_octave_params_derivs2")
    if cached is not None:
        if isinstance(cached, Exception):
            raise cached
        return cached
    _fns(model)
    try:
        jd = model.json_dir
        sta = _read_json(jd / "static_params_derivs.json")
        dyn = _read_json(jd / "params_derivs.json")
        if re.search(r"(?i)ss_param_deriv", json.dumps(dyn)):
            raise NotPorted("the model uses STEADY_STATE(): the second derivatives of dys are not ported")
        src_s, meta_s = _compile(model, sta, model._tr_static(), "static_params_derivs2",
                                 ["deriv_jacobian_wrt_params", "second_deriv_residuals_wrt_params"])
        src_d, meta_d = _compile(model, dyn, model._tr_dynamic(), "dynamic_params_derivs2",
                                 ["second_deriv_jacobian_wrt_params", "derivative_hessian_wrt_params"])
        ns = dict(model._ff)
        exec(compile(src_s + "\n" + src_d, f"<pydyn-params-derivs2:{jd}>", "exec"), ns)  # noqa: S102 - generated from the model
        res = dict(static=ns["static_params_derivs2"], dynamic=ns["dynamic_params_derivs2"],
                   g1p_static_entries=meta_s["deriv_jacobian_wrt_params"],
                   rpp_entries=meta_s["second_deriv_residuals_wrt_params"],
                   g1pp_entries=meta_d["second_deriv_jacobian_wrt_params"], g2p_entries=meta_d["derivative_hessian_wrt_params"])
    except (OSError, ValueError, KeyError, IndexError, NotPorted) as exc:
        err = exc if isinstance(exc, NotPorted) else NotPorted(f"second parameter derivatives of the preprocessor unreadable ({exc})")
        model.__dict__["_octave_params_derivs2"] = err
        raise err from None
    model.__dict__["_octave_params_derivs2"] = res
    return res


def _fn_g2p(model):
    """``g2p`` of ``dynamic_params_derivs`` (order 2), compiled on first use: ``(function, entries)``."""
    kept = model.__dict__.get("_octave_g2p")
    if kept is None:
        try:
            src, meta = _compile(model, _read_json(model.json_dir / "params_derivs.json"), model._tr_dynamic(), "dynamic_g2p",
                                 ["derivative_hessian_wrt_params"])
        except (OSError, ValueError, KeyError, IndexError) as exc:
            raise NotPorted(f"parameter derivatives of the preprocessor unreadable ({exc})") from None
        ns = dict(model._ff)
        exec(compile(src, f"<pydyn-params-derivs-g2p:{model.json_dir}>", "exec"), ns)  # noqa: S102 - generated from the model
        kept = model.__dict__["_octave_g2p"] = ns["dynamic_g2p"], meta["derivative_hessian_wrt_params"]
    return kept


def _scalar_values(fn, y, x, params, ss, dys=None):
    """Values of a generated function on Python floats (Octave's scalar arithmetic: the C library's functions)."""
    with np.errstate(all="ignore"):
        return fn(np.asarray(y, float).tolist(), np.asarray(x, float).tolist(), np.asarray(params, float).tolist(),
                  None if ss is None else np.asarray(ss, float).tolist(), None if dys is None else np.asarray(dys, float).tolist())


def available(model):
    """Whether the model qualifies for the Octave-exact derivatives (reasons in the exception otherwise)."""
    info = getattr(model, "info", {}) or {}
    if info.get("maximum_endo_lag", 1) < 1 or info.get("maximum_endo_lead", 1) < 1:
        raise NotPorted("purely forward or backward models (the lead_lag_incidence of Dynare has fewer rows)")
    if model.n_exo_det:
        raise NotPorted("deterministic exogenous variables")
    if getattr(model, "max_deriv_order", 1) < 2:
        raise NotPorted("the preprocessor wrote no second derivatives of the dynamic model")
    _fns(model)
    return True


# ---------------------------------------------------------------------------------------------------- Octave's qz and sylvester3
def _qr(A):
    """``[Q, R] = qr (A)`` of a square matrix (Octave's ``math::qr``: ``dgeqrf`` and ``dorgqr`` with workspace queries)."""
    lap = _rl._LIBS[1]
    n = A.shape[0]
    af = _rl._f(A)
    tau = np.zeros(max(1, n))
    info = _rl._c_int(0)
    wq = np.zeros(1)
    lap.dgeqrf_(_rl._i(n), _rl._i(n), _rl._ptr(af), _rl._i(max(1, n)), _rl._ptr(tau), _rl._ptr(wq), _rl._i(-1),
                ctypes.byref(info))
    work = np.zeros(max(1, int(wq[0])))
    lap.dgeqrf_(_rl._i(n), _rl._i(n), _rl._ptr(af), _rl._i(max(1, n)), _rl._ptr(tau), _rl._ptr(work), _rl._i(len(work)),
                ctypes.byref(info))
    R = np.triu(af)
    q = _rl._f(af)
    lap.dorgqr_(_rl._i(n), _rl._i(n), _rl._i(n), _rl._ptr(q), _rl._i(max(1, n)), _rl._ptr(tau), _rl._ptr(wq), _rl._i(-1),
                ctypes.byref(info))
    work = np.zeros(max(1, int(wq[0])))
    lap.dorgqr_(_rl._i(n), _rl._i(n), _rl._i(n), _rl._ptr(q), _rl._i(max(1, n)), _rl._ptr(tau), _rl._ptr(work),
                _rl._i(len(work)), ctypes.byref(info))
    return np.array(q), R


def qz_octave8(A, B):
    """``[AA, BB, Q, Z] = qz (A, B)`` of Octave 8 (real QZ): ``dggbal`` with job 'P', ``[q, r] = qr (B)``, ``A = q'*A``,
    ``dgghrd`` and ``dhgeqz`` ('S', Q and Z accumulated from ``q`` and the identity), ``dggbak`` on Q and Z; Q is returned
    transposed (``Q*A*Z = AA``)."""
    lap = _rl._LIBS[1]
    n = A.shape[0]
    aa, bb = _rl._f(A), _rl._f(B)
    ilo, ihi, info = _rl._c_int(0), _rl._c_int(0), _rl._c_int(0)
    lscale, rscale, work = np.zeros(n), np.zeros(n), np.zeros(max(1, 6 * n))
    I_ = _rl._i
    lap.dggbal_(_rl._ch("P"), I_(n), _rl._ptr(aa), I_(n), _rl._ptr(bb), I_(n), ctypes.byref(ilo), ctypes.byref(ihi),
                _rl._ptr(lscale), _rl._ptr(rscale), _rl._ptr(work), ctypes.byref(info), _rl._ONE)
    q, r = _qr(bb)
    aa = _rl._f(_mt(np.ascontiguousarray(q.T), aa))
    bb = _rl._f(r)
    QQ = _rl._f(q)
    ZZ = np.array(np.eye(n), order="F")
    lap.dgghrd_(_rl._ch("V"), _rl._ch("V"), I_(n), ctypes.byref(ilo), ctypes.byref(ihi), _rl._ptr(aa), I_(n), _rl._ptr(bb),
                I_(n), _rl._ptr(QQ), I_(n), _rl._ptr(ZZ), I_(n), ctypes.byref(info), _rl._ONE, _rl._ONE)
    alphar, alphai, betar = np.zeros(n), np.zeros(n), np.zeros(n)
    work = np.zeros(max(1, n))
    lap.dhgeqz_(_rl._ch("S"), _rl._ch("V"), _rl._ch("V"), I_(n), ctypes.byref(ilo), ctypes.byref(ihi), _rl._ptr(aa), I_(n),
                _rl._ptr(bb), I_(n), _rl._ptr(alphar), _rl._ptr(alphai), _rl._ptr(betar), _rl._ptr(QQ), I_(n),
                _rl._ptr(ZZ), I_(n), _rl._ptr(work), I_(n), ctypes.byref(info), _rl._ONE, _rl._ONE, _rl._ONE)
    if info.value != 0:
        raise NotPorted(f"qz: dhgeqz failed (info {info.value})")
    lap.dggbak_(_rl._ch("P"), _rl._ch("L"), I_(n), ctypes.byref(ilo), ctypes.byref(ihi), _rl._ptr(lscale),
                _rl._ptr(rscale), I_(n), _rl._ptr(QQ), I_(n), ctypes.byref(info), _rl._ONE, _rl._ONE)
    lap.dggbak_(_rl._ch("P"), _rl._ch("R"), I_(n), ctypes.byref(ilo), ctypes.byref(ihi), _rl._ptr(lscale),
                _rl._ptr(rscale), I_(n), _rl._ptr(ZZ), I_(n), ctypes.byref(info), _rl._ONE, _rl._ONE)
    return np.array(aa), np.array(bb), np.array(QQ.T), np.array(ZZ)


def _squeeze_cols(X):
    """``squeeze`` of an n x 1 x p array as Octave gives it: n x p (n x 1 when p = 1)."""
    return X[:, 0, :]


def sylvester3(a, b, c, d):
    """``sylvester3.m``: ``a*x + b*x*c = d`` for each page of ``d`` (n x m x p), Octave < 9 branch (``qz`` without
    'real')."""
    n, m, p = a.shape[0], c.shape[0], d.shape[2]
    x = np.zeros((n, m, p))
    if n == 1:
        raise NotPorted("sylvester3 with a scalar a")
    if m == 1:
        for j in range(p):
            x[:, :, j] = _mldiv(a + c[0, 0] * b, d[:, :, j])
        return x
    u, t = _schur(c)
    aa, bb, qq, zz = _qz(a, b)
    d = d.copy()
    for j in range(p):
        d[:, :, j] = _mt(_mt(qq, d[:, :, j]), u)
    i = 1
    c_ = np.zeros((n, 1, p))
    c1 = np.zeros((n, 1, p))
    while i < m:
        if t[i, i - 1] == 0:
            if i == 1:
                c_ = np.zeros((n, 1, p))
            else:
                for j in range(p):
                    c_[:, :, j] = _mt(bb, _mt(x[:, :i - 1, j], t[:i - 1, i - 1:i]))
            x[:, i - 1, :] = _mldiv(aa + bb * t[i - 1, i - 1], _squeeze_cols(d[:, i - 1:i, :] - c_))
            i += 1
        else:
            if i == n:
                c_ = np.zeros((n, 1, p))
                c1 = np.zeros((n, 1, p))
            else:
                for j in range(p):
                    c_[:, :, j] = _mt(bb, _mt(x[:, :i - 1, j], t[:i - 1, i - 1:i]))
                    c1[:, :, j] = _mt(bb, _mt(x[:, :i - 1, j], t[:i - 1, i:i + 1]))
            bigmat = np.block([[aa + bb * t[i - 1, i - 1], bb * t[i, i - 1]], [bb * t[i - 1, i], aa + bb * t[i, i]]])
            rhs = np.concatenate([d[:, i - 1:i, :] - c_, d[:, i:i + 1, :] - c1], axis=0)
            z = _mldiv(bigmat, _squeeze_cols(rhs))
            x[:, i - 1, :] = z[:n, :]
            x[:, i, :] = z[n:, :]
            i += 2
    if i == m:
        for j in range(p):
            c_[:, :, j] = _mt(bb, _mt(x[:, :m - 1, j], t[:m - 1, m - 1:m]))
        aabbt = aa + bb * t[m - 1, m - 1]
        x[:, m - 1, :] = _mldiv(aabbt, _squeeze_cols(d[:, m - 1:m, :] - c_))
    for j in range(p):
        x[:, :, j] = _mt(_mt(zz, x[:, :, j]), u, tb=True)
    return x


def sylvester3a(x0, a, b, c, dd):
    """``sylvester3a.m``: fixed-point refinement of :func:`sylvester3`'s solution.  Returns ``(x0, flag)``."""
    a_1 = _inv(a)
    b = _mt(a_1, b)
    flag = 0
    x0 = x0.copy()
    for j in range(dd.shape[2]):
        d = _mt(a_1, dd[:, :, j])
        e = 1.0
        it = 1
        while e > 1e-8 and it < 500:
            x = d - _mt(_mt(b, x0[:, :, j]), c)
            diff = np.abs(x - x0[:, :, j])
            e = float(np.nanmax(diff)) if diff.size and not np.all(np.isnan(diff)) else float("nan")
            x0[:, :, j] = x
            it += 1
        if it == 500:
            flag = 1
    return x0, flag


# ---------------------------------------------------------------------------------------------------- get_perturbation_params_derivs
def perturbation_params_derivs(model, ys, params, ghx, ghu, Sigma_e, Correlation_matrix, indpmodel, indpstderr, indpcorr,
                               numerical=False):
    """``get_perturbation_params_derivs.m`` at order 1, ``analytic_derivation_mode = 0``, without ``d2flag``.  ``indp*`` are
    0-based (``indpcorr`` pairs); ``ghx``/``ghu`` Dynare's ``dr.ghx``/``dr.ghu`` (decision-rule order).  Returns a dict with
    ``dYss`` [endo x modparam] (DR order), ``dghx`` [endo x nspred x totparam], ``dghu``, ``dOm`` [endo x endo x totparam],
    ``dSigma_e``, Octave's page layout.  ``numerical=True`` is ``analytic_derivation_mode = -2``: ``dYss`` and ``dg1`` are
    two-sided finite differences of the steady state and of the dynamic Jacobian (``fjaco``, the steady-state file's parameter
    changes included), the rest follows as in mode 0."""
    from scipy import sparse as _sp
    from .perturbation import dr_ordering
    from .params_derivs import one_endogenous_stop
    one_endogenous_stop(model)
    F = _fns(model)
    n, nexo = model.n_endo, model.n_exo
    params = np.asarray(params, float)
    ys = np.asarray(ys, float)
    lli = np.asarray(model.lead_lag_incidence, int)               # n x 3, Dynare's numbers
    order_var, _, cnt = dr_ordering(lli)
    nstatic, npred, nboth = cnt["nstatic"], cnt["npred"], cnt["nboth"]
    nspred = npred + nboth
    nsfwrd = nboth + cnt["nfwrd"]
    param_nbr = len(params)
    indpmodel = np.asarray(indpmodel, int).ravel()
    indpstderr = np.asarray(indpstderr, int).ravel()
    indpcorr = np.asarray(indpcorr, int).reshape(-1, 2)
    modparam_nbr, stderrparam_nbr, corrparam_nbr = len(indpmodel), len(indpstderr), len(indpcorr)
    totparam_nbr = modparam_nbr + stderrparam_nbr + corrparam_nbr
    idx_states = nstatic + np.arange(nspred)
    yy0_nbr = nspred + n + nsfwrd
    yy0ex0_nbr = yy0_nbr + nexo
    lli_t = lli.T                                                 # 3 x n
    kyy0 = np.array([v for v in lli[order_var, :].T.ravel() if v != 0], int)    # nonzeros(lli(:,order_var)')
    klag, kcurr, klead = lli_t[0, order_var], lli_t[1, order_var], lli_t[2, order_var]
    flat = lli.T.ravel()                                          # legacy_idx: lli' (n x 3) in column-major order
    legacy = np.concatenate([flat - 1, yy0_nbr + np.arange(nexo)])  # 0-based legacy column of each new-layout column

    x = np.asarray(model.exo_steady(), float)
    # [g1_static, ...] = static_g1(ys, ...); rp_static = static_params_derivs(ys, ...); dys = -g1_static\rp_static
    g1_static = model.static_jac(ys, x, params)
    rp_vals = _scalar_values(F["static"], ys, x, params, None)[0]
    rp_static = np.zeros((g1_static.shape[0], param_nbr))
    for e, v in zip(F["rp_entries"], rp_vals):
        rp_static[e["eq"] - 1, e["param_col"] - 1] += v
    dys = _spsolve(_sp.csc_matrix(-g1_static), rp_static)
    if dys is None:
        raise NotPorted("the static Jacobian is singular for Octave's sparse solver (the Schur branch is not ported)")
    dys = np.asarray(dys, float)
    if np.any(np.isnan(dys)):
        raise NotPorted("NaN in the derivative of the steady state (the Schur branch is not ported)")
    y3n = np.tile(ys, 3)
    J = model.dynamic_jac(y3n, x, params, ys)
    g1 = _legacy_g1(J, flat, n, nexo)
    rows2, cols2, vals2 = model.dynamic_sparse_derivs(2, y3n, x, params, ys)
    g1p_vals = _scalar_values(F["dynamic"], y3n, x, params, ys, dys)[0]
    g1p = np.zeros((n, yy0ex0_nbr, param_nbr))
    for e, v in zip(F["g1p_entries"], g1p_vals):
        g1p[e["eq"] - 1, legacy[e["var_col"] - 1], e["param_col"] - 1] = v
    # dYss = dys(order_var, indpmodel); dyy0 = dys(I,:) with [I,~] = find(lli'): the dynamic variables in lli order
    I_ = np.array([k % n for k in np.flatnonzero(flat)], int)   # row (variable) of each nonzero of lli', column-major
    dyy0 = dys[I_, :]
    # dg1 part (2): g2 (legacy: columns var1*nvar + var2, both triangles) times dyy0, Octave's full*sparse product
    terms = {}
    for r_, (c1, c2), v in zip(rows2, cols2, vals2):
        l1, l2 = legacy[c1], legacy[c2]
        if v == 0:
            continue
        terms.setdefault((r_, l1, l2), v)
        if l1 != l2:
            terms.setdefault((r_, l2, l1), v)
    # Octave: [II, JJ] = ind2sub([nvar nvar], find(g2(j,:))) -> II = var2, JJ = var1 of the column var1*nvar + var2
    dg1 = np.zeros((n, yy0ex0_nbr, param_nbr))
    byrow = {}
    for (r_, l1, l2), v in terms.items():
        byrow.setdefault((r_, l2), []).append((l1, v))           # i = II = l2, summation over JJ = l1
    for (r_, i_), lst in byrow.items():
        lst = sorted(t for t in lst if t[0] < yy0_nbr)
        if not lst:
            continue
        for p_ in range(param_nbr):
            s = 0.0
            for jj, v in lst:
                w = dyy0[jj, p_]
                if w != 0.0:
                    s = s + v * w
            dg1[r_, i_, p_] = s
    dg1 = g1p + dg1
    dg1 = dg1[:, :, indpmodel]
    if numerical:
        from .params_derivs import numerical_dys_dJ
        dys_n, dJ = numerical_dys_dJ(model, indpmodel, params, x)
        dys = dys_n
        dg1 = np.stack([_legacy_g1(dJ[jj], flat, n, nexo) for jj in range(modparam_nbr)], axis=2)
    # analytic_derivation_mode 0
    A = np.zeros((n, n))
    cur = kcurr != 0
    A[:, cur] = g1[:, kcurr[cur] - 1]
    lead = klead != 0
    A[:, idx_states] = A[:, idx_states] + _mt(g1[:, klead[lead] - 1], ghx[lead, :])
    B = np.zeros((n, n))
    B[:, nstatic + npred:] = g1[:, klead[lead] - 1]
    zx = np.vstack([np.eye(nspred), ghx[cur, :], _mt(ghx[lead, :], ghx[idx_states, :]), np.zeros((nexo, nspred))])
    dRHSx = np.zeros((n, nspred, modparam_nbr))
    for jp in range(modparam_nbr):
        dRHSx[:, :, jp] = _mt(-dg1[:, kyy0 - 1, jp], zx[:yy0_nbr, :])
    dghx = sylvester3(A, B, ghx[idx_states, :], dRHSx)
    flag, icount = 1, 0
    while flag and icount < 4:
        dghx, flag = sylvester3a(dghx, A, B, ghx[idx_states, :], dRHSx)
        icount += 1
    dOm = np.zeros((n, n, totparam_nbr))
    dghu = np.zeros((n, nexo, modparam_nbr))
    dA = np.zeros((n, n, modparam_nbr))
    dA[:, cur, :] = dg1[:, kcurr[cur] - 1, :]
    invA = _inv(A)
    off = stderrparam_nbr + corrparam_nbr
    for jp in range(modparam_nbr):
        dA[:, idx_states, jp] = (dA[:, idx_states, jp] + _mt(dg1[:, klead[lead] - 1, jp], ghx[lead, :])
                                 + _mt(g1[:, klead[lead] - 1], dghx[lead, :, jp]))
        dghu[:, :, jp] = _mt(-invA, dg1[:, yy0_nbr:, jp] + _mt(dA[:, :, jp], ghu))
        dOm[:, :, off + jp] = (_mt(_mt(dghu[:, :, jp], Sigma_e), ghu, tb=True)
                               + _mt(_mt(ghu, Sigma_e), dghu[:, :, jp], tb=True))
    # dSigma_e
    dSigma_e = np.zeros((nexo, nexo, totparam_nbr))
    isdiag = not np.any(Sigma_e - np.diag(np.diag(Sigma_e)))
    for jp, k in enumerate(indpstderr):
        dSigma_e[k, k, jp] = 2 * np.sqrt(Sigma_e[k, k])
        if not isdiag:
            for kk in range(nexo):
                if kk != k:
                    dSigma_e[k, kk, jp] = Correlation_matrix[k, kk] * np.sqrt(Sigma_e[kk, kk])
                    dSigma_e[kk, k, jp] = dSigma_e[k, kk, jp]
    for jp, (k1, k2) in enumerate(indpcorr):
        dSigma_e[k1, k2, stderrparam_nbr + jp] = np.sqrt(Sigma_e[k1, k1]) * np.sqrt(Sigma_e[k2, k2])
        dSigma_e[k2, k1, stderrparam_nbr + jp] = dSigma_e[k1, k2, stderrparam_nbr + jp]
    for jp in range(stderrparam_nbr):
        dOm[:, :, jp] = _mt(_mt(ghu, dSigma_e[:, :, jp]), ghu, tb=True)
    for jp in range(corrparam_nbr):
        dOm[:, :, stderrparam_nbr + jp] = _mt(_mt(ghu, dSigma_e[:, :, stderrparam_nbr + jp]), ghu, tb=True)
    return {"dYss": dys[np.ix_(order_var, indpmodel)], "dSigma_e": dSigma_e,
            "dghx": np.concatenate([np.zeros((n, nspred, off)), dghx], axis=2),
            "dghu": np.concatenate([np.zeros((n, nexo, off)), dghu], axis=2), "dOm": dOm, "dg1": dg1, "dys": dys,
            "nstatic": nstatic, "nspred": nspred, "order_var": order_var,
            # what the second derivatives (pydyn.analytic_hessian) start from
            "_work": dict(x=x, y3n=y3n, g1_static=g1_static, g1=g1, terms=terms, legacy=legacy, flat=flat, I=I_, dyy0=dyy0, dys=dys,
                          dg1=dg1, A=A, ghx=ghx, ghu=ghu, dghx=dghx, dghu=dghu, dSigma_e=dSigma_e, Sigma_e=Sigma_e,
                          Correlation_matrix=Correlation_matrix, klag=klag, kcurr=kcurr, klead=klead, idx_states=idx_states,
                          yy0_nbr=yy0_nbr, yy0ex0_nbr=yy0ex0_nbr, param_nbr=param_nbr, indpmodel=indpmodel,
                          indpstderr=indpstderr, indpcorr=indpcorr, n=n, nexo=nexo, ys=ys, params=params)}


# ---------------------------------------------------------------------------------------------------- order 2
def _legacy_hessian(terms, order, nz):
    """``H(:, k2yy0ex0(order, order))`` as a sparse matrix; ``terms``: ``{(equation, var1, var2): value}`` with both triangles, 0-based
    legacy columns.  ``order``: the wanted legacy columns."""
    from scipy import sparse
    K = len(order)
    pos = np.full(nz, -1)
    pos[order] = np.arange(K)
    r, c, v = [], [], []
    for (e, a, b), w in terms.items():
        if pos[a] >= 0 and pos[b] >= 0 and w != 0:
            r.append(e)
            c.append(pos[a] + K * pos[b])
            v.append(w)
    return r, c, v, K, sparse


def second_order_derivatives(model, D, dr, dg2=None):
    """The part of ``get_perturbation_params_derivs.m`` for order 2 (modes 0 and -2), statement by statement.  ``D``: the result of
    :func:`perturbation_params_derivs`; ``dr``: ``ghxx``, ``ghxu``, ``ghuu``, ``ghs2``.  ``dg2`` (mode -2): one dict of finite differences
    ``{(equation, var1, var2): value}`` in legacy columns per model parameter.  Adds ``dghxx``, ``dghxu``, ``dghuu`` [endo x ... x totparam]
    and ``dghs2`` [endo x totparam] to ``D``."""
    from .second_order import A_times_B_kronecker_C, sparse_hessian_times_B_kronecker_C
    w = D["_work"]
    n, nexo, ghx, ghu, g1, dg1 = w["n"], w["nexo"], w["ghx"], w["ghu"], w["g1"], w["dg1"]
    klag, kcurr, klead, st, A = w["klag"], w["kcurr"], w["klead"], w["idx_states"], w["A"]
    dghx, dghu, dSigma_e, Sigma_e = w["dghx"], w["dghu"], w["dSigma_e"], w["Sigma_e"]
    yy0, nz, indp = w["yy0_nbr"], w["yy0ex0_nbr"], w["indpmodel"]
    nm, nshock = len(indp), len(w["indpstderr"]) + len(w["indpcorr"])
    ns = len(st)
    ghxx, ghxu, ghuu = (np.asarray(dr[k], float).reshape(n, -1) for k in ("ghxx", "ghxu", "ghuu"))
    ghs2 = np.asarray(dr["ghs2"], float).reshape(n, 1)
    if dg2 is None:
        dg2 = _model_dg2(model, w)
    cur, lead = kcurr != 0, klead != 0
    jlead = klead[lead] - 1
    kyy0 = np.concatenate([klag[klag != 0], kcurr[cur], klead[lead]]) - 1
    kall = np.concatenate([kyy0, yy0 + np.arange(nexo)])

    def cut(terms, order):
        r, c, v, K, sparse = _legacy_hessian(terms, order, nz)
        m = sparse.csc_matrix((v, (r, c)), shape=(n, K * K))
        m.sort_indices()
        return m
    H = {k: (cut(w["terms"], o), [cut(d, o) for d in dg2]) for k, o in (("yy", kyy0), ("all", kall), ("lead", jlead))}
    shbk, abk = sparse_hessian_times_B_kronecker_C, A_times_B_kronecker_C
    ghx_, ghu_, ghxp, ghup, g1p = ghx[st], ghu[st], ghx[lead], ghu[lead], g1[:, jlead]
    invA = _inv(A)
    B = np.zeros((n, n))
    fwd = np.arange(n - len(jlead), n)
    B[:, fwd] = g1p
    zx = np.vstack([np.eye(ns), ghx[cur], _mt(ghxp, ghx_), np.zeros((nexo, ns))])
    zu = np.vstack([np.zeros((ns, nexo)), ghu[cur], _mt(ghxp, ghu_), np.eye(nexo)])
    dA, dB = np.zeros((n, n, nm)), np.zeros((n, n, nm))
    dB[:, fwd, :] = dg1[:, jlead, :]
    dA[:, cur, :] = dg1[:, kcurr[cur] - 1, :]
    for jp in range(nm):
        dA[:, st, jp] = dA[:, st, jp] + _mt(dg1[:, jlead, jp], ghxp) + _mt(g1p, dghx[lead, :, jp])
    S = A + B
    dS = dA + dB
    invS = _inv(S)
    G_x_x = np.kron(ghx_, ghx_)
    dzx = np.zeros((*zx.shape, nm))
    dRHS = np.zeros((n, ns * ns, nm))
    for jp in range(nm):
        dx = dghx[:, :, jp]
        dzx[:, :, jp] = np.vstack([np.zeros((ns, ns)), dx[cur], _mt(dx[lead], ghx_) + _mt(ghxp, dx[st]), np.zeros((nexo, ns))])
        H0, dH = H["yy"][0], H["yy"][1][jp]
        r = shbk(dH, zx[:yy0]) + shbk(H0, dzx[:yy0, :, jp], zx[:yy0]) + shbk(H0, zx[:yy0], dzx[:yy0, :, jp])
        dG = np.kron(dx[st], ghx_) + np.kron(ghx_, dx[st])
        dRHS[:, :, jp] = -(r + _mt(dA[:, :, jp], ghxx) + _mt(_mt(dB[:, :, jp], ghxx), G_x_x) + _mt(_mt(B, ghxx), dG))
    dghxx = sylvester3(A, B, G_x_x, dRHS)
    flag, icount = 1, 0
    while flag and icount < 4:
        dghxx, flag = sylvester3a(dghxx, A, B, G_x_x, dRHS)
        icount += 1
    abc_xu, abc_uu = abk(ghxx, ghx_, ghu_), abk(ghxx, ghu_)
    RHSs2 = shbk(H["lead"][0], ghup)
    RHSs2 = RHSs2 + _mt(g1p, ghuu[lead])
    dghxu, dghuu, dghs2 = np.zeros((n, ns * nexo, nm)), np.zeros((n, nexo * nexo, nm)), np.zeros((n, nshock + nm))
    vS = np.asarray(Sigma_e, float).ravel(order="F")[:, None]
    for jp in range(nm):
        dx, du, dxx = dghx[:, :, jp], dghu[:, :, jp], dghxx[:, :, jp]
        dzu = np.vstack([np.zeros((ns, nexo)), du[cur], _mt(dx[lead], ghu_) + _mt(ghxp, du[st]), np.zeros((nexo, nexo))])
        H0, dH = H["all"][0], H["all"][1][jp]
        r = shbk(dH, zx, zu) + shbk(H0, dzx[:, :, jp], zu) + shbk(H0, zx, dzu)
        a = abk(dxx, ghx_, ghu_) + abk(ghxx, dx[st], ghu_) + abk(ghxx, ghx_, du[st])
        dghxu[:, :, jp] = _mt(-invA, _mt(dA[:, :, jp], ghxu) + r + _mt(dB[:, :, jp], abc_xu) + _mt(B, a))
        r = shbk(dH, zu) + shbk(H0, dzu, zu) + shbk(H0, zu, dzu)
        a = abk(dxx, ghu_) + abk(ghxx, du[st], ghu_) + abk(ghxx, ghu_, du[st])
        dghuu[:, :, jp] = _mt(-invA, _mt(dA[:, :, jp], ghuu) + r + _mt(dB[:, :, jp], abc_uu) + _mt(B, a))
        H0, dH = H["lead"][0], H["lead"][1][jp]
        r = shbk(dH, ghup) + shbk(H0, du[lead], ghup) + shbk(H0, ghup, du[lead])
        r = r + _mt(dg1[:, jlead, jp], ghuu[lead]) + _mt(g1p, dghuu[lead, :, jp])
        dghs2[:, nshock + jp] = _mt(-invS, _mt(dS[:, :, jp], ghs2) + _mt(r, vS)).ravel()
    for jp in range(nshock):
        dghs2[:, jp] = _mt(_mt(-invS, RHSs2), dSigma_e[:, :, jp].ravel(order="F")[:, None]).ravel()
    for k, v in (("dghxx", dghxx), ("dghxu", dghxu), ("dghuu", dghuu)):
        D[k] = np.concatenate([np.zeros((*v.shape[:2], nshock)), v], axis=2)
    D["dghs2"] = dghs2
    return D


def _model_dg2(model, w):
    """``dg2 = reshape(g3, ...)*dyy0ex0(:, indpmodel)`` (Octave's sparse product: the variables in ascending order) plus ``g2p``, as one
    dict ``{(equation, var1, var2): value}`` per selected parameter."""
    import itertools
    g2p_fn, g2p_entries = _fn_g2p(model)
    legacy, dyy0, yy0 = w["legacy"], w["dyy0"], w["yy0_nbr"]
    rows, cols, vals = model.dynamic_sparse_derivs(3, w["y3n"], w["x"], w["params"], w["ys"])
    g3 = {}
    for e, c, v in zip(rows, cols, vals):
        if v == 0:
            continue
        for a, b, k in set(itertools.permutations([int(legacy[q]) for q in c])):
            if k < yy0:
                g3.setdefault((int(e), a, b), []).append((k, float(v)))
    for t in g3.values():
        t.sort()
    g2p = _scalar_values(g2p_fn, w["y3n"], w["x"], w["params"], w["ys"], w["dys"])[0]
    out = []
    for p in w["indpmodel"]:
        d = {}
        col = dyy0[:, p].tolist()
        for key, lst in g3.items():
            s = 0.0
            for k, v in lst:
                if col[k] != 0.0:
                    s = s + v * col[k]
            if s != 0.0:
                d[key] = s
        for e, v in zip(g2p_entries, g2p):
            if e["param_col"] - 1 != p:
                continue
            a, b = int(legacy[e["var1_col"] - 1]), int(legacy[e["var2_col"] - 1])
            for key in {(e["eq"] - 1, a, b), (e["eq"] - 1, b, a)}:
                d[key] = d.get(key, 0.0) + v
        out.append(d)
    return out


def legacy_terms(w, rows, cols, vals):
    """Entries of a second derivative (columns y(-1), y, y(+1), exogenous) as ``{(equation, var1, var2): value}``, both triangles, legacy
    columns."""
    legacy, out = w["legacy"], {}
    for e, (a, b), v in zip(rows, cols, vals):
        a, b = int(legacy[a]), int(legacy[b])
        out[int(e), a, b] = out[int(e), b, a] = float(v)
    return out


def _legacy_g1(J, flat, n, nexo):
    """``identification.legacy_dynamic_g1``: the columns of the dynamic Jacobian of the variables present, in
    lead_lag_incidence order, then the exogenous variables."""
    idx = np.flatnonzero(flat)                                    # positions (new layout) of the lli numbers 1, 2, ...
    order = idx[np.argsort(flat[idx])]
    return np.asarray(J[:, np.concatenate([order, 3 * n + np.arange(nexo)])], float)


# ---------------------------------------------------------------------------------------------------- compute_analytic_derivation_info
def derivative_info(est, theta, ys, params, ghx, ghu, T, Pstar, Q, H, numerical=False):
    """``compute_analytic_derivation_info`` of dsge_likelihood.m (first derivatives): ``DT``, ``DYss``, ``DOm``, ``DH``, ``DP``
    in Octave's layout (``(mm, mm, k)``, ``DYss`` ``(mm, k)``, ``DH`` ``(pp, pp, k)``).  ``T``: the Kalman transition matrix,
    ``Pstar``: the initial covariance of the filter (lik_init 1), ``Q``/``H``: M_.Sigma_e and M_.H."""
    from .analytic_derivation import _bug
    from .dynare_bugs import dynare_bug
    from .perturbation import dr_ordering
    from . import kalman
    m = est.model
    g = est._groups
    nvx, nvn, ncx, ncn, npar = (len(g[s]) for s in ("vx", "vn", "cx", "cn", "p"))
    k = nvx + nvn + ncx + ncn + npar
    indexo = [kk for _, kk, _ in g["vx"]]
    indparam = [kk for _, kk, _ in g["p"]]
    indpcorr = [pair for _, pair, _ in g["cx"]]
    C = np.array(est._corr0, float)
    o_ = nvx + nvn
    for i, (_, (k1, k2), _) in enumerate(g["cx"]):
        C[k1, k2] = C[k2, k1] = theta[o_ + i]
    D = perturbation_params_derivs(m, ys, params, ghx, ghu, np.asarray(Q, float), C, indparam, indexo, indpcorr, numerical=numerical)
    order_var, _, cnt = dr_ordering(m.lead_lag_incidence)
    n = m.n_endo
    inv = np.empty(n, int)
    inv[order_var] = np.arange(n)
    iv = np.sort(inv[est._restrict])                       # dr.restrict_var_list (DR positions, ascending)
    nd = D["dghx"].shape[2]
    DTf = np.zeros((n, n, nd))
    DTf[:, D["nstatic"]:D["nstatic"] + D["nspred"], :] = D["dghx"]
    DT_d = DTf[np.ix_(iv, iv, np.arange(nd))]
    DOm_d = D["dOm"][np.ix_(iv, iv, np.arange(nd))]
    DYss_d = D["dYss"][iv, :]
    mm = len(iv)
    offset = nvx + nvn + ncx + ncn
    DT = np.zeros((mm, mm, k))
    DOm = np.zeros((mm, mm, k))
    DT[:, :, :nvx] = DT_d[:, :, :nvx]
    DOm[:, :, :nvx] = DOm_d[:, :, :nvx]
    DT[:, :, nvx + nvn:nvx + nvn + ncx] = DT_d[:, :, nvx:nvx + ncx]
    DOm[:, :, nvx + nvn:nvx + nvn + ncx] = DOm_d[:, :, nvx:nvx + ncx]
    DT[:, :, offset:] = DT_d[:, :, nvx + ncx:]
    DOm[:, :, offset:] = DOm_d[:, :, nvx + ncx:]
    DYss = np.hstack([np.zeros((mm, offset)), DYss_d])
    if (est._calibrated_cov and nvx
            and any(k1 != k2 and kk in (k1, k2) for _, kk, _ in g["vx"] for k1, k2 in est._calibrated_cov)
            and not dynare_bug("ad-calibrated-shock-covariance", _bug(est), est.model)):
        ghu_ = D_ghu = ghu
        for i, (_, kk, _) in enumerate(g["vx"]):
            S = D["dSigma_e"][:, :, i].copy()
            for k1, k2 in est._calibrated_cov:
                if k1 != k2 and kk in (k1, k2):
                    S[k1, k2] = S[k2, k1] = 0.0
            DOm[:, :, i] = _mt(_mt(ghu_, S), D_ghu, tb=True)[np.ix_(iv, iv)]
    Hm = np.asarray(H, float)
    pp = Hm.shape[0]
    DH = np.zeros((pp, pp, k))
    DP = np.zeros((mm, mm, k))
    o = est.options
    lik_init = o["lik_init"]
    qz, ct = o["qz_criterium"], o["lyapunov_complex_threshold"]

    def lyap(b):
        return _lyap(T, b, qz, ct)
    if lik_init == 1:
        for i in range(nvx):
            DP[:, :, i] = lyap(DOm[:, :, i])
    off = nvx
    for i, (_, kk, _) in enumerate(g["vn"]):
        sigma_k = np.sqrt(Hm[kk, kk])
        DH[kk, :, i + off] = Hm[kk, :] / sigma_k
        DH[:, kk, i + off] = Hm[:, kk] / sigma_k
        DH[kk, kk, i + off] = 2 * sigma_k
        if (any(k1 != k2 and kk in (k1, k2) for k1, k2 in est._calibrated_cov_ME)
                and not dynare_bug("ad-measurement-error-score", _bug(est), est.model)):
            for k1, k2 in est._calibrated_cov_ME:
                if k1 != k2 and kk in (k1, k2):
                    DH[k1, k2, i + off] = DH[k2, k1, i + off] = 0.0
    off += nvn
    for i in range(ncx):
        if lik_init == 1:
            DP[:, :, i + off] = lyap(DOm[:, :, i + off])
    off += ncx
    for i, (_, (k1, k2), _) in enumerate(g["cn"]):
        dHij = np.sqrt(Hm[k1, k1]) * np.sqrt(Hm[k2, k2])
        DH[k1, k2, i + off] = dHij
        DH[k2, k1, i + off] = dHij
    off += ncn
    if lik_init == 1:
        for j in range(npar):
            Dj = DT[:, :, j + off]
            b = _mt(_mt(Dj, Pstar), T, tb=True) + _mt(_mt(T, Pstar), Dj, tb=True) + DOm[:, :, j + off]
            DP[:, :, j + off] = lyap(b)
    elif lik_init == 2 and o["Harvey_scale_factor"] == 0 and not dynare_bug("ad-initial-covariance", _bug(est), est.model):
        DP[:] = DOm
    return dict(k=k, DT=DT, DYss=DYss, DOm=DOm, DH=DH, DP=DP, mm=mm, pp=pp, derivs=D)


# ---------------------------------------------------------------------------------------------------- kalman_filter.m + computeDLIK.m
# The recursions below run on stacks over the parameters (leading axis k).  Every product is the reference BLAS's: dgemm,
# dgemv and ddot of the reference BLAS accumulate each element sequentially over the inner index, starting from zero, one
# rounding per product and per sum (no fused multiply-add), which :func:`_sq` reproduces with numpy's element-wise
# operations, for all parameters at once (checked against :func:`pydyn.reflapack.mtimes`: identical bits).
def _sq(A, B):
    """``A*B`` as the reference BLAS computes it, batched over leading axes: ``A[..., m, K]``, ``B[..., K, n]`` (numpy's
    product on the default path)."""
    if not _rl.exact():
        return np.matmul(A, B)
    C = _ckernel.sq(A, B)                             # the loop below, compiled
    if C is not None:
        return C
    C = np.zeros(np.broadcast_shapes(A.shape[:-2], B.shape[:-2]) + (A.shape[-2], B.shape[-1]))
    for l in range(A.shape[-1]):
        C = C + A[..., :, l, None] * B[..., None, l, :]
    return C


def _col(v):
    return v[..., :, None]


def _trace(M):
    """``trace (M)`` of each matrix of a stack: ``sum (diag (M))``, sequentially."""
    s = np.zeros(M.shape[:-2])
    for i in range(M.shape[-1]):
        s = s + M[..., i, i]
    return s


def _dlik_period(tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF):
    """The part of ``computeDLIK.m`` after the derivatives of K and F (``full_Hess`` false), for all parameters
    (``Da``, ``DYss`` ``(k, mm)``; ``DT`` ``(k, mm, mm)``; ``DK`` ``(k, mm, pp)``; ``DF`` ``(k, pp, pp)``).  Returns the
    updated ``Da`` and the score of the period."""
    Dv = -Da[:, z] - DYss[:, z]
    dtmp = Da + _sq(DK, _col(v))[..., 0] + _sq(K, _col(Dv))[..., 0]
    Da = _sq(DT, _col(tmp))[..., 0] + _sq(T, _col(dtmp))[..., 0]
    iFDF = _sq(iF, DF)
    t1 = _trace(iFDF)
    t2 = _sq(_sq((2 * Dv)[:, None, :], iF), _col(v))[:, 0, 0]
    t3 = _sq(_sq(v[None, :], _sq(iFDF, iF)), _col(v))[:, 0, 0]
    return Da, t1 + t2 - t3


def _dkalman(T, Tt, DT, DOm, P, DP, DH, z, iF, K):
    """``computeDKalman`` (Z an index vector), all parameters at once."""
    Pz = P[z, :]
    tmp = P - _sq(K, Pz)
    DF = DP[:, z][:, :, z] + DH
    DiF = _sq(_sq(-iF, DF), iF)
    DK = _sq(DP[:, :, z], iF) + _sq(P[:, z], DiF)
    Dtmp = DP - _sq(DK, Pz) - _sq(K, DP[:, z, :])
    Ttmp = _sq(T, tmp)
    DP1 = (_sq(_sq(DT, tmp), Tt) + _sq(_sq(T, Dtmp), Tt) + _sq(Ttmp, np.swapaxes(DT, 1, 2))) + DOm
    return DK, DF, DP1


def _kfirst(D, mm=None):
    """The derivative arrays with the parameter axis first."""
    return (np.moveaxis(D["DT"], 2, 0), np.ascontiguousarray(D["DYss"].T), np.moveaxis(D["DOm"], 2, 0),
            np.moveaxis(D["DH"], -1, 0), np.moveaxis(D["DP"], 2, 0).copy())


def multivariate_filter(Y, a, P, T, QQ, H, z, D, kalman_tol, riccati_tol, presample, rescale, ss_presample_bug=False):
    """``kalman_filter.m`` with ``analytic_derivation`` (``computeDLIK.m``, then ``kalman_filter_ss.m``), Octave's operations.
    Returns ``(singular, DLIK, dlik)``, ``dlik`` the ``(periods, k)`` scores of each period."""
    from .dynare_bugs import dynare_bug
    from .kalman import _forecast_error_inverse
    pp, smpl = Y.shape
    if _rl.exact() and not rescale:                   # the code below, compiled (_ckernels/kalman.c, pydyn_ad_full)
        res = _ckernel.ad_filter(Y, a, P, T, QQ, H, z, D, kalman_tol, riccati_tol, presample,
                                 lambda: dynare_bug("ad-presample-score", ss_presample_bug), False)
        if res is not None:
            return False, res[0], res[1]
    k = D["k"]
    DT, DYss, DOm, DH, DP = _kfirst(D)
    z = np.asarray(z, int)
    mm = T.shape[0]
    Da = np.zeros((k, mm))
    DLIK = np.zeros(k)
    dlik = np.zeros((smpl, k))
    Tt = np.ascontiguousarray(T.T)
    oldK = np.inf
    notsteady = True
    t = 0
    zz = np.ix_(z, z)
    K = iF = DK = DF = None
    while notsteady and t < smpl:
        v = Y[:, t] - a[z]
        F = P[zz] + H
        res = _forecast_error_inverse(F, kalman_tol, rescale)
        if res is None:
            return True, DLIK, dlik
        _, iF = res
        K = _mt(P[:, z], iF)
        Ptmp = _mt(_mt(T, P - _mt(K, P[z, :])), Tt) + QQ
        tmp = a + _mt(K, v).ravel()
        DK, DF, DP = _dkalman(T, Tt, DT, DOm, P, DP, DH, z, iF, K)
        Da, DLt = _dlik_period(tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF)
        if t >= presample:
            DLIK = DLIK + DLt
        dlik[t] = DLt
        a = _mt(T, tmp).ravel()
        P = Ptmp
        notsteady = bool(np.max(np.abs(K.ravel(order="F") - oldK)) > riccati_tol)
        oldK = K.ravel(order="F")
        t += 1
    DLIK = DLIK / 2
    dlik = dlik / 2
    if t < smpl:                                      # kalman_filter_ss.m
        DL2 = np.zeros(k)
        for s in range(t, smpl):
            v = Y[:, s] - a[z]
            tmp = a + _mt(K, v).ravel()
            Da, DLt = _dlik_period(tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF)
            if s >= presample or dynare_bug("ad-presample-score", ss_presample_bug):
                DL2 = DL2 + DLt
            dlik[s] = DLt / 2
            a = _mt(T, tmp).ravel()
        DLIK = DLIK + DL2 / 2
    return False, DLIK, dlik


# ---------------------------------------------------------------------------------------------------- univariate_kalman_filter.m
def univariate_filter(Y, a, P, T, QQ, H1, Z, Zflag, D, kalman_tol, riccati_tol, presample, ss_presample_bug=False,
                      data_index=None, no_more_missing=0):
    """``univariate_kalman_filter.m`` with ``analytic_derivation`` (``univariate_computeDLIK.m``,
    ``univariate_computeDstate.m``, then ``univariate_kalman_filter_ss.m``), Octave's operations.  ``Z``: index vector
    (``Zflag`` false) or selection matrix; ``D["DH"]``: ``(pp, k)``.  Returns ``(nan_flag, DLIK, dlik)``."""
    from .dynare_bugs import dynare_bug
    pp, smpl = Y.shape
    k = D["k"]
    mm = T.shape[0]
    DT, DYss, DOm, DH, DP = _kfirst(D)                    # DH: (k, pp)
    DTt = np.swapaxes(DT, 1, 2)
    Tt = np.ascontiguousarray(T.T)
    Da = np.zeros((k, mm))
    DLIK = np.zeros(k)
    dlik = np.zeros((smpl, k))
    DDK = np.zeros((pp, k, mm))
    DDF = np.zeros((pp, k))
    K = np.full((mm, pp), np.nan)
    oldK = np.inf
    notsteady = True
    t = 0
    P = np.array(P, float)
    a = np.array(a, float)
    Zm = np.asarray(Z, float) if Zflag else None
    zi_ = None if Zflag else np.asarray(Z, int)

    def obs(PM, i):
        if Zflag:
            zr = Zm[i]
            pe = Y[i, t] - _sq(zr[None, :], _col(a))[0, 0]
            PZ = _sq(PM, _col(zr))[:, 0]
            Fi = _sq(zr[None, :], _col(PZ))[0, 0] + H1[i]
        else:
            zr = int(zi_[i])
            pe = Y[i, t] - a[zr]
            PZ = PM[:, zr].copy()
            Fi = PZ[zr] + H1[i]
        return zr, pe, PZ, Fi

    def dv(zr):
        if Zflag:
            return -_sq(Da, _col(zr))[:, 0] - _sq(DYss, _col(zr))[:, 0]
        return -Da[:, zr] - DYss[:, zr]

    while notsteady and t < smpl:
        P = (P + P.T) / 2
        for i, o_ in enumerate(range(pp) if data_index is None else data_index[t]):        # d_index(i)
            zr, pe, PZ, Fi = obs(P, o_)
            if Fi > kalman_tol:
                Ki = PZ / Fi
                if t >= no_more_missing:
                    K[:, i] = Ki
                # univariate_computeDLIK, notsteady
                Dv = dv(zr)
                if Zflag:
                    DPZ = _sq(DP, _col(zr))[..., 0]                         # DP(:,:,j)*Z'
                    DF = _sq(_sq(zr[None, :], DP), _col(zr))[:, 0, 0] + DH[:, o_]
                    DKm = DPZ / Fi - PZ[None, :] * DF[:, None] / Fi ** 2
                else:
                    DPZ = DP[:, :, zr]
                    DF = DP[:, zr, zr] + DH[:, o_]
                    DKm = DPZ / Fi - PZ[None, :] * DF[:, None] / Fi ** 2
                DDK[i] = DKm
                DDF[i] = DF
                DLt = DF / Fi + 2 * Dv / Fi * pe - pe ** 2 / Fi ** 2 * DF
                Da = Da + DKm * pe + Ki[None, :] * Dv[:, None]
                DP = DP - DPZ[:, :, None] * Ki[None, None, :] - PZ[None, :, None] * DKm[:, None, :]
                if t >= presample:
                    DLIK = DLIK + DLt
                dlik[t] = dlik[t] + DLt
                a = a + Ki * pe
                P = P - np.outer(PZ, Ki)
                P = (P + P.T) / 2
            elif Fi < 0:
                return np.nan, DLIK, dlik
        # univariate_computeDstate (notsteady)
        TP = _sq(T, P)
        Da1 = _sq(T, _col(Da))[..., 0] + _sq(DT, _col(a))[..., 0]
        DP = (_sq(_sq(T, DP), Tt) + _sq(_sq(DT, P), Tt) + _sq(TP, DTt)) + DOm
        Da = Da1
        a = _mt(T, a).ravel()
        P = _mt(_mt(T, P), T, tb=True) + QQ
        if t >= no_more_missing:
            diff = np.abs(K.ravel(order="F") - oldK)
            notsteady = bool(np.nanmax(diff) > riccati_tol) if not np.all(np.isnan(diff)) else False
            oldK = K.ravel(order="F").copy()
        t += 1
    DLIK = DLIK / 2
    dlik = dlik / 2
    if t < smpl:                                      # univariate_kalman_filter_ss.m
        DL2 = np.zeros(k)
        while t < smpl:
            PP = P
            dl_t = np.zeros(k)
            for i in range(pp):
                zr, pe, PPZ, Fi = obs(PP, i)
                if Fi > kalman_tol:
                    Ki = PPZ / Fi
                    a = a + Ki * pe
                    PP = PP - np.outer(PPZ, Ki)
                    DKm, DF = DDK[i], DDF[i]
                    Dv = dv(zr)
                    DLt = DF / Fi + 2 * Dv / Fi * pe - pe ** 2 / Fi ** 2 * DF
                    Da = Da + DKm * pe + Ki[None, :] * Dv[:, None]
                    if t >= presample or dynare_bug("ad-presample-score", ss_presample_bug):
                        DL2 = DL2 + DLt
                    dl_t = dl_t + DLt
            Da = _sq(T, _col(Da))[..., 0] + _sq(DT, _col(a))[..., 0]
            a = _mt(T, a).ravel()
            dlik[t] = dl_t / 2
            t += 1
        DLIK = DLIK + DL2 / 2
    return 0.0, DLIK, dlik
