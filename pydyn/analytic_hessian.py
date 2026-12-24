# This file is part of pydyn.
#
# It is a Python port of the second-derivative parts (d2flag, analytic_Hessian='full') of
# matlab/+identification/get_perturbation_params_derivs.m (order 1, analytic_derivation_mode 0),
# matlab/estimation/dsge_likelihood.m (compute_analytic_derivation_info and the univariate set-up),
# matlab/kalman/likelihood/{kalman_filter, kalman_filter_ss, computeDLIK, univariate_kalman_filter,
# univariate_kalman_filter_ss, univariate_computeDLIK, univariate_computeDstate}.m and matlab/estimation/priordens.m (with
# lpdfgbeta, lpdfgam, lpdfnorm, lpdfig1, lpdfig2) from Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team,
# https://www.dynare.org), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The analytic Hessian of the objective (``analytic_derivation`` with ``analytic_Hessian='full'``): what Dynare computes at the
mode after an optimiser when ``analytic_derivation`` is set (dynare_estimation_1.m), from the second derivatives of the
solution with respect to the parameters and the second-derivative Kalman filters.

Statement for statement with Dynare 7.2.  In Octave mode (:func:`pydyn.reflapack.exact`) every operation is Octave's (the
operators of :mod:`pydyn.analytic_derivation_octave`: reference BLAS products, Octave's solvers, ``qz``, ``schur``,
``lyapunov_symm``), so that the Hessian is Octave's bit for bit; on the default path the same formulas run with numpy/scipy.

Entry point: :func:`full_hessian` (``hh`` of dynare_estimation_1.m: minus the second derivative of the log posterior kernel).
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

from . import analytic_derivation_octave as _ado
from . import _ckernel
from . import reflapack as _rl
from .analytic_derivation_octave import NotPorted, _mt, _sq, _inv, _spsolve, _lyap, _legacy_g1

__all__ = ["full_hessian", "NotPorted"]


# ---------------------------------------------------------------------------------------------------- helpers
def _vech(M):
    """``dyn_vech``: the upper triangle column by column."""
    n = M.shape[0]
    return np.concatenate([M[:c + 1, c] for c in range(n)]) if n else np.zeros(0)


def _unvech(v):
    """``dyn_unvech``."""
    m = len(v)
    n = int(round((np.sqrt(1 + 8 * m) - 1) / 2))
    M = np.full((n, n), np.nan)
    b = 0
    for c in range(n):
        M[:c + 1, c] = v[b:b + c + 1]
        M[c, :c + 1] = M[:c + 1, c]
        b += c + 1
    return M


def _vec_pairs(k):
    """The pairs ``(i, j)``, ``i <= j``, in Dynare's order (``for j=1:k, for i=1:j``), 0-based."""
    return [(i, j) for j in range(k) for i in range(j + 1)]


def _m2(A, B):
    """``A*B`` where one operand is sparse in Octave: sequential sums over the inner index (the non-zero products only, which
    gives the same numbers), numpy's product on the default path."""
    return _sq(np.asarray(A, float), np.asarray(B, float))


# ---------------------------------------------------------------------------------------------------- hessian_sparse and the numerical second derivatives of analytic_derivation_mode = -2
def hessian_sparse(func, x, gstep):
    """``identification.hessian_sparse``: second partial derivatives of the vector function ``func`` (Abramowitz and Stegun
    25.3.24 and 25.3.27) at ``x``.  Returns ``[len(f) x n*n]``: column ``(i-1)*n + j`` (1-based) holds the derivative with
    respect to parameters ``j <= i`` only (no symmetry duplicates), as Dynare's sparse matrix does."""
    x = np.asarray(x, float).ravel()
    n = x.size
    eps16 = np.finfo(float).eps ** (1.0 / 6.0)
    h1 = np.maximum(np.abs(x), np.sqrt(gstep[0]) * np.ones(n)) * eps16 * gstep[1]
    h_1 = h1.copy()
    xh1 = x + h1
    h1 = xh1 - x
    xh1 = x - h_1
    h_1 = x - xh1
    xh1 = x.copy()
    f0 = np.asarray(func(x), float).ravel()
    nf = f0.size
    f1 = np.zeros((nf, n))
    f_1 = np.zeros((nf, n))
    for i in range(n):
        xh1[i] = x[i] + h1[i]
        f1[:, i] = func(xh1)
        xh1[i] = x[i] - h_1[i]
        f_1[:, i] = func(xh1)
        xh1[i] = x[i]
    xh_1 = xh1.copy()
    H = np.zeros((nf, n * n))
    temp = f1 + f_1 - f0[:, None]
    for i in range(n):
        H[:, i * n + i] = (f1[:, i] + f_1[:, i] - 2 * f0) / (h1[i] * h_1[i])
        for j in range(i):
            xh1[i] = x[i] + h1[i]
            xh1[j] = x[j] + h_1[j]
            xh_1[i] = x[i] - h1[i]
            xh_1[j] = x[j] - h_1[j]
            fa = np.asarray(func(xh1), float).ravel()
            fb = np.asarray(func(xh_1), float).ravel()
            H[:, i * n + j] = -(-fa - fb + temp[:, i] + temp[:, j]) / (2 * h1[i] * h_1[j])
            xh1[i] = x[i]
            xh1[j] = x[j]
            xh_1[i] = x[i]
            xh_1[j] = x[j]
    return H


def numerical_d2_dynamic_model(model, params, indpmodel, w, order_var, gstep):
    """The ``d2flag`` part of ``get_perturbation_params_derivs.m`` for ``analytic_derivation_mode = -2``:
    ``hessian_sparse`` of ``[Yss; vec(g1)]`` (``get_perturbation_params_derivs_numerical_objective.m``, 'dynamic_model': the
    steady state in decision-rule order and the legacy dynamic Jacobian, at the steady state the steady-state file gives for the
    parameters) with respect to the selected model parameters.  Returns ``d2Yss`` [n x mp x mp] and ``d2g1`` as
    {(eq, legacy column, p, q): value} with p <= q, as :func:`params_derivs2` builds them analytically."""
    from .steady import steady_state, SteadyStateError
    n, nexo, flat, x = w["n"], w["nexo"], w["flat"], w["x"]
    indpmodel = np.asarray(indpmodel, int).ravel()
    mp = indpmodel.size
    base = np.asarray(params, float)

    def f(xp):
        pv = base.copy()
        pv[indpmodel] = xp
        try:
            ys, pp = steady_state(model, pv)
        except SteadyStateError as exc:
            raise NotPorted(f"the model cannot be solved at a point of the numerical second derivatives: {exc}") from None
        ys, pp = np.asarray(ys, float), np.asarray(pp, float)
        J = model.dynamic_jac(np.tile(ys, 3), x, pp, ys)
        return np.concatenate([ys[order_var], _legacy_g1(J, flat, n, nexo).ravel(order="F")])
    H = hessian_sparse(f, base[indpmodel], gstep)
    d2Yss = np.zeros((n, mp, mp))
    for i in range(mp):
        for j in range(i + 1):
            d2Yss[:, j, i] = d2Yss[:, i, j] = H[:n, i * mp + j]
    full = H[n:, :]
    d2g1 = {}
    for i1, i2 in zip(*np.nonzero(full)):
        eq, col = int(i1 % n), int(i1 // n)
        q, p = divmod(int(i2), mp)                        # column (q)*mp + p: p <= q
        d2g1[(eq, col, p, q)] = full[i1, i2]
    return d2Yss, d2g1


# ---------------------------------------------------------------------------------------------------- get_perturbation_params_derivs, d2flag
def params_derivs2(model, D1, numerical=None):
    """The ``d2flag`` part of ``get_perturbation_params_derivs.m`` (order 1, mode 0): ``d2KalmanA``
    [n^2 x totparam*(totparam+1)/2], ``d2Om`` [n(n+1)/2 x ...], ``d2Yss`` [n x modparam x modparam] (decision-rule order),
    from the first-order results ``D1`` of :func:`pydyn.analytic_derivation_octave.perturbation_params_derivs`.  ``numerical``:
    ``(d2Yss, d2g1)`` of :func:`numerical_d2_dynamic_model` (``analytic_derivation_mode = -2``), which replace the analytic second
    derivatives of the steady state and of the dynamic Jacobian."""
    from scipy import sparse as _sp
    w = D1["_work"]
    F2 = _ado._fns2(model)
    n, nexo, P = w["n"], w["nexo"], w["param_nbr"]
    ys, params, x, y3n = w["ys"], w["params"], w["x"], w["y3n"]
    legacy = w["legacy"]
    yy0, ny = w["yy0_nbr"], w["yy0ex0_nbr"]
    indpmodel, indpstderr, indpcorr = w["indpmodel"], w["indpstderr"], w["indpcorr"]
    mp, ns_, nc_ = len(indpmodel), len(indpstderr), len(indpcorr)
    tot = mp + ns_ + nc_
    offset = ns_ + nc_
    g1_static = w["g1_static"]
    neq = g1_static.shape[0]
    dys = D1["dys"]
    if numerical is not None:
        d2Yss, d2g1 = numerical
        d2ys = None
    else:
        # static second derivatives (build_two_dim_hessian) and the parameter derivatives of the static model
        rows, cols = model._meta["static_hess"]
        vals = model._values("static_hess", ys, x, params, None)
        g2_static = np.zeros((neq, n * n))
        for r_, (v1, v2), v in zip(rows, cols, vals):
            g2_static[r_, v1 * n + v2] += v
            if v1 != v2:
                g2_static[r_, v2 * n + v1] += v
        sg1p_vals, rpp_vals = _ado._scalar_values(F2["static"], ys, x, params, None)
        g1p_static = np.zeros((neq, n, P))
        for e, v in zip(F2["g1p_static_entries"], sg1p_vals):
            g1p_static[e["eq"] - 1, e["var_col"] - 1, e["param_col"] - 1] = v
        rpp = np.zeros((neq, P, P))
        for e, v in zip(F2["rpp_entries"], rpp_vals):
            rpp[e["eq"] - 1, e["param1_col"] - 1, e["param2_col"] - 1] = v
            rpp[e["eq"] - 1, e["param2_col"] - 1, e["param1_col"] - 1] = v
        S = _sp.csc_matrix(-g1_static)
        d2ys = np.zeros((n, P, P))
        if not np.any(g2_static):
            for j in range(P):
                d2ys[:, :, j] = _spsolve(S, rpp[:, :, j])
        else:
            gam = np.zeros((neq, P, P))
            for j in range(neq):
                t_ = _m2(g1p_static[j].T, dys)                                 # squeeze(g1p_static(j,:,:))'*dys
                M = g2_static[j].reshape((n, n), order="F")
                gam[j] = (_m2(_m2(M, dys).T, dys) + t_) + t_.T
            for j in range(P):
                d2ys[:, :, j] = _spsolve(S, rpp[:, :, j] + gam[:, :, j])
        if np.any(~np.isfinite(d2ys)):
            raise NotPorted("the second derivative of the steady state is not finite (the Schur branch is not ported)")
        # dynamic: g1pp (get_2nd_deriv_mat), g2p (get_hess_deriv), legacy order, symmetric entries added
        g1pp_vals, g2p_vals = _ado._scalar_values(F2["dynamic"], y3n, x, params, ys)
        G1PP = {}
        for e, v in zip(F2["g1pp_entries"], g1pp_vals):
            key = (e["eq"] - 1, legacy[e["var_col"] - 1])
            M = G1PP.setdefault(key, np.zeros((P, P)))
            p1, p2 = e["param1_col"] - 1, e["param2_col"] - 1
            M[p1, p2] = v
            if p1 != p2:
                M[p2, p1] = v
        H2 = {}
        for e, v in zip(F2["g2p_entries"], g2p_vals):
            eq, l1, l2, p_ = e["eq"] - 1, legacy[e["var1_col"] - 1], legacy[e["var2_col"] - 1], e["param_col"] - 1
            H2.setdefault((eq, l1), np.zeros((ny, P)))[l2, p_] = v
            if l1 != l2:
                H2.setdefault((eq, l2), np.zeros((ny, P)))[l1, p_] = v
        # g3 (legacy_dynamic_g3, unfold_g3): {(eq, p1, p2): {p3: value}}
        r3, c3, v3 = model.dynamic_sparse_derivs(3, y3n, x, params, ys)
        G3 = {}
        for r_, cc, v in zip(r3, c3, v3):
            if v == 0:
                continue
            ls = tuple(int(legacy[c]) for c in cc)
            for p1, p2, p3 in set(permutations(ls)):
                G3.setdefault((int(r_), p1, p2), {})[p3] = v
        # g2 of the dynamic model (legacy), per equation: M[var2, var1]
        G2 = {}
        for (r_, l1, l2), v in w["terms"].items():
            G2.setdefault(r_, np.zeros((ny, ny)))[l2, l1] = v
        dyy0ex0 = np.vstack([w["dyy0"], np.zeros((nexo, P))])
        d2ys_I = d2ys[w["I"]].reshape((yy0, P * P), order="F")
        d2g1 = {}                                                              # (eq, legacy col, ip1, ip2) -> value, ip1 <= ip2
        ix = np.ix_(indpmodel, indpmodel)
        for j in range(neq):
            Mj = G2.get(j)
            part5 = _m2(Mj[:, :yy0], d2ys_I) if Mj is not None else np.zeros((ny, P * P))
            for i in range(ny):
                L = np.zeros((ny, P))
                for k in range(ny):
                    d = G3.get((j, i, k))
                    if d:
                        acc = np.zeros(P)
                        for p3 in sorted(d):
                            acc = acc + d[p3] * dyy0ex0[p3, :]
                        L[k] = acc
                part4 = _m2(L.T, dyy0ex0)
                h2 = H2.get((j, i))
                part23 = _m2(h2.T, dyy0ex0) if h2 is not None else np.zeros((P, P))
                part1 = G1PP.get((j, i), np.zeros((P, P)))
                tmp = part1 + part23 + part23.T + part4 + part5[i].reshape((P, P), order="F")
                tmp = tmp[ix]
                if np.any(tmp):
                    for q in range(mp):
                        for p in range(q + 1):
                            if tmp[p, q] != 0:
                                d2g1[(j, i, p, q)] = tmp[p, q]
        d2Yss = d2ys[np.ix_(D1["order_var"], indpmodel, indpmodel)]
    # d2Sigma_e (indp2tottot2 order: for j, for i<=j)
    Sigma_e, Corr = w["Sigma_e"], w["Correlation_matrix"]
    pairs = _vec_pairs(tot)
    pos = {pq: c for c, pq in enumerate(pairs)}
    d2Sigma_e = np.zeros((nexo, nexo, len(pairs)))
    isdiag = not np.any(Sigma_e - np.diag(np.diag(Sigma_e)))
    for jp in range(ns_):
        for ip in range(jp + 1):
            c = pos[(ip, jp)]
            if jp == ip:
                d2Sigma_e[indpstderr[jp], indpstderr[jp], c] = 2
            elif not isdiag:
                d2Sigma_e[indpstderr[jp], indpstderr[ip], c] = Corr[indpstderr[jp], indpstderr[ip]]
                d2Sigma_e[indpstderr[ip], indpstderr[jp], c] = Corr[indpstderr[jp], indpstderr[ip]]
    for jp in range(ns_):
        for ip in range(nc_):
            c = pos[(jp, ns_ + ip)]                                       # indp2stderrcorr(jp, ip)
            k1, k2 = indpcorr[ip]
            if indpstderr[jp] == k1:
                d2Sigma_e[indpstderr[jp], k2, c] = np.sqrt(Sigma_e[k2, k2])
                d2Sigma_e[k2, indpstderr[jp], c] = np.sqrt(Sigma_e[k2, k2])
            if indpstderr[jp] == k2:
                d2Sigma_e[indpstderr[jp], k1, c] = np.sqrt(Sigma_e[k1, k1])
                d2Sigma_e[k1, indpstderr[jp], c] = np.sqrt(Sigma_e[k1, k1])
    # GAM matrices and their derivatives (decision-rule order)
    g1, dg1 = w["g1"], w["dg1"]
    klag, kcurr, klead = w["klag"], w["kcurr"], w["klead"]
    ghx, ghu, dghx, dghu = w["ghx"], w["ghu"], w["dghx"], w["dghu"]
    dSigma_e = w["dSigma_e"]
    idx_states = w["idx_states"]
    lead, cur, lag = klead != 0, kcurr != 0, klag != 0
    GAM1 = np.zeros((n, n))
    GAM1[:, lead] = -g1[:, klead[lead] - 1]
    dGAM1 = np.zeros((n, n, mp))
    dGAM1[:, lead, :] = -dg1[:, klead[lead] - 1, :]
    GAM0 = np.zeros((n, n))
    GAM0[:, cur] = g1[:, kcurr[cur] - 1]
    dGAM0 = np.zeros((n, n, mp))
    dGAM0[:, cur, :] = dg1[:, kcurr[cur] - 1, :]

    def select(kvec, sign):
        """d2GAM: the d2g1 entries of the columns in kvec, column replaced by its decision-rule position."""
        where = {int(v) - 1: pos_ for pos_, v in enumerate(kvec) if v != 0}
        out = {}
        for (eq, col, p, q), v in d2g1.items():
            if col in where:
                out[(eq, where[col], p, q)] = sign * v
        return out
    d2GAM1 = select(klead, -1.0)
    d2GAM0 = select(kcurr, 1.0)
    d2GAM2 = select(klag, -1.0)
    d2GAM3 = {}
    for (eq, col, p, q), v in d2g1.items():
        if yy0 <= col:
            d2GAM3[(eq, col - yy0, p, q)] = -v

    def get2(G, m_, n_, p, q):
        out = np.zeros((m_, n_))
        for (r_, c_, pp_, qq_), v in G.items():
            if pp_ == p and qq_ == q:
                out[r_, c_] = v
        return out
    KalmanA = np.zeros((n, n))
    KalmanA[:, idx_states] = ghx
    KalmanB = ghu
    dKalmanA = np.zeros((n, n, mp))
    dKalmanA[:, idx_states, :] = dghx
    MM = GAM0 - _mt(GAM1, KalmanA)
    invMM = _inv(MM)
    mp2 = mp * (mp + 1) // 2
    batch = int(np.floor(np.sqrt(mp2))) if mp2 else 0
    x2x = np.zeros((n * n, mp2))
    QQ = np.zeros((n, n, max(batch, 1)))
    jcount = cum = 0
    for i in range(mp):
        for j in range(i + 1):
            elem1 = get2(d2GAM0, n, n, j, i) - _mt(get2(d2GAM1, n, n, j, i), KalmanA)
            elem1 = get2(d2GAM2, n, n, j, i) - _mt(elem1, KalmanA)
            elemj0 = dGAM0[:, :, j] - _mt(dGAM1[:, :, j], KalmanA)
            elemi0 = dGAM0[:, :, i] - _mt(dGAM1[:, :, i], KalmanA)
            elem2 = _mt(-elemj0, dKalmanA[:, :, i]) - _mt(elemi0, dKalmanA[:, :, j])
            elem2 = elem2 + _mt(_mt(dGAM1[:, :, j], dKalmanA[:, :, i]) + _mt(dGAM1[:, :, i], dKalmanA[:, :, j]), KalmanA)
            elem2 = elem2 + _mt(GAM1, _mt(dKalmanA[:, :, i], dKalmanA[:, :, j]) + _mt(dKalmanA[:, :, j], dKalmanA[:, :, i]))
            QQ[:, :, jcount] = elem1 + elem2
            jcount += 1
            if jcount == batch or (j + 1) * (i + 1) == mp * mp:
                Q_ = QQ[:, :, :jcount] if (j + 1) * (i + 1) == mp * mp else QQ
                xx2 = _ado.sylvester3(MM, -GAM1, KalmanA, Q_)
                flag, icount = 1, 0
                while flag and icount < 4:
                    xx2, flag = _ado.sylvester3a(xx2, MM, -GAM1, KalmanA, Q_)
                    icount += 1
                x2x[:, cum:cum + jcount] = xx2.reshape((n * n, -1), order="F")[:, :jcount]
                cum += jcount
                jcount = 0
                if (j + 1) * (i + 1) == mp * mp:
                    QQ = Q_
    npairs = len(pairs)
    d2KalmanA = np.zeros((n * n, npairs))
    d2Om = np.zeros((n * (n + 1) // 2, npairs))
    icount = 0
    for c, (i, j) in enumerate(pairs):                                   # for j=1:tot, for i=1:j
        if j < offset:
            y = _mt(_mt(KalmanB, d2Sigma_e[:, :, c]), KalmanB, tb=True)
            d2Om[:, c] = _vech(y)
        else:
            jind, iind = j - offset, i - offset
            if i < offset:
                y = (_mt(_mt(dghu[:, :, jind], dSigma_e[:, :, i]), KalmanB, tb=True)
                     + _mt(_mt(KalmanB, dSigma_e[:, :, i]), dghu[:, :, jind], tb=True))
                d2Om[:, c] = _vech(y)
            else:
                dKalmanAj = x2x[:, icount].reshape((n, n), order="F")
                icount += 1
                elem1 = get2(d2GAM0, n, n, iind, jind) - _mt(get2(d2GAM1, n, n, iind, jind), KalmanA)
                elem1 = elem1 - (_mt(dGAM1[:, :, jind], dKalmanA[:, :, iind]) + _mt(dGAM1[:, :, iind], dKalmanA[:, :, jind]))
                elemj0 = dGAM0[:, :, jind] - _mt(dGAM1[:, :, jind], KalmanA) - _mt(GAM1, dKalmanA[:, :, jind])
                elemi0 = dGAM0[:, :, iind] - _mt(dGAM1[:, :, iind], KalmanA) - _mt(GAM1, dKalmanA[:, :, iind])
                elem0 = _mt(elemj0, dghu[:, :, iind]) + _mt(elemi0, dghu[:, :, jind])
                y = _mt(invMM, get2(d2GAM3, n, nexo, iind, jind) - elem0 - _mt(elem1 - _mt(GAM1, dKalmanAj), KalmanB))
                y = (_mt(_mt(y, Sigma_e), KalmanB, tb=True) + _mt(_mt(KalmanB, Sigma_e), y, tb=True)
                     + _mt(_mt(dghu[:, :, jind], Sigma_e), dghu[:, :, iind], tb=True)
                     + _mt(_mt(dghu[:, :, iind], Sigma_e), dghu[:, :, jind], tb=True))
                d2KalmanA[:, c] = dKalmanAj.ravel(order="F")
                d2Om[:, c] = _vech(y)
    return dict(d2KalmanA=d2KalmanA, d2Om=d2Om, d2Yss=d2Yss, d2ys=d2ys, x2x=x2x, d2g1=d2g1, d2Sigma_e=d2Sigma_e)


# ---------------------------------------------------------------------------------------------------- compute_analytic_derivation_info, full_Hess
def derivative_info_full(est, theta, ys, params, ghx, ghu, T, Pstar, Q, H, numerical=False):
    """``compute_analytic_derivation_info`` with ``full_Hess``: the first derivatives of
    :func:`pydyn.analytic_derivation_octave.derivative_info` and ``D2T`` [mm^2 x k(k+1)/2], ``D2Yss`` [mm x k x k],
    ``D2Om``, ``D2P`` [mm(mm+1)/2 x k(k+1)/2] and ``D2H`` [pp x pp x k x k] (estimation order of the parameters)."""
    from .analytic_derivation import _bug
    from .dynare_bugs import dynare_bug
    from .perturbation import dr_ordering
    D = _ado.derivative_info(est, theta, ys, params, ghx, ghu, T, Pstar, Q, H, numerical=numerical)
    D1 = D["derivs"]
    m = est.model
    num2 = None
    if numerical:
        w = D1["_work"]
        num2 = numerical_d2_dynamic_model(m, params, w["indpmodel"], w, D1["order_var"], est.options["gstep"])
    D2 = params_derivs2(m, D1, numerical=num2)
    g = est._groups
    nvx, nvn, ncx, ncn, npar = (len(g[s]) for s in ("vx", "vn", "cx", "cn", "p"))
    k = D["k"]
    order_var, _, _ = dr_ordering(m.lead_lag_incidence)
    n = m.n_endo
    inv = np.empty(n, int)
    inv[order_var] = np.arange(n)
    iv = np.sort(inv[est._restrict])
    mm = len(iv)
    indD2T = np.arange(n * n).reshape((n, n), order="F")
    rowsT = indD2T[np.ix_(iv, iv)].ravel(order="F")
    indD2Om = np.rint(_unvech(np.arange(n * (n + 1) // 2, dtype=float))).astype(int)
    rowsOm = _vech(indD2Om[np.ix_(iv, iv)]).astype(int)
    D2T = D2["d2KalmanA"][rowsT]
    D2Om = D2["d2Om"][rowsOm]
    D2Yss_d = D2["d2Yss"][iv]
    w = D1["_work"]
    bug = _bug(est)
    if (est._calibrated_cov and nvx
            and any(k1 != k2 and kk in (k1, k2) for _, kk, _ in g["vx"] for k1, k2 in est._calibrated_cov)
            and not dynare_bug("ad-calibrated-shock-covariance", bug, est.model)):
        D2Om = _calibrated_shock_cov_correction(est, D1, D2, D2Om, iv)
    n_inserted = nvn + ncn
    if n_inserted > 0:
        totd = nvx + ncx + npar
        e2d = np.full(k, -1)
        e2d[:nvx] = np.arange(nvx)
        e2d[nvx + nvn:nvx + nvn + ncx] = nvx + np.arange(ncx)
        e2d[nvx + nvn + ncx + ncn:] = nvx + ncx + np.arange(npar)
        posd = {pq: c for c, pq in enumerate(_vec_pairs(totd))}
        newT = np.zeros((D2T.shape[0], k * (k + 1) // 2))
        newOm = np.zeros((D2Om.shape[0], k * (k + 1) // 2))
        for c, (jj, ii) in enumerate(_vec_pairs(k)):                      # for ii=1:k, for jj=1:ii
            di, dj = e2d[ii], e2d[jj]
            if di >= 0 and dj >= 0:
                cd = posd[(min(di, dj), max(di, dj))]
                newT[:, c] = D2T[:, cd]
                newOm[:, c] = D2Om[:, cd]
        D2T, D2Om = newT, newOm
    offset = nvx + nvn + ncx + ncn
    D2Yss = np.zeros((mm, k, k))
    D2Yss[:, offset:, offset:] = D2Yss_d
    Hm = np.asarray(H, float)
    pp = Hm.shape[0]
    D2H = np.zeros((pp, pp, k, k))
    D2P = np.zeros(D2Om.shape)
    DT, DP = D["DT"], D["DP"]
    o = est.options
    lik_init = o["lik_init"]
    qz, ct = o["qz_criterium"], o["lyapunov_complex_threshold"]

    def lyap(b):
        return _lyap(T, b, qz, ct)
    jcount = 0
    if lik_init == 1:
        for i in range(nvx):
            for j in range(i + 1):
                D2P[:, jcount] = _vech(lyap(_unvech(D2Om[:, jcount])))
                jcount += 1
    off = nvx
    cal_me = est._calibrated_cov_ME
    for i, (_, kk, _) in enumerate(g["vn"]):
        sigma_k = np.sqrt(Hm[kk, kk])
        D2H[kk, kk, i + off, i + off] = 2
        for j in range(i + off + 1):
            jcount += 1
            if nvx <= j < nvx + nvn and j != i + off:
                kj = g["vn"][j - nvx][1]
                if kj != kk:
                    if (k1k2_in(cal_me, kk, kj)
                            and not dynare_bug("ad-measurement-error-score", bug, est.model)):
                        continue                                          # a calibrated covariance does not move
                    sigma_kj = np.sqrt(Hm[kj, kj])
                    corr_val = Hm[kk, kj] / (sigma_k * sigma_kj)
                    D2H[kk, kj, i + off, j] = corr_val
                    D2H[kj, kk, i + off, j] = corr_val
                    D2H[kk, kj, j, i + off] = corr_val
                    D2H[kj, kk, j, i + off] = corr_val
    off += nvn
    for i in range(ncx):
        DPi = DP[:, :, i + off]
        for j in range(i + off + 1):
            D2Omij = _unvech(D2Om[:, jcount])
            if np.any(D2Omij) and lik_init == 1:
                DTj = DT[:, :, j]
                tmpv = _mt(_mt(DTj, DPi), T, tb=True) + _mt(_mt(T, DPi), DTj, tb=True) + D2Omij
                D2P[:, jcount] = _vech(lyap(tmpv))
            jcount += 1
    off += ncx
    for i, (_, (k1, k2), _) in enumerate(g["cn"]):
        for j in range(i + off + 1):
            jcount += 1
            if nvx <= j < nvx + nvn:
                kj = g["vn"][j - nvx][1]
                if kj == k1:
                    D2H[k1, k2, j, i + off] = np.sqrt(Hm[k2, k2])
                    D2H[k2, k1, j, i + off] = D2H[k1, k2, j, i + off]
                    D2H[k1, k2, i + off, j] = D2H[k1, k2, j, i + off]
                    D2H[k2, k1, i + off, j] = D2H[k1, k2, j, i + off]
                if kj == k2:
                    D2H[k1, k2, j, i + off] = D2H[k1, k2, j, i + off] + np.sqrt(Hm[k1, k1])
                    D2H[k2, k1, j, i + off] = D2H[k1, k2, j, i + off]
                    D2H[k1, k2, i + off, j] = D2H[k1, k2, j, i + off]
                    D2H[k2, k1, i + off, j] = D2H[k1, k2, j, i + off]
    off += ncn
    if lik_init == 1:
        for j in range(npar):
            DTj = DT[:, :, j + off]
            DPj = DP[:, :, j + off]
            for i in range(j + off + 1):
                DTi = DT[:, :, i]
                DPi = DP[:, :, i]
                D2Tij = D2T[:, jcount].reshape((mm, mm), order="F")
                D2Omij = _unvech(D2Om[:, jcount])
                tmp = (_mt(_mt(D2Tij, Pstar), T, tb=True) + _mt(_mt(T, Pstar), D2Tij, tb=True)
                       + _mt(_mt(DTi, DPj), T, tb=True) + _mt(_mt(DTj, DPi), T, tb=True)
                       + _mt(_mt(T, DPj), DTi, tb=True) + _mt(_mt(T, DPi), DTj, tb=True)
                       + _mt(_mt(DTi, Pstar), DTj, tb=True) + _mt(_mt(DTj, Pstar), DTi, tb=True) + D2Omij)
                D2P[:, jcount] = _vech(lyap(tmp))
                jcount += 1
    elif lik_init == 2 and o["Harvey_scale_factor"] == 0 and not dynare_bug("ad-initial-covariance", bug, est.model):
        D2P = D2Om.copy()                                                 # Pstar = R Q R': its second derivative is D2Om
    return dict(D, D2T=D2T, D2Yss=D2Yss, D2Om=D2Om, D2H=D2H, D2P=D2P, d2=D2)


def k1k2_in(pairs, a, b):
    return any((k1 == a and k2 == b) or (k1 == b and k2 == a) for k1, k2 in pairs)


def _calibrated_shock_cov_correction(est, D1, D2, D2Om, iv):
    """``ad-calibrated-shock-covariance`` for the second derivatives: the derivatives of Sigma_e with respect to the shock
    standard deviations without the calibrated covariances (which set_all_parameters keeps constant)."""
    w = D1["_work"]
    g = est._groups
    nvx, ncx, npar = len(g["vx"]), len(g["cx"]), len(g["p"])
    tot = nvx + ncx + npar
    pairs = _vec_pairs(tot)
    ghu = w["ghu"]
    dghu = w["dghu"]
    cal = [(k1, k2) for k1, k2 in est._calibrated_cov if k1 != k2]

    def zero_cal(S):
        S = S.copy()
        for k1, k2 in cal:
            S[k1, k2] = S[k2, k1] = 0.0
        return S
    out = D2Om.copy()
    for c, (i, j) in enumerate(pairs):
        if j < nvx:
            y = _mt(_mt(ghu, zero_cal(D2["d2Sigma_e"][:, :, c])), ghu, tb=True)
        elif i < nvx and j >= nvx + ncx:
            jind = j - nvx - ncx
            S = zero_cal(w["dSigma_e"][:, :, i])
            y = _mt(_mt(dghu[:, :, jind], S), ghu, tb=True) + _mt(_mt(ghu, S), dghu[:, :, jind], tb=True)
        else:
            continue
        out[:, c] = _vech(y[np.ix_(iv, iv)])
    return out


# ---------------------------------------------------------------------------------------------------- the filters with full_Hess
def _trace(M):
    s = 0.0
    for v in np.diag(M):
        s = s + v
    return s


def _q(u, M, v):
    """``u'*M*v``: ``(u'*M)*v``."""
    return _mt(_mt(u.reshape(-1, 1), M, ta=True), v)[0, 0]


def _hesst_ij(e, dei, dej, d2eij, iS, diSi, diSj, d2iSij, dSj, d2Sij):
    """``getHesst_ij`` of computeDLIK.m."""
    a = _trace(_mt(diSi, dSj) + _mt(iS, d2Sij)) + _q(e, d2iSij, e)
    b = _q(dei, diSj, e) + _q(dei, iS, dej) + _q(e, diSi, dej) + _q(e, iS, d2eij)
    return a + 2 * b


def _dkalman(T, DT, DOm, P, DP, DH, z, iF, K):
    """``computeDKalman`` (Z an index vector), Octave's page layout."""
    k = DT.shape[2]
    tmp = P - _mt(K, P[z, :])
    DF = np.zeros(iF.shape + (k,))
    DK = np.zeros(K.shape + (k,))
    DP1 = DP.copy()
    zz = np.ix_(z, z)
    for ii in range(k):
        DF[:, :, ii] = DP1[:, :, ii][zz] + DH[:, :, ii]
        DiF = _mt(_mt(-iF, DF[:, :, ii]), iF)
        DK[:, :, ii] = _mt(DP1[:, z, ii], iF) + _mt(P[:, z], DiF)
        Dtmp = DP1[:, :, ii] - _mt(DK[:, :, ii], P[z, :]) - _mt(K, DP1[z, :, ii])
        DP1[:, :, ii] = (_mt(_mt(DT[:, :, ii], tmp), T, tb=True) + _mt(_mt(T, Dtmp), T, tb=True)
                         + _mt(_mt(T, tmp), DT[:, :, ii], tb=True) + DOm[:, :, ii])
    return DK, DF, DP1


def _d2kalman(A, dA, d2A, d2Om, P0, dP0, d2P1, DH, D2H, z, iF, K0, dK0):
    """``computeD2Kalman``."""
    k = dA.shape[2]
    ns, no = K0.shape
    Pz = P0[z, :]
    tmp = P0 - _mt(K0, Pz)
    d2K = np.zeros((ns, no, k, k))
    d2S = np.zeros((no, no, k, k))
    d2P1 = d2P1.copy()
    zz = np.ix_(z, z)
    c = 0
    for ii in range(k):
        dAi = dA[:, :, ii]
        dFi = dP0[:, :, ii][zz] + DH[:, :, ii]
        diFi = _mt(_mt(-iF, dFi), iF)
        dKi = dK0[:, :, ii]
        for jj in range(ii + 1):
            dAj = dA[:, :, jj]
            dFj = dP0[:, :, jj][zz] + DH[:, :, jj]
            diFj = _mt(_mt(-iF, dFj), iF)
            dKj = dK0[:, :, jj]
            d2Aij = d2A[:, c].reshape((ns, ns), order="F")
            d2Pij = _unvech(d2P1[:, c])
            d2Omij = _unvech(d2Om[:, c])
            d2Fij = d2Pij[zz] + D2H[:, :, jj, ii]
            d2iF = _mt(_mt(-diFi, dFj), iF) - _mt(_mt(iF, d2Fij), iF) - _mt(_mt(iF, dFj), diFi)
            d2Kij = (_mt(d2Pij[:, z], iF) + _mt(P0[:, z], d2iF) + _mt(dP0[:, z, jj], diFi) + _mt(dP0[:, z, ii], diFj))
            d2KCP = (_mt(d2Kij, Pz) + _mt(K0, d2Pij[z, :]) + _mt(dKi, dP0[z, :, jj]) + _mt(dKj, dP0[z, :, ii]))
            dtmpi = dP0[:, :, ii] - _mt(dK0[:, :, ii], Pz) - _mt(K0, dP0[z, :, ii])
            dtmpj = dP0[:, :, jj] - _mt(dK0[:, :, jj], Pz) - _mt(K0, dP0[z, :, jj])
            d2tmp = d2Pij - d2KCP
            d2AtmpA = (_mt(_mt(d2Aij, tmp), A, tb=True) + _mt(_mt(A, d2tmp), A, tb=True) + _mt(_mt(A, tmp), d2Aij, tb=True)
                       + _mt(_mt(dAi, dtmpj), A, tb=True) + _mt(_mt(dAj, dtmpi), A, tb=True)
                       + _mt(_mt(A, dtmpj), dAi, tb=True) + _mt(_mt(A, dtmpi), dAj, tb=True)
                       + _mt(_mt(dAi, tmp), dAj, tb=True) + _mt(_mt(dAj, tmp), dAi, tb=True))
            d2K[:, :, ii, jj] = d2Kij
            d2P1[:, c] = _vech(d2AtmpA + d2Omij)
            d2S[:, :, ii, jj] = d2Fij
            d2K[:, :, jj, ii] = d2Kij
            d2S[:, :, jj, ii] = d2Fij
            c += 1
    return d2K, d2S, d2P1


def _dlik_full(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF, D2a, D2Yss, D2T, D2K, D2F):
    """The full-Hessian part of ``computeDLIK.m`` (after the derivatives of K and F).  Updates ``Da``, ``D2a`` in place;
    returns the score and the Hessian (lower triangle) of the period."""
    mm = T.shape[0]
    Dv = -Da[z, :] - DYss[z, :]
    Hesst = np.zeros((k, k))
    DLIK = np.zeros(k)
    dtmp = np.zeros(Da.shape)
    c = 0
    for ii in range(k):
        dKi = DK[:, :, ii]
        dtmp[:, ii] = Da[:, ii] + _mt(dKi, v).ravel() + _mt(K, Dv[:, ii]).ravel()
        diFi = _mt(_mt(-iF, DF[:, :, ii]), iF)
        for jj in range(ii + 1):
            dFj = DF[:, :, jj]
            diFj = _mt(_mt(-iF, DF[:, :, jj]), iF)
            dKj = DK[:, :, jj]
            d2Kij = D2K[:, :, jj, ii]
            d2Fij = D2F[:, :, jj, ii]
            d2iFij = _mt(_mt(-diFi, dFj), iF) - _mt(_mt(iF, d2Fij), iF) - _mt(_mt(iF, dFj), diFi)
            d2vij = -D2Yss[z, jj, ii] - D2a[z, jj, ii]
            d2tmpij = (D2a[:, jj, ii] + _mt(d2Kij, v).ravel() + _mt(dKj, Dv[:, ii]).ravel() + _mt(dKi, Dv[:, jj]).ravel()
                       + _mt(K, d2vij).ravel())
            D2a[:, jj, ii] = (_mt(D2T[:, c].reshape((mm, mm), order="F"), tmp).ravel() + _mt(DT[:, :, jj], dtmp[:, ii]).ravel()
                              + _mt(DT[:, :, ii], dtmp[:, jj]).ravel() + _mt(T, d2tmpij).ravel())
            D2a[:, ii, jj] = D2a[:, jj, ii]
            Hesst[ii, jj] = _hesst_ij(v, Dv[:, ii], Dv[:, jj], d2vij, iF, diFi, diFj, d2iFij, dFj, d2Fij)
            c += 1
        Da[:, ii] = _mt(DT[:, :, ii], tmp).ravel() + _mt(T, dtmp[:, ii]).ravel()
        t1 = _trace(_mt(iF, DF[:, :, ii]))
        t2 = _mt(_mt((2 * Dv[:, ii]).reshape(1, -1), iF), v)[0, 0]
        t3 = _q(v, _mt(_mt(iF, DF[:, :, ii]), iF), v)
        DLIK[ii] = t1 + t2 - t3
    return DLIK, Hesst


def multivariate_filter_full(Y, a, P, T, QQ, H, z, D, kalman_tol, riccati_tol, presample, rescale, ss_presample_bug=False):
    """``kalman_filter.m`` with ``analytic_Hessian='full'`` (``computeDLIK.m``, ``computeD2Kalman``, then
    ``kalman_filter_ss.m``).  Returns ``(singular, DLIK, Hess)``: the score and ``LIK{3}`` (minus half the second
    derivative of minus twice the log likelihood, symmetric)."""
    from .dynare_bugs import dynare_bug
    from .kalman import _forecast_error_inverse
    pp, smpl = Y.shape
    if not rescale:                                   # the code below, compiled (_ckernels: kalman.c, analytic_derivation.c)
        from . import _ckernel
        res = (_ckernel.ad_filter if _rl.exact() else _ckernel.ad_filter_np)(Y, a, P, T, QQ, H, z, D, kalman_tol, riccati_tol, presample,
                               lambda: dynare_bug("ad-presample-score", ss_presample_bug), True)
        if res is not None:
            return False, res[0], res[1]
    k = D["k"]
    DT, DYss, DOm, DH, DP = D["DT"], D["DYss"], D["DOm"], D["DH"], D["DP"].copy()
    D2T, D2Yss, D2Om, D2H, D2P = D["D2T"], D["D2Yss"], D["D2Om"], D["D2H"], D["D2P"].copy()
    z = np.asarray(z, int)
    mm = T.shape[0]
    Da = np.zeros((mm, k))
    D2a = np.zeros((mm, k, k))
    DLIK = np.zeros(k)
    Hess = np.zeros((k, k))
    Tt = np.ascontiguousarray(T.T)
    oldK = np.inf
    notsteady = True
    t = 0
    zz = np.ix_(z, z)
    K = iF = DK = DF = D2K = D2F = None
    while notsteady and t < smpl:
        v = Y[:, t] - a[z]
        F = P[zz] + H
        res = _forecast_error_inverse(F, kalman_tol, rescale)
        if res is None:
            return True, DLIK, Hess
        _, iF = res
        K = _mt(P[:, z], iF)
        Ptmp = _mt(_mt(T, P - _mt(K, P[z, :])), Tt) + QQ
        tmp = a + _mt(K, v).ravel()
        DK, DF, DP1 = _dkalman(T, DT, DOm, P, DP, DH, z, iF, K)
        D2K, D2F, D2P = _d2kalman(T, DT, D2T, D2Om, P, DP, D2P, DH, D2H, z, iF, K, DK)
        DP = DP1
        DLt, Hesst = _dlik_full(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF, D2a, D2Yss, D2T, D2K, D2F)
        if t >= presample:
            DLIK = DLIK + DLt
            Hess = Hess + Hesst
        a = _mt(T, tmp).ravel()
        P = Ptmp
        notsteady = bool(np.max(np.abs(K.ravel(order="F") - oldK)) > riccati_tol)
        oldK = K.ravel(order="F")
        t += 1
    DLIK = DLIK / 2
    Hess = Hess + np.tril(Hess, -1).T
    Hess = -Hess / 2
    if t < smpl:                                      # kalman_filter_ss.m
        DL2 = np.zeros(k)
        H2 = np.zeros((k, k))
        for s in range(t, smpl):
            v = Y[:, s] - a[z]
            tmp = a + _mt(K, v).ravel()
            DLt, Hesst = _dlik_full(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF, D2a, D2Yss, D2T, D2K, D2F)
            if s >= presample or dynare_bug("ad-presample-score", ss_presample_bug):
                DL2 = DL2 + DLt
                H2 = H2 + Hesst
            a = _mt(T, tmp).ravel()
        DLIK = DLIK + DL2 / 2
        H2 = H2 + np.tril(H2, -1).T
        Hess = Hess + (-H2 / 2)
    return False, DLIK, Hess


def _ucomputedlik(k, indx, zr, Zflag, v, Ki, PZ, F, Da, DYss, DP, DHi, notsteady, D2a, D2Yss, D2Hi, D2P, DDK, DDF, DD2K, DD2F):
    """``univariate_computeDLIK.m`` with ``full_Hess``.  Returns ``(Da, DP1, DLIK, Hesst, D2a, D2P)`` (DDK, DDF, DD2K, DD2F
    updated in place)."""
    mm = Da.shape[0]
    pairs = _vec_pairs(k)
    if Zflag:
        zrow = zr.reshape(1, -1)
        Dv = (_mt(-zrow, Da) - _mt(zrow, DYss)).ravel()
    else:
        Dv = -Da[zr, :] - DYss[zr, :]
    if notsteady:
        if Zflag:
            DF = np.zeros(k)
            DK = np.zeros((mm, k))
            for j in range(k):
                DF[j] = _mt(_mt(zrow, DP[:, :, j]), zrow, tb=True)[0, 0] + DHi[j]
                DK[:, j] = _mt(DP[:, :, j], zrow, tb=True).ravel() / F - PZ * DF[j] / F ** 2
            D2F = np.zeros((k, k))
            D2v = np.zeros((k, k))
            D2K = np.zeros((mm, k, k))
            c = 0
            for j in range(k):
                D2v[:, j] = (_mt(-zrow, D2a[:, :, j]) - _mt(zrow, D2Yss[:, :, j])).ravel()
                for i in range(j + 1):
                    U = _unvech(D2P[:, c])
                    D2F[j, i] = _mt(_mt(zrow, U), zrow, tb=True)[0, 0] + D2Hi[j, i]
                    D2F[i, j] = D2F[j, i]
                    D2K[:, j, i] = (_mt(U, zrow, tb=True).ravel() / F
                                    - _mt(DP[:, :, j], zrow, tb=True).ravel() * DF[i] / F ** 2
                                    - _mt(DP[:, :, i], zrow, tb=True).ravel() * DF[j] / F ** 2
                                    - PZ * D2F[j, i] / F ** 2 + 2 * PZ / F ** 3 * DF[i] * DF[j])
                    D2K[:, i, j] = D2K[:, j, i]
                    c += 1
        else:
            DF = DP[zr, zr, :] + DHi
            DK = DP[:, zr, :] / F - np.outer(PZ, DF) / F ** 2
            D2F = np.zeros((k, k))
            D2K = np.zeros((mm, k, k))
            D2v = -D2a[zr, :, :] - D2Yss[zr, :, :]
            for c, (i, j) in enumerate(pairs):
                U = _unvech(D2P[:, c])
                D2F[j, i] = U[zr, zr] + D2Hi[j, i]
                D2F[i, j] = D2F[j, i]
                D2K[:, i, j] = U[:, zr] / F
                D2K[:, i, j] = (D2K[:, i, j] - PZ * D2F[j, i] / F ** 2 - DP[:, zr, i] * DF[j] / F ** 2
                                - DP[:, zr, j] * DF[i] / F ** 2 + 2 / F ** 3 * PZ * DF[i] * DF[j])
                D2K[:, j, i] = D2K[:, i, j]
        DD2K[:, indx, :, :] = D2K
        DD2F[indx, :, :] = D2F
        DDK[:, indx, :] = DK
        DDF[indx, :] = DF
    else:
        DK = DDK[:, indx, :]
        DF = DDF[indx, :]
        D2K = DD2K[:, indx, :, :]
        D2F = DD2F[indx, :, :]
        if Zflag:
            D2v = np.zeros((k, k))
            for j in range(k):
                D2v[:, j] = (_mt(-zrow, D2a[:, :, j]) - _mt(zrow, D2Yss[:, :, j])).ravel()
        else:
            D2v = -D2a[zr, :, :] - D2Yss[zr, :, :]
    DLIK = DF / F + 2 * Dv / F * v - v ** 2 / F ** 2 * DF
    oDF = np.outer(DF, DF)
    Hesst = (D2F / F - 1 / F ** 2 * oDF + 2 * D2v / F * v + 2 * np.outer(Dv, Dv) / F - 2 * np.outer(DF, Dv) * v / F ** 2
             - v ** 2 / F ** 2 * D2F - 2 * v / F ** 2 * np.outer(Dv, DF) + 2 * v ** 2 / F ** 3 * oDF)
    Da = Da + DK * v + np.outer(Ki, Dv)
    D2a = D2a + D2K * v
    for (i, j) in pairs:
        D2a[:, j, i] = D2a[:, j, i] + DK[:, i] * Dv[j] + DK[:, j] * Dv[i] + Ki * D2v[j, i]
        D2a[:, i, j] = D2a[:, j, i]
    if notsteady:
        DP1 = DP * 0
        D2P = D2P.copy()
        if Zflag:
            for j in range(k):
                DP1[:, :, j] = DP[:, :, j] - np.outer(_mt(DP[:, :, j], zrow, tb=True).ravel(), Ki) - np.outer(PZ, DK[:, j])
            for c, (i, j) in enumerate(pairs):
                U = _unvech(D2P[:, c])
                U = (U - np.outer(_mt(U, zrow, tb=True).ravel(), Ki) - np.outer(_mt(DP[:, :, j], zrow, tb=True).ravel(), DK[:, i])
                     - np.outer(_mt(DP[:, :, i], zrow, tb=True).ravel(), DK[:, j]) - np.outer(PZ, D2K[:, j, i]))
                D2P[:, c] = _vech(U)
        else:
            for j in range(k):
                DP1[:, :, j] = DP[:, :, j] - np.outer(DP[:, zr, j], Ki) - np.outer(PZ, DK[:, j])
            DPZ = DP[:, zr, :]
            for c, (i, j) in enumerate(pairs):
                U = _unvech(D2P[:, c])
                D2PZ = U[:, zr]
                U = U - np.outer(D2PZ, Ki) - np.outer(DPZ[:, j], DK[:, i]) - np.outer(DPZ[:, i], DK[:, j]) - np.outer(PZ, D2K[:, j, i])
                D2P[:, c] = _vech(U)
    else:
        DP1 = DP
    return Da, DP1, DLIK, Hesst, D2a, D2P


def _ucomputedstate(k, a, P, T, Da, DP, DT, DOm, notsteady, D2a, D2P, D2T, D2Om):
    """``univariate_computeDstate.m`` with the second derivatives."""
    mm = T.shape[0]
    Da1 = Da * 0
    DP1 = DP * 0
    for j in range(k):
        Da1[:, j] = _mt(T, Da[:, j]).ravel() + _mt(DT[:, :, j], a).ravel()
        if notsteady:
            DP1[:, :, j] = (_mt(_mt(T, DP[:, :, j]), T, tb=True) + _mt(_mt(DT[:, :, j], P), T, tb=True)
                            + _mt(_mt(T, P), DT[:, :, j], tb=True))
    if notsteady:
        DP1 = DP1 + DOm
    else:
        DP1 = DP
    D2a = D2a.copy()
    D2P = D2P.copy()
    for c, (i, j) in enumerate(_vec_pairs(k)):
        D2Tc = D2T[:, c].reshape((mm, mm), order="F")
        D2a[:, j, i] = (_mt(DT[:, :, i], Da[:, j]).ravel() + _mt(DT[:, :, j], Da[:, i]).ravel() + _mt(T, D2a[:, j, i]).ravel()
                        + _mt(D2Tc, a).ravel())
        D2a[:, i, j] = D2a[:, j, i]
        if notsteady:
            U = _unvech(D2P[:, c])
            U = (_mt(_mt(T, U), T, tb=True) + _mt(_mt(DT[:, :, i], DP[:, :, j]), T, tb=True)
                 + _mt(_mt(T, DP[:, :, j]), DT[:, :, i], tb=True) + _mt(_mt(DT[:, :, j], DP[:, :, i]), T, tb=True)
                 + _mt(_mt(T, DP[:, :, i]), DT[:, :, j], tb=True) + _mt(_mt(DT[:, :, j], P), DT[:, :, i], tb=True)
                 + _mt(_mt(DT[:, :, i], P), DT[:, :, j], tb=True) + _mt(_mt(D2Tc, P), T, tb=True)
                 + _mt(_mt(T, P), D2Tc, tb=True) + _unvech(D2Om[:, c]))
            D2P[:, c] = _vech(U)
    return Da1, DP1, D2a, D2P


def univariate_filter_full(Y, a, P, T, QQ, H1, Z, Zflag, D, kalman_tol, riccati_tol, presample, ss_presample_bug=False):
    """``univariate_kalman_filter.m`` (and ``_ss``) with ``analytic_Hessian='full'``.  ``D["DH"]``: ``(pp, k)``,
    ``D["D2H"]``: ``(pp, k, k)``.  Returns ``(nan_flag, DLIK, Hess)`` (``LIK{3}``)."""
    from .dynare_bugs import dynare_bug
    if not Zflag and _rl.regroup():
        res = _ckernel.ad_univariate(Y, a, P, T, QQ, H1, Z, D, kalman_tol, riccati_tol, presample,
                                     lambda: dynare_bug("ad-presample-score", ss_presample_bug), True)
        if res is not None:
            return 0.0, res[0], res[1]
    pp, smpl = Y.shape
    k = D["k"]
    mm = T.shape[0]
    DT, DYss, DOm, DH, DP = D["DT"], D["DYss"], D["DOm"], D["DH"], D["DP"].copy()
    D2T, D2Yss, D2Om, D2H, D2P = D["D2T"], D["D2Yss"], D["D2Om"], D["D2H"], D["D2P"].copy()
    Da = np.zeros((mm, k))
    D2a = np.zeros((mm, k, k))
    DLIK = np.zeros(k)
    Hess = np.zeros((k, k))
    DDK = np.zeros((mm, pp, k))
    DDF = np.zeros((pp, k))
    DD2K = np.zeros((mm, pp, k, k))
    DD2F = np.zeros((pp, k, k))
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
            pe = Y[i, t] - _mt(zr.reshape(1, -1), a)[0, 0]
            PZ = _mt(PM, zr).ravel()
            Fi = _mt(zr.reshape(1, -1), PZ)[0, 0] + H1[i]
        else:
            zr = int(zi_[i])
            pe = Y[i, t] - a[zr]
            PZ = PM[:, zr].copy()
            Fi = PZ[zr] + H1[i]
        return zr, pe, PZ, Fi

    while notsteady and t < smpl:
        P = (P + P.T) / 2
        for i in range(pp):
            zr, pe, PZ, Fi = obs(P, i)
            if Fi > kalman_tol:
                Ki = PZ / Fi
                K[:, i] = Ki
                Da, DP, DLt, Hesst, D2a, D2P = _ucomputedlik(k, i, zr, Zflag, pe, Ki, PZ, Fi, Da, DYss, DP, DH[i, :], True, D2a,
                                                             D2Yss, D2H[i], D2P, DDK, DDF, DD2K, DD2F)
                if t >= presample:
                    DLIK = DLIK + DLt
                    Hess = Hess + Hesst
                a = a + Ki * pe
                P = P - np.outer(PZ, Ki)
                P = (P + P.T) / 2
            elif Fi < 0:
                return np.nan, DLIK, Hess
        Da, DP, D2a, D2P = _ucomputedstate(k, a, P, T, Da, DP, DT, DOm, True, D2a, D2P, D2T, D2Om)
        a = _mt(T, a).ravel()
        P = _mt(_mt(T, P), T, tb=True) + QQ
        diff = np.abs(K.ravel(order="F") - oldK)
        notsteady = bool(np.nanmax(diff) > riccati_tol) if not np.all(np.isnan(diff)) else False
        oldK = K.ravel(order="F").copy()
        t += 1
    DLIK = DLIK / 2
    Hess = -Hess / 2
    if t < smpl:                                      # univariate_kalman_filter_ss.m
        DL2 = np.zeros(k)
        H2 = np.zeros((k, k))
        while t < smpl:
            PP = P
            for i in range(pp):
                zr, pe, PPZ, Fi = obs(PP, i)
                if Fi > kalman_tol:
                    Ki = PPZ / Fi
                    a = a + Ki * pe
                    PP = PP - np.outer(PPZ, Ki)
                    Da, _, DLt, Hesst, D2a, _ = _ucomputedlik(k, i, zr, Zflag, pe, Ki, PPZ, Fi, Da, DYss, DP, DH[i, :], False,
                                                             D2a, D2Yss, D2H[i], D2P, DDK, DDF, DD2K, DD2F)
                    if t >= presample or dynare_bug("ad-presample-score", ss_presample_bug):
                        DL2 = DL2 + DLt
                        H2 = H2 + Hesst
            Da, _, D2a, _ = _ucomputedstate(k, a, P, T, Da, DP, DT, None, False, D2a, D2P, D2T, None)
            a = _mt(T, a).ravel()
            t += 1
        DLIK = DLIK + DL2 / 2
        Hess = Hess + (-H2 / 2)
    return 0.0, DLIK, Hess


# ---------------------------------------------------------------------------------------------------- priordens, second derivatives
def prior_d2(prior, x):
    """``d2lprior`` of ``priordens.m`` (the diagonal): Octave's ``.^`` of a vector (``x.*x``, ``x.*x.*x``) where two or more
    priors share a shape, the C library's ``pow`` for a single one."""
    x = np.asarray(x, float)
    out = np.zeros(len(prior))
    shapes = np.asarray(prior.shape)
    exact = _rl.exact()

    def p2(u, vec):
        return u * u if (vec and exact) else u ** 2

    def p3(u, vec):
        return u * u * u if (vec and exact) else u ** 3
    for i, sh in enumerate(prior.shape):
        vec = int(np.sum(shapes == sh)) > 1
        xi, p3_, p4_, p6, p7 = x[i], prior.p3[i], prior.p4[i], prior.p6[i], prior.p7[i]
        if sh == 1:
            out[i] = (-(p6 - 1) / p2(xi - p3_, vec) - (p7 - 1) / p2(p4_ - xi, vec)) if (xi - p3_ > 0 and xi - p4_ < 0) else -np.inf
        elif sh == 2:
            u = xi - p3_
            out[i] = (-(p6 - 1) / p2(u, vec)) if u > 0 else -np.inf
        elif sh == 3:
            out[i] = -p2(1.0 / p7, vec)
        elif sh == 4:
            u = xi - p3_
            out[i] = ((p7 + 1) / p2(u, vec) - 3 * p6 / u ** 4) if u > 0 else -np.inf
        elif sh == 6:
            u = xi - p3_
            out[i] = (.5 * (p7 + 2) / p2(u, vec) - p6 / p3(u, vec)) if u > 0 else -np.inf
        elif sh == 8:                                                   # lpdfgweibull.m
            if not xi - p3_ >= 0:
                out[i] = np.nan
            elif abs(p6 - 1) < 1e-12 and xi - p3_ < 1e-12:
                out[i] = np.nan                                           # left at NaN by lpdfgweibull.m
            else:
                x0 = xi - p3_
                x1 = x0 / p7
                x2 = x1 ** p6
                x3 = (p6 - 1) / x0
                x4 = p6 * x2 / x1 / p7
                out[i] = -x3 / x0 - (p6 - 1) * x4 / x1 / p7
    return out


# ---------------------------------------------------------------------------------------------------- dsge_likelihood with analytic_Hessian='full'
def full_hessian(est, theta):
    """``hh`` of dynare_estimation_1.m after the optimiser with ``analytic_derivation``: the fifth output of ``dsge_likelihood``
    called with ``analytic_Hessian='full'`` (minus the analytic Hessian of the log likelihood minus the second derivative of
    the log prior).  Raises :class:`NotPorted` where the second derivatives are not available (the caller then
    differentiates the analytic score numerically)."""
    from . import kalman
    from .analytic_derivation import _bug, _numerical_mode, check_data, AnalyticDerivationError
    from .dynare_bugs import dynare_bug
    from .perturbation import dr_ordering
    check_data(est)
    if est.missing:
        raise NotPorted("missing observations")
    _ado.available(est.model)
    numerical = _numerical_mode(est)               # analytic_derivation_mode = -2: hessian_sparse of the steady state and Jacobian
    o = est.options
    theta = np.asarray(theta, float)
    fval, code, _ = est.objective(theta)               # dsge_likelihood evaluates the likelihood at the same time
    if code:
        raise NotPorted(f"the objective is not defined at the mode (info {code})")
    Q, Hm = est.covariances(theta)
    ys, G, Hs, params = est.solve(theta)
    r = est._restrict
    T, R, z = G[np.ix_(r, r)], Hs[r, :], est._mf
    if est._filter_initial_state(ys, params) is not None:
        raise AnalyticDerivationError("analytic_derivation with a filter_initial_state block is not supported")
    order_var, state_var, _ = dr_ordering(est.model.lead_lag_incidence)
    ghx = G[np.ix_(order_var, state_var)]
    ghu = Hs[order_var, :]
    const = ys[est._obs_decl]
    Y = est._observed(const, params)
    QQ = _mt(_mt(R, Q), R.T)
    mm = T.shape[0]
    pp = len(z)
    if o["lik_init"] == 1:
        hit = est.__dict__.get("_ad_lik_P")
        P0 = hit[1] if (hit is not None and hit[0] == theta.tobytes()) else kalman.lyapunov_solver(est.model, T, R, Q, o, QQ=QQ)
    else:
        P0 = o["Harvey_scale_factor"] * np.eye(mm)
        if o["Harvey_scale_factor"] == 0:
            P0 = _mt(_mt(T, P0), T, tb=True) + QQ
    D = derivative_info_full(est, theta, ys, params, ghx, ghu, T, P0, Q, Hm, numerical=numerical)
    a0 = np.zeros(mm)
    pre = int(o["presample"])
    kt, rt = o["kalman_tol"], o["riccati_tol"]
    bug = _bug(est)
    k = D["k"]
    if est.last_filter == "multivariate":
        singular, DLIK, LH = multivariate_filter_full(Y, a0, P0, T, QQ, Hm, z, D, kt, rt, pre,
                                                      bool(o["rescale_prediction_error_covariance"]), bug)
        if singular:
            raise NotPorted("the multivariate filter hit a singular forecast-error covariance")
    else:
        correlated = not bool(np.all(np.abs(Hm - np.diag(np.diag(Hm))) < 1e-14))
        if est._groups["cn"] and not correlated and not dynare_bug("ad-univariate-correlation", bug, est.model):
            correlated = True
        if np.all(Hm == 0):
            Du = dict(D, DH=np.zeros((pp, k)), D2H=np.zeros((pp, k, k)))
            H1, Zi, Zflag, Tu, QQu, Pu, au = np.zeros(pp), z, False, T, QQ, P0, a0
        elif not correlated:
            Du = dict(D, DH=np.stack([D["DH"][j, j, :] for j in range(pp)]),
                      D2H=np.stack([D["D2H"][j, j, :, :] for j in range(pp)]))
            H1, Zi, Zflag, Tu, QQu, Pu, au = np.diag(Hm).copy(), z, False, T, QQ, P0, a0
        else:
            n2 = mm + pp
            Z1 = np.zeros((pp, mm))
            Z1[np.arange(pp), z] = 1.0
            Zi, Zflag = np.hstack([Z1, np.eye(pp)]), True
            Tu = np.zeros((n2, n2))
            Tu[:mm, :mm] = T
            QQu = np.zeros((n2, n2))
            QQu[:mm, :mm] = QQ
            QQu[mm:, mm:] = Hm
            Pu = np.zeros((n2, n2))
            Pu[:mm, :mm] = P0
            Pu[mm:, mm:] = Hm
            au = np.zeros(n2)
            H1 = np.zeros(pp)
            DTa = np.zeros((n2, n2, k))
            DTa[:mm, :mm] = D["DT"]
            DYa = np.zeros((n2, k))
            DYa[:mm] = D["DYss"]
            DOa = np.zeros((n2, n2, k))
            DOa[:mm, :mm] = D["DOm"]
            DOa[mm:, mm:] = D["DH"]
            DPa = np.zeros((n2, n2, k))
            DPa[:mm, :mm] = D["DP"]
            DPa[mm:, mm:] = D["DH"]
            ncols = D["D2T"].shape[1]
            rg, cg = np.meshgrid(np.arange(mm), np.arange(mm), indexing="ij")
            aug_vec_idx = (cg.ravel(order="F")) * n2 + rg.ravel(order="F")
            D2Ta = np.zeros((n2 * n2, ncols))
            D2Ta[aug_vec_idx] = D["D2T"]
            D2Ya = np.zeros((n2, k, k))
            D2Ya[:mm] = D["D2Yss"]
            idx_vech = np.rint(_unvech(np.arange(n2 * (n2 + 1) // 2, dtype=float))).astype(int)
            orig = _vech(idx_vech[:mm, :mm]).astype(int)
            hidx = _vech(idx_vech[mm:, mm:]).astype(int)
            D2Oa = np.zeros((n2 * (n2 + 1) // 2, ncols))
            D2Oa[orig] = D["D2Om"]
            D2Pa = np.zeros((n2 * (n2 + 1) // 2, ncols))
            D2Pa[orig] = D["D2P"]
            for c, (jj, ii) in enumerate(_vec_pairs(k)):
                D2Hij = D["D2H"][:, :, jj, ii]
                if np.any(D2Hij):
                    D2Oa[hidx, c] = _vech(D2Hij)
                    D2Pa[hidx, c] = _vech(D2Hij)
            Du = dict(D, DT=DTa, DYss=DYa, DOm=DOa, DP=DPa, DH=np.zeros((pp, k)), mm=n2, D2T=D2Ta, D2Yss=D2Ya, D2Om=D2Oa,
                      D2P=D2Pa, D2H=np.zeros((pp, k, k)))
        nan, DLIK, LH = univariate_filter_full(Y, au, Pu, Tu, QQu, H1, Zi, Zflag, Du, kt, rt, pre, bug)
        if np.isnan(nan):
            raise NotPorted("the univariate filter found a negative forecast-error variance")
    Hess = -LH
    d2 = prior_d2(est.prior, theta)
    Hess = Hess - np.diag(d2)
    return Hess
