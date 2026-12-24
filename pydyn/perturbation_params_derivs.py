# This file is part of pydyn.
#
# It follows matlab/+identification/{get_perturbation_params_derivs, get_perturbation_params_derivs_numerical_objective, fjaco}.m of
# Dynare 7.2 (Copyright (C) 2019-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Parameter derivatives of the perturbation solution at orders 1 to 3 (``identification.get_perturbation_params_derivs``).

:func:`solution_derivatives` returns Dynare's ``DERIVS`` (``dYss``, ``dSigma_e``, ``dghx`` ... ``dghuss``, ``dOm``; decision-rule order,
parameters on the last axis: standard errors, correlations, model parameters).  Order 1 is :mod:`pydyn.params_derivs`.

The decision rules of order 2 and 3 solve equations that are linear in the rule itself, for example

    A ghxx + B ghxx (ghx_ (x) ghx_) + g2 (zx (x) zx) = 0.

Dynare writes out the product rule of every term.  Here the left-hand side is evaluated once on complex numbers whose imaginary part is
``h = 1e-30`` times the derivative of everything that is known already (the model's derivatives, the rules of lower order, ``Sigma_e``),
the rule itself held fixed: the imaginary part over ``h`` is the derivative, exact to rounding, and the same linear equation gives the
derivative of the rule.  The total derivatives of ``g1``, ``g2`` and ``g3`` with respect to the parameters come the same way from the
model's functions at ``(p + i h, ys + i h dys)``, so that no fourth derivatives of the model are needed.

``mode`` is ``options_.analytic_derivation_mode``: 0 as described (1, Kronecker products, is order 1 only and becomes 0 above, as in
Dynare), -1 two-sided finite differences of the whole solution, -2 finite differences of the steady state and the model's derivatives
only."""
from __future__ import annotations

import itertools

import numpy as np
from scipy import linalg, sparse

from .params_derivs import H_STEP, ParamsDerivsError, _check_analytic, _complex_eval, perturbation_params_derivs
from .model import _deriv_fn
from .perturbation import dr_ordering

__all__ = ["solution_derivatives", "RULES", "ParamsDerivsError", "AS_DYNARE", "as_dynare"]

#: Believed Dynare 7.2 bugs in the parameter derivatives at order 3 that wait for a ruling: both modes follow Dynare as long as the key is
#: in the set.  Take a key out (and register the bug) to have the default mode use the corrected branch.
AS_DYNARE = {
    "order3-ghuss-permutation",                  # get_perturbation_params_derivs.m: P_uu_u turns three indices round instead of swapping two
    "order3-last-shock-fourth-moment",           # pruned_state_space_system.m: jp2 < (stderrparam_nbr+corrparam_nbr), should be <=
    "order3-autocovariance-derivative",          # pruned_state_space_system.m: Var_zi is updated before dVar_zi uses it
    "order3-spectrum-shock-parameters",          # get_jacobians.m: the rules do not move with the standard deviations and correlations
    "order3-dynamic-model-dg3",                  # get_jacobians.m: dg2 in the place of dg3
}


def as_dynare(key, replicate_dynare_bugs=False):
    """Whether to do as Dynare 7.2 does for the believed bug ``key``."""
    return bool(replicate_dynare_bugs) or key in AS_DYNARE

#: the decision rules by order, with the kinds of their columns
RULES = {1: ("ghx", "ghu"), 2: ("ghxx", "ghxu", "ghuu", "ghs2"), 3: ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")}
_COLS = {"ghx": "x", "ghu": "u", "ghxx": "xx", "ghxu": "xu", "ghuu": "uu", "ghs2": "", "ghxxx": "xxx", "ghxxu": "xxu", "ghxuu": "xuu",
         "ghuuu": "uuu", "ghxss": "x", "ghuss": "u"}


class _Tensor:
    """The model's second or third derivatives with all symmetric entries, contracted with dense matrices: ``g (a (x) b [(x) c])``."""

    def __init__(self, rows, cols, n, nz):
        cols = np.asarray(cols, int)
        k = cols.shape[1]
        r, c, src = [], [], []
        for p in itertools.permutations(range(k)):
            r.append(np.asarray(rows, int))
            c.append(cols[:, p])
            src.append(np.arange(len(rows)))
        r, c, src = np.concatenate(r), np.concatenate(c), np.concatenate(src)
        key = r.copy()
        for j in range(k):
            key = key * nz + c[:, j]
        _, first = np.unique(key, return_index=True)
        r, c, self.src = r[first], c[first], src[first]
        # contraction from the last index: the distinct (row, leading indices) are the rows of a sparse matrix
        self.steps, lead = [], r
        for j in range(k - 1):
            lead = lead * nz + c[:, j]
        levels = [lead]
        for _ in range(k - 1):
            levels.append(np.unique(levels[-1]) // nz)
        self.n, self.nz, self.k = n, nz, k
        u, pos = np.unique(lead, return_inverse=True)
        self.first = (pos, c[:, -1], len(u))
        for _ in range(k - 1):
            up = u // nz
            v, pos = np.unique(up, return_inverse=True)
            self.steps.append((pos, u % nz, len(v)))
            u = v
        self.rows = u
        # the sparse matrices of the contractions: the pattern of the first (its values come with the call), the sums of the others
        pos, col, m = self.first
        o = sparse.csr_matrix((np.arange(1.0, len(pos) + 1), (pos, col)), shape=(m, nz))
        self.src = self.src[o.data.astype(int) - 1]
        self.first = o.indices, o.indptr, (m, nz)
        self.steps = [(col, len(pos), m, sparse.csr_matrix((np.ones(len(pos)), (pos, np.arange(len(pos)))), shape=(m, len(pos))))
                      for pos, col, m in self.steps]

    def __call__(self, vals, *z):
        """``vals`` the values of the entries given to the constructor; ``z`` one matrix (nz x m_j) per index: array n x m_1 x ... x m_k."""
        indices, indptr, shape = self.first
        t = sparse.csr_matrix((vals[self.src], indices, indptr), shape=shape) @ z[-1]           # lead x m_k
        for (col, k, m, w), zz in zip(self.steps, z[-2::-1]):
            # t[l, rest] * zz[col(l), :], summed over the entries with the same leading indices
            t = np.asarray(t)
            tail = t.shape[1:]
            q = (zz[col][:, :, None] * t.reshape(k, 1, -1)).reshape(k, -1)
            t = (w @ q).reshape((m, zz.shape[1]) + tail)
        out = np.zeros((self.n,) + t.shape[1:], dtype=t.dtype)
        out[self.rows] = t
        return out


def _mul(X, *f):
    """``X (f_1 (x) ... (x) f_k)`` for a tensor ``X`` [n x r_1 x ... x r_k]."""
    for j, a in enumerate(f):
        X = np.moveaxis(np.tensordot(X, a, axes=(1 + j, 0)), -1, 1 + j)
    return X


class _System:
    """The equations of the decision rules, in declaration order (rows and variables), columns of the states in ``state_var``."""

    def __init__(self, model, state_var, order, replicate_dynare_bugs=False):
        self.replicate = replicate_dynare_bugs
        self.n, self.nu, self.s, self.ns = model.n_endo, model.n_exo, np.asarray(state_var, int), len(state_var)
        self.nz = 3 * self.n + self.nu
        self.order = order

    def z(self, **p):
        """Rows of the dynamic model's arguments (y(-1), y, y(+1), exogenous); missing parts are zero."""
        a = next(iter(p.values()))
        out = np.zeros((self.nz,) + a.shape[1:], dtype=np.result_type(*p.values()))
        n = self.n
        for k, v in p.items():
            out[{"lag": self.s, "cur": slice(n, 2 * n), "lead": slice(2 * n, 3 * n), "exo": slice(3 * n, None)}[k]] = v
        return out

    def matrices(self, g1, gx):
        n = self.n
        A = np.array(g1[:, n:2 * n])
        A[:, self.s] = A[:, self.s] + g1[:, 2 * n:3 * n] @ gx
        return A, g1[:, 2 * n:3 * n]

    def lowest(self, r):
        """``zx``, ``zu``."""
        x, u, s = r["ghx"], r["ghu"], self.s
        return (self.z(lag=np.eye(self.ns), cur=x, lead=x @ x[s]), self.z(cur=u, lead=x @ u[s], exo=np.eye(self.nu)))

    def order2(self, g1, g2, r, Sigma, want):
        """Left-hand sides of the equations of ``ghxx``, ``ghxu``, ``ghuu``, ``ghs2``."""
        A, B = self.matrices(g1, r["ghx"])
        s, X = self.s, r["ghxx"]
        zx, zu = self.lowest(r)
        f = {"x": r["ghx"][s], "u": r["ghu"][s]}
        zz = {"x": zx, "u": zu}
        out = {}
        for name in want:
            if name == "ghs2":
                up = self.z(lead=r["ghu"])
                out[name] = (A + B) @ r[name] + np.tensordot(g2(up, up) + np.tensordot(B, r["ghuu"], 1), Sigma, 2)
                continue
            a, b = _COLS[name]
            out[name] = np.tensordot(A, r[name], 1) + np.tensordot(B, _mul(X, f[a], f[b]), 1) + g2(zz[a], zz[b])
        return out

    def order3(self, g1, g2, g3, r, Sigma, want):
        """Left-hand sides of the equations of ``ghxxx`` ... ``ghuss``."""
        A, B = self.matrices(g1, r["ghx"])
        s, X, x = self.s, r["ghxxx"], r["ghx"]
        zx, zu = self.lowest(r)
        f = {"x": x[s], "u": r["ghu"][s]}
        zz = {"x": zx, "u": zu}
        second = {"xx": r["ghxx"], "xu": r["ghxu"], "uu": r["ghuu"]}
        second["ux"] = np.swapaxes(second["xu"], 1, 2)
        z2 = {k: self.z(cur=v, lead=_mul(r["ghxx"], f[k[0]], f[k[1]]) + np.tensordot(x, v[s], 1)) for k, v in second.items()}
        Bxx = np.tensordot(B, r["ghxx"], 1)
        flat = lambda t: t.reshape(t.shape[0], -1)

        def pair(a, bc):
            """``g2 (z_a (x) z_bc) + fyp ghxx (gh_a (x) gh_bc)``: first index a."""
            t = g2(zz[a], flat(z2[bc])) + _mul(Bxx, f[a], flat(second[bc][s]))
            return t.reshape(t.shape[:2] + z2[bc].shape[1:])

        out = {}
        for name in [k for k in want if len(_COLS[k]) == 3]:
            a, b, c = _COLS[name]
            t = np.tensordot(A, r[name], 1) + np.tensordot(B, _mul(X, f[a], f[b], f[c]), 1) + g3(zz[a], zz[b], zz[c])
            t = t + pair(a, b + c) + np.moveaxis(pair(b, a + c), 1, 2) + np.moveaxis(pair(c, a + b), 1, 3)
            out[name] = t
        want = [k for k in want if len(_COLS[k]) == 1]
        if not want:
            return out
        ss = r["ghs2"][:, None]
        zss = self.z(cur=ss, lead=ss + x @ ss[s])
        up, upup = self.z(lead=r["ghu"]), self.z(lead=r["ghuu"])
        I = np.eye(self.nu)
        for name in want:
            a = _COLS[name]
            m = f[a].shape[1]
            zup = self.z(lead=_mul(r["ghxu"], f[a], I))                                                  # z x a x u'
            t = np.tensordot(A, r[name], 1) + np.tensordot(B, _mul(r["ghxss"], f[a]), 1)
            t = t + _mul(Bxx, f[a], ss[s])[:, :, 0] + g2(zz[a], zss)[:, :, 0]
            F = g3(zz[a], up, up)
            q = g2(flat(zup), up).reshape(self.n, m, self.nu, self.nu)
            # the second order of the two shocks; Dynare's permutation P_uu_u shifts all three indices round instead
            other = np.transpose(q, (0, 2, 3, 1)) if name == "ghuss" and as_dynare("order3-ghuss-permutation", self.replicate) else np.swapaxes(q, 2, 3)
            F = F + q + other + g2(zz[a], flat(upup)).reshape(self.n, m, self.nu, self.nu)
            F = F + np.tensordot(B, _mul(r["ghxuu"], f[a], I, I), 1)
            out[name] = t + np.tensordot(F, Sigma, ([2, 3], [0, 1]))
        return out


def _finite_differences(model, indpmodel, params, x, dynatol_x, order):
    """``fjaco.m`` on ``[Yss; g1; g2; g3]``: the steady state and the values of the model's derivatives, two-sided differences."""
    from .steady import steady_state
    dys, dg = np.zeros((model.n_endo, len(indpmodel))), []
    for j, jp in enumerate(indpmodel):
        h = dynatol_x * max(abs(params[jp]), 1.0)
        a, b = params[jp] + h, params[jp] - h
        v = []
        for t in (a, b):
            p = np.array(params, float)
            p[jp] = t
            ys, pp = steady_state(model, p)
            ys = np.asarray(ys, float)
            v.append([ys] + [model.dynamic_sparse_derivs(k, np.tile(ys, 3), x, pp, ys)[2] for k in range(1, order + 1)])
        d = [(p - q) / (a - b) for p, q in zip(*v)]
        dys[:, j] = d[0]
        dg.append(d[1:])
    return dys, dg


def _solve_rules(A, B, f, name, D, S):
    """The rule's derivative from its equation: ``A X + B X (f (x) ... (x) f) = -D`` for ``ghxx``, ``ghxxx`` and ``ghxss``, ``A X = -D``
    for the others and ``(A + B) X = -D`` for ``ghs2``."""
    from .second_order import gensylv
    n = A.shape[0]
    if name in ("ghxx", "ghxxx", "ghxss"):
        k = len(_COLS[name])
        return gensylv(k, A, B, f, -D.reshape(n, -1)).reshape(D.shape)
    lu = S["AB" if name == "ghs2" else "A"]
    return -linalg.lu_solve(lu, D.reshape(n, -1)).reshape(D.shape)


def hold_covariances(D, pairs):
    """The entries of ``dSigma_e`` of calibrated covariances are zero for the standard deviations' parameters."""
    ghu = D["ghu"] if "ghu" in D else None
    for i, k in enumerate(D["indpstderr"]):
        moved = [(a, b) for a, b in pairs if a != b and k in (a, b)]
        for a, b in moved:
            D["dSigma_e"][a, b, i] = D["dSigma_e"][b, a, i] = 0.0
        if moved and ghu is not None:
            D["dOm"][:, :, i] = ghu @ D["dSigma_e"][:, :, i] @ ghu.T


def solution_derivatives(model, dr, Sigma_e, indpmodel, indpstderr=(), indpcorr=(), order=1, params=None, mode=0,
                         qz_criterium=1 + 1e-6, dynatol_x=1e-5, rules=None, held_covariances=(), replicate_dynare_bugs=False):
    """``DERIVS`` of ``get_perturbation_params_derivs.m`` (without ``d2flag``) at the solution ``dr`` (Dynare's layout, decision-rule
    order) computed at ``params``.  ``indpmodel``: 0-based model parameters; ``indpstderr``: shocks; ``indpcorr``: pairs of shocks.

    ``held_covariances``: pairs of shocks whose covariance is calibrated and stays where it is when a standard deviation moves (Dynare moves
    it as if the correlation were fixed).  ``replicate_dynare_bugs``: ``dghuss`` with Dynare's wrong permutation of the shocks (modes 0, -2).  ``rules(params, Sigma_e) -> dr`` solves the model (steady state included); only ``mode=-1`` calls it.  Raises
    :class:`~pydyn.params_derivs.ParamsDerivsError` where a function of the model has no complex-step derivative (modes -1 and -2 need none)."""
    if model.n_exo_det:
        raise ParamsDerivsError("'get_perturbation_params_derivs': not compatible with deterministic exogenous variables, please declare "
                                "as endogenous.")
    indpmodel = np.asarray(indpmodel, int).ravel()
    ys = np.asarray(dr["ys"], float).ravel()
    params = np.asarray(model.params if params is None else params, float)
    saved = model.Sigma_e
    try:
        model.Sigma_e = np.asarray(Sigma_e, float)
        base = perturbation_params_derivs(model, indpmodel, indpstderr, indpcorr, ys=ys, params=params, qz_criterium=qz_criterium,
                                          numerical=mode < 0, dynatol_x=dynatol_x, kron=mode == 1 and order == 1)
    finally:
        model.Sigma_e = saved
    n0 = len(base["indpstderr"]) + len(base["indpcorr"])
    base["n_shock_params"] = n0
    hold_covariances(base, held_covariances)
    if mode == -1:
        _all_numerical(base, model, dr, Sigma_e, indpmodel, order, params, dynatol_x, rules)
        return base
    if order == 1:
        return base
    _higher(base, model, dr, np.asarray(Sigma_e, float), indpmodel, order, params, ys, mode, dynatol_x, replicate_dynare_bugs)
    return base


def _all_numerical(out, model, dr, Sigma_e, indpmodel, order, params, dynatol_x, rules):
    """``analytic_derivation_mode = -1``: ``fjaco`` on the solution (the derivatives of the rules with respect to the shocks' parameters
    are differences of equal numbers at order 1; at higher orders only ``ghs2``, ``ghxss`` and ``ghuss`` move)."""
    names = [k for o in range(1, order + 1) for k in RULES[o]]
    n0, ntot = out["n_shock_params"], out["dSigma_e"].shape[2]
    x0 = list(np.sqrt(np.diag(Sigma_e))[out["indpstderr"]])
    sd = np.sqrt(np.diag(Sigma_e))
    x0 += [Sigma_e[i, j] / (sd[i] * sd[j]) for i, j in out["indpcorr"]]
    x0 += list(params[indpmodel])
    corr = Sigma_e / np.outer(np.where(sd > 0, sd, 1.0), np.where(sd > 0, sd, 1.0))
    np.fill_diagonal(corr, 1.0)

    def at(j, v):
        p, s, c = np.array(params, float), sd.copy(), corr.copy()
        if j < len(out["indpstderr"]):
            s[out["indpstderr"][j]] = v
        elif j < n0:
            a, b = out["indpcorr"][j - len(out["indpstderr"])]
            c[a, b] = c[b, a] = v
        else:
            p[indpmodel[j - n0]] = v
        S = np.outer(s, s) * c
        d = rules(p, S)
        return [S] + [np.asarray(d[k], float) for k in names]

    res = []
    for j, v in enumerate(x0):
        h = dynatol_x * max(abs(v), 1.0)
        a, b = v + h, v - h
        res.append([(p - q) / (a - b) for p, q in zip(at(j, a), at(j, b))])
    for i, k in enumerate(["Sigma_e"] + names):
        out["d" + k] = np.stack([r[i].ravel() if k == "ghs2" else r[i] for r in res], axis=-1)
    ghu, S = np.asarray(dr["ghu"], float), np.asarray(Sigma_e, float)
    for j in range(ntot):
        if j < n0:
            out["dOm"][:, :, j] = ghu @ out["dSigma_e"][:, :, j] @ ghu.T
        else:
            t = out["dghu"][:, :, j] @ S @ ghu.T
            out["dOm"][:, :, j] = t + t.T


def _higher(out, model, dr, Sigma, indpmodel, order, params, ys, mode, dynatol_x, replicate_dynare_bugs=False):
    n, nu = model.n_endo, model.n_exo
    ov, st, _ = dr_ordering(model.lead_lag_incidence)
    ov, st = np.asarray(ov, int), np.asarray(st, int)
    ns = len(st)
    size = {"x": ns, "u": nu}
    inv = np.empty(n, int)
    inv[ov] = np.arange(n)
    sy = _System(model, st, order, replicate_dynare_bugs)
    x = np.asarray(model.exo_steady(), float)
    y3 = np.tile(ys, 3)
    names = [k for o in range(1, order + 1) for k in RULES[o]]
    r = {k: np.asarray(dr[k], float).reshape((n,) + tuple(size[c] for c in _COLS[k]))[inv] for k in names}
    g = [model.dynamic_sparse_derivs(k, y3, x, params, ys) for k in range(1, order + 1)]
    rows1, cols1 = g[0][0], g[0][1][:, 0]
    kept = model.__dict__.setdefault("_params_derivs_tensors", {})           # the positions are the model's
    for k in range(2, order + 1):
        if k not in kept or kept[k][0] is not g[k - 1][0] or kept[k][1] is not g[k - 1][1]:
            kept[k] = g[k - 1][0], g[k - 1][1], _Tensor(g[k - 1][0], g[k - 1][1], n, sy.nz)
    T = {k: kept[k][2] for k in range(2, order + 1)}
    g1 = np.zeros((n, sy.nz))
    g1[rows1, cols1] = g[0][2]
    n0, nm, ntot = out["n_shock_params"], len(indpmodel), out["dSigma_e"].shape[2]
    # total derivatives of the model's derivatives
    if mode == -2:
        _, dvals = _finite_differences(model, indpmodel, params, x, dynatol_x, order)
    else:
        dys = out["dYss"][inv]
        dvals = []
        for j, jp in enumerate(indpmodel):
            pc = params.astype(complex)
            pc[jp] += 1j * H_STEP
            d = dys[:, j]
            row = []
            for k in range(1, order + 1):
                fn = "dynamic_jac" if k == 1 else f"dynamic_{_deriv_fn(k)}"
                v = _complex_eval(model, fn, y3 + 1j * H_STEP * np.tile(d, 3), x.astype(complex), pc, ys + 1j * H_STEP * d)
                row.append(v.imag / H_STEP)
            dvals.append(row)
    #: entries (rows, columns in the order y(-1), y, y(+1), shocks) and values of g1, g2[, g3], and the values' total derivatives by parameter
    out["model_derivatives"] = g, dvals
    A, B = sy.matrices(g1, r["ghx"])
    lu = {"A": linalg.lu_factor(A), "AB": linalg.lu_factor(A + B)}
    f = r["ghx"][st]
    for k in names[2:]:
        out["d" + k] = np.zeros((n, int(np.prod([size[c] for c in _COLS[k]], dtype=int)), ntot))
    ih = 1j * H_STEP
    zero = [np.zeros_like(q[2]) for q in g]
    for j in range(ntot):
        dv = dvals[j - n0] if j >= n0 else zero
        g1c = np.zeros((n, sy.nz), complex)
        g1c[rows1, cols1] = g[0][2] + ih * dv[0]
        G = {k: (lambda *z, k=k, v=g[k - 1][2] + ih * dv[k - 1]: T[k](v, *z)) for k in range(2, order + 1)}
        Sc = Sigma + ih * out["dSigma_e"][:, :, j]
        c = dict(r)
        for k in RULES[1]:
            c[k] = r[k] + ih * out["d" + k][:, :, j][inv]

        def absorb(residuals, k):
            """Solve for the derivative of rule ``k`` and carry it along from now on."""
            d = _solve_rules(A, B, f, k, residuals[k].imag / H_STEP, lu)
            c[k] = r[k] + ih * d
            out["d" + k][:, :, j] = d.reshape(n, -1)[ov]

        if j < n0:                  # only Sigma_e moves: ghs2, ghxss, ghuss
            absorb(sy.order2(g1c, G[2], c, Sc, ["ghs2"]), "ghs2")
            for k in ("ghxss", "ghuss") if order > 2 else ():
                absorb(sy.order3(g1c, G[2], G[3], c, Sc, [k]), k)
            continue
        # the rule in x alone enters the equations of the others; ghs2 needs ghuu, ghxss needs ghxuu, ghuss needs ghxss
        for group in (("ghxx",), ("ghxu", "ghuu"), ("ghs2",)):
            e = sy.order2(g1c, G[2], c, Sc, group)
            for k in group:
                absorb(e, k)
        for group in (("ghxxx",), ("ghxxu", "ghxuu", "ghuuu"), ("ghxss",), ("ghuss",)) if order > 2 else ():
            e = sy.order3(g1c, G[2], G[3], c, Sc, group)
            for k in group:
                absorb(e, k)
    out["dghs2"] = out["dghs2"][:, 0, :]
