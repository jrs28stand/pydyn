# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Port of matlab/+heterogeneity/load_steady_state.m of Dynare 7.2 (Copyright (C) 2025-2026 Dynare Team, author Normann Rion,
# GPL-3.0-or-later), modified in 2026.
"""``heterogeneity.load_steady_state``: from the steady state the user gives to ``oo_.heterogeneity`` (``steady_state``, ``sizes``, ``mat``,
``indices``): interpolation between the grid points, policies of the auxiliary variables, aggregates, residuals and derivatives.

Dynare factorises the matrix ``mat.pol.Phi``, which is the identity (linear splines take their values at the nodes), and multiplies with the
factors; the result is the policy itself, so pydyn stores the factors and leaves the products out."""
from __future__ import annotations

import numpy as np

from ..matlab import Cell, MatlabError, SparseMatrix, Struct, _F, ret
from . import kernels as K
from ..dynare_bugs import dynare_bug
from .check import cellstr, check, number


def _sparse(S, shape):
    from scipy import sparse
    return sparse.csc_array((S[2], S[1], S[0]), shape=shape)


def _tile(v, inner, outer):
    """repmat(repelem(v, inner, 1), outer, 1)"""
    return np.tile(np.repeat(v, inner), outer)


def _splines(ind, w, m, S, rows):
    """``kron(build_linear_splines_basis_matrix(ind, w, m), S)`` in compressed columns, S = (colptr, rows, vals) with ``rows`` rows."""
    cp, ri, va = S
    lo_cols, nz = [], np.diff(cp)
    R, V, P = [], [], [np.zeros(1, np.int64)]
    for i, q in zip(ind.tolist(), w.tolist()):
        for k, b in ((i, q), (i + 1, 1 - q)) if q < 1 else ((i, q),):
            if b != 0:
                lo_cols.append((k, b))
        # the rows of one block column come block after block: within a column first the lower node, then the upper one
        blocks, lo_cols = lo_cols, []
        n = len(blocks)
        if n == 1:
            k, b = blocks[0]
            R.append(ri + k * rows)
            V.append(b * va)
            P.append(P[-1][-1] + cp[1:])
        else:
            order = np.argsort(np.concatenate([np.repeat(np.arange(len(nz)), nz)] * n), kind="stable")
            R.append(np.concatenate([ri + k * rows for k, _ in blocks])[order])
            V.append(np.concatenate([b * va for _, b in blocks])[order])
            P.append(P[-1][-1] + n * cp[1:])
    return np.concatenate(P).astype(np.int64), np.concatenate(R).astype(np.int32), np.concatenate(V)


def model_indices(H, indices, sizes):
    """compute_model_indices: the aggregate variables in the agents' equations by date, the variables under SUM, the multipliers."""
    n = 3 * H.nh + H.nx                                     # columns of dF before those of the aggregate variables
    na, nx = H.n_agg, H.n_exo
    cols = np.unique(H.g1_col[(H.g1_col > n) & (H.g1_col <= n + 3 * na + nx)]).astype(float)
    at = cols - n
    dG = Struct(all=_row(at), exo=_row(at[at > 3 * na] - 3 * na), lead=_row(at[(at > 2 * na) & (at <= 3 * na)] - 2 * na),
                current=_row(at[(at > na) & (at <= 2 * na)] - na), lag=_row(at[at <= na]))
    names = Struct(exo=_names(H.exo_names, dG["exo"]))
    keys = ["exo"]
    if H.n_agg_orig > 0:
        keys += ["lead", "current", "lag"]
        for k in keys[1:]:
            names[k] = _names(H.agg_names, dG[k])
    indices["Y"] = Struct(ind_in_dG=dG, names=names, ind_in_dF=_row(cols))
    sizes["N_Y"] = Struct(all=_F(cols.size), **{k: _F(np.size(dG[k])) for k in keys})
    in_agg, in_het, j = np.zeros(H.n_Ix), np.zeros(H.n_Ix), 0
    for a in H.aux_vars:
        if a[0] == 14:
            if H.aggregates[j][0] == "sum":
                in_agg[j], in_het[j] = a[1], H.aggregates[j][2]
            j += 1
    indices["Ix"] = Struct(in_agg=_col(in_agg), in_het=_col(in_het))
    sizes["N_Ix"] = _F(H.n_Ix)
    indices["mult"] = Struct(in_het=_row(np.array(H.mult, float) + 1) if H.mult else np.zeros((0, 0)))


def _row(a):
    return ret(np.array(a, float).reshape(1, -1))


def _col(a):
    return ret(np.array(a, float).reshape(-1, 1)) if len(a) else np.zeros((0, 1))


def _names(names, at):
    at = np.ravel(at).astype(int)
    return Cell([names[i - 1] for i in at], (len(at), 1) if len(at) or len(names) != 1 else (1, 0))        # MATLAB's shape of an empty selection


def state_matrix(H, ss):
    """set_state_matrix: shocks and states (rows) at every point of the policy grid (columns)."""
    grids = [number(ss["shocks"]["grids"][s]).ravel() for s in H.shocks] + [number(ss["pol"]["grids"][s]).ravel() for s in H.states]
    N = int(np.prod([g.size for g in grids]))
    out, inner = np.empty((len(grids), N), order="F"), 1
    for i, g in enumerate(grids):
        out[i] = _tile(g, inner, N // (inner * g.size))
        inner *= g.size
    return out


def _values(pol, names, N):
    """compute_pol_matrices: the policies as rows (NaN for one that is not given)."""
    X = np.full((len(names), N), np.nan, order="F")
    for i, v in enumerate(names):
        if v in pol:
            x = number(pol[v]).ravel(order="F")
            if x.size not in (1, N):
                raise MatlabError(f"=: nonconformant arguments (op1 is 1x{N}, op2 is 1x{x.size})")
            X[i] = x
    return X


def load(H, opt, given, guess=False, warn=lambda t: None, out=None):
    """``oo_het = load_steady_state(M_, options_het, oo_het, steady_state, flag_initial_guess)``: ``(fields, arrays)``, the four structs of
    ``oo_.heterogeneity`` and the same matrices as plain arrays for the solvers.  ``out``: prints the steady state and the residuals."""
    ss, sizes, indices = check(H, opt["check"], given, guess, warn, getattr(H.model, "_replicate_dynare_bugs", False), H.model)
    model_indices(H, indices, sizes)
    states, shocks, nh, no = H.states, H.shocks, H.nh, H.n_orig
    Ne, Nsp, Na_d, ns = int(sizes["N_e"]), int(sizes["N_sp"]), int(sizes["d"]["N_a"]), len(states)
    A = Struct()                                                # the arrays
    ind, w, inv_h = np.zeros((Nsp, ns), np.int32, order="F"), np.zeros((Nsp, ns), order="F"), np.zeros((Nsp, ns), order="F")
    dind, dw = np.zeros((Na_d, ns), np.int32, order="F"), np.zeros((Na_d, ns), order="F")
    Phi, rows = (np.arange(Ne + 1, dtype=np.int64), np.arange(Ne, dtype=np.int32), np.ones(Ne)), Ne
    pgrid = [number(ss["pol"]["grids"][s]).ravel() for s in states]
    dgrid = [number(ss["d"]["grids"][s]).ravel() for s in states]
    outer, inner = Na_d, 1
    for i, s in enumerate(states):
        k, q = K.bracket(pgrid[i], dgrid[i])
        outer //= dgrid[i].size
        dind[:, i], dw[:, i] = _tile(k, inner, outer), _tile(q, inner, outer)
        inner *= dgrid[i].size
        Phi = _splines(k, q, pgrid[i].size, Phi, rows)
        rows *= pgrid[i].size
        ind[:, i], w[:, i] = K.bracket(pgrid[i], number(ss["pol"]["values"][s]))
        inv_h[:, i] = 1.0 / (pgrid[i][ind[:, i] + 1] - pgrid[i][ind[:, i]])
    pdims, ddims = np.array([g.size for g in pgrid]), np.array([g.size for g in dgrid])
    Mu = np.eye(1)
    for s in reversed(shocks):
        Mu = np.kron(Mu, number(ss["shocks"]["Pi"][s]))
    sm = state_matrix(H, ss)
    Phi_e = K.phi_e(ind, w, pdims, Mu)

    x_bar = _values(ss["pol"]["values"], H.names[:no], Nsp)
    y = np.full(H.n_agg, np.nan)
    for i, v in enumerate(H.agg_names[:H.n_agg_orig]):
        y[i] = float(np.ravel(ss["agg"][v])[0])
    x = np.zeros(H.n_exo)
    y = H.set_aux(y, x, np.full(H.n_Ix, np.nan))
    yy = np.tile(y, 3)
    yh, xh = np.full((3 * nh, Nsp), np.nan, order="F"), np.full((H.nx, Nsp), np.nan, order="F")
    yh[H.state_var] = sm[len(shocks):]
    yh[nh:nh + no] = x_bar
    yh[2 * nh:2 * nh + no] = K.csc_apply(x_bar, Phi_e, Nsp)
    if shocks:
        xh = np.asfortranarray(sm[:len(shocks)])
    if H.set_auxiliary:
        ss["pol"] = ss["pol"].clone()
        val = ss["pol"]["values"] = ss["pol"]["values"].clone()
        shape = np.shape(number(val[H.names[0]]))
        for lv, members in enumerate(H.levels):
            H.het_aux(lv, yy, x, yh, xh)
            v = np.array(members, int)
            for i in v:
                val[H.names[i]] = ret(yh[nh + i].reshape(shape, order="F").copy(order="F"))
            yh[2 * nh + v] = K.csc_apply(yh[nh + v], Phi_e, Nsp)
        x_bar = np.asfortranarray(np.vstack([x_bar, _values(val, H.names[no:], Nsp)]))

    eye = SparseMatrix(_sparse((np.arange(Nsp + 1), np.arange(Nsp), np.ones(Nsp)), (Nsp, Nsp)))
    count = _col(np.arange(1, Nsp + 1))
    pol = Struct(ind=ret(ind + 1.0), w=ret(w), inv_h=ret(inv_h), dims=_col(pdims), Phi=eye, sm=ret(sm), L=eye, U=eye, P=count, Q=count,
                 Phi_e=SparseMatrix(_sparse(Phi_e, (Nsp, Nsp))), x_bar=ret(x_bar), x_bar_dash=ret(x_bar),
                 grids_array=Cell([_col(g) for g in pgrid], (1, ns)))
    Nom = Ne * Na_d
    d = Struct(ind=ret(dind + 1.0), w=ret(dw), dims=_col(ddims), Phi=SparseMatrix(_sparse(Phi, (Nsp, Nom))),
               grids_array=Cell([_col(g) for g in dgrid], (1, ns)))
    mat = Struct(pol=pol, d=d, Mu=ret(Mu), x=_col(x) if len(x) else np.zeros((0, 1)), y=_col(yy) if len(yy) else np.zeros((0, 1)))
    A.update(pol_ind=ind, pol_w=w, pol_inv_h=inv_h, pol_dims=pdims, d_dims=ddims, Mu=Mu, sm=sm, Phi_e=Phi_e, Phi=Phi, x_bar=x_bar, pgrid=pgrid,
             dgrid=dgrid, on_policy_ind=dind, on_policy_w=dw, y=yy, x=x, Ne=Ne, Nsp=Nsp, Nom=Nom)
    fields = Struct(steady_state=ss, sizes=sizes, mat=mat, indices=indices)
    if guess:
        return fields, A

    # the distribution
    A["same_grid"] = all(np.array_equal(a, b) for a, b in zip(pgrid, dgrid))
    dx = K.csc_apply(x_bar, Phi, Nom)
    ind, w, inv_h = np.zeros((Nom, ns), np.int32, order="F"), np.zeros((Nom, ns), order="F"), np.zeros((Nom, ns), order="F")
    for i, g in enumerate(dgrid):
        ind[:, i], w[:, i] = K.bracket(g, dx[H.state_var[i]])
        inv_h[:, i] = 1.0 / (g[ind[:, i] + 1] - g[ind[:, i]])
    hist = number(ss["d"]["hist"]).ravel(order="F")
    d.update(ind=ret(ind + 1.0), w=ret(w), x_bar=ret(dx), inv_h=ret(inv_h), hist=_col(hist))
    from .. import refblas
    Ix = refblas.gemv_n(dx, hist)
    yagg = Ix[np.ravel(indices["Ix"]["in_het"]).astype(int) - 1] if H.n_Ix else np.zeros(0)
    y = H.set_aux(yy[H.n_agg:2 * H.n_agg], x, yagg)
    yy = np.tile(y, 3)
    mat["y"] = _col(yy) if len(yy) else np.zeros((0, 1))
    A.update(y=yy, d_ind=ind, d_w=w, d_inv_h=inv_h, d_x_bar=dx, hist=hist)
    if H.n_agg_orig > 0:
        G, dG = H.agg_resid(yy, x, yagg), H.agg_g1(yy, x, yagg)
        mat["G"], mat["dG"] = _col(G), SparseMatrix(dG)
        A.update(G=G, dG=dG)
    F, dF = H.het_resid_g1(yy, x, yh, xh)
    mat["F"], mat["dF"] = ret(F), ret(dF)
    A.update(F=F, dF=dF)
    if out is not None:
        show(H, fields, A, out)
    if H.n_agg_orig > 0:
        refuse_nan(H, A["G"], "heterogeneity_load_steady_state")
        if not np.isnan(A["G"]).any() and np.max(np.abs(A["G"])) > opt["check"]["tolf"]:
            raise MatlabError("heterogeneity_load_steady_state: residuals too large on aggregate equations. Consider increasing the value of "
                              "\"tolf\" option if you nevertheless want to use the provided values.")
    return fields, A


def refuse_nan(H, G, command):
    """Stops when residuals of the aggregate equations are NaN (Dynare 7.2 lets them pass its comparison with ``tolf``)."""
    nan = np.flatnonzero(np.isnan(np.ravel(G)))
    if nan.size and not dynare_bug("het-nan-residuals-pass", getattr(H.model, "_replicate_dynare_bugs", False), H.model):
        which = ", ".join(str(int(i) + 1) for i in nan)
        raise MatlabError(f"{command}: the residuals of the aggregate equations {which} are NaN at this steady state. A parameter has no "
                          "value, or a value of the steady-state structure is missing or outside the domain of the equations. (Dynare 7.2 "
                          "accepts such a steady state, and the responses are then NaN.)")


def _g(v):
    from ..matlab import _sprintf
    return _sprintf("%g", [_F(v)])


def show(H, fields, A, out):
    """display_steady_state, display_residuals"""
    from ..moments import _dyntable
    ss, lines = fields["steady_state"], ["", "STEADY STATE"]
    if H.n_agg_orig > 0:
        lines += ["", "Aggregate variables:"]
        width = max(len(v) for v in H.agg_names)
        lines += [f"{v:<{width}} \t\t {_g(float(np.ravel(ss['agg'][v])[0]))}" for v in H.agg_names[:H.n_agg_orig]]
    shape = [int(fields["sizes"]["shocks"][s]) for s in H.shocks] + [int(n) for n in A["d_dims"]]
    h = A["hist"].reshape(shape, order="F")
    rows, moments = [], []
    for i, v in enumerate(H.shocks + H.states):
        if v not in H.names:
            continue
        marg = h.sum(axis=tuple(k for k in range(h.ndim) if k != i))
        g = number(ss["d"]["grids"][v])
        if g.shape[0] == 1 and g.size > 1:
            out("\n".join(lines) + "\n")
            raise MatlabError(f"operator *: nonconformant arguments (op1 is 1x{marg.size}, op2 is 1x{g.size})")
        g = g.ravel()
        mean = float(marg @ g)
        rows.append(v)
        moments.append([mean, float(np.sqrt(marg @ (g - mean) ** 2))])
    lines.append(_dyntable("Heterogeneous state variables (unconditional moments):", ["", "Mean", "Std. dev."], rows, np.array(moments).reshape(-1, 2),
                           0, 0, 4))
    lines += ["", "", "RESIDUALS (at the steady state)", ""]

    def table(tags, n, value):
        heads = [f"Equation {i + 1}" + (f" ({tags[i + 1]})" if i + 1 in tags else "") for i in range(n)]
        return [f"{t:<{max(map(len, heads))}}\t{_g(value(i))}" for i, t in enumerate(heads)]
    if H.n_agg_orig > 0:
        lines += ["Aggregate equations:"] + table(H.tags, H.n_agg_orig, lambda i: A["G"][i]) + [""]
    lines += ["Heterogeneous equations (infinity norm over the grid):"]
    lines += table(H.het_tags, H.n_orig, lambda i: np.nan if np.isnan(A["F"][i]).any() else np.max(np.abs(A["F"][i])))
    out("\n".join(lines) + "\n")
