# This file is part of pydyn.
#
# It follows matlab/ols/{dyn_ols, sur, pooled_ols, pooled_fgls}.m of Dynare 7.2 (Copyright (C) 2017-2025 Dynare Team,
# GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``dyn_ols``, ``sur``, ``pooled_ols`` and ``pooled_fgls``.

The first argument of each is a :class:`~pydyn.results.Results` (what ``pydyn.dynare`` returns); the others are those of
Dynare's function, in Dynare's order, with ``None`` for an argument not given."""
from __future__ import annotations

import copy
import re

import numpy as np

from . import numerics as num
from . import parse as P
from ..dynare_bugs import dynare_bug
from .context import Context, table

DSeries = P.DSeries
error = P.error

MAXIT, TOL = 100, 1e-6


def _names(v, what):
    """A list of names from a string, a list or None."""
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    v = list(v)
    if not all(isinstance(x, str) for x in v):
        error(what)
    return v


def check_data(ds, msg):
    if not isinstance(ds, DSeries) or P.is_empty(ds):
        error(msg)


def check_range(ds, ds_range, position):
    """The dates of ``ds_range`` (a list of Date, or None for all of ``ds``)."""
    if ds_range is None or len(ds_range) == 0:
        return ds
    first, last = ds_range[0], ds_range[-1]
    if first < ds.init or last > ds.init + (ds.nobs - 1):
        error(f"There is a problem with the {position} argument: the date range does not correspond to that of the dseries")
    return ds.ml_index([P._ds.DateArray(list(ds_range))])


def parser_for(ctx, data):
    return P.Parser(data, ctx.param_names, ctx.params, ctx.replicate_bugs, ctx.model)


def _is_name(s):
    return isinstance(s, str) and re.fullmatch(r"[A-Za-z]\w*", s) is not None


def fitted_entry(fitted_names_dict, tag, default):
    """``(name of the fitted series, transformation or None)`` for the equation ``tag``."""
    for row in fitted_names_dict or []:
        if row[0] == tag:
            return row[1], (row[2] if len(row) == 3 else None)
    return default, None


def check_fitted(fitted_names_dict, msg):
    if fitted_names_dict is None:
        return []
    rows = [list(r) for r in fitted_names_dict]
    if rows and (len({len(r) for r in rows}) != 1 or len(rows[0]) not in (2, 3)):
        error(msg)
    return rows


def transform(fn, series):
    """``feval(fn, series)`` of the third column of ``fitted_names_dict``: a callable, or the name of a dseries method."""
    if fn is None or (not callable(fn) and len(fn) == 0):
        return series
    if callable(fn):
        return fn(series)
    if fn == "exp":
        return DSeries(num.exp(series.data).reshape(series.data.shape), series.names, series.init)
    if fn == "log":
        d = series.data.copy()
        d[d < 0] = np.nan
        return DSeries(num.log(d).reshape(d.shape), series.names, series.init)
    error(f"dyn_ols: the transformation {fn!r} of a fitted value is not supported (exp, log or a Python function)")


def fit(X, y):
    """``[q, r] = qr(X, 0); beta = r\\(q'*y)``; returns ``(beta (k x 1), r)``."""
    q, r = num.qr_econ(X)
    return num.solve_upper(r, num.mul(q, y, ta=True)).reshape(-1, 1), r


def xpx_inverse(r):
    k = r.shape[0]
    return num.solve(num.mul(r, r, ta=True, same=True), np.eye(k))


# ====================================================================== dyn_ols
def dyn_ols(ws, ds, fitted_names_dict=None, eqtags=None, model_name=None, param_names=None, ds_range=None,
            update_params=None, *, nargs=None):
    """Ordinary least squares equation by equation.  Returns ``ds`` with the fitted values; fills ``oo_.ols.<name>``,
    updates ``M_.params`` and writes ``<fname>/model/ols/<name>-{declare,initialize}.inc``."""
    ctx = Context(ws)
    check_data(ds, "dyn_ols: the first argument must be a dseries")
    data = check_range(ds, ds_range, "6th")
    if update_params is None:
        update_params = True
    elif not update_params and dynare_bug("dyn-ols-update-params", ctx.replicate_bugs, ctx.model):
        update_params = True
    eqtags = _names(eqtags, "eqtags not passed correctly")
    if param_names:
        param_names = list(param_names)
        if eqtags and len(param_names) != len(eqtags):
            error("The 5th argument, if provided, must be a cell of the same length as the eqtags argument")
        for p in param_names:
            if isinstance(p, str) or not all(isinstance(x, str) for x in p):
                error("every entry of param_names must be a cellstr")
    fitted = check_fitted(fitted_names_dict, "dyn_ols: the second argument must be an Nx2 or Nx3 cell array")
    ast = P.get_ast(ctx.json_dir, eqtags)
    if model_name is None or len(model_name) == 0:
        model_name = [""] * len(ast)
    else:
        if isinstance(model_name, str) or not all(isinstance(x, str) for x in model_name) or len(model_name) != len(ast):
            error("The length of the 4th argument must be a cellstr with length equal to the number of equations estimated")
        if not all(_is_name(x) for x in model_name):
            error("Every entry in the 4th argument must be a valid string")
    Y, lhssub, X, fp, lp, _ = P.common_parsing(parser_for(ctx, data), ast, True, param_names)

    for i in range(len(Y)):
        pnames = list(X[i].names)
        nobs, nvars = (X[i].data.shape if not P.is_empty(X[i]) else (Y[i].nobs, 0))
        if nvars == 0:
            error("dyn_ols: there is no parameter to estimate in the equation")
        tags = ast[i].get("tags") or {}
        tag = model_name[i] or tags.get("name") or f"eq_line_no_{ast[i].get('line', 0)}"
        if not _is_name(tag):
            error(f"dyn_ols: '{tag}' is not a valid field name; give the equation another name or pass model_name")
        o = f"ols.{tag}."
        dof = nobs - nvars
        ctx.set_oo(o + "dof", dof)
        y = Y[i].data
        beta, r = fit(X[i].data, y)
        xpxi = xpx_inverse(r)
        ctx.set_oo(o + "beta", beta)
        idxs = np.zeros(nvars)
        for j, nm in enumerate(pnames):
            if nm != "intercept":
                k = ctx.param_index(nm)
                idxs[j] = k + 1
                if update_params:
                    ctx.set_params([k], [beta[j, 0]])
        ctx.set_oo(o + "param_idxs", idxs.reshape(-1, 1))
        if np.any(idxs == 0):
            error("index (0): out of bound; value 0 out of bound " + str(len(ctx.param_names)))
        ctx.write_inc("ols", tag, [int(k) - 1 for k in idxs], beta)

        yhatname, fn = fitted_entry(fitted, tag, f"{tag}_FIT")
        Yhat = DSeries(num.mul(X[i].data, beta), [yhatname], fp[i])
        resid = P.sub(Y[i], Yhat)
        Yobs = P.add(Y[i], lhssub[i])
        Yhat = P.add(Yhat, lhssub[i])
        YhatOrig = Yhat
        Yhat = transform(fn, Yhat)
        ds = P.assign(ds, Yhat.names[0], Yhat)

        res = resid.data[:, 0]
        ss_res = num.dot(res, None)
        s2 = ss_res / dof if dof else np.inf
        ym = Yobs.data[:, 0] - num.mean(Yobs.data)[0]
        ss_tot = num.dot(ym, None)
        with np.errstate(all="ignore"):
            R2 = 1 - np.float64(ss_res) / ss_tot
            adjR2 = R2 - (1 - R2) * (nvars - 1) / np.float64(dof)
            ediff = res[1:] - res[:-1]
            dw = np.float64(num.dot(ediff, None)) / ss_res
            stderr = np.sqrt(s2 * np.diag(xpxi)).reshape(-1, 1)
            tstat = beta / stderr
        for key, val in (("Yhat", Yhat), ("resid", resid), ("Yobs", Yobs), ("YhatOrig", YhatOrig), ("s2", s2), ("R2", R2),
                         ("adjR2", adjR2), ("dw", dw), ("stderr", stderr), ("tstat", tstat)):
            ctx.set_oo(o + key, val)
        if not ctx.opt_flag("noprint"):
            title = f"OLS Estimation of equation '{tag}'" + (f" [name = '{tag}']" if nargs == 3 else "")
            table(title, [f"Dependent Variable: {', '.join(Yobs.names)}", f"No. Independent Variables: {nvars}",
                          f"Observations: {nobs} from {fp[i]} to {lp[i]}\n"],
                  [f"R^2: {R2:f}", f"R^2 Adjusted: {adjR2:f}", f"s^2: {s2:f}", f"Durbin-Watson: {dw:f}"], pnames,
                  ["Estimates", "t-statistic", "Std. Error"], 4, np.hstack([beta, tstat, stderr]))
    return ds


# ====================================================================== sur
def sur_data(ws, ds, param_names, eqtags, ds_range=None):
    """The first part of sur.m (what surgibbs takes from it): ``(Y, lhssub, X, fp, lp, residnames, constrained, neqs, nobs)``."""
    ctx = Context(ws)
    data = check_range(ds, ds_range, "6th")
    ast = P.handle_constant_eqs(P.get_ast(ctx.json_dir, eqtags))
    neqs = len(ast)
    Y, lhssub, X, fp, lp, residnames = P.common_parsing(parser_for(ctx, data), ast, True, param_names)
    nobs = Y[0].nobs
    Yv, lv, Xm, constrained = P.put_in_sur_form(Y, lhssub, X)
    return Yv, lv, Xm, fp[0], lp[0], residnames, constrained, neqs, nobs


def whiten(vcv):
    """``inv(chol(vcv))'``, the ``L`` of ``kLeye = kron(L, eye(nobs))``."""
    return num.inv(num.chol_upper(vcv)).T


def fgls(X, y, beta0, neqs, nobs, noniterative, message):
    """The iterations of sur.m and pooled_fgls.m: ``(beta, vcv)``."""
    for i in range(1, MAXIT + 1):
        resid = (y - num.mul(X, beta0)).reshape(nobs, neqs, order="F")
        vcv = num.mul(resid, resid, ta=True, same=True) / nobs
        L = whiten(vcv)
        kX = num.kron_left(L, X)
        q, r = num.qr_econ(kX)
        M = num.kron_left(L.T, q).T                      # q'*kLeye
        beta = num.solve_upper(r, num.mul(M, y)).reshape(-1, 1)
        if noniterative or np.max(np.abs(beta0 - beta)) < TOL:
            break
        beta0 = beta
        if i == MAXIT:
            P.warn(message)
    return beta, vcv


def system_r2(resid, y, invS, neqs, nobs):
    """McElroy's system R2 as sur.m writes it."""
    row = num.kron_left(invS.T, resid).reshape(-1)
    top = num.dot(row, resid)
    if num._rl.exact():
        M = np.eye(nobs) - np.ones((nobs, nobs)) / nobs
        parts = [num.mul(np.kron(invS[:, [j]], M), y, ta=True)[:, 0] for j in range(neqs)]
        bottom = num.dot(np.concatenate(parts), y)
    else:
        e = y.reshape(nobs, neqs, order="F")
        e = e - e.mean(axis=0)
        bottom = float(np.sum(invS * (e.T @ e)))
    with np.errstate(all="ignore"):
        return 1 - np.float64(top) / bottom


def sur(ws, ds, param_names=None, eqtags=None, model_name=None, noniterative=None, ds_range=None, *, nargs=None):
    """Seemingly unrelated regressions (feasible GLS).  Returns ``ds`` with ``<model_name>_FIT``; fills
    ``oo_.sur.<model_name>``, ``M_.params``, ``M_.Sigma_e`` and writes ``<fname>/model/sur/<model_name>-*.inc``."""
    ctx = Context(ws)
    check_data(ds, "The first argument must be a dseries")
    if noniterative is None:
        noniterative = False
    elif not isinstance(noniterative, (bool, np.bool_)):
        error("the fifth argument, if passed, must be a boolean")
    if model_name is None:
        model_name = f"sur_model_number_{ctx.oo_count('sur') + 1}"
    elif not _is_name(model_name):
        error("the fourth argument, if passed, must be a string")
    eqtags = _names(eqtags, "eqtags not passed correctly")
    param_names = _names(param_names, "the 2nd argument must be a cellstr")
    Y, lhssub, X, fp, lp, residnames, constrained, neqs, nobs = sur_data(ws, ds, param_names, eqtags, ds_range)
    if P.is_empty(X):
        error("sur: there is no parameter to estimate")
    if nargs == 1 and X.vobs != len(ctx.param_names):
        P.warn("Not all parameters were used in model: " + ", ".join(sorted(set(ctx.param_names) - set(X.names))))
    cidx = [X.names.index(c) for c in constrained if c in X.names]
    o = f"sur.{model_name}."
    dof = nobs
    ctx.set_oo(o + "dof", dof)
    Xd, y = X.data, Y.data
    beta0, r = fit(Xd, y)
    xpxi = xpx_inverse(r)
    beta, vcv = fgls(Xd, y, beta0, neqs, nobs, bool(noniterative), "maximum number of iterations reached")
    ctx.set_oo(o + "beta", beta)
    idxs = ctx.residual_positions(residnames)
    ctx.set_sigma_e(idxs, vcv)
    opidxs = [ctx.param_index(nm) for nm in X.names]
    ctx.set_params(opidxs, beta[:, 0])
    ctx.write_inc("sur", model_name, opidxs, beta)

    Yhat = num.mul(Xd, beta)
    resid = y - Yhat
    full = Yhat + lhssub.data
    ds = P.assign(ds, f"{model_name}_FIT", DSeries(full, [f"{model_name}_FIT"], fp))

    res = resid[:, 0]
    ss_res = num.dot(res, None)
    s2 = ss_res / dof
    invS = num.inv(ctx.sigma_e()[np.ix_(idxs, idxs)])
    R2 = system_r2(res, y, invS, neqs, nobs)
    k = beta.shape[0]
    with np.errstate(all="ignore"):
        adjR2 = 1 - (1 - R2) * (np.float64(neqs * nobs - neqs) / (neqs * nobs - k))
    if neqs == 1 or dynare_bug("sur-durbin-watson", ctx.replicate_bugs, ctx.model):
        ediff = res[1:nobs] - res[:nobs - 1]
        dw = num.dot(ediff, None) / ss_res
    else:
        E = resid.reshape(nobs, neqs, order="F")
        dw = float(np.sum((E[1:] - E[:-1]) ** 2)) / ss_res
    if neqs == 1 or dynare_bug("sur-standard-errors", ctx.replicate_bugs, ctx.model):
        stderr = np.sqrt(s2 * np.diag(xpxi)).reshape(-1, 1)
    else:                                                # (X' (vcv^-1 (x) I) X)^-1 at the vcv of the last iteration
        kX = num.kron_left(whiten(vcv), Xd)
        stderr = np.sqrt(np.diag(np.linalg.inv(kX.T @ kX))).reshape(-1, 1)
    with np.errstate(all="ignore"):
        tstat = beta / stderr
    for key, val in (("Yhat", DSeries(full, ["Variable_1"], Y.init)), ("YhatOrig", Yhat), ("Yobs", Y), ("resid", resid),
                     ("s2", s2), ("R2", R2), ("adjR2", adjR2), ("dw", dw), ("stderr", stderr), ("tstat", tstat),
                     ("neqs", neqs), ("pname", list(X.names))):
        ctx.set_oo(o + key, val)
    if not ctx.opt_flag("noprint"):
        after = [f"R^2: {R2:f}", f"R^2 Adjusted: {adjR2:f}", f"s^2: {s2:f}", f"Durbin-Watson: {dw:f}"]
        if cidx:
            after.append("Constrained parameters: " + ", ".join(X.names[i] for i in cidx))
        table("SUR Estimation", [f"Model name: {model_name}", f"No. Equations: {neqs}", f"No. Independent Variables: {X.vobs}",
                                 f"Observations: {dof}"], after, list(X.names),
              ["Estimates", "t-statistic", "Std. Error"], 4, np.hstack([beta, tstat, stderr]))
    return ds


# ====================================================================== pooled OLS / FGLS
def replace_parameters(ast, country, regexcountries, param_regex):
    def walk(node):
        t = node["node_type"]
        if t == "VariableNode" and node["type"] == "parameter":
            for pr in param_regex:
                splitp = pr.split("*")
                if len(splitp) < 2:
                    error("assert (length(splitp) >= 2) failed")
                tmp = re.sub(regexcountries.join(splitp), lambda _m: country.join(splitp), node["name"])
                if tmp != node["name"]:
                    node["name"] = tmp
                    return
        elif t == "UnaryOpNode":
            walk(node["arg"])
        elif t == "BinaryOpNode":
            walk(node["arg1"])
            walk(node["arg2"])
    ast = copy.deepcopy(ast)
    for e in ast:
        walk(e["AST"])
    return ast


def _pooled_prepare(ctx, ds, param_common, param_regex, overlapping_dates, eqtags, param_names, ds_range):
    """The part of pooled_ols.m that pooled_fgls.m shares."""
    if not param_common or not all(isinstance(x, str) for x in param_common):
        error("The second argument must be a cellstr")
    if not param_regex or not all(isinstance(x, str) for x in param_regex):
        error("The third argument must be a cellstr")
    ast = P.get_ast(ctx.json_dir, eqtags)
    neqs = len(ast)
    country = param_common[0]
    ast = replace_parameters(ast, country, "(" + "|".join(param_common[1:]) + ")", param_regex)
    param_names = [p.replace("*", country) for p in param_names]
    data = check_range(ds, ds_range, "8th")
    Y, lhssub, X, _, _, residnames = P.common_parsing(parser_for(ctx, data), ast, overlapping_dates, param_names)
    nobs = [y.nobs for y in Y]
    Yv, _, Xm, _ = P.put_in_sur_form(Y, lhssub, X)
    if P.is_empty(Xm):
        error("pooled_ols: there is no parameter to estimate")
    return Yv, Xm, residnames, country, neqs, nobs


def _assign_pooled(ctx, beta, names, param_common, param_regex, country, require_all):
    """Give the estimates to the parameters of every country; returns the 0-based positions written."""
    anyc = "(" + "|".join(param_common) + ")"
    assigned = [False] * len(names)
    positions = []
    for pr in param_regex:
        target = pr.replace("*", country)
        hit = [j for j, n in enumerate(names) if n == target]
        for j in hit:
            assigned[j] = True
        if require_all and not hit:
            error("assert (~isempty (value)) failed")
        if hit:
            rx = pr.replace("*", anyc)
            idx = [k for k, n in enumerate(ctx.param_names) if re.search(rx, n)]
            positions += idx
            if idx:
                ctx.set_params(idx, beta[hit[0], 0])
    for j, n in enumerate(names):
        if not assigned[j]:
            k = ctx.param_index(n)
            positions.append(k)
            ctx.set_params([k], [beta[j, 0]])
    return positions


def pooled_ols(ws, ds, param_common=None, param_regex=None, overlapping_dates=None, eqtags=None, model_name=None,
               param_names=None, ds_range=None):
    """Pooled OLS over the equations of several countries (or sectors).  Fills ``oo_.pooled_ols.<model_name>``,
    ``M_.params``, the diagonal of ``M_.Sigma_e``."""
    ctx = Context(ws)
    check_data(ds, "The first argument must be a dseries")
    param_names = _names(param_names, "The 7th argument, if provided, must be a cellstr")
    if not model_name:
        model_name = f"pooled_ols_model_number_{ctx.oo_count('pooled_ols') + 1}"
    elif not _is_name(model_name):
        error("The 7th argument must be a valid string")
    eqtags = _names(eqtags, "eqtags not passed correctly")
    if not param_common and not param_regex:
        print("Performing OLS instead of Pooled OLS...")
        if dynare_bug("pooled-ols-no-common", ctx.replicate_bugs, ctx.model):     # dyn_ols gets a char where it wants a cellstr
            if param_names:
                error("every entry of param_names must be a cellstr" if not eqtags or len(param_names) == len(eqtags) else
                      "The 5th argument, if provided, must be a cell of the same length as the eqtags argument")
            error("The length of the 4th argument must be a cellstr with length equal to the number of equations estimated")
        n = len(P.get_ast(ctx.json_dir, eqtags))
        dyn_ols(ws, ds, None, eqtags, None, [param_names] * n if param_names else None, ds_range)
        return
    if overlapping_dates is None:
        overlapping_dates = False
    elif not isinstance(overlapping_dates, (bool, np.bool_)):
        error("The fourth argument must be a bool")
    Y, X, residnames, country, neqs, nobs = _pooled_prepare(ctx, ds, param_common, param_regex, bool(overlapping_dates),
                                                            eqtags, param_names, ds_range)
    o = f"pooled_ols.{model_name}."
    beta, _ = fit(X.data, Y.data)
    ctx.set_oo(o + "beta", beta)
    positions = _assign_pooled(ctx, beta, list(X.names), param_common, param_regex, country,
                               not eqtags and not param_names)
    ctx.write_inc("pooled_ols", model_name, positions, ctx.params[positions])
    residuals = Y.data - num.mul(X.data, beta)
    start = 0
    for i in range(neqs):
        if i == 0:
            e = residuals[:nobs[0]]
        elif i == neqs - 1:
            e = residuals[start:]
        else:
            e = residuals[start:start + nobs[i]]
        start += nobs[i]
        if not _is_name(residnames[i]):
            error("pooled_ols: every equation needs a residual (an exogenous variable that is not in the data)")
        ctx.set_oo(o + "resid." + residnames[i], e)
        ctx.set_oo(o + f"varcovar.eq{i + 1}", num.mul(e, e.T))
        ctx.set_sigma_e([ctx.residual_positions([residnames[i]])[0]], num.var(e)[0])


def pooled_fgls(ws, ds, param_common=None, param_regex=None, eqtags=None, model_name=None, param_names=None, ds_range=None):
    """Pooled feasible GLS.  Fills ``oo_.pooled_fgls.<model_name>`` (``beta``, ``dof``), ``M_.params``, ``M_.Sigma_e``."""
    ctx = Context(ws)
    check_data(ds, "The first argument must be a dseries")
    param_names = _names(param_names, "The 7th argument, if provided, must be a cellstr")
    if not model_name:
        model_name = f"pooled_fgls_model_number_{ctx.oo_count('pooled_fgls') + 1}"
    elif not _is_name(model_name):
        error("The 7th argument must be a valid string")
    eqtags = _names(eqtags, "eqtags not passed correctly")
    if not param_common and not param_regex:
        pooled_ols(ws, ds, None, None, True, eqtags, model_name, param_names, ds_range)
        error("value on right side of assignment is undefined (pooled_fgls needs param_common and param_regex)")
    Y, X, residnames, country, _, _ = _pooled_prepare(ctx, ds, param_common, param_regex, True, eqtags, param_names, ds_range)
    neqs = len(residnames)
    o = f"pooled_fgls.{model_name}."
    beta0, _ = fit(X.data, Y.data)
    ctx.set_oo(o + "beta", beta0)
    nobs = X.data.shape[0] // neqs
    ctx.set_oo(o + "dof", nobs)
    beta, vcv = fgls(X.data, Y.data, beta0, neqs, nobs, False, "maximum nuber of iterations reached")
    ctx.set_oo(o + "beta", beta)
    ctx.set_sigma_e(ctx.residual_positions(residnames), vcv)
    positions = _assign_pooled(ctx, beta, list(X.names), param_common, param_regex, country,
                               not eqtags and not param_names)
    ctx.write_inc("pooled_fgls", model_name, positions, ctx.params[positions])
