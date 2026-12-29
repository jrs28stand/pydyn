# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Port of matlab/+heterogeneity/{simulate,simulate_irfs,simulate_stochastic_shocks,simulate_news_shocks,plot_irfs,plot_simulation}.m of
# Dynare 7.2 (Copyright (C) 2025-2026 Dynare Team, author Normann Rion, GPL-3.0-or-later), modified in 2026.
"""``heterogeneity.simulate`` and the functions it calls: impulse responses, random paths and responses to news, from ``oo_.heterogeneity.dr.G``.

The functions work on the live ``M_``, ``options_`` and ``oo_`` of a :class:`pydyn.results.Results` (``ws``)."""
from __future__ import annotations

import numpy as np

from .. import reflapack as _rl
from ..matlab import DatesV, MatlabError, Struct, dynare_seed, farr, ret, sa_parts
from ..dynare_bugs import dynare_bug
from .context import names_of, vector


def _err(name, text):
    return MatlabError(text, "heterogeneity:" + name)


def _opt(ws, path, default=None):
    v = ws.options_
    for k in path.split("."):
        if not isinstance(v, Struct) or k not in v:
            return default
        v = v[k]
    return v


def _num(ws, path, default=0.0):
    v = _opt(ws, path, default)
    return float(np.ravel(farr(v))[0]) if np.size(v) else default


def _flag(ws, path):
    v = _opt(ws, path, False)
    return bool(np.ravel(v)[0]) if np.size(v) else False


def _empty(v):
    return v is None or (hasattr(v, "ml_shape") and 0 in v.ml_shape()) or (isinstance(v, np.ndarray) and v.size == 0) or \
        (hasattr(v, "items") and not isinstance(v, dict) and not v.items) or (isinstance(v, str) and not v)


def _d(v):
    return f"{int(v)}" if v == int(v) else f"{v:g}"


def _G(ws):
    h = ws.oo_.get("heterogeneity")
    dr = h.get("dr") if isinstance(h, Struct) else None
    return dr.get("G") if isinstance(dr, Struct) else None


def _news(ws):
    return not _empty(ws.M_.get("det_shocks"))


def simulate(ws, var_list):
    """``[oo_, options_] = heterogeneity.simulate(M_, options_, oo_, var_list)``"""
    M = ws.M_
    exo = names_of(M["exo_names"])
    var_list = list(var_list) or names_of(M["endo_names"])
    if _G(ws) is None:
        raise MatlabError("No solution found. Run heterogeneity_solve first.")
    given = _opt(ws, "irf_shocks")
    given = [] if _empty(given) else names_of(given)
    for s in given:
        if s not in exo:
            raise _err("simulate:UnknownShock", f'Shock "{s}" not found in M_.exo_names')
    shocks = given or exo
    if not _empty(M.get("shock_paths")):
        raise MatlabError("heterogeneity_simulate does not read the shock_paths block (in Dynare 7.2 neither)")
    periods = _num(ws, "periods")
    if _news(ws):
        bad = []
        if _num(ws, "irf") != 40:
            bad.append(f"irf={_d(_num(ws, 'irf'))} (default: 40)")
        if periods != 0:
            bad.append(f"periods={_d(periods)} (default: 0)")
        if given:
            bad.append("irf_shocks")
        if _flag(ws, "relative_irf"):
            bad.append("relative_irf=true (default: false)")
        if _num(ws, "impulse_responses.plot_threshold") != 1e-10:
            bad.append(f"irf_plot_threshold={_num(ws, 'impulse_responses.plot_threshold'):g} (default: 1e-10)")
        if bad:
            raise _err("simulate:IncompatibleOptions", "News shock simulation (shocks block with periods/values) is incompatible with stochastic IRF "
                       "options.\nThe following non-default options were detected:\n  - " + "\n  - ".join(bad) + "\nRemove these options or use a "
                       "shocks block without periods/values for stochastic simulation.")
        return news_shocks(ws, var_list, shocks)
    if periods < 0:
        raise _err("simulate:NegativePeriods", "Option periods cannot be negative.")
    ws.set_oo("irfs", irfs(ws, var_list, shocks))
    if periods > 0:
        S = np.atleast_2d(np.asarray(farr(M["Sigma_e"]), float)) if not _empty(M.get("Sigma_e")) else np.zeros((0, 0))
        left_out = any(e not in shocks and k < len(S) and S[k, k] != 0 for k, e in enumerate(exo))
        if left_out and not dynare_bug("het-irf-shocks-in-simulation", getattr(ws.model, "_replicate_dynare_bugs", False), ws.model):
            shocks = exo                                     # irf_shocks chooses the responses, not the shocks of the path
        stochastic(ws, var_list, shocks)


def irfs(ws, var_list, shocks):
    """``oo_irfs = heterogeneity.simulate_irfs(M_, options_, oo_, var_list, shock_list)``"""
    M, G = ws.M_, _G(ws)
    exo, endo = names_of(M["exo_names"]), names_of(M["endo_names"])
    irf, T = int(_num(ws, "irf")), int(_num(ws, "heterogeneity.solve.truncation_horizon"))
    if irf > T:
        raise _err("simulate_irfs:HorizonTooLong", f"Requested irf={irf} exceeds Jacobian truncation horizon {T}. Increase truncation_horizon in "
                   "heterogeneity_solve or reduce irf.")
    from ..moments import get_lower_cholesky_covariance
    S = np.asarray(farr(M["Sigma_e"]), float) if not _empty(M.get("Sigma_e")) else np.zeros((0, 0))
    cs = np.asarray(get_lower_cholesky_covariance(S, _num(ws, "add_tiny_number_to_cholesky")), float) if S.size else S
    relative, alone = _flag(ws, "relative_irf"), _flag(ws, "irf_shock_alone")
    out = Struct()
    for s in shocks:
        k = exo.index(s)
        std = cs[k, k] if k < len(cs) else 0.0
        size = {s: 100.0 if relative else std}
        if alone:                               # pydyn's own: this shock only, at its full standard deviation
            if not relative and std > 0:
                size[s] = float(np.sqrt(S[k, k]))
        elif std > 0:                           # as stoch_simul: the shocks correlated with this one move too
            others = {e: cs[i, k] * (100.0 / std if relative else 1.0) for i, e in enumerate(exo) if e != s and i < len(cs) and cs[i, k] != 0}
            if others and not dynare_bug("het-irf-correlated-shocks", getattr(ws.model, "_replicate_dynare_bugs", False), ws.model):
                size.update(others)
        for v in var_list:
            if v not in endo:
                ws.het_warning(f'Variable "{v}" not found, skipping')
                continue
            if v not in G or s not in G[v]:
                ws.het_warning(f'No Jacobian found for variable "{v}" and shock "{s}", skipping')
                continue
            y = sum(farr(G[v][e])[:, 0] * q for e, q in size.items()) + 0.0
            out[f"{v}_{s}"] = ret(np.array(y[:irf]).reshape(-1, 1))
    if not _flag(ws, "nograph"):
        plot_irfs(ws, out, shocks, var_list)
    return out


def _convolve(path, u, e):
    """path(t) + the sum over s of u(s) * e(t + T - s): in Octave mode term by term, as Dynare's loops add them."""
    T, periods = len(u), len(path)
    if _rl.exact():
        at = np.arange(periods) + T - 1
        for s in range(T):
            path = path + u[s] * e[at - s]
        return path
    if T * periods < 200000:
        return path + np.convolve(e, u, "valid")
    from scipy.signal import fftconvolve
    return path + fftconvolve(e, u, "valid")


def stochastic(ws, var_list, shocks):
    """``oo_ = heterogeneity.simulate_stochastic_shocks(M_, options_, oo_, var_list, shock_list)``"""
    M, G = ws.M_, _G(ws)
    exo, endo = names_of(M["exo_names"]), names_of(M["endo_names"])
    if _empty(M.get("Sigma_e")):
        raise _err("simulate_stochastic_shocks:NoShockVariance", "M_.Sigma_e is empty. Declare shock variances in shocks block.")
    periods, T = int(_num(ws, "periods")), int(_num(ws, "heterogeneity.solve.truncation_horizon"))
    S = np.asarray(farr(M["Sigma_e"]), float)
    on = np.flatnonzero(np.diag(S) != 0)
    n = periods + T - 1
    dynare_seed(ws.I, ["default"])                       # set_dynare_seed_local_options([], false, 'default')
    e = np.zeros((len(exo), n))
    if len(on):
        C = _chol(S[np.ix_(on, on)])
        z = np.asarray(ws.rng.randn((len(on), n)), float).reshape(len(on), n)
        e[on] = _rl.mtimes(z.T, C).T if _rl.exact() else (z.T @ C).T
    y0 = vector(ws.oo_["heterogeneity"]["mat"]["y"])
    Y = np.zeros((len(endo), periods), order="F")
    for i, v in enumerate(endo):
        path = np.zeros(periods)
        for s in shocks:
            if v not in G or s not in G[v]:
                raise _err("simulate_stochastic_shocks:NoJacobian", f'No Jacobian found for variable "{v}" and shock "{s}". Run heterogeneity_solve '
                           "first.")
            u = farr(G[v][s])
            if u.shape[0] < T:
                raise MatlabError(f"index ({T},_): out of bound {u.shape[0]}")
            path = _convolve(path, u[:T, 0], e[exo.index(s)])
        Y[i] = y0[i] + path
    ws.set_oo("endo_simul", ret(Y))
    if not _flag(ws, "nograph"):
        plot_simulation(ws, Y, var_list, "Heterogeneity: Stochastic Simulation", "_simulation", "Stochastic simulation.", "simulation")


def _chol(S):
    if _rl.exact():
        C, info = _rl.chol(S)
        if info:
            raise MatlabError("chol: input matrix must be positive definite")
        return C
    try:
        return np.linalg.cholesky(S).T
    except np.linalg.LinAlgError:
        raise MatlabError("chol: input matrix must be positive definite") from None


def exo_path(ws):
    """``make_ex_`` for a model without initial or terminal conditions: ``oo_.exo_simul`` (lags + periods + leads rows)."""
    M, oo = ws.M_, ws.oo_
    lag, lead = int(_num_of(M["maximum_lag"])), int(_num_of(M["maximum_lead"]))
    x0 = vector(oo["exo_steady_state"]) if not _empty(oo.get("exo_steady_state")) else np.zeros(int(_num_of(M["exo_nbr"])))
    X = np.tile(x0, (lag + lead, 1))
    first = _opt(ws, "simul.first_simulation_period")
    for d in sa_parts(M["det_shocks"])[1]:
        if isinstance(d["periods"], DatesV):
            raise MatlabError("heterogeneity_simulate: shocks dated with dates need simul.first_simulation_period (not supported)") if _empty(first) \
                else MatlabError("heterogeneity_simulate: shocks set at dates are not supported; use period numbers")
        k = vector(d["periods"]).astype(int) + lag
        if (k == 0).any():
            raise MatlabError("make_ex_: The model does not have lags, so you cannot set values for period 0")
        if (k < 1).any():
            raise MatlabError(f"index ({k.min()},_): out of bound; value {k.min()} out of bound {len(X)}")
        i, v = int(_num_of(d["exo_id"])) - 1, vector(d["value"])
        if bool(np.ravel(d["exo_det"])[0]):
            continue
        kind = d["type"]
        if kind == "multiply_steady_state":
            v = x0[i] * v
        elif kind != "level":
            raise MatlabError("Option relative_to_initval of mshocks block cannot be used without an endval block")
        if v.size not in (1, k.size):
            raise MatlabError(f"=: nonconformant arguments (op1 is {k.size}x1, op2 is {v.size}x1)")
        if k.max() > len(X):
            X = np.vstack([X, np.zeros((k.max() - len(X), X.shape[1]))])
        X[k - 1, i] = v
    return X, lag, lead


def _num_of(v):
    return float(np.ravel(farr(v))[0])


def news_shocks(ws, var_list, shocks):
    """``oo_ = heterogeneity.simulate_news_shocks(M_, options_, oo_, var_list, shock_list)``"""
    M, oo, G = ws.M_, ws.oo_, _G(ws)

    def stop(name, text):
        return _err("simulate_news_shocks:" + name, text)
    X, lag, lead = exo_path(ws)
    if not _empty(M.get("endo_histval")):
        raise stop("HistvalNotSupported", "histval not supported for news shock simulation. Simulation starts from steady state.")
    if not _empty(oo.get("initial_steady_state")) or not _empty(oo.get("initial_exo_steady_state")):
        raise stop("EndvalNotSupported", "endval not supported for news shock simulation. Simulation starts from steady state.")
    s = oo.get("initval_series")
    if s is not None and getattr(s, "nobs", 0):
        raise stop("InitvalSeriesNotSupported", "initval_series not supported for news shock simulation. Simulation starts from steady state.")
    last = max(int(vector(d["periods"]).max()) for d in sa_parts(M["det_shocks"])[1])
    if len(X) < lag + last + lead:                               # no rows for the leads after the last shock: its period is lost
        if not dynare_bug("het-news-last-shock-lost", getattr(ws.model, "_replicate_dynare_bugs", False), ws.model):
            X = np.vstack([X, np.zeros((lag + last + lead - len(X), X.shape[1]))])
    ws.set_oo("exo_simul", ret(np.asfortranarray(X)))
    periods, T = len(X) - lag - lead, int(_num(ws, "heterogeneity.solve.truncation_horizon"))
    if periods <= 0:
        raise stop("InvalidPeriods", "Invalid simulation horizon: periods must be positive.")
    if periods > T:
        raise stop("SequenceTooLong", f"Simulation horizon periods={periods} exceeds Jacobian truncation horizon {T}. Reduce periods or increase "
                   "truncation_horizon in heterogeneity_solve.")
    exo, endo = names_of(M["exo_names"]), names_of(M["endo_names"])
    e = X[lag:lag + periods]
    y0 = vector(oo["heterogeneity"]["mat"]["y"])
    Y = np.zeros((len(endo), periods), order="F")
    for i, v in enumerate(endo):
        dev = np.zeros(periods)
        for s in shocks:
            if v not in G or s not in G[v]:
                raise stop("NoJacobian", f'No Jacobian found for variable "{v}" and shock "{s}". Run heterogeneity_solve first.')
            g, x = farr(G[v][s])[:periods, :periods], e[:, exo.index(s)]
            dev = dev + (np.ravel(_rl.mtimes(g, x.reshape(-1, 1))) if _rl.exact() else g @ x)
        Y[i] = y0[i] + dev
    ws.set_oo("endo_simul", ret(Y))
    if not _flag(ws, "nograph"):
        plot_simulation(ws, Y, var_list, "Heterogeneity: Deterministic Shock Sequence", "_det_simulation", "Deterministic shock sequence.",
                        "det_simulation")


# ---------------------------------------------------------------------------------------------- figures
def _tex_name(ws, v):
    M = ws.M_
    names = names_of(M["endo_names"])
    return names_of(M["endo_names_tex"])[names.index(v)] if v in names else v


def _eps(ws):
    f = _opt(ws, "graph_format", "eps")
    return "eps" in ([f] if isinstance(f, str) else names_of(f))


def _loader(ws, suffix, routine):
    if not (_flag(ws, "TeX") and _eps(ws)):
        return None
    from ..latex import datestr_now
    f = ws.tex_open(f"{ws.name}/graphs/{ws.name}{suffix}.tex")
    f.fprintf(r"%% TeX eps-loader file generated by heterogeneity." + routine + r" (Dynare).\n")
    f.fprintf("%% " + datestr_now() + r"\n")
    f.fprintf(r" \n")
    return f


def _figure_tex(ws, f, stem, k, nc, caption, label, newline=True):
    if f is None:
        return
    width = _num(ws, "figures.textwidth", 0.8) * min(k / nc, 1)
    f.fprintf(r"\\begin{figure}[H]\n")
    f.fprintf(r"\\centering \n")
    f.fprintf(r"\\includegraphics[width=%2.2f\\textwidth]{%s}\n", width, stem)
    f.fprintf(r"\\caption{%s}" + (r"\n" if newline else ""), caption)
    f.fprintf(r"\\label{Fig:%s}\n", label)
    f.fprintf(r"\\end{figure}\n")
    f.fprintf(r" \n")


def _close(f):
    if f is not None:
        f.fprintf(r" \n")
        f.fprintf(r"%% End Of TeX file. \n")
        f.close()


def plot_irfs(ws, out, shocks, var_list):
    """``plot_irfs.m``: per shock the responses that reach the threshold, nine to a figure (the figures of ``stoch_simul``)."""
    from ..figures import pltorg
    if not out:
        return
    tex = _flag(ws, "TeX")
    f = _loader(ws, "_IRF", "plot_irfs")
    level = _num(ws, "impulse_responses.plot_threshold")
    relative = "Relative impulse" if _flag(ws, "relative_irf") else "Impulse"
    texnames = dict(zip(names_of(ws.M_["exo_names"]), names_of(ws.M_["exo_names_tex"])))
    for s in shocks:
        rows = []
        for v in var_list:
            y = out.get(f"{v}_{s}")
            if y is None:
                continue
            y = vector(y)
            if np.nanmax(np.abs(y)) >= level:
                rows.append((f"${_tex_name(ws, v)}$" if tex else v, y))
            elif _flag(ws, "debug"):
                ws.het_print(f"heterogeneity.plot_irfs: The IRF of {v} to {s} is smaller than the irf_plot_threshold of {level:4.3f} and will not be "
                             "displayed.\n")
        if not rows:
            continue
        ws.fig_irf(s, rows)
        n, (nbplt, _, nc, _, lc, nstar) = len(rows), pltorg(len(rows))
        cap = f"{relative} response functions (orthogonalized shock to ${texnames[s]}$)."
        stem = f"{ws.name}/graphs/{ws.name}_IRF_{s}"
        if nbplt == 1:
            _figure_tex(ws, f, stem, n, nc, cap, f"IRF:{s}")
            continue
        for k in range(1, nbplt + 1):
            last = k == nbplt
            _figure_tex(ws, f, f"{stem}{k}", n - (nbplt - 1) * nstar if last else nstar, lc if last else nc, cap, f"IRF:{s}:{k}", newline=False)
    _close(f)


def plot_simulation(ws, Y, var_list, title, suffix, caption, label):
    """``plot_simulation.m``"""
    from ..figures import pltorg
    endo = names_of(ws.M_["endo_names"])
    for v in var_list:
        if v not in endo:
            raise _err("plot_time_series:UnknownVariable", f'Variable "{v}" not found in M_.endo_names.')
    f = _loader(ws, suffix, "plot_time_series")
    n, T = len(var_list), Y.shape[1]
    nbplt, nr, nc, lr, lc, nstar = pltorg(n)
    if nbplt == 0:
        return
    tex, g, x = _flag(ws, "TeX"), ws.gfx, np.arange(1, T + 1)
    for k in range(1, nbplt + 1):
        last = k == nbplt
        r, c = (lr, lc) if last and nbplt > 1 else (nr, nc)
        g.figure(title if nbplt == 1 else f"{title} figure {k}")
        rows = var_list[(k - 1) * nstar:k * nstar]
        for j, v in enumerate(rows):
            g.subplot(r, c, j + 1)
            g.plot(x, Y[endo.index(v)], "-k", linewidth=1)
            g.title(f"${_tex_name(ws, v)}$" if tex else v)
            g.xlim([1, T])
        number = "" if nbplt == 1 else str(k)
        ws._fig_save(ws._graph_stem(suffix + number))
        _figure_tex(ws, f, f"{ws.name}/graphs/{ws.name}{suffix}{number}", len(rows), c, caption, label + (f":{k}" if number else ""))
    _close(f)
