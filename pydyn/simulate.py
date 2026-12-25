# This file is part of pydyn.
#
# It is a Python port of matlab/stochastic_solver/simult_.m and irf.m from Dynare 7.2
# (Copyright (C) 2001-2026 Dynare Team, https://www.dynare.org), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Simulation and impulse responses from perturbation decision rules (any order).

Ports of Dynare's ``simult_.m`` and ``irf.m``. Decision rules are dicts as returned by
``pydyn.k_order`` (or ``FirstOrderSolution.as_dr()``): arrays ``ghx``, ``ghu``, ``ghxx`` ... with
rows in decision-rule order, plus ``ys``, ``order_var`` and ``state_var``.

As ``simult_.m``: orders 1, 2 and pruned 3 are Dynare's MATLAB recursions (ported); order 3 without pruning and every
order above 3 (pruned or not) go through Dynare's ``k_order_simul`` MEX file (Fortran, compiled into the k-order
library), which evaluates the folded tensors ``g_0 ... g_k`` (``pruning_g_*`` with pruning).
"""
from __future__ import annotations

import numpy as np


def _as_dr(dr):
    return dr.as_dr() if hasattr(dr, "as_dr") else dr


def _kr(a, b):
    """Row-wise Kronecker product of two (R, p) and (R, q) arrays: row r is ``kron(a[r], b[r])``."""
    return (a[:, :, None] * b[:, None, :]).reshape(a.shape[0], -1)


_THIRD = ("ghxx", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")


def simulate(dr, shocks, order=None, pruning=None, y0=None) -> np.ndarray:
    """Simulate levels for a (T, n_exo) shock array; returns (T, n_endo) in declaration order.

    ``y0`` is the initial level vector (default: steady state). At order 2 with ``pruning`` this is
    the Kim et al. (2008) scheme; at order 3 with ``pruning`` the Andreasen et al. (2018) scheme.
    """
    shocks = np.atleast_2d(np.asarray(shocks, float))
    return simulate_batch(dr, shocks[None], order=order, pruning=pruning, y0=y0)[0]


def simulate_batch(dr, shocks, order=None, pruning=None, y0=None) -> np.ndarray:
    """``simulate`` for R independent shock paths at once: ``shocks`` is (R, T, n_exo) and ``y0``
    a level vector or an (R, n_endo) array; returns (R, T, n_endo). The time recursion is the same
    as ``simulate``; the replications share each step's matrix products."""
    dr = _as_dr(dr)
    order = dr.get("order", 1) if order is None else order
    pruning = bool(dr.get("pruning", False)) if pruning is None else bool(pruning)   # as the rule was solved
    if order > dr.get("order", 1):
        raise ValueError(f"decision rule only available up to order {dr.get('order', 1)}")
    ys, ov, sv = dr["ys"], np.asarray(dr["order_var"]), np.asarray(dr["state_var"])
    shocks = np.asarray(shocks, float)
    R, T = shocks.shape[0], shocks.shape[1]
    n = len(ys)
    y0 = np.broadcast_to(ys if y0 is None else np.asarray(y0, float), (R, n))
    out = np.empty((R, T, n))
    ghxT, ghuT = dr["ghx"].T, dr["ghu"].T
    ys_ov, ys_sv = ys[ov], ys[sv]
    pos = {v: i for i, v in enumerate(ov)}
    ipred = np.array([pos[v] for v in sv], int)       # rows of the states in DR order

    from . import reflapack as _rl
    # another order of the same sums (folded tensors, blocks of periods). At order 2 the compiled loops below take all the paths
    # of a period in one product and there is little to fold: only long paths, or many paths with pruning and several states, gain
    if T > 1 and _rl.regroup() and (order == 3 or (order == 2 and (T >= 500 or (pruning and len(sv) >= 8 and R >= 100)))):
        from . import _simfold
        if order == 2 or all(isinstance(dr.get(k), np.ndarray) for k in _THIRD):
            out_f = _simfold.simulate(dr, order, pruning, ys, ov, ipred, sv, shocks, y0)
            if out_f is not None:
                return out_f

    if order > 3 or (order == 3 and not pruning):
        ks = _k_order_simul(dr, shocks, order, pruning, y0)
        if ks is not None:
            return ks
        if order > 3:
            raise ValueError(f"simulation at order {order} needs the folded tensors g_0 ... g_{order} of the k-order solver "
                             "(pydyn.k_order) and the k-order library with Dynare's k_order_simul (korder/build.sh)")

    if order == 1 and _rl.exact() and dr["ghu"].size and dr["ghx"].size:
        # simult_.m at order 1 with Octave's operators: deviations from the steady state throughout, epsilon = ghu*ex_' (dgemm),
        # y_(order_var,i) = ghx*yhat + epsilon(:,i-1) (dgemv), the steady state added at the end
        from . import _ckernel
        ghx, ghu = np.asarray(dr["ghx"], float), np.asarray(dr["ghu"], float)
        for r in range(R):
            eps = _rl.mtimes(ghu, shocks[r], tb=True)                     # n x T, rows in DR order
            if _ckernel.lib() is not None and T > 0:                      # the loop below, compiled
                out[r] = _ckernel.simult1_ref(ghx, eps, ov, sv, y0[r] - ys, ys)
                continue
            yd = np.empty((n, T + 1))
            yd[:, 0] = y0[r] - ys
            for t in range(T):
                yhat = yd[sv, t][:, None]
                yd[ov, t + 1] = _rl.mtimes(ghx, yhat).ravel() + eps[:, t]
            out[r] = (yd + ys[:, None])[:, 1:].T
        return out

    if (order == 2 or (order == 3 and pruning)) and _rl.exact() and dr["ghu"].size and dr["ghx"].size:
        from . import _ckernel
        if _ckernel.lib() is not None and T > 0:                          # simult_.m with Octave's operators
            half = 0.5 if order == 2 else 1.0
            rules = [dr["ghx"], dr["ghu"], half * dr["ghxx"], half * dr["ghuu"], dr["ghxu"], dr["ghs2"]]
            if order == 3:
                rules += [dr[k] for k in ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")]
            for r in range(R):
                out[r] = _ckernel.simult23_ref(order, pruning, rules, shocks[r], ov, sv, ipred, y0[r], ys)
            return out

    from . import _ckernel
    if order in (1, 2) and T > 1 and _ckernel.lib() is not None:     # compiled recursion, bit for bit with the loops below
        mats = [ghxT, ghuT] if order == 1 else [ghxT, ghuT, dr["ghxx"].T, dr["ghuu"].T, dr["ghxu"].T,
                                                 dr["ghs2"].ravel()]
        out_c = _ckernel.simulate(order, pruning, ys, ov, sv, ipred, mats, shocks, y0)
        if out_c is not None:
            return out_c

    if order == 1:
        x = np.ascontiguousarray(y0[:, sv] - ys_sv)
        for t in range(T):
            out[:, t, ov] = ys_ov + (x @ ghxT + shocks[:, t] @ ghuT)
            x = np.ascontiguousarray(out[:, t, sv] - ys_sv)      # C order: fixes numpy's BLAS calls (the kernel's)
        return out

    ghxxT, ghxuT, ghuuT = dr["ghxx"].T, dr["ghxu"].T, dr["ghuu"].T
    ghs2 = dr["ghs2"].ravel()
    if order == 2:
        const = ys_ov + 0.5 * ghs2
        x = np.ascontiguousarray(y0[:, sv] - ys_sv)   # state used in the full recursion
        x1 = x.copy()                    # first-order state (pruning)
        for t in range(T):
            u = shocks[:, t]
            xq = x1 if pruning else x
            quad = 0.5 * (_kr(xq, xq) @ ghxxT) + 0.5 * (_kr(u, u) @ ghuuT) + _kr(xq, u) @ ghxuT
            out[:, t, ov] = const + x @ ghxT + u @ ghuT + quad
            if pruning:
                x1 = np.ascontiguousarray((x1 @ ghxT + u @ ghuT)[:, ipred])
            x = np.ascontiguousarray(out[:, t, sv] - ys_sv)      # C order: fixes numpy's BLAS calls (the kernel's)
        return out

    if order != 3:
        raise NotImplementedError("simulation above third order")
    ghxxxT, ghxxuT, ghxuuT, ghuuuT = dr["ghxxx"].T, dr["ghxxu"].T, dr["ghxuu"].T, dr["ghuuu"].T
    ghxssT, ghussT = dr["ghxss"].T, dr["ghuss"].T
    if pruning:
        x1 = y0[:, sv] - ys_sv
        x2 = np.zeros_like(x1)
        x3 = np.zeros_like(x1)
        for t in range(T):
            u = shocks[:, t]
            yu = _kr(x1, u)
            y3 = x3 @ ghxT + _kr(x1, x2) @ ghxxT + _kr(x2, u) @ ghxuT + (
                _kr(_kr(x1, x1), x1) @ ghxxxT + _kr(_kr(u, u), u) @ ghuuuT
                + 3 * (_kr(x1, yu) @ ghxxuT + _kr(yu, u) @ ghxuuT + x1 @ ghxssT + u @ ghussT)) / 6
            y2 = x2 @ ghxT + 0.5 * (_kr(x1, x1) @ ghxxT + _kr(u, u) @ ghuuT + 2 * (yu @ ghxuT) + ghs2)
            y1 = x1 @ ghxT + u @ ghuT
            out[:, t, ov] = ys_ov + y1 + y2 + y3
            x1, x2, x3 = y1[:, ipred], y2[:, ipred], y3[:, ipred]
        return out
    x = np.ascontiguousarray(y0[:, sv] - ys_sv)
    for t in range(T):
        u = shocks[:, t]
        xu = _kr(x, u)
        yh = (x @ ghxT + u @ ghuT
              + 0.5 * (_kr(x, x) @ ghxxT + 2 * (xu @ ghxuT) + _kr(u, u) @ ghuuT + ghs2)
              + (_kr(_kr(x, x), x) @ ghxxxT + _kr(_kr(u, u), u) @ ghuuuT
                 + 3 * (_kr(x, xu) @ ghxxuT + _kr(xu, u) @ ghxuuT + x @ ghxssT + u @ ghussT)) / 6)
        out[:, t, ov] = ys_ov + yh
        x = yh[:, ipred]
    return out


def _k_order_simul(dr, shocks, order, pruning, y0):
    """simult_.m's branch ``iorder > 3 || (iorder == 3 && ~pruning)``: Dynare's ``k_order_simul`` MEX file, once per
    replication; ``shocks`` is (R, T, n_exo), ``y0`` (R, n_endo) in levels. Returns (R, T, n_endo), or None when ``dr``
    has no folded tensors (a rule not computed by the k-order solver) or the library lacks the MEX file."""
    from . import korder
    pre = "pruning_g_" if pruning else "g_"
    first = 1 if pruning else 0
    if not all(isinstance(dr.get(f"{pre}{i}"), np.ndarray) for i in range(first, order + 1)) or \
            not korder.have_mex("k_order_simul"):
        return None
    ov = np.asarray(dr["order_var"], int)
    ys = np.asarray(dr["ys"], float)
    cnt = dr.get("_counts")
    if cnt is None:
        return None
    tens = {f"g_{i}": np.asarray(dr[f"{pre}{i}"], float) for i in range(first, order + 1)}
    drs = {"pruning": tens} if pruning else tens
    R, T, n = shocks.shape[0], shocks.shape[1], len(ys)
    out = np.empty((R, T, n))
    for r in range(R):
        y = korder.mex_call("k_order_simul", 1, float(order), float(cnt["nstatic"]), float(cnt["npred"]),
                            float(cnt["nboth"]), float(cnt["nfwrd"]), float(shocks.shape[2]), y0[r][ov],
                            shocks[r].T, ys[ov], drs, bool(pruning))[0]
        out[r][:, ov] = y[:, 1:].T
    return out


def irf(dr, impulse, Sigma_e=None, periods=40, order=None, pruning=None, drop=100, replic=50,
        rng=None, draws=None, model=None) -> np.ndarray:
    """Impulse responses, shape (periods, n_endo), deviations as Dynare reports them.

    ``impulse`` is the vector of the shocks of the first period, or the name of one shock: a shock of one standard deviation
    (with correlated shocks, its column of the Cholesky factor of ``Sigma_e``), as in ``oo_.irfs``.  A solution of
    ``pydyn.first_order`` knows the names; with a dict of decision rules (``pydyn.k_order``) pass ``model=``.

    At order 1 this is the exact linear response. At higher orders it is Dynare's simulation-based
    generalised IRF: the average over ``replic`` random shock paths of the difference between the
    path with ``impulse`` added in period ``drop + 1`` and the path without it. ``draws`` (shape
    (periods + drop, n_shocks_with_variance, replic), standard normal) can be given to make the
    result reproducible; otherwise ``rng`` (a numpy Generator) is used.
    """
    if isinstance(impulse, str):
        names = model.exo_names if model is not None else getattr(dr, "exo_names", None)
        if Sigma_e is None:
            Sigma_e = model.Sigma_e if model is not None else getattr(dr, "Sigma_e", None)
        if names is None or Sigma_e is None:
            raise ValueError("irf: a shock given by name needs the model (model=m) with these decision rules")
        if impulse not in names:
            raise ValueError(f"irf: {impulse!r} is not a shock of the model (the shocks: {', '.join(names)})")
        from .moments import get_lower_cholesky_covariance
        i = list(names).index(impulse)
        impulse = get_lower_cholesky_covariance(np.asarray(Sigma_e, float), 1e-14)[:, i]
        if not impulse[i] > 5e-7:
            raise ValueError(f"irf: the shock {names[i]} has no variance in the model's shocks block; pass a vector")
    dr = _as_dr(dr)
    order = dr.get("order", 1) if order is None else order
    impulse = np.asarray(impulse, float)
    n_exo = impulse.size
    if order == 1:
        ex = np.zeros((periods, n_exo))
        ex[0] = impulse
        return simulate(dr, ex, order=1) - dr["ys"]
    if Sigma_e is None:
        raise ValueError("Sigma_e is needed for impulse responses above first order")
    Sigma_e = np.asarray(Sigma_e, float)
    active = np.nonzero(np.diag(Sigma_e) != 0)[0]
    chol_u = np.linalg.cholesky(Sigma_e[np.ix_(active, active)]).T     # upper factor, as chol() in MATLAB
    if draws is None:
        rng = np.random.default_rng() if rng is None else rng
        draws = rng.standard_normal((periods + drop, len(active), replic))
    else:
        draws = np.asarray(draws, float)
        replic = draws.shape[2]
        if draws.shape[0] != periods + drop:
            raise ValueError("draws must have periods + drop rows")
    ex1 = np.zeros((replic, periods + drop, n_exo))
    ex1[:, :, active] = np.moveaxis(draws, 2, 0) @ chol_u
    ex2 = ex1.copy()
    ex2[:, drop] += impulse
    y = simulate_batch(dr, np.concatenate([ex1, ex2]), order=order, pruning=pruning)
    acc = (y[replic:, drop:] - y[:replic, drop:]).sum(axis=0)
    return acc / replic
