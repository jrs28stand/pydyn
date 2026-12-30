# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Behaviour follows Dynare 7.2 (matlab/shock_decomposition/shock_decomposition.m, the branch of
# options_.shock_decomp.forecast_type; Copyright (C) Dynare Team, GPL-3.0-or-later).
"""Shock decomposition of a forecast: ``shock_decomposition(forecast_type=unconditional|conditional)``.

The decomposition runs over the smoothed sample followed by the forecast.  In the forecast periods the "smoothed"
column (the last one) holds the forecast of the requested variables in deviation from the steady state (zero for the
other variables); the shocks are zero for an unconditional forecast and the forecast's controlled exogenous variables
for a conditional one."""
from __future__ import annotations

import numpy as np

#: pydyn's own setting: the periods without observations that shock_decomposition and initial_condition_decomposition add
SETTING = "options_.shock_decomp.forecast_periods"


class ForecastDecompositionError(Exception):
    """A MATLAB error of Dynare's routine (``message`` is MATLAB's text)."""


def forecast_decomposition(smoothed, shocks, G, H, kind, i_var, forecast_means, ys, init_state=0,
                           controlled_exo=None, max_lag=1):
    """The array ``z`` (n_endo, n_exo + 2, gend) of ``shock_decomposition.m`` with a forecast type.

    ``smoothed`` (T, n_endo): smoothed variables in deviation from the mean, declaration order; ``shocks`` (T, n_exo):
    smoothed shocks; ``G`` (n_endo, n_endo) and ``H`` (n_endo, n_exo): ``dr.ghx(inv_order_var, :)`` spread to
    declaration order and ``dr.ghu(inv_order_var, :)`` (one lag); ``kind``: "unconditional" or "conditional";
    ``i_var``: 0-based indices of the variables; ``forecast_means``: {index: forecast path} for each of them (the
    conditional paths start at the initial period, which is dropped); ``ys``: steady state at the smoother's
    parameters (declaration order); ``controlled_exo``: (n_exo paths) of the conditional forecast's controlled
    exogenous variables.
    """
    smoothed = np.asarray(smoothed, float)
    shocks = np.asarray(shocks, float)
    T, n = smoothed.shape
    nx = shocks.shape[1]
    i0 = int(i_var[0])
    L = len(forecast_means[i0])
    gend = T + L - (1 if kind == "conditional" else 0)
    eps = np.zeros((nx, gend))
    z = np.zeros((n, nx + 2, gend))
    eps[:, :T] = shocks.T
    z[:, nx + 1, :T] = smoothed.T
    for i in i_var:
        path = np.asarray(forecast_means[int(i)], float).ravel()
        if kind == "conditional":
            path = path[1:]
        if path.size != gend - T:
            raise ForecastDecompositionError("Unable to perform assignment because the size of the left and right sides are not the same.")
        z[int(i), nx + 1, T:] = path - ys[int(i)]
    if kind == "conditional":
        cp = len(controlled_exo[0])
        if T + cp > gend:
            raise ForecastDecompositionError("out of bound; value %d out of bound %d" % (T + cp, gend))
        for i in range(nx):
            c = np.asarray(controlled_exo[i], float).ravel()
            if c.size != cp:
                raise ForecastDecompositionError("Unable to perform assignment because the size of the left and right sides are not the same.")
            eps[i, T:T + cp] = c
    for t in range(gend):
        if t > 0:
            z[:, :nx, t] = G @ z[:, :nx, t - 1]
        if t + 1 > init_state:
            z[:, :nx, t] += H * eps[:, t][None, :]
        z[:, nx, t] = z[:, nx + 1, t] - z[:, :nx, t].sum(axis=1)
    return z


class ForecastDecompositionWarning(UserWarning):
    """A decomposition of a forecast that may not be what was meant (docs/FORECAST_DECOMPOSITIONS.md)."""


def forecast_periods(value, what=SETTING) -> int:
    """The setting ``forecast_periods`` as an integer: None, or empty as ``[]`` in MATLAB, is 0.  Anything but a non-negative
    integer raises ValueError."""
    if value is None:
        return 0
    try:
        a = np.asarray(value)
        if a.size == 0 and not isinstance(value, str):
            return 0
        ok = a.size == 1 and a.dtype.kind in "iuf"
        v = float(a.ravel()[0]) if ok else -1.0
    except (TypeError, ValueError):
        v = -1.0
    if not (v >= 0 and np.isfinite(v) and v == int(v)):
        shown = value.ravel().tolist() if isinstance(value, np.ndarray) else value
        raise ValueError(f"{what} must be a non-negative integer, the number of periods to add after the last observation "
                         f"used (it is {shown!r})")
    return int(v)


def continued(smoothed, shocks, G, periods):
    """The smoothed variables (deviations, one row per period) and shocks, followed by ``periods`` periods without
    observations: with nothing observed after the sample, the smoother gives the forecast from the last smoothed state and
    shocks of zero, and what it gives for the sample does not change."""
    if not periods:
        return smoothed, shocks
    rows, last = [], np.asarray(smoothed)[-1]
    for _ in range(periods):
        last = G @ last
        rows.append(last)
    return np.vstack([smoothed, rows]), np.vstack([shocks, np.zeros((periods, np.shape(shocks)[1]))])


def warn_other_start(gap, names, sample_end, histval, periods, kind="unconditional", trends=False):
    """Say that the forecast that ``shock_decomposition(forecast_type=<kind>)`` decomposes does not start from the last
    smoothed state.  ``gap``: the largest difference of each variable; ``histval``: M_.endo_histval is set; ``periods``: the length of the forecast;
    ``trends``: the smoothed observed variables hold an observation trend or a prefilter mean, which smoother2histval takes over."""
    from .dynare_bugs import warn_outer
    k = int(np.argmax(gap))
    plain = kind == "unconditional"
    command, field = ("forecast", "forecast") if plain else ("conditional_forecast", "conditional_forecast")
    text = (f"shock_decomposition(forecast_type={kind}, parameter_set=calibration): the forecast in oo_.{field} does not "
            f"start from the end of the sample ({sample_end}). It differs from "
            + ("the forecast that continues the smoothed variables, by up to " if plain else "the smoothed variables at that date, by ") +
            f"{gap[k]:.3g} for {names[k]}, and the decomposition puts this gap into \"Initial values\". ")
    if histval:
        text += ("The forecast started from the values of histval or of an earlier smoother2histval, or it was computed with other "
                 "parameters. ")
    else:
        text += f"Without starting values, the {command} command starts from the steady state. "
    if trends:
        text += ("smoother2histval does not help in this model: it takes the smoothed variables with their observation trends and the mean of prefiltered data "
                 "as starting values. ")
    else:
        text += ("To decompose the forecast that continues the sample, write `smoother2histval;` between calib_smoother and "
                 f"{command}. ")
    if plain:
        text += (("To decompose the forecast that continues the sample, leave" if trends else "Or leave") + f" out forecast and forecast_type and write `{SETTING} = {periods};` (pydyn only) before shock_decomposition: it adds "
             f"{periods} periods after the sample. ")
    text += "See docs/FORECAST_DECOMPOSITIONS.md."
    warn_outer(text, ForecastDecompositionWarning, stacklevel=3, key="forecast_type-start " + kind)


def warn_realtime(periods):
    """``realtime_shock_decomposition`` has a forecast option of its own."""
    from .dynare_bugs import warn_outer
    warn_outer(f"{SETTING} = {periods} has no effect on realtime_shock_decomposition, which has an option of its own: write "
               f"realtime_shock_decomposition(forecast={periods}, ...) to add {periods} forecast periods to each vintage.",
               ForecastDecompositionWarning, stacklevel=3, key="realtime-forecast-periods")
