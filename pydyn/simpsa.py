# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of Dynare 7.2's matlab/optimization/simpsa.m (with simpsaset.m / simpsaget.m): the SIMPSA algorithm (simplex combined
# with simulated annealing, Cardoso et al., 1996).  Copyright (C) 2005 Henning Schmidt, FCC; Copyright (C) 2006 Brecht
# Donckels, BIOMATH; Copyright (C) 2013-2025 Dynare Team; GPL-3.0-or-later.  Modified in 2026 for Python: the random numbers
# are drawn from pydyn's Octave-compatible stream in the order of the original (``rand`` for the initial simplex, ``rand
# (NDIM+1, 1)`` for the vertex fluctuations, ``rand (1)`` per trial point); the displays and the output structure are not
# produced; the sums behind ``std`` follow Octave's statistics package (``shadow9/std.m``) loaded in the reference runs.
"""Dynare's ``mode_compute = 10`` (``simpsa``) as Octave runs it.

The objective is called with a column vector and returns the value.  ``rng`` is an :class:`pydyn.octave_rng.OctaveRandom`."""
from __future__ import annotations

import math
import time
import warnings

import numpy as np

from .dynare_bugs import dynare_bug, scoped as _scoped

from . import refblas as _rb

__all__ = ["simpsa", "SIMPSA_DEFAULTS", "simpsa_options"]

#: options_.simpsa (default_option_values.m)
SIMPSA_DEFAULTS = dict(TOLFUN=1e-4, TOLX=1e-4, TEMP_END=.1, COOL_RATE=10, INITIAL_ACCEPTANCE_RATIO=.95,
                       MIN_COOLING_FACTOR=.9, MAX_ITER_TEMP_FIRST=50, MAX_ITER_TEMP_LAST=2000, MAX_ITER_TEMP=10,
                       MAX_ITER_TOTAL=5000, MAX_TIME=2500, MAX_FUN_EVALS=20000, DISPLAY="iter")
#: simpsa's own defaults for what options_.simpsa leaves out
_OWN_DEFAULTS = dict(TEMP_START=None, TEMP_END=.1, COOL_RATE=10, INITIAL_ACCEPTANCE_RATIO=0.95, MIN_COOLING_FACTOR=0.9,
                     MAX_ITER_TEMP_FIRST=50, MAX_ITER_TEMP_LAST=2000, MAX_ITER_TEMP=10, MAX_ITER_TOTAL=2500, MAX_TIME=2500,
                     MAX_FUN_EVALS=20000, TOLX=1e-6, TOLFUN=1e-6, DISPLAY="iter", OUTPUT_FCN=None)


def simpsa_options(optim):
    """The ``simpsa`` options of ``dynare_minimize_objective.m`` (case 10): ``options_.simpsa`` updated with the ``optim``
    pairs ``MaxIter`` (MAX_ITER_TOTAL), ``TolFun`` (TOLFUN), ``TolX`` (TOLX; negative: simpsa's own default 1e-6),
    ``EndTemperature`` (TEMP_END), ``MaxFunEvals`` (MAX_FUN_EVALS), ``verbosity`` (DISPLAY); any other key draws Dynare's
    warning and is ignored."""
    o = dict(SIMPSA_DEFAULTS)
    for k, v in dict(optim or {}).items():
        v = v if isinstance(v, str) else float(np.asarray(v).ravel()[0])
        if k.startswith("@"):                  # a field of options_.simpsa written by a MATLAB line, which optim cannot name
            o[k[1:]] = v
        elif k == "MaxIter":
            o["MAX_ITER_TOTAL"] = v
        elif k == "TolFun":
            o["TOLFUN"] = v
        elif k == "TolX":
            if v < 0:
                o.pop("TOLX", None)
            else:
                o["TOLX"] = v
        elif k == "EndTemperature":
            o["TEMP_END"] = v
        elif k == "MaxFunEvals":
            o["MAX_FUN_EVALS"] = v
        elif k == "verbosity":
            o["DISPLAY"] = "none" if v == 0 else "iter"
        else:
            warnings.warn(f"simpsa: Unknown option ({k})!")
    return o


def _std(x):
    """``std (x)`` of a vector as Octave's statistics package computes it: sequential ``sum``, ``sumsq``."""
    n = x.size
    m = _rb.seqsum(x) / n
    d = x - m
    s = _rb.seqsum(d * d) / (n - 1)
    return math.sqrt(s) if n > 1 else 0.0


@_scoped
def simpsa(fun, x0, lb, ub, options, rng, replicate_dynare_bugs=False):
    """``[X, FVAL, EXITFLAG, OUTPUT] = simpsa (FUN, X0, LB, UB, OPTIONS)``.  Returns ``(x, fval, exitflag, info)`` with ``info``
    holding ``nITERATIONS``, ``nFUN_EVALS`` and ``MESSAGE``.

    ``replicate_dynare_bugs``: after the "multiple contraction" simpsa.m moves all NDIM vertices ``P(2:end, :)`` but
    recomputes the costs only of ``Y(2:NDIM)`` (``for k = 2:NDIM``), leaving ``Y(NDIM+1)`` the cost of the vertex before it
    moved.  pydyn recomputes it (``k = 2:NDIM+1``) unless this switch is on."""
    x0 = np.asarray(x0, float).ravel()
    lb = np.asarray(lb, float).ravel()
    ub = np.asarray(ub, float).ravel()
    if x0.size != lb.size or x0.size != ub.size:
        raise ValueError("'LB' and 'X0' have incompatible dimensions in 'SIMPSA'")
    NDIM = x0.size
    OPT = dict(_OWN_DEFAULTS)
    for k, v in (options or {}).items():
        if k not in _OWN_DEFAULTS:
            raise ValueError(f"Unrecognized property name '{k}'.")
        if v is not None:
            OPT[k] = v
    display = OPT["DISPLAY"] == "iter"          # the display is not produced (see the module header)
    state = {"nfev": 0, "ybest": None, "pbest": None}

    def cost(p):
        for i in range(NDIM):
            if p[i] < lb[i]:
                return 1e12 + (lb[i] - p[i]) * 1e6
            if p[i] > ub[i]:
                return 1e12 + (p[i] - ub[i]) * 1e6
        y = float(np.asarray(fun(p.copy())).ravel()[0])
        state["nfev"] += 1
        if state["ybest"] is None or y < state["ybest"]:       # (the first call: YBEST is still empty in simpsa.m)
            state["ybest"] = y
            state["pbest"] = p.copy()
        return y

    exitflag = -2
    message = "something wrong"
    P = np.zeros((NDIM + 1, NDIM))
    Y = np.zeros(NDIM + 1)
    state["pbest"] = x0.copy()
    state["ybest"] = None
    ybest0 = cost(state["pbest"])
    state["ybest"] = ybest0
    temp_loop = 1
    if OPT["TEMP_START"] is None:
        with np.errstate(all="ignore"):
            TEMP = abs(state["ybest"]) * 1e5
    else:
        TEMP = float(OPT["TEMP_START"])
    t0 = time.monotonic()
    state["nfev"] = 1
    nIter = 0
    succ = unsucc = unsucc_costs = 0.0
    ALGOSTEP = "initial simplex"

    def amotry(P, fac):
        psum = np.zeros(NDIM)
        for i in range(NDIM):                         # sum (P(1:NDIM, :)) / NDIM
            psum = psum + P[i]
        psum = psum / NDIM
        ptry = psum * (1 - fac) + P[-1] * fac
        ytry = cost(ptry)
        yftry = ytry - TEMP * abs(math.log(float(rng.rand())))
        return yftry, ytry, ptry

    while True:
        if exitflag != -2:
            break
        if temp_loop == 1:
            maxitertemp = int(OPT["MAX_ITER_TEMP_FIRST"] * NDIM)
            if OPT["TEMP_START"] is None:
                succ = unsucc = unsucc_costs = 0.0
        elif TEMP < OPT["TEMP_END"]:
            TEMP = 0.0
            maxitertemp = int(OPT["MAX_ITER_TEMP_LAST"] * NDIM)
        else:
            maxitertemp = int(OPT["MAX_ITER_TEMP"] * NDIM)
        P[0] = state["pbest"]
        Y[0] = cost(P[0].copy())
        for k in range(NDIM):
            P[k + 1] = P[0]
            P[k + 1, k] = lb[k] + float(rng.rand()) * (ub[k] - lb[k])
            Y[k + 1] = cost(P[k + 1].copy())
        ALGOSTEP = "initial simplex"
        COSTS = np.zeros((NDIM + 1) * maxitertemp)
        ITERTEMP = 0
        for ITERTEMP in range(1, maxitertemp + 1):
            nIter += 1
            u = np.asarray(rng.rand(NDIM + 1), float)
            with np.errstate(all="ignore"):
                YFLUCT = Y + TEMP * np.array([abs(math.log(v)) for v in u])
            order = np.argsort(YFLUCT, kind="stable")
            YFLUCT = YFLUCT[order]
            Y = Y[order]
            P = P[order]
            fin = Y[~np.isnan(Y)]
            ymax = float(np.max(fin)) if fin.size else math.nan
            ymin = float(np.min(fin)) if fin.size else math.nan
            if abs(ymax - ymin) < OPT["TOLFUN"] and temp_loop != 1:
                message = "Change in the objective function value less than the specified tolerance (TOLFUN)."
                exitflag = 1
                break
            if float(np.max(np.abs(P[1:NDIM + 1] - P[0:NDIM]))) < OPT["TOLX"] and temp_loop != 1:
                message = "Change in X less than the specified tolerance (TOLX)."
                exitflag = 2
                break
            if nIter >= OPT["MAX_ITER_TOTAL"] * NDIM or state["nfev"] >= OPT["MAX_FUN_EVALS"] * NDIM * (NDIM + 1):
                message = ("Maximum number of function evaluations (MAX_FUN_EVALS*NDIM*(NDIM+1)) or iterations "
                           "(MAX_ITER_TOTAL*NDIM) reached.")
                exitflag = 0
                break
            if (time.monotonic() - t0) / 60 > OPT["MAX_TIME"]:
                message = "Exceeded maximum time."
                exitflag = -1
                break
            YFTRY, YTRY, PTRY = amotry(P, -1)
            if YFTRY <= YFLUCT[0]:
                YFTRYEXP, YTRYEXP, PTRYEXP = amotry(P, -2)
                if YFTRYEXP < YFTRY:
                    P[-1] = PTRYEXP
                    Y[-1] = YTRYEXP
                    ALGOSTEP = "reflection and expansion"
                else:
                    P[-1] = PTRY
                    Y[-1] = YTRY
                    ALGOSTEP = "reflection"
            elif YFTRY >= YFLUCT[NDIM - 1]:
                YFC, YC, PC = amotry(P, -0.5)
                if YFC < YFLUCT[-1]:
                    P[-1] = PC
                    Y[-1] = YC
                    ALGOSTEP = "one dimensional contraction"
                else:
                    X = np.tile(P[0], (NDIM, 1))                  # ones (NDIM, NDIM) * diag (P(1, :))
                    P[1:] = 0.5 * (P[1:] + X)
                    last = NDIM if dynare_bug("simpsa-contraction", replicate_dynare_bugs) else NDIM + 1
                    for k in range(1, last):
                        Y[k] = cost(P[k].copy())
                    ALGOSTEP = "multiple contraction"
            else:
                P[-1] = PTRY
                Y[-1] = YTRY
                ALGOSTEP = "reflection"
            if temp_loop == 1 and OPT["TEMP_START"] is None:
                if Y[0] > Y[-1]:
                    succ += 1
                elif Y[0] <= Y[-1]:
                    unsucc += 1
                    unsucc_costs += Y[-1] - Y[0]
        if ITERTEMP < maxitertemp:
            break
        COSTS[(ITERTEMP - 1) * NDIM:ITERTEMP * NDIM + 1] = Y
        with np.errstate(all="ignore"):
            if temp_loop == 1 and OPT["TEMP_START"] is None:
                s_u = succ + unsucc
                TEMP = -(unsucc_costs / s_u) / np.log((s_u * OPT["INITIAL_ACCEPTANCE_RATIO"] - succ) / unsucc)
                TEMP = float(TEMP)
            else:
                stdev = np.float64(_std(COSTS))
                cf = 1 / (1 + np.float64(TEMP) * np.float64(math.log(1 + OPT["COOL_RATE"])) / (3 * stdev))
                TEMP = float(TEMP * min(OPT["MIN_COOLING_FACTOR"], cf))
        temp_loop += 1
    info = {"nITERATIONS": nIter, "nFUN_EVALS": state["nfev"], "MESSAGE": message}
    return state["pbest"].copy(), float(state["ybest"]), exitflag, info
