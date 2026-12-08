# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``steady(homotopy_mode = 1, 2 or 3)``: the continuation of ``matlab/steady.m`` (``homotopy1``, ``homotopy2``, ``homotopy3``).

Dynare does not jump to the final calibration: it walks from the initial values of the ``homotopy_setup`` block to the final ones in
``homotopy_steps`` steps (mode 1: all variables together; mode 2: one variable after the other; mode 3: increments that double after
a success and halve after a failure) and solves the static model at every step from the steady state of the step before.  The solver
stops at its own tolerance, so the steady state at the end depends on the path, which is why the path is reproduced here.

The loop is written against a few callbacks (:class:`Ops`) so that it does not depend on how the calibration is stored.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

_EPS = float(np.finfo(float).eps)


def _teq(u, v, ct=3.0 * _EPS):
    tu, tv = abs(u), abs(v)
    return abs(u - v) < (tu if tu > tv else tv) * ct


def _tfloor(x, ct):
    """Hagerty's FL5, as ``xtfloor`` of liboctave's Range.cc."""
    q = 1.0
    rmax = q / (2 - ct)
    t1 = 1 + math.floor(x)
    t1 = (ct / q) * (-t1 if t1 < 0 else t1)
    t1 = rmax if rmax < t1 else t1
    t1 = ct if ct > t1 else t1
    t1 = math.floor(x + t1)
    return t1 if (x <= 0 or (t1 - x) < rmax) else t1 - 1


def octave_range(base, inc, limit):
    """The elements of Octave's ``base:inc:limit`` (liboctave ``range<double>``: the number of elements by ``xnumel_internal``,
    the last element clipped to the limit)."""
    base, inc, limit = float(base), float(inc), float(limit)
    if not (math.isfinite(base) and math.isfinite(inc)) or math.isnan(limit):
        return np.zeros(0)
    if inc == 0 or (limit > base and inc < 0) or (limit < base and inc > 0):
        return np.zeros(0)
    tmp = _tfloor((limit - base + inc) / inc, 3.0 * _EPS)
    n = int(tmp) if tmp > 0 else 0
    if not _teq(base + (n - 1) * inc, limit):
        if _teq(base + (n - 2) * inc, limit):
            n -= 1
        elif _teq(base + n * inc, limit):
            n += 1
    if n <= 0:
        return np.zeros(0)
    out = base + np.arange(n) * inc
    out[0] = base
    if n > 1:
        final = base + (n - 1) * inc
        if (inc > 0 and final >= limit) or (inc < 0 and final <= limit):
            final = limit
        if float(base).is_integer() and float(inc).is_integer():
            final = float(round(final))
        out[-1] = final
    return out


@dataclass
class Ops:
    """Callbacks of the calibration: ``get(kind, name)``/``set(kind, name, value)`` for ``kind`` 'p' (parameter) or 'x'
    (exogenous steady-state value), ``evaluate()`` runs ``evaluate_steady_state`` from the stored steady state and returns True on
    success, ``save()``/``restore(snapshot)`` the calibration and steady state (``last_successful_*``), ``log(text)``."""
    get: Callable
    set: Callable
    evaluate: Callable
    save: Callable
    restore: Callable
    log: Callable = lambda text: None


def _old_values(values, ops):
    return np.array([v["old"] if not math.isnan(v["old"]) else ops.get(v["kind"], v["name"]) for v in values], float)


def homotopy1(values, steps, ops):
    old = _old_values(values, ops)
    points = np.zeros((len(values), steps + 1))
    for i, v in enumerate(values):
        if old[i] != v["new"]:
            r = octave_range(old[i], (v["new"] - old[i]) / steps, v["new"])
            if r.size != steps + 1:
                raise ValueError("=: nonconformant arguments (A(I,:) = X: X must have the same size as I)")
            points[i, :] = r
        else:
            points[i, :] = v["new"]
    last = None
    for i in range(steps + 1):
        ops.log(f"HOMOTOPY mode 1: computing step {i}/{steps}...")
        for k, v in enumerate(values):
            ops.set(v["kind"], v["name"], points[k, i])
        if not ops.evaluate():
            if i == 0:
                return 2
            ops.restore(last)
            return 1
        last = ops.save()
    return 0


def homotopy2(values, steps, ops):
    old = np.array(_old_values(values, ops))
    for i, v in enumerate(values):
        if not math.isnan(v["old"]):
            ops.set(v["kind"], v["name"], v["old"])
    if np.any(old == np.array([v["new"] for v in values])):
        raise ValueError("HOMOTOPY mode 2: initial and final values should be different")
    last = None
    for i, v in enumerate(values):
        for x in octave_range(old[i], (v["new"] - old[i]) / steps, v["new"]):
            ops.set(v["kind"], v["name"], x)
            ops.log(f"HOMOTOPY mode 2: lauching solver with {v['name']} = {x:g} ...")
            if not ops.evaluate():
                if i == 0 and x == old[0]:
                    return 2
                ops.restore(last)
                return 1
            last = ops.save()
    return 0


def homotopy3(values, steps, ops):
    tol = 1e-8
    nv = len(values)
    old = _old_values(values, ops)
    target = np.array([v["new"] for v in values], float)
    iplus = np.nonzero(target > old)[0]
    iminus = np.nonzero(target < old)[0]
    cur = old.copy()
    inc = (target - old) / 2
    kplus = np.zeros(0, int)
    kminus = np.zeros(0, int)
    last_values = None
    last = None
    it = 1
    while it <= steps:
        for k, v in enumerate(values):
            ops.set(v["kind"], v["name"], cur[k])
        if ops.evaluate():
            if kplus.size + kminus.size == nv:
                return 0
            last_values = cur.copy()
            last = ops.save()
            inc = 2 * inc
        elif it == 1:
            return 2
        else:
            inc = inc / 2
        cur = last_values + inc
        kplus = np.nonzero(cur[iplus] >= target[iplus])[0]
        cur[iplus[kplus]] = target[iplus[kplus]]
        kminus = np.nonzero(cur[iminus] <= target[iminus])[0]
        cur[iminus[kminus]] = target[iminus[kminus]]
        if np.max(np.abs(inc)) < tol:
            ops.restore(last)
            return 1
        it += 1
    return 3        # maximum iterations reached (steady.m prints a message; errorcode is left unset)


MODES = {1: homotopy1, 2: homotopy2, 3: homotopy3}
