# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# The fields follow the driver written by Dynare 7.2's preprocessor (Shocks.cc, NumericalInitialization.cc; Copyright (C) Dynare Team,
# GPL-3.0-or-later).
"""``M_.det_shocks``, ``M_.learnt_shocks`` and ``M_.learnt_endval``: the deterministic shocks as Dynare's ``M_`` holds them.  Each block
adds its elements where it stands in the file, MATLAB lines can change them, and the perfect foresight commands read them (and
``M_.endo_histval`` / ``M_.exo_histval``) when they run."""
from __future__ import annotations

import numpy as np

from . import dates as _dates
from . import matlab as _ml
from .matlab import MatlabError, Struct, farr, _F

_FIELDS = {"det_shocks": ("exo_det", "exo_id", "type", "periods", "value"),
           "learnt_shocks": ("learnt_in", "exo_id", "periods", "type", "value"),
           "learnt_endval": ("learnt_in", "exo_id", "type", "value")}


def _R():
    from . import results
    return results


def _time(v):
    """A period of the JSON as a MATLAB value: a number or a ``dates`` object."""
    if _dates.is_date_value(v):
        d = _dates.Date.parse(v[0] if isinstance(v, (list, tuple)) else v)
        return _ml.DatesV(d.freq, [d.time])
    return _F(float(int(v)))


def _range(a, b):
    a, b = _time(a), _time(b)
    if isinstance(a, _ml.DatesV):
        return _ml.DatesV(a.freq, np.arange(a.time[0], b.time[0] + 1))
    return _R().row(np.arange(float(a), float(b) + 1))


def _times(v):
    """The periods of an element: a list of ints, or of dates."""
    if isinstance(v, _ml.DatesV):
        return v._dates()
    return [int(x) for x in np.asarray(farr(v), float).ravel(order="F")]


def _value(v):
    return _F(float(v)) if np.ndim(v) == 0 else _R().row(v)


class DetShocksMixin:
    def _det_elements(self, st):
        """``(field of M_, elements)`` that the driver adds for a statement, with the values evaluated at the statement."""
        m = self.model
        kind = st["statementName"]
        stored = m._stmt_values.get(id(st), {})
        if kind == "endval":
            lin = _time(st["learnt_in"])
            return "learnt_endval", [Struct(learnt_in=lin, exo_id=_F(m._ix[d["name"]] + 1.0), type=d.get("type", "level"), value=_value(v))
                                     for d, v in zip(st.get("vals", []), stored["learnt"])]
        if "learnt_in" in st:
            lin = _time(st["learnt_in"])
            vals = iter(stored["learnt"])
            return "learnt_shocks", [Struct(learnt_in=lin, exo_id=_F(m._ix[d["var"]] + 1.0), periods=_range(v["period1"], v["period2"]),
                                            type=v.get("type", "level"), value=_value(next(vals)))
                                     for d in st.get("learnt_shocks", []) for v in d["values"]]
        typ = "level" if kind == "shocks" else ("multiply_initial_steady_state" if st.get("relative_to_initval")
                                                else "multiply_steady_state")
        out = []
        for d in st.get("deterministic_shocks", []):
            det = d["var"] in m._ixd
            j = (m._ixd if det else m._ix)[d["var"]]
            out += [Struct(exo_det=np.bool_(det), exo_id=_F(j + 1.0), type=typ, periods=_range(v["period1"], v["period2"]), value=_value(x))
                    for v, x in zip(d["values"], stored[d["var"]])]
        return "det_shocks", out

    def _det_shocks_state(self, st):
        """The part of ShocksStatement, MShocksStatement, ShocksLearntInStatement and EndValLearntInStatement::writeOutput that writes
        M_.det_shocks, M_.learnt_shocks or M_.learnt_endval."""
        name, elems = self._det_elements(st)
        old = self.M_[name]
        if st.get("overwrite"):
            if name == "det_shocks":
                old = _ml.struct_array((0, 0), [], [])
            else:                                          # only the shocks learnt in the same period
                lin = _times(_time(st["learnt_in"]))
                parts = _ml.sa_parts(old)
                keep = [e for e in (parts[1] if parts else []) if _times(e["learnt_in"]) != lin]
                old = _ml.struct_array((len(keep), 1), keep, _FIELDS[name]) if keep else np.zeros((0, 0))
        if elems:
            parts = _ml.sa_parts(old)
            old = _ml.sa_cat([old if parts and parts[1] else np.zeros((0, 0)),
                              _ml.struct_array((len(elems), 1), elems, _FIELDS[name])], 0)
        self.set_M(name, old)
        if name == "det_shocks":
            self._det_seen = self.M_[name]

    def _pull_det_shocks(self):
        """model.det_shocks (what the forecasts and evaluate_planner_objective read) after MATLAB code changed M_.det_shocks."""
        cur = self.M_["det_shocks"]
        if cur is getattr(self, "_det_seen", None):
            return
        first = not hasattr(self, "_det_seen")
        self._det_seen = cur
        parts = _ml.sa_parts(cur)
        if first and not (parts and parts[1]):
            return
        m = self.model
        m.det_shocks, m.det_shocks_exo_det = [], []
        for e in parts[1] if parts else ():
            if str(e["type"]) != "level":
                continue
            for j, p1, p2, v, _t in self._det_runs(e):
                (m.det_shocks_exo_det if _ml.truth(e["exo_det"]) else m.det_shocks).append((j, p1, p2, v))

    @staticmethod
    def _det_runs(e):
        """An element as ``(exo index from 0, first period, last period, value, type)`` for each run of consecutive periods."""
        per = _times(e["periods"])
        val = np.asarray(farr(e["value"]), float).ravel(order="F")
        if val.size not in (1, len(per)):
            raise MatlabError(f"=: nonconformant arguments (op1 is {len(per)}x1, op2 is 1x{val.size})")
        j = int(np.asarray(farr(e["exo_id"]), float).ravel()[0]) - 1
        typ = str(e.get("type", "level"))
        out, k = [], 0
        for i in range(1, len(per) + 1):
            if i == len(per) or per[i] != per[i - 1] + 1:
                out.append((j, per[k], per[i - 1], float(val[0]) if val.size == 1 else val[k:i], typ))
                k = i
        return out

    def _det_live(self):
        """What M_ holds for perfect_foresight._replay: the shocks, and the initial values of histval / histval_file."""
        M = self.M_
        out = {}

        def elems(name):
            parts = _ml.sa_parts(M[name])
            return parts[1] if parts else []

        def when(v):
            return _times(v)[0]
        nx = self.model.n_exo
        det = []
        for e in elems("det_shocks"):
            if _ml.truth(e["exo_det"]):
                raise NotImplementedError("perfect foresight with varexo_det variables is not supported; declare them with varexo")
            det += self._det_runs(e)
        out["det_shocks"] = det
        out["learnt_shocks"] = [dict(learnt_in=when(e["learnt_in"]), exo=j, p1=p1, p2=p2, type=typ, value=v)
                                for e in elems("learnt_shocks") for j, p1, p2, v, typ in self._det_runs(e)]
        out["learnt_endval"] = [dict(learnt_in=when(e["learnt_in"]), exo=int(np.ravel(farr(e["exo_id"]))[0]) - 1, type=str(e["type"]),
                                     value=float(np.ravel(farr(e["value"]))[0])) for e in elems("learnt_endval")]
        if any(not 0 <= j < nx for j in [d[0] for d in det] + [d["exo"] for d in out["learnt_shocks"] + out["learnt_endval"]]):
            raise MatlabError(f"index (_,{nx + 1}): out of bound {nx}: exo_id of a shock")
        for name in ("endo_histval", "exo_histval"):
            h = np.asarray(farr(M[name]), float)
            out[name] = None if h.size == 0 or not self.model.info["maximum_lag"] else np.atleast_2d(h)[:, -1].copy()
        return out
