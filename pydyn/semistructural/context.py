# This file is part of pydyn.
#
# It follows matlab/ols/write_param_init_inc_file.m and matlab/dyn_table.m of Dynare 7.2 (Copyright (C) 2017-2025 Dynare
# Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""What the estimators see of a run (``M_``, ``oo_``, ``options_``, the files of the model)."""
from __future__ import annotations

import numpy as np

from .. import dseries as _ds
from ..matlab import Cell, MatlabError, Struct, farr, _F

def table(title, preamble, afterward, row_names, col_names, indent, data):
    """``dyn_table.m``; a preamble string that ends in a newline leaves a blank line, as Dynare's ``sprintf`` strings do."""
    data = np.asarray(data, float)
    wide = max((len(n) for n in row_names), default=0)
    head = rule = " " * (2 * indent + wide)
    widths = []
    for i, c in enumerate(col_names):
        w = max(16, len(c))
        pad = 16 - len(c) if len(c) < 16 else 0
        head += " " * (pad // 2) + c + " " * (pad - pad // 2)
        rule += "_" * w
        widths.append(w)
        if i + 1 < len(col_names):
            head += " " * indent
            rule += " " * indent
    lead = " " * indent
    top = title if len(title) >= len(head) else " " * ((len(head) + indent - len(title)) // 2) + title
    cell = lambda v, w: (("%*.5g" % (w, v)) if np.isfinite(v)                                                   # noqa: E731
                        else ("NaN" if np.isnan(v) else "Inf" if v > 0 else "-Inf").rjust(w))
    out = ["", "", top, "", *[lead + p for p in preamble], head, rule, ""]
    out += ["    " + n.ljust(wide) + "".join(lead + cell(v, w) for v, w in zip(row, widths)) for n, row in zip(row_names, data)]
    out += ["", *[lead + a for a in afterward], "_" * len(rule), ""]
    print("\n".join(out))


def to_matlab(v):
    """A Python value as the interpreter holds it."""
    if isinstance(v, (_ds.DSeries, Struct, Cell, str)):
        return v
    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
        return Cell(list(v), (len(v), 1))
    a = np.asarray(v)
    if a.dtype == bool:
        return np.bool_(a) if a.ndim == 0 else a
    a = a.astype(float)
    if a.size == 1:
        return _F(a.reshape(-1)[0])
    return a.reshape(-1, 1) if a.ndim == 1 else np.array(a)


class Context:
    """The estimators' view of a :class:`pydyn.results.Results` workspace."""

    def __init__(self, ws):
        self.ws = ws
        self.model = ws.model
        self.param_names = list(ws.model.param_names)
        self.exo_names = list(ws.model.exo_names)
        self.json_dir = ws.model.json_dir
        self.replicate_bugs = bool(getattr(ws.model, "_replicate_dynare_bugs", False))   # pass it to dynare_bug()

    @property
    def params(self):
        return np.asarray(farr(self.ws.M_["params"]), float).ravel().copy()

    def set_params(self, positions, values):
        p = self.params
        p[list(positions)] = values
        self.ws.set_M("params", p.reshape(-1, 1))

    def param_index(self, name):
        """0-based position of a parameter."""
        if name not in self.param_names:
            raise MatlabError(f"{name} is not a parameter of the model")
        return self.param_names.index(name)

    def sigma_e(self):
        n = len(self.exo_names)
        return np.array(farr(self.ws.M_["Sigma_e"]), float).reshape(n, n)

    def set_sigma_e(self, idx, block):
        S = self.sigma_e()
        S[np.ix_(idx, idx)] = block
        self.ws.set_M("Sigma_e", S if S.size != 1 else _F(S[0, 0]))

    def residual_positions(self, residnames):
        out = []
        for r in residnames:
            if r not in self.exo_names:
                raise MatlabError("=: nonconformant arguments (op1 is 1x1, op2 is 1x0)")   # find() of an equation without residual
            out.append(self.exo_names.index(r))
        return out

    def opt_flag(self, name):
        return self.ws.opt_flag(name)

    def set_oo(self, path, value):
        self.ws.set_oo(path, to_matlab(value))

    def oo_count(self, name):
        s = self.ws.oo_.get(name)
        return len(s.keys()) if isinstance(s, Struct) else 0

    def write_inc(self, subfolder, root, positions, values):
        """write_param_init_inc_file.m: <fname>/model/<subfolder>/<root>-declare.inc and -initialize.inc."""
        values = np.asarray(values, float).ravel()
        positions = list(positions)
        if len(positions) != len(values):
            raise MatlabError("the two arguments must be vectors of the same length")
        folder = self.json_dir.parent / subfolder
        folder.mkdir(parents=True, exist_ok=True)
        names = [self.param_names[i] for i in positions]
        (folder / f"{root}-declare.inc").write_text("parameters" + "".join(" " + n for n in names) + ";\n")
        (folder / f"{root}-initialize.inc").write_text("".join(f"{n} = {_percent_f(v)};\n" for n, v in zip(names, values)))


def _percent_f(v):
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return f"{v:f}"
