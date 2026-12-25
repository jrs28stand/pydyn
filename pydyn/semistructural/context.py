# This file is part of pydyn.
#
# It follows matlab/ols/write_param_init_inc_file.m and matlab/dyn_table.m of Dynare 7.2 (Copyright (C) 2017-2025 Dynare
# Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""What the estimators see of a run (``M_``, ``oo_``, ``options_``, the files of the model) and the places where Dynare
looks wrong."""
from __future__ import annotations

import numpy as np

from .. import dseries as _ds
from ..matlab import Cell, MatlabError, Struct, farr, _F

#: Places where Dynare 7.2 looks wrong and no ruling has been given yet: pydyn does as Dynare in both modes.  A key taken out
#: of this set gives the default mode the corrected behaviour; with ``replicate_dynare_bugs`` Dynare's behaviour stays.  See
#: docs/SEMI_STRUCTURAL.md, "Dynare bugs awaiting a ruling".
AS_DYNARE = {
    "surgibbs_wishart_scale",       # surgibbs: the scale of the inverse Wishart draw is the residual cross-product divided by nobs
    "term_sign_dropped",            # parser: "- diff(z)", "- log(z)", "- z/2" on the right-hand side are subtracted with the sign "+"
    "sur_stderr_ols",               # sur: standard errors from the unweighted regressors and one pooled s2, not the GLS variance
    "sur_dw_first_equation",        # sur: Durbin-Watson from the first equation's residuals over all equations' sum of squares
    "surgibbs_eqtags_ignored",      # surgibbs: eqtags is dropped when model_name is given too
    "surgibbs_sigma_not_set",       # surgibbs: M_.Sigma_e is computed and never stored
    "surgibbs_five_arguments",      # surgibbs: with five arguments "thin" is undefined
    "update_params_ignored",        # dyn_ols: update_params = false still updates M_.params
    "pooled_ols_without_common",    # pooled_ols without param_common: the call of dyn_ols stops with an argument error
    "nested_param_names_unchecked", # common_parsing: with one list per equation a missing parameter goes unnoticed
    "contribution_params_clobbered",  # plot_contributions: parameters named b, e, i, j are overwritten by its own variables
    "gibbs_density_unsorted",       # olsgibbs / surgibbs: the bandwidth's repeated-draw correction is applied to unsorted draws
    "evaluate_lags_in_range",       # equation.evaluate: lags and leads are cut at the ends of the requested range
    "residual_removal_text",        # cherrypick / evaluate: an estimation-only residual is removed as plain text
    "contributions_lead_message",   # plot_contributions: with a lead, the error message itself fails ('lineno' undefined)
    "aggregate_tags_dropped",       # aggregate: a tag line whose name has a ':' (or none) is replaced, losing its other tags
}


def table(title, preamble, afterward, row_names, col_names, precision, data):
    """A table in the layout of Dynare's dyn_table.m."""
    data = np.asarray(data, float)
    cells = [[f"{v:.{precision}f}" for v in row] for row in data]
    w = max([len(c) for c in col_names] + [len(c) for r in cells for c in r])
    lw = max(len(n) for n in row_names) if row_names else 0
    out = ["", title, *preamble, "", "    " + " " * lw + "".join(f"    {c:^{w}}" for c in col_names),
           "    " + " " * lw + "".join("    " + "_" * w for _ in col_names), ""]
    for n, r in zip(row_names, cells):
        out.append("    " + f"{n:<{lw}}" + "".join(f"    {c:^{w}}" for c in r))
    out += [""] + list(afterward) + [""]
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

    def bug(self, key):
        """Whether Dynare's behaviour is to be reproduced at this place."""
        return key in AS_DYNARE or bool(getattr(self.model, "_replicate_dynare_bugs", False))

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
