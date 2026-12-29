# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""plot_contributions.m: the difference between the right-hand side of an equation on two sets of paths, split between the
variables (each one in turn set to the first set of paths, the others at the second), and its stacked bar figure."""
from __future__ import annotations

import json as _json
import re
import warnings

import numpy as np

from ..dseries import DSeries
from ..matlab import MatlabError, Scope, farr, parse
from ..dynare_bugs import dynare_bug
from .context import Context
from .equation import _Data, _Expression, _Series
from .parse import DynareWarning, get_equations_by_tags

_SPLIT = re.compile(r"log\(|diff\(|adl\(|exp\(|[-+*/^()]")

#: the plotting lines of plot_contributions.m, run by the interpreter (the figure layer of pydyn draws them;
#: set(gca,'ColorOrderIndex',1), which that layer does not have, is written as the colours it gives)
_FIGURE = """
figure('Name', lhs);
hold on
cc = contribution(:,2:end);
ccneg = cc(:,1:length(vnames)); ccneg(ccneg>=0) = 0;
ccpos = cc(:,1:length(vnames)); ccpos(ccpos<0) = 0;
H = bar(1:nobs_, ccneg, 'stacked');
B = bar(1:nobs_, ccpos, 'stacked');
co_ = get(gca, 'colororder');
for i_=1:numel(B)
    set(B(i_), 'facecolor', co_(mod(i_-1, size(co_, 1))+1, :));
end
line_ = plot(1:nobs_, contribution(:,1), '-r', 'linewidth', 2);
hold off
lhs = strrep(lhs, '_', '\\_');
title(sprintf('Decomposition of %s', lhs))
vnames = strrep(vnames,'_','\\_');
legend([H; line_], [vnames, lhs], 'location', 'northwest');
"""


def plot_contributions(ws, equationname, ds1, ds0):
    """Decompose rhs(ds1) - rhs(ds0) of the equation ``equationname`` (ds1: actual paths, ds0: baseline paths) and draw
    the figure.  Returns (contribution, names): an nobs x (len(names)+1) array whose first column is the total difference
    and whose other columns are the contributions of ``names``.  (Dynare's function returns nothing; inside it the array has a
    column per variable of ``ds1``, those past the equation's variables being zero and not plotted.)"""
    model = ws.model
    jsonfile = model.json_dir / "modfile-original.json"
    if not jsonfile.is_file():
        raise MatlabError(f"Could not find {jsonfile}! Please use the json option (See the Dynare invocation section in "
                          "the reference manual).")
    if not isinstance(equationname, str):
        raise MatlabError("First argument must be a string.")
    ws.pull()
    equations = _json.loads(jsonfile.read_text(encoding="utf-8"))["model"]
    equations = [equations] if isinstance(equations, dict) else list(equations)
    if not any((e.get("tags") or {}).get("name") == equationname for e in equations):
        raise MatlabError(f"There is no equation named as {equationname}!")
    if not isinstance(ds1, DSeries):
        raise MatlabError("plot_contributions:: Second input argument must be a dseries object!")
    if not isinstance(ds0, DSeries):
        raise MatlabError("plot_contributions:: Third input argument must be a dseries object!")
    entry = get_equations_by_tags(equations, "name", equationname)[0]
    lhs, rhs = entry["lhs"], entry["rhs"]
    words = {w for w in _SPLIT.split(rhs) if w and not all(c.isdigit() or not (c.isalnum() or c.isspace()) for c in w)}
    pnames = sorted(words & set(model.param_names))
    vnames = sorted(words - set(model.param_names))
    if vnames and re.search("|".join(rf"({re.escape(v)}\(\d+\))" for v in vnames), rhs):
        dynare = ""
        if dynare_bug("contributions-lead-message", Context(ws).replicate_bugs, model):
            dynare = " (Dynare stops here with ''lineno' undefined')"
        raise MatlabError(f"plot_contributions: you cannot have leads in equation {lhs} = {rhs}{dynare}")
    values = np.asarray(farr(ws.M_["params"]), float).ravel()
    params = {p: float(values[list(model.param_names).index(p)]) for p in pnames}
    found = {"b": [], "e": []}
    for v in vnames:
        if v in ds1.names and v in ds0.names:
            spans = [m.span() for m in re.finditer(rf"(?<!\w){re.escape(v)}(?!\w)", rhs)]
            found = {"b": [a + 1 for a, _ in spans], "e": [b for _, b in spans]}      # Dynare's [b, e] = regexp(...)
            rhs = re.sub(rf"\b{re.escape(v)}\b", f"ds.{v}", rhs)
        elif v in ds1.names:
            raise MatlabError(f"Variable {v} is not available in the second dseries (baseline paths)!")
        else:
            raise MatlabError(f"Variable {v} is not available in the first dseries (actual paths)!")
    if ds1.nobs != ds0.nobs or ds1.init != ds0.init:
        raise MatlabError("plot_contributions: the two dseries must cover the same periods (Dynare stops on nonconformant "
                          "arguments)")

    def columns(ds):
        return {n: np.asarray(ds.data[:, i], float) for i, n in enumerate(ds.names)}

    # Dynare gives its parameters the names of its own workspace, and then uses b, e, i and j itself: a parameter of one
    # of these names has, when the right-hand side is evaluated, the character positions of the last variable (b, e) or a
    # loop counter (i, j)
    clobbered = sorted({"b", "e", "i", "j"} & set(pnames))
    if clobbered and not dynare_bug("contributions-parameter-names", Context(ws).replicate_bugs, model):
        clobbered = []
    if clobbered:
        warnings.warn(f"plot_contributions: as Dynare, the parameter(s) {', '.join(clobbered)} of equation "
                      f"{equationname} are overwritten by variables of plot_contributions.m, so the contributions are wrong; "
                      "rename them (docs/SEMI_STRUCTURAL.md)", DynareWarning, stacklevel=2)

    def value(columns_, i):
        data = _Data(columns_)
        data.params = dict(params)
        for n in clobbered:
            v = {"i": [i], "j": [1], **found}[n]
            if len(v) != 1:
                raise MatlabError(f"plot_contributions: nonconformant arguments (Dynare's parameter {n} holds {len(v)} "
                                  "character positions)")
            data.params[n] = float(v[0])
        out = _Expression(rhs, data).value()
        if not isinstance(out, _Series):
            raise MatlabError("the right-hand side of the equation is not a time series")
        return out.data

    first, base = columns(ds1), columns(ds0)
    contribution = np.zeros((ds1.nobs, ds1.vobs + 1))
    rhs0 = value(base, len(vnames))
    contribution[:, 0] = value(first, len(vnames)) - rhs0
    for i, v in enumerate(vnames):
        contribution[:, i + 1] = value({**base, v: first[v]}, i + 1) - rhs0
    _figure(ws, lhs, vnames, contribution, ds1.nobs)
    return contribution[:, :len(vnames) + 1], vnames


#: the bars of each variable in the colour chosen for it
_RECOLOUR = """
for i_=1:numel(B)
    set(H(i_), 'facecolor', colours_(i_,:));
    set(B(i_), 'facecolor', colours_(i_,:));
end
"""


def _figure(ws, lhs, vnames, contribution, nobs):
    from ..matlab import Cell
    body, funcs = parse(_FIGURE)
    scope = Scope({"lhs": lhs, "vnames": Cell(list(vnames), (1, len(vnames))), "contribution": contribution.copy(),
                   "nobs_": np.float64(nobs)}, funcs)
    ws.I.run_parsed(body, scope, 0)
    _colour(ws, list(vnames), scope)


def _colour(ws, vnames, scope):
    """Dynare's figure takes the seven colours of the axes and starts again.  With more variables the colours go on
    (pydyn.palettes); a list chosen for the run applies, and one that is too short is hatched."""
    from .. import palettes
    from ..mlgfx import COLOR_ORDER, _gs, _record_of
    scheme = ws._palette_scheme() if hasattr(ws, "_palette_scheme") else palettes.scheme(ws.model)
    if not vnames or (not scheme.changed and len(vnames) <= len(COLOR_ORDER)):
        return
    got = scheme.assign(vnames, hatch_from=0,
                        base=lambda n: palettes.series_colours(n, [palettes.to_rgb(c) for c in COLOR_ORDER]))
    scope.vars["colours_"] = np.array([got[v][0] for v in vnames], float)
    body, _ = parse(_RECOLOUR)
    ws.I.run_parsed(body, scope, 0)
    g = _gs(ws.I)
    for name in ("H", "B"):
        for handle, v in zip(np.asarray(scope.vars[name], float).ravel(), vnames):
            if got[v][1]:
                _record_of(g, handle)["hatch"] = got[v][1]


# ----------------------------------------------------------------------------- MATLAB lines
def matlab_plot_contributions(ws, args, nargout):
    if len(args) != 3:
        raise MatlabError("plot_contributions:: Exactly three arguments are required!")
    name, *series = args
    for k, a in enumerate(series):
        if isinstance(a, str):                          # the name of a variable of the workspace
            sc = ws.I.scope_stack[-1]
            if a not in sc.vars:
                raise MatlabError(f"plot_contributions:: {a} is unknown!")
            if not isinstance(sc.vars[a], DSeries):
                raise MatlabError(f"plot_contributions:: {a} is not a dseries object!")
            series[k] = sc.vars[a]
    plot_contributions(ws, name, *series)
    return []
