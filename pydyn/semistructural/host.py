# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The semi-structural functions as MATLAB lines of a .mod file call them: the arguments of the interpreter become Python
values, then the functions of the package run on the workspace."""
from __future__ import annotations

import numpy as np

from .. import dseries as _ds
from ..dates import Date
from ..matlab import Cell, MatlabError, Struct, Unsupported, farr
from . import contributions, equation, gibbs, ols
from . import cherry as cp
from .context import to_matlab


def _empty(a):
    return isinstance(a, np.ndarray) and a.size == 0


def cellstr(a, what):
    """A cell of character arrays (or []) as a list."""
    if _empty(a) or (isinstance(a, Cell) and not a.items):
        return None
    if isinstance(a, Cell) and all(isinstance(x, str) for x in a.items):
        return list(a.items)
    raise MatlabError(what)


def string(a, what):
    if isinstance(a, str):
        return a
    raise MatlabError(what)


def name_or_none(a, what):
    if _empty(a) or (isinstance(a, str) and not a):
        return None
    return string(a, what)


def series(a, what):
    if not isinstance(a, _ds.DSeries):
        raise MatlabError(what)
    return a


def number(a):
    if _empty(a):
        return None
    if isinstance(a, str) or isinstance(a, (Cell, Struct)):
        raise MatlabError("the argument must be a number")
    v = np.asarray(farr(a))
    if v.dtype == bool and v.size == 1:
        return bool(v.reshape(-1)[0])
    v = v.astype(float)
    return float(v.reshape(-1)[0]) if v.size == 1 else v


def matrix(a):
    if isinstance(a, (str, Cell, Struct, _ds.DSeries)):
        raise MatlabError("the argument must be a numeric array")
    return np.array(farr(a), float)


def dates(a):
    if _empty(a):
        return None
    d = _ds.dates_of(a)
    if d is None:
        raise MatlabError("the range of dates must be a dates object")
    return d


def fitted(a, what):
    """The Nx2 or Nx3 cell array of fitted names."""
    if _empty(a) or (isinstance(a, Cell) and not a.items):
        return None
    if not isinstance(a, Cell) or len(a.shape) != 2 or a.shape[1] not in (2, 3):
        raise MatlabError(what)
    n, k = a.shape
    rows = [[a.items[i + j * n] for j in range(k)] for i in range(n)]
    for r in rows:
        if not isinstance(r[0], str) or not isinstance(r[1], str):
            raise MatlabError(what)
        if k == 3 and _empty(r[2]):
            r[2] = None
        elif k == 3 and not isinstance(r[2], str):
            raise Unsupported("the transformation of a fitted value given as a function handle", "function")
    return rows


def nested(a):
    """param_names: a cellstr, or one cellstr per equation."""
    if _empty(a) or (isinstance(a, Cell) and not a.items):
        return None
    if not isinstance(a, Cell):
        raise MatlabError("param_names must be a cell array")
    if all(isinstance(x, str) for x in a.items):
        return list(a.items)
    return [cellstr(x, "every entry of param_names must be a cellstr") or [] for x in a.items]


def _count(args, lo, hi, message):
    if not lo <= len(args) <= hi:
        raise MatlabError(message)
    return list(args) + [None] * (hi - len(args))


def _opt(v, f, *extra):
    return None if v is None else f(v, *extra)


def _out(v, nargout):
    return [v] if v is not None else []


def fn_dyn_ols(ws, args, nargout):
    a = _count(args, 1, 7, "dyn_ols() takes between 1 and 7 arguments")
    ds = series(a[0], "dyn_ols: the first argument must be a dseries")
    fit = _opt(a[1], fitted, "dyn_ols: the second argument must be an Nx2 or Nx3 cell array")
    tags = _opt(a[2], cellstr, "eqtags not passed correctly") if not isinstance(a[2], str) else a[2]
    mn = a[3]
    if mn is not None and not (isinstance(mn, str) and not mn):
        bad = "The length of the 4th argument must be a cellstr with length equal to the number of equations estimated"
        mn = cellstr(mn, bad)
    else:
        mn = None
    pn = _opt(a[4], nested)
    if pn and isinstance(pn[0], str):
        raise MatlabError("every entry of param_names must be a cellstr")
    upd = None if a[6] is None else bool(number(a[6]))
    out = ols.dyn_ols(ws, ds, fit, tags, mn, pn, _opt(a[5], dates), upd, nargs=len(args))
    return [out]


def fn_sur(ws, args, nargout):
    a = _count(args, 1, 6, "function takes between 1 and 6 arguments")
    ds = series(a[0], "The first argument must be a dseries")
    pn = _opt(a[1], cellstr, "the 2nd argument must be a cellstr")
    tags = a[2] if isinstance(a[2], str) else _opt(a[2], cellstr, "eqtags not passed correctly")
    mn = _opt(a[3], string, "the fourth argument, if passed, must be a string")
    ni = a[4]
    if ni is not None:
        if not isinstance(ni, (bool, np.bool_)) and not (isinstance(ni, np.ndarray) and ni.dtype == bool and ni.size == 1):
            raise MatlabError("the fifth argument, if passed, must be a boolean")
        ni = bool(number(ni))
    return [ols.sur(ws, ds, pn, tags, mn, ni, _opt(a[5], dates), nargs=len(args))]


def _pooled_common(a, pos):
    pc = cellstr(a[1], "The second argument must be a cellstr") if a[1] is not None else None
    pr = cellstr(a[2], "The third argument must be a cellstr") if a[2] is not None else None
    ds = series(a[0], "The first argument must be a dseries")
    return ds, pc, pr


def fn_pooled_ols(ws, args, nargout):
    a = _count(args, 1, 8, "Incorrect number of arguments")
    ds, pc, pr = _pooled_common(a, 1)
    od = a[3]
    if od is not None:
        if not isinstance(od, (bool, np.bool_)) and not (isinstance(od, np.ndarray) and od.dtype == bool and od.size == 1):
            raise MatlabError("The fourth argument must be a bool")
        od = bool(number(od))
    tags = a[4] if isinstance(a[4], str) else _opt(a[4], cellstr, "eqtags not passed correctly")
    ols.pooled_ols(ws, ds, pc, pr, od, tags, _opt(a[5], name_or_none, "The 7th argument must be a valid string"),
                   _opt(a[6], cellstr, "The 7th argument, if provided, must be a cellstr"), _opt(a[7], dates))
    return []


def fn_pooled_fgls(ws, args, nargout):
    a = _count(args, 1, 7, "Incorrect number of arguments")
    ds, pc, pr = _pooled_common(a, 1)
    tags = a[3] if isinstance(a[3], str) else _opt(a[3], cellstr, "eqtags not passed correctly")
    ols.pooled_fgls(ws, ds, pc, pr, tags, _opt(a[4], name_or_none, "The 7th argument must be a valid string"),
                    _opt(a[5], cellstr, "The 7th argument, if provided, must be a cellstr"), _opt(a[6], dates))
    return []


def fn_olsgibbs(ws, args, nargout):
    a = _count(args, 7, 13, "Incorrect number of arguments")
    ds = series(a[0], "The 1st argument must be a dseries")
    eqtag = string(a[1], "The 2nd argument must be a string")
    fit = _opt(a[9], fitted, "The 10th argument must be an Nx2 or Nx3 cell array")
    out = gibbs.olsgibbs(ws, ds, eqtag, matrix(a[2]), matrix(a[3]), number(a[4]), number(a[5]), number(a[6]),
                         _opt(a[7], number), _opt(a[8], number), fit,
                         _opt(a[10], string, "The 11th argument must be a valid string"),
                         _opt(a[11], cellstr, "The 12th argument, if provided, must be a cellstr"), _opt(a[12], dates))
    return [out]


def fn_surgibbs(ws, args, nargout):
    a = _count(args, 5, 9, "Incorrect number of arguments passed to surgibbs")
    ds = series(a[0], "The 1st argument must be a dseries")
    pn = cellstr(a[1], "The 2nd argument must be a cellstr")
    tags = a[7] if isinstance(a[7], str) else _opt(a[7], cellstr, "eqtags not passed correctly")
    out = gibbs.surgibbs(ws, ds, a[1] if pn else pn, matrix(a[2]), matrix(a[3]), number(a[4]), _opt(a[5], number), _opt(a[6], number), tags,
                         _opt(a[8], string, "The 9th argument must be a valid string"))
    return [out]


def fn_create_sur_report(ws, args, nargout):
    if args or nargout:
        raise MatlabError("create_sur_report takes no argument and returns nothing")
    from ..reporting.mod import ModFiles, replicates
    from ..reporting.report import Report
    from ..reporting.sur import create_sur_report
    sur = ws.oo_.get("sur")
    create_sur_report(sur, Report(files=ModFiles(ws), replicate_dynare_bugs=replicates(ws)) if sur else None)
    return []


FUNCTIONS = {"dyn_ols": fn_dyn_ols, "sur": fn_sur, "pooled_ols": fn_pooled_ols, "pooled_fgls": fn_pooled_fgls,
             "olsgibbs": fn_olsgibbs, "surgibbs": fn_surgibbs, "create_sur_report": fn_create_sur_report,
    "cherrypick": cp.matlab_cherrypick,
             "aggregate": cp.matlab_aggregate, "equation.evaluate": equation.matlab_evaluate,
             "plot_contributions": contributions.matlab_plot_contributions}


def call(ws, name, args, nargout):
    ws.pull()
    out = FUNCTIONS[name](ws, list(args), nargout)
    return [to_matlab(v) for v in out]
