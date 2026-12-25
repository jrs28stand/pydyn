# This file is part of pydyn.
#
# It is a small Python re-implementation of the part of Dynare 7.2's dseries class (matlab/dseries/src/@dseries:
# dseries, subsref, plus, minus, mtimes, times, mrdivide, rdivide, mpower, power, uminus, horzcat, extract, copy;
# Copyright (C) 2011-2025 Dynare Team, https://www.dynare.org, GPL-3.0-or-later) that the backward-model and model-
# inversion tests use: numeric data, names, a first date, the common transformations; no operations history (ops), no tags.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""A minimal ``dseries`` for pydyn's interpreter (:mod:`pydyn.matlab`).

What exists: ``dseries(data, firstdate, names)``; the members ``data``, ``name``, ``dates``, ``init``, ``last``, ``nobs``,
``vobs``, ``freq``; selection of one variable by its name (``ds.Output``), of several (``ds{'a', 'b'}``) or by position
(``ds{1:2}``); selection of periods (``ds(dates)``; periods outside the sample are an error, as in Dynare);
``+ - * / ^ .* ./ .^`` and unary minus between series (aligned on their dates, NaN outside the common sample) and between a
series and a scalar or a vector; ``[a, b]`` (horizontal concatenation of series with distinct names); ``copy``,
``isdseries``, ``isempty``, ``size``; the transformations ``lag lead log exp diff cumsum cumprod center abs round detrend
hptrend hpcycle`` and the differences and growth rates ``y/h/q/m(diff|growth)`` (each also in its ``_`` form, which changes
the series), ``mean std nanmean nanstd exist pop remove rename``.  Everything else (``chain``, ``backcast``, ``insert``, the
other filters, tags, ``ops``) is refused with a message that says so.

Dates are :class:`pydyn.dates.Date` values; a date given as a string (``'2000Q1'``) is parsed.
"""
from __future__ import annotations

import numpy as np

from .dates import Date, DateError

_F = np.float64


def _fail(msg):
    from .matlab import MatlabError
    raise MatlabError(msg)


def _unsupported(what):
    from .matlab import Unsupported
    raise Unsupported(f"dseries: {what} is not supported by pydyn's dseries (only data, names, dates, selection and "
                      "arithmetic are)", "dseries")


def name2tex(name):
    """dseries/utilities/name2tex.m (without its ``info`` form)."""
    return name.replace("_", "\\_")


def as_date(v):
    if isinstance(v, Date):
        return v
    if isinstance(v, str):
        try:
            return Date.parse(v)
        except DateError as exc:
            _fail(f"dseries: {exc}")
    inner = getattr(v, "first_date", None)
    if inner is not None:
        return inner()
    if getattr(v, "obj_kind", None) == "dates" and getattr(v, "ndat", 0) == 1:       # matlab.DatesV: a dates object of one date
        return v._dates()[0]
    if isinstance(v, (int, float, np.floating)) and float(v) == int(v):
        return Date(1, int(v))                       # a number is a year (annual date)
    _fail("dseries: the first date must be a date")


class DateArray:
    """The ``dates`` member of a series (and ``a:b`` between dates): a list of consecutive or arbitrary dates of one
    frequency."""

    def __init__(self, dates):
        self.list = list(dates)

    def get_field(self, name):
        if name in ("ndat", "length"):
            return _F(len(self.list))
        if name == "freq":
            return _F(self.list[0].freq)
        _unsupported(f"dates.{name}")

    def ml_index(self, args, brace=False):
        if brace or len(args) != 1:
            _fail("dates: invalid index")
        a = args[0]
        if isinstance(a, str) and a == ":":
            return self
        idx = np.asarray(a, float).ravel() if not isinstance(a, (int, float, np.floating)) else np.array([float(a)])
        if idx.dtype == bool:
            idx = np.flatnonzero(idx) + 1.0
        if np.any(idx != np.floor(idx)) or np.any(idx < 1) or np.any(idx > len(self.list)):
            _fail("dates: index out of bound")
        out = [self.list[int(i) - 1] for i in idx]
        return out[0] if len(out) == 1 else DateArray(out)

    def ml_binop(self, op, other, left):
        if op in ("+", "-") and left and isinstance(other, (int, float, np.floating)):
            k = int(other) if op == "+" else -int(other)
            return DateArray([d + k for d in self.list])
        _unsupported(f"dates {op}")

    def ml_shape(self):
        return (len(self.list), 1)

    def __len__(self):
        return len(self.list)


def dates_of(v):
    """A list of Date from a date, a DateArray, a list of dates or a date given as a string."""
    if isinstance(v, DateArray):
        return v.list
    if isinstance(v, Date):
        return [v]
    if isinstance(v, str):
        return [as_date(v)]
    if isinstance(v, (list, tuple)) and all(isinstance(d, Date) for d in v):
        return list(v)
    if getattr(v, "obj_kind", None) == "dates":            # matlab.DatesV
        return v._dates()
    return None


def _dv(freq, times):
    """A dates object (matlab.DatesV), the value of ``ds.dates``, ``ds.init`` and ``ds.last``."""
    from .matlab import DatesV
    return DatesV(freq, times)


class DSeries:
    """``data`` is ``nobs x vobs`` (float), ``names`` a list of str, ``init`` the first Date."""
    __slots__ = ("data", "names", "init", "tex")
    obj_kind = "dseries"

    def __init__(self, data, names, init, tex=None):
        init = as_date(init)
        d = np.asarray(data, float)
        if d.ndim == 1:
            d = d.reshape(-1, 1)
        self.data, self.names, self.init = d, list(names), init
        self.tex = list(tex) if tex is not None else [name2tex(n) for n in self.names]
        if d.shape[1] != len(self.names) or len(self.tex) != len(self.names):
            _fail("dseries: the number of names does not match the number of columns of the data")

    # --- structure
    @property
    def nobs(self):
        return self.data.shape[0]

    @property
    def vobs(self):
        return self.data.shape[1]

    def dates_list(self):
        return [self.init + k for k in range(self.nobs)]

    def copy(self):
        return DSeries(self.data.copy(), self.names, self.init, self.tex)

    def _cols(self, data, cols, init):
        """The variables ``cols`` (with their tex names), with ``data`` from ``init``."""
        return DSeries(data, [self.names[j] for j in cols], init, [self.tex[j] for j in cols])

    def _with(self, data):
        return DSeries(data, self.names, self.init, self.tex)

    def tex_rename(self, *args, inplace=False):
        """dseries/tex_rename_.m: ``tex_rename(texname)`` (one variable, or a cell array for all) or
        ``tex_rename(name, texname)``; ``inplace`` is ``tex_rename_``."""
        from .matlab import Cell
        if len(args) not in (1, 2):
            _fail("dseries::tex_rename: accepts at most three args")
        new = args[-1]
        if isinstance(new, Cell):
            new = list(new.items)
        many = isinstance(new, (list, tuple))
        if not (isinstance(new, str) or many and len(new) == self.vobs and all(isinstance(t, str) for t in new)):
            _fail("dseries::tex_rename: third input argument (newtexname) name must either be a string or a cell array of "
                  "strings with the same number of entries as varibles in the dseries")
        if len(args) == 1:
            if self.vobs != 1 and not (many or self.vobs == len(new)):
                _fail("dseries::tex_rename: with one argument, the dseries contain only one variable.")
            j = 0
        else:
            if not isinstance(args[0], str):
                _fail("dseries::tex_rename: second input argument (name) must be a string")
            if args[0] not in self.names:
                _fail(f"dseries::tex_rename: Variable {args[0]} is unknown in dseries object!")
            j = self.names.index(args[0])
        out = self if inplace else self.copy()
        if many:
            out.tex = list(new)
        else:
            out.tex = list(out.tex)
            out.tex[j] = new
        return out

    # --- the interpreter's protocol
    def get_field(self, name):
        from .matlab import Cell
        if name == "data":
            return self.data.copy() if self.data.shape != (1, 1) else _F(self.data[0, 0])
        if name == "name":
            return Cell(list(self.names), (len(self.names), 1))
        if name == "dates":
            return _dv(self.init.freq, [self.init.time + k for k in range(self.nobs)])
        if name in ("init", "firstdate"):
            return _dv(self.init.freq, [self.init.time])
        if name in ("last", "lastdate"):
            return _dv(self.init.freq, [self.init.time + self.nobs - 1])
        if name == "nobs":
            return _F(self.nobs)
        if name == "vobs":
            return _F(self.vobs)
        if name == "freq":
            return _F(self.init.freq)
        if name == "save" or name in _NATIVE or name in _STATS or name.endswith("_") and name[:-1] in _NATIVE:
            return _Method(self, name)
        if name in self.names:
            j = self.names.index(name)
            return self._cols(self.data[:, [j]], [j], self.init)
        if name == "tex":
            return Cell(list(self.tex), (len(self.tex), 1))
        if name in ("tex_rename", "tex_rename_"):
            return _Method(self, name)
        if name in ("ops", "tags"):
            _unsupported(f"the member '{name}'")
        if name in _METHODS:
            _unsupported(f"the method '{name}'")
        _fail("dseries::subsref: Unknown public method, public member or variable!")

    def ml_index(self, args, brace=False):
        from .matlab import Cell
        if brace:
            if all(isinstance(a, str) for a in args):
                return self.extract(args)
            if len(args) == 1:
                idx = np.asarray(args[0], float).ravel()
                if np.any(idx != np.floor(idx)) or np.any(idx < 1) or np.any(idx > self.vobs):
                    _fail("dseries::subsref: Indices are out of bounds!")
                cols = [int(i) - 1 for i in idx]
                return self._cols(self.data[:, cols], cols, self.init)
            _fail("dseries::subsref: Invalid syntax")
        if len(args) != 1:
            _fail("dseries::subsref: Invalid syntax")
        a = args[0]
        ds = dates_of(a)
        if ds is not None:
            if not ds:
                _fail("dseries::subsref: empty set of dates")
            if any(d.freq != self.init.freq for d in ds):
                _fail("dseries::subsref: frequencies differ")
            first, last = self.init, self.init + (self.nobs - 1)
            if min(ds) < first:
                _fail(f"dseries::subsref: Indices are out of bounds! Subsample cannot start before {first}.")
            if max(ds) > last:
                _fail(f"dseries::subsref: Indices are out of bounds! Subsample cannot end after {last}.")
            keep = sorted({d - first for d in ds})
            return DSeries(self.data[keep, :], self.names, first + keep[0], self.tex) if keep == list(range(keep[0], keep[-1] + 1)) \
                else _unsupported("a subsample of non-consecutive dates")
        if isinstance(a, (np.bool_, bool)) or (isinstance(a, np.ndarray) and a.dtype == bool):
            m = np.asarray(a, bool).ravel()
            if m.size == self.nobs:
                rows = np.flatnonzero(m)
                if rows.size and np.all(np.diff(rows) == 1):
                    return DSeries(self.data[rows, :], self.names, self.init + int(rows[0]), self.tex)
                _unsupported("a logical selection of non-consecutive periods")
            if m.size == self.vobs:
                cols = np.flatnonzero(m)
                return self._cols(self.data[:, cols], cols, self.init)
            _fail("dseries::subsref: length of the vector of logicals must match the number of variables or periods.")
        if np.ndim(a) <= 2 and np.size(a) == 1 and not isinstance(a, (str, bool, np.bool_)) \
                and np.asarray(a).dtype.kind in "fiu" and float(np.asarray(a).ravel()[0]) == int(np.asarray(a).ravel()[0]):
            k = int(np.asarray(a).ravel()[0])               # subsref.m: an integer is a backward (<0) or forward (>0) operator
            return self if k == 0 else (_lead(self, float(k)) if k > 0 else _lag(self, float(-k)))
        _unsupported("this kind of index (a file name, a matrix)")

    def extract(self, patterns):
        cols = []
        for p in patterns:
            if "@" in p and not any(ch in p for ch in "[]~"):
                # build_list_of_variables_with_loops.m, one implicit loop: prefix@a,b,c@suffix
                at = [i for i, ch in enumerate(p) if ch == "@"]
                if len(at) % 2:
                    _fail("dseries::extract: (Implicit loops) The number of @ symbols must be even!")
                if len(at) != 2:
                    _unsupported("several implicit loops in the names of ds{...}")
                expr = p[at[0] + 1:at[1]]
                if "," not in expr:
                    _fail("dseries::loops: (Implicit loops) Wrong syntax!")
                for tok in expr.split(","):
                    cand = p[:at[0]] + tok + p[at[1] + 1:]
                    if cand not in self.names:
                        _fail(f"dseries::loops: (Implicit loops) Variable '{cand}' does not exist in dseries object!")
                    cols.append(self.names.index(cand))
                continue
            if any(ch in p for ch in "@[]~"):
                _unsupported("regular expressions, wildcards and several implicit loops in the names of ds{...}")
            if p not in self.names:
                _fail(f"dseries::extract: Variable {p} is unknown in dseries object!")
            cols.append(self.names.index(p))
        return self._cols(self.data[:, cols], cols, self.init)

    # --- arithmetic
    def ml_unop(self, op):
        if op == "-":
            return self._with(-self.data)
        if op in ("+",):
            return self
        _unsupported(f"the operator {op}")

    def ml_binop(self, op, other, left):
        f = _OPS.get(op)
        if f is None:
            _unsupported(f"the operator {op}")
        if op in ("*", "/", "^") and not isinstance(other, DSeries):
            # matrix operators with a scalar are elementwise; with a vector Dynare's mtimes/mrdivide are elementwise too
            # (bsxfun); a general matrix product is not defined for a series
            pass
        if isinstance(other, DSeries):
            a, b = (self, other) if left else (other, self)
            return _combine(a, b, f)
        from .matlab import arr, Tainted
        if isinstance(other, Tainted):
            arr(other)
        v = np.asarray(other, float) if not isinstance(other, np.ndarray) else other.astype(float)
        if v.ndim == 0 or v.size == 1:
            v = v.reshape(1, 1)
        elif v.ndim == 2 and 1 in v.shape:
            v = v.reshape(-1, 1) if v.shape[0] == self.nobs and v.shape[1] == 1 else v.reshape(1, -1)
            if op in ("^", ".^"):
                if v.shape[0] != self.nobs and v.shape[0] != 1:
                    _fail("dseries::power: wrong dimensions")
        else:
            _fail(f"dseries::{op}: wrong inputs")
        out = f(self.data, v) if left else f(v, self.data)
        return self._with(out) if out.shape[1] == self.vobs else DSeries(out, self.names, self.init)

    def ml_assign(self, interp, sc, chain, value):
        """The assignments of Dynare's ``dseries/subsasgn.m``: ``ds{'a', 'b'} = series``, ``ds.a = series``,
        ``ds.init = date``, ``ds.dates = dates``, ``ds{'a'}(dates) = series_or_numbers``, ``ds.a(dates) = ...`` and
        ``ds(dates) = ...``.  A new object results (values are copied on assignment).  Variables are merged as Dynare's
        ``merge(A, B, true)`` does: the union of the samples, the names sorted (``unique``), the right-hand side
        winning for a variable present in both.  The periods of an assignment over a subsample must lie in the sample of
        ``ds`` (the series would be extended otherwise: refused)."""
        from .matlab import Index, Field
        steps = []
        for node in chain:
            if type(node) is Field:
                nm = node.name if node.name is not None else interp.ev(node.dyn, sc)
                if not isinstance(nm, str):
                    _fail("dseries::subsasgn: Wrong syntax!")
                steps.append(("field", nm))
            elif type(node) is Index:
                steps.append(("brace" if node.brace else "paren", interp.index_args(self, node.args, sc)))
            else:
                _unsupported("this form of assignment into a series")
        kind0 = steps[0][0]
        if len(steps) == 1 and kind0 == "brace":
            names = list(steps[0][1])
            if len(set(names)) != len(names) or not all(isinstance(a, str) for a in names):
                _fail("dseries::subsasgn: Wrong syntax!")
            if any(any(ch in n for ch in "@[]") for n in names):
                _unsupported("implicit loops and regular expressions in the names of ds{...} = ...")
            if isinstance(value, np.ndarray) and value.size == 0:
                _unsupported("deleting variables with ds{...} = []")
            if not isinstance(value, DSeries):
                _fail("dseries::subsasgn: Can only assign dseries object.")
            if value.vobs != len(names):
                _fail("dseries::subsasgn: Wrong syntax!")
            return _merge(self, DSeries(value.data, names, value.init, value.tex))
        if len(steps) == 1 and kind0 == "field":
            nm = steps[0][1]
            if nm == "init" and getattr(value, "obj_kind", None) == "dates" and value.ndat == 1:
                return DSeries(self.data.copy(), self.names, as_date(value), self.tex)
            if nm == "dates" and getattr(value, "obj_kind", None) == "dates":
                t = value.time
                if t.size != self.nobs or not np.array_equal(t, t[0] + np.arange(t.size)):
                    _unsupported("ds.dates = a dates object that is not consecutive or does not match the number of periods")
                return DSeries(self.data.copy(), self.names, Date(value.freq, int(t[0])), self.tex)
            if nm in ("data", "name", "tex", "ops"):
                _fail(f"dseries::subsasgn: You cannot overwrite {nm} member!")
            if nm in ("init", "dates", "last", "nobs", "vobs", "freq", "tags") or nm in _METHODS:
                _unsupported(f"an assignment to the member '{nm}'")
            if not isinstance(value, DSeries):
                _fail("dseries::subsasgn: Can only assign dseries object.")
            if value.vobs != 1:
                _unsupported("ds.name = a series with several variables")
            return _merge(self, DSeries(value.data, [nm], value.init, value.tex))
        # selection of periods
        if len(steps) == 1 and kind0 == "paren":
            names, rows, merge_after = list(self.names), steps[0][1], False
        elif len(steps) == 2 and steps[1][0] == "paren" and kind0 in ("brace", "field"):
            names = list(steps[0][1]) if kind0 == "brace" else [steps[0][1]]
            if not all(isinstance(a, str) for a in names):
                _fail("dseries::subsasgn: Wrong syntax!")
            rows, merge_after = steps[1][1], True
        else:
            _unsupported("this form of assignment into a series")
        out = self.copy()
        if len(rows) != 1:
            _fail("dseries::subsasgn: Invalid syntax")
        ds = dates_of(rows[0])
        if ds is None:
            _unsupported("an index that is not a date or a set of dates")
        if any(d.freq != out.init.freq for d in ds):
            _fail("dseries::subsasgn: frequencies differ")
        last = out.init + (out.nobs - 1)
        if min(ds) < out.init or max(ds) > last:
            _unsupported("an assignment outside the sample of the series (the series would be extended)")
        r = [d - out.init for d in ds]
        cols = []
        for nm in names:
            if nm not in out.names:
                _fail(f"dseries::extract: Variable {nm} is unknown in dseries object!")
            cols.append(out.names.index(nm))
        if isinstance(value, DSeries):
            if value.vobs != len(cols):
                _fail("dseries::subsasgn: Dimension error! The number of variables on the left and right hand side must match.")
            first = value.init
            pos = [d - first for d in ds]
            if not pos or min(pos) < 0 or max(pos) >= value.nobs:
                _fail("dseries::subsasgn: Periods of the dseries objects on the left and right hand sides must intersect!")
            v = value.data[pos, :]
        else:
            v = np.asarray(value, float)
            if v.ndim != 2 and v.size != 1:
                _fail("dseries::subsasgn: The object on the right hand side must be a dseries object or a numeric array!")
            v = v.reshape(1, 1) if v.size == 1 else v
            if v.shape[0] == 1 and len(r) > 1 or (v.shape[1] == 1 and len(cols) > 1):
                v = np.broadcast_to(v, (len(r), len(cols)))
            if v.shape != (len(r), len(cols)):
                _fail("dseries::subsasgn: Dimension error! The number of periods on the left and right hand side must match."
                      if v.shape[1] == len(cols) else
                      "dseries::subsasgn: Dimension error! The number of variables on the left and right hand side must match.")
        out.data[np.ix_(r, cols)] = v
        if merge_after:
            return _merge(self, out._cols(out.data[:, cols], cols, out.init))
        return out

    # --- misc
    def as_mat_struct(self):
        """What ``save`` writes for a series: a struct (the MAT-file of Octave holds an object that only Dynare can read)."""
        from .matlab import Cell, Struct
        return Struct(data=self.data.copy() if self.data.shape != (1, 1) else _F(self.data[0, 0]),
                      name=Cell(list(self.names), (len(self.names), 1)), init=str(self.init), freq=_F(self.init.freq))

    def ml_shape(self):
        return (self.nobs, self.vobs)

    def ml_hcat(self, vals):
        return hcat(vals)

    def __repr__(self):
        return f"DSeries({self.names}, {self.init}, {self.nobs} obs)"


_METHODS = {"log", "exp", "diff", "lag", "lead", "cumsum", "cumprod", "abs", "mean", "std", "hpcycle", "hptrend", "plot",
            "save", "firstdate", "lastdate", "set_names", "rename", "tag", "subsample", "isnan", "ydiff", "qdiff", "mdiff",
            "ygrowth", "qgrowth", "mgrowth", "round", "center", "detrend", "chain", "remove", "pop", "insert", "struct"}

_OPS = {"+": np.add, "-": np.subtract, "*": np.multiply, ".*": np.multiply, "/": np.divide, "./": np.divide,
        "^": np.power, ".^": np.power}


def _align(a: DSeries, b: DSeries):
    if a.init.freq != b.init.freq:
        _fail("dseries: Cannot combine series of different frequencies!")
    first = min(a.init, b.init)
    last = max(a.init + (a.nobs - 1), b.init + (b.nobs - 1))
    n = (last - first) + 1

    def pad(s):
        out = np.full((n, s.vobs), np.nan)
        k = s.init - first
        out[k:k + s.nobs] = s.data
        return out
    return first, pad(a), pad(b)


def _combine(a: DSeries, b: DSeries, f):
    if a.vobs != b.vobs and a.vobs != 1 and b.vobs != 1:
        _fail("dseries: Cannot combine series (wrong number of variables)!")
    if a.nobs != b.nobs or a.init != b.init:
        first, A, B = _align(a, b)
    else:
        first, A, B = a.init, a.data, b.data
    with np.errstate(all="ignore"):
        out = f(A, B)
    lead = a if a.vobs >= b.vobs else b
    return DSeries(out, lead.names, first, lead.tex)


def _merge(o: DSeries, p: DSeries):
    """Dynare's ``merge(o, p, true)`` (legacy form): the union of the samples, the names sorted and unique (``unique(...,
    'last')``), the variables of ``p`` winning, NaN outside the sample of the series that supplies the variable."""
    if o.vobs == 0 or o.nobs == 0:
        return p.copy()
    if p.vobs == 0 or p.nobs == 0:
        return o.copy()
    first, A, B = _align(o, p)
    cols, tex = {}, {}
    for j, nm in enumerate(o.names):
        cols[nm], tex[nm] = A[:, j], o.tex[j]
    for j, nm in enumerate(p.names):
        cols[nm], tex[nm] = B[:, j], p.tex[j]
    names = sorted(cols)
    return DSeries(np.column_stack([cols[n] for n in names]), names, first, [tex[n] for n in names])


def hcat(items):
    """``[a, b, ...]`` for series: the names must differ; the samples are aligned (NaN where a series is missing)."""
    items = [x for x in items if not (isinstance(x, np.ndarray) and x.size == 0)]
    out = None
    for s in items:
        if not isinstance(s, DSeries):
            _unsupported("concatenation of a series with a value that is not a series")
        if out is not None and (s.nobs == 0 or s.vobs == 0):      # horzcat.m: an empty series adds nothing
            continue
        if out is None or out.nobs == 0 or out.vobs == 0:
            out = s
            continue
        common = set(out.names) & set(s.names)
        if common:
            _fail(f"dseries::horzcat: I cannot concatenate dseries objects with common variable names ({', '.join(sorted(common))})!")
        first, A, B = _align(out, s)
        out = DSeries(np.hstack([A, B]), out.names + s.names, first, out.tex + s.tex)
    return out


#: the workspace (pydyn.results.Results) that runs the interpreter: it writes and reads the files of ``ts.save(...)`` and
#: ``dseries('file.mat')`` (set by pydyn.results_bwd; the files are those of the .mod file's own folder)
HOST = None


def _shift(ds, p, sign):
    """``ds.lag(p)`` / ``ds.lead(p)`` (dseries/lag_.m, lead_.m): the same sample, NaN for the periods that are not known."""
    if isinstance(p, np.ndarray):
        p = float(p.reshape(-1)[0]) if p.size == 1 else None
    if p is None or p != int(p):
        _fail("dseries::lag: The second input argument must be an integer scalar!")
    k = sign * int(p)
    out = np.full_like(ds.data, np.nan)
    n = ds.nobs
    if k >= 0:
        if k < n:
            out[k:] = ds.data[:n - k]
    elif -k < n:
        out[:n + k] = ds.data[-k:]
    return ds._with(out)


def _lag(ds, p=1.0):
    return _shift(ds, p, 1)


def _lead(ds, p=1.0):
    return _shift(ds, p, -1)


def _log(ds):
    """dseries/log_.m: negative values become NaN."""
    d = ds.data.copy()
    d[d < 0] = np.nan
    with np.errstate(all="ignore"):
        return ds._with(np.log(d))


def _exp(ds):
    with np.errstate(all="ignore"):
        return ds._with(np.exp(ds.data))


def _diff(ds):
    """dseries/diff_.m: the first period is NaN, the sample is kept."""
    d = ds.data.copy()
    if d.shape[0]:
        d[1:] = ds.data[1:] - ds.data[:-1]
        d[0] = np.nan
    return ds._with(d)


def _first_full_row(d):
    """cumsum_.m / cumprod_.m: the first period without NaN (1-based, 0: none) and whether nothing is observed before it."""
    full = np.flatnonzero(~np.isnan(d).any(axis=1))
    if not full.size:
        return 0, bool(np.isnan(d).all())
    i = int(full[0])
    return i + 1, bool(np.isnan(d[:i]).all())


def _cumulate(ds, op, name, args):
    if args:
        _unsupported(f"the method '{name}' with arguments")
    d = ds.data.copy()
    idx, common = _first_full_row(d)
    if idx and common or idx == 1:
        d[idx - 1:] = op.accumulate(d[idx - 1:], axis=0)
    else:                                                   # cumsumnan.m / cumprodnan.m: from each first observation on
        for j in range(d.shape[1]):
            k = np.flatnonzero(~np.isnan(d[:, j]))
            if k.size:
                d[k[0]:, j] = op.accumulate(d[k[0]:, j])
    return ds._with(d)


def _number(v, what):
    v = np.asarray(v, float)
    if v.size != 1:
        _fail(f"dseries::{what}: wrong argument")
    return float(v.reshape(-1)[0])


def _center(ds, geometric=False):
    m = _mean(ds)                              # center_.m: mean(o.data) also for the geometric form
    return ds._with(ds.data / m if _number(geometric, "center") else ds.data - m)


def _mean(ds, geometric=False):
    d = ds.data
    if _number(geometric, "mean"):
        return np.prod(d, axis=0, keepdims=True) ** (1 / ds.nobs)
    return (np.add.accumulate(d, axis=0)[-1] / ds.nobs).reshape(1, -1)


def _std(ds, geometric=False):
    if _number(geometric, "std"):
        return np.exp(np.sqrt(np.sum(np.log(ds.data / _mean(ds, True)) ** 2, axis=0, keepdims=True) / ds.nobs))
    return np.std(ds.data, axis=0, ddof=1 if ds.nobs > 1 else 0).reshape(1, -1)


def _skip_nan(f):
    def g(ds, geometric=False):
        return np.concatenate([f(ds._cols(ds.data[~np.isnan(ds.data[:, j]), j:j + 1], [j], ds.init), geometric)
                               for j in range(ds.vobs)], axis=1)
    return g


def _round(ds, n=0.0):
    k = 10.0 ** (_number(n, "round") if np.size(n) else 0.0)
    x = ds.data * k
    return ds._with(np.copysign(np.floor(np.abs(x) + 0.5), x) / k)          # round_.m under Octave: halves away from zero


def _detrend(ds, model=0.0):
    m = _number(model, "detrend")
    if m != int(m) or m < 0:
        _fail("dseries::detrend: Second argument must be a positive integer scalar!")
    d = ds.data
    if not m:
        return ds._with(d - _mean(ds))
    x = np.ones((ds.nobs, int(m) + 1))
    x[:, 1:] = np.cumprod(np.tile(np.arange(1.0, ds.nobs + 1)[:, None], (1, int(m))), axis=1)
    return ds._with(d - x @ np.linalg.lstsq(x, d, rcond=None)[0])


def _hptrend_data(ds, lam, what):
    """matlab/dseries/src/utilities/sample_hp_filter.m."""
    from scipy.linalg import solve
    s = 1600.0 if lam is None else _number(lam, what)
    if lam is not None and s <= 0:
        _fail(f"dseries::{what}: Lambda must be a positive integer!")
    n = ds.nobs
    if n < 4:
        _unsupported(f"the method '{what}' with fewer than four periods")
    D = np.zeros((n, n))
    for k, v in ((-2, s), (-1, -4 * s), (0, 1 + 6 * s), (1, -4 * s), (2, s)):
        D += np.diag(np.full(n - abs(k), v), k)
    D[0, 0] = D[-1, -1] = 1 + s
    D[0, 1] = D[1, 0] = D[-1, -2] = D[-2, -1] = -2 * s
    D[1, 1] = D[-2, -2] = 1 + 5 * s
    return solve(D, ds.data, assume_a="pos")


def _hptrend(ds, lam=None):
    return ds._with(_hptrend_data(ds, lam, "hptrend"))


def _hpcycle(ds, lam=None):
    return ds._with(ds.data - _hptrend_data(ds, lam, "hpcycle"))


#: periods back of ydiff/hdiff/qdiff/mdiff (and of the growth rates) by the frequency of the series
_BACK = {"y": {1: 1, 2: 2, 4: 4, 12: 12}, "h": {2: 1, 4: 2, 12: 6}, "q": {4: 1, 12: 3}, "m": {12: 1}, "d": {365: 1}}


def _change(kind, growth):
    name = kind + ("growth" if growth else "diff")

    def f(ds):
        k = _BACK[kind].get(int(ds.init.freq))
        if k is None:
            if ds.init.freq in (52, 365):
                _unsupported(f"the method '{name}' with weekly or daily data")
            _fail(f"dseries::{name}: I cannot compute it from data of this frequency!")
        out = np.full_like(ds.data, np.nan)
        with np.errstate(all="ignore"):
            out[k:] = ds.data[k:] / ds.data[:-k] - 1 if growth else ds.data[k:] - ds.data[:-k]
        return ds._with(out)
    return f


def _without(ds, names):
    keep = [j for j, n in enumerate(ds.names) if n not in names]
    return ds._cols(ds.data[:, keep], keep, ds.init)


def _pop(ds, name=None):
    if name is None:
        return _without(ds, ds.names[-1:])
    return _without(ds, [name]) if name in ds.names else ds.copy()


def _remove(ds, a):
    from .matlab import Cell
    names = [a] if isinstance(a, str) else list(a.items) if isinstance(a, Cell) else None
    if names is None or not all(isinstance(n, str) for n in names):
        _fail("Unexpected type.")
    if any(n not in ds.names for n in names):
        _unsupported("removing a variable that is not in the dseries")
    return _without(ds, names)


def _rename(ds, *args):
    from .matlab import Cell
    out = ds.copy()
    args = [list(a.items) if isinstance(a, Cell) else a for a in args]
    if len(args) == 1:
        new = [args[0]] if isinstance(args[0], str) else args[0]
        if not (isinstance(new, list) and len(new) == ds.vobs and all(isinstance(t, str) for t in new)):
            _fail("dseries::rename: Cannot rename variables (wrong input types or wrong dimensions).")
        out.names = list(new)
    elif len(args) == 2 and all(isinstance(a, str) for a in args):
        if args[0] not in ds.names:
            _fail(f"dseries::rename: Variable {args[0]} is unknown in dseries object!")
        out.names = [args[1] if n == args[0] else n for n in out.names]
    else:
        _unsupported("this form of rename")
    return out


#: methods that give a new series (and, with a trailing underscore, change this one)
_NATIVE = {"lag": _lag, "lead": _lead, "log": _log, "exp": _exp, "diff": _diff,
           "cumsum": lambda ds, *a: _cumulate(ds, np.add, "cumsum", a),
           "cumprod": lambda ds, *a: _cumulate(ds, np.multiply, "cumprod", a),
           "center": _center, "abs": lambda ds: ds._with(np.abs(ds.data)), "round": _round, "detrend": _detrend,
           "hptrend": _hptrend, "hpcycle": _hpcycle, "pop": _pop, "remove": _remove, "rename": _rename,
           **{k + ("growth" if g else "diff"): _change(k, g) for k in "yhqmd" for g in (False, True) if k != "d" or g}}
#: methods that give numbers
_STATS = {"mean": _mean, "std": _std, "nanmean": _skip_nan(_mean), "nanstd": _skip_nan(_std),
          "exist": lambda ds, n: np.bool_(n in ds.names), "isempty": lambda ds: np.bool_(ds.data.size == 0)}


class _Method:
    """``ts.save`` before its arguments: ``ts.save('name', 'mat')``."""

    def __init__(self, ds, name):
        self.ds, self.name = ds, name
        self.ml_autocall = self.ml_property = name != "save"

    def ml_index(self, args, brace=False):
        if self.name in ("tex_rename", "tex_rename_"):
            return self.ds.tex_rename(*args, inplace=self.name.endswith("_"))
        base = self.name[:-1] if self.name.endswith("_") else self.name
        if base in _NATIVE or self.name in _STATS:
            if brace:
                _unsupported(f"the method '{self.name}' in this form")
            if self.name in _STATS:
                return _STATS[self.name](self.ds, *args)
            out = _NATIVE[base](self.ds, *args)
            if base == self.name:
                return out
            self.ds.data, self.ds.names, self.ds.tex, self.ds.init = out.data, out.names, out.tex, out.init
            return self.ds
        if brace or HOST is None:
            _unsupported(f"the method '{self.name}' in this form")
        return HOST.dseries_method(self.ds, self.name, args)


def make(args):
    """``dseries(data, firstdate, names)``."""
    from .matlab import Cell, arr
    if not args:
        return DSeries(np.zeros((0, 0)), [], Date(1, 1))
    if len(args) > 4:
        _fail("dseries: too many arguments")
    a0 = args[0]
    if isinstance(a0, str):
        if HOST is None:
            _unsupported("dseries('file') (reading a file)")
        init = None
        if len(args) == 2:                 # dseries(file, first date): the date overrides the file's
            b = args[1]
            if isinstance(b, str) or (getattr(b, "obj_kind", None) == "dates" and b.ndat == 1):
                init = as_date(b)
            else:
                _unsupported("dseries(file, x) with a second argument other than a date")
        elif len(args) > 2:
            _unsupported("dseries(file, ...) with more than two arguments")
        return HOST.dseries_read(a0, init)
    if isinstance(a0, DSeries):
        return a0.copy()
    from .matlab import Struct as _St
    if isinstance(a0, (Cell, _St)) or getattr(a0, "obj_kind", None) == "dates":
        _unsupported("this form of the dseries constructor (only dseries(data[, first date[, names]]) and dseries('file.mat') are)")
    data = arr(a0).astype(float)
    if data.ndim != 2:
        _fail("dseries: the data must be a matrix")
    if data.shape[0] == 1 and len(args) > 2 and isinstance(args[2], Cell) and data.shape[1] != len(args[2].items):
        pass
    init = Date(1, 1)
    if len(args) > 1 and not (isinstance(args[1], np.ndarray) and args[1].size == 0):
        b = args[1]
        if getattr(b, "obj_kind", None) == "dates" and b.ndat > 1:        # a range of dates: consecutive, as long as the data
            t = b.time
            if not np.array_equal(t, t[0] + np.arange(t.size)) or data.shape[0] not in (1, t.size):
                _unsupported("a range of dates that is not consecutive, or whose length does not match the data")
            if data.shape[0] == 1:
                data = np.repeat(data, t.size, axis=0)
            init = Date(b.freq, int(t[0]))
        else:
            init = as_date(b)
    if len(args) > 2 and not (isinstance(args[2], np.ndarray) and args[2].size == 0):
        nm = args[2]
        if isinstance(nm, Cell):
            names = [str(x) for x in nm.items]
        elif isinstance(nm, str):
            names = [nm]
        else:
            _fail("dseries: the names must be a cell array of strings")
    else:
        names = [f"Variable_{i + 1}" for i in range(data.shape[1])]
    if len(names) != data.shape[1]:
        _fail("dseries: the number of names does not match the number of columns of the data")
    tex = None
    if len(args) > 3 and not (isinstance(args[3], np.ndarray) and args[3].size == 0):
        t = args[3]
        tex = [str(x) for x in t.items] if isinstance(t, Cell) else [t] if isinstance(t, str) else None
        if tex is None or len(tex) != data.shape[1]:
            _fail("dseries: The number of declared tex names does not match the number of variables!")
    return DSeries(data, names, init, tex)
