# This file is part of pydyn.
#
# It is a small Python re-implementation of the part of Dynare 7.2's dseries class (matlab/dseries/src/@dseries:
# dseries, subsref, plus, minus, mtimes, times, mrdivide, rdivide, mpower, power, uminus, horzcat, extract, copy, chain,
# backcast, insert, baxter_king_filter, onesidedhptrend, onesidedhpcycle, tag, merge, the growth rates; and
# matlab/one_sided_hp_filter.m, dseries/src/utilities/misc/sameperiodpreviousyear.m;
# Copyright (C) 2011-2025 Dynare Team, https://www.dynare.org, GPL-3.0-or-later) that the backward-model and model-
# inversion tests use: numeric data, names, a first date, the common transformations, tags; no operations history (ops).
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
hptrend hpcycle onesidedhptrend onesidedhpcycle baxter_king_filter`` and the differences and growth rates
``y/h/q/m(diff|growth)`` and ``dgrowth`` (each also in its ``_`` form, which changes the series), ``chain backcast insert``,
``mean std nanmean nanstd exist pop remove rename tag``.  Everything else (``ops``, ``flip``, ``projection`` and so on) is
refused with a message that says so.

Dynare's bugs in ``backcast``, ``[a, b]``, ``merge``, ``insert`` and ``onesidedhptrend`` are corrected, and
``replicate_dynare_bugs`` gives Dynare's results (``docs/DYNARE_BUGS.md``).

Dates are :class:`pydyn.dates.Date` values; a date given as a string (``'2000Q1'``) is parsed.
"""
from __future__ import annotations

import warnings

import numpy as np

from .dates import Date, DateError
from .dynare_bugs import dynare_bug

_F = np.float64

def _replicate():
    return bool(getattr(getattr(HOST, "model", None), "_replicate_dynare_bugs", False))


def _take(tags, cols):
    if any(j >= len(v) for v in tags.values() for j in cols):     # only with the tags of dynare-bug-dseries-horzcat-tags
        _fail("index out of bound")
    return {k: [v[j] for j in cols] for k, v in tags.items()}


def _same_tags(a, b):
    return len(a) == len(b) and all(type(x) is type(y) and (x is None or np.array_equal(x, y)) for x, y in zip(a, b))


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
    """``data`` is ``nobs x vobs`` (float), ``names`` a list of str, ``init`` the first Date, ``tags`` a dict from a tag's
    name to its values, one per variable (None: not set).

    ``_box`` holds the dates object that ``ds.dates`` gives, once somebody has asked for it.  Dynare's copies of a series, and most
    series computed from it, have the dates object of the original; only ``+ds.dates`` and ``-ds.dates`` under
    ``replicate_dynare_bugs`` change such an object (dynare-bug-date-unary-shift-changes-operand)."""
    __slots__ = ("data", "names", "_init", "_box", "tex", "tags")
    obj_kind = "dseries"

    def __init__(self, data, names, init, tex=None, tags=None):
        init = as_date(init)
        d = np.asarray(data, float)
        if d.ndim == 1:
            d = d.reshape(-1, 1)
        self.data, self.names, self.init = d, list(names), init
        self.tex = list(tex) if tex is not None else [name2tex(n) for n in self.names]
        self.tags = {k: list(v) for k, v in tags.items()} if tags else {}
        if d.shape[1] != len(self.names) or len(self.tex) != len(self.names):
            _fail("dseries: the number of names does not match the number of columns of the data")

    # --- structure
    @property
    def init(self):
        d = self._box[0]
        return self._init if d is None or not d.ndat else Date(d.freq, int(d.time[0]))

    @init.setter
    def init(self, date):
        self._init, self._box = date, [None]

    def _dates_of(self, other):
        """The dates object of ``other``, where the sample is the same; returns the series."""
        if self.nobs == other.nobs and self._init == other._init:
            self._box = other._box
        return self

    def _dates_object(self):
        d = self._box[0]
        if d is None or d.ndat != self.nobs:
            if d is not None:
                self.init = self.init                   # another number of periods: an object of its own
            d = _dv(self.init.freq, [self.init.time + k for k in range(self.nobs)])
            if self.nobs:
                self._box[0] = d
        return d

    @property
    def nobs(self):
        return self.data.shape[0]

    @property
    def vobs(self):
        return self.data.shape[1]

    def dates_list(self):
        return [self.init + k for k in range(self.nobs)]

    def copy(self):
        return DSeries(self.data.copy(), self.names, self._init, self.tex, self.tags)._dates_of(self)

    def _cols(self, data, cols, init):
        """The variables ``cols`` (with their tex names and tags), with ``data`` from ``init``."""
        out = DSeries(data, [self.names[j] for j in cols], init, [self.tex[j] for j in cols], _take(self.tags, cols))
        return self._share(out, init)

    def _with(self, data, init=None):
        out = DSeries(data, self.names, self.init if init is None else init, self.tex, self.tags)
        return out if init is not None else self._share(out, self.init)

    def _share(self, out, init):
        if out.nobs == self.nobs and init == self.init:
            out._init = self._init
            out._dates_of(self)
        return out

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
        from .matlab import Cell, Struct
        if name == "data":
            return self.data.copy() if self.data.shape != (1, 1) else _F(self.data[0, 0])
        if name == "name":
            return Cell(list(self.names), (len(self.names), 1))
        if name == "dates":
            return self._dates_object()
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
        if name == "tags":
            n = len(self.names)
            return Struct(**{k: Cell(list(np.zeros((0, 0)) if x is None else x for x in v), (n, 1))
                             for k, v in self.tags.items()})
        if name == "ops":
            _unsupported(f"the member '{name}'")
        if name == "tag":
            return _Method(self, name)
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
            return self._with(self.data[keep, :], first + keep[0]) if keep == list(range(keep[0], keep[-1] + 1)) \
                else _unsupported("a subsample of non-consecutive dates")
        if isinstance(a, (np.bool_, bool)) or (isinstance(a, np.ndarray) and a.dtype == bool):
            m = np.asarray(a, bool).ravel()
            if m.size == self.nobs:
                rows = np.flatnonzero(m)
                if rows.size and np.all(np.diff(rows) == 1):
                    return self._with(self.data[rows, :], self.init + int(rows[0]))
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
        out = self._cols(self.data[:, cols], cols, self.init)
        out.tags = {}                   # extract.m copies no tags
        return out

    # --- arithmetic
    def ml_unop(self, op):
        if op == "-":
            return self._with(-self.data)
        if op in ("+",):
            return self.copy()
        _unsupported(f"the operator {op}")

    def _compare(self, op, other, left):
        """dseries/eq.m, ne.m, lt.m, gt.m, le.m, ge.m: a logical matrix."""
        name, f = _CMP[op]
        a, b = (self, other) if left else (other, self)
        if name in ("eq", "ne"):
            if not (isinstance(a, DSeries) and isinstance(b, DSeries)):
                _fail(f"dseries::{name}: Both input arguments must be dseries objects!")
            if a.nobs != b.nobs or a.vobs != b.vobs or a.init.freq != b.init.freq or str(a.init) != str(b.init):
                warnings.warn(f"dseries::{name}: the two series do not have the same periods or number of variables")
                return np.bool_(name == "ne")
            if name == "ne" and (a.names != b.names or a.tex != b.tex):
                warnings.warn("dseries::ne: Both input arguments do not have the same variables or tex names!")
        x, y = (v.data if isinstance(v, DSeries) else v for v in (a, b))
        if isinstance(x, str) or isinstance(y, str) or getattr(x, "dtype", float) == object or getattr(y, "dtype", float) == object:
            _fail(f"dseries::{name}: wrong types.")
        try:
            out = f(np.asarray(x, float), np.asarray(y, float))
        except (ValueError, TypeError):
            _fail(f"dseries::{name}: nonconformant arguments")
        return np.bool_(out.ravel()[0]) if out.size == 1 else out

    def ml_binop(self, op, other, left):
        if op in _CMP:
            return self._compare(op, other, left)
        f = _OPS.get(op)
        if f is None:
            _unsupported(f"the operator {op}")
        if op in ("*", "/", "^") and not isinstance(other, DSeries):
            # matrix operators with a scalar are elementwise; with a vector Dynare's mtimes/mrdivide are elementwise too
            # (bsxfun); a general matrix product is not defined for a series
            pass
        if isinstance(other, DSeries):
            a, b = (self, other) if left else (other, self)
            if op in ("+", "-", "*", "/") and a.init.freq == b.init.freq:
                _stop_without_common_date(a, b)
            out = _combine(a, b, f)
            # plus.m, mtimes.m and mrdivide.m copy the first series when it has no fewer variables; minus.m builds a new one
            out.tags = {} if op == "-" or a.vobs < b.vobs else {k: list(v) for k, v in a.tags.items()}
            return out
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
        ``ds(dates) = ...``.  A dseries is a handle class: ``ds(dates) = ...``, ``ds.init`` and ``ds.dates`` change the
        object itself (every name that holds it sees the change); an assignment to variables gives a new object and
        leaves the others.  Variables are merged as Dynare's ``merge(A, B, true)`` does: the union of the samples, the names sorted (``unique``), the right-hand side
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
            return self._set_variables(names, value, getattr(interp, "rhs_held", True))
        if len(steps) == 1 and kind0 == "field":
            nm = steps[0][1]
            if nm == "init" and getattr(value, "obj_kind", None) == "dates" and value.ndat == 1:
                self.init = as_date(value)
                return self
            if nm == "dates" and getattr(value, "obj_kind", None) == "dates":
                t = value.time
                if t.size != self.nobs or not np.array_equal(t, t[0] + np.arange(t.size)):
                    _unsupported("ds.dates = a dates object that is not consecutive or does not match the number of periods")
                self.init = Date(value.freq, int(t[0]))
                self._box = [value]                     # the object itself
                return self
            if nm in ("data", "name", "tex", "ops"):
                _fail(f"dseries::subsasgn: You cannot overwrite {nm} member!")
            if nm in ("init", "dates", "last", "nobs", "vobs", "freq", "tags") or nm in _METHODS:
                _unsupported(f"an assignment to the member '{nm}'")
            if not isinstance(value, DSeries):
                _fail("dseries::subsasgn: Can only assign dseries object.")
            if value.vobs != 1:
                _unsupported("ds.name = a series with several variables")
            return self._set_variables([nm], value, getattr(interp, "rhs_held", True))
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
            part = out._cols(out.data[:, cols], cols, out.init)
            part.tags = {}                            # subsasgn.m assigns into an extract of the variables
            return _merge(self, part)
        self.data = out.data                          # ds(dates) = ...: in place
        return self

    def _set_variables(self, names, value, held):
        """``ds{'v', ...} = value`` and ``ds.v = value``.  subsasgn.m gives the series on the right-hand side the names on the left
        in place, so that a series of the user (``held``) is renamed too."""
        if names != value.names:
            tex = [value.tex[j] if nm == value.names[j] else self.tex[self.names.index(nm)] if nm in self.names else name2tex(nm)
                   for j, nm in enumerate(names)]
            if held and dynare_bug("dseries-assignment-renames-source", _replicate()):
                value.names, value.tex = list(names), tex
            else:
                value = DSeries(value.data, names, value.init, tex, value.tags)
        if self.vobs == 0 or self.nobs == 0:
            return value                        # subsasgn.m: an empty series becomes the right-hand side itself
        return _merge(self, value)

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
            "ygrowth", "qgrowth", "mgrowth", "round", "flip", "center", "detrend", "chain", "remove", "pop", "insert", "struct"}

_CMP = {"==": ("eq", np.equal), "~=": ("ne", np.not_equal), "!=": ("ne", np.not_equal), "<": ("lt", np.less),
        ">": ("gt", np.greater), "<=": ("le", np.less_equal), ">=": ("ge", np.greater_equal)}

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


def _stop_without_common_date(a: DSeries, b: DSeries, advice=""):
    """align_.m stops where two series have no date in common (``insert``, ``+``, ``-``, ``*``, ``/``), and so does pydyn (ruling of 30 December
    2026).  ``[a, b]`` and ``merge`` fill with NaN in both."""
    if b.init - a.init >= a.nobs or a.init - b.init >= b.nobs:
        x, y = (f"{s.init} to {s.init + (s.nobs - 1)}" if s.nobs else "no dates" for s in (a, b))
        _fail(f"dseries::align: 'o' and 'p' dseries object must have at least one common date! The first covers {x}, the second {y}.{advice}")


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
    out = DSeries(out, lead.names, first, lead.tex)
    return a._share(out, first) if lead is a else out


def _merge(o: DSeries, p: DSeries):
    """Dynare's ``merge(o, p, true)`` (legacy form): the union of the samples, the names sorted and unique (``unique(...,
    'last')``), the variables of ``p`` winning, NaN outside the sample of the series that supplies the variable."""
    if o.vobs == 0 or o.nobs == 0:
        return p.copy()
    if p.vobs == 0 or p.nobs == 0:
        return o.copy()
    first, A, B = _align(o, p)
    tags = _merge_tags(o, p)
    cols, tex = {}, {}
    for j, nm in enumerate(o.names):
        cols[nm], tex[nm] = A[:, j], o.tex[j]
    for j, nm in enumerate(p.names):
        cols[nm], tex[nm] = B[:, j], p.tex[j]
    names = sorted(cols)
    where = {nm: j for j, nm in enumerate(o.names + p.names)}                 # the last occurrence
    return DSeries(np.column_stack([cols[n] for n in names]), names, first, [tex[n] for n in names],
                   _take(tags, [where[n] for n in names]))


def _merge_tags(o, p):
    """merge.m's tags over the variables of ``o`` then ``p``, each tag by its name.  Dynare takes the tag that each side
    holds at the tag's position in the sorted union of the names instead."""
    out, wrong, stops = {}, {}, None
    for i, k in enumerate(sorted(set(o.tags) | set(p.tags))):
        out[k] = wrong[k] = o.tags.get(k, [None] * o.vobs) + p.tags.get(k, [None] * p.vobs)
        if k in o.tags and k in p.tags:
            ko, kp = list(o.tags), list(p.tags)
            if i < len(ko) and i < len(kp):
                wrong[k] = o.tags[ko[i]] + p.tags[kp[i]]
            elif stops is None:
                stops = f"index ({i + 1}): out of bound (Dynare's merge.m, tags)"
    if (stops or any(not _same_tags(out[k], wrong[k]) for k in out)) and \
            dynare_bug("dseries-merge-tags", _replicate()):
        if stops:
            _fail(stops)
        return wrong
    return out


def _hcat_tags(b, c):
    """horzcat.m's tags.  For a tag that both series have Dynare repeats the values of the first one."""
    out, wrong = {}, {}
    for k in sorted(set(b.tags) | set(c.tags)):
        out[k] = wrong[k] = b.tags.get(k, [None] * b.vobs) + c.tags.get(k, [None] * c.vobs)
        if k in b.tags and k in c.tags:
            wrong[k] = b.tags[k] + b.tags[k]
    if any(not _same_tags(out[k], wrong[k]) for k in out) and dynare_bug("dseries-horzcat-tags", _replicate()):
        return wrong
    return out


def vcat(items):
    """``[a; b; ...]`` (dseries/vertcat.m): the same variables; each series starts where the one before it ends."""
    if not all(isinstance(s, DSeries) for s in items):
        _unsupported("concatenation of a series with a value that is not a series")
    out = items[0].copy()
    for s in items[1:]:
        if out.init.freq != s.init.freq:
            _fail("dseries::vertcat: Frequencies must be common!")
        if out.vobs != s.vobs:
            _fail("dseries::vertcat: Number of variables must be common!")
        if not all(n in s.names for n in out.names):
            _fail("dseries::vertcat: Variables must be common!")
        if str(s.init) != str(out.init + out.nobs):
            _unsupported("[a; b] where b does not start in the period after a ends (Dynare makes a series with a gap or "
                         "repeated periods)")
        out.init = out.init                             # dates of its own
        out.data = np.vstack([out.data, s.data[:, [s.names.index(n) for n in out.names]]])
    return out


def merge(o, p, *legacy):
    """``merge(a, b)`` (dseries/merge.m): the variables of both; for a variable in both, the value of ``b`` where it has
    one and of ``a`` elsewhere."""
    if not (isinstance(o, DSeries) and isinstance(p, DSeries)):
        _fail("dseries::merge: Both inputs must be dseries objects!")
    if legacy:
        _unsupported("merge with a third argument")
    if o.nobs == 0 or o.vobs == 0:
        return p
    if p.nobs == 0 or p.vobs == 0:
        return o
    if o.init.freq != p.init.freq:
        _fail("dseries::merge: Cannot merge dseries objects (frequencies are different)!")
    out = _merge(o, p)
    first, A, B = _align(o, p)
    for j, nm in enumerate(p.names):
        if nm in o.names:
            k = out.names.index(nm)
            out.data[:, k] = np.where(np.isnan(B[:, j]), A[:, o.names.index(nm)], B[:, j])
    return out


def _isequal(o, *args):
    if len(args) != 1:
        _fail("dseries::isequal: I need exactly two input arguments!")
    p = args[0]
    if not isinstance(p, DSeries) or not isinstance(o, DSeries):
        _fail("dseries::isequal: Both input arguments must be dseries objects!")
    if o.nobs != p.nobs or o.vobs != p.vobs or o.init.freq != p.init.freq or str(o.init) != str(p.init):
        return np.bool_(False)
    for a, b, what in ((o.names, p.names, "variables"), (o.tex, p.tex, "tex names")):
        if a != b:
            warnings.warn(f"dseries::isequal: Both input arguments do not have the same {what}!")
    return np.bool_(np.array_equal(o.data, p.data))


def _subsample(o, *args):
    """``subsample(a, first, last)`` (dseries/subsample.m)."""
    if len(args) > 2:
        _fail("function takes 1 to 3 arguments")
    if not args:
        return o.copy()
    ends = []
    for d in args:
        if isinstance(d, str) and Date.is_date(d):
            d = Date.parse(d)
        else:
            ds = dates_of(d)
            if ds is None or len(ds) != 1:
                _fail("the arguments to subsample must be dates")
            d = ds[0]
        if d.freq != o.init.freq:
            _fail("dseries::subsample: frequencies differ")
        ends.append(d)
    first, last = ends[0], ends[-1]
    if last < first:
        _fail("the second date must be greater than or equal to the first date")
    if first < o.init:
        _fail(f"the first argument must be greater than or equal to {o.init}")
    if last > o.init + (o.nobs - 1):
        _fail(f"the second argument must be less than or equal to {o.init + (o.nobs - 1)}")
    return o._with(o.data[first - o.init:last - o.init + 1].copy(), first)


def hcat(items):
    """``[a, b, ...]`` for series: the names must differ; the samples are aligned (NaN where a series is missing)."""
    several = len(items) > 1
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
        out = out._share(DSeries(np.hstack([A, B]), out.names + s.names, first, out.tex + s.tex, _hcat_tags(out, s)), first)
    if several and any(out is s for s in items):      # horzcat.m copies; [ds] alone is ds itself
        out = out.copy()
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
        return ds._with(d - _STATS["nanmean"](ds))        # utilities/general/demean.m: x - nanmean(x)
    x = np.ones((ds.nobs, int(m) + 1))
    x[:, 1:] = np.cumprod(np.tile(np.arange(1.0, ds.nobs + 1)[:, None], (1, int(m))), axis=1)
    return ds._with(d - x @ np.linalg.lstsq(x, d, rcond=None)[0])


def _hptrend_data(ds, lam, what):
    """matlab/dseries/src/utilities/missing/sample_hp_filter/sample_hp_filter.m."""
    from .moments import hp_filter
    s = 1600.0 if lam is None else _number(lam, what)
    if lam is not None and s <= 0:
        _fail(f"dseries::{what}: Lambda must be a positive integer!")
    n = ds.nobs
    if n < 4:
        _unsupported(f"the method '{what}' with fewer than four periods")
    return hp_filter(ds.data, s)[0]             # the band solver of Octave's D \ y, bit for bit; no n x n matrix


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
            _fail(f"dseries::{name}: I cannot compute it from data of this frequency!")
        out = np.full_like(ds.data, np.nan)
        with np.errstate(all="ignore"):
            out[k:] = ds.data[k:] / ds.data[:-k] - 1 if growth else ds.data[k:] - ds.data[:-k]
        return ds._with(out)

    def g(ds):
        if kind != "y" or ds.init.freq not in (52, 365):
            return f(ds)
        now, before = _previous_year(ds)
        out = np.full_like(ds.data, np.nan)
        with np.errstate(all="ignore"):
            out[now] = ds.data[now] / ds.data[before] - 1 if growth else ds.data[now] - ds.data[before]
        return ds._with(out)
    return g


def _previous_year(ds):
    """dseries/utilities/misc/sameperiodpreviousyear.m for weekly and daily series: the rows that have a period one year
    before them in the sample, and the rows of those periods."""
    import datetime as dt
    now, before = [], []
    for i, d in enumerate(ds.dates_list()):
        if d.freq == 52:
            y = d.year - 1
            p = 52 + (dt.date(y, 12, 28).isocalendar()[1] == 53) if y >= 1 else 52
            k = i - p if d.subperiod <= p else -1
        else:
            day = d.to_datetime()
            k = -1 if (day.month, day.day) == (2, 29) else i - (day - day.replace(year=day.year - 1)).days
        if k >= 0:
            now.append(i)
            before.append(k)
    return now, before


def _other(ds, p, what):
    if not isinstance(p, DSeries):
        _fail(f"dseries::{what}: the argument must be a dseries object")
    if ds.vobs != p.vobs:
        _fail(f"dseries::{what}: dseries objects must have the same number of variables!")
    if ds.init.freq != p.init.freq:
        _fail(f"dseries::{what}: dseries objects must have common frequencies!")
    return p


def _chain(ds, p):
    """dseries/chain_.m."""
    _other(ds, p, "chain")
    last = ds.init + (ds.nobs - 1)
    if last < p.init:
        _fail(f"dseries::chain: The last date in first dseries object ({last}) must not preceed the first date in the second "
              f"dseries object ({p.init})!")
    if np.isnan(ds.data).any() or np.isnan(p.data).any():
        _fail("invalid conversion from NaN to logical")               # all(~p.data) & all(~o.data)
    zero = np.all(p.data == 0, axis=0) & np.all(ds.data == 0, axis=0)
    k = last - p.init
    data = ds.data
    if k < p.nobs - 1:
        with np.errstate(all="ignore"):
            growth = np.cumprod(p.data[k + 1:] / p.data[k:-1], axis=0)
            data = np.vstack([data, growth * data[-1]])
    else:
        data = data.copy()
    data[:, zero] = 0
    return ds._with(data, ds.init)                      # dates of its own


def _backcast(ds, p, diff=False):
    """dseries/backcast_.m."""
    _other(ds, p, "backcast")
    if ds.init > p.init + (p.nobs - 1):
        _fail(f"The first period ({ds.init}) in the first dseries object cannot be posterior to the last period "
              f"({p.init + (p.nobs - 1)}) in the second object: the dseries objects have to overlap.")
    if ds.init <= p.init:
        _fail(f"The first period ({p.init}) in the second dseries object does not preceed the first period ({ds.init}) in "
              "the first object: cannot backcast the first dseries object.")
    k = ds.init - p.init
    first = ds.data[0]
    if not np.array_equal(first, np.full(ds.vobs, first[0]), equal_nan=True) and \
            dynare_bug("dseries-backcast-first-variable", _replicate()):
        first = first[0]                                          # backcast_.m: o.data(1)
    a, b = p.data[1:k + 1], p.data[:k]
    with np.errstate(all="ignore"):
        if np.all(np.asarray(diff)):
            back = first - np.cumsum((a - b)[::-1], axis=0)[::-1]
        else:
            back = first / np.cumprod((a / b)[::-1], axis=0)[::-1]
    return ds._with(np.vstack([back, ds.data]), p.init)


def _insert(ds, p, position):
    """dseries/insert.m: variable ``i`` of ``p`` (after sorting the positions) goes before column ``position(i)`` of this
    series.  Only as many variables of ``p`` are inserted as there are positions."""
    if not isinstance(p, DSeries):
        _fail("dseries::insert: the second argument must be a dseries object")
    common = [n for n in ds.names if n in p.names]
    if common:
        _fail(f"dseries::insert: Variable(s) {', '.join(common)} already exist in dseries object!")
    if ds.init.freq != p.init.freq:
        _fail("dseries::insert: dseries objects must have common frequencies!")
    _stop_without_common_date(ds, p, " Use [a, b], which fills the missing periods with NaN and puts the new variables last, or extend one of the "
                                     "samples first.")
    pos = np.asarray(position, float).ravel()
    if pos.size > p.vobs or np.any(pos != np.floor(pos)) or np.any(pos < 1):
        _fail("dseries::insert: index out of bound")
    order = np.argsort(pos, kind="stable")
    first, A, B = _align(ds, p)
    names, tex = list(ds.names), list(ds.tex)
    keys = list(ds.tags) + sorted(set(p.tags) - set(ds.tags))
    tags = {k: list(ds.tags.get(k, [None] * ds.vobs)) for k in keys}
    cols = [A[:, j] for j in range(ds.vobs)]
    for i, j in enumerate(order):
        at = int(pos[j]) + i - 1
        if at > len(cols):
            _fail("dseries::insert: index out of bound")
        # at == len(cols): Dynare appends by the variable's operation history and tags, and stops without them; pydyn keeps
        # no history and inserts (docs/DYNARE_BUGS.md, dseries-insert-at-end-stops)
        cols.insert(at, B[:, i if pos.size == 1 else j])
        k = i if pos.size == 1 else int(j)
        names.insert(at, p.names[k])
        tex.insert(at, p.tex[k])
        for t in keys:
            tags[t].insert(at, p.tags.get(t, [None] * p.vobs)[k])
    return DSeries(np.column_stack(cols), names, first, tex, tags)


def _baxter_king(ds, high=None, low=None, k=None):
    """dseries/baxter_king_filter_.m.  The arguments are checked only where Dynare checks them."""
    def empty(v):
        return v is None or (isinstance(v, np.ndarray) and v.size == 0)

    def value(v):
        return _number(v, "baxter_king_filter")
    if empty(k):
        k = 12.0
        if empty(low):
            low = 32.0
            if empty(high):
                high = 6.0
            elif value(high) < 2:
                _fail("dseries::baxter_king_filter: Second argument must be greater than 2!")
            elif value(high) > value(low):
                _fail("dseries::baxter_king_filter: Second argument must be smaller than the third argument!")
    if empty(high) or empty(low):
        _fail("dseries::baxter_king_filter: the periods are empty")
    high, low, k = value(high), value(low), value(k)
    if k != int(k) or k < 1:
        _fail("dseries::baxter_king_filter: the number of lags must be a positive integer")
    k = int(k)
    if ds.nobs < 2 * k + 1:
        _fail("dseries::baxter_king_filter: the series is too short for this number of lags")
    hf, lf = 2.0 * np.pi / high, 2.0 * np.pi / low
    lags = np.arange(1.0, k + 1)
    w = np.concatenate([[(hf - lf) / np.pi], (np.sin(lags * hf) - np.sin(lags * lf)) / (lags * np.pi)])
    w = w + ((1.0 if low > 1000 else 0.0) - (w[0] + 2 * np.sum(w[1:]))) / (2 * k + 1)
    w = np.concatenate([w[:0:-1], w])
    out = np.vstack([w @ ds.data[t - k:t + k + 1] for t in range(k, ds.nobs - k)])
    return ds._with(out, ds.init + k)


def _one_sided(y, lam, x0=None):
    """matlab/one_sided_hp_filter.m: the trend."""
    n = y.shape[0]
    if n < 2 and x0 is None:
        _fail("dseries::onesidedhp: the filter needs two periods")
    F, H = np.array([[2.0, -1.0], [1.0, 0.0]]), np.array([[1.0, 0.0]])
    Q = np.array([[1.0 / lam, 0.0], [0.0, 0.0]])
    trend = np.full(y.shape, np.nan)
    with np.errstate(all="ignore"):
        for j in range(y.shape[1]):
            x = np.array([[2 * y[0, j] - y[1, j]], [3 * y[0, j] - 2 * y[1, j]]]) if x0 is None else x0[:, [j]]
            P = 1e5 * np.eye(2)
            for t in range(n):
                S = H @ P @ H.T + 1.0
                K = F @ P @ H.T / S
                x = F @ x + K * (y[t, j] - H @ x)
                T = F - K @ H
                P = T @ P @ T.T + Q + K @ K.T
                trend[t, j] = x[1, 0]
    return trend


def _lambda(lam, what):
    if lam is None or (isinstance(lam, np.ndarray) and lam.size == 0):
        return None
    if _number(lam, what) <= 0:
        _fail(f"dseries::{what}: Lambda must be a positive integer!")
    return _number(lam, what)


def _hp_start(ds, s, what):
    """The first state of the one-sided filter from the two-sided trend h.  The state is (trend(t|t-1), trend(t-1)), so the
    start is (h1, 2*h1 - h2); Dynare gives (h1, h2)."""
    h = _hptrend_data(ds, None if s is None else _F(s), what)[:2]
    return np.vstack([h[0], 2 * h[0] - h[1]]), h


def _onesidedhptrend(ds, lam=None, init=None):
    s = _lambda(lam, "onesidedhptrend")
    x0 = None
    if init is not None:
        if not (isinstance(init, str) and init == "hpfilter"):
            _fail("dseries::onesidedhpcycle: Unknown option!")        # onesidedhptrend.m's own message
        # onesidedhptrend.m passes the option to onesidedhptrend_.m, which does not take it
        if dynare_bug("dseries-onesided-hp-parameter-stops", _replicate()):
            _fail("onesidedhptrend_: function called with too many inputs")
        x0 = _hp_start(ds, s, "onesidedhptrend")[0]
    return ds._with(_one_sided(ds.data, 1600.0 if s is None else s, x0))


def _onesidedhpcycle(ds, lam=None, init=None):
    s = _lambda(lam, "onesidedhpcycle")
    x0 = None
    if init is not None:
        if not (isinstance(init, str) and init == "hpfilter"):
            _fail("dseries::onesidedhpcycle: Unknown option!")
        x0, h = _hp_start(ds, s, "onesidedhpcycle")
        if not np.array_equal(x0, h) and dynare_bug("dseries-onesided-hp-start", _replicate()):
            x0 = h
    return ds._with(ds.data - _one_sided(ds.data, 1600.0 if s is None else s, x0))


def _tag(ds, *args):
    """dseries/tag.m: ``tag(a)`` creates the tag ``a``; ``tag(a, variable, value)`` sets it.  The series itself changes."""
    if not args or not isinstance(args[0], str):
        _fail("dseries::tag: the tag name must be a string")
    a = args[0]
    if len(args) == 1:
        if a not in ds.tags:
            ds.tags[a] = [None] * ds.vobs
        return ds
    if len(args) != 3:
        _fail("'c' undefined" if len(args) == 2 else "Invalid call to tag")
    if a not in ds.tags:
        _fail(f"dseries::tag: Tag name {a} is unknown!")
    if not (isinstance(args[1], str) and args[1] in ds.names):
        _fail(f"dseries::tag: Variable {args[1]} is unknown!")
    value = args[2]
    if isinstance(value, np.ndarray):
        value = None if value.size == 0 else value.copy()
    ds.tags[a][ds.names.index(args[1])] = value
    return ds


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
           **{k + ("growth" if g else "diff"): _change(k, g) for k in "yhqmd" for g in (False, True) if k != "d" or g},
           "flip": lambda ds: ds._with(ds.data[::-1].copy()), "chain": _chain, "backcast": _backcast, "baxter_king_filter": _baxter_king,
           "onesidedhptrend": _onesidedhptrend, "onesidedhpcycle": _onesidedhpcycle, "insert": _insert}
#: methods with no trailing-underscore form: they give numbers, or a new series
_STATS = {"isnan": lambda ds: np.isnan(ds.data), "isinf": lambda ds: np.isinf(ds.data),
          "isreal": lambda ds: np.bool_(True), "subsample": _subsample,
          "mean": _mean, "std": _std, "nanmean": _skip_nan(_mean), "nanstd": _skip_nan(_std),
          "exist": lambda ds, n: np.bool_(n in ds.names), "isempty": lambda ds: np.bool_(ds.data.size == 0),
          "copy": lambda ds: ds.copy()}


class _Method:
    """``ts.save`` before its arguments: ``ts.save('name', 'mat')``."""

    def __init__(self, ds, name):
        self.ds, self.name = ds, name
        self.ml_autocall = self.ml_property = name != "save"

    def ml_index(self, args, brace=False):
        if self.name == "tag":
            return _tag(self.ds, *args)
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
            self.ds.data, self.ds.names, self.ds.tex = out.data, out.names, out.tex
            if out._box is not self.ds._box:
                self.ds.init = out.init
            self.ds.tags = out.tags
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
    init, box = Date(1, 1), [None]
    if len(args) > 1 and not (isinstance(args[1], np.ndarray) and args[1].size == 0):
        b = args[1]
        if getattr(b, "obj_kind", None) == "dates" and b.ndat > 1:        # a range of dates: consecutive, as long as the data
            t = b.time
            if not np.array_equal(t, t[0] + np.arange(t.size)) or data.shape[0] not in (1, t.size):
                _unsupported("a range of dates that is not consecutive, or whose length does not match the data")
            if data.shape[0] == 1:
                data = np.repeat(data, t.size, axis=0)
            init, box = Date(b.freq, int(t[0])), [b]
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
    out = DSeries(data, names, init, tex)
    out._box = box
    return out
