# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""+equation/evaluate.m: the right-hand side of equations of the model evaluated on the data of a dseries, stored as the
left-hand variable.

Dynare builds a MATLAB string (dseries of the range, parameter values with 16 digits, unknown variables replaced by 0) and
runs it.  pydyn builds the same string and evaluates it with the operations a dseries has: ``+ - * / ^``, ``exp``, ``log``,
``abs``, ``diff``, lags and leads.  Every series of the expression covers the same range, so a series is an array here; a lag
or a lead is taken inside the range, as ``ds(range).x(-1)`` does in Dynare (its first value is NaN)."""
from __future__ import annotations

import json as _json
import math
import re

import numpy as np
from scipy import special

from ..dseries import DSeries, dates_of
from ..matlab import Cell, MatlabError, Struct, farr
from . import numerics
from .cherry import _drop_residual, _in_equation, _num, _plain, _strings, _struct
from ..dynare_bugs import dynare_bug
from .context import Context
from .parse import assign, get_equations_by_tags, period

_TOKENS = re.compile(r"(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)|([A-Za-z_]\w*)|(.)", re.S)
# the functions a number has in Octave and a dseries does not
_SCALAR_ONLY = {"sqrt": math.sqrt, "sign": np.sign, "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin,
                "acos": math.acos, "atan": math.atan, "erf": math.erf, "min": min, "max": max,
                "normcdf": lambda x, m=0.0, s=1.0: 0.5 * special.erfc((m - x) / (s * math.sqrt(2.0))),
                "normpdf": lambda x, m=0.0, s=1.0: math.exp(-0.5 * ((x - m) / s) ** 2) / (math.sqrt(2 * math.pi) * s)}
_EMPTY = object()                                     # diff() of a number is [] in Octave


class _Series:
    def __init__(self, data):
        self.data = data


class _Expression:
    """A recursive descent over the string that Dynare gives to eval."""

    def __init__(self, text, data):
        self.text, self.data = text, data
        self.tokens = [m for m in (t.group(0) for t in _TOKENS.finditer(text)) if not m.isspace()]
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, expected=None):
        tok = self.peek()
        if tok is None or (expected is not None and tok != expected):
            raise MatlabError(f"parse error in '{self.text}'")
        self.i += 1
        return tok

    def value(self):
        v = self.sum()
        if self.peek() is not None:
            raise MatlabError(f"parse error in '{self.text}'")
        return v

    def sum(self):
        v = self.product()
        while self.peek() in ("+", "-"):
            v = _binary(self.take(), v, self.product())
        return v

    def product(self):
        v = self.signed()
        while self.peek() in ("*", "/"):
            v = _binary(self.take(), v, self.signed())
        return v

    def signed(self):
        if self.peek() in ("+", "-"):
            op = self.take()
            v = self.signed()
            if op == "+":
                return v
            if v is _EMPTY:
                return v
            return _Series(-v.data) if isinstance(v, _Series) else -v
        return self.power()

    def power(self):
        v = self.postfix()
        while self.peek() == "^":                       # left associative; a sign may follow the operator
            self.take()
            sign = 1
            while self.peek() in ("+", "-"):
                sign = -sign if self.take() == "-" else sign
            e = self.postfix()
            if sign < 0:
                e = _Series(-e.data) if isinstance(e, _Series) else -e
            v = _binary("^", v, e)
        return v

    def postfix(self):
        v = self.atom()
        while self.peek() == "(":                        # lag or lead of a series
            self.take()
            sign = 1
            while self.peek() in ("+", "-"):
                sign = -sign if self.take() == "-" else sign
            k = sign * int(float(self.take()))
            self.take(")")
            if not isinstance(v, _Series):
                raise MatlabError(f"index ({k}): out of bound; a number cannot be lagged (an unknown variable with a lag "
                                  "of more than one digit, or an unknown exogenous variable with a lag)")
            v = _Series(_shift(v.data, k))
        return v

    def atom(self):
        tok = self.take()
        if tok == "(":
            v = self.sum()
            self.take(")")
            return v
        if tok[0].isdigit() or (tok[0] == "." and len(tok) > 1):
            return float(tok)
        if tok == "ds":                                  # ds(range).name, or ds.name
            if self.peek() == "(":
                self.take("("), self.take("range"), self.take(")")
            self.take(".")
            return _Series(self.data[self.take()])
        if not (tok[0].isalpha() or tok[0] == "_"):
            raise MatlabError(f"parse error in '{self.text}'")
        if tok in self.data.params:
            return self.data.params[tok]
        args = []
        self.take("(")
        args.append(self.sum())
        while self.peek() == ",":
            self.take()
            args.append(self.sum())
        self.take(")")
        return _call(tok, args)


class _Data(dict):
    params: dict


def _shift(x, k):
    """``x(k)``: lag for a negative k."""
    out = np.full_like(x, np.nan)
    n = len(x)
    if abs(k) < n:
        if k <= 0:
            out[-k:] = x[:n + k]
        else:
            out[:n - k] = x[k:]
    return out


def _binary(op, a, b):
    if a is _EMPTY or b is _EMPTY:
        raise MatlabError("nonconformant arguments (diff of a number is empty)")
    series = isinstance(a, _Series) or isinstance(b, _Series)
    if op == "^" and isinstance(b, _Series) and not isinstance(a, _Series):
        raise MatlabError("Wrong calling sequence!")                    # dseries/mpower.m
    x = a.data if isinstance(a, _Series) else a
    y = b.data if isinstance(b, _Series) else b
    with np.errstate(all="ignore"):
        if op == "+":
            r = x + y
        elif op == "-":
            r = x - y
        elif op == "*":
            r = x * y
        elif op == "/":
            r = np.divide(x, y)
        else:
            xs, ys = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
            r = np.array([_pow(u, v) for u, v in zip(xs.ravel(), ys.ravel())]).reshape(xs.shape)
    return _Series(np.asarray(r, float)) if series else float(r)


def _pow(u, v):
    try:
        return math.pow(u, v)
    except OverflowError:
        return math.inf if u > 0 or v % 2 == 0 else -math.inf
    except ValueError:
        if u == 0:
            return math.inf
        raise MatlabError("a negative number to a non-integer power gives complex values, which pydyn does not store") \
            from None


def _call(name, args):
    if name in ("exp", "log", "abs", "diff"):
        if len(args) != 1 or args[0] is _EMPTY:
            raise MatlabError(f"Invalid call to {name}")
        a = args[0]
        if name == "diff":
            if not isinstance(a, _Series):
                return _EMPTY
            return _Series(a.data - _shift(a.data, -1))
        x = np.atleast_1d(a.data if isinstance(a, _Series) else a)
        if name == "log" and np.any(x < 0):
            raise MatlabError("log of a negative number gives complex values, which pydyn does not store")
        with np.errstate(all="ignore"):
            r = np.abs(x) if name == "abs" else np.asarray((numerics.exp if name == "exp" else numerics.log)(x), float)
        return _Series(r) if isinstance(a, _Series) else float(r[0])
    if name in _SCALAR_ONLY:
        if any(isinstance(a, _Series) or a is _EMPTY for a in args):
            raise MatlabError(f"{name}: not defined for object")          # dseries has no such method
        return float(_SCALAR_ONLY[name](*args))
    raise MatlabError(f"'{name}' undefined")


def evaluate(ws, ds, eqtags, firstperiod=None, lastperiod=None, json=None):
    """Evaluate the equations ``eqtags`` (a name or a list of names) on the periods ``firstperiod`` to ``lastperiod`` (by
    default those of ``ds``) with the current parameter values.  Returns (ds, json): the data with the left-hand variables
    set, and the JSON structure of the model.

    The left-hand side may be x, log(x), diff(x), diff(log(x)), diff(diff(x)) or diff(diff(log(x))).  As in Dynare,
    ``diff(x)`` is cumulated over the range, while the other differences start each period from the data given (one period
    ahead).  Variables that ``ds`` does not have are zero."""
    if isinstance(eqtags, str):
        eqtags = [eqtags]
    if not isinstance(ds, DSeries):
        raise MatlabError("equation.evaluate: the first argument must be a dseries")
    firstperiod, lastperiod = (None if d is None else dates_of(d)[0] for d in (firstperiod, lastperiod))
    ws.pull()
    context = Context(ws)
    M = ws.load_partitions()
    model = ws.model
    first = ds.init if firstperiod is None else firstperiod
    last = ds.init + (ds.nobs - 1) if lastperiod is None else lastperiod
    if json is None:
        json = _json.loads((model.json_dir / "modfile-original.json").read_text(encoding="utf-8"))
    equations = json["model"]
    equations = [equations] if isinstance(equations, dict) else list(equations)
    values = np.asarray(farr(M["params"]), float).ravel()
    ep = M.get("exo_partitions")
    if isinstance(ep, Struct) and "used" in ep:
        simulation = {n for n, u in zip(model.exo_names, ep["used"].items) if str(u).lower() != "estimationonly"}
    else:
        simulation = set(model.exo_names)
    for tag in eqtags:
        entry = get_equations_by_tags(equations, "name", tag)[0]
        LHS, RHS = entry["lhs"], entry["rhs"]
        pnames, enames, xnames = _in_equation(model, LHS, RHS)
        transform, lhs = [], LHS
        if LHS not in enames:
            variable = [v for v in re.split(r"[-+*/^)]|(?:exp|log|sqrt|abs|sign|sin|cos|tan|asin|acos|atan|min|max|"
                                            r"normcdf|normpdf|erf|diff|adl)\(", LHS) if v]
            if len(variable) != 1:
                raise MatlabError(f"It is not possible to have an expression with more than one variable on the LHS "
                                  f"({LHS}).")
            v = variable[0]
            forms = {f"log({v})": ["exp"], f"diff({v})": ["cumsum"], f"diff(log({v}))": ["cumsum", "exp"],
                     f"diff(diff({v}))": ["cumsum", "cumsum"], f"diff(diff(log({v})))": ["cumsum", "cumsum", "exp"]}
            if LHS not in forms:
                raise MatlabError(f"Cannot proceed with provided LHS ({LHS} in {tag})")
            transform, lhs = forms[LHS], v
        if re.search(rf"\b{re.escape(lhs)}\b", RHS):
            raise MatlabError(f"RHS cannot contain LHS variable ({lhs} in {tag})")
        for n in enames:
            if n in ds.names:
                RHS = re.sub(rf"\b{n}\b", f"ds(range).{n}", RHS)
            else:                                        # zero, lag included (a one-digit lag, as Dynare's pattern)
                RHS = re.sub(rf"\b(?:{n}\(-*\d\)|{n}(?!\w))", "0", RHS)
        for n in xnames:
            if n in simulation:
                RHS = re.sub(rf"\b{n}\b", f"ds(range).{n}" if n in ds.names else "0", RHS)
            else:
                right, text = _drop_residual(RHS, n), re.sub(rf" *\+ *{n}", "", RHS)  # Dynare: text, no word boundaries
                replicate = context.replicate_bugs
                if right.replace(" ", "") != text.replace(" ", ""):
                    replicate = dynare_bug("residual-removed-as-text", replicate, model)
                RHS = text if replicate else right
        sub = period(ds, first, last)
        # Dynare evaluates on the range alone; corrected: on enough of ds around it, then cut
        lags = [int(k) for k in re.findall(r"\(\s*-\s*(\d+)\s*\)", RHS)]
        leads = [int(k) for k in re.findall(r"\)\.?\w*\(\s*\+?\s*(\d+)\s*\)", RHS)]
        begin = max(ds.init, first - (sum(lags) + len(re.findall(r"\bdiff\(", RHS))))
        end = min(ds.init + (ds.nobs - 1), last + sum(leads))
        used, start = sub, 0
        if (begin < first or end > last) and not dynare_bug("evaluate-lags-cut", context.replicate_bugs, model):
            used, start = period(ds, begin, end), first - begin
        data = _Data({n: np.asarray(v, float) for n, v in zip(sub.names, used.data.T)})
        data.params = {p: float(_num(values[list(model.param_names).index(p)]).replace("Inf", "inf")) for p in pnames}
        tmp = _Expression(RHS, data).value()
        if not isinstance(tmp, _Series):
            raise MatlabError(f"dseries::subsasgn: the right-hand side of {tag} is not a time series")
        r = tmp.data[start:start + sub.nobs]
        n = len(r)
        if transform == ["exp"]:
            r = np.asarray(numerics.exp(r), float)
        elif transform:

            def at(t):
                """ds{lhs}(t).data"""
                k = t - ds.init
                if lhs not in ds.names:
                    raise MatlabError(f"dseries::subsref: variable {lhs} is not in the dseries")
                if k < 0:
                    raise MatlabError("dseries::subsref: Indices are out of bounds! Subsample cannot start before "
                                      f"{ds.init}.")
                if k >= ds.nobs:
                    raise MatlabError("dseries::subsref: Indices are out of bounds! Subsample cannot end after "
                                      f"{ds.init + (ds.nobs - 1)}.")
                return ds.data[k, ds.names.index(lhs)]

            if transform == ["cumsum"]:
                start = int(np.argmax(~np.isnan(r))) if not np.isnan(r).all() else 0
                out = r.copy()
                out[start:] = np.cumsum(r[start:])
                r = out + at(first - 1)
            elif transform == ["cumsum", "cumsum"]:
                r = np.array([2 * at(first + (t - 1)) - at(first + (t - 2)) + r[t] for t in range(n)])
            else:
                with np.errstate(all="ignore"):
                    logs = [np.array([numerics.log(np.array([at(first + (t - j))]))[0] for t in range(n)])
                            for j in range(1, len(transform))]
                    level = logs[0] if len(transform) == 2 else 2 * logs[0] - logs[1]
                    r = np.asarray(numerics.exp(level + r), float)
        ds = assign(ds, lhs, DSeries(np.asarray(r, float).reshape(-1, 1), [lhs], first))
    return ds, json


# ----------------------------------------------------------------------------- MATLAB lines
def matlab_evaluate(ws, args, nargout):
    from .host import dates
    if not 2 <= len(args) <= 5:
        raise MatlabError("This routine admits 2, 3, 4, or 5 input arguments.")
    ds, eqtags, *rest = args
    rest += [None] * (3 - len(rest))
    first, last, js = (None if a is None or (isinstance(a, np.ndarray) and a.size == 0) else a for a in rest)

    def one(d):
        return None if d is None else dates(d)[0]

    if not isinstance(eqtags, str):
        eqtags = _strings(eqtags, "equation.evaluate: the second argument must be a cell array of equation tags")
    out, js_out = evaluate(ws, ds, eqtags, one(first), one(last), None if js is None else _plain(js))
    return [out, _struct(js_out)] if nargout > 1 else [out]
