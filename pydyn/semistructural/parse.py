# This file is part of pydyn.
#
# It follows matlab/ols/{get_ast, getEquationsByTags, parse_ols_style_equation, handle_constant_eqs, common_parsing,
# put_in_sur_form}.m of Dynare 7.2 (Copyright (C) 2017-2025 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""From the preprocessor's syntax tree of an equation to the dependent variable and the regressors.

Series are :class:`pydyn.dseries.DSeries` (arithmetic aligns dates, NaN outside a sample; assigning to a variable of a
series merges as Dynare does, which sorts the names: a parameter met twice moves the columns into alphabetical order).

A term of the right-hand side that is a transformed variable (``diff(z)``, ``x/2``) is moved to the left-hand side.
Dynare drops the term's minus sign there (bug ``ols-term-sign-dropped``)."""
from __future__ import annotations

import json
import re
import warnings

import numpy as np

from .. import dseries as _ds
from ..dynare_bugs import dynare_bug
from ..dates import Date, DateError
from ..matlab import MatlabError, _num2str
from . import numerics as num

DSeries = _ds.DSeries


class DynareWarning(UserWarning):
    pass


def warn(msg):
    warnings.warn(msg, DynareWarning, stacklevel=3)


def empty():
    return DSeries(np.zeros((0, 0)), [], Date(1, 1))


def is_empty(s):
    return s.vobs == 0 or s.nobs == 0


def error(msg):
    raise MatlabError(msg)


# ------------------------------------------------------------------------------------------------- series helpers
def add(a, b):
    """``a + b`` of dseries, an empty operand giving the other (dseries/plus.m)."""
    if is_empty(a):
        return b
    if is_empty(b):
        return a
    return a.ml_binop("+", b, True)


def sub(a, b):
    if is_empty(b):
        return a
    if is_empty(a):
        return b.ml_unop("-")
    return a.ml_binop("-", b, True)


def scale(c, s):
    return DSeries(c * s.data, s.names, s.init)


def column(s, name):
    if name not in s.names:
        error(f"dseries::extract: Variable {name} is unknown in dseries object!")
    return DSeries(s.data[:, [s.names.index(name)]], [name], s.init)


def remove(s, name):
    j = s.names.index(name)
    return DSeries(np.delete(s.data, j, axis=1), s.names[:j] + s.names[j + 1:], s.init)


def assign(s, name, value):
    """``s.name = value``: dseries/subsasgn.m, a merge (the names of the result are sorted)."""
    return _ds._merge(s, DSeries(value.data, [name], value.init))


def hcat(a, b):
    """``[a b]`` (dseries/horzcat.m)."""
    if a.vobs == 0:
        return b
    if b.vobs == 0:
        return a
    return _ds.hcat([a, b])


def period(s, first, last):
    """``s(first:last)``."""
    if last < first:
        error("dseries::subsref: empty set of dates")
    n = (last - first) + 1
    return s.ml_index([_ds.DateArray([first + k for k in range(n)])])


def observed(s, last=False):
    """firstobservedperiod.m / lastobservedperiod.m: the first (last) period where every variable is not NaN."""
    rows = np.flatnonzero(~np.isnan(s.data).any(axis=1))
    if rows.size == 0:
        error("No overlapping non-NaN data points found in dseries.")
    return s.init + int(rows[-1 if last else 0])


# ------------------------------------------------------------------------------------------------- the syntax trees
def load_json(json_dir, which="modfile-original.json"):
    try:
        return json.loads((json_dir / which).read_text())
    except OSError:
        error(f"Could not find {json_dir / which}! Please use the json=compute option (see the Dynare invocation section in the "
              "reference manual).")


def get_equations_by_tags(eqs, tagname, tagvalue):
    """getEquationsByTags.m."""
    if not eqs or not isinstance(eqs, list):
        error("the first argument must be a cell array of structs")
    values = [tagvalue] if isinstance(tagvalue, str) else list(tagvalue)
    keep = []
    for v in values:
        for j, e in enumerate(eqs):
            if (e.get("tags") or {}).get(tagname) == v:
                if j not in keep:
                    keep.append(j)
                break
        else:
            warn(f"getEquationsByTags: no equation tag found by the name of '{v}'")
    if not keep:
        error("getEquationsByTags: no equations selected")
    return [eqs[j] for j in keep]


def get_ast(json_dir, eqtags):
    """get_ast.m: the syntax trees of the equations with the given tags (all of them when ``eqtags`` is empty)."""
    js = load_json(json_dir)
    ast = js.get("abstract_syntax_tree")
    if ast is None:
        error("The JSON output of the preprocessor has no abstract syntax tree")
    if isinstance(ast, dict):
        ast = [ast]
    model = js.get("model")
    for e in ast if isinstance(model, list) else ():
        if isinstance(e.get("number"), int) and 0 <= e["number"] < len(model):
            _numbers_as_written(e["AST"], model[e["number"]])
    if eqtags:
        ast = get_equations_by_tags(ast, "name", eqtags)
    return ast


def _numbers_as_written(tree, equation):
    """The syntax tree of the preprocessor's JSON output holds numbers to six significant digits (of the single precision
    value: NumConstNode::writeJsonAST); the text of the equation, printed from the same tree, has them in full.  The
    numbers of the tree and of the text are in the same order: each number node gets ``written``, the literal at its place."""
    text = f"{equation.get('lhs', '')} {equation.get('rhs', '')}"
    text = _LAG.sub(lambda m: m[0] if m[1] in _FUNCTIONS else m[1], text)      # x(-1): the lag is not a number of the tree
    literals = [float(x) for x in re.findall(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", text)]
    at, stack = 0, [tree]
    while stack:
        node = stack.pop()
        if node["node_type"] == "NumConstNode":
            shown = f"{float(node['value']):.6g}"
            for k in range(at, len(literals)):
                if f"{float(np.float32(literals[k])):.6g}" == shown:
                    node["written"], at = literals[k], k + 1
                    break
        stack.extend(node[k] for k in ("arg3", "arg2", "arg1", "arg") if isinstance(node.get(k), dict))


_LAG = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\(\s*[-+]?\d+\s*\)")
_FUNCTIONS = frozenset(("exp", "log", "ln", "log10", "sqrt", "cbrt", "abs", "sign", "sin", "cos", "tan", "asin", "acos", "atan",
                        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "erf", "erfc"))


def handle_constant_eqs(ast):
    """handle_constant_eqs.m: equations ``X = number;`` are left out."""
    if not ast:
        error("ast must be a cell")
    out = []
    for e in ast:
        t = e["AST"]
        if not (t["node_type"] == "BinaryOpNode" and t["op"] == "="):
            error("Expecting equation")
        if t["arg2"]["node_type"] == "NumConstNode":
            if t["arg1"]["node_type"] != "VariableNode":
                error("At the moment only handling Variable Nodes on LHS")
            continue
        out.append(e)
    return out


# ------------------------------------------------------------------------------------------------- one equation
def _value(node):
    return float(node["value"])


def print_node(node):
    t = node["node_type"]
    if t == "NumConstNode":
        return _num2str(_value(node))
    if t == "VariableNode":
        if node["type"] in ("endogenous", "exogenous") and node.get("lag", 0) != 0:
            return f"{node['name']}({_num2str(float(node['lag']))})"
        return node["name"]
    if t == "UnaryOpNode":
        return f"{node['op']}({print_node(node['arg'])})"
    if t == "BinaryOpNode":
        return f"({print_node(node['arg1'])}{node['op']}{print_node(node['arg2'])})"
    return t


class Parser:
    """parse_ols_style_equation.m for the series ``ds``; ``param_names`` / ``params`` are M_'s."""

    def __init__(self, ds, param_names, params, replicate_bugs=False, run=None):
        self.ds, self.param_names, self.params = ds, param_names, params
        self.replicate_bugs, self.run = replicate_bugs, run        # for dynare_bug()

    def fail(self, msg, line, node=None):
        if node is not None:
            error(f"\nERROR encountered parsing `{print_node(node)}` in equation on line {line}: {msg}")
        error(f"\nERROR encountered parsing of equation on line {line}: {msg}")

    def is_ols_var(self, node):
        if node["node_type"] == "VariableNode":
            return node["type"] == "endogenous" or (node["type"] == "exogenous" and node["name"] in self.ds.names)
        if node["node_type"] == "UnaryOpNode":
            return self.is_ols_var(node["arg"])
        return False

    def lag_is_zero(self, node):
        if node["node_type"] == "VariableNode":
            return node.get("lag", 0) == 0
        if node["node_type"] == "UnaryOpNode":
            return self.lag_is_zero(node["arg"])
        return False

    def constant(self, value, name):
        return DSeries(np.full((self.ds.nobs, 1), value), [name], self.ds.init)

    def number(self, node, moved=False):
        """The value of a number of an equation.  Dynare has the six digits of the JSON output, and five where the number is
        ``moved`` to the left hand side (str2double(num2str(value)))."""
        dyn = float(_num2str(_value(node))) if moved else _value(node)
        right = node.get("written", _value(node))
        if right != dyn and dynare_bug("ols-constant-rounded", self.replicate_bugs, self.run):
            return dyn
        return right

    def eval_node(self, node, line):
        ds, t = self.ds, node["node_type"]
        if t == "NumConstNode":
            return self.constant(self.number(node), "const")
        if t == "VariableNode":
            name = node["name"]
            if node["type"] == "endogenous" or (node["type"] == "exogenous" and name in ds.names):
                if name not in ds.names:
                    error(f"Variable {name} is not available in the database.")
                x, lag = column(ds, name), int(node.get("lag", 0))
                return x if lag == 0 else _ds._shift(x, float(abs(lag)), 1 if lag < 0 else -1)
            if node["type"] == "parameter":
                # Dynare: every parameter whose name contains this one (strfind)
                hits = [i for i, p in enumerate(self.param_names) if name in p]
                v = np.asarray(self.params, float)[hits]
                if not np.all(np.isfinite(v)):
                    self.fail(f"Value incorrectly set for parameter: {name}", line)
                if v.size != 1:
                    error(f"parse_ols_style_equation: parameter {name} is part of the name of another parameter "
                          "(Dynare takes the values of all of them)")
                return self.constant(float(v[0]), name)
            self.fail("unexpected variable type found", line, node)
        if t == "UnaryOpNode":
            x = self.eval_node(node["arg"], line)
            op, msg = node["op"], f"Error applying {node['op']}"
            if op == "uminus":
                out = DSeries(-x.data, x.names, x.init)
            elif op == "log":
                d = x.data.copy()
                d[d < 0] = np.nan
                out = DSeries(num.log(d).reshape(d.shape), x.names, x.init)
            elif op == "exp":
                out = DSeries(num.exp(x.data).reshape(x.data.shape), x.names, x.init)
            elif op == "diff":
                out = _ds._diff(x)
            elif op == "abs":
                out = DSeries(np.abs(x.data), x.names, x.init)
            else:                                   # no dseries method of this name
                self.fail(msg, line, node)
            if np.isinf(out.data).any():
                self.fail(msg, line, node)
            return out
        if t == "BinaryOpNode":
            a, b = self.eval_node(node["arg1"], line), self.eval_node(node["arg2"], line)
            op = node["op"]
            if op not in ("*", "/", "+", "-"):
                self.fail(f"got unexpected binary op {op}", line, node)
            out = a.ml_binop(op, b, True)
            if np.isinf(out.data).any():
                self.fail(f"Error applying {op}", line, node)
            return out
        self.fail(f"got unexpected node type {t}", line, node)

    def decompose(self, node, sign, out):
        t = node["node_type"]
        if t == "UnaryOpNode" and node["op"] == "uminus":
            self.decompose(node["arg"], -sign, out)
        elif t == "BinaryOpNode" and node["op"] in ("+", "-"):
            self.decompose(node["arg1"], sign, out)
            self.decompose(node["arg2"], sign if node["op"] == "+" else -sign, out)
        else:
            out.append((node, sign))
        return out

    def is_param_expr(self, node, line):
        t = node["node_type"]
        if t == "NumConstNode":
            return True
        if t == "VariableNode":
            return node["type"] == "parameter"
        if t == "UnaryOpNode":
            return False
        if t == "BinaryOpNode":
            tf = self.is_param_expr(node["arg1"], line) and self.is_param_expr(node["arg2"], line)
            if tf and node["op"] != "-":
                self.fail(f"got unexpected op {node['op']}", line, node)
            return tf
        self.fail(f"got unexpected type {t}", line, node)

    def contains_parameter(self, node, line):
        t = node["node_type"]
        if t == "NumConstNode":
            return False
        if t == "VariableNode":
            return node["type"] == "parameter"
        if t == "UnaryOpNode":
            return self.contains_parameter(node["arg"], line)
        if t == "BinaryOpNode":
            return self.contains_parameter(node["arg1"], line) or self.contains_parameter(node["arg2"], line)
        self.fail(f"got unexpected type {t}", line, node)

    def times_node(self, node, line):
        if self.is_param_expr(node["arg1"], line):
            pterms, x = self.decompose(node["arg1"], 1, []), self.eval_node(node["arg2"], line)
        elif self.is_param_expr(node["arg2"], line):
            pterms, x = self.decompose(node["arg2"], 1, []), self.eval_node(node["arg1"], line)
        else:
            self.fail("expecting (param expr)*(var expr)", line, node)
        names = []
        for n, _ in pterms:
            if n["node_type"] == "NumConstNode":
                names.append(_num2str(_value(n)))
            elif n["node_type"] == "VariableNode":
                names.append(n["name"])
            else:
                self.fail("unexpected type", line, node)
        if x.vobs != 1:
            error("dseries::rename: Cannot rename variables (wrong input types or wrong dimensions).")
        out = DSeries(x.data, [names[0]], x.init)
        for nm in names[1:]:
            out = hcat(out, DSeries(x.data[:, [0]], [nm], x.init))
        return out, pterms

    def parse(self, ast):
        """``[Y, lhssub, X, residual, fp, lp] = parse_ols_style_equation(ds, ast)``."""
        line, tree = ast.get("line", 0), ast["AST"]
        if not (tree["node_type"] == "BinaryOpNode" and tree["op"] == "="):
            self.fail("expecting equation with equal sign", line)
        lhs = tree["arg1"]
        if lhs["node_type"] not in ("VariableNode", "UnaryOpNode"):
            self.fail("expecting Variable or UnaryOp on LHS", line)
        if not self.is_ols_var(lhs) or not self.lag_is_zero(lhs):
            self.fail("the LHS of the equation must be an Variable or UnaryOp with lag == 0 that exists in the dataset", line)
        lhssub = empty()
        Y = self.eval_node(lhs, line)
        residual = ""
        X = empty()
        for node, sign in self.decompose(tree["arg2"], 1, []):
            Xtmp = empty()
            t = node["node_type"]
            if t == "VariableNode":
                name = node["name"]
                if node["type"] == "parameter":
                    Xtmp = self.constant(float(sign), name)
                elif node["type"] == "exogenous" and name not in self.ds.names:
                    if residual:
                        self.fail(f"only one residual allowed per equation; encountered {residual} & {name}", line)
                    residual = name
                elif node["type"] in ("endogenous", "exogenous"):
                    lhssub = add(lhssub, scale(sign, self.eval_node(node, line)))
                else:
                    self.fail("unexpected variable type found", line, node)
            elif t == "UnaryOpNode" or (t == "BinaryOpNode" and node["op"] == "/"):
                if t == "BinaryOpNode" and self.contains_parameter(node, line):
                    self.fail("unexpected node found", line, node)
                term = self.eval_node(node, line)
                if sign < 0 and not dynare_bug("ols-term-sign-dropped", self.replicate_bugs, self.run):
                    term = scale(-1, term)
                lhssub = add(lhssub, term)
            elif t == "BinaryOpNode" and node["op"] == "*":
                Xtmp, pterms = self.times_node(node, line)
                Xtmp = scale(sign, Xtmp)
                read = [n["name"] for n, _ in pterms if n["node_type"] == "VariableNode" and _str2double_reads(n["name"])]
                if read and dynare_bug("ols-parameter-named-i", self.replicate_bugs, self.run):
                    # Dynare goes on with complex or infinite data (or stops); pydyn's series are real: not reproduced
                    error(f"parse_ols_style_equation: Dynare 7.2 reads the parameter name '{read[0]}' on line {line} as a number "
                          "(str2double), and then returns complex or infinite estimates without an error, or stops.  pydyn does not "
                          "reproduce that: rename the parameter, or leave replicate_dynare_bugs out")
                if Xtmp.vobs > 1 or (Xtmp.vobs == 1 and _is_number(Xtmp.names[0])):
                    for n, psign in pterms:
                        if n["node_type"] == "NumConstNode":
                            pname = _num2str(_value(n))
                        else:
                            pname = n["name"]
                        if n["node_type"] == "NumConstNode":
                            lhssub = add(lhssub, scale(psign * self.number(n, moved=True), column(Xtmp, pname)))
                            Xtmp = remove(Xtmp, pname)
                        else:
                            Xtmp = assign(Xtmp, pname, scale(psign, column(Xtmp, pname)))
            else:
                self.fail("didn't expect to arrive here", line, node)
            for nm in reversed(list(Xtmp.names)):
                if nm in X.names:                    # a linear constraint: the regressors of one parameter are added
                    X = assign(X, nm, add(column(X, nm), column(Xtmp, nm)))
                    Xtmp = remove(Xtmp, nm)
            X = hcat(X, Xtmp)
        Y = sub(Y, lhssub)

        fp, lp = observed(Y), observed(Y, last=True)
        for s in (X, lhssub):
            if not is_empty(s):
                fp, lp = max(fp, observed(s)), min(lp, observed(s, last=True))
        sample = (ast.get("tags") or {}).get("sample")
        if sample:
            a, _, b = sample.partition(":")
            try:
                fsd, lsd = Date.parse(a), Date.parse(b)
            except DateError as exc:
                error(f"dates: {exc}")
            if fp > fsd:
                warn("The sample over which you want to estimate contains NaNs. Adjusting estimation range to begin on: " + str(fp))
            else:
                fp = fsd
            if lp < lsd:
                warn("The sample over which you want to estimate contains NaNs. Adjusting estimation range to end on: " + str(lp))
            else:
                lp = lsd
        Y = period(Y, fp, lp)
        if not is_empty(X):
            X = period(X, fp, lp)
            for nm in list(X.names):
                if np.all(column(X, nm).data == 0):
                    X = remove(X, nm)
        if not is_empty(lhssub):
            lhssub = period(lhssub, fp, lp)
        return Y, lhssub, X, residual, fp, lp


def _str2double_reads(name):
    """Whether Octave's ``str2double`` reads this identifier as a number (checked in Octave 8.4): ``i``, ``j``, and, in any
    capitals, ``Inf``, ``Infi``, ``Infj``."""
    return name in ("i", "j") or name.lower() in ("inf", "infi", "infj")


def _is_number(s):
    try:
        v = float(s)
    except ValueError:
        return False
    return v == v


# ------------------------------------------------------------------------------------------------- several equations
def common_parsing(parser, ast, overlapping_dates, param_names):
    """common_parsing.m.  ``param_names`` is None/empty, a list of names, or a list of lists (one per equation).
    Returns ``Y, lhssub, X, fp, lp, residnames`` (lists, one entry per equation)."""
    neqs = len(ast)
    rows = [parser.parse(e) for e in ast]
    Y, lhssub, X, resid, fp, lp = (list(c) for c in zip(*rows)) if rows else ([], [], [], [], [], [])
    if overlapping_dates and neqs:
        first, last = max(fp), min(lp)
        for i in range(neqs):
            Y[i] = period(Y[i], first, last)
            if not is_empty(X[i]):
                X[i] = period(X[i], first, last)
            if not is_empty(lhssub[i]):
                lhssub[i] = period(lhssub[i], first, last)
            fp[i], lp[i] = first, last
    if param_names:
        nested = not all(isinstance(p, str) for p in param_names)
        if nested:
            if len(param_names) != neqs:
                error("error w param_names arg")
        else:
            pn, found = list(param_names), [False] * len(param_names)
        for i in range(neqs):
            if nested:
                pn = list(param_names[i])
                found_i = [False] * len(pn)
            newlhssub = empty()
            for nm in list(X[i].names):
                if nm not in pn:
                    v = [parser.params[k] for k, p in enumerate(parser.param_names) if p == nm]
                    if len(v) != 1 or not np.isfinite(v[0]):
                        error(f"Could not find param init value for {nm}")
                    newlhssub = add(newlhssub, scale(float(v[0]), column(X[i], nm)))
                    X[i] = remove(X[i], nm)
                elif nested:
                    found_i[pn.index(nm)] = True            # Dynare sets a flag, see below
                else:
                    found[pn.index(nm)] = True
            Y[i] = sub(Y[i], newlhssub)
            lhssub[i] = add(lhssub[i], newlhssub)
            if nested:
                # Dynare: pn_found_cellstr_i(:) is set to the scalar true as soon as one name is found
                stop = bool(pn) and not any(found_i)
                if not stop and not all(found_i):                   # Dynare lets this pass
                    stop = not dynare_bug("ols-param-names-unchecked", parser.replicate_bugs, parser.run)
                if stop:
                    missing = [p for p, f in zip(pn, found_i) if not f]
                    error(f"parameters specified in param_names ({', '.join(missing)}) were not found in eq {i + 1} to be estimated")
        if not nested and not all(found):
            missing = [p for p, f in zip(pn, found) if not f]
            error(f"parameters specified in param_names ({', '.join(missing)}) were not found in the equation(s) to be estimated")
    return Y, lhssub, X, fp, lp, resid


def put_in_sur_form(Y, lhssub, X):
    """put_in_sur_form.m: ``Yvec, lhssubvec, Xmat`` (dseries starting at the first date of ``Y[0]``), ``constrained``."""
    neqs = len(Y)
    nobs = [y.nobs for y in Y]
    for i in range(neqs):
        if not is_empty(X[i]) and X[i].nobs != Y[i].nobs:
            error("Y{i} and X{i} must have the same nuber of observations")
    fd, nrows = Y[0].init, sum(nobs)
    names, cols, constrained = [], {}, []
    for i in range(neqs):
        if is_empty(X[i]):
            continue
        nr = sum(nobs[:i])
        added = []
        dup = False
        for j, nm in enumerate(X[i].names):
            c = np.zeros(nrows)
            c[nr:nr + nobs[i]] = X[i].data[:, j]
            if nm in cols:
                cols[nm] = cols[nm] + c
                constrained.append(nm)
                dup = True
            else:
                added.append(nm)
                cols[nm] = c
        if dup:                                     # Xmat.(name) = ... is a merge, which sorts the names of Xmat
            names.sort()
        names += added
    Xmat = DSeries(np.column_stack([cols[n] for n in names]), names, fd) if names else empty()
    Yvec = DSeries(np.concatenate([y.data for y in Y], axis=0), ["Variable_1"], fd)
    lvec = DSeries(np.concatenate([lhssub[i].data if not is_empty(lhssub[i]) else np.zeros((nobs[i], 1))
                                   for i in range(neqs)], axis=0), ["Variable_1"], fd)
    if names and Yvec.nobs != Xmat.nobs:
        error("assert (size(Yvec, 1) == size(Xmat, 1)) failed")
    return Yvec, lvec, Xmat, constrained
