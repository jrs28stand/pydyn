# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""One equation of a model and one derivative of it, cut out of the generated functions.

A backward model solved with ``solve_algo=4`` falls into many blocks of one equation; ``steady.dynare_solve`` evaluated all the equations
for each of them, so the work grew with the square of their number.  An equation that uses nothing but ``+ - * /`` (its temporary terms
included) gives the same bits alone as among the others, whichever way those are evaluated; the other equations keep the full evaluation.
"""
from __future__ import annotations

import ast

_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_ARGS = ("y", "x", "params", "ss")


def _names(e, temporaries):
    """The temporary terms that the expression ``e`` uses, or None when it does something else than arithmetic."""
    used, todo = set(), [e]
    while todo:
        e = todo.pop()
        if isinstance(e, ast.BinOp) and isinstance(e.op, _OPS):
            todo += (e.left, e.right)
        elif isinstance(e, ast.UnaryOp) and isinstance(e.op, (ast.USub, ast.UAdd)):
            todo.append(e.operand)
        elif isinstance(e, ast.Constant) and type(e.value) in (int, float):
            pass
        elif isinstance(e, ast.Name) and e.id in temporaries:
            used.add(e.id)
        elif (isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id in _ARGS and isinstance(e.slice, ast.Constant)
              and type(e.slice.value) is int):
            pass
        else:
            return None
    return used


class _Body:
    """A generated function: temporary terms, each assigned once, and the list it returns."""

    def __init__(self, tree, name):
        self.temporaries, self.items = {}, None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                break
        else:
            return
        for st in node.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and self.items is None:
                if st.targets[0].id in self.temporaries or st.targets[0].id in _ARGS:
                    return
                self.temporaries[st.targets[0].id] = st.value
            elif isinstance(st, ast.Return) and isinstance(st.value, ast.List) and st is node.body[-1]:
                self.items = st.value.elts
            else:
                return

    def function(self, k):
        """``f(y, x, params, ss)`` = element ``k`` of the list, or None."""
        if self.items is None:
            return None
        need, todo = set(), [self.items[k]]
        while todo:
            used = _names(todo.pop(), self.temporaries)
            if used is None:
                return None
            todo += [self.temporaries[t] for t in used - need]
            need |= used
        lines = [f"    {t} = {ast.unparse(e)}\n" for t, e in self.temporaries.items() if t in need]       # in the order of the function
        ns = {}
        exec(f"def f({', '.join(_ARGS)}):\n{''.join(lines)}    return {ast.unparse(self.items[k])}\n", ns)  # noqa: S102 - generated from the model
        return ns["f"]


class OneEquation:
    """The functions of a model's ``dynamic_resid`` and ``dynamic_jac``, made when they are first asked for."""

    def __init__(self, model):
        self.source = model.source
        tree = ast.parse(self.source)
        self.resid, self.jac = _Body(tree, "dynamic_resid"), _Body(tree, "dynamic_jac")
        self.at = {}
        for k, ij in enumerate(zip(model.jac_rows.tolist(), model.jac_cols.tolist())):
            self.at[ij] = None if ij in self.at else k
        self.kept = {}

    def pair(self, i, j):
        """``(f, df)``: equation ``i`` and its derivative with respect to column ``j`` of the dynamic Jacobian, or None."""
        if (i, j) not in self.kept:
            k = self.at.get((i, j))
            f = None if k is None else self.resid.function(i)
            df = None if f is None else self.jac.function(k)
            self.kept[i, j] = None if df is None else (f, df)
        return self.kept[i, j]


def of(model):
    """The :class:`OneEquation` of a model, or None."""
    kept = model.__dict__.get("_one_equation")
    if kept is None or kept.source is not model.source:
        try:
            kept = OneEquation(model)
        except (SyntaxError, RecursionError):
            return None
        model.__dict__["_one_equation"] = kept
    return kept
