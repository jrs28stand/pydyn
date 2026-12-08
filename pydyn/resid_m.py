# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Residual functions from the MATLAB files of Dynare's preprocessor.

Dynare evaluates the residuals of the static and dynamic model with ``+<name>/static_resid.m`` and ``dynamic_resid.m`` and the
temporary terms of ``*_resid_tt.m``.  The JSON the preprocessor writes has the residual equations as expression text without
the temporary terms, and its printer leaves out the parentheses around a right operand of the same precedence, so the text
``alp*A*k^alp*l^(1-alp)/k`` is ``((alp*A)*k^alp*l^(1-alp))/k`` while the MATLAB function computes ``alp*T(5)/k`` with
``T(5) = A*T(3)*T(4)``: another order of the multiplications, another last bit.  This module turns the two MATLAB files into the
Python statements of the same computation (:func:`translate`).  Only the plain grammar the preprocessor writes is accepted
(indexing of ``y``, ``x``, ``params``, ``steady_state``, ``T``, the operators ``+ - * / ^`` and the functions of
:data:`FUNCTIONS`); anything else gives ``None`` and the caller keeps the JSON text.
"""
from __future__ import annotations

import re

#: functions of the generated code that pydyn.expr.NAMESPACE and FAST_NAMESPACE both define under the same name
FUNCTIONS = {"exp", "log", "log10", "sqrt", "abs", "sign", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
             "asinh", "acosh", "atanh", "max", "min", "erf", "erfc", "normcdf", "normpdf"}
_CONSTANTS = {"Inf": "inf", "NaN": "nan", "pi": "pi"}

_NUM = re.compile(r"(?<![\w.])(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)")
_INDEXED = re.compile(r"\b(params|steady_state|y|x|T)\((\d+)\)")
_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_NAME = re.compile(r"\b([A-Za-z_]\w*)\b")
_BOILERPLATE = [
    r"function\b.*", r"if\s+nargin\s*<\s*\d+", r"T_order\s*=\s*-?\d+;", r"T\s*=\s*NaN\(\d+,\s*1\);", r"end", r"return",
    r"\[T_order,\s*T\]\s*=\s*\S+\(.*\);", r"residual\s*=\s*NaN\(\d+,\s*1\);", r"if\s+T_order\s*>=\s*0",
    r"if\s+size\(T,\s*1\)\s*<\s*\d+", r"T\s*=\s*\[T;\s*NaN\(\d+\s*-\s*size\(T,\s*1\),\s*1\)\];",
]
_BOILER = re.compile(r"^(?:" + "|".join(_BOILERPLATE) + r")$")
_ASSIGN = re.compile(r"^(T|residual)\((\d+)\)\s*=\s*(.*);$")


def _expr(text, tname):
    """The Python expression for the MATLAB expression ``text`` (or ``None``). ``tname(i)`` names the temporary term ``T(i)``."""
    if re.search(r"""['"\[@]|\.[*/^\\']""", text):
        return None                                 # strings, transposes, element-wise operators, anonymous functions
    if re.search(r"[<>=~&|!]", text):
        return None                                 # comparisons and logical operators (a chain a < b < c is not Python's)
    pieces, pos = [], 0

    def literals(seg):            # literals as floats: an integer power in Python is exact where Dynare's pow() is not necessarily
        return _NUM.sub(lambda m: m.group(1) if re.search(r"[.eE]", m.group(1)) else m.group(1) + ".0", seg)

    for m in _INDEXED.finditer(text):
        k = int(m.group(2))
        if k < 1:
            return None
        pieces.append(literals(text[pos:m.start()]))
        pieces.append({"T": tname(k), "steady_state": f"ss[{k - 1}]"}.get(m.group(1), f"{m.group(1)}[{k - 1}]"))
        pos = m.end()
    pieces.append(literals(text[pos:]))
    out = "".join(pieces)
    for m in _CALL.finditer(out):
        if m.group(1) not in FUNCTIONS:
            return None
    for m in _NAME.finditer(out):
        w = m.group(1)
        if w in FUNCTIONS or w in _CONSTANTS or w in ("ss", "y", "x", "params") or re.fullmatch(r"_rt\d+", w):
            continue
        return None
    for k, v in _CONSTANTS.items():
        out = re.sub(rf"\b{k}\b", v, out)
    return out.replace("^", "**")


def _assignments(text, kind, count=None):
    """``{index: matlab expression}`` of the ``T(i) = ...;`` (kind ``T``) or ``residual(i) = ...;`` lines, or ``None`` if the file
    holds any statement that is not boilerplate or such an assignment."""
    found = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        m = _ASSIGN.match(line)
        if m:
            if m.group(1) != kind:
                return None
            found[int(m.group(2))] = m.group(3)
        elif not _BOILER.match(line):
            return None
    if count is not None and sorted(found) != list(range(1, count + 1)):
        return None
    return found


def translate(tt_text, resid_text, n_eq):
    """``(lines, values)``: the Python statements ``_rt<i> = ...`` of ``<kind>_resid_tt.m`` and the ``n_eq`` residual expressions of
    ``<kind>_resid.m`` (``y``, ``x``, ``params`` and ``ss`` are the arguments of pydyn's generated functions), or ``None``."""
    tts = _assignments(tt_text, "T")
    res = _assignments(resid_text, "residual", n_eq)
    if tts is None or res is None:
        return None
    if tts and sorted(tts) != list(range(1, len(tts) + 1)):
        return None

    def tname(i):
        return f"_rt{i}"

    lines, values = [], []
    for i in sorted(tts):
        e = _expr(tts[i], tname)
        if e is None:
            return None
        lines.append(f"    {tname(i)} = {e}")
    for i in range(1, n_eq + 1):
        e = _expr(res[i], tname)
        if e is None:
            return None
        values.append(f"({e})")
    return lines, values
