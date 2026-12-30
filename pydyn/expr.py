# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Translate Dynare expression strings (as written in the JSON output) into Python source."""
from __future__ import annotations

import itertools
import keyword
import math
import os
import re

import numpy as np
from scipy import special

_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<id>[A-Za-z_][A-Za-z_0-9]*)"
    r"|(?P<op>\*\*|==|!=|<=|>=|&&|\|\||[-+*/^()<>,!]))"
)


#: arrays of at most this many elements keep the Python loop (the compiled call costs about as much as a dozen elements)
_LIBM_MIN = 12


def _ieee(mf, npf):
    """The C library's elementary function (what Octave calls, and what ``math`` calls), with numpy's IEEE results where ``math``
    raises (domain errors, overflow) and for non-real or non-float arguments.  numpy's own float64 loops (SIMD code for exp,
    log, tan, atan, tanh, asin, cbrt, ...) differ from the C library in the last bit for 0.1% to 25% of the arguments.
    A float64 array is evaluated by the compiled loop of ``_ckernels/libm_vec.c`` (the same C function per element) when the
    kernels are available, element by element through ``mf`` otherwise."""
    name = getattr(mf, "__name__", "f")

    def f(x):
        if isinstance(x, np.ndarray):
            if x.dtype != np.float64 or x.size == 0:
                return npf(x)
            r = _libm_array(name, x) if x.size > _LIBM_MIN else None
            if r is not None:
                out, nbad = r
                if nbad:                    # the elements ``math`` raises on: numpy's IEEE result for each, quietly
                    o = out.reshape(-1)
                    xs = x.reshape(-1)
                    with np.errstate(all="ignore"):
                        for i in np.flatnonzero((np.isnan(o) & ~np.isnan(xs)) | (np.isinf(o) & np.isfinite(xs))).tolist():
                            o[i] = npf(np.float64(xs[i]))
                return out
            out = np.empty(x.shape)
            o = out.reshape(-1)
            for i, v in enumerate(x.ravel().tolist()):
                try:
                    o[i] = mf(v)
                except (ValueError, OverflowError):
                    with np.errstate(all="ignore"):
                        o[i] = npf(np.float64(v))
            return out
        if isinstance(x, (float, np.floating)) and not isinstance(x, np.longdouble):
            try:
                return np.float64(mf(float(x)))
            except (ValueError, OverflowError):
                pass
        return npf(x)
    f.__name__ = name
    f._libm_name = name
    return f


def _libm_array(name, x):
    """``_ckernel.libm_vec`` (None when the compiled kernels are unavailable; resolved on first use, the module imports numpy
    only)."""
    global _libm_array
    try:
        from . import _ckernel
        _ckernel.lib()
        _libm_array = _ckernel.libm_vec
    except Exception:
        if os.environ.get("PYDYN_CKERNEL") == "1":
            raise
        _libm_array = lambda name, x: None       # noqa: E731
    return _libm_array(name, x)


_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = math.pow(2.0 * math.pi, -0.5)        # (2 * pi)^(- 1/2): Octave's scalar ^ is the C library's pow


def _normcdf(x, mu=0.0, sigma=1.0):
    """normcdf of Octave's statistics package (1.6.3, the one Octave 8.4 runs for Dynare's model files):
    ``0.5 * erfc (-z ./ sqrt (2))`` with ``z = (x - mu) ./ sigma``."""
    z = (x - mu) / sigma
    return 0.5 * NAMESPACE["erfc"](-z / _SQRT2)


def _normpdf(x, mu=0.0, sigma=1.0):
    """normpdf of Octave's statistics package: ``stdnormal_pdf ((x - mu) / sigma) / sigma`` with
    ``stdnormal_pdf (z) = (2 * pi)^(- 1/2) * exp (- z .^ 2 / 2)``."""
    z = (x - mu) / sigma
    return _INV_SQRT_2PI * NAMESPACE["exp"](-(z ** 2) / 2) / sigma


def _get_power_deriv(x, p, k):
    """k-th derivative of x**p, as Dynare's get_power_deriv helper defines it (getPowerDeriv.m: the exponent is lowered one at a
    time, and ``(p - 1) - 1`` is not always ``p - 2`` in the last bit)."""
    if abs(x) < 1e-12 and p >= 0 and k > p and abs(p - round(p)) < 1e-12:
        return 0.0
    dxp = x ** (p - k)
    for _ in range(int(k)):
        dxp *= p
        p = p - 1
    return dxp


class _Infix:
    """Numeric comparison written as an infix operator: ``a ^_lt^ b`` or ``a |_eq| b``.

    Dynare (like MATLAB) treats comparisons as numbers (0 or 1) and chains them left to right.
    Python's own comparison operators return booleans, chain differently, and numpy booleans do
    not support arithmetic, so generated code uses these instead. ``^`` and ``|`` bind more
    loosely than arithmetic, and ``^`` (for < > <= >=) more tightly than ``|`` (for == !=),
    which reproduces the precedence in Dynare's grammar.
    """
    __array_ufunc__ = None

    def __init__(self, fn, left=None, bound=False):
        self.fn, self.left, self.bound = fn, left, bound

    def _l(self, other):
        return _Infix(self.fn, other, True)

    def _r(self, other):
        if not self.bound:
            raise TypeError("comparison is missing its left operand")
        return np.asarray(self.fn(self.left, other), dtype=float)[()]

    __rxor__ = __ror__ = _l
    __xor__ = __or__ = _r


def _matlab_round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


_EPS = float(np.finfo(float).eps)


def _fmod(x, y):
    """MATLAB's mod for two real scalars: mod(x, 0) is x, the result has the sign of y, and when y
    is not an integer and x/y is within round-off of an integer the result is exactly 0
    (mod(1, 0.1) is 0, where the C/numpy remainder gives 0.0999...)."""
    if x != x or y != y or x in (math.inf, -math.inf):
        return math.nan
    if y == 0:
        return x
    if y in (math.inf, -math.inf):
        return math.nan                 # Octave gives NaN, MATLAB documents x: not reproduced (pydyn.matlab refuses it)
    q = x / y
    if y != math.floor(y):
        nq = math.floor(q + 0.5)
        if nq != 0 and math.fabs((q - nq) / nq) < _EPS:
            return 0.0
    r = x - y * math.floor(q)
    if x == y or r == 0:
        return 0.0
    return math.copysign(math.fabs(r), y)


def _mod(x, y):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return np.vectorize(_fmod, otypes=[float])(x, y)
    return np.float64(_fmod(float(x), float(y)))


#: Python builtins visible to generated and evaluated code. Without an explicit "__builtins__" entry,
#: eval/exec would insert the real builtins and model expressions could call exit(), input(), open()...
def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    # C code that emits warnings (numpy's RuntimeWarning, PyErr_WarnEx) imports "warnings" through the
    # current frame's __builtins__; nothing else may be imported from generated or evaluated code.
    if name == "warnings" and level == 0:
        import warnings
        return warnings
    raise ImportError(f"import of {name!r} is not allowed in model code")


SAFE_BUILTINS = {"float": float, "int": int, "bool": bool, "len": len, "range": range, "tuple": tuple,
                 "list": list, "zip": zip, "__import__": _restricted_import}

#: names available to generated code
NAMESPACE = {
    "__builtins__": SAFE_BUILTINS,
    # the C library's functions (as Octave and the scalar namespace below), numpy's IEEE results where those raise
    "exp": _ieee(math.exp, np.exp), "log": _ieee(math.log, np.log), "ln": _ieee(math.log, np.log),
    "log10": _ieee(math.log10, np.log10), "log2": _ieee(math.log2, np.log2),
    "sqrt": np.sqrt, "cbrt": _ieee(math.cbrt, np.cbrt), "abs": np.abs, "sign": np.sign,
    "sin": _ieee(math.sin, np.sin), "cos": _ieee(math.cos, np.cos), "tan": _ieee(math.tan, np.tan),
    "asin": _ieee(math.asin, np.arcsin), "acos": _ieee(math.acos, np.arccos), "atan": _ieee(math.atan, np.arctan),
    "sinh": _ieee(math.sinh, np.sinh), "cosh": _ieee(math.cosh, np.cosh), "tanh": _ieee(math.tanh, np.tanh),
    "asinh": _ieee(math.asinh, np.arcsinh), "acosh": _ieee(math.acosh, np.arccosh), "atanh": _ieee(math.atanh, np.arctanh),
    # max/min ignore a NaN operand, as MATLAB's max/min do in Dynare's generated model files
    "max": np.fmax, "min": np.fmin, "erf": _ieee(math.erf, special.erf), "erfc": _ieee(math.erfc, special.erfc),
    "get_power_deriv": _get_power_deriv, "normcdf": _normcdf, "normpdf": _normpdf,
    "Inf": np.inf, "NaN": np.nan, "inf": np.inf, "nan": np.nan, "pi": np.pi,
    "round": _matlab_round, "floor": np.floor, "ceil": np.ceil, "mod": _mod,
    "_lt": _Infix(np.less), "_gt": _Infix(np.greater), "_le": _Infix(np.less_equal),
    "_ge": _Infix(np.greater_equal), "_eq": _Infix(np.equal), "_ne": _Infix(np.not_equal),
}


# ---------------------------------------------------------------- scalar namespace
# The generated model functions are written once and executed in two namespaces. In
# FAST_NAMESPACE their inputs are Python lists of floats and the functions come from ``math``:
# about three times faster than numpy scalars. Python floats raise where numpy returns nan or
# inf (log of a negative number, division by zero, overflow) and a negative base with a
# fractional exponent gives a complex number; the callers catch ArithmeticError, ValueError and
# TypeError and re-evaluate with NAMESPACE, so results are those of numpy in every such case.
# For that to hold no function here may quietly turn a complex number into a real one, hence
# ``math.fabs`` rather than ``abs`` and comparisons that reject complex operands.
class _FastInfix(_Infix):
    __slots__ = ()

    def _l(self, other):
        return _FastInfix(self.fn, other, True)

    def _r(self, other):
        if not self.bound:
            raise TypeError("comparison is missing its left operand")
        return 1.0 if self.fn(float(self.left), float(other)) else 0.0

    __rxor__ = __ror__ = _l
    __xor__ = __or__ = _r


def _fmax(a, b):
    return a if a > b else b if b >= a else (b if a != a else a)      # the other operand if one is nan, as np.fmax


def _fmin(a, b):
    return a if a < b else b if b <= a else (b if a != a else a)


def _fsign(x):
    return 1.0 if x > 0 else -1.0 if x < 0 else 0.0 if x == 0 else math.nan


def _fround(x):
    return math.copysign(math.floor(math.fabs(x) + 0.5), x) if x == x and x not in (math.inf, -math.inf) else x


def _ffloor(x):
    return float(math.floor(x)) if math.isfinite(x) else x


def _fceil(x):
    return float(math.ceil(x)) if math.isfinite(x) else x


def _fnormcdf(x, mu=0.0, sigma=1.0):
    return 0.5 * math.erfc(-((x - mu) / sigma) / _SQRT2)          # as _normcdf (Octave's statistics package)


def _fnormpdf(x, mu=0.0, sigma=1.0):
    z = (x - mu) / sigma
    return _INV_SQRT_2PI * math.exp(-(z ** 2) / 2) / sigma


def _get_power_deriv_fast(x, p, k):
    if k == 1:          # nearly every call in a Jacobian
        if -1e-12 < x < 1e-12 and 0 <= p < 1 and -1e-12 < p - round(p) < 1e-12:
            return 0.0
        return x ** (p - 1) * p
    return _get_power_deriv(x, p, k)


import operator as _op  # noqa: E402

FAST_NAMESPACE = {
    "__builtins__": SAFE_BUILTINS,
    "exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2,
    "sqrt": math.sqrt, "cbrt": math.cbrt, "abs": math.fabs, "sign": _fsign,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos,
    "atan": math.atan, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "asinh": math.asinh, "acosh": math.acosh, "atanh": math.atanh,
    "max": _fmax, "min": _fmin, "erf": math.erf, "erfc": math.erfc,
    "get_power_deriv": _get_power_deriv_fast, "normcdf": _fnormcdf, "normpdf": _fnormpdf,
    "Inf": math.inf, "NaN": math.nan, "inf": math.inf, "nan": math.nan, "pi": math.pi,
    "round": _fround, "floor": _ffloor, "ceil": _fceil, "mod": _fmod,
    "_lt": _FastInfix(_op.lt), "_gt": _FastInfix(_op.gt), "_le": _FastInfix(_op.le),
    "_ge": _FastInfix(_op.ge), "_eq": _FastInfix(_op.eq), "_ne": _FastInfix(_op.ne),
}
# ---------------------------------------------------------------- batch (many periods at once) namespace
# The same generated functions, run on arrays with the period on the last axis (``y[i]`` is then the vector of the values of
# variable i over the periods).  +, -, * and / of numpy are the IEEE operations Python floats use, so they give the same bits;
# exp, log, ``**`` ... are not (numpy's vectorised loops differ from the C library in the last bit for a few percent of the
# arguments), so VArr evaluates them element by element with the C library's functions, which are the ones ``math`` and
# Python's float ``**`` call in the scalar (FAST) evaluation.  Anything the scalar evaluation would raise on raises here too (see
# Model.values_batch), after which the caller re-evaluates period by period.
#: set by Model's batch evaluations before they run the generated functions (under ``np.errstate`` with "raise"): True where the last bit
#: may differ (``reflapack.regroup()``), and ``exp``, ``log`` and ``**`` are numpy's vectorised loops then (0.7 units in the last place at
#: most, against 0.51 of the C library; 4 to 7 times faster where the processor has them)
NUMPY_LOOPS = False


class VArr(np.ndarray):
    """ndarray whose ``**`` is the C library's ``pow`` (as Python's float ``**``), element by element."""
    __slots__ = ()

    def __pow__(self, p):
        return _vpow(self, p)

    def __rpow__(self, b):
        return _vpow(b, self)


def _pow_array(x, y):
    """``_ckernel.pow_vec`` (None without the compiled kernels), resolved on first use."""
    global _pow_array
    try:
        from . import _ckernel
        _ckernel.lib()
        _pow_array = _ckernel.pow_vec
    except Exception:
        if os.environ.get("PYDYN_CKERNEL") == "1":
            raise
        _pow_array = lambda x, y: None           # noqa: E731
    return _pow_array(x, y)


def _vpow(b, e):
    if NUMPY_LOOPS:
        return np.power(np.asarray(b, float), e if type(e) is float else np.asarray(e, float)).view(VArr)
    # the compiled loop of ``_ckernels/libm_vec.c`` (the same C library pow per element); a pair ``math.pow`` raises on runs the
    # loops below, which raise it
    if isinstance(e, np.ndarray):
        bb, ee = np.broadcast_arrays(np.asarray(b, float), np.asarray(e, float))
        if bb.size > _LIBM_MIN:
            r = _pow_array(bb, ee)
            if r is not None and not r[1]:
                return r[0].view(VArr)
        shape = bb.shape
        out = np.fromiter(map(math.pow, bb.ravel().tolist(), ee.ravel().tolist()), float, bb.size)
    else:
        shape = b.shape
        if b.size > _LIBM_MIN:
            r = _pow_array(np.asarray(b, float), float(e))
            if r is not None and not r[1]:
                return r[0].view(VArr)
        out = np.fromiter(map(math.pow, np.asarray(b, float).ravel().tolist(), itertools.repeat(float(e))), float, b.size)
    return out.reshape(shape).view(VArr)


def _vmap1(f):
    # the functions of ``math`` that ``_ckernels/libm_vec.c`` evaluates on a float64 array: the same result per element, and when
    # ``math`` would raise for an element the loop below runs and raises it
    cname = getattr(f, "__name__", "g") if getattr(f, "__module__", None) == "math" else None
    loop = {"exp": np.exp, "log": np.log}.get(cname)

    def g(a):
        if isinstance(a, np.ndarray):
            if NUMPY_LOOPS and loop is not None:
                return loop(a)
            if cname is not None and a.size > _LIBM_MIN and a.dtype == np.float64:
                r = _libm_array(cname, a)
                if r is not None and not r[1]:
                    return r[0].view(VArr)
            return np.fromiter(map(f, a.ravel().tolist()), float, a.size).reshape(a.shape).view(VArr)
        return f(a)
    g.__name__ = getattr(f, "__name__", "g")
    return g


def _vabs(a):
    return np.abs(a) if isinstance(a, np.ndarray) else math.fabs(a)


def _vsel(fn, pick):
    def g(a, b):
        if not isinstance(a, np.ndarray) and not isinstance(b, np.ndarray):
            return fn(a, b)
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        return np.where(*pick(a, b)).view(VArr)
    return g


# _fmax(a, b): a if a > b else b if b >= a else (b if a != a else a)
_vmax = _vsel(_fmax, lambda a, b: (a > b, a, np.where(b >= a, b, np.where(a != a, b, a))))
_vmin = _vsel(_fmin, lambda a, b: (a < b, a, np.where(b <= a, b, np.where(a != a, b, a))))


def _vget_power_deriv(x, p, k):
    """_get_power_deriv_fast on arrays (k = 1: the first derivative of x**p)."""
    if not isinstance(x, np.ndarray) and not isinstance(p, np.ndarray):
        return _get_power_deriv_fast(x, p, k)
    if k != 1:
        raise NotImplementedError("get_power_deriv of order > 1 on arrays")
    if type(p) is float and x.size > _LIBM_MIN:
        # the exponent is one number (the usual case): the compiled loop of the same pow; the rule for x near 0 applies only to an
        # exponent of 0 (within 1e-12) and to points where |x| < 1e-12
        if not (0 <= p < 1 and abs(p - round(p)) < 1e-12) or not (np.abs(np.asarray(x)) < 1e-12).any():
            if NUMPY_LOOPS:
                return (np.power(np.asarray(x), p - 1) * p).view(VArr)
            r = _pow_array(np.asarray(x, float), p - 1)
            if r is not None and not r[1]:
                return (r[0] * p).view(VArr)
    xa, pa = np.broadcast_arrays(np.asarray(x, float), np.asarray(p, float))
    zero = (xa > -1e-12) & (xa < 1e-12) & (pa >= 0) & (pa < 1) & (np.abs(pa - np.round(pa)) < 1e-12)
    out = np.zeros(xa.shape)
    keep = ~zero
    xk, pk = xa[keep], pa[keep]
    # x ** (p - 1) * p, the factors as the scalar code computes them (p - 1 and the product are exact numpy operations)
    r = _pow_array(xk, pk - 1) if xk.size > _LIBM_MIN else None
    out[keep] = (np.fromiter(map(math.pow, xk.tolist(), (pk - 1).tolist()), float, xk.size) if r is None or r[1] else r[0]) * pk
    return out.view(VArr)


class _VInfix:
    """``a ^_gt^ b`` on arrays: 1.0 where the comparison holds, else 0.0 (as _FastInfix on floats)."""
    __slots__ = ("fn", "left", "bound")
    __array_ufunc__ = None            # ndarray's own ^ and | give way to the reflected operators below

    def __init__(self, fn, left=None, bound=False):
        self.fn, self.left, self.bound = fn, left, bound

    def _l(self, other):
        return _VInfix(self.fn, other, True)

    def _r(self, other):
        if not self.bound:
            raise TypeError("comparison is missing its left operand")
        if not isinstance(self.left, np.ndarray) and not isinstance(other, np.ndarray):
            return 1.0 if self.fn(float(self.left), float(other)) else 0.0
        return np.where(self.fn(np.asarray(self.left, float), np.asarray(other, float)), 1.0, 0.0).view(VArr)

    __rxor__ = __ror__ = _l
    __xor__ = __or__ = _r


def _vsign(a):
    if not isinstance(a, np.ndarray):
        return _fsign(a)
    return np.where(a > 0, 1.0, np.where(a < 0, -1.0, np.where(a == 0, 0.0, np.nan))).view(VArr)


def _vfloor(a):
    return np.floor(a).view(VArr) if isinstance(a, np.ndarray) else _ffloor(a)


def _vceil(a):
    return np.ceil(a).view(VArr) if isinstance(a, np.ndarray) else _fceil(a)


def _vnormcdf(x, mu=0.0, sigma=1.0):
    return 0.5 * VNAMESPACE["erfc"](-((x - mu) / sigma) / _SQRT2)


def _vnormpdf(x, mu=0.0, sigma=1.0):
    z = (x - mu) / sigma
    return _INV_SQRT_2PI * VNAMESPACE["exp"](-(z ** 2) / 2) / sigma


_V_UNARY = ("exp", "log", "ln", "log10", "log2", "sqrt", "cbrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh",
            "tanh", "asinh", "acosh", "atanh", "erf", "erfc")
#: the names of the generated code that VNAMESPACE evaluates on arrays; any other function of FAST_NAMESPACE (comparisons, sign,
#: round, mod, normcdf ...) is not available in batch form and the model is then evaluated period by period
VNAMESPACE = {"__builtins__": SAFE_BUILTINS, **{k: _vmap1(FAST_NAMESPACE[k]) for k in _V_UNARY}, "abs": _vabs,
              "max": _vmax, "min": _vmin, "get_power_deriv": _vget_power_deriv, "sign": _vsign, "floor": _vfloor, "ceil": _vceil,
              "normcdf": _vnormcdf, "normpdf": _vnormpdf,
              **{k: _VInfix(f) for k, f in (("_lt", np.less), ("_gt", np.greater), ("_le", np.less_equal), ("_ge", np.greater_equal),
                                            ("_eq", np.equal), ("_ne", np.not_equal))},
              **{k: FAST_NAMESPACE[k] for k in ("Inf", "NaN", "inf", "nan", "pi")}}

#: exceptions after which a scalar evaluation is repeated with numpy semantics
FAST_ERRORS = (ArithmeticError, ValueError, TypeError)

_CMP = {"<": "^_lt^", ">": "^_gt^", "<=": "^_le^", ">=": "^_ge^", "==": "|_eq|", "!=": "|_ne|"}


def safe_name(name: str) -> str:
    """Python-safe spelling of a non-model identifier (local variables called ``lambda`` etc.)."""
    return name + "_" if keyword.iskeyword(name) else name


def temp_name(name: str) -> str:
    return "_tt_" + name


def tokenize(s: str):
    # one pass in C; the length check catches characters the pattern skipped
    out = [("num", a) if a else ("id", b) if b else ("op", c) for a, b, c in _TOKEN.findall(s)]
    if sum(len(t[1]) for t in out) == len("".join(s.split())):
        return out
    pos, out = 0, []
    s = s.strip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise ValueError(f"cannot tokenize {s!r} at {pos}: {s[pos:pos+20]!r}")
        out.append((m.lastgroup, m.group(m.lastgroup)))
        pos = m.end()
    return out


class Translator:
    """Maps model symbols to Python expressions.

    ``resolve(name, shift)`` must return Python source for a model symbol, or ``None``
    if the name is not a model symbol (functions, temporary terms, locals).
    ``steady(name)`` returns source for ``STEADY_STATE(name)``.
    """

    def __init__(self, resolve, steady=None, shiftable=(), temps=()):
        self.resolve = resolve
        self.steady = steady
        self.shiftable = set(shiftable)
        self.temps = set(temps)      # temporary-term names; they take precedence over model symbols

    def __call__(self, s: str) -> str:
        toks = tokenize(s)
        out, i, n = [], 0, len(toks)
        while i < n:
            kind, val = toks[i]
            if kind == "id":
                if val in ("STEADY_STATE", "steady_state") and i + 3 < n and toks[i + 1][1] == "(" \
                        and toks[i + 2][0] == "id" and toks[i + 3][1] == ")":
                    if self.steady is None:
                        raise ValueError("STEADY_STATE not allowed here")
                    out.append(self.steady(toks[i + 2][1]))
                    i += 4
                    continue
                if val in ("STEADY_STATE", "steady_state") and i + 1 < n and toks[i + 1][1] == "(":
                    # STEADY_STATE(expression): the expression with every variable at its steady state
                    if self.steady is None:
                        raise ValueError("STEADY_STATE not allowed here")
                    depth, k = 0, i + 1
                    while k < n:
                        depth += {"(": 1, ")": -1}.get(toks[k][1], 0) if toks[k][0] == "op" else 0
                        if depth == 0:
                            break
                        k += 1
                    if k >= n:
                        raise ValueError(f"unbalanced parentheses in {s!r}")

                    def at_steady(name, shift, _steady=self.steady, _resolve=self.resolve):
                        try:
                            return _steady(name)
                        except Exception:  # noqa: BLE001 - not an endogenous variable or a parameter
                            return _resolve(name, 0)
                    sub = Translator(at_steady, self.steady, self.shiftable, self.temps)
                    out.append("(" + sub(" ".join(v for _, v in toks[i + 2:k])) + ")")
                    i = k + 1
                    continue
                if val in ("STEADY_STATE", "steady_state"):
                    raise NotImplementedError("steady_state() of an expression is not supported")
                if val in self.temps:
                    out.append(temp_name(val))
                    i += 1
                    continue
                shift = 0
                if val in self.shiftable and i + 1 < n and toks[i + 1][1] == "(":
                    # var(k), var(-k), var(+k)
                    j = i + 2
                    sgn = 1
                    if j < n and toks[j][1] in "+-":
                        sgn = -1 if toks[j][1] == "-" else 1
                        j += 1
                    if j + 1 < n and toks[j][0] == "num" and toks[j + 1][1] == ")":
                        shift = sgn * int(toks[j][1])
                        i = j + 1
                src = self.resolve(val, shift)
                out.append(src if src is not None else safe_name(val))
            elif kind == "op":
                out.append(_CMP.get(val) or {"^": "**", "&&": " and ", "||": " or ", "!": " not "}.get(val, val))
            else:
                out.append(val)
            i += 1
        return "".join(out)
