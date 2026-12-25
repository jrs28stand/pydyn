# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Numeric loops and functions of MATLAB code translated to Python functions with the interpreter's exact results.

The interpreter (:mod:`pydyn.matlab`) walks the syntax tree: about 15 microseconds a statement, plus a copy of the whole array at every
``x(i) = ...``.  Here a ``for``/``while`` loop, or the body of a function that is called again and again, is translated once per
combination of the types of its variables, and run as a Python function on Python floats and on views of the arrays.

What makes the results the interpreter's, bit for bit:

* *Restartable.*  A translated piece works on copies: no variable of the caller changes before its end, and the random streams are put
  back when it stops early.  So whatever is unusual at run time (an index that is out of range or not an integer, a division by zero,
  a complex result, an undefined variable, a value of another type than expected, an error, a branch that could not be translated)
  raises, and the interpreter runs the piece from its start: it gives the value, the message and the partial results as before.
* Scalars are Python floats: ``+ - * /`` are the same IEEE operations as numpy's; ``^`` and the elementary functions call the same C
  library functions as the interpreter's own versions.  Which of two NaN operands an operation returns is the machine code's choice;
  that Python's floats and numpy's ufuncs choose alike is tested once (``_nan_rules``), else a NaN in a result means the interpreter.
* Operations on whole arrays are the interpreter's own functions (``plus``, ``mtimes``, ``index``, ``BUILTINS[...]``), on arrays with the
  memory layout they have in the interpreter (numpy's sums and products depend on it).
* Steps are counted as the interpreter counts them (``MAX_STEPS``); a random number is drawn from the same stream in the same order.

Not translated (the interpreter runs the piece, or the piece up to that branch): text, cells, structs other than reading ``M_.x``,
``eval``, ``try``, global variables, Dynare statements, plots, files, functions not in the tables below."""
from __future__ import annotations

import math
import os
import re

import numpy as np

from . import matlab as _ml

ENABLED = os.environ.get("PYDYN_MATLAB_LOOPS", "1") not in ("0", "false")
#: statements the interpreter must have run, or be about to run, before a translation (some milliseconds) is tried
THRESHOLD = 250
#: ... and passes of the loop, or calls of the function (translating a statement costs as much as running it some ten times)
PASSES = 15

_F = np.float64
_NB = np.bool_


class _Bail(Exception):
    """The interpreter has to run this piece."""


class _Ineligible(Exception):
    """This statement or expression is outside the subset."""


class _Unknown(Exception):
    """A variable whose type is not known yet in this round."""


class _Ret(Exception):
    pass


#: what a translated piece may raise when something is not as the translation assumed (not TimeoutError, KeyboardInterrupt, ...)
_STOP = (_Bail, NameError, TypeError, ValueError, IndexError, KeyError, AttributeError, ZeroDivisionError, OverflowError,
         FloatingPointError, _ml.MatlabError, _ml.Unsupported)


# ====================================================================== run-time helpers
def _bail(*_):
    raise _Bail


def _I(k):
    i = int(k)
    if i != k:
        raise _Bail
    return i


def _pw(a, b):
    try:
        r = math.pow(a, b)
    except (ValueError, OverflowError):
        r = _F(a) ** _F(b)
    if r != r:
        if a == a and b == b:
            raise _Bail                               # a complex number
        r = _F(a) ** _F(b)                            # math.pow has its own rule for the sign of a NaN
    return float(r)


def _t(a):                                            # truth of a scalar
    if a != a:
        raise _Bail
    return a != 0


def _nt(a):
    if a != a:
        raise _Bail
    return a == 0


def _tS(v):
    if type(v) is not _F:
        raise _Bail
    return float(v)


def _tB(v):
    if type(v) is not _NB:
        raise _Bail
    return bool(v)


def _tN(v):
    t = type(v)
    if t is _F:
        return float(v)
    if t is _NB:
        return bool(v)
    raise _Bail


def _nv(v):
    return _NB(v) if type(v) is bool else _F(v)


def _ckF(v):
    if type(v) is _F or (type(v) is np.ndarray and v.dtype == np.float64 and v.ndim == 2):
        return v
    raise _Bail


def _ckL(v):
    if type(v) is _NB or (type(v) is np.ndarray and v.dtype == np.bool_ and v.ndim == 2):
        return v
    raise _Bail


def _mr(v):
    """An array whose elements are read: (value, view of the elements in column order, size, rows)."""
    t = type(v)
    a = v if t is np.ndarray else np.array([[v]])
    return v, memoryview(a.reshape(-1, order="F")), a.size, a.shape[0]


def _mk(v):
    """An array whose elements are written: (value, own copy in column order, its elements, size, rows)."""
    b = np.array(v if type(v) is np.ndarray else [[v]], order="F")
    return v, b, memoryview(b.reshape(-1, order="F")), b.size, b.shape[0]


def _vs(v, b, o):
    """The value of a written array as the interpreter holds it (``o``: 0 not written, 1 last written by x(k), 2 by x(i,j)); the
    caller neither keeps nor changes it."""
    if o == 0:
        return v
    if b.size == 1:
        return b[0, 0]
    return b if o == 1 else b.copy()


def _vc(v, b, o):
    """The same, a copy that may be kept."""
    if o == 0:
        return v
    if b.size == 1:
        return b[0, 0]
    return np.array(b, order="F") if o == 1 else b.copy()


def _fin(v, b, o):
    if o == 0:
        return v
    if b.size == 1:
        return b[0, 0]
    return b if o == 1 else b.copy()


def _w(cur, args, rhs):
    return _mk(_ml.assign_index(cur, args, rhs))


def _rcol(v, j):
    """``x(:,j)``"""
    if type(v) is np.ndarray and v.ndim == 2 and 1 <= j <= v.shape[1] and v.shape[0] > 1:
        return v[:, j - 1:j].copy()
    return _ml.index(v, [_ml.COLON, _F(j)])


def _rrow(v, i):
    """``x(i,:)``"""
    if type(v) is np.ndarray and v.ndim == 2 and 1 <= i <= v.shape[0] and v.shape[1] > 1:
        return v[i - 1:i].copy()
    return _ml.index(v, [_F(i), _ml.COLON])


def _wcol(b, j, r):
    """``x(:,j) = r`` inside the array; False when the general rules are needed."""
    if not 1 <= j <= b.shape[1] or b.shape[0] < 2:
        return False
    if type(r) is np.ndarray:
        n = b.shape[0]
        if r.shape != (n, 1) and r.shape != (1, n):
            return False
        r = r.reshape(-1)
    b[:, j - 1] = r
    return True


def _wrow(b, i, r):
    if not 1 <= i <= b.shape[0] or b.shape[1] < 2:
        return False
    if type(r) is np.ndarray:
        n = b.shape[1]
        if r.shape != (n, 1) and r.shape != (1, n):
            return False
        r = r.reshape(-1)
    b[i - 1] = r
    return True


def _end(v, k, n):
    shp = _ml.shape_of(v)
    return _ml.redim(shp, n)[k] if n > 1 else shp[0] * shp[1]


_LIM = 2 ** 31
_WORD = re.compile(r"\w+")


def _rg(a, b, step):
    """``a:b`` / ``a:step:b`` with an integer start and step, as Python integers (:func:`pydyn.matlab.colon`)."""
    i = int(a)
    if i != a or b != b or not -_LIM < i < _LIM or not -_LIM < b < _LIM:
        raise _Bail
    if step > 0:
        if i > b:
            return ()
    elif i < b:
        return ()
    n = int(math.floor((b - i) / step * (1 + 4 * 2.220446049250313e-16) + 1e-300)) + 1
    if n > _ml.MAX_ELEMENTS:
        raise _Bail
    return range(i, i + n * step, step)


def _forv(v):
    """The passes of ``for x = v`` for a row vector or a scalar."""
    if type(v) is _F:
        return (float(v),)
    if v.dtype != np.float64 or v.ndim != 2:
        raise _Bail
    if v.size == 0:
        return ()
    if v.shape[0] != 1:
        raise _Bail
    return v[0].tolist()


def _emptyv(v):
    return np.zeros((0, 0)) if v.shape == (0, 0) else np.zeros((1, 0))


def _fmax(a, b):
    if a > b:
        return a
    if b > a:
        return b
    if a == b and a != 0:
        return a
    return float(np.fmax(_F(a), _F(b)))


def _fmin(a, b):
    if a < b:
        return a
    if b < a:
        return b
    if a == b and a != 0:
        return a
    return float(np.fmin(_F(a), _F(b)))


def _floor(x):
    if -1e15 < x < 1e15:
        return math.copysign(float(math.floor(x)), x)
    return float(np.floor(x))


def _ceil(x):
    if -1e15 < x < 1e15:
        return math.copysign(float(math.ceil(x)), x)
    return float(np.ceil(x))


def _fix(x):
    if -1e15 < x < 1e15:
        return math.copysign(float(int(x)), x)
    return float(np.trunc(x))


def _round(x):
    if (1 < x < 1e15) or (-1e15 < x < -1):
        t = float(int(x))
        return t + math.copysign(1.0, x) if abs(x - t) >= 0.5 else t
    return float(_ml._mround(_F(x)))


def _sign(x):
    return 1.0 if x > 0 else -1.0 if x < 0 else float(np.sign(_F(x)))


def _mod(x, y):
    if y > 0 and y == int(y) and -1e15 < x < 1e15:               # matlab_mod with an integer divisor
        r = x - y * float(math.floor(x / y))
        return 0.0 if x == y or r == 0 else abs(r)
    return float(_ml.matlab_mod(x, y))


def _rem(x, y):
    return float(_ml.matlab_mod(x, y, rem=True))


def _isfin(x):
    return x - x == 0


def _isinf(x):
    return x == math.inf or x == -math.inf


def _isnan(x):
    return x != x


def _by_libm(name, mf):
    def f(x):
        try:
            return mf(x)
        except (ValueError, OverflowError):
            return _tS(_ml.BUILTINS[name](None, [_F(x)], 1))
    return f


#: functions of scalars with scalar results: name -> (number of arguments, function of Python floats, kind of the result)
_SCALAR = {n: (1, _by_libm(n, getattr(math, n)), "S") for n in
           ("exp", "log", "log2", "log10", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh",
            "acosh", "atanh", "erf", "erfc", "log1p", "expm1")}
_SCALAR.update({"abs": (1, abs, "S"), "floor": (1, _floor, "S"), "ceil": (1, _ceil, "S"), "fix": (1, _fix, "S"),
                "round": (1, _round, "S"), "sign": (1, _sign, "S"), "max": (2, _fmax, "S"), "min": (2, _fmin, "S"),
                "mod": (2, _mod, "S"), "rem": (2, _rem, "S"), "isnan": (1, _isnan, "B"), "isinf": (1, _isinf, "B"),
                "isfinite": (1, _isfin, "B")})
#: built-ins without side effects that return a number (F) or a logical (L) for numeric arguments
_NUMERIC = frozenset("""exp log log2 log10 sqrt abs sign floor ceil fix round sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh
    gamma gammaln erf erfc log1p expm1 factorial max min mod rem sum prod mean median std var cumsum cumprod zeros ones eye
    NaN nan Inf inf size length numel ndims rows columns inv det trace norm kron reshape repmat diag dot linspace atan2 hypot
    power times plus minus rdivide mtimes normcdf normpdf norminv transpose circshift fliplr flipud diff getPowerDeriv nchoosek find
    sort""".split())
_LOGICAL = frozenset("""any all isempty isnan isinf isfinite isscalar isvector isrow iscolumn issquare isequal lt gt le ge eq ne and or
    not""".split())
#: ... that keep the class of their first argument: only for non-logical ones
_KEEPS_CLASS = frozenset("reshape repmat diag circshift fliplr flipud sort transpose double".split())
#: their arguments are only looked at, never returned
_LOOKS = frozenset("size length numel ndims rows columns isempty isscalar isvector isrow iscolumn issquare isequal".split())
_CONSTANTS = frozenset("pi eps Inf inf NaN nan true false".split())
_TEXT = frozenset("num2str int2str sprintf mat2str".split())

_ARITH = {"+": _ml.plus, "-": _ml.minus, "*": _ml.mtimes, "/": _ml.mrdivide, "\\": _ml.mldivide, "^": _ml.mpower, ".*": _ml.times,
          "./": _ml.rdivide, ".\\": _ml.ldivide, ".^": _ml.power}
_COMPARE = {"<": _ml.lt, ">": _ml.gt, "<=": _ml.le, ">=": _ml.ge, "==": _ml.eq, "~=": _ml.ne}
_LOGIC = {"&": _ml.el_and, "|": _ml.el_or}
_PYCMP = {"<": "<", ">": ">", "<=": "<=", ">=": ">=", "==": "==", "~=": "!="}


def _uplus(v):
    return _ml.ret(_ml.farrn(v))


# ---------------------------------------------------------------------- random numbers
class _Stream:
    """One of the interpreter's two generators during a translated piece: single numbers are taken from blocks drawn ahead; ``sync``
    puts the generator where the numbers taken so far leave it."""

    def __init__(self, st, draw):
        from .octave_rng import MTStream
        if type(st) is not MTStream:
            raise _Bail
        self.st, self.draw = st, draw
        self.first = self.save()
        self.it = iter(())
        self.block, self.n = None, 32

    def save(self):
        s = self.st
        return s._bg.state, s._origin, s._buf, s._p, s._behind

    def put(self, state):
        s = self.st
        s._bg.state, s._origin, s._buf, s._p, s._behind = state

    def one(self):
        for v in self.it:
            return v
        self.block = self.save()                  # the last block is used up: the generator is where it should be
        self.n = n = min(4 * self.n, 32768)
        self.it = iter(self.draw(self.st, n).tolist())
        return next(self.it)

    def sync(self):
        left = self.it.__length_hint__()
        if left:
            self.put(self.block)
            if left < self.n:
                self.draw(self.st, self.n - left)
        self.it = iter(())
        self.n = 32


class _Runtime:
    """What the pieces running inside one another share."""

    def __init__(self, I):
        self.I = I
        self.u = self.n = None
        self.steps = 0
        self.depth = 0

    def _stream(self, name):
        from .octave_rng import MTStream
        R = self.I.get_rng()
        if R.old:
            raise _Bail
        if name == "rand":
            self.u = _Stream(R.u, MTStream.uniforms)
            return self.u
        self.n = _Stream(R.n, MTStream.normals)
        return self.n

    def rand(self):
        return (self.u or self._stream("rand")).one()

    def randn(self):
        return (self.n or self._stream("randn")).one()

    def draw(self, name, args):
        s = (self.u if name == "rand" else self.n) or self._stream(name)
        s.sync()
        return _ckF(_ml.BUILTINS[name](self.I, args, 1))

    def close(self, back):
        for s in (self.u, self.n):
            if s is not None:
                s.put(s.first) if back else s.sync()

    # calls
    def call(self, name, args, nout, sc):
        I = self.I
        f, funcs = sc.funcs.get(name), sc.funcs
        if f is None:
            u = I.unit(name)
            if type(u) is not _ml.Unit or u.is_script:
                raise _Bail
            f, funcs = u.main, u.funcs
        if I.depth + self.depth + 1 > 60:
            raise _Bail
        self.depth += 1
        out = run_function(I, f, funcs, args, nout, self)
        self.depth -= 1
        if out is None or len(out) < nout:
            raise _Bail
        return out

    def handle(self, h, args):
        self.steps += 1
        if h.name is not None:
            sc = _ml.Scope(funcs=h.files or {})
            if h.name in sc.funcs or h.name in self.I.dir_files():
                return self.call(h.name, args, 1, sc)[0]
            raise _Bail
        if len(args) > len(h.params):
            raise _Bail
        sc = _ml.Scope(dict(h.env), funcs=h.files or {})
        for nm, v in zip(h.params, args):
            if nm != "~":
                sc.vars[nm] = v
        body = _HANDLES.get(id(h.body))
        if body is None or body[0] is not h.body:
            if len(_HANDLES) > 2000:
                _HANDLES.clear()
            body = _HANDLES[id(h.body)] = (h.body, [_ml.Assign([_ml.Id("ans")], h.body, None, False)])
        self.steps -= 1                              # the assignment made of the expression is no statement of the interpreter
        r = _run(self.I, h.body, body[1], sc, self, None, outs=("ans",))
        if r is None:
            raise _Bail
        return r[0]["ans"]


_HANDLES: dict = {}


def _nan_rules():
    """Whether Python's float operations and numpy's ufuncs return the same one of two NaN operands."""
    global _NAN_OK
    if _NAN_OK is None:
        pos, neg = _F(np.nan), -_F(np.nan)
        ok = True
        with np.errstate(all="ignore"):
            for f, g in ((lambda a, b: a + b, np.add), (lambda a, b: a - b, np.subtract), (lambda a, b: a * b, np.multiply),
                         (lambda a, b: a / b, np.divide)):
                for a in (pos, neg, _F(1.0), _F(np.inf), _F(-np.inf), _F(0.0)):
                    for b in (pos, neg, _F(1.0), _F(np.inf), _F(-np.inf)):
                        want, x, y = _F(g(a, b)).tobytes(), float(a), float(b)
                        for _ in range(40):                      # the first calls and those CPython has specialised
                            ok = ok and _F(f(x, y)).tobytes() == want
        _NAN_OK = ok
    return _NAN_OK


_NAN_OK = None


def _has_nan(v):
    if type(v) is np.ndarray:
        return v.dtype == np.float64 and bool(np.isnan(v).any())
    return v != v


# ====================================================================== looking at a piece once
class _Info:
    """Names and constructs of a piece, independent of the types of its variables."""

    def __init__(self, stmts):
        self.assigned, self.elem, self.read_elem, self.used, self.loopvars = [], set(), set(), [], set()
        self.fields = {}                    # "M_.params" -> syntax node
        self.nstat = 0
        self.dyn = False
        self.first = True                   # still in the part that every run of the piece reaches
        self.stmts(stmts)
        self.names = list(dict.fromkeys(self.used + self.assigned))

    def stmts(self, stmts):
        for s in stmts:
            self.nstat += 1
            t = type(s)
            if t is _ml.Assign:
                self.expr(s.rhs)
                for x in s.targets:
                    if x is None:
                        continue
                    if type(x) is _ml.Id:
                        self.assigned.append(x.name)
                    elif type(x) is _ml.Index and type(x.base) is _ml.Id:
                        self.assigned.append(x.base.name)
                        self.elem.add(x.base.name)
                        for a in x.args:
                            self.expr(a)
                    else:                                         # a field: the statement is not translated
                        e = x
                        while type(e) is not _ml.Id:
                            e = e.base
                        self.assigned.append(e.name)
                        self.elem.add(e.name)
            elif t is _ml.ExprStmt:
                self.expr(s.e)
            elif t is _ml.If:
                self.expr(s.clauses[0][0])
                f, self.first = self.first, False
                for k, (c, b) in enumerate(s.clauses):
                    if k:
                        self.expr(c)
                    self.stmts(b)
                self.stmts(s.orelse)
                self.first = f and not any(type(n) in (_ml.Break, _ml.Continue, _ml.Return) for n in _ml.walk(s))
            elif t is _ml.For:
                self.expr(s.e)
                if s.var:
                    self.assigned.append(s.var)
                    self.loopvars.add(s.var)
                f, self.first = self.first, False
                self.stmts(s.body)
                self.first = f and not any(type(n) is _ml.Return for n in _ml.walk(s.body))
            elif t is _ml.While:
                self.expr(s.cond)
                f, self.first = self.first, False
                self.stmts(s.body)
                self.first = f and not any(type(n) is _ml.Return for n in _ml.walk(s.body))
            elif t is _ml.Switch:
                self.expr(s.e)
                f, self.first = self.first, False
                for c, b in s.cases:
                    self.expr(c)
                    self.stmts(b)
                self.stmts(s.default or [])
                self.first = f and not any(type(n) in (_ml.Break, _ml.Continue, _ml.Return) for n in _ml.walk(s))
            elif t is _ml.Dyn:
                self.dyn = True

    def expr(self, e):
        t = type(e)
        if t is _ml.Id:
            self.used.append(e.name)
        elif t is _ml.Field:
            p = _ml._dotted(e)
            if p is not None and (self.first or p.split(".")[0] not in ("oo_", "options_")):
                self.fields.setdefault(p, e)
            else:
                self.used.append("?")
        elif t is _ml.Index:
            if type(e.base) is _ml.Id:
                self.used.append(e.base.name)
                self.read_elem.add(e.base.name)
            else:
                self.expr(e.base)
            for a in e.args:
                self.expr(a)
        elif t is _ml.Unop:
            self.expr(e.e)
        elif t is _ml.Binop:
            self.expr(e.l)
            f = self.first
            self.first = f and e.op not in ("&&", "||")
            self.expr(e.r)
            self.first = f
        elif t is _ml.Range:
            for x in (e.a, e.b, e.c):
                if x is not None:
                    self.expr(x)
        elif t is _ml.Matrix:
            for row in e.rows:
                for x in row:
                    self.expr(x)


def _kind(v):
    t = type(v)
    if t is _F:
        return "S"
    if t is np.ndarray:
        if v.ndim == 2 and v.size != 1:
            if v.dtype == np.float64:
                return "M"
            if v.dtype == np.bool_:
                return "L"
        return "U"
    if t is _NB:
        return "B"
    if t is _ml.Handle:
        return "H"
    return "U"


# ====================================================================== the translation
_JOIN = {("S", "B"): "N", ("S", "N"): "N", ("B", "N"): "N", ("S", "M"): "M", ("B", "L"): "L"}
_VAL = {"S": "_F({})", "B": "_NB({})", "N": "_nv({})"}


class _Gen:
    def __init__(self, I, info, kinds, fkinds, intrange, base, outs, sc):
        self.I, self.info, self.fkinds, self.base, self.outs, self.sc = I, info, fkinds, base, outs, sc
        self.entry = kinds = dict(kinds)
        self.assigned = set(info.assigned)
        self.kinds = {}
        for n, k in kinds.items():
            if k in "SBML" and not (n in info.elem):
                self.kinds[n] = k
            elif k in "SBML":
                self.kinds[n] = {"S": "M", "B": "L"}.get(k, k)
            elif k == "H" and n not in self.assigned:
                self.kinds[n] = k
            elif k == "U" and n in info.elem:
                raise _Ineligible("elements of a value that is not numeric")
        for n in info.loopvars:                       # an empty array left by an earlier loop without passes
            if self.entry.get(n) in ("M", "L"):
                self.entry[n] = "U"
                self.kinds.pop(n, None)
        self.intrange = intrange                       # lower bound of the passes of the outer loop when they are integers
        # loop variables that no other statement assigns
        n_for = {}
        for a in info.assigned:
            n_for[a] = n_for.get(a, 0) + 1
        self.n_for = n_for
        self.builtins = set()
        self.consts = {}
        self.changed = False
        self.last = False                             # no type changes any more: what is unknown stays unknown
        self.floatvar = set()                         # integer loop variables that are also needed as numbers
        self.notint = set()                           # loop variables with passes that are not integers
        self.bounds = {}

    # ---- names
    def const(self, v, prefix="c"):
        for k, (w, val) in self.consts.items():
            if val is v:
                return w
        w = f"_{prefix}{len(self.consts)}"
        self.consts[w] = (w, v)
        return w

    def join(self, name, k):
        old = self.kinds.get(name)
        if old == k:
            return k
        if old is None:
            new = {"S": "M", "B": "L"}.get(k, k) if name in self.info.elem else k
        else:
            new = _JOIN.get((old, k)) or _JOIN.get((k, old))
            if new is None:
                raise _Ineligible(f"{name}: {old} and {k}")
        if new != old:
            self.kinds[name] = new
            self.changed = True
        return new

    def tmp(self):
        self.nt += 1
        return f"_t{self.nt}"

    def emit(self, s):
        self.lines.append("    " * self.ind + s)

    def tick(self, n=1):
        self.pend += n

    def flush(self):
        if self.pend:
            self.emit(f"_s += {self.pend}")
            self.pend = 0

    # ---- whole piece
    def source(self, stmts, loop):
        for _ in range(12):
            self.changed = False
            self.lines, self.ind, self.nt, self.pend = [], 2, 0, 0
            self.cond, self.loops = 0, 0
            self.ends = []
            self.use_ret = False
            self.unknowns = False
            self.bounds = {}
            self.forints = set(self.info.loopvars) - self.notint
            for s in _ml.walk(stmts):
                if type(s) is _ml.For and (self.n_for.get(s.var, 0) != self.count_for(stmts, s.var)):
                    self.forints.discard(s.var)
            if loop:
                self.outer_loop(stmts[0])
            else:
                self.block(stmts)
                self.flush()
            words = set()
            for ln in self.lines:
                if not ln.lstrip().startswith("v_") or "= None; del " not in ln:
                    words |= _words(ln)
            for n in self.forints:
                if f"v_{n}" in words and n not in self.floatvar:
                    self.floatvar.add(n)
                    self.changed = True
            if not self.changed:
                if not self.unknowns:
                    break
                self.last = True
        else:
            raise _Ineligible("types do not settle")
        head = ["def _fn(_vals, _in, _fl, _rt, _sc):", "    _s = 0", "    _lim = _MAX - _rt.steps - _rt.I.steps", "    _r_ = False"]
        for n in self.info.names:
            v = "v_" + n
            k = self.kinds.get(n)
            e = self.entry.get(n, "-")
            if n in self.info.loopvars:
                head.append(f"    e_{n} = None")
            if k in ("M", "L"):
                if n in self.info.elem:
                    if e in "SBML":
                        head.append(f"    {v}, b_{n}, m_{n}, n_{n}, r_{n} = _mk(_in[{n!r}])")
                    else:
                        head.append(f"    b_{n} = m_{n} = None; n_{n} = r_{n} = -1")
                    head.append(f"    o_{n} = 0")
                elif n in self.info.read_elem:
                    if e in "SBML":
                        head.append(f"    {v}, m_{n}, n_{n}, r_{n} = _mr(_in[{n!r}])")
                elif e in "SBML":
                    head.append(f"    {v} = _in[{n!r}]")
            elif e == "S":
                head.append(f"    {v} = float(_in[{n!r}])")
            elif e == "B":
                head.append(f"    {v} = bool(_in[{n!r}])")
            elif k == "H":
                head.append(f"    {v} = _in[{n!r}]")
        for i, (p, k) in enumerate(self.fkinds.items()):
            if k in "ML":
                head.append(f"    v_0f{i}, m_0f{i}, n_0f{i}, r_0f{i} = _mr(_fl[{p!r}])")
            elif k in "SB":
                head.append(f"    v_0f{i} = {'float' if k == 'S' else 'bool'}(_fl[{p!r}])")
        tail = ["    _o = {}"]
        names = self.outs if self.outs is not None else [n for n in dict.fromkeys(self.info.assigned)]
        for n in names:
            k, v = self.kinds.get(n), "v_" + n
            if k is None and n not in self.assigned:
                tail.append(f"    if {n!r} in _in: _o[{n!r}] = _in[{n!r}]")
                continue
            code = {"S": f"_F({v})", "B": f"_NB({v})", "N": f"_nv({v})", None: "_bail()"}.get(k)
            if n in self.info.loopvars and n in self.forints and n not in self.floatvar:
                code = f"_F(i_{n})"
            if code is None:
                code = f"_fin({v}, b_{n}, o_{n})" if n in self.info.elem else v
            if k is None:                                  # assigned only in branches that are not translated
                if self.outs is not None:
                    tail.append(f"    if {n!r} in _in: _o[{n!r}] = _in[{n!r}]")
                continue
            tail.append("    try:")
            tail.append(f"        _o[{n!r}] = {code}")
            tail.append("    except NameError:")
            if n in self.info.loopvars:
                tail.append(f"        if e_{n} is not None: _o[{n!r}] = e_{n}")
                tail.append(f"        elif {n!r} in _in: _o[{n!r}] = _in[{n!r}]")
            elif self.entry.get(n) == "U":
                tail.append(f"        if {n!r} in _in: _o[{n!r}] = _in[{n!r}]")
            else:
                tail.append("        pass")
        tail.append("    return _o, _s, _r_")
        body = self.lines or ["        pass"]
        if self.use_ret:
            src = head + ["    try:"] + body + ["    except _Ret:", "        _r_ = True"] + tail
        else:
            src = head + [ln[4:] for ln in body] + tail
        return "\n".join(src) + "\n"

    @staticmethod
    def count_for(stmts, var):
        return sum(type(n) is _ml.For and n.var == var for n in _ml.walk(stmts))

    # ---- statements
    def block(self, stmts):
        for s in stmts:
            mark, pend, ind, ends = len(self.lines), self.pend, self.ind, list(self.ends)
            self.tick()
            state = (self.cond, self.loops)
            try:
                self.stmt(s)
            except _Unknown:
                del self.lines[mark:]
                self.pend, self.ind, self.ends = pend, ind, ends
                self.cond, self.loops = state
                self.unknowns = True
            except _Ineligible:
                if state[0] == 0:
                    raise
                del self.lines[mark:]
                self.pend, self.ind, self.ends = pend, ind, ends
                self.cond, self.loops = state
                self.emit("_bail()")
                return

    def body(self, stmts):
        """The statements of a branch, one level deeper."""
        self.ind += 1
        n = len(self.lines)
        self.block(stmts)
        self.flush()
        if len(self.lines) == n:
            self.emit("pass")
        self.ind -= 1

    def stmt(self, s):
        t = type(s)
        if t is _ml.Assign and self.I.printing and _ml.assigns_options(s):
            raise _Ineligible("a write into options_, which the interpreter checks")
        if s.echo and self.I.printing and (t is _ml.Assign or t is _ml.ExprStmt):
            raise _Ineligible("a statement that shows its value")
        if t is _ml.Assign:
            return self.assign(s)
        if t is _ml.If:
            self.cond += 1
            depth = self.ind
            for k, (c, b) in enumerate(s.clauses):
                mark = len(self.lines)
                try:
                    code = self.truth(c)
                except _Ineligible:
                    if k == 0:
                        raise
                    del self.lines[mark:]
                    code = "_bail()"
                self.flush()
                self.emit(f"if {code}:")
                self.body(b)
                if k + 1 < len(s.clauses) or s.orelse:
                    self.emit("else:")
                    self.ind += 1
            if s.orelse:
                self.ind -= 1
                self.body(s.orelse)
            self.ind = depth
            self.cond -= 1
            return None
        if t is _ml.For:
            return self.for_(s)
        if t is _ml.While:
            return self.while_(s)
        if t is _ml.Switch:
            return self.switch(s)
        if t is _ml.Break or t is _ml.Continue:
            if not self.loops:
                raise _Ineligible("break outside a loop")
            self.flush()
            self.emit("break" if t is _ml.Break else "continue")
            return None
        if t is _ml.Return:
            self.flush()
            self.use_ret = True
            self.emit("raise _Ret")
            return None
        if t is _ml.ExprStmt:
            return self.display(s)
        raise _Ineligible(t.__name__)

    def while_(self, s, wide=False):
        self.flush()
        c = self.truth(s.cond)
        self.emit(f"while {c}:")
        self.ind += 1
        self.emit("if _s > _lim: _bail()")
        self.ind -= 1
        self.tick()
        self.loops += 1
        self.cond += not wide
        self.body(s.body)
        self.cond -= not wide
        self.loops -= 1
        if self.base:                        # the session counts the test that ends the loop as well
            self.emit("else: _s += 1")

    def display(self, s):
        """``disp(...)``, ``fprintf(...)``: nothing is shown, the arguments are evaluated."""
        e = s.e
        if type(e) is _ml.Index and type(e.base) is _ml.Id and not e.brace:
            name, args = e.base.name, e.args
        else:
            raise _Ineligible("expression statement")
        if self.variable(name) or _ml.LAZY.get(name) is not _ml._noop or not self.free(name) \
                or self.I.printing and name in _ml.PRINT_FUNCS:
            raise _Ineligible("expression statement")
        for a in args:
            if type(a) in (_ml.Str, _ml.Num, _ml.ColonAll):
                continue
            self.emit(self.text(a))

    def text(self, e):
        """Code that evaluates an expression whose value is text or a number and is not used."""
        if type(e) is _ml.Str and not e.dq:
            return repr(e.v)
        if type(e) is _ml.Unop and e.op == "()":
            return self.text(e.e)
        if type(e) is _ml.Matrix and len(e.rows) == 1:
            return f"_hcat([{', '.join(self.text(x) for x in e.rows[0])}])"
        if type(e) is _ml.Index and type(e.base) is _ml.Id and e.base.name in _TEXT and not e.brace \
                and not self.variable(e.base.name) and self.free(e.base.name):
            return f"_blt({e.base.name!r}, [{', '.join(self.text(x) for x in e.args)}])"
        c, k, _ = self.expr(e)
        return self.val(c, k)

    def switch(self, s):
        c, k, _ = self.expr(s.e)
        v = self.tmp()
        self.emit(f"{v} = {self.toS(c, k)}")
        self.flush()
        self.cond += 1
        depth = self.ind
        for ce, b in s.cases:
            items = [x for row in ce.rows for x in row] if type(ce) is _ml.CellLit else [ce]
            tests = []
            for x in items:
                xc, xk, _ = self.expr(x)
                if xk not in ("S", "B", "N"):
                    raise _Ineligible("case")
                tests.append(f"{v} == {xc}")
            self.emit(f"if {' or '.join(tests) or 'False'}:")
            self.body(b)
            self.emit("else:")
            self.ind += 1
        if s.default:
            self.ind -= 1
            self.body(s.default)
        else:
            self.emit("pass")
        self.ind = depth
        self.cond -= 1

    def outer_loop(self, s):
        """The loop the piece consists of, from its present pass on: the passes come from the caller."""
        if type(s) is _ml.While:
            return self.while_(s, wide=True)
        n = s.var
        self.loops += 1
        if self.intrange is not None and n in self.forints:
            self.loop_body(s, "_vals", (n, self.intrange), wide=True)
        else:
            self.not_int(n)
            self.loop_body(s, "map(float, _vals)", None, wide=True)
        self.loops -= 1
        return None

    def kinds_loopvar(self, n):
        if not n or n in self.info.elem:
            raise _Ineligible("loop variable")
        if self.join(n, "S") not in ("S", "N"):
            raise _Ineligible("loop variable")

    def loop_body(self, s, code, ints, wide=False):
        n = s.var
        self.kinds_loopvar(n)
        self.flush()
        saved = self.bounds.get(n) if ints else None
        if ints:
            self.bounds[n] = ints[1]
            self.emit(f"for i_{n} in {code}:")
            self.ind += 1
            pos = len(self.lines)
            self.ind -= 1
        else:
            self.bounds.pop(n, None)
            self.emit(f"for v_{n} in {code}:")
        self.tick()
        self.loops += 1
        if not wide:
            self.cond += 1
        self.body(s.body)
        if not wide:
            self.cond -= 1
        self.loops -= 1
        if ints:
            if n in self.floatvar:
                self.lines.insert(pos, "    " * (self.ind + 1) + f"v_{n} = float(i_{n})")
            if saved is None:
                self.bounds.pop(n, None)
            else:
                self.bounds[n] = saved

    def not_int(self, n):
        if n not in self.notint:
            self.notint.add(n)
            self.changed = True

    def for_(self, s):
        n = s.var
        if not n or n in self.info.elem:
            raise _Ineligible("loop variable")
        r = self.tmp()
        ints = None
        e = s.e
        while type(e) is _ml.Unop and e.op == "()":
            e = e.e
        empty = "_E10"
        if type(e) is _ml.Range:
            step, si = 1, None
            if e.b is not None:
                b = e.b
                neg = type(b) is _ml.Unop and b.op == "-"
                b = b.e if neg else b
                if type(b) is not _ml.Num or type(b.v) is not _F or b.v != int(b.v) or b.v == 0:
                    step = None
                else:
                    step = -int(b.v) if neg else int(b.v)
            if step is not None and n in self.forints:
                ac, ak, ai = self.expr(e.a)
                cc, ck, ci = self.expr(e.c)
                self.emit(f"{r} = _rg({self.toS(ac, ak)}, {self.toS(cc, ck)}, {step})")
                if step > 0:
                    lo = _low(ai)
                else:
                    lo = _low(ci)
                ints = (n, lo)
            else:
                parts = [self.expr(x) for x in (e.a, e.b, e.c) if x is not None]
                self.emit(f"{r} = _colon({', '.join(self.val(c, k) for c, k, _ in parts)})[0].tolist()")
        else:
            c, k, _ = self.expr(e)
            if k not in ("GF", "S"):
                raise _Ineligible("for over a value that is not numeric")
            w = self.tmp()
            self.emit(f"{w} = {self.val(c, k)}")
            self.emit(f"{r} = _forv({w})")
            empty = f"_emptyv({w})"
        if ints is None:
            self.not_int(n)
        self.flush()
        self.emit(f"if not {r}:")
        self.ind += 1
        self.emit(f"v_{n} = i_{n} = None; del v_{n}, i_{n}; e_{n} = {empty}")
        self.ind -= 1
        self.loop_body(s, r, ints)
        return None

    def assign(self, s):
        if len(s.targets) != 1 or s.brk:
            return self.multi(s)
        tg = s.targets[0]
        if tg is None:
            raise _Ineligible("target")
        if type(tg) is _ml.Index and type(s.rhs) is _ml.Matrix and not s.rhs.rows:
            raise _Ineligible("deletion")
        c, k, _ = self.expr(s.rhs)
        self.store(tg, c, k)

    def multi(self, s):
        """``[a, b] = f(...)``."""
        rhs = s.rhs
        if any(x is not None and type(x) is not _ml.Id for x in s.targets) or type(rhs) is not _ml.Index or type(rhs.base) is not _ml.Id \
                or rhs.brace:
            raise _Ineligible("multiple assignment")
        name, nout = rhs.base.name, len(s.targets)
        if self.variable(name):
            raise _Ineligible("multiple assignment")
        t = self.tmp()
        if self.free(name):
            if name not in ("size", "max", "min", "sort"):
                raise _Ineligible("multiple assignment")
            self.emit(f"{t} = _bln({name!r}, [{', '.join(self.args(name, rhs.args)[0])}], {nout})")
        else:
            self.emit(f"{t} = _rt.call({name!r}, [{', '.join(self.userargs(rhs.args))}], {nout}, _sc)")
        for i, x in enumerate(s.targets):
            if x is not None:
                self.store(x, f"_ckF({t}[{i}])", "GF")

    def store(self, tg, c, k):
        if type(tg) is _ml.Id:
            return self.store_name(tg.name, c, k)
        if type(tg) is not _ml.Index or tg.brace or type(tg.base) is not _ml.Id or not tg.args:
            raise _Ineligible("target")
        n = tg.base.name
        if n in self.info.loopvars or n in ("nargin", "nargout"):
            raise _Ineligible("elements of a loop variable")
        cls = "B" if k in ("B", "GL") else "S"
        kind = self.kinds.get(n)
        if kind is None:
            if k == "N":
                raise _Ineligible("class of a new array")
            kind = self.join(n, cls)
        if kind not in ("M", "L"):
            raise _Ineligible("elements of a scalar")
        v = "v_" + n
        ids = f"{v}, b_{n}, m_{n}, n_{n}, r_{n}"
        scalar = k in ("S", "B", "N")
        r = self.tmp()
        self.emit(f"{r} = {c}")
        cur = f"_vs({v}, b_{n}, o_{n}) if n_{n} >= 0 else None"
        self.ends.append((n, len(tg.args)))
        try:
            parts = []
            for i, a in enumerate(tg.args):
                self.ends[-1] = (n, len(tg.args), i)
                parts.append((":", None, None) if type(a) is _ml.ColonAll else self.expr(a))
        finally:
            self.ends.pop()
        plain = [p[1] in ("S", "N") for p in parts]
        if kind == "M":
            conv = r if k == "S" else f"float({r})"
        else:
            conv = r if k == "B" else f"_t({r})"
        if scalar and all(plain) and len(parts) <= 2:
            ps = []
            for p in parts:
                q = self.tmp()
                self.emit(f"{q} = {self.pos(p)[0]}")
                ps.append(q)
            if len(ps) == 1:
                self.emit(f"if 0 < {ps[0]} <= n_{n}:")
                self.emit(f"    m_{n}[{ps[0]} - 1] = {conv}; o_{n} = 1")
            else:
                i, j = ps
                self.emit(f"if 0 < {i} <= r_{n} and 0 < {j} and ({i} - 1) + ({j} - 1) * r_{n} < n_{n}:")
                self.emit(f"    m_{n}[({i} - 1) + ({j} - 1) * r_{n}] = {conv}; o_{n} = 2")
            self.emit("else:")
            self.emit(f"    {ids} = _w({cur}, [{', '.join(f'_F({q})' for q in ps)}], {self.val(r, k)}); o_{n} = 0")
            return None
        val = self.val(r, k)
        args = "[" + ", ".join("_COLON" if p[0] == ":" else self.val(p[0], p[1]) for p in parts) + "]"
        if len(parts) == 2 and kind == "M" and k in ("S", "GF") and (parts[0][0] == ":") != (parts[1][0] == ":"):
            i = 1 if parts[0][0] == ":" else 0
            if plain[i]:
                q = self.tmp()
                self.emit(f"{q} = {self.pos(parts[i])[0]}")
                self.emit(f"if n_{n} > 0 and {'_wcol' if i else '_wrow'}(b_{n}, {q}, {r}): o_{n} = 2")
                args = f"[_COLON, _F({q})]" if i else f"[_F({q}), _COLON]"
                self.emit(f"else: {ids} = _w({cur}, {args}, {val}); o_{n} = 0")
                return None
        self.emit(f"{ids} = _w({cur}, {args}, {val}); o_{n} = 0")
        return None

    def store_name(self, n, c, k):
        if n in ("nargin", "nargout") or n in self.sc.global_names:
            raise _Ineligible("name")
        v = "v_" + n
        old = self.kinds.get(n)
        if k in ("S", "B", "N"):
            if old in ("M", "L") and k == "N":
                raise _Ineligible("class of an array")
            kind = self.join(n, k)
        elif k == "GF":
            kind = self.join(n, "S") if old in ("S", "B", "N") else self.join(n, "M")
        else:
            kind = self.join(n, "B") if old in ("S", "B", "N") else self.join(n, "L")
        if kind in ("S", "B", "N"):
            if k in ("GF", "GL"):
                c = f"_tS({c})" if k == "GF" else f"_tB({c})"
            self.emit(f"{v} = {c}")
        else:
            c = self.val(c, k)
            if n in self.info.elem:
                self.emit(f"{v}, b_{n}, m_{n}, n_{n}, r_{n} = _mk({c}); o_{n} = 0")
            elif n in self.info.read_elem:
                self.emit(f"{v}, m_{n}, n_{n}, r_{n} = _mr({c})")
            else:
                self.emit(f"{v} = {c}")

    # ---- conversions
    def val(self, c, k):
        return _VAL[k].format(c) if k in _VAL else c

    @staticmethod
    def toS(c, k):
        if k == "S":
            return c
        if k in ("B", "N"):
            return f"float({c})"
        if k == "GF":
            return f"_tS({c})"
        return f"float(_tB({c}))"

    def truth(self, e):
        """The condition of ``if`` and ``while``."""
        c, k, _ = self.expr(e)
        if k == "B":
            return c
        if k in ("S", "N"):
            return f"_t({c})"
        return f"_truth({c})"

    def sc_truth(self, e):
        """An operand of ``&&`` and ``||``."""
        c, k, _ = self.expr(e)
        if k == "B":
            return c
        if k in ("S", "N"):
            return f"_t({c})"
        return f"_scb({c})"

    def pos(self, p):
        """(code of an integer subscript, known lower bound or None)."""
        c, k, info = p
        if info is not None:
            b, off, lo, _ = info
            return (str(off) if not b else f"{b} + {off}" if off > 0 else f"{b} - {-off}" if off else b), lo
        return f"_I({c})", None

    # ---- expressions: (code, kind, integer info or None); kinds S B N (Python float, bool, either), GF GL (an interpreter value: a
    #      number or a 2-D array of numbers, of logicals).  Integer info: (code of a Python integer, offset, lower bound, upper bound)
    def variable(self, n):
        return n in self.assigned or self.entry.get(n, "-") != "-"

    def free(self, n):
        """``n`` is pydyn's own function here."""
        ok = n not in self.sc.funcs and n not in self.I.dir_files() and (n in _ml.BUILTINS or n in _ml.LAZY)
        if ok:
            self.builtins.add(n)
        return ok

    def expr(self, e):
        t = type(e)
        if t is _ml.Num:
            if type(e.v) is not _F:
                raise _Ineligible("number")
            x = float(e.v)
            info = ("", int(x), int(x), int(x)) if x == int(x) and abs(x) < 2 ** 31 else None
            return self.num(x), "S", info
        if t is _ml.Id:
            return self.id(e.name)
        if t is _ml.End:
            return self.end()
        if t is _ml.Unop:
            return self.unop(e)
        if t is _ml.Binop:
            return self.binop(e)
        if t is _ml.Index:
            return self.index(e)
        if t is _ml.Field:
            return self.field(e)
        if t is _ml.Range:
            parts = [self.expr(x) for x in (e.a, e.b, e.c) if x is not None]
            return f"_colon({', '.join(self.val(c, k) for c, k, _ in parts)})", "GF", None
        if t is _ml.Matrix:
            return self.matrix(e)
        raise _Ineligible(t.__name__)

    def num(self, x):
        if x != x or x in (math.inf, -math.inf):
            return self.const(x)
        return repr(x)

    def id(self, n, keep=True):
        if n not in self.entry and n not in self.assigned:
            raise _Ineligible("name")
        if self.variable(n):
            k = self.kinds.get(n)
            if k is None:
                if self.entry.get(n, "-") == "U" and n not in self.assigned:
                    raise _Ineligible(f"{n} is not numeric")
                self.unknown(n)
            v = "v_" + n
            if k in ("S", "B", "N"):
                info = None
                if n in self.bounds and n in self.forints:
                    lo = self.bounds[n]
                    info = (f"i_{n}", 0, lo, 2 ** 31)
                return v, k, info
            if k == "H":
                raise _Ineligible("function handle")
            if n in self.info.elem:
                return f"{'_vc' if keep else '_vs'}({v}, b_{n}, o_{n})", "GF" if k == "M" else "GL", None
            return v, "GF" if k == "M" else "GL", None
        if n in ("nargin", "nargout"):
            x = getattr(self.sc, n)
            if x is None:
                raise _Ineligible(n)
            return repr(float(x)), "S", ("", int(x), int(x), int(x))
        if n in ("rand", "randn") and self.free(n):
            return f"_{n}()", "S", None
        if n in _CONSTANTS and self.free(n):
            x = _ml.BUILTINS[n](self.I, [], 1)
            if type(x) is _NB:
                return repr(bool(x)), "B", None
            return self.num(float(x)), "S", None
        if not self.free(n) and (n in self.sc.funcs or n in self.I.dir_files()):
            return f"_ckF(_rt.call({n!r}, [], 1, _sc)[0])", "GF", None
        raise _Ineligible(f"name {n}")

    def unknown(self, n):
        """A variable read before the text assigns it, of a type that is not known yet: known after this round, or never."""
        if self.last or (self.entry.get(n) == "U" and n not in self.assigned):
            raise _Ineligible(f"{n} has no type")
        raise _Unknown

    def end(self):
        if not self.ends:
            raise _Ineligible("end")
        n, nargs, i = self.ends[-1]
        if n[0] == "0":
            code = f"_end(v_{n}, {i}, {nargs})"
        else:
            v = "v_" + n
            if self.kinds.get(n) not in ("M", "L"):
                raise _Ineligible("end")
            if n in self.info.elem or n in self.info.read_elem:
                if nargs == 1:
                    code = f"(n_{n} if n_{n} >= 0 else 0)" if n in self.info.elem else f"n_{n}"
                elif nargs == 2 and i == 0:
                    code = f"(r_{n} if n_{n} >= 0 else 0)" if n in self.info.elem else f"r_{n}"
                elif n in self.info.elem:
                    code = f"(b_{n}.shape[1] if n_{n} >= 0 else 0)" if nargs == 2 and i == 1 else None
                else:
                    code = f"_end({v}, {i}, {nargs})"
            else:
                code = f"_end({v}, {i}, {nargs})"
            if code is None:
                raise _Ineligible("end")
        return f"float({code})", "S", (code, 0, 0, 2 ** 31)

    def field(self, e):
        p = _ml._dotted(e)
        k = self.fkinds.get(p)
        if k is None or k == "U" or p.split(".")[0] in self.assigned:
            raise _Ineligible("field")
        c = f"v_0f{list(self.fkinds).index(p)}"             # no MATLAB name begins with a digit
        return c, {"M": "GF", "L": "GL"}.get(k, k), None

    def unop(self, e):
        op = e.op
        if op == "()":
            return self.expr(e.e)
        c, k, info = self.expr(e.e)
        if op == "-":
            if k in ("S", "B", "N"):
                if info is not None and not info[0]:
                    info = ("", -info[1], -info[1], -info[1])
                else:
                    info = None
                return f"(-{self.toS(c, k)})", "S", info
            return f"_uminus({c})", "GF", None
        if op == "+":
            if k in ("S", "B", "N"):
                return self.toS(c, k), "S", info
            return f"_uplus({c})", "GF", None
        if op == "~":
            if k == "B":
                return f"(not {c})", "B", None
            if k in ("S", "N"):
                return f"_nt({c})", "B", None
            return f"_lnot({c})", "GL", None
        if op not in ("'", ".'"):
            raise _Ineligible(op)
        if k in ("S", "B", "N"):
            return c, k, info
        return f"_transpose({c})", k, None

    def operand(self, e):
        """An operand that the operation neither keeps nor returns."""
        while type(e) is _ml.Unop and e.op == "()":
            e = e.e
        return self.id(e.name, keep=False) if type(e) is _ml.Id else self.expr(e)

    def binop(self, e):
        op = e.op
        if op in ("&&", "||"):
            a = self.sc_truth(e.l)
            b = self.sc_truth(e.r)
            return f"({a} {'and' if op == '&&' else 'or'} {b})", "B", None
        operand = self.expr if op == "^" else self.operand          # the matrix power A^1 is numpy's A itself
        a, ka, ia = operand(e.l)
        b, kb, ib = operand(e.r)
        if ka in ("S", "B", "N") and kb in ("S", "B", "N"):
            if op in _LOGIC:
                a, b = (c if k == "B" else f"_t({c})" for c, k in ((a, ka), (b, kb)))
                return f"({a} {op} {b})", "B", None
            a, b = self.toS(a, ka), self.toS(b, kb)
            if op in _PYCMP:
                return f"({a} {_PYCMP[op]} {b})", "B", None
            if op in ("+", "-"):
                info = None
                if ia is not None and ib is not None and not ib[0]:
                    d = ib[1] if op == "+" else -ib[1]
                    info = (ia[0], ia[1] + d, None if ia[2] is None else ia[2] + d, ia[3] + abs(d))
                elif ia is not None and ib is not None and not ia[0] and op == "+":
                    info = (ib[0], ib[1] + ia[1], None if ib[2] is None else ib[2] + ia[1], ib[3] + abs(ia[1]))
                if info is not None and info[3] > 2 ** 50:
                    info = None
                return f"({a} {op} {b})", "S", info
            if op in ("*", ".*"):
                return f"({a} * {b})", "S", None
            if op in ("/", "./"):
                return f"({a} / {b})", "S", None
            if op in ("^", ".^"):
                return f"_pw({a}, {b})", "S", None
            raise _Ineligible(op)
        a, b = self.val(a, ka), self.val(b, kb)
        if op in _ARITH:
            return f"{self.const(_ARITH[op], 'op')}({a}, {b})", "GF", None
        if op in _COMPARE or op in _LOGIC:
            return f"{self.const((_COMPARE.get(op) or _LOGIC.get(op)), 'op')}({a}, {b})", "GL", None
        raise _Ineligible(op)

    def matrix(self, e):
        rows, cls = [], set()
        for row in e.rows:
            items = []
            for x in row:
                if type(x) is _ml.Str or (type(x) is _ml.Index and x.brace):
                    raise _Ineligible("text")
                if type(x) is _ml.Field and self.fkinds.get(_ml._dotted(x)) in (None, "U"):
                    raise _Ineligible("field")
                c, k, _ = self.expr(x)
                if k == "N":
                    raise _Ineligible("class of a matrix")
                cls.add("L" if k in ("B", "GL") else "F")
                items.append(self.val(c, k))
            rows.append(f"_hcat([{', '.join(items)}])")
        if not rows:
            return "_vcat([])", "GF", None
        code = rows[0] if len(rows) == 1 else f"_vcat([{', '.join(rows)}])"
        if len(cls) > 1:                                    # [true 1]: a number, but an empty operand may drop out
            return f"_ckF({code})", "GF", None
        return code, "GF" if cls != {"L"} else "GL", None

    def index(self, e):
        if e.brace:
            raise _Ineligible("cell")
        b = e.base
        if type(b) is _ml.Id and not self.variable(b.name):
            return self.call(b.name, e.args)
        if not e.args:
            raise _Ineligible("x()")
        if type(b) is _ml.Id:
            n = b.name
            k = self.kinds.get(n)
            if k is None:
                self.unknown(n)
            if k == "H":
                args = [self.expr(a) for a in e.args]
                return f"_ckF(_rt.handle(v_{n}, [{', '.join(self.val(c, q) for c, q, _ in args)}]))", "GF", None
            v = "v_" + n
            has = k in ("M", "L")
            whole = f"_vs({v}, b_{n}, o_{n})" if n in self.info.elem else self.val(v, k)
        elif type(b) is _ml.Field:
            v, k, _ = self.field(b)
            k = {"GF": "M", "GL": "L"}.get(k, k)
            has = k in ("M", "L")
            whole = self.val(v, k)
            n = v[2:]
        else:
            raise _Ineligible("index")
        if k == "N":
            raise _Ineligible("class of an element")
        nargs = len(e.args)
        self.ends.append((n, nargs, 0))
        try:
            parts = []
            for i, a in enumerate(e.args):
                self.ends[-1] = (n, nargs, i)
                parts.append((":", None, None) if type(a) is _ml.ColonAll else self.expr(a))
        finally:
            self.ends.pop()
        g, s = ("GF", "S") if k in ("M", "S") else ("GL", "B")
        plain = [p[1] in ("S",) for p in parts]
        if not has:
            if all(p[2] is not None and not p[2][0] and p[2][1] == 1 for p in parts):
                return v, s, None
        elif all(plain) and nargs == 1:
            c, lo = self.pos(parts[0])
            info = parts[0][2]
            if lo is not None and lo >= 1:
                z = info[1] - 1
                idx = str(z) if not info[0] else f"{info[0]} + {z}" if z > 0 else f"{info[0]} - {-z}" if z else info[0]
                return f"m_{n}[{idx}]", s, None
            q = self.tmp()
            return f"m_{n}[{q} - 1 if ({q} := {c}) > 0 else _bail()]", s, None
        elif all(plain) and nargs == 2:
            (ci, _), (cj, _) = self.pos(parts[0]), self.pos(parts[1])
            i, j = self.tmp(), self.tmp()
            return f"m_{n}[{i} + {j} * r_{n} - r_{n} - 1 if 0 < ({i} := {ci}) <= r_{n} and ({j} := {cj}) > 0 else _bail()]", s, None
        elif nargs == 2 and (parts[0][0] == ":") != (parts[1][0] == ":"):
            i = 1 if parts[0][0] == ":" else 0
            if plain[i]:
                return f"{'_rcol' if i else '_rrow'}({whole}, {self.pos(parts[i])[0]})", g, None
        args = ", ".join("_COLON" if p[0] == ":" else self.val(p[0], p[1]) for p in parts)
        return f"_index({whole}, [{args}])", g, None

    def args(self, name, nodes):
        codes, kinds = [], []
        for a in nodes:
            if type(a) is _ml.ColonAll or (type(a) is _ml.Index and a.brace):
                raise _Ineligible("argument")
            c, k, _ = self.operand(a) if name in _LOOKS else self.expr(a)
            codes.append(self.val(c, k))
            kinds.append(k)
        return codes, kinds

    def userargs(self, nodes):
        out = []
        for a in nodes:
            if type(a) is _ml.Id and self.variable(a.name) and a.name not in self.assigned and self.kinds.get(a.name) in (None, "H"):
                out.append(f"_in[{a.name!r}]")                 # a struct, a handle: handed over as it is
                continue
            if type(a) is _ml.ColonAll or (type(a) is _ml.Index and a.brace):
                raise _Ineligible("argument")
            c, k, _ = self.expr(a)
            out.append(self.val(c, k))
        return out

    def call(self, name, nodes):
        if not self.free(name):
            if name in self.sc.funcs or name in self.I.dir_files():
                return f"_ckF(_rt.call({name!r}, [{', '.join(self.userargs(nodes))}], 1, _sc)[0])", "GF", None
            raise _Ineligible(f"function {name}")
        if name in ("rand", "randn"):
            codes, kinds = self.args(name, nodes)
            if any(type(a) is _ml.Str for a in nodes):
                raise _Ineligible("state of the generator")
            if not nodes:
                return f"_{name}()", "S", None
            return f"_rt.draw({name!r}, [{', '.join(codes)}])", "GF", None
        if name in ("size", "numel") and nodes and type(nodes[0]) is _ml.Id:
            r = self.size_of(name, nodes)
            if r is not None:
                return r
        if name in _SCALAR and len(nodes) == _SCALAR[name][0]:
            parts = [self.expr(a) if type(a) is not _ml.ColonAll else _ineligible() for a in nodes]
            if all(k in ("S", "B", "N") for _, k, _ in parts):
                f, kind = _SCALAR[name][1:]
                info = parts[0][2] if name in ("floor", "ceil", "fix", "round") else None
                return f"{self.const(f, 'fn')}({', '.join(self.toS(c, k) for c, k, _ in parts)})", kind, info
        if name not in _NUMERIC and name not in _LOGICAL:
            raise _Ineligible(f"function {name}")
        codes, kinds = self.args(name, nodes)
        if name in _KEEPS_CLASS and (not kinds or kinds[0] not in ("S", "GF")):
            raise _Ineligible("class of a result")
        if name in _LOGICAL:
            return f"_bl({name!r}, [{', '.join(codes)}])", "GL", None
        return f"_bf({name!r}, [{', '.join(codes)}])", "GF", None

    def size_of(self, name, nodes):
        n = nodes[0].name
        if self.kinds.get(n) not in ("M", "L") or not self.variable(n):
            return None
        v = "v_" + n
        have = n in self.info.elem or n in self.info.read_elem
        guard = f" if n_{n} >= 0 else _bail()" if n in self.info.elem else ""
        if name == "numel" and len(nodes) == 1 and have:
            code = f"(n_{n}{guard})"
        elif name == "size" and len(nodes) == 2 and type(nodes[1]) is _ml.Num and nodes[1].v in (1.0, 2.0) and have:
            if nodes[1].v == 1.0:
                code = f"(r_{n}{guard})"
            elif n in self.info.elem:
                code = f"(b_{n}.shape[1]{guard})"
            else:
                return None
        else:
            return None
        return f"float({code})", "S", (code, 0, 0, 2 ** 31)


def _ineligible():
    raise _Ineligible("argument")


def _low(info):
    return None if info is None else info[2]


def _words(line):
    return set(_WORD.findall(line))


def _bf(name, a):
    r = _ml.BUILTINS[name](None, a, 1)
    return _ckF(r[0] if type(r) is list else r)


def _bl(name, a):
    r = _ml.BUILTINS[name](None, a, 1)
    return _ckL(r[0] if type(r) is list else r)


def _bln(name, a, nout):
    r = _ml.BUILTINS[name](None, a, nout)
    if type(r) is not list or len(r) < nout:
        raise _Bail
    return r


def _blt(name, a):
    r = _ml.BUILTINS[name](None, a, 1)
    return r[0] if type(r) is list else r


_NS = {"_F": _F, "_NB": _NB, "_bail": _bail, "_I": _I, "_pw": _pw, "_t": _t, "_nt": _nt, "_tS": _tS, "_tB": _tB, "_nv": _nv, "_ckF": _ckF,
       "_mr": _mr, "_mk": _mk, "_vs": _vs, "_vc": _vc, "_fin": _fin, "_w": _w, "_rcol": _rcol, "_rrow": _rrow, "_wcol": _wcol,
       "_wrow": _wrow, "_end": _end, "_rg": _rg, "_forv": _forv, "_emptyv": _emptyv, "_E10": np.zeros((1, 0)), "_Ret": _Ret,
       "_truth": _ml.truth, "_scb": _ml.Interpreter._sc_bool, "_uminus": _ml.uminus, "_uplus": _uplus, "_lnot": _ml.lnot,
       "_transpose": _ml.transpose, "_colon": _ml.colon, "_hcat": _ml.hcat, "_vcat": _ml.vcat, "_index": _ml.index, "_COLON": _ml.COLON,
       "_bf": _bf, "_bl": _bl, "_bln": _bln, "_blt": _blt, "_MAX": _ml.MAX_STEPS}


def _build(I, info, stmts, kinds, fkinds, intrange, base, outs, sc, loop):
    try:
        g = _Gen(I, info, kinds, fkinds, intrange, base, outs, sc)
        src = g.source(stmts, loop)
        ns = dict(_NS)
        for w, v in g.consts.values():
            ns[w] = v
        rng = [n for n in ("rand", "randn") if f"_{n}()" in src]
        if rng:                                                # local names, bound once per run
            src = src.replace("    _s = 0\n", "    _s = 0\n" + "".join(f"    _{n} = _rt.{n}\n" for n in rng), 1)
        exec(compile(src, "<matlab loop>", "exec"), ns)  # noqa: S102 - generated from a parsed syntax tree; names are prefixed
    except (_Ineligible, _Unknown, SyntaxError) as exc:
        STATS["why_not"] = exc
        return None
    fn = ns["_fn"]
    fn.source = src
    fn.builtins = tuple(g.builtins)
    return fn


# ====================================================================== running
class _Entry:
    __slots__ = ("node", "info", "work", "fns", "calls", "fails")

    def __init__(self, node, stmts):
        self.node, self.info = node, _Info(stmts)
        self.work = self.calls = self.fails = 0
        self.fns = {}


_CACHE: dict = {}
_NOFUNCS: dict = {}
#: numbers of translated pieces run and given back to the interpreter (for tests and measurements)
STATS = {"run": 0, "bail": 0, "built": 0, "refused": 0}


def _entry(node, stmts):
    e = _CACHE.get(id(node))
    if e is None or e.node is not node:
        if len(_CACHE) > 3000:
            _CACHE.clear()
        e = _CACHE[id(node)] = _Entry(node, stmts)
    return e


def _run(I, node, stmts, sc, rt, vals, outs=None, base=False, loop=False, depth=0):
    """Run a piece in scope ``sc``: (values to assign, whether it ended with ``return``), or None: the interpreter has to run it.
    Nothing has changed in the second case, except the streams when ``rt`` belongs to a piece around this one (which gives up too)."""
    ent = _entry(node, stmts)
    info = ent.info
    if info.dyn or ent.fails > 8:
        return None
    gl = sc.global_names
    vars_, kinds = sc.vars, {}
    for n in info.names:
        if n in gl:
            return None
        v = vars_.get(n, _ml)
        kinds[n] = "-" if v is _ml else _kind(v)
    fields, fkinds = {}, {}
    for p, nd in info.fields.items():
        root = p.split(".")[0]
        try:
            if root in info.assigned or I.getvar(sc, root) is _ml._MISSING:
                raise _Bail
            v = I.ev(nd, sc)
            fkinds[p] = k = _kind(v)
            if k != "U" and k != "H":
                fields[p] = v
            else:
                fkinds[p] = "U"
        except _STOP:
            fkinds[p] = "U"
    lo = None
    if vals is not None:
        try:
            if not all(type(v) is _F for v in vals):
                return None
            ints = [int(v) for v in vals]
            if ints == vals and max(ints) < _LIM and min(ints) > -_LIM and not any(v == 0 and math.copysign(1, v) < 0 for v in vals):
                lo = max(-1, min(3, min(ints)))
                vals = ints
            else:
                vals = [float(v) for v in vals]
        except (ValueError, OverflowError):
            vals = [float(v) for v in vals]
    funcs = sc.funcs or _NOFUNCS
    key = (tuple(kinds.values()), tuple(fkinds.values()), lo, base, outs, sc.nargin, sc.nargout, id(funcs))
    fn = ent.fns.get(key, False)
    if fn is not False and fn is not None and (fn[2] is not funcs or fn[3] is not I.dir_files()):
        d = I.dir_files()
        if fn[2] is not funcs or any(n in d for n in fn[0].builtins):
            fn = False
        else:
            fn[3] = d
    if fn is False:
        f = _build(I, info, stmts, kinds, fkinds, lo, base, outs, sc, loop)
        STATS["built" if f is not None else "refused"] += 1
        if f is None:
            ent.fails += 1
        if len(ent.fns) > 20:
            ent.fns.clear()
        fn = ent.fns[key] = None if f is None else [f, 0, funcs, I.dir_files()]
    if fn is None:
        return None
    err = np.geterr()
    if any(v != "ignore" for v in err.values()):
        return None
    own = rt is None
    if own:
        rt = _Runtime(I)
        rt.depth = depth
    try:
        out, steps, ret = fn[0](vals, vars_, fields, rt, sc)
        rt.steps += steps
        if I.steps + rt.steps > _ml.MAX_STEPS or (not _nan_rules() and any(_has_nan(v) for v in out.values())):
            raise _Bail
    except _STOP as exc:
        fn[1] += 1
        if fn[1] > 2:
            ent.fns[key] = None                    # this piece leaves the subset at every run
            ent.fails += 1
        if own:
            rt.close(back=True)
            STATS["bail"] += 1
            STATS["why"] = exc
        return None
    except BaseException:
        if own:
            rt.close(back=True)
        raise
    if own:
        rt.close(back=False)
        I.steps += rt.steps
        STATS["run"] += 1
    return out, ret


def _store(sc, out):
    for n, v in out.items():
        sc.vars[n] = v


def for_plan(s, n):
    """Pass of the loop at which a translation is first tried, or None (``n`` passes)."""
    if not ENABLED or n < 3:
        return None
    ent = _entry(s, [s])
    if ent.info.dyn or ent.fails > 8:
        return None
    ent.work += n * ent.info.nstat
    return 1 if ent.work >= max(THRESHOLD, PASSES * ent.info.nstat) else None


def next_try(k):
    """After a failed try at pass ``k``: the types of the variables may settle later."""
    return 12 * k + 4


def run_for(I, s, sc, values, k, base=False):
    """The passes ``values[k:]`` of the loop ``s``: None (not run) or whether the loop ended with ``return``."""
    if len(values) - k < 2:
        return None
    r = _run(I, s, [s], sc, None, values[k:], base=base, loop=True)
    if r is None:
        return None
    _store(sc, r[0])
    return r[1]


def while_plan(s):
    if not ENABLED:
        return None
    ent = _entry(s, [s])
    if ent.info.dyn or ent.fails > 8:
        return None
    need = max(THRESHOLD, PASSES * ent.info.nstat)
    return 1 if ent.work >= need else 1 + need // (1 + ent.info.nstat)


def while_done(s, passes):
    ent = _entry(s, [s])
    ent.work += passes * ent.info.nstat


def run_while(I, s, sc, base=False):
    """The rest of the loop ``s`` from the test of its condition on."""
    r = _run(I, s, [s], sc, None, None, base=base, loop=True)
    if r is None:
        return None
    _store(sc, r[0])
    return r[1]


def run_function(I, f, funcs, args, nout, rt=None, depth=0):
    """The outputs of ``f(args)`` or None (the interpreter has to call it)."""
    if any(type(x) is not _ml.FuncDef for x in funcs.values()):          # nested functions: the interpreter's scopes
        return None
    if "varargin" in f.ins or "varargout" in f.outs or len(args) > len(f.ins) or nout > len(f.outs) or not f.outs:
        return None
    sc = _ml.Scope(funcs=funcs)
    for n, v in zip(f.ins, args):
        if n != "~":
            sc.vars[n] = v
    sc.nargin, sc.nargout = len(args), nout
    outs = tuple(f.outs[:max(nout, 1)])
    r = _run(I, f, f.body, sc, rt, None, outs=outs, depth=depth)
    if r is None:
        return None
    try:
        return [r[0][o] for o in outs]
    except KeyError:                                 # an output that is not assigned
        return None


def try_function(I, f, funcs, args, nout):
    """For the interpreter's calls: a function is translated once it has been called for a while."""
    ent = _entry(f, f.body)
    ent.calls += 1
    if ent.calls * ent.info.nstat < THRESHOLD or ent.calls < PASSES or ent.info.dyn or ent.fails > 8:
        return None
    if I.depth + 1 > 60:
        return None
    return run_function(I, f, funcs, args, max(nout, 0), depth=1)
