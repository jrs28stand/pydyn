# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Straight-line MATLAB functions compiled once to Python.

The preprocessor writes, for every block of a decomposed model, a function ``dynamic_<k>.m`` (``static_<k>.m``) that is a list of
assignments ``T(i) = <arithmetic>``, ``residual(i) = ...``, ``g1_v(i) = ...`` on column vectors, plus ``if nargout > 3``.  The
interpreter (:mod:`pydyn.matlab`) walks the syntax tree of these functions on every call (thousands of statements, ~10 ms a call);
here the function is translated once into a Python function and run as such.

Exactness is a matter of construction and of guards, never of guesses:

* The translation is by *abstract interpretation with the concrete argument signature* (dtype and shape of every argument).  Every
  expression has a statically known kind: ``S`` (a ``numpy.float64`` scalar, what the interpreter holds), ``A`` (a float64 2-D
  array of known shape) or ``U`` (an opaque value that is only handed to a built-in, e.g. the result of ``sparse``).  A construct
  outside the subset (loops, calls of other functions, comparisons, matrix operations, indexing that is not a constant in-range
  linear subscript, growth of an array, ...) makes the whole function ineligible: it is then run by the interpreter, as before.
* Scalar arithmetic is the arithmetic of ``numpy.float64`` objects, i.e. exactly the operation the interpreter applies to the same
  two objects (``plus``/``times``... call ``np.add``/``np.multiply`` on them); ``^`` is the interpreter's ``_pow`` (the C library's
  ``pow``, a complex result is an error); the built-ins are the interpreter's own built-ins, looked up at call time.
* Anything that deviates at run time (an argument whose type or shape differs from the signature, a built-in that returns another
  kind, an error of any sort, a complex result) raises inside the compiled function and the call is *re-run by the interpreter*,
  which produces the error or the value as before.  The functions are pure (their arguments are copied before they are written),
  so the re-run is transparent.
"""
from __future__ import annotations

import numpy as np

from . import matlab as _ml

#: elementary built-ins that return a scalar for scalar arguments (checked at run time)
_SCALAR_BUILTINS = frozenset({"exp", "log", "log2", "log10", "sqrt", "abs", "getPowerDeriv", "sin", "cos", "tan", "sinh", "cosh",
                              "tanh", "asin", "acos", "atan"})
#: built-ins whose result is only passed on (kind U)
_OPAQUE_BUILTINS = frozenset({"sparse"})
_CONSTRUCTORS = frozenset({"NaN", "nan", "zeros", "ones"})

_F = np.float64


class _Mismatch(Exception):
    """A run-time deviation from what the translation assumed: the interpreter takes over."""


class _Ineligible(Exception):
    pass


def _pw(a, b):
    """``a ^ b`` of two scalars: the interpreter's ``_pow`` (C library pow; a negative base with a fractional exponent is complex)."""
    r = a ** b
    if r != r and a == a and b == b:
        _ml._cplx()
    return r


def _bs(f, I, a):
    r = f(I, a, 1)
    if type(r) is list:
        if len(r) != 1:
            raise _Mismatch
        r = r[0]
    if type(r) is not _F:
        raise _Mismatch
    return r


def _bu(f, I, a):
    r = f(I, a, 1)
    if type(r) is list:
        if len(r) != 1:
            raise _Mismatch
        r = r[0]
    return r


def _ba(f, I, a, shape):
    r = _bu(f, I, a)
    if type(r) is not np.ndarray or r.dtype != np.float64 or r.shape != shape:
        raise _Mismatch
    return r


def signature(args):
    """Hashable description of the arguments (type, dtype, shape), the key under which a translation is valid."""
    out = []
    for a in args:
        t = type(a)
        if t is np.ndarray:
            out.append((t, a.dtype.str, a.shape))
        else:
            out.append((t,))
    return tuple(out)


def _arg_kind(s):
    if s[0] is np.ndarray and s[1] == "<f8" and len(s[2]) == 2:
        return ("A", s[2])
    if s[0] is _F:
        return ("S",)
    return ("U",)


class _Gen:
    def __init__(self, interp, f, funcs, sig, nargout):
        self.I, self.f, self.funcs, self.nargout = interp, f, funcs, nargout
        self.lines = []
        self.consts = {}
        self.env = {}
        self.owned = set()
        self.flat = set()
        self.positions = {}          # array variable -> flat positions written by the function (0-based)

    # ---- helpers
    def const(self, v):
        key = id(v)
        if key not in self.consts:
            self.consts[key] = (f"_c{len(self.consts)}", v)
        return self.consts[key][0]

    @staticmethod
    def var(name):
        return "v_" + name

    def emit(self, s):
        self.lines.append("    " + s)

    def free_builtin(self, name):
        """Whether ``name`` is the interpreter's built-in here (not shadowed by a function of the file or of the folder)."""
        return (name in _ml.BUILTINS and name not in _ml.LAZY and name not in self.funcs and name not in self.I.dir_files()
                and name not in self.env)

    # ---- program
    def run(self, sig):
        f = self.f
        if "varargin" in f.ins or "varargout" in f.outs or len(sig) != len(f.ins) or self.nargout < 1:
            raise _Ineligible("signature")
        if self.nargout > len(f.outs):
            raise _Ineligible("outputs")
        self.written, self.indexed = set(), set()
        self.prescan(f.body)
        for name, s in zip(f.ins, sig):
            if name == "~":
                continue
            self.env[name] = _arg_kind(s)
        params = ["I"] + [self.var(n) if n != "~" else f"_u{i}" for i, n in enumerate(f.ins)]
        for name in f.ins:
            if name != "~" and self.env[name][0] == "A":
                if name in self.written:
                    shp = self.env[name][1]
                    if shp[0] * shp[1] < 2:
                        raise _Ineligible("write into an array of fewer than two elements")
                    self.emit(f"{self.var(name)} = np.array({self.var(name)}, order='F')")
                    self.owned.add(name)
                    self.positions[name] = set()
                    self.flatten(name)
                elif name in self.indexed:
                    self.flatten(name)
        self.block(f.body)
        outs = f.outs[:self.nargout]
        for o in outs:
            if o not in self.env:
                raise _Ineligible("unassigned output")
        # A NaN result is re-computed by the interpreter: which of two NaN operands an operation returns (hence the sign of the NaN
        # in the result) is the machine code's choice and differs between numpy's scalar operators and its ufuncs.  Without a NaN
        # in a result no NaN can have influenced it, and the values are those of the IEEE operations.
        for o in list(self.positions) + [o for o in outs if self.env[o] == ("S",)]:
            kind = self.env[o]
            if kind == ("S",):
                self.emit(f"if {self.var(o)} != {self.var(o)}:\n        raise _Mismatch")
            elif kind[0] == "A" and self.positions.get(o):
                pos = sorted(self.positions[o])
                if len(pos) == kind[1][0] * kind[1][1]:
                    self.emit(f"if np.isnan({self.var(o)}_f).any():\n        raise _Mismatch")
                else:
                    self.consts[("pos", o)] = (f"_pos_{o}", np.array(pos, dtype=np.intp))
                    self.emit(f"if np.isnan({self.var(o)}_f[_pos_{o}]).any():\n        raise _Mismatch")
        self.emit("return [" + ", ".join(self.var(o) for o in outs) + "]")
        src = f"def _fn({', '.join(params)}):\n" + "\n".join(self.lines) + "\n"
        return src

    def flatten(self, name):
        v = self.var(name)
        self.emit(f"{v}_f = {v}.reshape(-1, order='F')")
        self.flat.add(name)

    def prescan(self, stmts):
        for s in stmts:
            t = type(s)
            if t is _ml.Assign:
                for tg in s.targets:
                    if type(tg) is _ml.Index and type(tg.base) is _ml.Id:
                        self.written.add(tg.base.name)
                        self.indexed.add(tg.base.name)
                self.scan_expr(s.rhs)
            elif t is _ml.If:
                for _, body in s.clauses:
                    self.prescan(body)
                self.prescan(s.orelse)

    def scan_expr(self, e):
        t = type(e)
        if t is _ml.Index:
            if type(e.base) is _ml.Id:
                self.indexed.add(e.base.name)
            for a in e.args:
                self.scan_expr(a)
        elif t is _ml.Unop:
            self.scan_expr(e.e)
        elif t is _ml.Binop:
            self.scan_expr(e.l)
            self.scan_expr(e.r)

    # ---- statements
    def block(self, stmts):
        for s in stmts:
            t = type(s)
            if t is _ml.Assign:
                self.assign(s)
            elif t is _ml.If:
                self.fold_if(s)
            else:
                raise _Ineligible(f"statement {t.__name__}")

    def fold_if(self, s):
        for cond, body in s.clauses:
            if self.fold_cond(cond):
                return self.block(body)
        self.block(s.orelse)

    def fold_cond(self, c):
        ops = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
               "==": lambda a, b: a == b, "~=": lambda a, b: a != b}
        if type(c) is _ml.Binop and c.op in ops and type(c.l) is _ml.Id and c.l.name == "nargout" and "nargout" not in self.env \
                and type(c.r) is _ml.Num:
            return bool(ops[c.op](float(self.nargout), float(c.r.v)))
        raise _Ineligible("condition")

    def assign(self, s):
        if s.brk or len(s.targets) != 1 or s.targets[0] is None:
            raise _Ineligible("multiple assignment")
        tg, rhs = s.targets[0], s.rhs
        if type(rhs) is _ml.Matrix:
            raise _Ineligible("matrix literal")
        if type(tg) is _ml.Id:
            code, kind = self.expr(rhs, top=True)
            name = tg.name
            if name in ("nargin", "nargout") or (name in self.env and self.env[name] != kind):
                raise _Ineligible("variable changes kind")
            self.emit(f"{self.var(name)} = {code}")
            self.env[name] = kind
            if kind[0] == "A":
                shp = kind[1]
                if name in self.written and not (shp[0] == 1 or shp[1] == 1):
                    self.emit(f"{self.var(name)} = np.array({self.var(name)}, order='F')")
                if name in self.indexed or name in self.written:
                    self.flatten(name)
                self.owned.add(name)
                self.positions[name] = set()
            return
        if type(tg) is _ml.Index and not tg.brace and type(tg.base) is _ml.Id and len(tg.args) == 1 and type(tg.args[0]) is _ml.Num:
            name = tg.base.name
            kind = self.env.get(name)
            if kind is None or kind[0] == "U":
                raise _Ineligible("indexed assignment to an undefined or opaque variable")
            k = self.index_const(tg.args[0].v)
            code, rk = self.expr(rhs)
            if rk != ("S",):
                raise _Ineligible("non-scalar right-hand side")
            if kind[0] == "S":
                if k != 1:
                    raise _Ineligible("growth")
                self.emit(f"{self.var(name)} = {code}")
                return
            size = kind[1][0] * kind[1][1]
            if not 1 <= k <= size or name not in self.owned:
                raise _Ineligible("index out of range or not an owned array")
            self.emit(f"{self.var(name)}_f[{k - 1}] = {code}")
            self.positions.setdefault(name, set()).add(k - 1)
            return
        raise _Ineligible("assignment target")

    @staticmethod
    def index_const(v):
        if type(v) is not _F or v != int(v) or v < 1:
            raise _Ineligible("subscript")
        return int(v)

    # ---- expressions: (python code, kind)
    def expr(self, e, top=False):
        t = type(e)
        if t is _ml.Num:
            if type(e.v) is not _F:
                raise _Ineligible("number")
            return self.const(e.v), ("S",)
        if t is _ml.Id:
            kind = self.env.get(e.name)
            if kind is None:
                raise _Ineligible(f"undefined {e.name}")
            if kind != ("S",):
                raise _Ineligible("array in an expression")
            return self.var(e.name), kind
        if t is _ml.Unop:
            if e.op == "()":
                c, k = self.expr(e.e)
                return c, k
            if e.op == "-":
                c, k = self.expr(e.e)
                if k != ("S",):
                    raise _Ineligible("unary minus of an array")
                return f"(-{c})", k
            raise _Ineligible(f"unary {e.op}")
        if t is _ml.Binop:
            ops = {"+": "+", "-": "-", "*": "*", ".*": "*", "/": "/", "./": "/"}
            if e.op in ops or e.op in ("^", ".^"):
                a, ka = self.expr(e.l)
                b, kb = self.expr(e.r)
                if ka != ("S",) or kb != ("S",):
                    raise _Ineligible("operands that are not scalars")
                if e.op in ("^", ".^"):
                    return f"_pw({a}, {b})", ("S",)
                return f"({a} {ops[e.op]} {b})", ("S",)
            raise _Ineligible(f"operator {e.op}")
        if t is _ml.Index and not e.brace and type(e.base) is _ml.Id:
            name = e.base.name
            if name in self.env:
                kind = self.env[name]
                if kind[0] != "A" or len(e.args) != 1 or type(e.args[0]) is not _ml.Num:
                    raise _Ineligible("index")
                k = self.index_const(e.args[0].v)
                if not 1 <= k <= kind[1][0] * kind[1][1] or name not in self.flat:
                    raise _Ineligible("index out of range")
                return f"{self.var(name)}_f[{k - 1}]", ("S",)
            return self.builtin(name, e.args)
        raise _Ineligible(f"expression {t.__name__}")

    def builtin(self, name, argnodes):
        if not self.free_builtin(name):
            raise _Ineligible(f"function {name}")
        codes, kinds = [], []
        for a in argnodes:
            if type(a) is _ml.ColonAll:
                raise _Ineligible("colon argument")
            if type(a) is _ml.Id and a.name in self.env:      # an array handed over as it is (the interpreter passes the object)
                codes.append(self.var(a.name))
                kinds.append(self.env[a.name])
                continue
            c, k = self.expr(a)
            codes.append(c)
            kinds.append(k)
        args = "[" + ", ".join(codes) + "]"
        if name in _CONSTRUCTORS:
            if not argnodes or any(type(a) is not _ml.Num for a in argnodes):
                raise _Ineligible("constructor with computed dimensions")
            trial = _ml.BUILTINS[name](self.I, [a.v for a in argnodes], 1)
            if type(trial) is _F:
                return f"_bs(_BI[{name!r}], I, {args})", ("S",)
            if type(trial) is np.ndarray and trial.dtype == np.float64 and trial.ndim == 2:
                return f"_ba(_BI[{name!r}], I, {args}, {trial.shape!r})", ("A", trial.shape)
            raise _Ineligible("constructor result")
        if name in _SCALAR_BUILTINS and all(k == ("S",) for k in kinds):
            return f"_bs(_BI[{name!r}], I, {args})", ("S",)
        if name in _OPAQUE_BUILTINS:
            return f"_bu(_BI[{name!r}], I, {args})", ("U",)
        raise _Ineligible(f"built-in {name}")


def build(interp, f, funcs, sig, nargout):
    """The compiled function for the argument signature ``sig`` and ``nargout``, or None if the function is outside the subset."""
    g = _Gen(interp, f, funcs, sig, nargout)
    try:
        src = g.run(sig)
    except _Ineligible:
        return None
    ns = {"np": np, "_pw": _pw, "_bs": _bs, "_bu": _bu, "_ba": _ba, "_BI": _ml.BUILTINS, "_Mismatch": _Mismatch}
    for name, v in g.consts.values():
        ns[name] = v
    exec(compile(src, f"<matlab:{f.name}>", "exec"), ns)  # noqa: S102 - generated from a parsed MATLAB function
    ns["_fn"].source = src
    return ns["_fn"]


# cache: id(FuncDef) -> (FuncDef, id(funcs), {(nargout, signature): fn or None})
_CACHE: dict = {}


def try_call(interp, f, funcs, args, nargout):
    """The outputs of ``f(args)`` as the interpreter's ``call_user`` returns them, or None when the interpreter must run it."""
    ent = _CACHE.get(id(f))
    if ent is None or ent[0] is not f or ent[1] != id(funcs):
        ent = _CACHE[id(f)] = (f, id(funcs), {})
    key = (nargout, signature(args))
    fn = ent[2].get(key, False)
    if fn is False:
        fn = ent[2][key] = build(interp, f, funcs, key[1], nargout)
    if fn is None:
        return None
    try:
        return fn(interp, *args)
    except Exception:  # noqa: BLE001 - whatever it was, the interpreter reproduces the value or the error
        return None
