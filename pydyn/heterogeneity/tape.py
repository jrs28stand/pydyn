# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The model's equations as Dynare's preprocessor writes them (``+<name>/dynamic_het1_resid.m``, ``dynamic_het1_g1.m``,
``dynamic_het1_set_auxiliary_variables.m``, ``dynamic_resid.m`` ... with their temporary terms), turned into instruction tapes.

A tape is a list of ``(operation, target, left, right)`` on numbered registers.  ``_ckernels/hank.c`` runs it point by point; without the
kernels :meth:`Tape.run` runs it on numpy vectors, one element per grid point.  The operations are those of the MATLAB text in its order, so
that the results have the bits Dynare's function gives under Octave; an operation that occurs twice is done once."""
from __future__ import annotations

import ctypes

import numpy as np

from .. import _ckernel
from .. import matlab as _ml
from ..matlab import MatlabError

#: the codes of the enum in hank.c
OPS = {n: k for k, n in enumerate(
    "+ - * / ^ neg exp log log10 sqrt abs sign sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh max min erf erfc "
    "< <= > >= == ~= cbrt gamma getPowerDeriv normpdf".split())}
_UNARY = {"exp", "log", "log10", "sqrt", "abs", "sign", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh",
          "atanh", "erf", "erfc"}
_CONST = {"Inf": np.inf, "inf": np.inf, "NaN": np.nan, "nan": np.nan, "pi": np.pi}


def _numpy_op(op, a, b, k):
    from scipy import special
    f = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "^": np.power, "max": np.fmax, "min": np.fmin, "<": np.less,
         "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal, "==": np.equal, "~=": np.not_equal}.get(op)
    if f is not None:
        return np.asarray(f(a, b), float)
    if op == "neg":
        return -a
    if op == "erf":
        return special.erf(a)
    if op == "erfc":
        return special.erfc(a)
    if op == "cbrt":
        return np.cbrt(a)
    if op == "normpdf":
        return np.exp(-(a * a) / 2) / 2.5066282746310002
    if op == "getPowerDeriv":
        zero = (np.abs(a) < 1e-12) & (b >= 0) & (k > b) & (np.abs(b - np.round(b)) < 1e-12)
        d = np.power(a, b - k)
        for i in range(int(k)):
            d = d * (b - i)
        return np.where(zero, 0.0, d)
    names = {"asin": "arcsin", "acos": "arccos", "atan": "arctan", "asinh": "arcsinh", "acosh": "arccosh", "atanh": "arctanh"}
    return getattr(np, names.get(op, op))(a)


class Builder:
    """Registers and instructions of one group of functions.  ``inputs``: ``{array name: size}``; their elements are the first registers."""

    def __init__(self, inputs):
        self.first, n = {}, 0
        for name, size in inputs.items():
            self.first[name] = n
            n += int(size)
        self.sizes = dict(inputs)
        self.n_in = n
        self.values = [0.0] * n            # start values: 0 for the inputs, the numbers for the constants
        self.ins = []                      # (op, target, left, right)
        self.known = {}                    # (op, left, right) -> register
        self.consts = {}
        self.deps = [frozenset((self._array_of(i), i)) for i in range(n)]      # what a register depends on

    def _array_of(self, i):
        return next(k for k in reversed(self.first) if self.first[k] <= i)

    def reg(self, name, i):
        if not 1 <= i <= self.sizes[name]:
            raise MatlabError(f"index ({i}): out of bound {self.sizes[name]} ({name})")
        return self.first[name] + i - 1

    def _new(self, v, deps):
        self.values.append(v)
        self.deps.append(deps)
        return len(self.values) - 1

    def const(self, v):
        v = float(v)
        key = np.float64(v).tobytes()
        r = self.consts.get(key)
        if r is None:
            r = self.consts[key] = self._new(v, frozenset())
        return r

    def op(self, name, a, b=None):
        b = a if b is None else b
        key = (name, a, b)
        r = self.known.get(key)
        if r is None:
            r = self.known[key] = self._new(0.0, self.deps[a] | self.deps[b])
            self.ins.append((OPS[name], r, a, b))
        return r

    # ------------------------------------------------------------------ expressions
    def expr(self, e, env):
        """The register of the MATLAB expression ``e`` (a node of pydyn.matlab's parser); ``env``: (array, index) -> register."""
        t = type(e)
        if t is _ml.Num:
            return self.const(e.v)
        if t is _ml.Id and e.name in _CONST:
            return self.const(_CONST[e.name])
        if t is _ml.Unop and e.op == "()":
            return self.expr(e.e, env)
        if t is _ml.Unop and e.op in ("-", "+"):
            r = self.expr(e.e, env)
            return self.op("neg", r) if e.op == "-" else r
        if t is _ml.Binop and e.op in ("+", "-", "*", "/", "^", "<", "<=", ">", ">=", "==", "~=", "!="):
            return self.op("~=" if e.op == "!=" else e.op, self.expr(e.l, env), self.expr(e.r, env))
        if t is _ml.Index and type(e.base) is _ml.Id and not e.brace:
            f, a = e.base.name, e.args
            if f == "T" or f in self.first:
                i = int(a[0].v)
                r = env.get((f, i))
                if r is None:
                    if f == "T":
                        raise MatlabError(f"undefined temporary term T({i})")
                    r = self.reg(f, i)
                return r
            if f in _UNARY and len(a) == 1:
                return self.op(f, self.expr(a[0], env))
            if f in ("max", "min") and len(a) == 2:
                return self.op(f, self.expr(a[0], env), self.expr(a[1], env))
            if f == "nthroot" and len(a) == 2 and type(a[1]) is _ml.Num and a[1].v == 3:
                return self.op("cbrt", self.expr(a[0], env))
            if f == "getPowerDeriv" and len(a) == 3 and type(a[2]) is _ml.Num:
                x, p = self.expr(a[0], env), self.expr(a[1], env)
                k = float(a[2].v)
                key = ("getPowerDeriv", x, p, k)
                r = self.known.get(key)
                if r is None:                   # the exponent and the order stand side by side (hank.c)
                    q = self._new(0.0, self.deps[p])
                    self._new(k, frozenset())
                    self.ins.append((OPS["+"], q, p, self.const(0.0)))
                    r = self.known[key] = self._new(0.0, self.deps[x] | self.deps[p])
                    self.ins.append((OPS["getPowerDeriv"], r, x, q))
                return r
            if f in ("normcdf", "normpdf") and len(a) in (1, 3):
                x, s = self.expr(a[0], env), None
                if len(a) == 3:
                    s = self.expr(a[2], env)
                    x = self.op("/", self.op("-", x, self.expr(a[1], env)), s)
                if f == "normcdf":
                    return self.op("/", self.op("erfc", self.op("/", self.op("neg", x), self.const(1.4142135623730951))), self.const(2.0))
                r = self.op("normpdf", x)
                return r if s is None else self.op("/", r, s)
            raise MatlabError(f"the function {f} in an equation of a model with heterogeneous agents is not supported by pydyn")
        name = getattr(getattr(e, "base", e), "name", "")
        if str(name).startswith("TEF"):                 # the preprocessor's variables for the values of external functions
            raise MatlabError("external functions in the equations of a model with heterogeneous agents are not supported by pydyn")
        raise MatlabError("an equation of the model with heterogeneous agents holds an expression that pydyn does not know")

    # ------------------------------------------------------------------ functions
    def function(self, texts, target, env=None, step=None):
        """The assignments ``target(i) = ...`` of the generated functions ``texts`` (the files of the temporary terms first): ``{i: register}``.
        ``step``: only the statements of ``if step == <step>``.  An assigned element of an input array replaces it in what follows."""
        env = {} if env is None else env
        out = {}

        def stmts(body):
            for s in body:
                if type(s) is _ml.If:
                    for cond, sub in s.clauses:
                        if step is not None and type(cond) is _ml.Binop and type(cond.l) is _ml.Id and cond.l.name == "step":
                            if int(cond.r.v) == step:
                                stmts(sub)
                    continue
                if type(s) is not _ml.Assign or len(s.targets) != 1:
                    continue
                x = s.targets[0]
                if type(x) is not _ml.Index or type(x.base) is not _ml.Id or x.base.name not in ("T", target):
                    continue
                i = int(x.args[0].v)
                r = self.expr(s.rhs, env)
                env[(x.base.name, i)] = r
                if x.base.name == target:
                    out[i] = r

        for text in texts:
            _, funcs = _ml.parse(text)
            for f in funcs.values():
                stmts(f.body)
        return out

    def tape(self, outputs, without=()):
        """The :class:`Tape` with the instructions that the registers ``outputs`` need, in order; ``without``: registers computed before."""
        need, keep = set(outputs), []
        have = set(without)
        for ins in reversed(self.ins):
            _, r, a, b = ins
            if r in need and r not in have:
                keep.append(ins)
                need.add(a)
                need.add(b)
        keep.reverse()
        return Tape(self, keep, list(outputs))


class Tape:
    def __init__(self, builder, ins, outputs):
        self.b = builder
        self.list = ins
        self.ins = np.array(ins, np.int32).reshape(-1, 4)
        self.out = np.array(outputs, np.int32)

    def registers(self, **inputs):
        """The register file: the constants, and the arrays given."""
        r = np.array(self.b.values, float)
        for k, v in inputs.items():
            v = np.asarray(v, float).ravel(order="F")
            i = self.b.first[k]
            n = min(v.size, self.b.sizes[k])
            r[i:i + n] = v[:n]
        return r

    def run(self, r, names=(), values=None):
        """The outputs (n_out x points) for the registers ``r``; the arrays ``names`` differ between the points: ``values`` (their elements x
        points).  The instructions that do not depend on them run once."""
        rin = np.array([self.b.first[k] + i for k in names for i in range(self.b.sizes[k])], np.int32)
        if not len(rin):
            values = np.zeros((0, 1))
        X = np.asfortranarray(values, dtype=float)
        n = X.shape[1]
        vary = set(names)
        once = [q for q in self.list if not (self.b.deps[q[1]] & vary)]
        each = [q for q in self.list if self.b.deps[q[1]] & vary]
        L = _ckernel.lib()
        r = r.copy()
        if L is not None:
            out = np.empty((len(self.out), n), order="F")
            q1, q2 = (np.array(q, np.int32).reshape(-1, 4) for q in (once, each))
            z = np.zeros(1, np.int32)
            L.pydyn_hk_eval(len(q1), q1.ctypes.data, r.ctypes.data, 1, 0, z.ctypes.data, None, 0, z.ctypes.data, None)
            L.pydyn_hk_eval(len(q2), q2.ctypes.data, r.ctypes.data, n, len(rin), rin.ctypes.data, X.ctypes.data, len(self.out), self.out.ctypes.data,
                            out.ctypes.data)
            return out
        reg = [np.float64(v) for v in r]
        for k, i in enumerate(rin):
            reg[i] = X[k]
        self.run_numpy(reg)
        return np.array([np.broadcast_to(reg[i], (n,)) for i in self.out]).reshape(len(self.out), n)

    def run_numpy(self, reg, order=None):
        names = list(OPS)
        with np.errstate(all="ignore"):
            for o, t, a, b in self.list:
                reg[t] = _numpy_op(names[o], reg[a], reg[b], self.b.values[b + 1] if names[o] == "getPowerDeriv" else None)


def pointer(a):
    return a.ctypes.data_as(ctypes.c_void_p)
