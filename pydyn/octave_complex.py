# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Model code evaluated with Octave's scalar semantics, complex results included.

Dynare's generated model files (``steadystate.m``, ``static_resid.m``, ``dynamic_g1.m`` ...) run in Octave, where a negative
number raised to a non-integer power, the log of a negative number or the square root of a negative number give a complex
number and the computation goes on in complex arithmetic.  Dynare then rejects the parameter vector with an error code that
depends on where the complex numbers ended (``evaluate_steady_state_file.m``: info 19 with the residuals' sum of squares,
``evaluate_steady_state.m``: 21 with the sum of the squared imaginary parts, 22 for NaN, ``stochastic_solvers.m``: 6 with the
squared imaginary parts of the Jacobian, 10 for Inf, 8 for NaN), and the penalty an optimiser sees is computed from these
numbers.  pydyn's ordinary evaluation is real (numpy gives NaN).  This module evaluates the same generated Python code with
:class:`OV` values that follow Octave 8.4 operation by operation:

* ``a ^ b`` is Octave's ``xpow``: real ``pow`` unless ``a < 0`` and ``b`` is not an integer, then libstdc++'s
  ``std::pow(complex, double)`` (``polar(exp(b re(log z)), b im(log z))`` with glibc's ``clog``); a complex base with an
  integer exponent is raised by repeated squaring (``std::pow(complex, int)``); complex exponents use ``cpow``;
* products and quotients of two complex numbers are GCC's (``__muldc3`` fallback, ``__divdc3``); a complex number and a real
  one combine component by component (std::complex's mixed operators); ``real / complex`` is ``__divdc3``;
* ``log`` of a negative real is ``(log(-x), pi)`` (Octave's ``rc_log``), ``sqrt`` of a negative real is ``(0, sqrt(-x))``;
  ``exp``, ``log``, ``sqrt``, ``abs`` of a complex number are glibc's ``cexp``, ``clog``, ``csqrt``, ``cabs``;
* every result whose imaginary part is zero is real again (Octave narrows complex values with a zero imaginary part).

The complex functions are those of the C library and libgcc, called through the compiled helper
``_ckernels/octave_cplx.c``.  Without it the module is not available (:func:`available`), and callers keep pydyn's
previous behaviour.
"""
from __future__ import annotations

import ctypes
import math

import numpy as np

__all__ = ["OV", "available", "namespace", "wrap", "unwrap"]

_L = None
_D = ctypes.c_double


def _lib():
    global _L
    if _L is None:
        _L = False
        try:
            from . import _ckernel
            L = _ckernel.lib()
            if L is not None and hasattr(L, "pydyn_oc_mul"):
                for nm in ("pydyn_oc_abs", "pydyn_oc_pow_rr", "pydyn_oc_log_r", "pydyn_oc_exp_r"):
                    getattr(L, nm).restype = _D
                _L = L
        except Exception:  # noqa: BLE001 - no compiled helper: not available
            _L = False
    return _L


def available() -> bool:
    """True when the compiled helper (glibc's complex functions, libgcc's complex division) can be called."""
    return bool(_lib())


_OUT = (_D * 2)()


def _call2(fn, *args):
    getattr(_lib(), fn)(*[_D(a) if isinstance(a, float) else a for a in args], _OUT)
    return _OUT[0], _OUT[1]


def _xisint(b):
    """Octave's xisint: an integer that fits an int."""
    return b == b and math.isfinite(b) and float(round(b)) == b and -2147483648 < b < 2147483647


class OV:
    """An Octave scalar: real (``im == 0``) or complex."""
    __slots__ = ("re", "im")
    __array_ufunc__ = None

    def __init__(self, re, im=0.0):
        self.re = float(re)
        self.im = float(im)

    # ------------------------------------------------------------------ helpers
    @property
    def real(self):
        return self.im == 0.0

    def __repr__(self):
        return f"OV({self.re!r}, {self.im!r})" if not self.real else f"OV({self.re!r})"

    @staticmethod
    def _c(x):
        if isinstance(x, OV):
            return x
        if isinstance(x, (bool, int, float, np.floating, np.integer)):
            return OV(float(x))
        if isinstance(x, (complex, np.complexfloating)):
            return OV(x.real, x.imag)
        return NotImplemented

    # ------------------------------------------------------------------ arithmetic
    def __add__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return _add(self, o)

    def __radd__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return _add(o, self)

    def __sub__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return _sub(self, o)

    def __rsub__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return _sub(o, self)

    def __mul__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return _mul(self, o)

    def __rmul__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return _mul(o, self)

    def __truediv__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return _div(self, o)

    def __rtruediv__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return _div(o, self)

    def __pow__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return xpow(self, o)

    def __rpow__(self, o):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return xpow(o, self)

    def __neg__(self):
        return OV(-self.re, -self.im)

    def __pos__(self):
        return self

    def _cmp(self, o, op):
        o = OV._c(o)
        if o is NotImplemented:
            return o
        return op(self.re, o.re)             # Octave compares the real parts

    def __lt__(self, o):
        return self._cmp(o, float.__lt__)

    def __le__(self, o):
        return self._cmp(o, float.__le__)

    def __gt__(self, o):
        return self._cmp(o, float.__gt__)

    def __ge__(self, o):
        return self._cmp(o, float.__ge__)

    def __float__(self):
        if not self.real:
            raise TypeError("complex value where a real one is needed")
        return self.re

    def __bool__(self):
        return self.re != 0.0 or self.im != 0.0


def _real(x):
    return OV(x)


def _fdiv(a, b):
    """IEEE division of two doubles (Python raises on a zero divisor)."""
    if b == 0.0:
        if a != a or a == 0.0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _add(x, y):
    if y.im == 0.0:
        return OV(x.re + y.re, x.im)              # complex + double: (re + t, im)
    if x.im == 0.0:
        return OV(x.re + y.re, y.im)
    return OV(x.re + y.re, x.im + y.im)


def _sub(x, y):
    if y.im == 0.0:
        return OV(x.re - y.re, x.im)
    if x.im == 0.0:
        return OV(x.re - y.re, 0.0 - y.im)        # double - complex: complex(x) -= y
    return OV(x.re - y.re, x.im - y.im)


def _mul(x, y):
    if x.im == 0.0 and y.im == 0.0:
        return OV(x.re * y.re)
    if y.im == 0.0:
        return OV(x.re * y.re, x.im * y.re)
    if x.im == 0.0:
        return OV(y.re * x.re, y.im * x.re)
    return OV(*_call2("pydyn_oc_mul", x.re, x.im, y.re, y.im))


def _div(x, y):
    if y.im == 0.0:
        if x.im == 0.0:
            return OV(_fdiv(x.re, y.re))
        return OV(_fdiv(x.re, y.re), _fdiv(x.im, y.re))
    return OV(*_call2("pydyn_oc_div", x.re, x.im, y.re, y.im))


def xpow(a, b):
    """Octave's scalar ``a ^ b`` (xpow.cc)."""
    L = _lib()
    if a.im == 0.0 and b.im == 0.0:
        if a.re < 0.0 and not _xisint(b.re):
            return OV(*_call2("pydyn_oc_pow_cr", a.re, 0.0, b.re))
        return OV(L.pydyn_oc_pow_rr(_D(a.re), _D(b.re)))
    if b.im == 0.0:                                   # complex ^ double
        if _xisint(b.re):
            L.pydyn_oc_pow_ci(_D(a.re), _D(a.im), ctypes.c_int(int(b.re)), _OUT)
            return OV(_OUT[0], _OUT[1])
        return OV(*_call2("pydyn_oc_pow_cr", a.re, a.im, b.re))
    if a.im == 0.0:                                   # double ^ complex
        return OV(*_call2("pydyn_oc_pow_rc", a.re, b.re, b.im))
    return OV(*_call2("pydyn_oc_pow_cc", a.re, a.im, b.re, b.im))


def _arg(x):
    v = OV._c(x)
    if v is NotImplemented:
        raise TypeError(f"not a scalar: {type(x).__name__}")
    return v


def oexp(x):
    x = _arg(x)
    if x.im == 0.0:
        return OV(_lib().pydyn_oc_exp_r(_D(x.re)))
    return OV(*_call2("pydyn_oc_exp", x.re, x.im))


def olog(x):
    x = _arg(x)
    if x.im == 0.0:
        if x.re < 0.0:
            return OV(_lib().pydyn_oc_log_r(_D(-x.re)), math.pi)     # rc_log
        return OV(_lib().pydyn_oc_log_r(_D(x.re)))
    return OV(*_call2("pydyn_oc_log", x.re, x.im))


def osqrt(x):
    x = _arg(x)
    if x.im == 0.0:
        if x.re < 0.0:
            return OV(0.0, math.sqrt(-x.re))                          # rc_sqrt
        return OV(math.sqrt(x.re) if x.re == x.re else x.re)
    return OV(*_call2("pydyn_oc_sqrt", x.re, x.im))


def oabs(x):
    x = _arg(x)
    if x.im == 0.0:
        return OV(abs(x.re))
    return OV(_lib().pydyn_oc_abs(_D(x.re), _D(x.im)))


def oget_power_deriv(x, p, k):
    """Dynare's getPowerDeriv.m, statement by statement."""
    x, p, k = _arg(x), _arg(p), _arg(k)
    if (oabs(x).re < 1e-12) and (p.re >= 0) and (k.re > p.re) and (oabs(p - OV(float(round_half_away(p.re))))).re < 1e-12:
        return OV(0.0)
    dxp = xpow(x, p - k)
    for _ in range(int(k.re)):
        dxp = dxp * p
        p = p - 1.0
    return dxp


def round_half_away(v):
    return math.copysign(math.floor(abs(v) + 0.5), v) if math.isfinite(v) else v


class _Unsupported(NotImplementedError):
    pass


def _unsupported(name):
    def f(*a, **k):
        raise _Unsupported(f"{name} is not available in the Octave complex evaluation")
    return f


def namespace(base):
    """A copy of the generated code's namespace ``base`` with Octave's scalar functions (others raise NotImplementedError)."""
    ns = {k: (_unsupported(k) if callable(v) and not k.startswith("__") else v) for k, v in base.items()}
    ns.update({"exp": oexp, "log": olog, "ln": olog, "sqrt": osqrt, "abs": oabs, "get_power_deriv": oget_power_deriv,
               "Inf": math.inf, "NaN": math.nan, "inf": math.inf, "nan": math.nan, "pi": math.pi})
    ns["__builtins__"] = base.get("__builtins__")
    return ns


def wrap(values):
    """A list of :class:`OV` from real or complex numbers."""
    out = []
    for v in np.asarray(values).reshape(-1).tolist():
        out.append(OV(v.real, v.imag) if isinstance(v, complex) else OV(v))
    return out


def unwrap(values):
    """(re, im) float arrays from a list of OV / numbers."""
    re = np.empty(len(values))
    im = np.zeros(len(values))
    for i, v in enumerate(values):
        if isinstance(v, OV):
            re[i], im[i] = v.re, v.im
        else:
            v = complex(v)
            re[i], im[i] = v.real, v.imag
    return re, im


def seqsum(values):
    """Octave's ``sum`` of a vector: a sequential sum."""
    s = 0.0
    for v in values:
        s += float(v)
    return s
