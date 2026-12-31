# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""A small interpreter for the subset of MATLAB that Dynare ``.mod`` files and steady-state files use
to set up a calibration.

What this module is for
-----------------------
Dynare passes every line of a ``.mod`` file that it does not recognise to MATLAB.  pydyn has no
MATLAB, so the lines that matter for the calibration are interpreted here:

* ``ModSession`` runs the native lines of a ``.mod`` file *in order with* the Dynare statements,
  so that MATLAB control flow around parameter assignments behaves as in Dynare;
* ``MatlabFunction`` runs a function file (``name.m``), e.g. a helper called from a
  ``steady_state_model`` block;
* ``SteadyStateFile`` runs ``<model>_steadystate.m``; ``translate_steady_state`` turns such a file
  into Python source, which is what the automatic path executes when the file is simple enough.

Boundary (deliberate; it is better to refuse than to guess)
-----------------------------------------------------------
Supported: real double/logical scalars, 2-D matrices and N-d arrays, char row vectors, simple cell
arrays and scalar structs; operators with MATLAB precedence and associativity; indexing and indexed
assignment (1-based, ``end``, ``:``, logical masks, growth on assignment, deletion with ``[]``);
``if/for/while/switch/try``,
``break/continue/return``; anonymous functions and handles; function files and scripts that sit next
to the ``.mod`` file; ``eval`` of a string the interpreter itself can compute; ``fzero`` and ``fsolve`` (ports of
Octave 8.4's fzero.m and fsolve.m) and ``csolve``; the Dynare interface (``M_.params``, ``M_.Sigma_e``, ``M_.*_names``,
``set_param_value``, ``get_param_by_name``, ``set_shock_stderr_value``, ``varlist_indices`` (a port of
Dynare 7.2 matlab/varlist_indices.m, GPL-3.0-or-later), ``options_.x = ...``), and reads and writes
of ``oo_.steady_state`` / ``oo_.exo_steady_state`` (a steady state computed numerically is pydyn's
replay of Dynare's solver; ``model.calibration_tolerance`` records that values read from it are only
as accurate as that solver; an assignment pydyn cannot compute makes them unknown, and a later Dynare
statement that starts from them is refused).

Refused: complex numbers (an operation whose MATLAB result is complex is refused; 0/0, Inf-Inf and
the like are NaN as in MATLAB), N-d arrays in functions that handle only matrices (``arr``; the N-d-aware
code paths use ``arrn``, and follow Octave's Array<T> rules where MATLAB does alike),
struct arrays, char matrices, N-d cell and char arrays, string objects in concatenations, classes, ``dseries``,
random numbers other than ``rand``/``randn``/``randi``/``randperm`` (which give Octave 8.4's numbers from
Dynare's seed, see "random numbers" below; refused in steady-state files and helpers the solvers call),
``evalin``/``assignin``, every file-system and shell function except the folder-scoped ones (below) and all
Dynare internals other than those above.

File system: ``load`` of a ``.mat`` file located next to the ``.mod`` file, the read-only queries ``isfile``,
``isfolder``/``isdir`` and ``exist(name[, 'file'|'dir'])`` (which only look inside the model's folder: a path with
``..``, an absolute path or a symlink leaving the folder is refused), the pure path-string functions ``fullfile``
and ``fileparts``, and, in pydyn.dynare(), the sandboxed writers ``save``, ``delete``, ``copyfile`` and ``mkdir``
(model folder only; an existing file is overwritten or deleted only if pydyn.dynare() wrote it and nobody changed it
since).  ``system``/``unix``/``dos``, ``cd``/``pwd``, ``fopen`` and the rest stay refused, and the refusal names the function.

A statement that cannot be interpreted is *skipped with a warning* only when it provably does not
write to ``M_`` or the parameters; the variables it would have assigned become "unknown", and any
later statement that needs one of them is skipped or refused by the same rule.  A statement that
cannot be interpreted and writes to the model raises ``ModelError``.

Sandbox
-------
MATLAB text is tokenised and parsed by this module and evaluated by walking the syntax tree; names
are looked up only in the interpreter's own variable tables and in the ``BUILTINS`` table below.
No MATLAB text is ever passed to Python's ``eval``/``exec``.  ``translate_steady_state`` generates
Python source from the *validated syntax tree* (identifiers are checked against a strict pattern
and renamed if they collide with anything; string contents are emitted with ``repr``); that source
is executed with an empty ``__builtins__`` and a namespace holding only numpy, this module's runtime
helpers and ``SteadyStateError``.  The only file access is reading ``.m`` files and ``.mat`` files
in the directory of the ``.mod`` file (no path components are accepted in names).  Loops are
bounded by ``MAX_STEPS`` evaluation steps per entry call.
"""
from __future__ import annotations

import keyword
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

from contextlib import contextmanager

import numpy as np
from scipy import special

from .dynare_bugs import dynare_bug, quiet_numerics
from . import mldisp

__all__ = ["MatlabError", "Unsupported", "Interpreter", "ModSession", "MatlabFunction",
           "SteadyStateFile", "translate_steady_state", "parse", "ISOCTAVE", "TranslationError"]

#: value returned by ``isoctave``.  pydyn follows the MATLAB branch by default.
ISOCTAVE = False
#: upper bound on interpreter steps per entry call (guards against endless loops)
MAX_STEPS = 20_000_000
#: largest array the interpreter creates
MAX_ELEMENTS = 20_000_000


class MatlabError(Exception):
    """An error MATLAB itself would raise (``error(...)``, bad index, size mismatch, ...).
    ``identifier`` is the message identifier (``error('pkg:id', ...)``), empty if none."""

    def __init__(self, msg="", identifier=""):
        super().__init__(msg)
        self.identifier = identifier


class Unsupported(Exception):
    """The interpreter cannot evaluate this code.  ``kind`` classifies the reason."""

    def __init__(self, msg, kind="feature"):
        super().__init__(msg)
        self.kind = kind


class ParseError(Exception):
    pass


class TranslationError(Exception):
    """``translate_steady_state`` cannot express the file as plain Python."""


class _Lacks(MatlabError):
    """A value that is not a number reached code that takes numbers only.  In an operator that is a MATLAB error; raised out of a
    built-in it is a form pydyn lacks (``_refused``), since MATLAB may well accept it."""


def _refused(where, exc):
    return Unsupported(f"{where}: pydyn cannot evaluate this ({str(exc) or type(exc).__name__}); MATLAB may accept it, so a "
                       "try/catch does not catch it", "function")


#: exceptions that correspond to a MATLAB run-time error (what a MATLAB try/catch would catch)
MATLAB_ERRORS = (MatlabError,)
#: Python exceptions that numpy, scipy or Python itself raise on input that a built-in or an indexing operation of pydyn cannot
#: handle.  They say nothing about what MATLAB does with that input, so they are refusals (``_python_error``): an error MATLAB
#: raises is a MatlabError that pydyn raises itself.  pydyn's own exceptions (Unsupported, ModelError, SteadyStateError, ...) and
#: arithmetic events (FloatingPointError: the translated code's signal) are never converted.
PY_ERRORS = (IndexError, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError, OverflowError)


def _python_error(exc, where):
    """The refusal for a raw Python exception ``exc`` (one of PY_ERRORS) raised in ``where``, or None when ``exc`` is one of
    pydyn's own exceptions and must propagate unchanged."""
    if type(exc).__module__.split(".")[0] == "pydyn":
        return None
    err = _refused(where, exc)
    err.__cause__ = exc
    return err

_F = np.float64
#: the interpreter follows IEEE arithmetic as MATLAB does (0/0 is NaN, 1/0 is Inf); operations whose
#: MATLAB result is complex are detected explicitly and refused (``Unsupported``, kind "complex")
_ERRSTATE = dict(invalid="ignore", divide="ignore", over="ignore", under="ignore")
#: translated code runs on numpy scalars with invalid operations raising: any such event (0/0,
#: sqrt(-1), ...) sends that call to the interpreter, which decides between NaN and "complex"
_ERRSTATE_COMPILED = dict(invalid="raise", divide="ignore", over="ignore", under="ignore")


#: set by ``complex_as_nan``: the operations that find a complex result go on with the NaN numpy returns there
_COMPLEX_NAN = [False]


@contextmanager
def complex_as_nan():
    """Run block functions as Dynare's MEX file sees them: it turns each complex element of their outputs into NaN (cmplxToReal) and
    keeps the others.  A NaN carries through the later operations as the complex value would."""
    before, _COMPLEX_NAN[0] = _COMPLEX_NAN[0], True
    try:
        yield
    finally:
        _COMPLEX_NAN[0] = before


def _cplx():
    if _COMPLEX_NAN[0]:
        return
    raise Unsupported("the result is a complex number in MATLAB; complex numbers are not supported", "complex")


# ====================================================================== values
class Cell:
    """A cell array (2-D, stored column-major)."""
    __slots__ = ("items", "shape")

    def __init__(self, items, shape=None):
        self.items = list(items)
        self.shape = shape if shape is not None else ((1, len(self.items)) if self.items else (0, 0))

    def __repr__(self):
        return f"Cell({self.items!r}, {self.shape})"


class Struct(dict):
    """A scalar struct."""

    def clone(self):
        c = type(self)(self)
        c.__dict__.update(self.__dict__)
        return c


class ReadHooks(Struct):
    """A struct that calls ``hooks[name]()`` when MATLAB code reads the field ``name``."""

    def __init__(self, fields=(), hooks=()):
        super().__init__(fields)
        self.hooks = dict(hooks)


class Snapshot(Struct):
    """A value copy of ``M_`` or ``options_`` (MATLAB copies structs on assignment).  Only the fields
    pydyn knows are present; asking for another one is refused rather than answered wrongly."""
    kind = "M_"

    def has_field(self, name):
        if name in self:
            return True
        raise Unsupported(f"pydyn does not know whether {self.kind} has a field '{name}'", "results")

    def field_names(self):
        raise Unsupported(f"the complete list of fields of {self.kind} is not known to pydyn", "results")


class Handle:
    """A function handle: anonymous (``params``/``body``/``env``) or named (``name``)."""
    __slots__ = ("params", "body", "env", "name", "interp", "files")

    def __init__(self, interp, params=None, body=None, env=None, name=None, files=None):
        self.interp, self.params, self.body, self.env, self.name, self.files = interp, params, body, env, name, files

    def __call__(self, *args):
        return self.interp.call_handle(self, list(args), 1)[0]


class Tainted:
    """Placeholder for a variable whose value is unknown because the statement that assigned it
    could not be interpreted."""
    __slots__ = ("why",)

    def __init__(self, why):
        self.why = why


class StructArray:
    """A MATLAB struct array (Octave 8.4 semantics): ``shape`` (two dimensions, column-major ``elems``), each element a
    :class:`Struct` with exactly the keys of ``fields`` in that order.  A value with exactly one element is a plain
    :class:`Struct` (``struct_array`` makes that normalisation); this class holds every other count, including the
    0x0 array of ``struct('a', {})``, whose fields are only known from ``fields``.  Values are never modified in place."""
    __slots__ = ("shape", "elems", "fields")

    def __init__(self, shape, elems, fields=None, why=None):
        self.shape = tuple(shape)
        self.elems = list(elems)
        self.fields = list(fields) if fields is not None else (list(self.elems[0].keys()) if self.elems else [])

    def ml_shape(self):
        return self.shape

    def has_field(self, name):
        return name in self.fields

    def field_names(self):
        return list(self.fields)

    def snapshot(self):
        return self

    def as_mat_array(self, convert):
        """numpy structured array (dtype object fields) as scipy.io.savemat writes a struct array; ``convert`` maps a field value."""
        names = list(self.fields)
        if not names:                       # struct([])
            return np.zeros(self.shape)
        out = np.empty(self.shape, dtype=[(n, object) for n in names])
        for k, e in enumerate(self.elems):
            idx = np.unravel_index(k, self.shape, order="F")
            for n in names:
                out[idx][n] = convert(e[n])
        return out


StructGrid = StructArray          # the name used by the results layer


def struct_array(shape, elems, fields):
    """The MATLAB value of a struct array: a scalar :class:`Struct` when it has one element (in the order of ``fields``)."""
    shape = tuple(shape)
    if len(elems) == 1 and shape == (1, 1):
        e = elems[0]
        return e if list(e.keys()) == list(fields) else Struct((f, e[f]) for f in fields)
    return StructArray(shape, elems, fields)


def sa_parts(v):
    """``(shape, elems, fields)`` of a scalar struct or a struct array, else None."""
    if type(v) is StructArray:
        return v.shape, v.elems, v.fields
    if type(v) is Struct:
        return (1, 1), [v], list(v.keys())
    return None


def _empty_struct(fields):
    return Struct((f, np.zeros((0, 0))) for f in fields)


def _sa_positions(shape):
    n = shape[0] * shape[1]
    return np.arange(1, n + 1, dtype=float).reshape(shape, order="F") if n else np.zeros(shape)


def sa_index(v, args):
    """``v(args)`` of a struct array or scalar struct (Octave's index rules, as for cell arrays)."""
    shape, elems, fields = sa_parts(v)
    if len(args) == 0:
        return v
    sub = _index_arr(_sa_positions(shape), args, keep=True)
    if sub.ndim > 2:
        raise Unsupported("struct arrays with more than two dimensions")
    return struct_array(sub.shape, [elems[int(i) - 1] for i in sub.ravel(order="F")], fields)


def sa_field_list(v, name):
    """The comma-separated list ``v.name`` of a struct array (a list of values)."""
    shape, elems, fields = sa_parts(v)
    if name not in fields:
        if not elems:
            raise MatlabError(f"invalid use of a N_-D array in a cs-list or an undefined field '{name}'")
        raise MatlabError(f"invalid use of undefined value")
    return [e[name] for e in elems]


def _sa_union(parts, fields0=()):
    """Field list of several struct values (Octave requires the same field set: raises otherwise) in the order of the first."""
    base = None
    for shape, elems, fields in parts:
        if base is None:
            base = list(fields)
        elif set(fields) != set(base):
            raise MatlabError("concatenation of structs requires same field names")
    return base or []


def sa_cat(vals, d):
    """``[a, b]`` (d = 1) or ``[a; b]`` (d = 0) of scalar structs and struct arrays (0x0 operands, e.g. ``[]``, are skipped)."""
    parts = []
    for v in vals:
        p = sa_parts(v)
        if p is None:
            if isinstance(v, np.ndarray) and v.size == 0:
                continue
            raise MatlabError("concatenation operator not implemented for 'struct' by 'matrix' operations")
        parts.append(p)
    if not parts:
        return np.zeros((0, 0))
    nonempty = [p for p in parts if 0 not in p[0]]
    if nonempty:
        fields = _sa_union([p for p in parts])
    else:
        fields = list(parts[0][2])
        for p in parts[1:]:
            if set(p[2]) != set(fields):
                raise MatlabError("concatenation of structs requires same field names")
    if not nonempty:
        return struct_array(parts[0][0], [], fields) if parts[0][0] == (1, 1) else StructArray(parts[0][0], [], fields)
    o = 1 - d
    if len({p[0][o] for p in nonempty}) > 1:
        raise MatlabError(f"{'vertical' if d == 0 else 'horizontal'} dimensions mismatch ({_dimstr(nonempty[0][0])} vs {_dimstr(nonempty[1][0])})")
    grids = []
    for shape, elems, f in nonempty:
        g = np.empty(shape, dtype=object)
        for k, e in enumerate(elems):
            g[np.unravel_index(k, shape, order="F")] = Struct((n, e[n]) for n in fields)
        grids.append(g)
    g = np.concatenate(grids, axis=d) if len(grids) > 1 else grids[0]
    return struct_array(g.shape, [g[np.unravel_index(k, g.shape, order="F")] for k in range(g.size)], fields)


def sa_assign_index(v, args, rhs):
    """``v(args) = rhs`` where ``v`` is a struct array, a scalar struct, undefined or an empty matrix and ``rhs`` a struct value, or
    ``rhs`` is ``[]`` (deletion)."""
    p = sa_parts(v) if v is not None and not (isinstance(v, np.ndarray) and v.size == 0) else None
    shape, elems, fields = p if p is not None else ((0, 0), [], None)
    A = _sa_positions(shape)
    if isinstance(rhs, np.ndarray) and rhs.shape == (0, 0):       # deletion
        B = _delete(A, args)
        return struct_array(B.shape, [elems[int(i) - 1] for i in B.ravel(order="F")], fields or [])
    rp = sa_parts(rhs)
    if rp is None:
        raise MatlabError("invalid assignment to struct array element")
    rshape, relems, rfields = rp
    if fields is None or (not elems and not fields):
        fields = list(rfields)
    elif set(fields) != set(rfields):
        raise MatlabError("incompatible fields in struct assignment")
    n = len(elems)
    pool = list(elems) + [Struct((f, e[f]) for f in fields) for e in relems]
    R = np.arange(n + 1, n + len(relems) + 1, dtype=float).reshape(rshape, order="F") if relems else np.zeros(rshape)
    if len(relems) == 1:
        R = _F(n + 1)
    B = assign_index(A, args, R)
    B = arrn(B)
    out = [pool[int(i) - 1] if i else _empty_struct(fields) for i in B.ravel(order="F")]
    return struct_array(B.shape, out, fields)


def sa_assign_field_elem(v, args, name_chain, finish):
    """Support of ``v(args).f... = value``: ``finish(elem)`` maps the (possibly new, all-empty) element to its new version.
    ``v`` may be undefined, an empty matrix, a scalar struct or a struct array; ``args`` must select exactly one element."""
    p = sa_parts(v) if v is not None and not (isinstance(v, np.ndarray) and v.size == 0) else None
    if v is not None and p is None and not (isinstance(v, np.ndarray) and v.size == 0):
        raise MatlabError("scalar cannot be indexed with .; matrix cannot be indexed with .")
    shape, elems, fields = p if p is not None else ((0, 0), [], [])
    n = len(elems)
    A = _sa_positions(shape)
    B = arrn(assign_index(A, args, _F(n + 1)))
    marks = np.flatnonzero(B.ravel(order="F") == n + 1)
    if marks.size != 1:
        if marks.size == 0 and n == 0:
            raise Unsupported("assignment of a field of an empty selection of a struct array")
        raise MatlabError("invalid number of output arguments for expression X(idx).name = rhs")
    k = int(marks[0])
    i, j = np.unravel_index(k, B.shape, order="F")
    old_id = int(A[i, j]) if i < shape[0] and j < shape[1] else 0
    cur = elems[old_id - 1] if old_id else _empty_struct(fields)
    new = finish(cur)
    if not isinstance(new, Struct):
        raise MatlabError("invalid use of a N_-D array in a struct array assignment")
    pos = B.ravel(order="F").astype(int)
    out = []
    allf = list(fields) + [f for f in new if f not in fields]
    for q, ident in enumerate(pos):
        e = new if q == k else (elems[ident - 1] if ident else _empty_struct(fields))
        out.append(Struct((f, e[f] if f in e else np.zeros((0, 0))) for f in allf))
    return struct_array(B.shape, out, allf)


class Clock(Tainted):
    """Value of toc: wall-clock time, which a reproducible run cannot know.  It may be compared and
    combined arithmetically, but the result can only steer display-only code: an `if` on it is executed
    only when every branch just displays (see Interpreter.exec), and any other use is refused."""
    __slots__ = ()

    def __init__(self):
        super().__init__("an elapsed time (toc) is not reproducible; it may only be displayed")

    def ml_binop(self, op, other, left):
        return Clock()


class _Colon:
    def __repr__(self):
        return ":"


COLON = _Colon()
_SCAL = (np.float64, float, int, np.bool_, bool)


def is_num(v):
    return isinstance(v, _SCAL) or isinstance(v, np.ndarray)


#: message of the refusal raised when an N-d array reaches code that handles only 2-D arrays
ND_REFUSAL = "this operation on an array with more than two dimensions"


def arrn(v):
    """float (or bool) array view of a numeric value, 2-D or N-d (ndim >= 2, no trailing singleton
    beyond the second dimension: MATLAB's dimensions)."""
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "c":                  # e.g. oo_.dr.eigval with complex pairs: never silently take the real part
            raise Unsupported("the result is a complex number in MATLAB; complex numbers are not supported", "complex")
        return v
    if isinstance(v, _SCAL):
        return np.array([[v]])
    if isinstance(v, str):
        raise Unsupported("arithmetic or numeric use of a char array")
    if isinstance(v, Tainted):
        raise Unsupported(f"value depends on a statement that was not executed: {v.why}", "clock" if isinstance(v, Clock) else getattr(v, "unsupported_kind", "tainted"))
    if isinstance(v, SparseMatrix):
        return v.dense()
    if isinstance(v, _Obj):
        raise Unsupported(f"this operation on a {v.obj_kind} object", "function")
    raise _Lacks(f"a {_class(v)} was used where a number is required")


def arr(v):
    """2-D float (or bool) array view of a numeric value.  An N-d array is refused: code that calls
    ``arr`` handles matrices only (N-d-aware code calls ``arrn``)."""
    a = arrn(v)
    if a.ndim > 2:
        raise Unsupported(ND_REFUSAL, "ndarray")
    return a


def farr(v):
    a = arr(v)
    return a.astype(float) if a.dtype != float else a


def farrn(v):
    a = arrn(v)
    return a.astype(float) if a.dtype != float else a


def canon_shape(shape):
    """MATLAB's dimensions of an array of the given shape: at least two, trailing singletons beyond
    the second removed."""
    shape = tuple(int(x) for x in shape)
    if len(shape) < 2:
        shape = shape + (1,) * (2 - len(shape))
    while len(shape) > 2 and shape[-1] == 1:
        shape = shape[:-1]
    return shape


def _padn(shape, n):
    """``shape`` extended with trailing singletons to ``n`` dimensions."""
    return tuple(shape) + (1,) * (n - len(shape))


def ret(a):
    """Normalise an array result: 1x1 becomes a scalar; trailing singleton dimensions beyond the
    second are removed (MATLAB's dimensions)."""
    if a.ndim > 2:
        if a.shape[-1] == 1:
            a = a.reshape(canon_shape(a.shape))
        if a.ndim > 2:
            return a
    if a.ndim != 2:
        a = np.atleast_2d(a)
    if a.shape == (1, 1):
        return a[0, 0]
    return a


def scalar(v, what="value"):
    if isinstance(v, (np.float64, float, int)):
        return _F(v)
    if isinstance(v, (np.bool_, bool)):
        return _F(v)
    a = arrn(v)
    if a.size != 1:
        raise Unsupported(f"{what} that is not a scalar", "function")
    return _F(a.flat[0])


def _class(v):
    if isinstance(v, str) or getattr(v, "obj_kind", None) == "char matrix":
        return "char"
    if isinstance(v, Cell):
        return "cell"
    if isinstance(v, _Obj) or getattr(v, "obj_kind", None) == "dseries":
        return v.obj_kind
    if isinstance(v, (Struct, StructArray)) or hasattr(v, "get_field"):
        return "struct"
    if isinstance(v, Handle):
        return "function_handle"
    if isinstance(v, (np.bool_, bool)) or (isinstance(v, np.ndarray) and v.dtype == bool):
        return "logical"
    return "double"


def shape_of(v):
    if isinstance(v, np.ndarray):
        return v.shape
    if isinstance(v, str):
        return (1, len(v)) if v else (0, 0)
    if isinstance(v, Cell):
        return v.shape
    if isinstance(v, Tainted):
        arr(v)
    if hasattr(v, "ml_shape"):
        return v.ml_shape()
    if isinstance(v, _Obj):
        raise Unsupported(f"size of a {v.obj_kind} object", "function")
    return (1, 1)


def truth(v):
    """MATLAB truth value of an ``if``/``while`` condition."""
    if isinstance(v, (np.float64, float, int, np.bool_, bool)):
        if v != v:
            raise MatlabError("NaN cannot be converted to a logical value")
        return bool(v)
    if isinstance(v, str):
        return len(v) > 0 and all(ord(c) != 0 for c in v)
    a = arrn(_plain(v))
    if a.dtype != bool and np.isnan(a).any():
        raise MatlabError("NaN cannot be converted to a logical value")
    return a.size > 0 and bool(np.all(a != 0))


def as_index_int(x, what="index"):
    x = scalar(_plain(x), what)
    if x != np.floor(x) or not np.isfinite(x):
        raise MatlabError(f"{what} must be an integer")
    return int(x)


# ---------------------------------------------------------------------- arithmetic
def _dimstr(shape):
    return "x".join(str(x) for x in shape)


def _bcast(a, b):
    """Check that ``a`` and ``b`` are compatible for an element-wise operation (MATLAB's implicit
    expansion); returns them, the one with fewer dimensions given trailing singletons (numpy would
    add leading ones)."""
    if a.shape != b.shape:
        n = max(a.ndim, b.ndim)
        if a.ndim != n:
            a = a.reshape(_padn(a.shape, n))
        if b.ndim != n:
            b = b.reshape(_padn(b.shape, n))
        for p, q in zip(a.shape, b.shape):
            if p != q and p != 1 and q != 1:
                raise MatlabError(f"nonconformant arguments ({_dimstr(canon_shape(a.shape))} and {_dimstr(canon_shape(b.shape))})")
    return a, b


def _fl(v):
    return _F(v) if isinstance(v, (np.bool_, bool, int, float)) and not isinstance(v, np.float64) else v


def _ew(fn, a, b):
    ta, tb = type(a), type(b)
    if ta is np.float64 and tb is np.float64:
        return fn(a, b)
    if ta in _SCALT and tb in _SCALT:
        return fn(_F(a), _F(b))
    x, y = _bcast(farrn(a), farrn(b))
    return ret(fn(x, y))


_SCALT = frozenset(_SCAL)


def plus(a, b):
    return _ew(np.add, a, b)


def minus(a, b):
    return _ew(np.subtract, a, b)


def times(a, b):
    return _ew(np.multiply, a, b)


def rdivide(a, b):
    return _ew(np.divide, a, b)


def ldivide(a, b):
    return _ew(np.divide, b, a)


def _libm_pow(x, y):
    """``x .^ y`` as Octave computes it (the C library's ``pow`` of every element).  numpy's ``power`` ufunc has its own vector
    implementation of ``pow`` that differs from it in the last bit for about 5% of the arguments (measured against Octave 8.4 on
    20000 random pairs: 1003 differ; the scalar operator ``**`` of numpy calls the C library and has no difference)."""
    if type(x) is np.float64 and type(y) is np.float64:
        return x ** y
    xa, ya = np.asarray(x), np.asarray(y)
    if xa.dtype != np.float64 or ya.dtype != np.float64 or max(xa.size, ya.size) > 20000:
        return np.power(x, y)
    xa, ya = np.broadcast_arrays(xa, ya)
    out = np.empty(xa.shape)
    of = out.reshape(-1)
    for i, (a, b) in enumerate(zip(xa.reshape(-1).tolist(), ya.reshape(-1).tolist())):
        of[i] = np.float64(a) ** np.float64(b)
    return out


def _pow(x, y):
    # a negative base with a non-integer exponent gives a complex number in MATLAB (NaN in numpy)
    r = _libm_pow(x, y)
    if type(r) is np.float64:
        if r != r and x == x and y == y:
            _cplx()
    elif np.any(np.isnan(r) & ~np.isnan(x) & ~np.isnan(y)):
        _cplx()
    return r


def power(a, b):
    # Octave's elem_xpow (NDArray, double): an array to the integer power 2, 3 or -1 is a(i)*a(i), a(i)*a(i)*a(i), 1/a(i)
    # (the C library's pow(x, 2) is not always x*x to the last bit); scalars and other exponents go through pow
    if type(b) in _SCALT and type(a) not in _SCALT:
        x = farrn(a)
        if x.dtype == np.float64 and x.size != 1:
            bv = float(b)
            if bv == 2.0:
                return ret(x * x)
            if bv == 3.0:
                return ret(x * x * x)
            if bv == -1.0:
                with np.errstate(divide="ignore"):
                    return ret(1 / x)
    return _ew(_pow, a, b)


def mtimes(a, b):
    if type(a) in _SCALT or type(b) in _SCALT:
        return times(a, b)
    x, y = farr(a), farr(b)
    if x.size == 1 or y.size == 1:
        return ret(x * y)
    if x.shape[1] != y.shape[0]:
        raise MatlabError(f"operator *: nonconformant arguments ({x.shape[0]}x{x.shape[1]} and {y.shape[0]}x{y.shape[1]})")
    from . import reflapack as _rl
    if _rl.exact() and x.dtype == np.float64 and y.dtype == np.float64:
        return ret(_rl.mtimes(x, y))                       # Octave mode: the reference BLAS, as Octave's xgemm
    return ret(x @ y)


def mrdivide(a, b):
    if type(b) in _SCALT:
        return rdivide(a, b)
    x, y = farr(a), farr(b)
    if y.size == 1:
        return ret(x / y)
    if x.shape[1] != y.shape[1]:
        raise MatlabError("operator /: nonconformant arguments")
    if y.shape[0] != y.shape[1]:
        raise Unsupported("least-squares solution with a non-square matrix")
    from . import reflapack as _rl
    if _rl.exact() and x.dtype == np.float64 and y.dtype == np.float64:
        return ret(np.asarray(_rl.mldivide(np.array(y.T), np.array(x.T)), float).T)     # Octave's a/b: (b.' \ a.').' (checked)
    try:
        return ret(np.linalg.solve(y.T, x.T).T)
    except np.linalg.LinAlgError:
        raise Unsupported("linear system with a singular matrix") from None


def mldivide(a, b):
    if type(a) in _SCALT:
        return ldivide(a, b)
    x, y = farr(a), farr(b)
    if x.size == 1:
        return ret(y / x)
    if x.shape[0] != y.shape[0]:
        raise MatlabError("operator \\: nonconformant arguments")
    if x.shape[0] != x.shape[1]:
        raise Unsupported("least-squares solution with a non-square matrix")
    from . import reflapack as _rl
    if _rl.exact() and x.dtype == np.float64 and y.dtype == np.float64:
        return ret(np.asarray(_rl.mldivide(x, y), float).reshape(y.shape))     # Octave mode: Matrix::solve (matrix-type probe)
    try:
        return ret(np.linalg.solve(x, y))
    except np.linalg.LinAlgError:
        raise Unsupported("linear system with a singular matrix") from None


def mpower(a, b):
    if type(a) in _SCALT and type(b) in _SCALT:
        return power(a, b)
    x, y = farr(a), farr(b)
    if x.size == 1 and y.size == 1:
        return ret(_pow(x, y))
    if y.size == 1 and x.shape[0] == x.shape[1]:
        p = float(y.flat[0])
        if p == int(p):
            try:
                return ret(np.linalg.matrix_power(x, int(p)))
            except np.linalg.LinAlgError:
                raise Unsupported("negative power of a singular matrix") from None
        raise Unsupported("non-integer power of a matrix")
    if x.size == 1 and y.shape[0] == y.shape[1]:
        s = float(x.flat[0])
        if not s > 0 or not np.all(np.isfinite(y)):
            raise Unsupported("scalar ^ matrix with a base that is not positive or a matrix that is not finite")
        from scipy.linalg import expm
        return ret(expm(math.log(s) * y) if y.size else np.zeros((0, 0)))     # s^A = expm(log(s)*A)
    raise MatlabError("operator ^: one argument must be a square matrix and the other a scalar; use .^ for element-wise power")


def uminus(a):
    if type(a) is IntV:
        return IntV(a.cls, uminus(a.value))
    if type(a) is np.float64:
        return -a
    if type(a) in _SCALT:
        return -_F(a)
    return ret(-farrn(a))


def lnot(a):
    if type(a) is IntV:
        return lnot(a.value)
    if type(a) in _SCALT:
        if a != a:
            raise MatlabError("NaN cannot be converted to a logical value")
        return np.bool_(not a)
    x = arrn(a)
    if x.dtype != bool and np.isnan(x).any():
        raise MatlabError("NaN cannot be converted to a logical value")
    return ret(x == 0)


def transpose(a):
    if type(a) is IntV:
        return IntV(a.cls, transpose(a.value))
    if isinstance(a, np.ndarray):
        if a.ndim > 2:
            raise MatlabError("transpose not defined for N-D objects")
        return a.T
    if isinstance(a, str) and len(a) > 1 or getattr(a, "obj_kind", None) == "char matrix":
        return _mlchar.mk(_mlchar.codes(a).T)
    if isinstance(a, Cell):
        return Cell(a.items, (a.shape[1], a.shape[0])) if 1 in a.shape or not a.items else _unsup("transpose of a cell matrix")
    if type(a) is StructArray:
        pos = _sa_positions(a.shape).T
        return struct_array(pos.shape, [a.elems[int(i) - 1] for i in pos.ravel(order="F")], a.fields)
    return a


def _unsup(msg, kind="feature"):
    raise Unsupported(msg, kind)


def _cmp(fn):
    def f(a, b):
        ta, tb = type(a), type(b)
        if ta in _SCALT and tb in _SCALT:
            return np.bool_(fn(a, b))
        if ta is str or tb is str:
            if ta is str and tb is str and (len(a) == len(b) or len(a) == 1 or len(b) == 1):
                x = np.array([[ord(c) for c in a]], float)
                y = np.array([[ord(c) for c in b]], float)
                return ret(fn(x, y))
            raise Unsupported("comparison of char arrays with ==; use strcmp")
        x, y = _bcast(arrn(a), arrn(b))
        return ret(fn(x, y))
    return f


lt, gt, le, ge, eq, ne = (_cmp(f) for f in (np.less, np.greater, np.less_equal, np.greater_equal, np.equal, np.not_equal))


def _logical(a):
    x = arrn(a)
    if x.dtype != bool and np.isnan(x).any():
        raise MatlabError("NaN cannot be converted to a logical value")
    return x != 0


def el_and(a, b):
    x, y = _bcast(_logical(a), _logical(b))
    return ret(x & y)


def el_or(a, b):
    x, y = _bcast(_logical(a), _logical(b))
    return ret(x | y)


def colon(a, b, c=None):
    """``a:b`` or ``a:b:c`` (second argument is the step when three are given)."""
    if IntV in (type(a), type(b), type(c)):
        cls = _int_class((a, b, c), "colon operator")
        return IntV(cls, colon(_plain(a), _plain(b), None if c is None else _plain(c)))
    start = scalar(a, "range bound")
    if c is None:
        step, stop = _F(1.0), scalar(b, "range bound")
    else:
        step, stop = scalar(b, "range step"), scalar(c, "range bound")
    if step == 0 or (step > 0 and start > stop) or (step < 0 and start < stop) or not np.isfinite(step):
        return np.zeros((1, 0))
    if not np.isfinite(stop - start) or (stop - start) / step > MAX_ELEMENTS:
        raise Unsupported(f"range with more than {MAX_ELEMENTS} elements")
    n = int(np.floor((stop - start) / step * (1 + 4 * np.finfo(float).eps) + 1e-300)) + 1
    return (start + step * np.arange(n)).reshape(1, n)


def _cat_dims(dims, d, what):
    """Result dimensions of concatenating along ``d`` (0 = vertical) operands of the given 2-D
    dimensions, by Octave's rules (tm_row_const / dim_vector::hvcat): 0x0 operands are skipped; a
    1x0 or 0x1 operand that does not fit is skipped; any other mismatch is an error."""
    cur = None
    for dv in dims:
        if dv == (0, 0):
            continue
        if cur is None:
            cur = dv
            continue
        o = 1 - d
        if cur[o] == dv[o]:
            cur = (cur[0] + dv[0], cur[1]) if d == 0 else (cur[0], cur[1] + dv[1])
        elif dv[0] + dv[1] == 1:
            if cur[0] + cur[1] == 1:
                cur = (0, 0)
        elif cur[0] + cur[1] == 1:
            cur = dv
        else:
            raise MatlabError(f"{what} dimensions mismatch ({cur[0]}x{cur[1]} vs {dv[0]}x{dv[1]})")
    return cur if cur is not None else (0, 0)


def _dv_concat(dv, dvb, dim):
    """Octave's dim_vector::concat: (match, new dimensions) of appending dimensions ``dvb`` to ``dv``
    along ``dim`` (0-based)."""
    dv, dvb = list(dv), list(dvb)
    orig_nd, ndb = len(dv), len(dvb)
    new_nd = ndb if dim < ndb else dim + 1
    if new_nd > orig_nd:
        dv += [1] * (new_nd - orig_nd)
    else:
        new_nd = orig_nd
    match = all(i == dim or dv[i] == dvb[i] for i in range(ndb)) and \
        all(i == dim or dv[i] == 1 for i in range(ndb, new_nd))
    if match:
        dv[dim] += dvb[dim] if dim < ndb else 1
    elif ndb == 2 and dvb == [0, 0]:
        match = True
    elif orig_nd == 2 and dv[0] == 0 and dv[1] == 0:
        match, dv = True, dvb
    return match, list(canon_shape(dv))


def _dv_hvcat(dv, dvb, dim):
    """Octave's dim_vector::hvcat (the rule of [a, b] and [a; b]): concat, and a 1x0 or 0x1 operand
    that does not fit is skipped."""
    ok, new = _dv_concat(dv, dvb, dim)
    if ok:
        return ok, new
    dv = list(canon_shape(dv))
    if len(dv) == 2 and len(dvb) == 2:
        if dvb[0] + dvb[1] == 1:
            return True, ([0, 0] if dv[0] + dv[1] == 1 else dv)
        if dv[0] + dv[1] == 1:
            return True, list(dvb)
    return False, dv


def _concat_nd(vals, d, hv):
    """Concatenation along ``d`` (0-based) when an operand or the result has more than two dimensions:
    Octave's Array<T>::cat with the rule dim_vector::concat (``cat``) or hvcat (``[...]``)."""
    arrays = [arrn(v) for v in vals]
    n = len(arrays)
    istart = 0
    if not hv and n > 2 and d > 1:            # cat(3, [], [], A) is cat(3, A)
        while istart < n and arrays[istart].shape == (0, 0):
            istart += 1
        if istart >= n:
            istart = 0
    dv = list(arrays[istart].shape)
    for a in arrays[istart + 1:]:
        ok, new = (_dv_hvcat if hv else _dv_concat)(dv, list(a.shape), d)
        if not ok:
            raise MatlabError(f"concatenation operator not implemented for '{_dimstr(dv)}' by '{_dimstr(a.shape)}' operations"
                              if hv else f"cat: dimension mismatch in dimension {d + 1}")
        dv = new
    if not hv and d > 1 and all(a.shape == (0, 0) for a in arrays):
        raise Unsupported("cat along a dimension above 2 of empty 0x0 arrays only (the result's shape is Octave's)")
    logical = all(a.dtype == bool for a in arrays)
    shape = tuple(dv)
    if MAX_ELEMENTS < int(np.prod(shape, dtype=np.int64)):
        raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
    parts = [a for a in arrays if a.size]
    if not parts:
        return ret(np.zeros(shape, bool if logical else float))
    nd = max(len(shape), d + 1)
    out = np.concatenate([a.reshape(_padn(a.shape, nd)) for a in parts], axis=d)
    if canon_shape(out.shape) != canon_shape(shape):
        raise MatlabError("concatenation: dimension mismatch")
    return ret(out if logical else out.astype(float))


def _concat(vals, d):
    if len(vals) == 2:                                    # x = [x; number]: a vector that grows in a loop
        a, b = vals
        if type(a) is np.ndarray and type(b) is _F and a.dtype == np.float64 and a.ndim == 2 and a.size > 1 and a.shape[1 - d] == 1:
            return ret(np.concatenate([a, arr(b)], axis=d))
    what = "vertical" if d == 0 else "horizontal"
    if any(type(v) is DatesV for v in vals):                 # dates/horzcat.m, vertcat.m
        if not all(type(v) is DatesV for v in vals):
            raise MatlabError(f"dates:{'vertcat' if d == 0 else 'horzcat'}:ArgCheck: All input arguments must be dates objects.")
        return _make_dates(vals)
    if d == 0 and any(getattr(v, "obj_kind", None) == "dseries" for v in vals):
        from .dseries import vcat as ds_vcat
        return ds_vcat(vals)
    if any(type(v) is IntV for v in vals) and not any(isinstance(v, Cell) for v in vals):
        cls = next(v.cls for v in vals if type(v) is IntV)        # the first integer class wins; every part saturates to it
        return IntV(cls, _concat([ret(_int_round(_mlchar.codes(v) if isinstance(v, str) else farrn(_plain(v)), cls))
                                  for v in vals], d))
    if any(isinstance(v, Cell) for v in vals):
        vals = [v for v in vals if not (isinstance(v, np.ndarray) and v.size == 0) and not (isinstance(v, str) and v == "")
                and not (isinstance(v, Cell) and 0 in v.shape)]
        grids = []
        for v in vals:
            if isinstance(v, Cell):
                g = np.empty(v.shape, dtype=object)
                for k, x in enumerate(v.items):
                    g[np.unravel_index(k, v.shape, order="F")] = x
            else:
                g = np.empty((1, 1), dtype=object)
                g[0, 0] = v
            grids.append(g)
        if not grids:
            return Cell([], (0, 0))
        o = 1 - d
        if len({g.shape[o] for g in grids}) > 1:
            raise MatlabError(f"{what} dimensions mismatch ({'x'.join(map(str, grids[0].shape))} vs {'x'.join(map(str, grids[1].shape))})")
        g = np.concatenate(grids, axis=d) if len(grids) > 1 else grids[0]
        return Cell([g[np.unravel_index(k, g.shape, order="F")] for k in range(g.size)], g.shape)
    if any(getattr(v, "obj_kind", None) == "char matrix" for v in vals) or \
            (d == 0 and sum(isinstance(v, str) and v != "" for v in vals) > 1):
        return _mlchar.cat_chars(vals, d)                      # char matrices (pydyn/mlchar.py)
    if any(type(v) in (Struct, StructArray) for v in vals):
        return sa_cat(vals, d)
    for v in vals:
        if isinstance(v, Tainted):
            arr(v)
        if not (is_num(v) or isinstance(v, str)):
            raise Unsupported(f"concatenation of a {_class(v)} value (struct arrays and the like)")
    if any(isinstance(v, np.ndarray) and v.ndim > 2 for v in vals):
        if any(isinstance(v, str) for v in vals):
            raise Unsupported("concatenation of char arrays with N-d arrays")
        return _concat_nd([v for v in vals if shape_of(v) != (0, 0)] or vals[:1], d, True)
    shape = _cat_dims([shape_of(v) for v in vals], d, what)
    content = [v for v in vals if 0 not in shape_of(v)]
    if any(isinstance(v, str) for v in vals):
        if all(isinstance(v, str) for v in content) and (d == 1 or len(content) <= 1):
            return "".join(content)
        raise Unsupported("concatenation of char arrays with numbers" if d == 1 else "char matrices (vertical concatenation of char arrays)")
    logical = all(arr(v).dtype == bool for v in vals)
    if len(content) == 1 and shape_of(content[0]) == shape:
        out = arr(content[0])
    elif content:
        out = np.concatenate([arr(v) for v in content], axis=d)
    else:
        out = np.zeros(shape)
    return ret(out if logical else out.astype(float))


def hcat(vals):
    if not vals:
        return np.zeros((0, 0))
    if len(vals) == 1 and not isinstance(vals[0], Tainted):
        return vals[0]
    if any(hasattr(v, "ml_hcat") for v in vals):             # objects (dseries) concatenate themselves
        return next(v for v in vals if hasattr(v, "ml_hcat")).ml_hcat(vals)
    return _concat(vals, 1)


def vcat(vals):
    if len(vals) == 1 and not isinstance(vals[0], Tainted):
        return vals[0]
    return _concat(vals, 0)


# ---------------------------------------------------------------------- indexing
def _lin_index(ix, n, grow=False):
    """Convert one MATLAB subscript into 0-based positions along a dimension of length ``n``."""
    if ix is COLON:
        return np.arange(n)
    if isinstance(ix, str):
        raise Unsupported("char array used as an index")
    a = arrn(_plain(ix))
    if a.dtype == bool:
        if a.size > n and a.ravel(order="F")[n:].any():
            if not grow:
                raise MatlabError("logical index out of bounds")
        return np.flatnonzero(a.ravel(order="F"))
    f = a.ravel(order="F")
    if f.size and (np.any(f != np.floor(f)) or np.any(f < 1) or not np.all(np.isfinite(f))):
        raise MatlabError("subscript indices must be positive integers or logicals")
    k = f.astype(np.int64) - 1
    if not grow and k.size and k.max() >= n:
        raise MatlabError(f"index ({int(k.max()) + 1}) out of bounds (dimension has {n} element(s))")
    return k


def _is_vec(shape):
    """A 2-D shape in which exactly one dimension differs from 1 (1x0 and 0x1 are vectors, 1x1 and
    0x0 are not)."""
    return len(shape) == 2 and (shape[0] != 1) != (shape[1] != 1)


def _is_nd_vec(shape):
    """Octave's dim_vector::is_nd_vector: exactly one dimension differs from 1, any number of dimensions."""
    return sum(x != 1 for x in shape) == 1


def redim(shape, n):
    """Octave's dim_vector::redim: the dimensions seen by ``n`` subscripts (the last one spans the
    remaining dimensions; missing ones are 1)."""
    shape = tuple(shape)
    if len(shape) == n:
        return shape
    if len(shape) < n:
        return shape + (1,) * (n - len(shape))
    if n <= 1:
        return (int(np.prod(shape, dtype=np.int64)), 1) if n == 1 else shape
    return shape[:n - 1] + (int(np.prod(shape[n - 1:], dtype=np.int64)),)


def _index_dims(ia, n):
    """Dimensions of a linear index ``ia`` selecting ``n`` elements, as Octave's idx_vector records
    them: a numeric index has its own shape; a logical mask is a row if it is a row vector, a 1x1
    mask is n-by-n (0x0 or 1x1), any other mask gives a column."""
    if ia.dtype != bool:
        return ia.shape
    if ia.shape == (1, 1):
        return (n, n)
    if ia.ndim > 2 and _is_nd_vec(ia.shape):
        raise Unsupported("a logical index that is an N-d vector (1x1xn): MATLAB's result shape is not documented")
    if _is_vec(ia.shape):
        return (1, n) if ia.shape[0] == 1 else (n, 1)
    return (n, 1)


def _lin_result_shape(src, ia, n):
    """Shape of ``A(I)``: the shape of the index, except that a vector index into a vector (not a
    scalar) takes the orientation of the source (MATLAB's rule, implemented as in Octave's
    Array<T>::index)."""
    rd = _index_dims(ia, n)
    if (len(src) > 2 or len(rd) > 2) and n != 1 and _is_nd_vec(src) and _is_nd_vec(rd):
        raise Unsupported("linear indexing of a vector with a vector when either is an N-d vector (1x1xn)")
    if src[0] * src[1] != 1 and _is_vec(src) and n != 1 and _is_vec(rd):
        return (n, 1) if src[1] == 1 else (1, n)
    return rd


def index(v, args):
    """``v(args)`` for arrays, strings and cells (returns a cell for cells)."""
    for a in args:
        if type(a) is IntV:
            args = [_plain(x) for x in args]
            break
    if isinstance(v, Tainted):
        arr(v)
    if isinstance(v, _Obj):
        return v.index(args)
    if isinstance(v, Cell):
        items, shp = v.items, v.shape
        a = np.arange(len(items)).reshape(shp, order="F") if items else np.zeros(shp, int)
        sub = _index_arr(a, args, keep=True)
        if sub.ndim > 2:
            raise Unsupported("cell arrays with more than two dimensions")
        return Cell([items[int(i)] for i in sub.ravel(order="F")], sub.shape)
    if isinstance(v, np.ndarray) and v.dtype.kind == "c":
        r = ret(_index_arr(v, args))
        return ret(np.atleast_2d(r).real) if not np.any(np.imag(r)) else np.atleast_2d(r)      # MATLAB narrows
    if isinstance(v, str):
        a = np.array([[ord(c) for c in v]], float) if v else np.zeros((0, 0))
        sub = _index_arr(a, args, keep=True)
        if sub.shape[0] > 1 or sub.ndim > 2:
            raise Unsupported("char matrices")
        return "".join(chr(int(c)) for c in sub.ravel())
    if type(v) is StructArray or (type(v) is Struct and not all(type(x) in _SCALT and x == 1 for x in args)):
        return sa_index(v, args)
    if isinstance(v, (Struct, Handle)) or hasattr(v, "get_field"):
        if all(type(x) in _SCALT and x == 1 for x in args):
            return v
        raise Unsupported("indexing a struct or function handle")
    return ret(_index_arr(arrn(v), args))


def _slices(args, dims):
    """Three or more subscripts that are ``:``, scalars or logical vectors with one true element, all inside the array, as slices with
    the number of elements of each; None for anything else (loops over the pages of an array use these)."""
    out, lens = [], []
    for ix, n in zip(args, dims):
        t = type(ix)
        if ix is COLON:
            out.append(slice(None))
            lens.append(n)
            continue
        if t is np.float64 or t is float or t is int:
            if not (1 <= ix <= n and ix == int(ix)):
                return None
            k = int(ix) - 1
        elif t is np.ndarray and ix.dtype == bool and ix.size == n:
            k = np.flatnonzero(ix.ravel(order="F"))
            if k.size != 1:
                return None
            k = int(k[0])
        else:
            return None
        out.append(slice(k, k + 1))
        lens.append(1)
    return tuple(out), lens


def _index_arr(a, args, keep=False):
    n = len(args)
    if n == 0:
        return a
    if n > 2 and a.ndim == n:
        s = _slices(args, a.shape)
        if s is not None:
            return a[s[0]].copy().reshape(canon_shape(s[1]))
    if n == 1:
        ix = args[0]
        if type(ix) in (np.float64, float, int):      # fast path: scalar linear index
            k = ix - 1
            if ix != int(ix) or ix < 1:
                raise MatlabError("subscript indices must be positive integers or logicals")
            if k >= a.size:
                raise MatlabError(f"index ({int(ix)}) out of bounds (array has {a.size} element(s))")
            return a.reshape(-1, order="F")[int(k)].reshape(1, 1) if not keep else a.reshape(-1, order="F")[int(k):int(k) + 1].reshape(1, 1)
        flat = a.ravel(order="F")
        k = _lin_index(ix, flat.size)
        out = flat[k]
        if ix is COLON:
            return out.reshape(-1, 1)
        return out.reshape(_lin_result_shape(a.shape, arrn(ix), k.size), order="F")
    if n == 2 and a.ndim == 2:
        r = _lin_index(args[0], a.shape[0])
        c = _lin_index(args[1], a.shape[1])
        return a[np.ix_(r, c)]
    # n subscripts (Octave's Array<T>::index with an array of idx_vector): the last subscript spans
    # the remaining dimensions, missing dimensions are 1
    dims = redim(a.shape, n)
    b = a.reshape(dims, order="F")
    idx = [_lin_index(x, dims[k]) for k, x in enumerate(args)]
    out = b[np.ix_(*idx)]
    return out.reshape(canon_shape(out.shape))


def index_brace(v, args):
    if isinstance(v, Tainted):
        arr(v)
    if not isinstance(v, Cell):
        raise MatlabError(f"'{{}}' indexing applied to a {_class(v)}")
    sub = index(v, args)
    if len(sub.items) != 1:
        raise Unsupported("comma-separated list from a cell array (c{:})")
    return sub.items[0]


def _idx_info(ix, n):
    """(0-based positions, extent, is_scalar) of one subscript along a dimension of length ``n``
    (positions may lie beyond ``n``: growth)."""
    if ix is COLON:
        return np.arange(n), n, False
    k = _lin_index(ix, n, grow=True)
    ext = max(n, int(k.max()) + 1) if k.size else n
    return k, ext, (not isinstance(ix, (bool, np.bool_)) and not (isinstance(ix, np.ndarray) and ix.dtype == bool)
                    and arrn(ix).size == 1)


def _chop(shape):
    """Octave's dim_vector::chop_all_singletons for a 2-D shape (padded back to two dimensions)."""
    d = [x for x in shape if x != 1]
    return tuple(d + [1] * (2 - len(d)))


def _to_class_of(a, r, v_defined):
    """Convert the right-hand side of an indexed assignment to the class of the array assigned into:
    a logical array stays logical (non-zero -> true, NaN is an error); an undefined variable takes
    the class of the right-hand side."""
    if not v_defined:
        return np.zeros((0, 0), r.dtype), r
    if a.dtype == bool and r.dtype != bool:
        if np.isnan(r).any():
            raise MatlabError("logical: NaN can't be converted to logical value")
        return a, r != 0
    if a.dtype != bool and r.dtype == bool:
        return a, r.astype(float)
    return a, r


def _delete(a, args):
    """``a(args) = []`` (Octave's Array<T>::delete_elements, restricted to what MATLAB does alike)."""
    if len(args) == 1:
        ix = args[0]
        n = a.size
        if ix is COLON:
            return np.zeros((0, 0), a.dtype)
        k, ext, is_scalar = _idx_info(ix, n)
        if k.size == 0:
            return a
        if ext != n:
            raise MatlabError(f"A(I) = []: index out of bounds: value {ext} out of bound {n}")
        keep = np.ones(n, bool)
        keep[k] = False
        out = a.ravel(order="F")[keep]
        if a.ndim == 2 and (a.shape[0] == 1 or a.shape[1] == 1):     # vector (or scalar): keeps its orientation
            return out.reshape(-1, 1) if (a.shape[1] == 1 and a.shape[0] != 1) else out.reshape(1, -1)
        if is_scalar:
            return out.reshape(1, -1)                    # MATLAB and Octave: a row
        # Octave gives a column or a row depending on how the index was built, MATLAB a row
        raise Unsupported("deleting several elements of a matrix with a linear index")
    if len(args) != a.ndim:
        # Octave deletes along the array's own dimensions (A(:,1) = [] of a 2x3x4 array gives 2x2x4)
        # or fails (A(:,:,1) = [] of a matrix); MATLAB reshapes first
        raise Unsupported("null assignment with fewer or more subscripts than the array has dimensions "
                          "(MATLAB and Octave differ)")
    cols = [x is COLON for x in args]
    if all(cols):
        return np.zeros((0,) + a.shape[1:], a.dtype)
    if sum(not c for c in cols) == 1:
        d = cols.index(False)
        n = a.shape[d]
        k, ext, _ = _idx_info(args[d], n)
        if k.size == 0:
            return a
        if ext != n:
            raise MatlabError(f"A(..,I,..) = []: index out of bounds: value {ext} out of bound {n}")
        keep = np.ones(n, bool)
        keep[k] = False
        return np.compress(keep, a, axis=d)
    info = [_idx_info(x, a.shape[d]) for d, x in enumerate(args)]
    if any(k.size == 0 for k, _, _ in info):
        return a                                          # an empty slice: nothing to delete
    if any(args[d] is not COLON and np.array_equal(np.unique(k), np.arange(a.shape[d])) for d, (k, _, _) in enumerate(info)):
        # MATLAB treats a subscript covering its whole dimension like ':'; Octave 8 raises an error
        raise Unsupported("null assignment with a subscript that covers a whole dimension (MATLAB and Octave differ)")
    raise MatlabError("a null assignment can only have one non-colon index")


def _assign_nd(a, args, r):
    """``a(args) = r`` with three or more subscripts, or into an N-d array (Octave's Array<T>::assign
    for an array of idx_vector; MATLAB alike, except that a resize through fewer subscripts than the
    array has dimensions, an error in both, is reported the same way).  ``a`` and ``r`` have the same
    class already."""
    n = len(args)
    if n > 2 and a.ndim == n and a.size:
        s = _slices(args, a.shape)
        # one ':' and a vector or scalar for it (the general rules below come to the same)
        if s is not None and sum(x != 1 for x in s[1]) <= 1 and (r.size == 1 or (r.ndim == 2 and 1 in r.shape and r.size == max(s[1]))):
            b = np.array(a, order="K")
            b[s[0]] = r.flat[0] if r.size == 1 else r.reshape(s[1], order="F")
            return ret(b)
    if n == 1:                                       # linear index into an N-d array: no growth
        k, nx, _ = _idx_info(args[0], a.size)
        if nx != a.size:
            raise MatlabError("Octave:index-out-of-bounds: A(I) = X: X must have the same size as I; "
                              "resizing an N-d array with a linear index is ambiguous")
        if r.size != 1 and k.size != r.size:
            raise MatlabError(f"=: nonconformant arguments (op1 is 1x{k.size}, op2 is {_dimstr(r.shape)})")
        b = np.array(a, order="F")
        b.reshape(-1, order="F")[k] = r.ravel(order="F") if r.size != 1 else r.flat[0]
        return ret(b)
    dv = redim(a.shape, n)
    if all(x == 0 for x in a.shape):                 # zero_dims_inquire (the N-d version)
        scal = [_idx_info(x, 0)[2] if x is not COLON else False for x in args]
        cols = [x is COLON for x in args]
        rdv = [0 if cols[i] else _idx_info(x, 0)[1] for i, x in enumerate(args)]
        rhdv = list(r.shape)
        nonsc = sum(not x for x in scal)
        if all(cols):
            rdv = (rhdv + [1] * n)[:n]
        elif nonsc == len(rhdv):
            j = 0
            for i in range(n):
                if scal[i]:
                    continue
                if cols[i]:
                    rdv[i] = rhdv[j]
                j += 1
        else:
            rh0 = list(_chop(r.shape))
            j = 0
            for i in range(n):
                if scal[i]:
                    continue
                if cols[i]:
                    rdv[i] = rh0[j] if j < len(rh0) else 1
                    j += 1
        pos = [np.arange(rdv[i]) if cols[i] else _idx_info(x, 0)[0] for i, x in enumerate(args)]
    else:
        info = [_idx_info(x, dv[i]) for i, x in enumerate(args)]
        pos = [k for k, _, _ in info]
        rdv = [e for _, e, _ in info]
    lens = [p.size for p in pos]
    rh = list(_chop(r.shape))
    isfill = r.size == 1
    j, match = 0, True
    for ln in lens:
        if ln == 1:
            continue
        match = match and j < len(rh) and ln == rh[j]
        j += 1
    match = (match and (j == len(rh) or rh[j] == 1)) or isfill
    if not match:
        if 0 in lens and r.size == 0:
            return ret(a)
        raise MatlabError(f"=: nonconformant arguments (op1 is {_dimstr(canon_shape(lens))}, op2 is {_dimstr(r.shape)})")
    rdv = tuple(int(x) for x in rdv)
    if rdv != tuple(dv):
        if n < a.ndim:
            raise MatlabError("Octave:index-out-of-bounds: resizing an N-d array through fewer subscripts "
                              "than it has dimensions is ambiguous (A(I,J,...) = X: dimensions mismatch)")
        if int(np.prod(rdv, dtype=np.int64)) > MAX_ELEMENTS:
            raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
        b = np.zeros(rdv, a.dtype)
        b[tuple(slice(0, x) for x in dv)] = a.reshape(dv, order="F")
        shape = canon_shape(rdv)
    else:
        b = a.reshape(dv, order="F").copy()
        shape = a.shape
    if all(lens):
        b[np.ix_(*pos)] = r.flat[0] if isfill else r.reshape(lens, order="F")
    return ret(b.reshape(shape, order="F"))


def _assign_cell_paren(v, args, rhs):
    """``c(args) = rhs`` for cell arrays and ``c(args) = []``: the shape and growth rules are those of a numeric array, so
    they are applied to the elements' positions (0: a new element, [] as in MATLAB)."""
    if isinstance(v, np.ndarray) and v.shape == (0, 0) and isinstance(rhs, Cell):
        raise Unsupported("'()' assignment of a cell into a numeric [] (MATLAB makes a cell, Octave stops)")
    empty = v is None
    delete = isinstance(rhs, np.ndarray) and rhs.shape == (0, 0)
    if not (isinstance(v, Cell) or empty) or not (isinstance(rhs, Cell) or delete):
        raise Unsupported("'()' assignment that mixes cell arrays and other values")
    old = [] if empty else list(v.items)
    n, shape = len(old), (0, 0) if empty else v.shape
    at = np.arange(1.0, n + 1).reshape(shape, order="F")
    if delete:
        new, r = [], rhs
    else:
        new = list(rhs.items)
        r = ret(np.arange(n + 1.0, n + len(new) + 1).reshape(rhs.shape, order="F"))
    out = arr(assign_index(at, args, r))
    items = old + new
    return Cell([items[int(k) - 1] if k else np.zeros((0, 0)) for k in out.ravel(order="F")], out.shape)


def assign_index(v, args, rhs):
    """``v(args) = rhs``; ``v`` may be ``None`` (undefined).  Returns the new value.  Follows Octave's
    Array<T>::assign (growth, the shape rules of an empty array, deletion with ``[]``)."""
    for a in args:
        if type(a) is IntV:
            args = [_plain(x) for x in args]
            break
    if type(v) is IntV or type(rhs) is IntV:
        old = None if v is None else _plain(v)
        # MATLAB: x = []; x(k) = int32(...) is an integer array (Octave keeps it double)
        if type(v) is not IntV and old is not None and not (isinstance(old, np.ndarray) and old.size == 0):
            return assign_index(old, args, rhs.value)         # MATLAB keeps the class of the array assigned into
        if type(v) is IntV:
            cls = v.cls
            _int_class((v, rhs), "assignment")
        else:
            cls = rhs.cls
        new = _plain(rhs)
        if not (isinstance(new, np.ndarray) and new.shape == (0, 0)):
            new = ret(_int_round(farrn(new), cls))
        return IntV(cls, assign_index(old, args, new))
    if type(v) is np.ndarray and v.dtype == float and type(rhs) is np.float64:
        # fast path: x(k) = s or x(i, j) = s inside the array (loops of steady-state files)
        if len(args) == 1 and type(args[0]) is np.float64:
            k = args[0]
            if k == int(k) and 1 <= k <= v.size:
                a = np.array(v, order="F")                # Fortran order: the F-order ravel is a view
                a.reshape(-1, order="F")[int(k) - 1] = rhs
                return ret(a)
        elif len(args) == 2 and type(args[0]) is np.float64 and type(args[1]) is np.float64 and v.ndim == 2:
            i, j = args
            if i == int(i) and j == int(j) and 1 <= i <= v.shape[0] and 1 <= j <= v.shape[1]:
                a = v.copy()
                a[int(i) - 1, int(j) - 1] = rhs
                return ret(a)
    if isinstance(v, Tainted):
        arr(v)
    vs, rs = type(v) in (Struct, StructArray), type(rhs) in (Struct, StructArray)
    if vs or rs:
        if (vs and (rs or (isinstance(rhs, np.ndarray) and rhs.shape == (0, 0)))) or \
                (rs and (v is None or (isinstance(v, np.ndarray) and v.size == 0))):
            return sa_assign_index(v, args, rhs)
        if vs and not rs and (is_num(rhs) or isinstance(rhs, (str, Cell))):
            raise MatlabError("invalid assignment to struct array element")
        if rs and is_num(v):
            raise MatlabError("invalid assignment of a struct to a non-struct array element")
    if isinstance(v, Cell) or isinstance(rhs, Cell):
        return _assign_cell_paren(v, args, rhs)
    if isinstance(v, str) or isinstance(rhs, (str, Struct, Handle)):
        raise Unsupported("indexed assignment with char arrays, structs or handles")
    a = np.zeros((0, 0)) if v is None else arrn(v)
    r = arrn(rhs)
    n = len(args)
    if isinstance(rhs, np.ndarray) and r.shape == (0, 0):         # A(I) = []: deletion
        return ret(_delete(a, args))
    a, r = _to_class_of(a, r, v is not None)
    if n == 0:
        raise Unsupported("assignment with an empty subscript list A() = X")
    if n > 2 or a.ndim > 2:
        return _assign_nd(a, args, r)
    if n == 1:
        ix = args[0]
        na = a.size
        k, nx, _ = _idx_info(ix, na)
        if r.size != 1 and k.size != r.size:
            raise MatlabError(f"=: nonconformant arguments (op1 is 1x{k.size}, op2 is {_dimstr(r.shape)})")
        if nx != na:
            if a.shape[0] in (0, 1):
                shape = (1, nx)
            elif a.shape[1] == 1:
                shape = (nx, 1)
            else:
                raise MatlabError("A(I) = X: resizing a matrix with a linear index is ambiguous")
            if nx > MAX_ELEMENTS:
                raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
            b = np.zeros(shape, a.dtype)
            b.reshape(-1, order="F")[:na] = a.reshape(-1, order="F")
            a = b
        else:
            a = a.copy()
        flat = a.reshape(-1, order="F")
        flat[k] = r.ravel(order="F") if r.size != 1 else r.flat[0]
        return ret(flat.reshape(a.shape, order="F"))
    (i, iext, isc), (j, jext, jsc) = _idx_info(args[0], a.shape[0]), _idx_info(args[1], a.shape[1])
    icol, jcol = args[0] is COLON, args[1] is COLON
    if a.shape == (0, 0):
        # Octave's zero_dims_inquire: only a 0x0 array takes the extent of a ':' from the right-hand side
        if icol and jcol and r.ndim == 2:
            rdv = r.shape
        elif not isc and not jsc and r.ndim == 2:
            rdv = (r.shape[0] if icol else iext, r.shape[1] if jcol else jext)
        else:
            rh0, kk = _chop(r.shape), 0
            d0 = iext
            if icol:
                d0, kk = rh0[kk], kk + 1
            elif not isc:
                kk += 1
            d1 = jext
            if jcol:
                d1 = rh0[kk]
            rdv = (d0, d1)
        if icol:
            i = np.arange(rdv[0])
        if jcol:
            j = np.arange(rdv[1])
    else:
        rdv = (iext, jext)
    il, jl = i.size, j.size
    rh = _chop(r.shape)
    if not (r.size == 1 or (len(rh) == 2 and il == rh[0] and jl == rh[1]) or (il == 1 and jl == rh[0] and rh[1] == 1)):
        raise MatlabError(f"=: nonconformant arguments (op1 is {il}x{jl}, op2 is {_dimstr(r.shape)})")
    if tuple(rdv) != a.shape:
        if rdv[0] * rdv[1] > MAX_ELEMENTS:
            raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
        b = np.zeros(rdv, a.dtype)
        b[:a.shape[0], :a.shape[1]] = a
        a = b
    else:
        a = a.copy()
    if il and jl:
        a[np.ix_(i, j)] = r.flat[0] if r.size == 1 else r.reshape(il, jl, order="F")
    return ret(a)


def assign_brace(v, args, rhs):
    if v is None or (isinstance(v, np.ndarray) and v.size == 0):
        v = Cell([], (0, 0))
    if not isinstance(v, Cell):
        raise MatlabError(f"'{{}}' assignment to a {_class(v)}")
    empty = np.zeros((0, 0))
    if len(args) == 1:
        k = as_index_int(args[0]) - 1
        if k < 0:
            raise MatlabError("subscript indices must be positive integers")
        items = list(v.items)
        shp = v.shape
        if k >= len(items):
            if shp[0] > 1 and shp[1] > 1:
                raise MatlabError("a cell matrix cannot be resized with a linear index")
            items += [empty] * (k + 1 - len(items))
            shp = (len(items), 1) if shp[1] == 1 and shp[0] > 1 else (1, len(items))
        items[k] = rhs
        return Cell(items, shp)
    if len(args) == 2:
        i, j = as_index_int(args[0]) - 1, as_index_int(args[1]) - 1
        if i < 0 or j < 0:
            raise MatlabError("subscript indices must be positive integers")
        nr, nc = max(v.shape[0], i + 1), max(v.shape[1], j + 1)
        grid = [[empty] * nc for _ in range(nr)]
        for c in range(v.shape[1]):
            for r_ in range(v.shape[0]):
                grid[r_][c] = v.items[c * v.shape[0] + r_]
        grid[i][j] = rhs
        return Cell([grid[r_][c] for c in range(nc) for r_ in range(nr)], (nr, nc))
    raise Unsupported("cell arrays with more than two dimensions")


# ====================================================================== dates and (minimal) dseries objects
class _Obj:
    """Base of the MATLAB objects pydyn's interpreter knows (Dynare's dates and a read-only part of dseries)."""
    obj_kind = "object"

    def get_field(self, name):
        raise Unsupported(f"{self.obj_kind}: member or method '{name}' is not supported", "function")


class SparseMatrix(_Obj):
    """A sparse matrix that Dynare's functions return or ``speye`` makes (a scipy matrix in compressed columns, ``.value``).  Everything but
    ``size`` and ``issparse``-like questions works on its full copy, which is refused where it would be very large."""
    obj_kind = "sparse matrix"

    def __init__(self, value):
        self.value = value

    def ml_shape(self):
        return tuple(int(x) for x in self.value.shape)

    def dense(self):
        n = self.value.shape
        if n[0] * n[1] > 5e7:
            raise Unsupported(f"this operation on a sparse {n[0]} x {n[1]} matrix (pydyn works on its full copy, which is too large)")
        return np.asfortranarray(self.value.toarray())

    def as_mat_array(self, convert):
        from scipy import sparse
        return sparse.csc_matrix(self.value)


#: the range of every integer class
_INT_RANGE = {f"{u}int{b}": ((0.0, 2.0 ** b - 1) if u else (-2.0 ** (b - 1), 2.0 ** (b - 1) - 1))
              for u in ("", "u") for b in (8, 16, 32, 64)}


def _int_round(x, cls):
    """The double array ``x`` as values of the integer class ``cls``: halves away from zero, NaN to 0, saturation."""
    x = np.where(np.isnan(x), 0.0, np.asarray(x, float))
    t = np.trunc(x)
    with np.errstate(invalid="ignore"):
        t = t + np.where(np.abs(x - t) >= 0.5, np.sign(x), 0.0)
    lo, hi = _INT_RANGE[cls]
    return np.clip(t, lo, hi) + 0.0


class IntV(_Obj):
    """A value of one of MATLAB's integer classes (``cls``): ``value`` holds the numbers as doubles (a scalar or an array).
    64-bit values beyond 2^53 cannot be held exactly: arithmetic on them is refused."""
    __slots__ = ("cls", "value")

    def __init__(self, cls, x):
        self.cls = cls
        x = arrn(x.value if type(x) is IntV else x)
        self.value = ret(np.asarray(_int_round(x, cls), float))

    @property
    def obj_kind(self):
        return self.cls

    def ml_shape(self):
        return shape_of(self.value)

    def array(self):
        return arrn(self.value)

    def exact(self):
        a = self.array()
        if self.cls.endswith("64") and a.size and np.abs(a).max() > 2.0 ** 53:
            raise Unsupported(f"arithmetic on {self.cls} values beyond 2^53")
        return a

    def index(self, args):
        return IntV(self.cls, index(self.value, args))

    def ml_binop(self, op, other, left):
        a, b = (self, other) if left else (other, self)
        return _int_binop(op, a, b)


def _plain(v):
    """``v`` with an integer value replaced by its numbers as doubles."""
    return v.value if type(v) is IntV else v


def _int_class(vals, what):
    """The one integer class among ``vals`` (MATLAB does not combine two)."""
    cls = {v.cls for v in vals if type(v) is IntV}
    if len(cls) > 1:
        x, y = sorted(cls)
        raise MatlabError(f"{what} not implemented for '{x}' by '{y}' operations")
    return cls.pop()


def _int_binop(op, a, b):
    """``a op b`` with an integer operand: computed in double, then rounded and saturated to the integer class."""
    cls = _int_class((a, b), f"binary operator '{op}'")
    for v in (a, b):
        if type(v) is not IntV and not (is_num(v) or isinstance(v, str)):
            raise MatlabError(f"binary operator '{op}' not implemented for '{cls}' by '{_class(v)}' operations")
    x, y = ((v.array() if op in ("==", "~=", "<", ">", "<=", ">=", "&", "|") else v.exact()) if type(v) is IntV else _mlchar.codes(v).astype(float) if isinstance(v, str) else farrn(v) for v in (a, b))
    fn = Interpreter._BIN[op]
    if op in ("==", "~=", "<", ">", "<=", ">=", "&", "|"):
        return fn(ret(x), ret(y))
    if op in ("*", "^") and x.size != 1 and y.size != 1 or op == "/" and y.size != 1 or op == "\\" and x.size != 1:
        raise Unsupported(f"the matrix operator '{op}' on {cls} values")
    elementwise = {"*": times, "/": rdivide, "\\": ldivide, "^": power}.get(op, fn)
    return IntV(cls, elementwise(ret(x), ret(y)))


def _int_vector(p, what):
    a = np.asarray(arrn(p), float)
    if a.size == 0 or not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
        raise MatlabError(f"{what}: invalid input")
    return a


class DatesV(_Obj):
    """Dynare's ``dates`` object: a frequency and a column vector of times (``freq`` / ``time`` members), with the
    semantics of matlab/dseries/src/@dates (plus, minus, colon, comparisons, subsref).  Nothing changes it, except ``+d`` and
    ``-d`` under ``replicate_dynare_bugs`` (:meth:`ml_unop`)."""
    obj_kind = "dates"
    __slots__ = ("freq", "time")

    def __init__(self, freq, time):
        self.freq = None if freq is None else int(freq)
        self.time = np.asarray(time, dtype=np.int64).reshape(-1)

    @property
    def ndat(self):
        return int(self.time.size)

    def _dates(self):
        from .dates import Date
        return [Date(self.freq, int(t)) for t in self.time]

    def strings(self):
        return [str(d) for d in self._dates()]

    def get_field(self, name):
        if name == "freq":
            return _F(self.freq) if self.freq is not None else np.zeros((0, 0))
        if name == "time":
            return self.time.astype(float).reshape(-1, 1) if self.time.size else np.zeros((0, 1))
        if name in ("ndat", "length"):
            return _F(self.ndat)
        if name == "isempty":
            return np.bool_(self.ndat == 0)
        if name == "char":
            if self.ndat > 1:
                raise MatlabError("The input argument must be a dates object with one element!")
            return self.strings()[0] if self.ndat else ""
        if name == "strings":
            return Cell(self.strings(), (1, self.ndat))
        if name in ("year", "subperiod"):
            ds = self._dates()
            return np.array([[float(getattr(d, "year" if name == "year" else "subperiod"))] for d in ds]).reshape(-1, 1)
        if name == "sort":
            return DatesV(self.freq, np.sort(self.time))
        if name == "unique":      # Dynare: unique(time, 'legacy') (last occurrences), kept in the order of their positions
            if self.ndat == 1:
                return self
            keep = [i for i in range(self.ndat) if self.time[i] not in self.time[i + 1:]]
            return DatesV(self.freq, self.time[keep])
        if name == "remove":
            return _DatesMethod(self, name)
        raise Unsupported(f"dates: member or method '{name}' is not supported", "function")

    def ml_unop(self, op, held=True, replicate=False):
        """dates/uplus.m, uminus.m: ``+d`` is the next period, ``-d`` the one before.  Dynare moves the object itself, which shows
        where the user still has it (``held``: a variable, a field, the dates of a series)."""
        out = DatesV(self.freq, self.time + (1 if op == "+" else -1))
        if held and self.ndat and dynare_bug("date-unary-shift-changes-operand", replicate):
            self.time = out.time
            return self
        return out

    def index(self, args):
        if len(args) != 1:
            raise Unsupported("dates indexed with several subscripts", "function")
        a = args[0]
        if a is COLON:
            raise MatlabError(f"dates::subsref: indices has to be a vector of positive integers less than or equal to {self.ndat}!")
        if type(a) in _SCALT or isinstance(a, np.ndarray):
            v = np.asarray(arrn(a))
            if v.size == 0:
                return DatesV(self.freq, np.zeros(0, np.int64))
            if v.ndim == 2 and min(v.shape) != 1:
                raise MatlabError(f"dates::subsref: indices has to be a vector of positive integers less than or equal to {self.ndat}!")
            v = v.reshape(-1)
            if v.dtype == bool:
                if v.size == self.ndat:
                    return DatesV(self.freq, self.time[v])
            elif v.size == self.ndat and not (np.all(v == np.round(v)) and np.all(v > 0) and np.all(v <= self.ndat)):
                raise Unsupported("dates indexed with a numeric vector of the length of the dates object that is not a list of positions "
                                  "(Dynare treats it as a logical mask)", "function")
            elif np.all(v == np.round(v)) and np.all(v > 0) and np.all(v <= self.ndat):
                return DatesV(self.freq, self.time[v.astype(int) - 1])
            raise MatlabError(f"dates::subsref: indices has to be a vector of positive integers less than or equal to {self.ndat}!")
        raise MatlabError(f"dates::subsref: indices has to be a vector of positive integers less than or equal to {self.ndat}!")

    def snapshot(self):
        return self


def _dates_set(name, args):
    """``remove``, ``setdiff``, ``intersect`` and ``union`` of dates objects."""
    if len(args) != 2 and not (name == "union" and args) or any(type(a) is not DatesV for a in args):
        raise MatlabError(f"dates:{name}: All input arguments must be dates objects.")
    o = args[0]
    if name == "union":
        return DatesV(o.freq, np.unique(_make_dates(args).time))
    p = args[1]
    if o.freq != p.freq:
        if name == "intersect":
            return DatesV(None, [])
        raise MatlabError(f"dates:{name}: All input arguments must have common frequency.")
    if name == "intersect":
        return DatesV(o.freq, o.time if np.array_equal(o.time, p.time) else np.intersect1d(o.time, p.time))
    if name == "setdiff" and p.ndat == 0:
        return o
    return DatesV(o.freq, np.setdiff1d(o.time, p.time))


class _DatesMethod:
    """``d.remove`` before its argument."""

    def __init__(self, d, name):
        self.d, self.name = d, name

    def ml_index(self, args, brace=False):
        return _dates_set(self.name, [self.d, *args])


def _fresh_refs():
    v = object()
    return sys.getrefcount(v)


_OBJ = (DatesV,)
_FRESH_REFS = _fresh_refs()                  # sys.getrefcount of an object that only one local variable holds
_FREQ_CHARS = {"y": 1, "a": 1, "h": 2, "s": 2, "q": 4, "m": 12, "w": 52, "d": 365}


def _make_dates(args):
    """``dates(...)`` as the constructor of Dynare's dates class."""
    from .dates import Date, DateError
    if not args:
        return DatesV(None, [])
    if all(type(a) is DatesV for a in args):
        out = args[0]
        for p in args[1:]:
            if out.freq is not None and p.freq is not None and out.freq != p.freq:
                raise MatlabError("dates:horzcat: All input arguments must have the same frequency.")
            if out.ndat == 0:
                out = p
            elif p.ndat:
                out = DatesV(out.freq, np.concatenate([out.time, p.time]))
        return DatesV(out.freq, out.time)
    if all(isinstance(a, str) for a in args) and not (len(args) == 1 and args[0].lower() in _FREQ_CHARS) \
            and not all(Date.is_date(a) for a in args):
        raise MatlabError("The input cannot be interpreted as a date.")
    if all(isinstance(a, str) and Date.is_date(a) for a in args):
        ds = [Date.parse(a) for a in args]
        if any(d.freq != ds[0].freq for d in ds):
            raise MatlabError("dates:ArgCheck: All dates passed as inputs must have the same frequency!")
        return DatesV(ds[0].freq, [d.time for d in ds])
    if args and (isinstance(args[0], str) and args[0].lower() in _FREQ_CHARS
                 or type(args[0]) in _SCALT and float(args[0]) in (1, 2, 4, 12, 52)):
        f = args[0]
        freq = _FREQ_CHARS[f.lower()] if isinstance(f, str) else int(f)
        if freq == 365:
            raise Unsupported("daily dates built from numbers", "function")
        if len(args) == 1:
            return DatesV(freq, [])
        if len(args) == 2 and freq == 1:
            return DatesV(freq, _int_vector(args[1], "dates").reshape(-1))
        if len(args) == 3 and freq != 52:
            y, s = _int_vector(args[1], "dates").reshape(-1), _int_vector(args[2], "dates").reshape(-1)
            if np.any(s < 1) or np.any(s > freq):
                raise MatlabError(f"dates:ArgCheck: Third input must contain integers between 1 and {freq}.")
            return DatesV(freq, y * freq + s)
    raise Unsupported("this form of the dates constructor", "function")


def _dates_cmp_args(a, b, op):
    if type(a) is not DatesV or type(b) is not DatesV:
        raise MatlabError(f"dates:{op}:ArgCheck: Input arguments have to be dates objects!")
    if a.freq != b.freq:
        raise MatlabError(f"dates:{op}:ArgCheck: Input arguments must have common frequency!")
    if a.ndat != b.ndat and not (a.ndat == 1 or b.ndat == 1):
        raise MatlabError(f"dates:{op}:ArgCheck: Dimensions are not consistent!")


def _dates_binop(op, a, b):
    """``a op b`` where an operand is a dates object (matlab/dseries/src/@dates)."""
    if hasattr(a, "obj_kind") and a.obj_kind == "dseries" or hasattr(b, "obj_kind") and b.obj_kind == "dseries":
        raise Unsupported(f"operator {op} between a dates object and a dseries object", "function")
    if op in ("==", "~=", "!=", "<", ">", "<=", ">="):
        name = {"==": "eq", "~=": "ne", "!=": "ne", "<": "lt", ">": "gt", "<=": "le", ">=": "ge"}[op]
        if name == "eq" and type(a) is DatesV and type(b) is DatesV and a.ndat > 1 and b.ndat > 1 and a.ndat != b.ndat:
            return np.bool_(False)
        _dates_cmp_args(a, b, name)
        x, y = a.time.reshape(-1, 1), b.time.reshape(-1, 1)
        r = {"eq": x == y, "ne": x != y, "lt": x < y, "gt": x > y, "le": x <= y, "ge": x >= y}[name]
        return np.bool_(r[0, 0]) if r.size == 1 else r
    if op == "+":
        if type(a) is DatesV and type(b) is DatesV:
            if a.freq != b.freq:
                raise MatlabError("dates:plus:ArgCheck: Input arguments must have common frequency.")
            if b.ndat == 0:
                return a
            if a.ndat == 0:
                return b
            return DatesV(a.freq, np.concatenate([a.time, b.time]))
        d, p = (a, b) if type(a) is DatesV else (b, a)
        v = _plus_minus_operand(d, p, "plus")
        return DatesV(d.freq, d.time + v)
    if op == "-":
        if type(a) is DatesV and type(b) is DatesV:
            if a.freq != b.freq:
                raise MatlabError("dates:minus:ArgCheck: Input arguments must have common frequencies.")
            if a.ndat == 0 or b.ndat == 0:
                raise MatlabError("dates:minus:ArgCheck: Input arguments must not be empty.")
            if a.ndat != b.ndat and a.ndat != 1 and b.ndat != 1:
                raise MatlabError("dates:minus:ArgCheck: Input arguments lengths are not consistent.")
            n = max(a.ndat, b.ndat)
            return (np.broadcast_to(a.time, (n,)) - np.broadcast_to(b.time, (n,))).astype(float).reshape(-1, 1)
        if type(a) is DatesV:
            return DatesV(a.freq, a.time - _plus_minus_operand(a, b, "minus"))
        raise MatlabError("dates:minus:ArgCheck: Invalid input.")
    raise Unsupported(f"operator {op} on dates objects", "function")


def _plus_minus_operand(d, p, name):
    if isinstance(p, (str, Cell, Struct)) or type(p) in _OBJ:
        raise MatlabError(f"dates:{name}:ArgCheck: Invalid input.")
    if isinstance(p, (bool, np.bool_)) or (isinstance(p, np.ndarray) and p.dtype == bool):
        raise MatlabError(f"dates:{name}:ArgCheck: Invalid input.")
    v = np.asarray(arrn(p), float)
    ok = v.size >= 1 and np.all(np.isfinite(v)) and np.all(v == np.round(v)) and \
        (v.size == 1 or (min(v.shape) == 1 and (v.size == d.ndat or d.ndat == 1)))
    if not ok or v.ndim > 2:
        raise MatlabError(f"dates:{name}:ArgCheck: " + ("Invalid input." if name == "plus" else
                          "Second argument has to be a vector of integers or scalar integer."))
    return v.reshape(-1).astype(np.int64)


def _dates_colon(a, b, c=None):
    if c is None:
        o, p, step = a, b, 1
    else:
        o, p = a, c
        if type(b) in _OBJ:
            raise MatlabError("dates:colon:ArgCheck: In an expression like A:d:B, A and B must be one element dates objects and d a scalar integer.")
        step = scalar(b, "step")
        if step != round(step):
            raise MatlabError("dates:colon:ArgCheck: In an expression like A:d:B, A and B must be one element dates objects and d a scalar integer.")
        step = int(step)
        if step == 0:
            raise MatlabError("dates:colon:ArgCheck: In an expression like A:d:B, d (the incremental number of periods) must nonzero.")
    if not (type(o) is DatesV and type(p) is DatesV and o.ndat == 1 and p.ndat == 1):
        raise MatlabError("dates:colon:ArgCheck: In an expression like A:B, A and B must be one element dates objects.")
    if o.freq != p.freq:
        raise MatlabError("dates:colon:ArgCheck: Input arguments must have common frequency.")
    t0, t1 = int(o.time[0]), int(p.time[0])
    if t0 > t1 and step > 0:
        raise MatlabError("dates:colon:ArgCheck: First date must preceed the second one.")
    if t1 > t0 and step < 0:
        raise MatlabError("dates:colon:ArgCheck: Second date must preceed the first one.")
    if abs(t1 - t0) // abs(step) > MAX_ELEMENTS:
        raise Unsupported(f"range with more than {MAX_ELEMENTS} elements")
    return DatesV(o.freq, np.arange(t0, t1 + (1 if step > 0 else -1), step))


def native_dates(text):
    """Dynare's preprocessor rewrites date literals (``2000Q1``, ``3Y``, ...) of native MATLAB statements as
    ``dates('2000Q1')`` (NativeStatement::writeOutput; ``$2000Q1`` is left alone, minus the dollar sign)."""
    date = r"-?\d+(?:[YyAa]|[Mm](?:1[0-2]|[1-9])|[Qq][1-4]|[SsHh][12])"
    out = re.sub(r"(?<![$\d\-'A-Za-z_])(" + date + ")", r"dates('\1')", text)
    return re.sub(r"\$(" + date + ")", r"\1", out)


# ====================================================================== lexer
KEYWORDS = {"if", "elseif", "else", "end", "for", "while", "switch", "case", "otherwise", "break",
            "continue", "return", "function", "try", "catch", "global", "persistent", "endfunction",
            "endif", "endfor", "endwhile", "endswitch", "end_try_catch", "parfor", "classdef"}
_END_ALIASES = {"endfunction", "endif", "endfor", "endwhile", "endswitch", "end_try_catch"}
#: names accepted in command syntax (``hold on``, ``close all``, ``load file``) at the start of a line
COMMAND_WORDS = {"close", "clear", "clc", "hold", "format", "warning", "more", "figure", "load", "save",
                 "addpath", "rmpath", "diary", "echo", "pause", "disp", "dbstop", "profile", "delete",
                 "cd", "clearvars", "pkg", "graphics_toolkit", "drawnow", "grid", "box", "axis", "clf",
                 "dynare", "type", "which", "mex", "import", "syms", "tic", "toc", "legend", "colormap",
                 "shading", "rng", "beep", "commandwindow", "dbclear", "keyboard", "print", "run", "set_historical_values", "prior",
                 "plot_contributions"}
_CMD_RE = re.compile(r"^\s*([A-Za-z_]\w*)[ \t]+(?![=(;,]|[-+*/^<>~&|.:]?=|[-+*/^<>&|:](?:\s|$)|\.[*/^\\'])(\S[^;,%]*)(.*)$")
_NUM_RE = re.compile(r"(?:\d+(?:\.(?![*/^\\'])\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?")
_ID_RE = re.compile(r"[A-Za-z]\w*")      # MATLAB identifiers start with a letter
_OPS3 = ("...",)
_OPS2 = ("==", "~=", "!=", "<=", ">=", "&&", "||", ".*", "./", ".\\", ".^", ".'")
_OPS1 = "+-*/\\^'<>&|~!=()[]{},;:.@"


class Tok:
    __slots__ = ("k", "v", "ws", "line", "col")

    def __init__(self, k, v, ws, line, col=0):
        self.k, self.v, self.ws, self.line, self.col = k, v, ws, line, col

    def __repr__(self):
        return f"{self.k}:{self.v!r}"


def tokenize(lines):
    """``lines``: list of source lines (str) or ``("dyn", k)`` placeholders for Dynare statements."""
    toks = []
    depth = []                 # stack of open brackets
    cont = False               # previous line ended with ...
    block_comment = 0
    for ln, text in enumerate(lines):
        if not isinstance(text, str):
            toks.append(Tok("dyn", text[1], True, ln))
            toks.append(Tok("nl", "\n", True, ln))
            depth, cont = [], False
            continue
        st = text.strip()
        if block_comment:
            if st == "%}":
                block_comment -= 1
            elif st == "%{":
                block_comment += 1
            continue
        if st == "%{":
            block_comment = 1
            continue
        i, n = 0, len(text)
        if not depth and not cont:
            m = _CMD_RE.match(text)
            if m and m.group(1) in COMMAND_WORDS:
                toks.append(Tok("cmd", (m.group(1), m.group(2).strip()), True, ln))
                i = m.end(2)
        cont = False
        ws = True
        while i < n:
            c = text[i]
            if c in " \t\r\n\f\v":
                ws = True
                i += 1
                continue
            if c == "%":
                break
            if text.startswith("...", i):
                cont = True
                break
            prev = toks[-1] if toks and toks[-1].k != "nl" else None
            if c == "'" or c == '"':
                value_end = prev is not None and (prev.k in ("num", "id", "str") or (prev.k == "op" and prev.v in (")", "]", "}", "'", ".'"))
                                                  or (prev.k == "kw" and prev.v == "end"))
                in_br = bool(depth) and depth[-1] in "[{"
                if c == "'" and value_end and (not ws or not in_br):
                    toks.append(Tok("op", "'", ws, ln, i))
                    i += 1
                    ws = False
                    continue
                j = i + 1
                buf = []
                while True:
                    if j >= n:
                        toks.append(Tok("err", "unterminated string", ws, ln, i))
                        j = n
                        break
                    if text[j] == c:
                        if j + 1 < n and text[j + 1] == c:
                            buf.append(c)
                            j += 2
                            continue
                        toks.append(Tok("str" if c == "'" else "dstr", "".join(buf), ws, ln, i))
                        j += 1
                        break
                    buf.append(text[j])
                    j += 1
                i = j
                ws = False
                continue
            m = _NUM_RE.match(text, i)
            if m and (c.isdigit() or c == "."):
                s = m.group(0)
                j = m.end()
                if j < n and (text[j].isalpha() or text[j] == "_"):
                    toks.append(Tok("err", f"bad number or date literal {text[i:j + 3]!r}", ws, ln, i))
                else:
                    toks.append(Tok("num", float(s.replace("d", "e").replace("D", "e")), ws, ln, i))
                i = j
                ws = False
                continue
            m = _ID_RE.match(text, i)
            if m:
                s = m.group(0)
                if s in KEYWORDS and not (prev is not None and prev.k == "op" and prev.v == "."):
                    toks.append(Tok("kw", "end" if s in _END_ALIASES else s, ws, ln, i))
                else:
                    toks.append(Tok("id", s, ws, ln, i))
                i = m.end()
                ws = False
                continue
            two = text[i:i + 2]
            if two in _OPS2:
                toks.append(Tok("op", two, ws, ln, i))
                i += 2
                ws = False
                continue
            if c in _OPS1:
                if c in "([{":
                    depth.append(c)
                elif c in ")]}" and depth:
                    depth.pop()
                toks.append(Tok("op", c, ws, ln, i))
                i += 1
                ws = False
                continue
            toks.append(Tok("err", f"unexpected character {c!r}", ws, ln, i))
            i += 1
            ws = False
        if not cont:
            toks.append(Tok("nl", "\n", True, ln))
    toks.append(Tok("eof", None, True, len(lines)))
    return toks


# ====================================================================== syntax tree
class Node:
    __slots__ = ("line", "echo")
    _fields = ()

    def __init__(self, *a):
        for k, v in zip(self._fields, a):
            setattr(self, k, v)
        self.line = None
        self.echo = False            # an assignment or expression with no semicolon after it: MATLAB shows the value

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(repr(getattr(self, f)) for f in self._fields)})"


def _node(name, fields):
    fields = tuple(fields.split())
    return type(name, (Node,), {"__slots__": fields, "_fields": fields})


Num = _node("Num", "v")
Str = _node("Str", "v dq")
Id = _node("Id", "name")
ColonAll = _node("ColonAll", "")
End = _node("End", "")
Unop = _node("Unop", "op e")
Binop = _node("Binop", "op l r")
Range = _node("Range", "a b c")
Index = _node("Index", "base args brace")
Field = _node("Field", "base name dyn")
Matrix = _node("Matrix", "rows")
CellLit = _node("CellLit", "rows")
AnonFunc = _node("AnonFunc", "params body")
FuncHandle = _node("FuncHandle", "name")
BadExpr = _node("BadExpr", "text why")

ExprStmt = _node("ExprStmt", "e text")
Assign = _node("Assign", "targets rhs text brk")
If = _node("If", "clauses orelse text")
For = _node("For", "var e body text")
While = _node("While", "cond body text")
Switch = _node("Switch", "e cases default text")
Break = _node("Break", "text")
Continue = _node("Continue", "text")
Return = _node("Return", "text")
Try = _node("Try", "body ident handler text")
Global = _node("Global", "names text")
Command = _node("Command", "name args text")
Dyn = _node("Dyn", "k text")
Unparsed = _node("Unparsed", "text why")
FuncDef = _node("FuncDef", "name ins outs body text")


class HostFunc(FuncDef):
    """A function with nested functions.  It and they run in the interpreter only: the translators take plain FuncDef."""
    __slots__ = ()


class NestedFunc(HostFunc):
    """A function written inside another: ``parent``, and ``shared``, the variables that are the parent's (those the parent's
    own code or header names, but for the nested function's inputs and outputs)."""
    __slots__ = ("parent", "shared")


class _SharedVars(dict):
    """The workspace of a nested function: the names in ``shared`` are read and written in the parent's ``outer``."""

    def __init__(self, outer, shared):
        super().__init__()
        self.outer, self.shared = outer, shared

    def __getitem__(self, k):
        return self.outer[k] if k in self.shared else dict.__getitem__(self, k)

    def __setitem__(self, k, v):
        if k in self.shared:
            self.outer[k] = v
        else:
            dict.__setitem__(self, k, v)

    def __delitem__(self, k):
        if k in self.shared:
            del self.outer[k]
        else:
            dict.__delitem__(self, k)

    def __contains__(self, k):
        return k in self.outer if k in self.shared else dict.__contains__(self, k)

    def __iter__(self):
        yield from dict.__iter__(self)
        yield from (k for k in self.shared if k in self.outer)

    def __len__(self):
        return sum(1 for _ in self)

    def get(self, k, default=None):
        return self[k] if k in self else default

    def pop(self, k, *default):
        if k in self:
            v = self[k]
            del self[k]
            return v
        return dict.pop(self, k, *default)

    def setdefault(self, k, v=None):
        if k not in self:
            self[k] = v
        return self[k]

    def update(self, *a, **kw):
        for k, v in dict(*a, **kw).items():
            self[k] = v

    def keys(self):
        return list(self)

    def items(self):
        return [(k, self[k]) for k in self]

    def values(self):
        return [self[k] for k in self]

    def copy(self):
        return dict(self.items())

    def clear(self):
        for k in list(self):
            del self[k]


def _own_names(f):
    """The variables a function's header and own code name (nested functions are not in ``f.body``)."""
    names = set(f.ins) | set(f.outs)
    for n in walk(f.body):
        if isinstance(n, Id):
            names.add(n.name)
        elif isinstance(n, For):
            names.add(n.var)
        elif isinstance(n, Global):
            names.update(n.names)
    return names

_BLOCK_END = {"end", "else", "elseif", "case", "otherwise", "catch", "function"}


class Parser:
    def __init__(self, lines):
        self.lines = lines
        self.toks = tokenize(lines)
        self.i = 0
        self.idx_depth = 0
        self.in_mat = [False]
        self.end_functions = self._functions_use_end()
        self.nested = []             # the nested functions found, in file order

    # ---- helpers
    @property
    def t(self):
        return self.toks[self.i]

    def peek(self, k=1):
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def is_op(self, *ops):
        t = self.toks[self.i]
        return t.k == "op" and t.v in ops

    def is_kw(self, *kws):
        t = self.toks[self.i]
        return t.k == "kw" and t.v in kws

    def expect_op(self, op):
        if not self.is_op(op):
            raise ParseError(f"expected {op!r}, found {self._show(self.t)}")
        self.i += 1

    @staticmethod
    def _show(t):
        return "end of line" if t.k == "nl" else ("end of input" if t.k == "eof" else repr(t.v))

    def src(self, a, b=None):
        """Source text of lines a..b (token line numbers)."""
        b = a if b is None else b
        return "\n".join(x for x in self.lines[a:b + 1] if isinstance(x, str)).strip()

    def _functions_use_end(self):
        nfun = nopen = nend = 0
        br = 0
        for t in self.toks:
            if t.k == "op" and t.v in "([{" and len(t.v) == 1:
                br += 1
            elif t.k == "op" and t.v in ")]}" and len(t.v) == 1:
                br = max(0, br - 1)
            elif t.k == "nl":
                br = 0
            elif t.k == "kw" and br == 0:
                if t.v == "function":
                    nfun += 1
                elif t.v in ("if", "for", "while", "switch", "try", "parfor"):
                    nopen += 1
                elif t.v == "end":
                    nend += 1
        return nfun > 0 and nend >= nopen + nfun

    # ---- expressions
    def expr(self):
        left = self.andand()
        while self.is_op("||"):
            self.i += 1
            left = Binop("||", left, self.andand())
        return left

    def andand(self):
        left = self.elor()
        while self.is_op("&&"):
            self.i += 1
            left = Binop("&&", left, self.elor())
        return left

    def elor(self):
        left = self.eland()
        while self.is_op("|"):
            self.i += 1
            left = Binop("|", left, self.eland())
        return left

    def eland(self):
        left = self.cmp()
        while self.is_op("&"):
            self.i += 1
            left = Binop("&", left, self.cmp())
        return left

    def cmp(self):
        left = self.rng()
        while self.is_op("==", "~=", "!=", "<", "<=", ">", ">="):
            if self._mat_break():
                break
            op = self.t.v
            self.i += 1
            left = Binop("~=" if op == "!=" else op, left, self.rng())
        return left

    def rng(self):
        a = self.add()
        if self.is_op(":") and not self._colon_ends():
            self.i += 1
            b = self.add()
            if self.is_op(":") and not self._colon_ends():
                self.i += 1
                return Range(a, b, self.add())
            return Range(a, None, b)
        return a

    def _colon_ends(self):
        nx = self.peek()
        return nx.k == "op" and nx.v in (")", ",") or nx.k in ("nl", "eof")

    def _mat_break(self):
        """Inside [ ] or { }, ``a -b`` separates two elements while ``a - b`` and ``a-b`` do not."""
        if not self.in_mat[-1]:
            return False
        t, nx = self.t, self.peek()
        return t.ws and not nx.ws

    def add(self):
        left = self.mul()
        while self.is_op("+", "-"):
            if self._mat_break():
                break
            op = self.t.v
            self.i += 1
            left = Binop(op, left, self.mul())
        return left

    def mul(self):
        left = self.unary()
        while self.is_op("*", "/", "\\", ".*", "./", ".\\"):
            op = self.t.v
            self.i += 1
            left = Binop(op, left, self.unary())
        return left

    def unary(self):
        if self.is_op("-", "+", "~", "!"):
            op = self.t.v
            self.i += 1
            return Unop("~" if op == "!" else op, self.unary())
        return self.power()

    def power(self):
        left = self.postfix()
        while True:
            if self.is_op("'", ".'"):
                self.i += 1
                left = Unop("'", left)
            elif self.is_op("^", ".^"):
                op = self.t.v
                self.i += 1
                left = Binop(op, left, self.pow_operand())
            else:
                return left

    def pow_operand(self):
        if self.is_op("-", "+", "~", "!"):
            op = self.t.v
            self.i += 1
            return Unop("~" if op == "!" else op, self.pow_operand())
        return self.postfix()

    def args(self, close):
        self.idx_depth += 1
        self.in_mat.append(False)
        out = []
        try:
            while self.t.k == "nl" and close == "}":
                self.i += 1
            if self.is_op(close):
                self.i += 1
                return out
            while True:
                if self.is_op(":") and self.peek().k == "op" and self.peek().v in (",", close):
                    self.i += 1
                    out.append(ColonAll())
                else:
                    out.append(self.expr())
                if self.is_op(","):
                    self.i += 1
                    continue
                self.expect_op(close)
                return out
        finally:
            self.idx_depth -= 1
            self.in_mat.pop()

    def postfix(self):
        e = self.primary()
        while True:
            t = self.t
            if t.k != "op":
                return e
            if t.v == "(":
                if self.in_mat[-1] and t.ws:
                    return e
                self.i += 1
                e = Index(e, self.args(")"), False)
            elif t.v == "{":
                if self.in_mat[-1] and t.ws:
                    return e
                self.i += 1
                e = Index(e, self.args("}"), True)
            elif t.v == "." and not t.ws and self.peek().k in ("id", "kw") and not self.peek().ws:
                self.i += 1
                e = Field(e, self.t.v, None)
                self.i += 1
            elif t.v == "." and not t.ws and self.peek().k == "op" and self.peek().v == "(":
                self.i += 2
                self.in_mat.append(False)
                d = self.expr()
                self.in_mat.pop()
                self.expect_op(")")
                e = Field(e, None, d)
            else:
                return e

    def primary(self):
        t = self.t
        if t.k == "num":
            self.i += 1
            return Num(_F(t.v))
        if t.k == "str" or t.k == "dstr":
            self.i += 1
            return Str(t.v, t.k == "dstr")
        if t.k == "id":
            self.i += 1
            return Id(t.v)
        if t.k == "kw" and t.v == "end" and self.idx_depth > 0:
            self.i += 1
            return End()
        if t.k == "op":
            if t.v == "(":
                self.i += 1
                self.in_mat.append(False)
                e = self.expr()
                self.in_mat.pop()
                self.expect_op(")")
                return Unop("()", e)
            if t.v == "[":
                self.i += 1
                return Matrix(self.matrix("]"))
            if t.v == "{":
                self.i += 1
                return CellLit(self.matrix("}"))
            if t.v == "@":
                self.i += 1
                if self.is_op("("):
                    self.i += 1
                    params = []
                    while not self.is_op(")"):
                        if self.t.k == "id":
                            params.append(self.t.v)
                        elif self.is_op("~"):
                            params.append("~")
                        else:
                            raise ParseError("bad parameter list of an anonymous function")
                        self.i += 1
                        if self.is_op(","):
                            self.i += 1
                    self.i += 1
                    self.in_mat.append(False)
                    save, self.idx_depth = self.idx_depth, 0
                    body = self.expr()
                    self.idx_depth = save
                    self.in_mat.pop()
                    return AnonFunc(params, body)
                if self.t.k == "id":
                    name = self.t.v
                    self.i += 1
                    while self.is_op(".") and self.peek().k == "id":
                        name += "." + self.peek().v
                        self.i += 2
                    return FuncHandle(name)
                raise ParseError("bad function handle")
        if t.k == "err":
            raise ParseError(t.v)
        raise ParseError(f"unexpected {self._show(t)}")

    def matrix(self, close):
        rows, row = [], []
        self.in_mat.append(True)
        save = self.idx_depth          # 'end' keeps its meaning inside brackets within an index: a([1 end])
        try:
            while True:
                t = self.t
                if t.k == "op" and t.v == close:
                    self.i += 1
                    break
                if t.k == "nl" or (t.k == "op" and t.v == ";"):
                    self.i += 1
                    if row:
                        rows.append(row)
                        row = []
                    continue
                if t.k == "op" and t.v == ",":
                    self.i += 1
                    continue
                if t.k in ("eof", "dyn", "cmd"):
                    raise ParseError("unbalanced brackets")
                row.append(self.expr())
            if row:
                rows.append(row)
            return rows
        finally:
            self.in_mat.pop()
            self.idx_depth = save

    # ---- statements
    def program(self):
        """Parse everything; returns (statements, functions)."""
        body, funcs = [], {}
        while self.t.k != "eof":
            if self.is_kw("function"):
                f = self.funcdef()
                funcs.setdefault(f.name, f)
                for g in self.nested:
                    funcs.setdefault(g.name, g)
                self.nested = []
                continue
            if self.is_kw("end", "else", "elseif", "case", "otherwise", "catch"):
                raise ParseError(f"'{self.t.v}' without a matching block opener (line: {self.src(self.t.line)!r})")
            s = self.statement()
            if s is not None:
                body.append(s)
        return body, funcs

    def block(self, stop, opener_line=None):
        out = []
        while True:
            t = self.t
            if t.k == "eof":
                raise ParseError("unexpected end of input inside a block (missing 'end')")
            if t.k == "kw" and t.v in stop:
                return out
            if t.k == "kw" and t.v in _BLOCK_END:
                raise ParseError(f"unexpected '{t.v}' (line: {self.src(t.line)!r})")
            s = self.statement(opener_line)
            if s is not None:
                out.append(s)

    def _skip_seps(self):
        while self.t.k == "nl" or self.is_op(";", ","):
            self.i += 1

    def _end_stmt(self):
        t = self.t
        if t.k in ("nl", "eof") or (t.k == "op" and t.v in (";", ",")):
            while self.is_op(";", ","):
                self.i += 1
            if self.t.k == "nl":
                self.i += 1
            return
        if t.k == "kw" and t.v in _BLOCK_END:
            return
        raise ParseError(f"unexpected {self._show(t)}")

    def _header_expr(self, line0):
        """Condition of if/while/switch/case: a failure here makes the block undecidable, not unparseable."""
        start = self.i
        try:
            self.in_mat.append(False)
            e = self.expr()
            if not (self.t.k in ("nl", "eof", "id", "kw", "cmd", "dyn") or self.is_op(",", ";", "[", "(")):
                raise ParseError(f"unexpected {self._show(self.t)}")
            return e
        except ParseError as exc:
            self.i = start
            while self.t.k not in ("nl", "eof"):
                self.i += 1
            return BadExpr(self.src(line0), str(exc))
        finally:
            self.in_mat.pop()

    def statement(self, opener_line=None):
        t = self.t
        if t.k == "nl" or (t.k == "op" and t.v in (";", ",")):
            self.i += 1
            return None
        line0 = t.line
        if t.k == "dyn":
            self.i += 1
            s = Dyn(t.v, None)
            s.line = line0
            return s
        if t.k == "cmd":
            self.i += 1
            s = Command(t.v[0], t.v[1], self.src(line0))
            s.line = line0
            return s
        if t.k == "kw":
            s = self.compound(t)
            if s is not None:
                s.line = line0
                return s
        start = self.i
        idx_depth, in_mat = self.idx_depth, list(self.in_mat)
        try:
            s = self.simple()
            after = self.t
            self._end_stmt()
            s.echo = not (after.k == "op" and after.v == ";")
            s.text = self.src(line0, self.toks[self.i - 1].line)
            s.line = line0
            return s
        except ParseError as exc:
            self.idx_depth, self.in_mat = idx_depth, in_mat
            self.i = start
            return self._recover(line0, opener_line, str(exc))

    def _recover(self, line0, opener_line, why):
        """Skip ONE statement that could not be parsed: up to the next ';' or ',' outside brackets, or
        the end of the line.  The rest of the line is parsed normally."""
        depth, j = 0, self.i
        first = self.toks[j]
        end = None
        while True:
            t = self.toks[j]
            if t.k in ("eof", "dyn"):
                break
            if t.k == "op" and t.v in ("(", "[", "{"):
                depth += 1
            elif t.k == "op" and t.v in (")", "]", "}"):
                depth -= 1
            elif (t.k == "nl" or (t.k == "op" and t.v in (";", ","))) and depth <= 0:
                end = j
                break
            elif t.k == "kw" and depth <= 0 and t.v in ("end", "else", "elseif", "case", "otherwise", "catch") \
                    and opener_line is not None and t.line == opener_line and j > self.i:
                end = j - 1
                break
            elif t.k == "nl" and t.line - line0 > 400:
                break
            j += 1
        if end is None or "unterminated" in why:   # unbalanced brackets or quotes: the whole line is suspect
            j = self.i
            while self.toks[j].k not in ("nl", "eof", "dyn"):
                j += 1
            end = j
            first = next((t for t in self.toks[:self.i + 1][::-1] if t.line != line0), None)
            first = Tok("op", "", True, line0, 0)
        te = self.toks[end]
        last_line = te.line if te.k != "eof" else self.toks[end - 1].line
        if last_line == line0 and isinstance(self.lines[line0], str):
            stop = te.col if (te.k == "op" and te.v in (";", ",")) else (te.col if te.k == "kw" and end >= self.i and te.line == line0 and te.v in _BLOCK_END and end != self.i and False else None)
            text = self.lines[line0][first.col:stop].strip() if te.k != "kw" else self.lines[line0][first.col:].strip()
        else:
            text = self.src(line0, last_line)
        kws = [t.v for t in self.toks[self.i:end + 1] if t.k == "kw" and t.v not in ("end",)]
        self.i = end + 1 if te.k in ("nl",) or (te.k == "op" and te.v in (";", ",")) else end + (0 if te.k in ("eof", "dyn") else 1)
        if any(k in ("if", "for", "while", "switch", "try", "function", "parfor", "classdef", "global", "persistent") for k in kws):
            raise ParseError(f"cannot parse a statement that opens a block or declares globals: {text[:100]!r} ({why})")
        s = Unparsed(text, why)
        s.line = line0
        return s

    def compound(self, t):
        line0 = t.line
        kw = t.v
        if kw == "if":
            self.i += 1
            clauses, orelse = [], []
            cond = self._header_expr(line0)
            while True:
                body = self.block({"elseif", "else", "end"}, line0)
                clauses.append((cond, body))
                if self.is_kw("elseif"):
                    l1 = self.t.line
                    self.i += 1
                    cond = self._header_expr(l1)
                    continue
                if self.is_kw("else"):
                    self.i += 1
                    orelse = self.block({"end"}, line0)
                self.i += 1          # end
                break
            return If(clauses, orelse, self.src(line0))
        if kw in ("for", "parfor"):
            self.i += 1
            paren = self.is_op("(")
            start = self.i
            try:
                if paren:
                    self.i += 1
                if self.t.k != "id":
                    raise ParseError("bad for statement")
                var = self.t.v
                self.i += 1
                self.expect_op("=")
                self.in_mat.append(False)
                try:
                    e = self.expr()
                finally:
                    self.in_mat.pop()
                if paren:
                    self.expect_op(")")
            except ParseError as exc:
                self.i = start
                m = re.match(r"\s*\(?\s*([A-Za-z_]\w*)\s*=", self.src(line0)[3:])
                var = m.group(1) if m else None
                while self.t.k not in ("nl", "eof"):
                    self.i += 1
                e = BadExpr(self.src(line0), str(exc))
            body = self.block({"end"}, line0)
            self.i += 1
            return For(var, e, body, self.src(line0))
        if kw == "while":
            self.i += 1
            cond = self._header_expr(line0)
            body = self.block({"end"}, line0)
            self.i += 1
            return While(cond, body, self.src(line0))
        if kw == "switch":
            self.i += 1
            e = self._header_expr(line0)
            self._skip_seps()
            cases, default = [], None
            while True:
                if self.is_kw("case"):
                    l1 = self.t.line
                    self.i += 1
                    ce = self._header_expr(l1)
                    cases.append((ce, self.block({"case", "otherwise", "end"}, line0)))
                elif self.is_kw("otherwise"):
                    self.i += 1
                    default = self.block({"case", "otherwise", "end"}, line0)
                elif self.is_kw("end"):
                    self.i += 1
                    break
                else:
                    raise ParseError("bad switch statement")
            return Switch(e, cases, default, self.src(line0))
        if kw == "try":
            self.i += 1
            if self.is_op(","):
                self.i += 1
            body = self.block({"catch", "end"}, line0)
            ident, handler = None, []
            if self.is_kw("catch"):
                cl = self.t.line
                self.i += 1
                nx = self.peek()
                if self.t.k == "id" and self.t.line == cl and (nx.k == "nl" or (nx.k == "op" and nx.v in (";", ","))):
                    ident = self.t.v
                    self.i += 1
                handler = self.block({"end"}, line0)
            self.i += 1
            return Try(body, ident, handler, self.src(line0))
        if kw in ("break", "continue", "return"):
            self.i += 1
            self._end_stmt()
            return {"break": Break, "continue": Continue, "return": Return}[kw](self.src(line0))
        if kw in ("global", "persistent"):
            self.i += 1
            names = []
            while self.t.k == "id":
                names.append(self.t.v)
                self.i += 1
            self._end_stmt()
            if kw == "persistent":
                return Unparsed(self.src(line0), "persistent variables are not supported")
            return Global(names, self.src(line0))
        if kw == "function":
            raise ParseError("function definition inside a block")
        if kw == "classdef":
            raise ParseError("classdef is not supported")
        return None

    def simple(self):
        t = self.t
        if t.k == "id" and t.v in COMMAND_WORDS:
            nx = self.peek()
            if nx.line == t.line and nx.ws and (nx.k in ("id", "num", "str", "kw") or (nx.k == "op" and nx.v == "-" and not self.peek(2).ws)):
                # command syntax in the middle of a line: "x = 1; hold on; y = 2"
                j, words = self.i + 1, []
                while self.toks[j].k not in ("nl", "eof", "dyn") and not (self.toks[j].k == "op" and self.toks[j].v in (";", ",")):
                    tj = self.toks[j]
                    if tj.k not in ("id", "num", "str", "kw") and not (tj.k == "op" and tj.v in ("-", ".", "*")):
                        words = None
                        break
                    piece = ("%g" % tj.v) if tj.k == "num" else str(tj.v)
                    if words and not tj.ws:
                        words[-1] += piece
                    else:
                        words.append(piece)
                    j += 1
                if words:
                    self.i = j
                    return Command(t.v, " ".join(words), None)
        if t.k == "op" and t.v == "[":
            # multiple assignment?  find the matching bracket
            depth, j = 0, self.i
            while True:
                tj = self.toks[j]
                if tj.k in ("eof", "nl", "dyn"):
                    j = None
                    break
                if tj.k == "op" and tj.v in ("[", "(", "{"):
                    depth += 1
                elif tj.k == "op" and tj.v in ("]", ")", "}"):
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if j is not None and self.toks[j + 1].k == "op" and self.toks[j + 1].v == "=":
                self.i += 1
                targets = []
                self.in_mat.append(True)
                try:
                    while not self.is_op("]"):
                        if self.is_op(","):
                            self.i += 1
                            continue
                        if self.is_op("~", "!"):
                            self.i += 1
                            targets.append(None)
                            continue
                        e = self.postfix()
                        self._check_lvalue(e)
                        targets.append(e)
                finally:
                    self.in_mat.pop()
                self.i += 2
                return Assign(targets, self.expr(), None, True)
        e = self.expr()
        if self.is_op("="):
            self._check_lvalue(e)
            self.i += 1
            return Assign([e], self.expr(), None, False)
        return ExprStmt(e, None)

    def _check_lvalue(self, e):
        while True:
            if isinstance(e, Id):
                return
            if isinstance(e, (Index, Field)):
                e = e.base
                continue
            raise ParseError("invalid target of an assignment")

    def funcdef(self, nested=False):
        line0 = self.t.line
        self.i += 1
        outs, ins = [], []
        # [o1, o2] = name(...) | o = name(...) | name(...)
        if self.is_op("["):
            self.i += 1
            while not self.is_op("]"):
                if self.t.k == "id":
                    outs.append(self.t.v)
                elif not self.is_op(","):
                    raise ParseError("bad function declaration")
                self.i += 1
            self.i += 1
            self.expect_op("=")
        elif self.t.k == "id" and self.peek().k == "op" and self.peek().v == "=":
            outs.append(self.t.v)
            self.i += 2
        if self.t.k != "id":
            raise ParseError("bad function declaration")
        name = self.t.v
        self.i += 1
        if self.is_op("("):
            self.i += 1
            while not self.is_op(")"):
                if self.t.k == "id":
                    ins.append(self.t.v)
                elif self.is_op("~"):
                    ins.append("~")
                elif not self.is_op(","):
                    raise ParseError("bad function declaration")
                self.i += 1
            self.i += 1
        body, children = [], []
        while True:
            t = self.t
            if t.k == "kw" and t.v == "function" and self.end_functions:
                children.append(self.funcdef(nested=True))           # its own ``end`` closes it
                continue
            if t.k == "eof" or (t.k == "kw" and t.v == "function"):
                if nested:
                    raise ParseError(f"nested function '{name}' without 'end'")
                break
            if t.k == "kw" and t.v == "end":
                if not self.end_functions:
                    raise ParseError("unexpected 'end'")
                self.i += 1
                break
            if t.k == "kw" and t.v in _BLOCK_END:
                raise ParseError(f"unexpected '{t.v}'")
            s = self.statement()
            if s is not None:
                body.append(s)
        cls = NestedFunc if nested else HostFunc if children else FuncDef
        f = cls(name, ins, outs, body, self.src(line0))
        for g in children:
            g.parent = f
            g.shared = frozenset(_own_names(f) - set(g.ins) - set(g.outs))
            self.nested.append(g)
        return f


def parse(text_or_lines):
    """Parse MATLAB source; returns ``(statements, functions)``."""
    lines = text_or_lines.split("\n") if isinstance(text_or_lines, str) else list(text_or_lines)
    return Parser(lines).program()


# ====================================================================== built-in functions
BUILTINS = {}
LAZY = {}          # built-ins that receive their arguments unevaluated


def bi(*names):
    def deco(f):
        for n in names:
            BUILTINS[n] = f
        return f
    return deco


def lazy(*names):
    def deco(f):
        for n in names:
            LAZY[n] = f
        return f
    return deco


def _nargs(a, lo, hi=None, name="function"):
    hi = lo if hi is None else hi
    if not lo <= len(a) <= hi:
        raise Unsupported(f"{name} with {len(a)} argument(s)", "function")


_COMPLEX_DOMAIN = {"sqrt", "log", "log2", "log10", "log1p", "acos", "asin", "acosh", "atanh", "gammaln"}


def _elem(fn, name):
    domain = name in _COMPLEX_DOMAIN

    def f(I, a, nout):
        _nargs(a, 1, 1, name)
        x = a[0]
        if type(x) is np.float64:
            r = fn(x)
            if domain and r != r and x == x:
                _cplx()
            return r
        x = farrn(x)
        r = fn(x)
        if domain and np.any(np.isnan(r) & ~np.isnan(x)):
            _cplx()
        return ret(r)
    BUILTINS[name] = f
    return f


def _libm(npf, mf):
    """The elementary function of the C library, as Octave calls it (numpy's own vector versions of exp, log, tanh, ...
    differ from it in the last bit for a few percent of the arguments).  Arguments for which ``math`` raises
    (domain errors, overflow) and non-real arguments go to numpy, which gives the IEEE results."""
    def f(x):
        if type(x) is np.float64:
            try:
                return np.float64(mf(x))
            except (ValueError, OverflowError):
                return npf(x)
        x = np.asarray(x)
        if x.dtype != np.float64 or x.size == 0:
            return npf(x)
        from . import _ckernel
        r = _ckernel.libm_array(name, x)
        if r is not None:                 # the compiled loop of the same C function; numpy (and its warnings) for the elements math raises on
            out, nbad = r
            if nbad:
                o, xs = out.reshape(-1), x.reshape(-1)
                for i in np.flatnonzero((np.isnan(o) & ~np.isnan(xs)) | (np.isinf(o) & np.isfinite(xs))).tolist():
                    o[i] = npf(np.float64(xs[i]))
            return out
        out = np.empty(x.shape)
        flat, o = x.reshape(-1), out.reshape(-1)
        for i, v in enumerate(flat.tolist()):
            try:
                o[i] = mf(v)
            except (ValueError, OverflowError):
                o[i] = npf(np.float64(v))
        return out
    name = getattr(mf, "__name__", "")
    return f


def _mround(x):
    t = np.trunc(x)                       # half away from zero, without the round-off of floor(|x| + 0.5)
    return t + np.sign(x) * (np.abs(x - t) >= 0.5)


def _oct_gamma1(v):
    """octave::math::gamma: Inf at 0 (with the sign of the zero), at negative integers and at +-Inf, NaN at NaN, else the C
    library's tgamma."""
    if v == 0:
        return -math.inf if math.copysign(1.0, v) < 0 else math.inf
    if (v < 0 and v == math.floor(v)) or math.isinf(v):
        return math.inf
    if v != v:
        return math.nan
    from .reflapack import tgamma
    return tgamma(v)


def _oct_gammaln1(v):
    """octave::math::lgamma (the C library's lgamma); a negative argument where gamma is negative has a complex logarithm in
    Octave (NaN here, which the caller reports as complex)."""
    from .reflapack import lgamma
    if v < 0 and v != math.floor(v) and int(math.floor(v)) % 2 != 0:
        return math.nan
    return lgamma(v)


def _elemwise(f1):
    def f(x):
        if np.ndim(x) == 0:
            return _F(f1(float(x)))
        x = np.asarray(x, float)
        return np.fromiter(map(f1, x.ravel().tolist()), float, x.size).reshape(x.shape)
    return f


_gamma = _elemwise(_oct_gamma1)


for _n, _f in {"exp": _libm(np.exp, math.exp), "log": _libm(np.log, math.log), "log2": _libm(np.log2, math.log2),
               "log10": _libm(np.log10, math.log10), "sqrt": np.sqrt, "abs": np.abs,
               "sign": np.sign, "floor": np.floor, "ceil": np.ceil, "fix": np.trunc, "round": _mround,
               "sin": _libm(np.sin, math.sin), "cos": _libm(np.cos, math.cos), "tan": _libm(np.tan, math.tan),
               "asin": _libm(np.arcsin, math.asin), "acos": _libm(np.arccos, math.acos),
               "atan": _libm(np.arctan, math.atan), "sinh": _libm(np.sinh, math.sinh), "cosh": _libm(np.cosh, math.cosh),
               "tanh": _libm(np.tanh, math.tanh), "asinh": _libm(np.arcsinh, math.asinh),
               "acosh": _libm(np.arccosh, math.acosh), "atanh": _libm(np.arctanh, math.atanh), "gamma": _gamma, "gammaln": _elemwise(_oct_gammaln1),
               "erf": _libm(special.erf, math.erf), "erfc": _libm(special.erfc, math.erfc),
               "isnan": np.isnan, "isinf": np.isinf, "isfinite": np.isfinite, "log1p": _libm(np.log1p, math.log1p), "expm1": _libm(np.expm1, math.expm1),
               "real": lambda x: x, "conj": lambda x: x, "double": lambda x: x, "uplus": lambda x: x,
               "factorial": lambda x: np.round(special.gamma(x + 1)),
               "norminv_std": special.ndtri}.items():
    _elem(_f, _n)
del BUILTINS["norminv_std"]

for _n, _f in {"plus": plus, "minus": minus, "times": times, "rdivide": rdivide, "ldivide": ldivide,
               "power": power, "mtimes": mtimes, "mrdivide": mrdivide, "mldivide": mldivide, "mpower": mpower,
               "lt": lt, "gt": gt, "le": le, "ge": ge, "eq": eq, "ne": ne, "and": el_and, "or": el_or,
               "atan2": lambda a, b: _ew(np.arctan2, a, b), "hypot": lambda a, b: _ew(np.hypot, a, b)}.items():
    BUILTINS[_n] = (lambda fn, nm: lambda I, a, nout: (_nargs(a, 2, 2, nm), fn(a[0], a[1]))[1])(_f, _n)

def _dynare_param_names(I):
    """``M_.param_names`` of the global M_ (get_error_message.m, code 8), None if it cannot be read."""
    try:
        M = I.globals.get("M_")
        names = I.getfield(M, "param_names")
        items = names.items if isinstance(names, Cell) else list(names)
        return [str(x) for x in items]
    except Exception:                                  # noqa: BLE001 - the numbers are shown instead
        return None


def _get_error_message(I, a, nout):
    """Dynare's ``get_error_message (info, options_)`` (pydyn.dynare_errors)."""
    from .dynare_errors import get_error_message
    _nargs(a, 1, 2, "get_error_message")
    return get_error_message(farrn(a[0]), a[1] if len(a) > 1 else None, _dynare_param_names(I))


def _print_info(I, a, nout):
    """Dynare's ``print_info (info, noprint, options_)``: ``error (get_error_message (info, options_))`` unless noprint."""
    from .dynare_errors import get_error_message, _truthy
    _nargs(a, 2, 3, "print_info")
    if not _truthy(farrn(a[1])):
        raise MatlabError(get_error_message(farrn(a[0]), a[2] if len(a) > 2 else None, _dynare_param_names(I)))
    return []


BUILTINS["get_error_message"] = _get_error_message
BUILTINS["print_info"] = _print_info
BUILTINS["double"] = lambda I, a, nout: (np.array([[float(ord(c)) for c in a[0]]]) if len(a[0]) != 1 else _F(ord(a[0]))) \
    if isinstance(a[0], str) and a[0] else (np.zeros((0, 0)) if isinstance(a[0], str) else ret(farrn(a[0])))
BUILTINS["class"] = lambda I, a, nout: _class(a[0])
BUILTINS["uminus"] = lambda I, a, nout: uminus(a[0])
BUILTINS["not"] = lambda I, a, nout: lnot(a[0])
BUILTINS["transpose"] = BUILTINS["ctranspose"] = lambda I, a, nout: transpose(a[0])
BUILTINS["colon"] = lambda I, a, nout: colon(*a)
BUILTINS["horzcat"] = lambda I, a, nout: hcat(a)
BUILTINS["vertcat"] = lambda I, a, nout: vcat(a)
BUILTINS["pi"] = lambda I, a, nout: _const(np.pi, a)
def _eps(I, a, nout):
    if len(a) != 1 or not is_num(a[0]):
        return _const(np.finfo(float).eps, a)                  # eps, eps(m, n)
    with np.errstate(invalid="ignore"):
        return ret(np.spacing(np.abs(farrn(a[0]))))            # eps(x): the spacing at every element


BUILTINS["eps"] = _eps
BUILTINS["Inf"] = BUILTINS["inf"] = lambda I, a, nout: _const(np.inf, a)
BUILTINS["NaN"] = BUILTINS["nan"] = lambda I, a, nout: _const(np.nan, a)
BUILTINS["true"] = lambda I, a, nout: ret(_const(1.0, a) != 0) if a else np.bool_(True)
BUILTINS["false"] = lambda I, a, nout: ret(_const(0.0, a) != 0) if a else np.bool_(False)
BUILTINS["zeros"] = lambda I, a, nout: _const(0.0, a)
BUILTINS["ones"] = lambda I, a, nout: _const(1.0, a)
BUILTINS["realmax"] = lambda I, a, nout: _F(np.finfo(float).max)
BUILTINS["realmin"] = lambda I, a, nout: _F(np.finfo(float).tiny)


def _dims(a, name="size", nd=False):
    """Dimensions given as ``n``, ``m, n, ...`` or ``[m n ...]`` (negative ones are 0).  With ``nd``
    any number of dimensions (MATLAB's: trailing singletons removed), else two."""
    a = [x for x in a if not isinstance(x, str) or _unsup(f"{name}: class or 'like' arguments")]
    if not a:
        return (1, 1)
    if len(a) == 1:
        d = arr(a[0])
        if d.size == 0:                                      # zeros([]) is 0x0
            return (0, 0)
        if d.size == 1:
            n = max(0, as_index_int(d.flat[0], "dimension"))
            return (n, n)
        d = [max(0, as_index_int(x, "dimension")) for x in d.ravel()]
    else:
        d = [max(0, as_index_int(x, "dimension")) for x in a]
    if nd and len(d) >= 2:
        d = canon_shape(d)
        if int(np.prod(d, dtype=np.int64)) > MAX_ELEMENTS or max(d) > MAX_ELEMENTS:
            raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
        return d
    if len(d) > 2 and any(x != 1 for x in d[2:]):
        raise Unsupported(ND_REFUSAL, "ndarray")
    if d[0] * d[1] > MAX_ELEMENTS:
        raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
    return (d[0], d[1])


def _const(value, a):
    if not a:
        return _F(value)
    return ret(np.full(_dims(a, nd=True), value))


@bi("eye")
def _eye(I, a, nout):
    r, c = _dims(a)
    return ret(np.eye(r, c))


@bi("normrnd", "unifrnd", "mvnrnd", "gamrnd", "betarnd", "randg", "exprnd", "poissrnd", "binornd", "chi2rnd",
    "trnd", "lognrnd", "wblrnd", "random", "RandStream", "rande", "randp")
def _random(I, a, nout):
    raise Unsupported("random numbers other than rand, randn, randi and randperm are not reproduced by pydyn", "random")


# ---------------------------------------------------------------------- random numbers (Octave's generators)
# rand, randn, randi and randperm give Octave 8.4's numbers bit for bit (pydyn.octave_rng: Mersenne Twister,
# 53-bit uniforms, ziggurat normals; randi is Octave's randi.m, randperm its Knuth shuffle).  The uniform and
# the normal generator are two states, as in Octave.  The stream is the interpreter's (Interpreter.get_rng):
# in pydyn.dynare() it is the stream of the simulations, so draws in MATLAB code and Dynare's commands consume
# one stream in the order of the .mod file, as Dynare does under Octave.  The initial state is Dynare's
# (set_dynare_seed('default'): rand('state', 0); randn('state', 0)).  MATLAB's generators give other numbers.
def _mt_stream(seed):
    """An Octave generator state after ``rand('state', seed)`` (oct-rand.cc: set_internal_state)."""
    from .octave_rng import MTStream, init_by_array

    def _double2uint32(v):          # Octave 8: uint32NDArray (s): round half away from zero, saturate, NaN -> 0
        if v != v:
            return 0
        return int(min(max(math.floor(abs(v) + 0.5) * (1 if v >= 0 else -1), 0), 4294967295))
    if isinstance(seed, str):
        if seed.lower() == "reset":
            raise Unsupported("rand('state', 'reset'): Octave then seeds from the clock and system entropy", "random")
        raise MatlabError("rand: unrecognized string argument")
    if not is_num(seed):
        arrn(seed)
        raise MatlabError("rand: STATE must be a numeric vector")
    x = [0.0 if np.isinf(v) else float(v) for v in farrn(seed).ravel(order="F")]
    if not x:
        raise Unsupported("rand('state', []): an empty state (undefined in Octave)", "random")
    st = MTStream(0)
    if len(x) == 625 and 0 < x[624] <= 624:
        st._set([_double2uint32(v) for v in x[:624]], 625 - int(_double2uint32(x[624])))
    else:
        st._set(init_by_array([_double2uint32(v) for v in x]), 624)
    return st


def _rand_dims(name, a):
    """Dimensions of rand(...)/randn(...): a trailing class name 'double' is accepted."""
    if a and isinstance(a[-1], str):
        if a[-1].lower() != "double":
            raise Unsupported(f"{name}: class argument {a[-1]!r}", "random")
        a = a[:-1]
    for x in a:
        if not is_num(x):
            arrn(x)
            raise MatlabError(f"{name}: dimensions must be numeric")
    return _dims(a, name, nd=True)


def _draw(R, attr, n, name="rand"):
    """n uniforms (attr 'u') or normals ('n') from the generators Octave currently uses: the old RANLIB ones
    after rand('seed', s) (single precision; refused when this distribution's generator was never seeded,
    which Octave leaves to the clock), else the Mersenne Twister."""
    if R.old:
        R.rl.setcgn(1 if attr == "u" else 2)
        if not R.rl.seeded():
            raise Unsupported(f"{name} with Octave's old generators before this distribution's generator was "
                              "seeded (Octave seeds it from the clock)", "random")
        return R.rl.uniforms(n) if attr == "u" else R.rl.normals(n)
    st = getattr(R, attr)
    return st.uniforms(n) if attr == "u" else st.normals(n)


def _randfun(name, attr):
    def f(I, a, nout):
        R = I.get_rng()
        if a and isinstance(a[0], str) and a[0].lower() not in ("double", "single"):
            key = a[0].lower()
            if key in ("state", "twister"):
                if len(a) == 1:
                    return getattr(R, attr).get_state().reshape(-1, 1)
                if len(a) > 2:
                    raise MatlabError(f"{name}: wrong number of arguments")
                setattr(R, attr, _mt_stream(a[1]))
                R.old = False                      # oct-rand.cc do_state: back to the Mersenne Twister
                return []
            if key == "seed":
                # rand::seed: the old RANLIB generators (oct-rand.cc do_seed); setting the seed switches ALL
                # distributions to them until a 'state' call, querying it does not.  The generator of this
                # distribution is the current one (setcgn) and holds the seed.
                R.rl.setcgn(1 if attr == "u" else 2)
                if len(a) == 1:
                    if not R.rl.seeded():
                        raise Unsupported(f"{name}('seed') before the old generator was seeded: Octave seeds it from "
                                          "the clock", "random")
                    return ret(np.array([[R.rl.getsd_double()]]))
                if len(a) > 2:
                    raise MatlabError(f"{name}: wrong number of arguments")
                x = a[1]
                if isinstance(x, str) and x == "reset":
                    raise Unsupported(f"{name}('seed', 'reset'): Octave seeds the old generators from the clock",
                                      "random")
                if not (is_num(x) and _class(x) == "double" and arrn(x).size == 1 and np.isreal(arrn(x)).all()):
                    raise MatlabError(f"{name}: seed must be a real scalar")
                R.old = True
                R.rl.seed_from_double(float(arrn(x).ravel()[0]))
                return []
            raise MatlabError(f"{name}: unrecognized string argument")
        dims = _rand_dims(name, a)
        n = int(np.prod(dims, dtype=np.int64))
        if n == 0:
            return np.zeros(dims)
        v = _draw(R, attr, n, name)
        return ret(v.reshape(dims, order="F"))
    BUILTINS[name] = f


_randfun("rand", "u")
_randfun("randn", "n")


@bi("randi")
def _randi(I, a, nout):
    """Octave 8.4's randi.m (rejection sampling on 53-bit integers drawn with rand)."""
    if not a:
        raise MatlabError("Invalid call to randi")
    b = a[0]
    if not (is_num(b) and _class(b) == "double"):
        if isinstance(b, Tainted):
            arrn(b)
        raise MatlabError("randi: IMIN and IMAX must be integer bounds")
    bnd = farrn(b).ravel(order="F")
    if bnd.size == 0 or np.any(bnd != np.trunc(bnd)):
        if bnd.size == 0:
            raise Unsupported("randi with empty bounds")
        raise MatlabError("randi: IMIN and IMAX must be integer bounds")
    if bnd.size == 1:
        imin, imax = 1.0, float(bnd[0])
        if imax < 1:
            raise MatlabError("randi: require IMAX >= 1")
    else:
        imin, imax = float(bnd[0]), float(bnd[1])
        if imax < imin:
            raise MatlabError("randi: require IMIN <= IMAX")
    fm = 2.0 ** 53
    if abs(imax) >= fm or abs(imin) >= fm:
        raise MatlabError("randi: IMIN and IMAX must be smaller than flintmax()")
    if imax - imin >= fm - 1:
        raise MatlabError("randi: integer range must be smaller than flintmax()-1")
    rest = list(a[1:])
    if rest and isinstance(rest[-1], str):
        if rest[-1] != "double":
            raise Unsupported(f"randi: class argument {rest[-1]!r}", "random")
        rest = rest[:-1]
    if not rest:
        dims = [1, 1]
    else:
        if not all(is_num(x) for x in rest):
            raise MatlabError("randi: dimensions must be numeric")
        dl = [float(v) for x in rest for v in farrn(x).ravel(order="F")]
        if len(rest) == 1 and len(dl) == 1:
            dl = dl * 2
        if len(dl) < 2 or any(v != math.floor(v) or v < 0 for v in dl):
            raise Unsupported("randi with dimensions that are negative, not integers or a single element", "random")
        dims = [int(v) for v in dl]
    N = float(np.prod(dims))
    if N > MAX_ELEMENTS:
        raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
    rng_ = (imax - imin) + 1
    K = math.floor((fm + 1) / rng_)
    p = (K * rng_) / (fm + 1)
    R_ = I.get_rng()
    while True:
        M = math.ceil(N / p + 10 * math.sqrt(N / p - N))
        r_prim = np.floor(_draw(R_, "u", M, "randi") * (fm + 1)) if M > 0 else np.zeros(0)
        r_prim = r_prim[r_prim < K * rng_]
        if r_prim.size >= N:
            break
    out = imin + np.floor(r_prim[:int(N)].reshape(canon_shape(dims), order="F") / K)
    return ret(out)


@bi("randperm")
def _randperm(I, a, nout):
    _nargs(a, 1, 2, "randperm")
    n = scalar(a[0], "randperm: N")
    m = scalar(a[1], "randperm: M") if len(a) == 2 else n
    if n != math.floor(n) or m != math.floor(m) or not (np.isfinite(n) and np.isfinite(m)):
        raise MatlabError("randperm: N and M must be integers")
    n, m = int(n), int(m)
    if m < 0 or n < 0:
        raise MatlabError("randperm: M and N must be non-negative")
    if m > n:
        raise MatlabError("randperm: M must be less than or equal to N")
    if n > MAX_ELEMENTS:
        raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
    if m == 0:
        return np.zeros((1, 0))
    if I.get_rng().old:
        raise Unsupported("randperm after rand('seed', ...) (Octave's old generators)", "random")
    p = I.get_rng().randperm(n, m)
    return ret((np.asarray(p, float) + 1.0).reshape(1, -1))


def dynare_seed(I, a):
    """``set_dynare_seed(...)`` as Dynare 7.2 runs it under Octave (set_dynare_seed_local_options.m, the
    branch of the old interface): 'default' -> seed 0; an integer -> that seed; 'reset' -> the last seed;
    'clock' -> a seed from the clock.  Both generators are seeded (rand('state', s); randn('state', s)).
    Returns the seed."""
    if not a:
        raise MatlabError("set_dynare_seed:: I need at least one input argument!")
    if len(a) > 1:
        # set_dynare_seed(algorithm, seed): MATLAB's RandStream interface (an error under Octave); pydyn follows
        # MATLAB's branch of isoctave but reproduces Octave's generators only
        raise Unsupported("set_dynare_seed with a RandStream algorithm (MATLAB's generators are not reproduced)", "random")
    x = a[0]
    seed = getattr(I, "dynare_seed_value", 0)
    if isinstance(x, str):
        k = x.lower()
        if k == "default":
            seed = 0
        elif k == "clock":
            # floor(now*24*60*60): seconds since year 0 (datenum), beyond 2^32 - 1, which Octave's rand('state', s)
            # saturates to 2^32 - 1, so the stream is in fact always the same under Octave
            import time
            seed = float(math.floor((time.time() / 86400.0 + 719529.0) * 86400.0))
        elif k != "reset":
            raise MatlabError("set_dynare_seed:: Something is wrong in the calling sequence!")
    else:
        v = scalar(x, "set_dynare_seed")
        if not (np.isfinite(v) and v == math.floor(v)):
            raise MatlabError("set_dynare_seed:: Something is wrong in the calling sequence!")
        seed = v
    I.dynare_seed_value = seed
    I.rng_unknown = None                 # both generators get a known state
    R = I.get_rng()
    R.u, R.n = _mt_stream(_F(seed)), _mt_stream(_F(seed))
    R.old = False
    return seed


@bi("set_dynare_seed")
def _set_dynare_seed(I, a, nout):
    if nout > 0:
        raise MatlabError("set_dynare_seed: function called with too many outputs")
    dynare_seed(I, a)
    return []


@bi("rng")
def _rng_fn(I, a, nout):
    """Octave 8.4's rng.m: rng(seed), rng('default'), rng(seed, 'twister'), s = rng, rng(s)."""
    if len(a) > 2:
        raise MatlabError("Invalid call to rng")

    def current():
        R = I.get_rng()
        return Struct(Type="twister", Seed="Not applicable",
                      State=Cell([R.u.get_state().reshape(-1, 1), R.n.get_state().reshape(-1, 1)], (1, 2)))
    if not a:
        return current()
    x = a[0]
    gen = None
    if len(a) == 2:
        if not isinstance(a[1], str):
            raise MatlabError("rng: GENERATOR must be a string")
        gen = a[1].lower()
        if gen in ("simdtwister", "combrecursive", "philox", "threefry", "multfibonacci", "v4"):
            raise MatlabError(f'rng: random number generator "{gen}" is not available in Octave')
        if gen not in ("twister", "v5uniform", "v5normal"):
            raise MatlabError(f'rng: unknown random number generator "{gen}"')
    if is_num(x) and _class(x) == "double" and arrn(x).size == 1 and scalar(x) >= 0:
        su = sn = x
    elif isinstance(x, str) and x.lower() == "shuffle":
        raise Unsupported("rng('shuffle'): Octave then seeds from the clock and system entropy", "random")
    elif isinstance(x, str) and x.lower() == "default" and len(a) == 1:
        gen, su, sn = "twister", _F(0), _F(0)
    elif isinstance(x, Struct) and len(a) == 1:
        if set(x) != {"Type", "Seed", "State"}:
            raise MatlabError('rng: input structure requires "Type", "Seed", "State" fields"')
        gen = x["Type"] if isinstance(x["Type"], str) else _unsup("rng: a structure whose Type is not a char array")
        st = x["State"]
        if isinstance(st, Cell):
            if len(st.items) != 2:
                raise MatlabError("rng: State must hold the states of rand and randn")
            su, sn = st.items
        else:
            su = sn = st
    else:
        raise MatlabError("Invalid call to rng")
    gen = gen or "twister"
    if gen != "twister":
        raise Unsupported(f"rng with generator {gen!r} (Octave's old generators are not reproduced)", "random")
    cur = current() if nout > 0 else None
    u, n = _mt_stream(su), _mt_stream(sn)
    I.rng_unknown = None                 # both generators get a known state
    R = I.get_rng()
    R.u, R.n = u, n
    R.old = False
    return cur if nout > 0 else []


@bi("imag")
def _imag(I, a, nout):
    return ret(np.zeros(arrn(a[0]).shape))


@bi("i", "j", "complex", "angle")
def _complex(I, a, nout):
    raise Unsupported("complex numbers")


def matlab_mod(x, y, rem=False):
    """mod(x, y) / rem(x, y) with MATLAB's and Octave's treatment of round-off: when y is not an
    integer and x/y is within eps of an integer the result is exactly 0 (mod(1, 0.1) is 0)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.any(np.isinf(y)):
        raise Unsupported("mod/rem with an infinite divisor (MATLAB and Octave disagree)")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        ys = np.where(y == 0, 1.0, y)
        q = x / ys
        n = np.trunc(q) if rem else np.floor(q)
        r = x - ys * n
        nq = np.round(q)
        near = (np.round(ys) != ys) & (np.abs((q - nq) / np.where(nq == 0, 1.0, nq)) < np.finfo(float).eps) & (nq != 0)
        r = np.where(near, 0.0, r)
        if rem:
            r = np.where(x != ys, np.copysign(np.abs(r), x), 0.0 * x)      # sign of x
            r = np.where(y == 0, np.nan + 0 * x, r)
        else:
            r = np.where(x != ys, np.where(r == 0, 0.0, np.copysign(np.abs(r), ys)), 0.0)   # sign of y
            r = np.where(y == 0, x + 0 * y, r)
        r = np.where(np.isnan(x) | np.isnan(y) | np.isinf(x), np.nan, r)
    return r


@bi("mod")
def _mod(I, a, nout):
    _nargs(a, 2, 2, "mod")
    x, y = _bcast(farrn(a[0]), farrn(a[1]))
    return ret(matlab_mod(x, y))


@bi("rem")
def _rem(I, a, nout):
    _nargs(a, 2, 2, "rem")
    x, y = _bcast(farrn(a[0]), farrn(a[1]))
    return ret(matlab_mod(x, y, rem=True))


BUILTINS["lgamma"] = BUILTINS["gammaln"]
BUILTINS["ln"] = BUILTINS["log"]                 # Dynare's alias, valid in Dynare statements
BUILTINS["cbrt"] = lambda I, a, nout: ret(np.cbrt(farr(a[0])))
def _common_size(who, names, *vals):
    """The arguments of a distribution function as arrays of one shape: each is a scalar or has the size of the others."""
    xs = [farrn(v) for v in vals]
    shapes = {x.shape for x in xs if x.size != 1}
    if len(shapes) > 1:
        raise MatlabError(f"{who}: {names} must be of common size or scalars.")
    shape = shapes.pop() if shapes else (1, 1)
    return [x if x.shape == shape else np.full(shape, x.flat[0]) for x in xs]


def _beta_fn(name, fn):
    def f(I, a, nout):
        _nargs(a, 2, 2, name)
        x, y = _common_size(name, "A and B", a[0], a[1])
        return ret(fn(x, y))
    return f


BUILTINS["beta"], BUILTINS["betaln"] = _beta_fn("beta", special.beta), _beta_fn("betaln", special.betaln)


@bi("run")
def _run(I, a, nout):
    """run('script.m'): a script next to the .mod file, executed in the caller's workspace."""
    name = _str(a[0], "run") if len(a) == 1 else ""
    name = name[:-2] if name.endswith(".m") else name
    u = I.unit(name) if re.fullmatch(r"[A-Za-z]\w*", name) and name in I.dir_files() else None
    if u is None or isinstance(u, ParseError) or not u.is_script:
        raise Unsupported(f"run: {a[0] if a else ''!r} is not a script next to the model file", "eval")
    I.run_script(u, I.scope_stack[-1])
    return []


@bi("nthroot")
def _nthroot(I, a, nout):
    _nargs(a, 2, 2, "nthroot")
    x, n = farr(a[0]), scalar(a[1])
    if n != int(n):
        raise MatlabError("nthroot: N must be an integer")
    if n % 2 == 0 and (x < 0).any():
        raise MatlabError("nthroot: negative X with even N")
    return ret(np.sign(x) * np.abs(x) ** (1.0 / n))


def _dim_arg(x, a, k):
    """Dimension to reduce along: argument k if given, else the first non-singleton one."""
    if len(a) > k:
        d = as_index_int(a[k], "dimension")
        if d < 1:
            raise MatlabError("dimension must be a positive integer")
        return d - 1 if d <= x.ndim else None        # None: a singleton dimension (nothing to reduce)
    if x.ndim == 2:
        return 1 if x.shape[0] == 1 else 0
    return next(i for i, n in enumerate(x.shape) if n != 1)


def _reducer(name, fn, empty):
    def f(I, a, nout):
        _nargs(a, 1, 2, name)
        x = farrn(a[0])
        if x.size == 0 and x.shape == (0, 0):
            return _F(empty)
        ax = _dim_arg(x, a, 1)
        if ax is None:
            return ret(x)
        with np.errstate(invalid="ignore"):
            return ret(fn(x, axis=ax, keepdims=True))
    BUILTINS[name] = f


_reducer("sum", np.sum, 0.0)
_reducer("prod", np.prod, 1.0)
_reducer("mean", np.mean, np.nan)
_reducer("median", np.median, np.nan)


# ---------------------------------------------------------------------- NaN-aware and descriptive statistics
# What these names are in a Dynare 7.2 run under Octave 8.4 (checked with which()): nanmean is dseries'
# utilities/missing/nanmean, demean/ndim/isint are Dynare's utilities/general, nansum/nanmax/nanmin are the statistics
# package 1.6.3, skewness/kurtosis are Octave's.
def _mean_seq(v):
    """Octave's mean of a vector: the sum added in order, over the count (NaN for an empty vector)."""
    return float(np.cumsum(v)[-1]) / v.size if v.size else np.nan


@bi("nanmean")
def _nanmean(I, a, nout):
    """matlab/dseries/src/utilities/missing/nanmean/nanmean.m.  As written, without ``dim`` it takes dim = 1 for every
    non-scalar, so a row vector comes back unchanged (``nanmean-row-vector``); any ``dim`` other than 1 means along the rows."""
    _nargs(a, 1, 2, "nanmean")
    if isinstance(a[0], str):
        raise Unsupported("nanmean of text")
    x = farrn(a[0])
    if len(a) < 2:
        dim1 = True if any(n > 1 for n in x.shape) else None
        if x.ndim == 2 and x.shape[0] == 1 and x.shape[1] > 1:            # a row vector: along it, unless Dynare's fault is asked for
            model = getattr(I.host, "model", None)
            if not dynare_bug("nanmean-row-vector", getattr(model, "_replicate_dynare_bugs", False), model):
                dim1 = False
    else:
        d = farrn(a[1])
        dim1 = None if d.size == 1 and np.isnan(d).all() else bool(d.size == 1 and d.flat[0] == 1)
    if x.ndim > 2:
        raise MatlabError("This function is not implemented for arrays with dimension greater than two!")
    if dim1 is None:
        return ret(x)
    lines = x.T if dim1 else x
    m = np.array([_mean_seq(v[~np.isnan(v)]) for v in lines], float)
    return ret(m.reshape((1, -1) if dim1 else (-1, 1)))


@bi("nansum")
def _nansum(I, a, nout):
    _nargs(a, 1, 2, "nansum")
    x = np.array(farrn(a[0]))
    x[np.isnan(x)] = 0
    return BUILTINS["sum"](I, [ret(x), *a[1:]], nout)


def _nanext(name, ext, fill):
    def f(I, a, nout):
        _nargs(a, 1, 3, name)
        x = farrn(a[0])
        empty = len(a) > 1 and 0 in shape_of(a[1])
        if len(a) == 1 or empty:
            nan = np.isnan(x)
            x = ret(np.where(nan, fill, x))
            args = [x] if len(a) < 3 else [x, np.zeros((0, 0)), a[2]]
            out = BUILTINS[ext](I, args, 2)
            v = np.array(farrn(out[0]))
            if v.size:
                if len(a) < 3:
                    allnan = BUILTINS["all"](I, [ret(nan)], 1)
                else:
                    allnan = BUILTINS["all"](I, [ret(nan), a[2]], 1)
                allnan = allnan[0] if type(allnan) is list else allnan
                v[np.broadcast_to(np.asarray(arrn(allnan), bool), v.shape)] = np.nan
            return [ret(v), out[1]][:max(nout, 1)]
        # with a second matrix the package's code asks max(X, Y) for two outputs, which Octave refuses
        raise MatlabError("element number 2 undefined in return list")
    BUILTINS[name] = f


_nanext("nanmax", "max", -np.inf)
_nanext("nanmin", "min", np.inf)


@bi("ndim")
def _ndim(I, a, nout):
    _nargs(a, 1, 1, "ndim")
    return _F(sum(n > 1 for n in shape_of(a[0])))


@bi("isint")
def _isint(I, a, nout):
    _nargs(a, 1, 1, "isint")
    if _class(a[0]) != "double":
        flag = np.bool_(False)
        return [flag, np.zeros((0, 0)), np.zeros((0, 0))][:max(nout, 1)]
    x = farrn(a[0])
    with np.errstate(invalid="ignore"):
        flag = np.abs(np.trunc(x) - x) < 1e-15
    out = [ret(flag)]
    if nout > 1:
        out += [BUILTINS["find"](I, [ret(f)], 1) for f in (flag, ~flag)]
        out = [o[0] if type(o) is list else o for o in out]
    return out


@bi("demean")
def _demean(I, a, nout):
    """matlab/utilities/general/demean.m: ``bsxfun(@minus, x, nanmean(x))``."""
    _nargs(a, 1, 1, "demean")
    if sum(n > 1 for n in shape_of(a[0])) > 2:
        raise MatlabError("This function is not implemented for arrays with dimension greater than two!")
    return minus(a[0], _nanmean(I, a, 1))


def _shape_stat(name, power, least):
    """Octave 8.4's skewness.m / kurtosis.m."""
    def f(I, a, nout):
        _nargs(a, 1, 3, name)
        if _class(a[0]) not in ("double", "logical"):
            raise MatlabError(f"{name}: X must be a numeric vector or matrix")
        x = farrn(a[0])
        flag = 1.0
        if len(a) > 1 and 0 not in shape_of(a[1]):
            flag = farrn(a[1])
            if flag.size != 1 or flag.flat[0] not in (0, 1):
                raise MatlabError(f"{name}: FLAG must be 0 or 1")
            flag = float(flag.flat[0])
        if len(a) > 2:
            dim = as_index_int(a[2], "dimension")
            if dim < 1:
                raise MatlabError(f"{name}: DIM must be an integer and a valid dimension")
        else:
            dim = next((i + 1 for i, n in enumerate(x.shape) if n > 1), 1)
        if x.size == 0 or dim > x.ndim:
            raise Unsupported(f"{name} of an empty array or along a singleton dimension beyond the array's")
        ax, n = dim - 1, x.shape[dim - 1]

        def total(v):
            return np.take(np.cumsum(v, axis=ax), [-1], axis=ax)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = x - total(x) / n                        # center
            d = c - total(c) / n                        # std/var center their argument again
            spread = total(d * d) / n
            if name == "skewness":
                spread = np.sqrt(spread)
            y = total(_pow(c, float(power))) / (n * _pow(spread, float(power if name == "skewness" else 2)))
            y = np.where(spread != 0, y, np.nan)
            if flag == 0:
                if n <= least:
                    y = np.full_like(y, np.nan)
                elif name == "skewness":
                    y = y * (math.sqrt(n * (n - 1)) / (n - 2))
                else:
                    y = 3 + (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * y - 3 * (n - 1))
        return ret(y)
    BUILTINS[name] = f


_shape_stat("skewness", 3, 2)
_shape_stat("kurtosis", 4, 3)


@bi("std", "var")
def _std(I, a, nout, _which=None):
    x = farrn(a[0])
    w = 0
    if len(a) > 1 and not (isinstance(a[1], np.ndarray) and a[1].size == 0):
        w = scalar(a[1])
        if w not in (0, 1):
            raise Unsupported("weighted variance")
    ax = _dim_arg(x, a, 2)
    if x.size == 0:
        if x.ndim > 2:
            raise Unsupported("std/var of an empty N-d array")
        return _F(np.nan)
    if ax is None:
        return ret(np.zeros(x.shape))
    n = x.shape[ax]
    ddof = 0 if (w == 1 or n == 1) else 1
    with np.errstate(invalid="ignore"):
        return ret(np.var(x, axis=ax, ddof=ddof, keepdims=True))


BUILTINS["std"] = lambda I, a, nout: ret(np.sqrt(farrn(_std(I, a, nout))))


@bi("cumsum", "cumprod")
def _cum(I, a, nout, _fn=np.cumsum):
    _nargs(a, 1, 2, "cumsum")
    if len(a) == 2 and isinstance(a[1], str):
        raise Unsupported("cumsum/cumprod with an option")
    x = farrn(a[0])
    ax = _dim_arg(x, a, 1)
    if ax is None or x.size == 0:
        return ret(x)
    return ret(_fn(x, axis=ax))


BUILTINS["cumprod"] = lambda I, a, nout: _cum(I, a, nout, np.cumprod)


def _minmax(name, red, argred, ew):
    def f(I, a, nout):
        _nargs(a, 1, 3, name)
        if len(a) >= 2 and not (isinstance(a[1], np.ndarray) and a[1].size == 0):
            if len(a) == 3:
                raise MatlabError(f"{name}: with a dimension argument the second argument must be []")
            if nout > 1:
                raise MatlabError(f"{name}: two outputs are not available with two inputs")
            return _ew(ew, a[0], a[1])
        x = farrn(a[0])
        if x.size == 0:
            if x.ndim > 2:
                raise Unsupported(f"{name} of an empty N-d array")
            ax = _dim_arg(x, a, 2)                                # the reduced dimension keeps length 0, or becomes 1
            shape = x.shape if ax is None else tuple(min(n, 1) if k == ax else n for k, n in enumerate(x.shape))
            return [ret(np.zeros(shape)), ret(np.zeros(shape))][:max(nout, 1)]
        ax = _dim_arg(x, a, 2)
        if ax is None:
            return [ret(x), ret(np.ones(x.shape))][:max(nout, 1)]
        allnan = np.all(np.isnan(x), axis=ax, keepdims=True)
        y = np.where(np.isnan(x), -np.inf if name == "max" else np.inf, x)
        val = np.where(allnan, np.nan, red(y, axis=ax, keepdims=True))
        if nout <= 1:
            return ret(val)
        idx = np.where(allnan, 0, argred(y, axis=ax, keepdims=True)) + 1.0
        return [ret(val), ret(idx)]
    BUILTINS[name] = f


_minmax("max", np.max, np.argmax, np.fmax)
_minmax("min", np.min, np.argmin, np.fmin)


def _anyall(name, fn):
    def f(I, a, nout):
        _nargs(a, 1, 2, name)
        x = arrn(a[0])
        ax = _dim_arg(x, a, 1)
        if x.dtype != bool:                 # NaN is ignored: neither true for any nor false for all
            nan = np.isnan(x)
            if name == "all" and nan.any() and ((ax == 1 and x.shape[0] > 1) or (ax != 0 and x.ndim > 2)
                                                 or ax is None):
                # Octave 8 counts NaN as false along rows of a matrix and along dimensions above
                # the first of an N-d array (and as true elsewhere)
                raise Unsupported("all(X, DIM) of an array containing NaN (MATLAB and Octave differ)")
            x = (x != 0) & ~nan if name == "any" else (x != 0)
        if x.size == 0 and x.shape == (0, 0):
            return np.bool_(name == "all")
        return ret(x) if ax is None else ret(fn(x, axis=ax, keepdims=True))
    BUILTINS[name] = f


_anyall("any", np.any)
_anyall("all", np.all)


@bi("find")
def _find(I, a, nout):
    _nargs(a, 1, 3, "find")
    if nout > 1:                                     # [i, j] and [i, j, v]: column-major subscripts, shapes as Octave's find.m
        if len(a) > 1 or nout > 3:
            raise Unsupported("find with several outputs and a limit, or more than three outputs")
        x = arrn(a[0])
        if x.ndim > 2:
            raise Unsupported("find with several outputs of an array with more than two dimensions")
        x = np.atleast_2d(x)
        nz = (x != 0) | (np.isnan(x) if x.dtype.kind == "f" else False)
        j, i = np.nonzero(nz.T)
        row_ = x.shape[0] == 1 and x.shape[1] != 1

        def out(v):
            return v.reshape(1, -1) if row_ else v.reshape(-1, 1)
        res = [ret(out((i + 1).astype(float))), ret(out((j + 1).astype(float)))]
        if nout == 3:
            res.append(ret(out(x[i, j])))
        return res
    x = arrn(a[0])
    if x.dtype != bool and np.isnan(x).any():
        x = np.where(np.isnan(x), 1.0, x)               # NaN is non-zero
    k = np.flatnonzero(x.ravel(order="F") != 0) + 1.0
    if len(a) >= 2:
        n = as_index_int(a[1], "find: N")
        if n < 0:
            raise MatlabError("find: N must be a non-negative integer")
        last = False
        if len(a) == 3:
            d = _str(a[2], "find").lower()
            if d not in ("first", "last"):
                raise MatlabError('find: DIRECTION must be "first" or "last"')
            last = d == "last"
        k = k[max(k.size - n, 0):] if last else k[:n]
    row = x.ndim == 2 and x.shape[0] == 1 and x.shape[1] != 1
    if k.size:
        return ret(k.reshape(1, -1) if row else k.reshape(-1, 1))
    if x.shape == (0, 0) or x.shape == (1, 1):
        return np.zeros((0, 0))
    return np.zeros((1, 0)) if row else np.zeros((0, 1))


@bi("sort")
def _sort(I, a, nout):
    _nargs(a, 1, 2, "sort")
    if isinstance(a[0], Cell):
        return _sort_cellstr(a, nout)
    x = farr(a[0])
    desc = len(a) == 2 and isinstance(a[1], str) and a[1].lower() == "descend"
    if len(a) == 2 and not isinstance(a[1], str):
        raise Unsupported("sort along a given dimension")
    if min(x.shape) != 1 and x.size:
        raise Unsupported("sort of a matrix")
    f = x.ravel()
    key = np.where(np.isnan(f), np.inf, f)
    order = np.argsort(-key if desc else key, kind="stable")
    if desc and np.isnan(f).any():
        order = np.concatenate([order[np.isnan(f[order])], order[~np.isnan(f[order])]])
    out = f[order].reshape(x.shape)
    return [ret(out), ret((order + 1.0).reshape(x.shape))][:max(nout, 1)] if nout > 1 else ret(out)


def _sort_cellstr(a, nout):
    c = a[0]
    mode = a[1].lower() if len(a) == 2 and isinstance(a[1], str) else "ascend" if len(a) == 1 else None
    if mode not in ("ascend", "descend") or not all(isinstance(x, str) for x in c.items) or (c.items and 1 not in c.shape):
        raise Unsupported("sort of this cell array (a cellstr vector, 'ascend' or 'descend')")
    order = sorted(range(len(c.items)), key=c.items.__getitem__, reverse=mode == "descend")       # stable, as Octave
    out = Cell([c.items[k] for k in order], c.shape)
    return [out, ret(np.array(order, float).reshape(c.shape, order="F") + 1)] if nout > 1 else out


@bi("circshift")
def _circshift(I, a, nout):
    """circshift(x, n) along the first non-singleton dimension, circshift(x, n, dim)."""
    _nargs(a, 2, 3, "circshift")
    x = arrn(a[0])
    n = scalar(a[1], "circshift: a shift vector")
    if n != np.trunc(n):
        raise Unsupported("circshift by a non-integer")
    if x.size == 0:
        return a[0]
    d = _dim_arg(x, a, 2)
    return a[0] if d is None else ret(np.roll(x, int(n), axis=d))


@bi("accumarray")
def _accumarray(I, a, nout):
    """accumarray(subs, vals[, sz[, fun[, fillval]]]) with one or two subscripts and fun [] or @sum (others are refused)."""
    _nargs(a, 2, 5, "accumarray")
    subs = farr(a[0])
    if subs.shape[1] > 2 and 1 not in subs.shape:
        raise Unsupported("accumarray with more than two subscripts")
    if 1 in subs.shape:
        subs = subs.reshape(-1, 1)
    if subs.size == 0 or (subs != np.trunc(subs)).any() or (subs < 1).any():
        raise Unsupported("accumarray with these subscripts")
    idx = subs.astype(np.int64) - 1
    vals = farr(a[1]).ravel(order="F")
    if vals.size == 1:
        vals = np.full(len(idx), vals[0])
    if vals.size != len(idx):
        raise Unsupported("accumarray: subscripts and values of different lengths")
    fun = a[3] if len(a) > 3 else None
    if fun is not None and not (isinstance(fun, np.ndarray) and fun.size == 0) and not (isinstance(fun, Handle) and fun.name == "sum"
                                                                                       and fun.name not in I.dir_files()):
        raise Unsupported("accumarray with a function other than @sum")
    fill = scalar(a[4], "accumarray: a fill value") if len(a) > 4 and not (isinstance(a[4], np.ndarray) and a[4].size == 0) else 0.0
    shape = tuple(int(v) for v in idx.max(axis=0) + 1)
    if idx.shape[1] == 1:
        shape = (shape[0], 1)
    if len(a) > 2 and not (isinstance(a[2], np.ndarray) and a[2].size == 0):
        sz = farr(a[2]).ravel()
        if sz.size != 2 or (sz < shape).any() or (sz != np.trunc(sz)).any() or (idx.shape[1] == 1 and sz[1] != 1):
            raise Unsupported("accumarray with this size argument")
        shape = (int(sz[0]), int(sz[1]))
    if shape[0] * shape[1] > MAX_ELEMENTS:
        raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
    at = (idx[:, 0], idx[:, 1] if idx.shape[1] == 2 else np.zeros(len(idx), np.int64))
    out, used = np.zeros(shape), np.zeros(shape, bool)
    np.add.at(out, at, vals)
    used[at] = True
    out[~used] = fill
    return ret(out)


@bi("interp1")
def _interp1(I, a, nout):
    """interp1([x,] y, xi[, method][, 'extrap' | value]) for vectors x and y, method linear, nearest, previous or next.
    The result has the shape of xi."""
    _nargs(a, 2, 5, "interp1")
    if len(a) == 2 or isinstance(a[2], str):                       # interp1(y, xi, ...): x = 1:numel(y)
        a = [np.arange(1.0, farr(a[0]).size + 1).reshape(1, -1), *a]
    x, y, xi = farr(a[0]), farr(a[1]), farr(a[2])
    if 1 not in x.shape or 1 not in y.shape or x.size != y.size or x.size < 2:
        raise Unsupported("interp1 with other than two vectors of equal length")
    rest, method, outside = list(a[3:]), "linear", np.nan
    extrap = False
    if rest and isinstance(rest[0], str) and rest[0].lower() != "extrap":
        method = rest.pop(0).lower()
    if rest:
        v = rest.pop(0)
        if isinstance(v, str) and v.lower() == "extrap":
            extrap = True
        elif not isinstance(v, str):
            outside = scalar(v, "interp1: the value outside the range")
    if rest or method not in ("linear", "nearest", "previous", "next"):
        raise Unsupported(f"interp1 with method {method!r} or these arguments")
    x, y = x.ravel(), y.ravel()
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.isnan(x).any() or (np.diff(x) == 0).any():
        raise Unsupported("interp1 with repeated or NaN points")
    t = xi.ravel(order="F")
    if method == "linear":
        k = np.clip(np.searchsorted(x, t, side="right") - 1, 0, x.size - 2)
        slope = (y[k + 1] - y[k]) / (x[k + 1] - x[k])
        out = slope * (t - x[k]) + y[k]
    elif method == "nearest":
        k = np.clip(np.searchsorted(0.5 * (x[1:] + x[:-1]), t, side="right"), 0, x.size - 1)
        out = y[k]
    elif method == "previous":
        out = y[np.clip(np.searchsorted(x, t, side="right") - 1, 0, x.size - 1)]
    else:
        out = y[np.clip(np.searchsorted(x, t, side="left"), 0, x.size - 1)]
    out = np.where(np.isnan(t), np.nan, out)
    if not extrap:
        out = np.where((t < x[0]) | (t > x[-1]), outside, out)
    return ret(out.reshape(xi.shape, order="F"))


@bi("quantile")
def _quantile(I, a, nout):
    """Octave's quantile(x, p[, dim]) with its default method 5 (piecewise linear through (k-0.5)/n), NaN left out."""
    _nargs(a, 2, 3, "quantile")
    x, p = farr(a[0]), farr(a[1])
    if x.ndim > 2 or x.size == 0 or 1 not in p.shape or ((p < 0) | (p > 1)).any():
        raise Unsupported("quantile with these arguments")
    d = _dim_arg(x, a, 2)
    if d is None:
        raise Unsupported("quantile along a singleton dimension")
    p = p.ravel()
    cols = x if d == 0 else x.T
    out = np.empty((p.size, cols.shape[1]))
    for j in range(cols.shape[1]):
        v = np.sort(cols[:, j][~np.isnan(cols[:, j])])
        n = v.size
        if not n:
            out[:, j] = np.nan
            continue
        t = np.clip(n * p + 0.5, 1.0, float(n))
        k = np.minimum(np.floor(t).astype(np.int64), max(n - 1, 1))
        out[:, j] = v[k - 1] + (t - k) * (v[np.minimum(k, n - 1)] - v[k - 1])
    out = out if d == 0 else out.T
    if 1 in out.shape and out.size > 1 and p.size > 1:              # quantile.m: a vector result takes the orientation of p
        out = out.reshape((1, -1) if a[1].shape[0] == 1 else (-1, 1))
    return ret(out)


@bi("roots")
def _roots(I, a, nout):
    _nargs(a, 1, 1, "roots")
    v = farr(a[0])
    if v.size and 1 not in v.shape:
        raise MatlabError("roots: input must be a vector")
    v = v.ravel()
    if not np.isfinite(v).all():
        raise MatlabError("roots: inputs must not contain Inf or NaN")
    nz = np.nonzero(v)[0]
    if not nz.size:
        return np.zeros((0, 0))
    r = np.roots(v)                  # the eigenvalues of the companion matrix, zero roots last, as Octave
    if np.iscomplexobj(r):
        if (r.imag != 0).any():
            _cplx()
        r = r.real
    return ret(np.asarray(r, float).reshape(-1, 1)) if r.size else np.zeros((0, 1))


@bi("polyval")
def _polyval(I, a, nout):
    _nargs(a, 2, 2, "polyval")
    p, x = farr(a[0]), farr(a[1])
    if p.size and 1 not in p.shape:
        raise Unsupported("polyval with a matrix of coefficients")
    y = np.zeros(x.shape)
    for c in p.ravel():
        y = y * x + c
    return ret(y)


@bi("polyfit")
def _polyfit(I, a, nout):
    _nargs(a, 3, 3, "polyfit")
    x, y = farr(a[0]), farr(a[1])
    n = as_index_int(a[2], "polyfit: the degree")
    if nout > 1 or n < 0 or x.shape != y.shape or x.size <= n:
        raise Unsupported("polyfit with these arguments or outputs")
    A = np.vander(x.ravel(order="F"), n + 1)
    q, r = np.linalg.qr(A)                                         # as polyfit.m: p = r \ (q' * y)
    if np.abs(np.diag(r)).min() <= 1e-12 * np.abs(np.diag(r)).max():
        raise Unsupported("polyfit of a rank-deficient problem")
    return ret(np.linalg.solve(r, q.T @ y.ravel(order="F")).reshape(1, -1))


@bi("kalman_transition_matrix")
def _kalman_transition_matrix(I, a, nout):
    """[A, B] = kalman_transition_matrix(dr, iv, ic) (matlab/stochastic_solver/kalman_transition_matrix.m)."""
    if len(a) != 3 or not isinstance(a[0], Struct) or "ghx" not in a[0] or "ghu" not in a[0]:
        raise Unsupported("kalman_transition_matrix with other than (dr, iv, ic)", "function")
    ghx, ghu = farr(a[0]["ghx"]), farr(a[0]["ghu"])
    iv, ic = (farr(x).ravel(order="F") for x in a[1:])
    n = iv.size
    if n == 0 or ic.size != ghx.shape[1] or any((k != np.trunc(k)).any() or (k < 1).any() for k in (iv, ic)) \
            or iv.max() > ghx.shape[0] or ic.max() > n:
        raise Unsupported("kalman_transition_matrix with these indices", "function")
    iv, ic = iv.astype(int) - 1, ic.astype(int) - 1
    A = np.zeros((n, n))
    A[:, ic] = ghx[iv]
    return [ret(A), ret(ghu[iv])][:max(nout, 1)]


@bi("unique")
def _unique(I, a, nout):
    if nout > 1 or len(a) != 1 or not is_num(a[0]):
        raise Unsupported("unique with several outputs or non-numeric input")
    x = arr(a[0])
    if x.size == 0:
        if x.shape == (0, 0):
            return np.zeros((0, 0), x.dtype)
        raise Unsupported("unique of an empty array that is not 0x0 (MATLAB and Octave differ on its shape)")
    if x.size == 1:
        return ret(x)
    f = np.sort(x.ravel(order="F"), kind="stable")       # NaN sorts last; every NaN is kept (NaN ~= NaN)
    keep = np.ones(f.size, bool)
    keep[1:] = f[1:] != f[:-1]
    u = f[keep]
    return ret(u.reshape(1, -1) if (x.shape[0] == 1) else u.reshape(-1, 1))


def _flip_cell(c, axis):
    at = np.flip(np.arange(len(c.items)).reshape(c.shape, order="F"), axis=axis)
    return Cell([c.items[k] for k in at.ravel(order="F")], c.shape)


@bi("iszero")
def _iszero(I, a, nout):
    """Dynare's matlab/utilities: ``all(~A(:))``."""
    _nargs(a, 1, 1, "iszero")
    return np.bool_(not np.any(arrn(a[0]) != 0))


@bi("sortrows")
def _sortrows(I, a, nout):
    """``[s, i] = sortrows(A[, c])``: rows of a numeric matrix sorted by the columns ``c`` (negative: descending), stable, NaN last
    (first in descending order)."""
    _nargs(a, 1, 2, "sortrows")
    if not is_num(a[0]) or np.iscomplexobj(farr(a[0])):
        raise Unsupported("sortrows of other than a real matrix")
    A = arrn(a[0])
    cols = np.arange(1, A.shape[1] + 1) if len(a) == 1 else arr(a[1]).ravel(order="F")
    if any(c != int(c) or c == 0 or abs(c) > A.shape[1] for c in cols):
        raise MatlabError("sortrows: index vector C must be a vector of valid column numbers")
    ix = np.arange(A.shape[0])
    for c in cols[::-1]:
        v = np.asarray(A[ix, int(abs(c)) - 1], float)
        # (descending order: the ascending order of the reversed rows, reversed, keeps ties in place)
        ix = ix[np.argsort(v, kind="stable")] if c > 0 else ix[::-1][np.argsort(v[::-1], kind="stable")][::-1]
    out = [ret(A[ix]), ret((ix + 1.0).reshape(-1, 1))]
    return out[:nout] if nout > 1 else out[0]


@bi("fliplr")
def _fliplr(I, a, nout):
    _nargs(a, 1, 1, "fliplr")
    if isinstance(a[0], Cell):
        return _flip_cell(a[0], 1)
    return a[0][::-1] if isinstance(a[0], str) else ret(arrn(a[0])[:, ::-1])


@bi("flipud")
def _flipud(I, a, nout):
    _nargs(a, 1, 1, "flipud")
    if isinstance(a[0], Cell):
        return _flip_cell(a[0], 0)
    return a[0] if isinstance(a[0], str) else ret(arrn(a[0])[::-1, :])


@bi("flip")
def _flip(I, a, nout):
    _nargs(a, 1, 2, "flip")
    if isinstance(a[0], str) or not is_num(a[0]):
        if isinstance(a[0], Tainted):
            arrn(a[0])
        raise Unsupported(f"flip of a {_class(a[0])} value")
    x = arrn(a[0])
    d = _dim_arg(x, a, 1)
    if d is None:
        return a[0]
    return ret(np.flip(x, axis=d))


@bi("size")
def _size(I, a, nout):
    if not a:
        raise MatlabError("Invalid call to size")
    shp = shape_of(a[0])
    if len(a) >= 2:
        # size(A, d), size(A, [d1 d2 ...]) and size(A, d1, d2, ...) (MATLAB R2019b, Octave 7)
        if len(a) == 2:
            ds = arr(a[1]).ravel(order="F")
        else:
            ds = [scalar(x, "size: DIM") for x in a[1:]]
        dims = []
        for x in ds:
            if x != np.floor(x) or not x >= 1 or not np.isfinite(x):
                raise MatlabError("size: requested dimension DIM (= %g) out of range" % x)
            dims.append(int(x))
        vals = [float(shp[d - 1]) if d <= len(shp) else 1.0 for d in dims]
        if nout <= 1:
            return _F(vals[0]) if len(vals) == 1 else np.array([vals])
        if nout != len(vals):
            raise MatlabError("size: nargout > 1 but does not match number of requested dimensions")
        return [_F(v) for v in vals]
    if nout <= 1:
        return np.array([[float(x) for x in shp]])
    d = redim(shp, nout)
    return [_F(x) for x in d]


BUILTINS["length"] = lambda I, a, nout: _F(0 if 0 in shape_of(a[0]) else max(shape_of(a[0])))
BUILTINS["numel"] = lambda I, a, nout: _F(int(np.prod(shape_of(a[0]), dtype=np.int64))) if len(a) == 1 \
    else _unsup("numel with index arguments")
BUILTINS["ndims"] = lambda I, a, nout: _F(len(shape_of(a[0])))
BUILTINS["rows"] = lambda I, a, nout: _F(shape_of(a[0])[0])
BUILTINS["columns"] = lambda I, a, nout: _F(shape_of(a[0])[1])
BUILTINS["isempty"] = lambda I, a, nout: np.bool_(0 in shape_of(a[0]))
BUILTINS["isscalar"] = lambda I, a, nout: np.bool_(shape_of(a[0]) == (1, 1))
BUILTINS["isvector"] = lambda I, a, nout: np.bool_(len(shape_of(a[0])) == 2 and 1 in shape_of(a[0]))       # Octave: 1x0 is one
BUILTINS["isrow"] = lambda I, a, nout: np.bool_(len(shape_of(a[0])) == 2 and shape_of(a[0])[0] == 1)
BUILTINS["iscolumn"] = lambda I, a, nout: np.bool_(len(shape_of(a[0])) == 2 and shape_of(a[0])[1] == 1)
BUILTINS["ismatrix"] = lambda I, a, nout: np.bool_(len(shape_of(a[0])) == 2)
BUILTINS["issquare"] = lambda I, a, nout: np.bool_(len(shape_of(a[0])) == 2 and shape_of(a[0])[0] == shape_of(a[0])[1])
BUILTINS["isfloat"] = lambda I, a, nout: np.bool_(_class(a[0]) == "double")
BUILTINS["isnumeric"] = lambda I, a, nout: np.bool_(_class(a[0]) == "double" or type(a[0]) is IntV)
BUILTINS["isinteger"] = lambda I, a, nout: np.bool_(type(a[0]) is IntV)
BUILTINS["isreal"] = lambda I, a, nout: np.bool_(_class(a[0]) in ("double", "logical", "char") or type(a[0]) is IntV)


def _on_complex(name, fn):
    """A builtin that also takes the complex arrays Dynare's functions return (the eigenvalues of ``check``)."""
    plain = BUILTINS.get(name)

    def f(I, a, nout):
        if len(a) == 1 and isinstance(a[0], (np.ndarray, np.complexfloating)) and a[0].dtype.kind == "c":
            return ret(fn(np.atleast_2d(a[0])))
        return plain(I, a, nout)
    BUILTINS[name] = f


for _n, _f in {"abs": np.abs, "real": np.real, "imag": np.imag, "isreal": lambda x: np.array([[False]]), "isnan": np.isnan,
               "isinf": np.isinf, "isfinite": np.isfinite}.items():
    _on_complex(_n, _f)
BUILTINS["ischar"] = lambda I, a, nout: np.bool_(isinstance(a[0], str))
BUILTINS["isstring"] = lambda I, a, nout: np.bool_(False)
BUILTINS["iscell"] = lambda I, a, nout: np.bool_(isinstance(a[0], Cell))
BUILTINS["iscellstr"] = lambda I, a, nout: np.bool_(isinstance(a[0], Cell) and all(isinstance(x, str) for x in a[0].items))
BUILTINS["isstruct"] = lambda I, a, nout: np.bool_(_class(a[0]) == "struct")
BUILTINS["islogical"] = lambda I, a, nout: np.bool_(_class(a[0]) == "logical")
BUILTINS["is_function_handle"] = lambda I, a, nout: np.bool_(isinstance(a[0], Handle))
BUILTINS["full"] = lambda I, a, nout: ret(a[0].dense()) if isinstance(a[0], SparseMatrix) else a[0]


@bi("speye")
def _speye(I, a, nout):
    from scipy import sparse
    _nargs(a, 1, 2, "speye")
    d = [as_index_int(x) for x in a] if len(a) == 2 else ([as_index_int(a[0])] * 2 if np.size(a[0]) == 1 else [int(x) for x in np.ravel(farr(a[0]))])
    return SparseMatrix(sparse.eye_array(max(d[0], 0), max(d[1], 0), format="csc"))


def _int_constructor(cls):
    def f(I, a, nout):
        _nargs(a, 1, 1, cls)
        v = a[0]
        if type(v) is IntV:
            return IntV(cls, v.value)
        if isinstance(v, str):
            return IntV(cls, ret(_mlchar.codes(v).astype(float)))
        return IntV(cls, ret(farrn(v)))
    return f


for _cls in _INT_RANGE:
    BUILTINS[_cls] = _int_constructor(_cls)


def _intlimit(name, k):
    def f(I, a, nout):
        _nargs(a, 0, 1, name)
        cls = a[0] if a else "int32"
        if cls not in _INT_RANGE:
            raise MatlabError(f"{name}: invalid class name")
        return IntV(cls, _F(_INT_RANGE[cls][k]))
    return f


BUILTINS["intmin"], BUILTINS["intmax"] = _intlimit("intmin", 0), _intlimit("intmax", 1)


@bi("idivide")
def _idivide(I, a, nout):
    """idivide(x, y[, 'fix' | 'round' | 'floor' | 'ceil']): the quotient of integers, rounded that way."""
    _nargs(a, 2, 3, "idivide")
    x, y = a[0], a[1]
    how = a[2] if len(a) == 3 else "fix"
    if type(x) is not IntV and type(y) is not IntV:
        raise MatlabError("idivide: at least one input (A or B) must be an integer type")
    rounding = {"fix": np.trunc, "floor": np.floor, "ceil": np.ceil,
                "round": lambda q: np.trunc(q) + np.where(np.abs(q - np.trunc(q)) >= 0.5, np.sign(q), 0.0)}
    if how not in rounding:
        raise MatlabError(f'idivide: unrecognized rounding type "{how}"')
    cls = _int_class((x, y), "idivide")
    p, q = (v.exact() if type(v) is IntV else farrn(v) for v in (x, y))
    p, q = _bcast(p, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = p / q
        return IntV(cls, ret(rounding[how](r)))


@bi("ver_less_than")
def _ver_less_than(I, a, nout):
    """matlab/utilities/version/ver_less_than.m for release numbers (digits and dots)."""
    _nargs(a, 2, 2, "ver_less_than")
    if a[0] == a[1]:
        return np.bool_(False)
    v1, v2 = ([float(x) for x in v.split(".")] if isinstance(v, str) and re.fullmatch(r"\d+(\.\d+)+", v) else None for v in a)
    if v1 is None or v2 is None:
        raise Unsupported("ver_less_than of versions other than release numbers")
    if v1[:2] != v2[:2]:
        return np.bool_(v1[:2] < v2[:2])
    if min(v1[0], v2[0]) >= 5:
        return np.bool_(False)
    return np.bool_(not (len(v1) == len(v2) == 3) or v1[2] < v2[2])


@bi("rcond")
def _rcond(I, a, nout):
    """rcond(A): LAPACK's estimate (dgetrf, dgecon) of the reciprocal condition number in the 1-norm."""
    from scipy.linalg import lapack
    _nargs(a, 1, 1, "rcond")
    x = farr(a[0])
    if x.shape[0] != x.shape[1]:
        raise MatlabError("rcond: argument must be a square matrix")
    if x.size == 0:
        return _F(np.inf)
    if np.isnan(x).any():
        return _F(np.nan)
    norm = float(np.abs(x).sum(axis=0).max())
    lu, _, info = lapack.dgetrf(x)
    if info > 0 or not np.isfinite(norm):
        return _F(0.0)
    return _F(lapack.dgecon(lu, norm, norm="1")[0])


@bi("squeeze")
def _squeeze(I, a, nout):
    _nargs(a, 1, 1, "squeeze")
    v = a[0]
    if not (isinstance(v, np.ndarray) and v.ndim > 2):
        return v
    d = [x for x in v.shape if x != 1]          # Array<T>::squeeze: one dimension left -> a column
    return ret(v.reshape(d + [1] * (2 - len(d)) if len(d) < 2 else d, order="F"))


def _perm_arg(p, nd, name):
    p = arr(p).ravel(order="F")
    if p.size < nd or np.any(p != np.floor(p)) or sorted(p.astype(int).tolist()) != list(range(1, p.size + 1)):
        raise MatlabError(f"{name}: PERM is not a valid permutation vector")
    return [int(k) - 1 for k in p]


@bi("permute", "ipermute")
def _permute(I, a, nout, _inverse=False):
    _nargs(a, 2, 2, "permute")
    if not is_num(a[0]):
        if isinstance(a[0], Tainted):
            arrn(a[0])
        raise Unsupported(f"permute of a {_class(a[0])} value")
    x = arrn(a[0])
    p = _perm_arg(a[1], x.ndim, "permute")
    if _inverse:
        p = list(np.argsort(p))
    return ret(x.reshape(_padn(x.shape, len(p))).transpose(p))


BUILTINS["ipermute"] = lambda I, a, nout: _permute(I, a, nout, _inverse=True)
BUILTINS["vec"] = lambda I, a, nout: index(a[0], [COLON])
BUILTINS["nnz"] = lambda I, a, nout: _F(np.count_nonzero(arrn(a[0])))


@bi("isa")
def _isa(I, a, nout):
    _nargs(a, 2, 2, "isa")
    c = _class(a[0])
    whole = type(a[0]) is IntV
    return np.bool_(a[1] == c or (a[1] == "float" and c == "double") or (a[1] == "numeric" and (c == "double" or whole))
                    or (a[1] == "integer" and whole))


@bi("xor")
def _xor(I, a, nout):
    _nargs(a, 2, 2, "xor")
    x, y = _bcast(_logical(a[0]), _logical(a[1]))
    return ret(x != y)


#: element-wise built-ins bsxfun may apply (MATLAB's implicit expansion gives the same result)
_BSX = {"plus", "minus", "times", "rdivide", "ldivide", "power", "max", "min", "rem", "mod", "atan2", "hypot",
        "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "xor"}


@bi("bsxfun")
def _bsxfun(I, a, nout):
    _nargs(a, 3, 3, "bsxfun")
    f = a[0]
    if not (isinstance(f, Handle) and f.name in _BSX and f.name not in (f.files or {}) and f.name not in I.dir_files()):
        raise Unsupported("bsxfun with a function other than an element-wise built-in")
    for v in a[1:]:
        if not is_num(v):
            arrn(v)
            raise Unsupported("bsxfun of a non-numeric value")
    return BUILTINS[f.name](I, [a[1], a[2]], 1)


@bi("logical")
def _tological(I, a, nout):
    return ret(_logical(a[0]))


@bi("isequal")
def _isequal(I, a, nout):
    return _isequal_core(a, "isequal", False)


@bi("isequaln")
def _isequaln(I, a, nout):
    """isequal with NaN equal to NaN (Octave's isequaln)."""
    return _isequal_core(a, "isequaln", True)


def _isequal_core(a, who, nan_equal):
    if len(a) < 2:
        raise MatlabError(f"{who}: at least two arguments")

    def same(x, y):
        if isinstance(x, Tainted) or isinstance(y, Tainted):
            arr(x if isinstance(x, Tainted) else y)
        if isinstance(x, str) or isinstance(y, str):
            if isinstance(x, str) and isinstance(y, str):
                return x == y
            return False if (isinstance(x, (Cell, Struct)) or isinstance(y, (Cell, Struct))) else _unsup(f"{who} of char and numeric")
        if isinstance(x, Cell) or isinstance(y, Cell):
            return isinstance(x, Cell) and isinstance(y, Cell) and x.shape == y.shape and all(same(p, q) for p, q in zip(x.items, y.items))
        if type(x) is StructArray or type(y) is StructArray:
            px, py = sa_parts(x), sa_parts(y)
            return px is not None and py is not None and px[0] == py[0] and set(px[2]) == set(py[2]) and \
                all(same(p[k], q[k]) for p, q in zip(px[1], py[1]) for k in px[2])
        if isinstance(x, Struct) or isinstance(y, Struct):
            return isinstance(x, Struct) and isinstance(y, Struct) and set(x) == set(y) and all(same(x[k], y[k]) for k in x)
        if getattr(x, "obj_kind", None) == "dseries" or getattr(y, "obj_kind", None) == "dseries":   # oo_.initval_series
            return getattr(x, "obj_kind", None) == getattr(y, "obj_kind", None) and list(x.names) == list(y.names) \
                and (x.nobs == 0 or x.init == y.init) and same(x.data, y.data)
        if not (is_num(x) and is_num(y)):
            raise Unsupported(f"{who} on this kind of value")
        p, q = arrn(x), arrn(y)
        if p.shape != q.shape:
            return False
        eq = p == q
        if nan_equal:
            eq = eq | (np.isnan(p) & np.isnan(q))
        return bool(np.all(eq))
    return np.bool_(all(same(a[0], y) for y in a[1:]))


@bi("linspace")
def _linspace(I, a, nout):
    _nargs(a, 2, 3, "linspace")
    n = as_index_int(a[2]) if len(a) == 3 else 100
    lo, hi = scalar(a[0]), scalar(a[1])
    if n < 2:
        return ret(np.array([[hi]])) if n == 1 else np.zeros((1, 0))
    # liboctave's linspace (Octave 8.4): from both ends towards the middle
    delta = (hi - lo) / (n - 1)
    out = np.empty(n)
    half = n // 2
    i = np.arange(1, half)
    out[i] = lo + i * delta
    out[n - 1 - i] = hi - i * delta
    if n % 2 and n > 2:
        out[half] = 0.0 if lo == -hi else (lo + hi) / 2
    out[0], out[-1] = lo, hi
    return out.reshape(1, n)


@bi("logspace")
def _logspace(I, a, nout):
    n = as_index_int(a[2]) if len(a) == 3 else 50
    return ret(_libm_pow(_F(10.0), farr(_linspace(I, [a[0], a[1], _F(n)], 1))))


@bi("num2cell")
def _num2cell(I, a, nout):
    if len(a) != 1:
        raise Unsupported("num2cell with a dimension argument", "function")
    if isinstance(a[0], Cell):
        return a[0]
    if isinstance(a[0], str):
        return Cell(list(a[0]), (1, len(a[0])))
    v = farr(a[0]) if not isinstance(a[0], np.ndarray) else a[0]
    return Cell([x for x in v.ravel(order="F")], v.shape)


@bi("repmat")
def _repmat(I, a, nout):
    if len(a) < 2:
        raise MatlabError("Invalid call to repmat")
    reps = _dims(a[1:], "repmat", nd=True)
    if isinstance(a[0], str):
        if len(reps) > 2 or reps[0] > 1:
            raise Unsupported("char matrices")
        return a[0] * reps[1]
    if isinstance(a[0], Cell):
        if len(reps) != 2 or len(a[0].shape) != 2:
            raise Unsupported("repmat of a cell array with more than two dimensions")
        items = np.empty(len(a[0].items), dtype=object)
        items[:] = a[0].items
        if reps[0] * reps[1] * items.size > MAX_ELEMENTS:
            raise Unsupported(f"repmat of a cell array with more than {MAX_ELEMENTS} elements")
        out = np.tile(items.reshape(a[0].shape, order="F"), (int(reps[0]), int(reps[1])))
        return Cell(list(out.ravel(order="F")), out.shape)
    if type(a[0]) in (Struct, StructArray):
        if len(reps) > 2:
            raise Unsupported("repmat of a struct with more than two dimensions")
        shape, elems, fields = sa_parts(a[0])
        pos = np.tile(_sa_positions(shape), reps)
        return struct_array(pos.shape, [elems[int(i) - 1] for i in pos.ravel(order="F")], fields)
    x = arrn(a[0])
    n = max(x.ndim, len(reps))
    reps, xs = _padn(reps, n), _padn(x.shape, n)
    if int(np.prod(reps, dtype=np.int64)) * x.size > MAX_ELEMENTS:
        raise Unsupported(f"array with more than {MAX_ELEMENTS} elements")
    return ret(np.tile(x.reshape(xs), reps))


@bi("reshape")
def _reshape(I, a, nout):
    if isinstance(a[0], (str, Cell)) or not a[1:]:
        if not a[1:]:
            raise MatlabError("Invalid call to reshape")
        raise Unsupported("reshape of a char or cell array")
    x = arrn(a[0])
    dims = a[1:]
    if len(dims) == 1:
        dims = [_F(v) for v in arr(dims[0]).ravel()]
    if len(dims) < 2:
        raise MatlabError("reshape: SIZE must have 2 or more dimensions")
    d = [None if (isinstance(v, np.ndarray) and v.size == 0) else as_index_int(v) for v in dims]
    if d.count(None) > 1:
        raise MatlabError("reshape: only a single dimension can be unknown")
    if any(v is not None and v < 0 for v in d):
        raise MatlabError("reshape: SIZE must be non-negative")
    if None in d:
        known = int(np.prod([v for v in d if v is not None], dtype=np.int64))
        if known == 0 or x.size % known:
            raise MatlabError("reshape: SIZE is not divisible by the product of known dimensions")
        d[d.index(None)] = x.size // known
    if int(np.prod(d, dtype=np.int64)) != x.size:
        raise MatlabError("reshape: can't reshape array to the requested dimensions")
    return ret(x.reshape(canon_shape(d), order="F"))


@bi("diag")
def _diag(I, a, nout):
    _nargs(a, 1, 2, "diag")
    x = farr(a[0])
    k = as_index_int(a[1]) if len(a) == 2 else 0
    if min(x.shape) == 1:
        return ret(np.diag(x.ravel(), k))
    return ret(np.diag(x, k).reshape(-1, 1))


BUILTINS["triu"] = lambda I, a, nout: ret(np.triu(farr(a[0]), as_index_int(a[1]) if len(a) > 1 else 0))
BUILTINS["tril"] = lambda I, a, nout: ret(np.tril(farr(a[0]), as_index_int(a[1]) if len(a) > 1 else 0))
BUILTINS["trace"] = lambda I, a, nout: _F(np.trace(farr(a[0])))
BUILTINS["kron"] = lambda I, a, nout: ret(np.kron(farr(a[0]), farr(a[1])))


def _square(x, name):
    if x.shape[0] != x.shape[1]:
        raise MatlabError(f"{name}: argument must be a square matrix")
    if not np.all(np.isfinite(x)):
        raise Unsupported(f"{name} of a matrix with NaN or Inf")
    return x


@bi("inv")
def _inv(I, a, nout):
    from . import reflapack as _rl
    if _rl.exact() and nout <= 1 and arr(a[0]).ndim == 2 and arr(a[0]).shape[0] == arr(a[0]).shape[1] and arr(a[0]).size > 0 \
            and np.isrealobj(arr(a[0])):
        # Octave mode: Matrix::inverse as Octave runs it, NaN and Inf entries and singular matrices included (an Inf matrix and the
        # warning "matrix singular to machine precision")
        return ret(_rl.inv(farr(a[0])))
    x = _square(farr(a[0]), "inv")
    try:
        if np.linalg.cond(x) > 1e15:
            raise np.linalg.LinAlgError
        return ret(np.linalg.inv(x))
    except np.linalg.LinAlgError:
        raise Unsupported("inverse of a singular or badly conditioned matrix") from None


BUILTINS["det"] = lambda I, a, nout: _F(np.linalg.det(_square(farr(a[0]), "det"))) if arr(a[0]).size else _F(1)


@bi("norm")
def _norm(I, a, nout):
    _nargs(a, 1, 2, "norm")
    x = farr(a[0])
    p = a[1] if len(a) == 2 else _F(2)
    if x.size == 0:
        return _F(0)
    if isinstance(p, str):
        if p == "fro":
            return _F(np.linalg.norm(x, "fro"))
        if p.lower() == "inf":
            p = _F(np.inf)
        else:
            raise Unsupported("norm: this norm type", "function")
    p = scalar(p)
    if min(x.shape) == 1:
        return _F(np.linalg.norm(x.ravel(), p))
    if p in (1, 2, np.inf):
        return _F(np.linalg.norm(x, p))
    raise Unsupported("norm: this matrix norm", "function")


@bi("chol")
def _chol(I, a, nout):
    """chol(A), chol(A, 'lower'|'upper'), [R, p] = chol(A[, opt]): Octave's semantics.  Only the upper (lower) triangle of
    A is read; where a pivot is not positive, one output is an error and with two outputs p is the index of the pivot and
    R is the factor of the leading (p-1) x (p-1) block."""
    if nout > 2 or not 1 <= len(a) <= 3:
        raise Unsupported("chol with more than two outputs or more than two options")
    lower = False
    for o in a[1:]:
        if not isinstance(o, str) or o.lower() not in ("lower", "upper", "vector"):
            raise MatlabError('chol: optional argument must be one of "vector", "lower", or "upper"')
        if o.lower() == "vector":
            raise Unsupported("chol with the 'vector' option (sparse matrices)")
        lower = o.lower() == "lower"
    x = farr(a[0])
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise MatlabError("chol: requires square matrix")
    if not np.all(np.isfinite(x)):
        raise Unsupported("chol of a matrix with NaN or Inf")
    n = x.shape[0]
    sym = np.tril(x) + np.tril(x, -1).T if lower else np.triu(x) + np.triu(x, 1).T      # the triangle read, mirrored
    p = 0
    k = n
    try:
        L = np.linalg.cholesky(sym)
    except np.linalg.LinAlgError:
        d = np.zeros((n, n))
        for j in range(n):
            s_ = sym[j, j] - np.dot(d[j, :j], d[j, :j])
            if not s_ > 0:
                p, k = j + 1, j
                break
            d[j, j] = np.sqrt(s_)
            for i in range(j + 1, n):
                d[i, j] = (sym[i, j] - np.dot(d[i, :j], d[j, :j])) / d[j, j]
        L = d[:k, :k]
        if nout < 2:
            raise MatlabError("chol: input matrix must be positive definite")
    R = L if lower else L.T
    return [ret(np.array(R, float)), _F(float(p))][:max(nout, 1)]


@bi("sparse")
def _sparse(I, a, nout):
    """sparse(A), sparse(m, n), sparse(i, j, sv[, m, n[, nzmax]]) as a full matrix: the interpreter has no sparse type, so
    ``full``, ``size``, indexing and arithmetic give the values (``issparse``, ``nnz`` and the storage are not modelled);
    repeated (i, j) pairs add up, as in Octave."""
    if len(a) == 1:
        return ret(np.array(farr(a[0]), float))
    if len(a) == 2:
        m, n = as_index_int(a[0]), as_index_int(a[1])
        if m < 0 or n < 0:
            raise MatlabError("sparse: dimensions M and N must be non-negative")
        return ret(np.zeros((m, n)))
    if len(a) not in (3, 5, 6):
        raise Unsupported("sparse with this number of arguments")
    a = [_plain(x) for x in a]
    ii, jj, sv = farr(a[0]).ravel(order="F"), farr(a[1]).ravel(order="F"), farr(a[2]).ravel(order="F")
    for nm, v, pos in (("i", ii, "(%s,_)"), ("j", jj, "(_,%s)")):
        bad = (v != np.floor(v)) | (v < 1)
        if bad.any():
            what = f"{v[bad][0]:g}"
            raise MatlabError(f"index {pos % what}: subscripts must be either integers 1 to (2^63)-1 or logicals")
    cnt = max(ii.size, jj.size, sv.size)
    if ii.size != cnt or jj.size != cnt or sv.size != cnt:
        for v in (ii, jj, sv):
            if v.size not in (1, cnt):
                raise MatlabError("sparse: dimension mismatch")
        ii, jj, sv = (np.broadcast_to(v, (cnt,)) for v in (ii, jj, sv))
    if len(a) >= 5:
        m, n = as_index_int(a[3]), as_index_int(a[4])
    else:
        m, n = (int(ii.max()) if cnt else 0), (int(jj.max()) if cnt else 0)
    if cnt and ii.max() > m:
        raise MatlabError(f"sparse: row index {int(ii.max())}out of bound {m}")
    if cnt and jj.max() > n:
        raise MatlabError(f"sparse: column index {int(jj.max())}out of bound {n}")
    out = np.zeros((m, n))
    np.add.at(out, (ii.astype(int) - 1, jj.astype(int) - 1), sv.astype(float))
    return ret(out)


@bi("dot")
def _dot(I, a, nout):
    x, y = farr(a[0]), farr(a[1])
    if min(x.shape) != 1 or min(y.shape) != 1 or x.size != y.size:
        raise Unsupported("dot of matrices")
    return _F(x.ravel() @ y.ravel())


@bi("cat")
def _cat(I, a, nout):
    d = as_index_int(a[0])
    if d == 1:
        return vcat(a[1:])
    if d == 2:
        return hcat(a[1:])
    if d < 1:
        raise MatlabError("cat: DIM must be a valid dimension")
    vals = a[1:]
    if not vals:
        return np.zeros((0, 0))
    for v in vals:
        if not is_num(v):
            if isinstance(v, Tainted):
                arrn(v)
            raise Unsupported(f"cat along dimension {d} of a {_class(v)} value")
    if len(vals) == 1:
        return vals[0]
    return _concat_nd(vals, d - 1, False)


@bi("nchoosek")
def _nchoosek(I, a, nout):
    n, k = scalar(a[0]), scalar(a[1])
    return _F(round(special.comb(n, k)))


def _normal_args(who, a):
    """(x or p, mu, sigma) of normcdf, normpdf and norminv."""
    mu = a[1] if len(a) > 1 else _F(0)
    sg = a[2] if len(a) > 2 else _F(1)
    x, mu, sg = _common_size(who, ("P" if who == "norminv" else "X") + ", MU, and SIGMA", a[0], mu, sg)
    return x, mu, np.where((sg > 0) | (who == "normcdf") & (sg == 0), sg, np.nan)     # normcdf: a step at mu


@bi("normcdf")
def _normcdf(I, a, nout):
    _nargs(a, 1, 3, "normcdf")
    x, mu, sg = _normal_args("normcdf", a)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = 0.5 * special.erfc(-((x - mu) / sg) / math.sqrt(2))
    return ret(np.where((sg == 0) & ~np.isnan(x - mu), (x >= mu) + 0.0, p))


@bi("chi2cdf")
def _chi2cdf(I, a, nout):
    """``chi2cdf(x, df)`` of Octave's statistics package: ``gammainc(x/2, df/2)``."""
    if len(a) == 3:
        raise Unsupported("chi2cdf with 'upper' (Octave's statistics package 1.6.3 ignores it)")
    _nargs(a, 2, 2, "chi2cdf")
    from .octave_specfun import gammainc
    x, df = _common_size("chi2cdf", "X and DF", a[0], a[1])

    def one(v, d):
        if math.isnan(v) or not 0 < d < math.inf:
            return math.nan
        return float(v == math.inf) if v <= 0 or v == math.inf else gammainc(v / 2, d / 2)
    return ret(np.array([one(float(v), float(d)) for v, d in zip(np.ravel(x), np.ravel(df))]).reshape(x.shape))


@bi("logncdf")
def _logncdf(I, a, nout):
    """logncdf(x[, mu[, sigma]]) of Octave's statistics package (no confidence bounds, no 'upper')."""
    _nargs(a, 1, 3, "logncdf")
    mu = a[1] if len(a) > 1 else _F(0)
    sg = a[2] if len(a) > 2 else _F(1)
    x, mu, sg = _common_size("logncdf", "X, MU, and SIGMA", a[0], mu, sg)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.log(np.where(x <= 0, 0.0, x)) - mu) / sg
        p = 0.5 * special.erfc(-z / math.sqrt(2))
        p = np.where(np.isnan(x) | np.isnan(mu) | ~(sg > 0), np.nan, p)
    return ret(p)


@bi("normpdf")
def _normpdf(I, a, nout):
    _nargs(a, 1, 3, "normpdf")
    x, mu, sg = _normal_args("normpdf", a)
    with np.errstate(invalid="ignore"):
        z = (x - mu) / sg
        return ret(np.exp(-0.5 * z * z) / (sg * math.sqrt(2 * math.pi)))


@bi("norminv")
def _norminv(I, a, nout):
    _nargs(a, 1, 3, "norminv")
    p, mu, sg = _normal_args("norminv", a)
    with np.errstate(invalid="ignore"):
        return ret(mu + sg * special.ndtri(p))


@bi("sub2ind")
def _sub2ind(I, a, nout):
    if len(a) < 2:
        raise MatlabError("Invalid call to sub2ind")
    dims = [max(0, as_index_int(x, "sub2ind: DIMS")) for x in arr(a[0]).ravel(order="F")]
    if len(dims) < 2:
        raise MatlabError("sub2ind: DIMS must contain integers")
    subs = [farrn(x) for x in a[1:]]
    if any(x.shape != subs[0].shape for x in subs):
        raise MatlabError("sub2ind: all subscripts must be of the same size")
    dv = redim(tuple(dims), len(subs))
    out = np.zeros(subs[0].shape)
    mult = 1
    for x, n in zip(subs, dv):
        if np.any(x != np.floor(x)) or np.any(x < 1):
            raise MatlabError("sub2ind: subscripts must be either integers 1 to (2^63)-1 or logicals")
        if np.any(x > n):
            raise MatlabError("sub2ind: index out of range")
        out = out + (x - 1) * mult
        mult *= n
    return ret(out + 1)


@bi("ind2sub")
def _ind2sub(I, a, nout):
    _nargs(a, 2, 2, "ind2sub")
    dims = [max(0, as_index_int(x, "ind2sub: DIMS")) for x in arr(a[0]).ravel(order="F")]
    if len(dims) < 2:
        raise MatlabError("ind2sub: DIMS must contain integers")
    k = farrn(a[1])
    nout = max(nout, 1)
    dv = redim(tuple(dims), nout) if nout > 1 else (int(np.prod(dims, dtype=np.int64)),)
    if np.any(k != np.floor(k)) or np.any(k < 1):
        raise MatlabError("ind2sub: subscripts must be either integers 1 to (2^63)-1 or logicals")
    if np.any(k > int(np.prod(dims, dtype=np.int64))):
        raise MatlabError("ind2sub: index out of range")
    rest = k.astype(np.int64) - 1
    out = []
    for n in dv[:nout]:
        if len(out) == nout - 1:
            out.append(ret((rest + 1).astype(float)))
            break
        out.append(ret((rest % n + 1).astype(float)))
        rest = rest // n
    return out


# ---------------------------------------------------------------------- strings, cells, structs
def _str(v, name):
    if not isinstance(v, str):
        if isinstance(v, np.ndarray) and v.size == 0:
            return ""
        raise Unsupported(f"{name} of a {_class(v)} argument where pydyn takes a char array", "function") \
            if not isinstance(v, Tainted) else Unsupported("unknown value", "tainted")
    return v


def _strcmp(fn):
    def f(I, a, nout):
        x, y = a[0], a[1]
        n = as_index_int(a[2]) if len(a) > 2 else None

        def one(p, q):
            return isinstance(p, str) and isinstance(q, str) and fn(p, q, n)
        if isinstance(x, Tainted) or isinstance(y, Tainted):
            raise Unsupported("unknown value", "tainted")
        if isinstance(x, Cell) and isinstance(y, Cell):
            if x.shape != y.shape:
                raise MatlabError("strcmp: cell arrays must have the same size")
            return ret(np.array([one(p, q) for p, q in zip(x.items, y.items)]).reshape(x.shape, order="F"))
        if isinstance(x, Cell):
            return ret(np.array([one(p, y) for p in x.items], bool).reshape(x.shape, order="F"))
        if isinstance(y, Cell):
            return ret(np.array([one(x, q) for q in y.items], bool).reshape(y.shape, order="F"))
        return np.bool_(one(x, y))
    return f


BUILTINS["strcmp"] = _strcmp(lambda p, q, n: p == q)
BUILTINS["strcmpi"] = _strcmp(lambda p, q, n: p.lower() == q.lower())
BUILTINS["strncmp"] = _strcmp(lambda p, q, n: len(p) >= n and len(q) >= n and p[:n] == q[:n])
BUILTINS["strncmpi"] = _strcmp(lambda p, q, n: len(p) >= n and len(q) >= n and p[:n].lower() == q[:n].lower())
def _cellwise(name, fn):
    """A string function applied to a char array or to each element of a cell array of strings."""
    def f(I, a, nout):
        _nargs(a, 1, 1, name)
        x = a[0]
        if isinstance(x, Cell):
            return Cell([fn(_str(c, name)) if isinstance(c, str) else _unsup(f"{name} of a cell element that is not a string")
                         for c in x.items], x.shape)
        if not isinstance(x, str):
            raise Unsupported(f"{name} of a non-char value")
        return fn(x)
    BUILTINS[name] = f
    return f


BUILTINS["toupper"] = _cellwise("upper", str.upper)
BUILTINS["tolower"] = _cellwise("lower", str.lower)
def _trim(name, fn):
    def f(I, a, nout):
        _nargs(a, 1, 1, name)
        x = a[0]
        if isinstance(x, str):
            return fn(x)
        if isinstance(x, Cell) and all(isinstance(c, str) for c in x.items):
            return Cell([fn(c) for c in x.items], x.shape)
        if isinstance(x, np.ndarray) and x.size == 0:
            return ""
        if is_num(x) or isinstance(x, Cell) and not any(isinstance(c, Cell) for c in x.items):
            raise MatlabError(f"{name}: S argument must be a string or cellstring")
        raise Unsupported(f"{name} of this value", "function")
    BUILTINS[name] = f


_trim("strtrim", lambda t: t.strip(" \t\n\v\f\r\0"))
_trim("deblank", lambda t: t.rstrip(" \t\n\v\f\r\0"))
def _strrep1(s, p, r):
    """Every (overlapping) match of p is replaced, as in MATLAB and Octave: strrep('aaa', 'aa', 'b') is 'bb'."""
    if not p:
        return s
    out, k = [], 0
    for j in range(len(s) - len(p) + 1):
        if s.startswith(p, j):
            if j >= k:
                out.append(s[k:j])
            out.append(r)
            k = j + len(p)
    out.append(s[k:])
    return "".join(out)


@bi("strrep")
def _strrep(I, a, nout):
    _nargs(a, 3, 3, "strrep")
    p, r = _str(a[1], "strrep"), _str(a[2], "strrep")
    if isinstance(a[0], Cell):
        return Cell([_strrep1(_str(c, "strrep"), p, r) for c in a[0].items], a[0].shape)
    return _strrep1(_str(a[0], "strrep"), p, r)
BUILTINS["blanks"] = lambda I, a, nout: " " * as_index_int(a[0])
@bi("strcat")
def _strcat(I, a, nout):
    """strcat: char arguments lose their trailing white space (MATLAB documents space, tab, vertical tab,
    newline, carriage return and form feed; Octave strips only some of them), cell arguments do not;
    with a cell argument the result is a cell."""
    for x in a:
        if not isinstance(x, (str, Cell)) and not (isinstance(x, np.ndarray) and x.size == 0):
            raise Unsupported("strcat with a numeric argument")
    parts = [x.rstrip(" \t\n\v\f\r") if isinstance(x, str) else ("" if isinstance(x, np.ndarray) else x) for x in a]
    cells = [x for x in parts if isinstance(x, Cell)]
    if not cells:
        return "".join(parts)
    shape = None
    for c in cells:
        if c.shape != (1, 1):
            if shape is not None and c.shape != shape:
                raise MatlabError("strcat: arguments must be the same size, or be scalars")
            shape = c.shape
    shape = shape or (1, 1)
    n = shape[0] * shape[1]
    out = []
    for i in range(n):
        piece = []
        for x in parts:
            v = x if isinstance(x, str) else x.items[0 if x.shape == (1, 1) else i]
            if not isinstance(v, str):
                raise Unsupported("strcat of a cell element that is not a string")
            piece.append(v)
        out.append("".join(piece))
    return Cell(out, shape)
def _int2str(I, a, nout):
    """Octave's int2str.m."""
    _nargs(a, 1, 1, "int2str")
    n = a[0]
    if isinstance(n, str):
        return n
    x = np.asarray(_mround(farrn(n)), float)
    if x.size == 1:
        return _num2str(x.flat[0])
    if x.size == 0:
        return ""
    finite = x[np.isfinite(x)]
    big = np.abs(finite).max() if finite.size else 0.0
    width = (int(math.floor(math.log10(big))) if big > 0 else 0) + 3
    if finite.size < x.size:
        width = max(width, 5)
    return _format_rows(f"%{width}.0f", x)


BUILTINS["int2str"] = _int2str
BUILTINS["str2double"] = lambda I, a, nout: _str2double(a[0])
BUILTINS["filesep"] = lambda I, a, nout: "/"


def _str2double(s):
    if isinstance(s, Cell):
        return ret(np.array([float(_str2double(x)) for x in s.items]).reshape(s.shape, order="F")) if s.items else np.zeros((0, 0))
    if not isinstance(s, str):
        return _F(np.nan)
    t = s.strip().replace("d", "e").replace("D", "e")
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d*)?([eE][+-]?\d+)?", t):
        t = t.replace(",", "")            # thousands separators are accepted
    if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?|[+-]?(inf|Inf|nan|NaN)", t):
        return _F(float(t))
    return _F(np.nan)


def _format_rows(fmt, x):
    """The char array of Octave's num2str.m / int2str.m for an array: each row of ``x`` (further dimensions beside one
    another) printed with one ``fmt`` per column, split into lines, padded and stripped of the common blanks."""
    x = x.reshape(x.shape[0], -1, order="F")
    f = fmt
    if not (len(re.findall("%", f.replace("%%", ""))) > 1 or f in ("%s", "%c")):
        f = (f * x.shape[1]).rstrip(" \t\n\v\f\r\0") + "\n"
    text = _sprintf(f.replace("\\", "\\\\"), [np.asarray(x, float).T])
    lines = [t for t in text.split("\n") if t]
    if not lines:
        return ""
    w = max(map(len, lines))
    lines = [t.ljust(w) for t in lines]
    lead = min(w - len(t.lstrip()) for t in lines)
    end = max(len(t.rstrip()) for t in lines)
    lines = [t[lead:end] for t in lines]
    if len(lines) == 1:
        return lines[0]
    return _mlchar.mk(np.array([[ord(c) for c in t] for t in lines], float))


def _num2str_array(x, fmt):
    """Octave's num2str.m for a real array of more than one element."""
    logical = x.dtype == bool
    x = x.astype(float)
    if isinstance(fmt, str):
        f = re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(0)), fmt)
    elif fmt is not None:
        p = as_index_int(fmt)
        if p < 0:
            raise MatlabError("num2str: PRECISION must be a scalar integer >= 0")
        f = f"%{p + 7}.{p}g"
    elif logical:
        f = "%3d"
    else:
        finite = x[np.isfinite(x)]
        big = np.abs(finite).max() if finite.size else 0.0
        digits = int(math.floor(math.log10(big))) if big > 0 else 0
        if digits > 15 or (finite != np.trunc(finite)).any():
            digits = min(max(digits + 5, 5), 16)
            f = f"%{digits + 7}.{digits}g"
        else:
            digits += 3
            if finite.size < x.size:
                digits = max(digits, 5)
            f = f"%{digits}.0f"
    return _format_rows(f, x)


def _num2str(x, fmt=None):
    if isinstance(x, str):
        return x
    if isinstance(x, (np.bool_, bool)):
        return "1" if x else "0"
    if not isinstance(x, _SCAL):
        a = arrn(x)
        if a.size == 0:
            return ""
        if a.size != 1:
            return _num2str_array(a, fmt)
        x = a.flat[0]
    x = float(x)
    if fmt is not None:
        if isinstance(fmt, str):
            # Octave's num2str.m: one conversion -> deblank(fmt) + "\n"; split into lines; strtrim
            f = re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(0)), fmt)
            nconv = len(re.findall(r"%", f.replace("%%", "")))
            if not (nconv > 1 or f in ("%s", "%c")):
                f = f.rstrip(" \t\n\v\f\r\0") + "\n"
            lines = [t for t in _sprintf(f.replace("\\", "\\\\"), [_F(x)]).split("\n") if t]
            if len(lines) > 1:
                raise Unsupported("num2str producing a char matrix")
            return lines[0].strip(" \t\n\v\f\r\0") if lines else ""
        p = as_index_int(fmt)
        if p < 0:
            raise MatlabError("num2str: PRECISION must be a scalar integer >= 0")
        return _cfmt(f"%{p + 7}.{p}g", x).strip()
    if x != x:
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == int(x):
        return "%d" % x                   # integers are printed in full, whatever their size
    dgt = int(math.floor(math.log10(abs(x)))) + 5
    dgt = min(max(dgt, 5), 16)
    return _cfmt(f"%{dgt + 7 + (x < 0)}.{dgt}g", x).strip()


def _cfmt(spec, x):
    """C-style formatting of one number with MATLAB's spelling of Inf/NaN (``spec`` is a complete
    conversion such as ``%8.3f``)."""
    m = re.fullmatch(r"%([-+ 0#]*)(\d*)(?:\.(\d*))?([diouxXfeEgGcs])", spec)
    if m is None:
        raise Unsupported(f"format {spec!r}")
    prec = None if m.group(3) is None else int(m.group(3) or 0)
    return _fmt_num(m.group(1), int(m.group(2) or 0), prec, m.group(4), float(x))


def _pad(body, flags, width, zero_ok, lead=""):
    """Pad ``lead + body`` to ``width`` as C does (``-`` left-justifies, ``0`` pads with zeros after the sign)."""
    if len(lead) + len(body) >= width:
        return lead + body
    if "-" in flags:
        return (lead + body).ljust(width)
    if "0" in flags and zero_ok:
        return lead + body.rjust(width - len(lead), "0")
    return (lead + body).rjust(width)


def _fmt_num(flags, width, prec, conv, x, octave=False):
    """One numeric value under a C conversion, with the C semantics Python's % lacks (precision of
    integer conversions, the alternate form of %o, Inf/NaN) and MATLAB's rules for values that do
    not fit the conversion."""
    if x != x or math.isinf(x):
        body = "NaN" if x != x else ("Inf" if x > 0 else "-Inf")
        if x > 0 and "+" in flags:
            body = "+" + body
        elif x > 0 and " " in flags:
            body = " " + body
        return _pad(body, flags, width, False)
    if octave:
        # Octave 8.4 (libinterp/corefcn/oct-stream.cc, do_numeric_printf_conv): a value that does not fit an integer
        # conversion is printed with %g (flags, width and precision kept); %s of such a number prints nothing
        whole = x == math.trunc(x) and abs(x) < 2.0 ** 63
        if conv == "s" and not (whole and 0 <= x < 256):
            return ""
        if conv in "dic" and not whole or conv in "ouxX" and not (whole and x >= 0):
            conv = "g"
    if conv in "cs":
        if x != int(x):
            conv = "e"                      # MATLAB: a non-integer under a text conversion is printed with %e
        elif 0 <= x < 256:
            t = chr(int(x))
            if prec is not None:
                t = t[:prec]
            return _pad(t, flags, width, False)
        else:
            raise Unsupported("sprintf: %c or %s of a number that is not a character code below 256 (MATLAB and Octave differ)")
    if conv in "diouxX":
        if x != int(x):
            if conv in "di":
                conv = "e"                  # MATLAB: a non-integer under %d is printed with %e
            else:
                raise Unsupported(f"sprintf: %{conv} of a non-integer (MATLAB and Octave differ)")
        elif x < 0 and conv not in "di":
            raise Unsupported(f"sprintf: %{conv} of a negative number (MATLAB and Octave differ)")
    if conv in "diouxX":
        n = int(x)
        if conv in "di":
            digits, lead = str(abs(n)), ("-" if n < 0 else ("+" if "+" in flags else (" " if " " in flags else "")))
        else:
            digits, lead = format(n, {"u": "d", "o": "o", "x": "x", "X": "X"}[conv]), ""
        if prec is not None:
            digits = "" if (prec == 0 and n == 0) else digits.rjust(prec, "0")
        if "#" in flags:
            if conv == "o" and not digits.startswith("0"):
                digits = "0" + digits
            elif conv in "xX" and n != 0:
                lead = "0" + conv
        return _pad(digits, flags, width, prec is None, lead)
    spec = "%" + flags + (str(width) if width else "") + ("" if prec is None else f".{prec}") + conv
    return spec % x


_FMT_RE = re.compile(r"%([-+ 0#]*)(\*|\d+)?(?:\.(\*|\d*))?([hlL]*)([diouxXfeEgGcs%])")
_ESC = {"n": "\n", "t": "\t", "\\": "\\", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v"}
_EMPTY = object()


def _sprintf(fmt, args, octave=False):
    """sprintf with MATLAB's (and Octave's) rules: the format is reused while data remain; output stops
    at the first conversion that has no data left (the text before it is still printed); a char
    argument is consumed whole by %s and one character at a time by the other conversions; an empty
    argument is consumed by one conversion and prints nothing."""
    fmt = re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(0)), fmt)
    elements, pos = [], 0               # (literal text before the conversion, conversion or None)
    for m in _FMT_RE.finditer(fmt):
        if m.group(5) == "%":
            continue
        if m.group(2) == "*" or m.group(3) == "*":
            raise Unsupported("sprintf with '*' field width")
        if m.group(4) not in ("", "l", "h", "L"):
            raise Unsupported(f"sprintf: length modifier {m.group(4)!r}")
        elements.append((fmt[pos:m.start()], m))
        pos = m.end()
    elements.append((fmt[pos:], None))
    elements = [(t.replace("%%", "%"), m) for t, m in elements]
    items = []
    for v in args:
        v = _plain(v)
        if isinstance(v, str):
            items.append(v if v else _EMPTY)
        elif isinstance(v, (Cell, Struct, Handle)) or hasattr(v, "get_field"):
            raise MatlabError("sprintf: wrong type argument")
        else:
            a = arrn(v)
            items.append(a.ravel(order="F").astype(float) if a.size else _EMPTY)
    only_s = len(elements) == 2 and elements[0][0] == "" and elements[1][0] == "" and \
        elements[0][1].group(0) == "%s"
    ai, ei = 0, 0

    def take(conv):
        nonlocal ai, ei
        it = items[ai]
        if it is _EMPTY:
            ai += 1
            return _EMPTY
        if isinstance(it, str):
            if conv == "s":
                v = it[ei:]
                ai, ei = ai + 1, 0
                return v
            v = it[ei]
        else:
            v = it[ei]
            if conv == "s" and octave:          # the run of character codes from here is consumed by one %s
                stop = ei
                while stop < len(it) and it[stop] == np.floor(it[stop]) and 0 <= it[stop] <= 255:
                    stop += 1
                if stop > ei:
                    v = "".join(chr(int(c)) for c in it[ei:stop])
                    ei = stop
                    if ei >= len(it):
                        ai, ei = ai + 1, 0
                    return v
            if conv == "s" and not only_s and it.size - ei > 1 and v == int(v) and 0 <= v < 256 \
                    and it[ei + 1] == int(it[ei + 1]) and 0 <= it[ei + 1] < 256:
                raise Unsupported("sprintf: %s of a numeric array (MATLAB formats one element per %s, Octave a run of characters)")
        ei += 1
        if ei >= len(it):
            ai, ei = ai + 1, 0
        return v

    out = []
    if all(m is None for _, m in elements):
        return "".join(t for t, _ in elements)
    while True:
        for text, m in elements:
            out.append(text)
            if m is None:
                continue
            if ai >= len(items):
                return "".join(out)
            flags, width = m.group(1), int(m.group(2) or 0)
            prec = None if m.group(3) is None else int(m.group(3) or 0)
            conv = m.group(5)
            v = take(conv)
            if v is _EMPTY:
                out.append(_pad("", flags, width, False) if conv in "sc" else "")
            elif isinstance(v, str):
                if conv in "sc":
                    t = v if prec is None or conv == "c" else v[:prec]
                    out.append(_pad(t, flags, width, False))
                else:
                    out.append(_fmt_num(flags, width, prec, conv, float(ord(v)), octave))
            else:
                out.append(_fmt_num(flags, width, prec, conv, float(v), octave))
        if ai >= len(items):
            return "".join(out)


def _shortg(x):
    s = "%.5g" % x if x == x and not math.isinf(x) else ("NaN" if x != x else ("Inf" if x > 0 else "-Inf"))
    return s


@bi("num2str")
def _b_num2str(I, a, nout):
    _nargs(a, 1, 2, "num2str")
    return _num2str(a[0], a[1] if len(a) == 2 else None)


@bi("sprintf")
def _b_sprintf(I, a, nout):
    if not a:
        raise MatlabError("sprintf: format missing")
    return _sprintf(_str(a[0], "sprintf"), a[1:], octave=getattr(I, "isoctave", ISOCTAVE))


@bi("mat2str")
def _mat2str(I, a, nout):
    x = arr(a[0])
    prec = as_index_int(a[1]) if len(a) > 1 else 15

    def one(v):
        if isinstance(v, (bool, np.bool_)):
            return "true" if v else "false"
        return _cfmt(f"%.{prec}g", float(v))
    if x.size == 1:
        return one(x.flat[0])
    return "[" + ";".join(" ".join(one(v) for v in row) for row in x) + "]"


@bi("char")
def _char(I, a, nout):
    if not a:
        return ""                           # Octave: char() is the empty char (0x0)
    if len(a) == 1 and isinstance(a[0], str):
        return a[0]
    if len(a) == 1 and isinstance(a[0], Cell) and len(a[0].items) == 1 and isinstance(a[0].items[0], str):
        return a[0].items[0]
    if len(a) == 1 and is_num(a[0]):
        x = arr(a[0])
        if x.shape[0] <= 1:
            return "".join(chr(as_index_int(v)) for v in x.ravel())
    raise Unsupported("char matrices")


@bi("strsplit")
def _strsplit(I, a, nout):
    if nout > 1:
        raise Unsupported("strsplit with two outputs")
    s = _str(a[0], "strsplit")
    rest = list(a[1:])
    if rest and not isinstance(rest[0], (np.bool_, bool)) and not (isinstance(rest[0], np.ndarray) and rest[0].dtype == bool):
        d = rest.pop(0)
    else:
        d = Cell([" ", "\f", "\n", "\r", "\t", "\v"])
    collapse = True
    if rest and (isinstance(rest[0], (np.bool_, bool)) or (isinstance(rest[0], np.ndarray) and rest[0].dtype == bool)):
        collapse = truth(rest.pop(0))
    if len(rest) % 2:
        raise MatlabError("strsplit: invalid arguments")
    for k, v in zip(rest[::2], rest[1::2]):
        k = _str(k, "strsplit").lower()
        if k == "collapsedelimiters":
            collapse = truth(v)
        elif k == "delimitertype" and isinstance(v, str) and "simple".startswith(v.lower()) and v:
            pass
        elif k == "delimitertype":
            raise Unsupported("strsplit with regular-expression delimiters")
        else:
            raise MatlabError(f"strsplit: invalid parameter name, '{k}'")
    dels = d.items if isinstance(d, Cell) else [d]
    dels = [re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(0)), _str(x, "strsplit")) for x in dels]
    if not s:
        return Cell([s])
    if not dels or any(x == "" for x in dels):
        raise Unsupported("strsplit with an empty delimiter")
    pat = "|".join(re.escape(x) for x in dels)
    if collapse:
        pat = f"(?:{pat})+"
    return Cell(re.split(pat, s))


@bi("strjoin")
def _strjoin(I, a, nout):
    if not isinstance(a[0], Cell):
        raise MatlabError("strjoin: a cell array is required")
    d = _str(a[1], "strjoin") if len(a) > 1 else " "
    d = re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(0)), d)
    return d.join(_str(x, "strjoin") for x in a[0].items)


@bi("strfind")
def _strfind(I, a, nout):
    s, p = _str(a[0], "strfind"), _str(a[1], "strfind")
    k = [i + 1.0 for i in range(len(s) - len(p) + 1) if s.startswith(p, i)] if p else []
    return ret(np.array([k])) if k else np.zeros((0, 0))


BUILTINS["contains"] = lambda I, a, nout: np.bool_(_str(a[1], "contains") in _str(a[0], "contains"))
BUILTINS["startsWith"] = lambda I, a, nout: np.bool_(_str(a[0], "startsWith").startswith(_str(a[1], "startsWith")))
BUILTINS["endsWith"] = lambda I, a, nout: np.bool_(_str(a[0], "endsWith").endswith(_str(a[1], "endsWith")))


@bi("strmatch")
def _strmatch(I, a, nout):
    _nargs(a, 2, 3, "strmatch")
    s = _str(a[0], "strmatch")
    exact = len(a) == 3 and a[2] == "exact"
    if isinstance(a[1], Cell):
        cands = a[1].items
    elif isinstance(a[1], str):
        cands = [a[1]]
    else:
        raise Unsupported("strmatch on a char matrix")
    k = [i + 1.0 for i, c in enumerate(cands) if isinstance(c, str) and (c == s if exact else c.startswith(s))]
    return ret(np.array(k).reshape(-1, 1)) if k else np.zeros((0, 1))


@bi("ismember")
def _ismember(I, a, nout):
    _nargs(a, 2, 2, "ismember")
    x, s = a
    if isinstance(x, str) and isinstance(s, Cell):
        hit = [i + 1.0 for i, c in enumerate(s.items) if c == x]
        return [np.bool_(bool(hit)), _F(hit[0] if hit else 0)][:max(nout, 1)] if nout > 1 else np.bool_(bool(hit))
    if isinstance(x, str) and isinstance(s, str):
        return np.bool_(x == s) if len(x) != 1 else np.bool_(x in s)
    if isinstance(x, Cell) and isinstance(s, str):           # validsetinputs.m: a char set is the cell {s}
        s = Cell([s], (1, 1))
    if isinstance(x, Cell) and isinstance(s, Cell):
        if nout > 1:
            if len(set(s.items)) != len(s.items):
                raise Unsupported("ismember with two outputs and repeated names in the set")
            ix = np.array([s.items.index(c) + 1.0 if c in s.items else 0.0 for c in x.items]).reshape(x.shape, order="F")
            return [ret(ix > 0), ret(ix)]
        return ret(np.array([c in s.items for c in x.items], bool).reshape(x.shape, order="F"))
    if is_num(x) and is_num(s):
        if nout > 1:
            raise Unsupported("ismember with two outputs")
        return ret(np.isin(farr(x), farr(s)))
    raise Unsupported("ismember on these arguments")


@bi("varlist_indices")
def _varlist_indices(I, a, nout):
    """Dynare's matlab/varlist_indices.m: positions of the names ``sublist`` in the cell ``list``
    (duplicates counted once; an unknown name is an error unless the third argument is true)."""
    _nargs(a, 2, 3, "varlist_indices")
    sub, lst = a[0], a[1]
    if isinstance(sub, str):
        names = [sub] if sub else []
    elif isinstance(sub, Cell) and all(isinstance(c, str) for c in sub.items):
        names = list(sub.items)
    else:
        raise Unsupported("varlist_indices on a char matrix or a non-text list")
    if not isinstance(lst, Cell) or not all(isinstance(c, str) for c in lst.items):
        raise Unsupported("varlist_indices: the list is not a cell array of names")
    nocheck = len(a) == 3 and truth(a[2])
    pos = [lst.items.index(n) + 1 if n in lst.items else 0 for n in names]
    missing = [n for n, p in zip(names, pos) if p == 0]
    if missing and not nocheck:
        raise MatlabError("The following symbols are not endogenous variables: " + " ".join(missing))
    first, seen = [], set()
    for k, p in enumerate(pos):                      # unique(i_var, 'first') restricted to present names, in order
        if p and p not in seen:
            seen.add(p)
            first.append(k)
    i_var = np.array([[float(pos[k])] for k in first]).reshape(-1, 1) if first else np.zeros((0, 1))
    out = [ret(i_var) if i_var.size != 1 else _F(i_var[0, 0]), _F(len(first)),
           ret(np.array([[k + 1.0] for k in first]).reshape(-1, 1)) if first else np.zeros((0, 1))]
    return out[:max(nout, 1)] if nout > 1 else out[0]


@bi("cell")
def _cell(I, a, nout):
    r, c = _dims(a)
    return Cell([np.zeros((0, 0))] * (r * c), (r, c))


@bi("struct")
def _struct(I, a, nout):
    if len(a) % 2:
        raise MatlabError("struct: arguments must be field/value pairs")
    if len(a) == 1 and type(a[0]) in (Struct, StructArray):
        return a[0]
    names = [_str(k, "struct") for k in a[::2]]
    vals = list(a[1::2])
    shape = None
    for v in vals:
        if isinstance(v, Cell) and v.shape != (1, 1):
            if shape is None:
                shape = tuple(v.shape)
            elif shape != tuple(v.shape):
                raise MatlabError("struct: dimensions of parameter 2 do not match those of parameter %d" % (2 * (vals.index(v)) + 2))
    if shape is None:
        s = Struct()
        for k, v in zip(names, vals):
            s[k] = v.items[0] if isinstance(v, Cell) else v
        return s
    if len(shape) != 2:
        raise Unsupported("struct arrays with more than two dimensions")
    n = shape[0] * shape[1]
    elems = []
    for q in range(n):
        e = Struct()
        for k, v in zip(names, vals):
            e[k] = (v.items[q] if v.shape != (1, 1) else v.items[0]) if isinstance(v, Cell) else v
        elems.append(e)
    return struct_array(shape, elems, list(dict.fromkeys(names)))


@bi("fieldnames")
def _fieldnames(I, a, nout):
    if hasattr(a[0], "field_names"):
        names = a[0].field_names()
    elif isinstance(a[0], Struct):
        names = list(a[0])
    elif type(a[0]) is StructArray:
        names = list(a[0].fields)
    else:
        raise MatlabError("fieldnames: a struct is required")
    return Cell(names, (len(names), 1))


@bi("struct2array")
def _struct2array(I, a, nout):
    """matlab/missing/struct2array/struct2array.m: the fields' values, each as a column (vec), stacked."""
    _nargs(a, 1, 1, "struct2array")
    if not isinstance(a[0], Struct):
        raise MatlabError("struct2array:: Argument has to be a structure!")
    cols = []
    for v in a[0].values():
        x = np.asarray(farr(v), float) if not isinstance(v, (str, Cell, Struct)) else None
        if x is None:
            raise Unsupported("struct2array of a struct with fields that are not numeric")
        cols.append(x.ravel(order="F").reshape(-1, 1))
    return ret(np.vstack(cols)) if cols else np.zeros((0, 0))


@bi("isfield")
def _isfield(I, a, nout):
    _nargs(a, 2, 2, "isfield")
    s, f = a

    def one(name):
        if hasattr(s, "has_field"):
            return s.has_field(name)
        if type(s) is StructArray:
            return isinstance(name, str) and name in s.fields
        return isinstance(s, Struct) and isinstance(name, str) and name in s
    if isinstance(f, Cell):
        return ret(np.array([one(x) for x in f.items], bool).reshape(f.shape, order="F"))
    return np.bool_(one(f))


@bi("rmfield")
def _rmfield(I, a, nout):
    if type(a[0]) is StructArray:
        sh, elems, fields = a[0].shape, a[0].elems, list(a[0].fields)
        for name in (a[1].items if isinstance(a[1], Cell) else [a[1]]):
            if name not in fields:
                raise MatlabError(f"rmfield: structure does not contain remove field {name}")
            fields.remove(name)
        return StructArray(sh, [Struct((f, e[f]) for f in fields) for e in elems], fields)
    if not isinstance(a[0], Struct):
        raise Unsupported("rmfield on this value")
    s = a[0].clone()
    for name in (a[1].items if isinstance(a[1], Cell) else [a[1]]):
        if name not in s:
            raise MatlabError(f"rmfield: no field named {name!r}")
        del s[name]
    return s


@bi("getfield")
def _getfield(I, a, nout):
    _nargs(a, 2, 2, "getfield")
    return I.getfield(a[0], _str(a[1], "getfield"))


@bi("setfield")
def _setfield(I, a, nout):
    _nargs(a, 3, 3, "setfield")
    if not isinstance(a[0], Struct):
        raise Unsupported("setfield on this value")
    s = a[0].clone()
    s[_str(a[1], "setfield")] = a[2]
    return s


@bi("deal")
def _deal(I, a, nout):
    if len(a) == 1:
        return [a[0]] * max(nout, 1)
    if len(a) != max(nout, 1):
        raise MatlabError("deal: number of inputs and outputs must match")
    return list(a)


# ---------------------------------------------------------------------- printing
#: the functions that print while pydyn.dynare() runs a file (:attr:`Interpreter.printing`); while loading and in
#: steady-state files and the helper functions the solvers call, nothing is printed (their calls are not Dynare's)
PRINT_FUNCS = frozenset(("disp", "display", "fprintf", "printf", "fdisp", "dprintf", "skipline", "warning", "format"))


def _emit(text, fid=1, I=None):
    if fid > 2:                          # a file of the .mod file's fopen
        ent = I.res._open_files()[fid]
        ent["text"] += text
        I.res._flush_file(ent)
    elif fid == 2:
        sys.stdout.flush()
        sys.stderr.write(text)
        sys.stderr.flush()
    else:
        sys.stdout.write(text)


def _stream(I, v, who):
    n = scalar(v, "stream number")
    if n not in (1, 2) and n not in getattr(getattr(I, "res", None), "_open_files", dict)():
        raise MatlabError(f"{who}: invalid stream number = {n:g}")
    return int(n)


def _disp_text(I, v):
    """What ``disp(v)`` prints (pydyn.mldisp: Octave 8.4's formats)."""
    if hasattr(v, "snapshot"):
        v = v.snapshot()
    if isinstance(v, str):
        return v + "\n"
    if isinstance(v, Cell):
        if len(v.shape) == 2 and all(isinstance(x, str) for x in v.items):
            return mldisp.disp_cellstr(v.items, v.shape)
        raise Unsupported("disp of a cell array that holds other than text (pydyn prints cell arrays of text only)", "display")
    if isinstance(v, Tainted):
        arr(v)
    if type(v) is IntV and len(v.ml_shape()) == 2:
        text = mldisp.disp_int(v.array())
        if text is not None:
            return text
    if is_num(v) and len(shape_of(v)) == 2:
        a = np.asarray(v if isinstance(v, np.ndarray) else arrn(v))
        if a.dtype.kind in "fb" or a.dtype.kind in "iu":
            return mldisp.disp_numeric(a, long=I.format_long)
    raise Unsupported(f"disp of a {_class(v)} value of this kind (pydyn prints real matrices, logicals, text and cell "
                      "arrays of text)", "display")


def assigns_options(s):
    """Does the assignment ``s`` write into a variable called options_?"""
    for x in s.targets:
        while x is not None and type(x) is not Id:
            x = getattr(x, "base", None)
        if x is not None and x.name == "options_":
            return True
    return False


def echo_text(I, name, v):
    """What Octave shows for ``name = ...`` with no semicolon: a real 2-D number, logical or row of text; None for any other value."""
    if hasattr(v, "snapshot"):
        v = v.snapshot()
    if isinstance(v, str):
        return None if "\n" in v else f"{name} = {v}\n"
    if type(v) is IntV and len(v.ml_shape()) == 2:
        text = mldisp.disp_int(v.array())
        if text is None:
            return None
        one = v.array().size <= 1 or 0 in v.ml_shape()
        return f"{name} = {text}" if one else f"{name} =\n\n{text}\n"
    if isinstance(v, (Tainted, Cell)) or not is_num(v) or len(shape_of(v)) != 2:
        return None
    a = np.asarray(v if isinstance(v, np.ndarray) else arrn(v))
    if a.dtype != np.float64 and a.dtype != bool:
        return None
    text = mldisp.disp_numeric(a, long=I.format_long)
    return f"{name} = {text}" if a.size <= 1 or 0 in a.shape else f"{name} =\n\n{text}\n"


def _warning(I, vals):
    """warning(...): state ('off'/'on', for all or one identifier) and the message on the error stream, as Octave."""
    if not vals or not isinstance(vals[0], str):
        raise Unsupported("warning with other than text first (e.g. a warning-state struct)", "display")
    first = vals[0]
    if first in ("off", "on", "error", "query"):
        if first in ("error", "query") or len(vals) > 2 or not all(isinstance(x, str) for x in vals):
            raise Unsupported(f"warning('{first}', ...): only switching warnings off and on is supported", "display")
        ident = vals[1] if len(vals) > 1 else "all"
        if ident == "all":
            I.warn_all, I.warn_ids = first == "on", {}
        else:
            I.warn_ids[ident] = first == "on"
        return
    ident = ""
    if _ERR_ID_RE.fullmatch(first):
        if len(vals) == 1:
            msg = f"call to warning with message identifier '{first}' requires message"
        else:
            ident = first
            if not isinstance(vals[1], str):
                raise Unsupported("warning with a non-char message", "display")
            msg = _sprintf(vals[1], vals[2:], True)
    else:
        msg = first if len(vals) == 1 else _sprintf(first, vals[1:], True)
    if msg and I.warn_ids.get(ident, I.warn_all):
        _emit("warning: " + (msg[:-1] if msg.endswith("\n") else msg) + "\n", 2)


def dq_value(text):
    """The value of a double-quoted string of Octave: its backslash escapes are processed."""
    return re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(0)), text)


BUILTINS["stdout"] = lambda I, a, nout: (_nargs(a, 0, 0, "stdout"), _F(1))[1]
BUILTINS["stderr"] = lambda I, a, nout: (_nargs(a, 0, 0, "stderr"), _F(2))[1]


def print_call(I, name, vals):
    """One call of a printing function with the values of its arguments."""
    if any(isinstance(v, Clock) for v in vals):
        warnings.warn(f"MATLAB code in the .mod file: {name} of an elapsed time (toc) is not printed by pydyn")
        return
    if name == "disp":
        _nargs(vals, 1, 1, "disp")
        _emit(_disp_text(I, vals[0]))
    elif name == "fdisp":
        _nargs(vals, 2, 2, "fdisp")
        _emit(_disp_text(I, vals[1]), _stream(I, vals[0], "fdisp"), I)
    elif name in ("fprintf", "printf"):
        fid = 1
        if name == "fprintf" and vals and not isinstance(vals[0], str):
            if len(vals) == 1:
                raise MatlabError("Invalid call to fprintf")
            fid, vals = _stream(I, vals[0], "fprintf"), vals[1:]
        if not vals or not isinstance(vals[0], str):
            raise MatlabError(f"{name}: format TEMPLATE must be a string")
        _emit(_sprintf(vals[0], vals[1:], True), fid, I)
    elif name == "dprintf":
        if not vals or not isinstance(vals[0], str):
            raise MatlabError("dprintf: the format must be a string")
        _emit(_sprintf(vals[0], vals[1:], True) + "\n")
    elif name == "skipline":
        _nargs(vals, 0, 2, "skipline")
        n = int(scalar(vals[0])) if vals else 1
        _emit("\n" * max(n, 0), _stream(I, vals[1], "skipline") if len(vals) > 1 else 1, I)
    elif name == "warning":
        _warning(I, vals)
    elif name == "format":
        if vals and vals[0] not in ("short", "long") or len(vals) > 1:
            raise Unsupported(f"format {' '.join(map(str, vals))}: only format short and format long are supported", "display")
        I.format_long = bool(vals) and vals[0] == "long"
    else:
        raise Unsupported(f"{name} is not supported (use disp or fprintf)", "display")


# ---------------------------------------------------------------------- display, errors, misc
@lazy("tic")
def _tic(I, argnodes, sc, nout):
    """``t = tic`` is a timer id (the value of the clock): like toc, an elapsed time that a reproducible run cannot know."""
    if argnodes:
        raise MatlabError("Invalid call to tic")
    return [Clock()] if nout > 0 else []


@lazy("disp", "display", "fprintf", "printf", "fdisp", "dprintf", "skipline", "warning", "more", "beep", "fflush",
      "format", "clc", "diary", "echo", "commandwindow", "dbstop", "profile",
      "close", "hold", "drawnow", "pause", "fclose", "dyntable")
def _noop(I, argnodes, sc, nout):
    # nothing is displayed, but the arguments are evaluated: they may call functions with side
    # effects (disp(f(x))) or fail, exactly as in MATLAB
    for a in argnodes:
        if type(a) not in (Str, Num, ColonAll):
            try:
                I.ev_multi(a, sc, 1)
            except Unsupported as e:
                if getattr(e, "kind", None) != "clock":      # an elapsed time may be displayed: nothing is shown here
                    raise
    if nout > 0:
        raise Unsupported("output of a display or timing function", "display")
    return []


PLOT_FUNCS = ("figure plot subplot title legend xlabel ylabel zlabel axis print saveas line bar histogram hist grid box "
              "plot3 surf mesh colorbar suptitle sgtitle xlim ylim annotation text orient hgsave savefig fill area "
              "scatter stairs semilogy semilogx loglog clf set get gca gcf colormap shading dyn_saveas dyn_figure "
              "errorbar patch contour quiver fplot ezplot rplot").split()


@lazy(*PLOT_FUNCS)
def _plot(I, argnodes, sc, nout):
    raise Unsupported("plotting", "plot")


FILE_FUNCS = ("save fopen fread fwrite fgetl fgets fscanf textscan importdata xlsread xlswrite csvread csvwrite "
              "dlmread dlmwrite readtable writetable readmatrix writematrix delete copyfile movefile mkdir rmdir "
              "cd dir ls system unix dos exist_file "
              "datatomfile matfile which websave urlread unzip zip tempdir tempname getenv setenv "
              "open winopen edit type input keyboard dbstack mfilename genpath path userpath").split()


def _file_refusal(fname):
    def _file(I, argnodes, sc, nout):
        raise Unsupported(f"{fname}: file-system, shell or interactive functions are not available", "file")
    return _file


for _fname in FILE_FUNCS:
    LAZY[_fname] = _file_refusal(_fname)


@bi("corr")
def _corr(I, a, nout):
    """Octave's corr(x[, y]): correlation coefficients between the columns of x (and of y); row vectors are columns."""
    _nargs(a, 1, 2, "corr")
    mats = []
    for v in a:
        if isinstance(v, str) or not isinstance(v, (np.ndarray, np.floating, float, int, np.bool_, bool)):
            if isinstance(v, str):
                raise MatlabError("cov: X and Y must be numeric matrices or vectors")
            arr(v)
        m = np.array(arr(v), float)
        if m.shape[0] == 1 and m.shape[1] > 1:
            m = m.T
        mats.append(m)
    x = mats[0]
    if x.size == 1:
        return _F(1.0)
    with np.errstate(all="ignore"):
        if len(mats) == 2:
            y = mats[1]
            if y.shape[0] != x.shape[0]:
                raise MatlabError("cov: X and Y must have the same number of observations")
            n = x.shape[0]
            if n == 0:
                return ret(np.full((x.shape[1], y.shape[1]), np.nan))
            xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
            c = xc.T @ yc / max(n - 1, 1)
            sx, sy = np.sqrt((xc ** 2).sum(axis=0) / max(n - 1, 1)), np.sqrt((yc ** 2).sum(axis=0) / max(n - 1, 1))
            r = c / np.outer(sx, sy)
        else:
            n = x.shape[0]
            if n == 0:
                return ret(np.full((x.shape[1], x.shape[1]), np.nan))
            xc = x - x.mean(axis=0)
            c = xc.T @ xc / max(n - 1, 1)
            sd = np.sqrt(np.diag(c))
            r = c / np.outer(sd, sd)
    return _F(r[0, 0]) if r.size == 1 else ret(r)


@bi("addpath")
def _addpath(I, a, nout):
    if nout > 0:
        raise Unsupported("addpath: the output (the previous path) is not available", "file")
    I.add_path(a, remove=False)
    return []


@bi("rmpath")
def _rmpath(I, a, nout):
    if nout > 0:
        raise Unsupported("rmpath: the output is not available", "file")
    I.add_path(a, remove=True)
    return []


@bi("toc")
def _toc(I, a, nout):
    if nout == 0:
        return []
    if nout == 1:
        return [Clock()]
    raise Unsupported("the value depends on the MATLAB installation or the clock", "environment")


@bi("clock", "now", "date", "datestr", "cputime", "etime", "datetime", "version", "ver", "computer",
    "ispc", "isunix", "ismac", "matlab_ver_less_than", "octave_ver_less_than",
    "user_has_octave_package", "matlabroot", "OCTAVE_VERSION", "feature", "gcp", "maxNumCompThreads")
def _env(I, a, nout):
    if nout == 0:
        return []
    raise Unsupported("the value depends on the MATLAB installation or the clock", "environment")


@bi("dynare_version")
def _dynare_version(I, a, nout):
    _nargs(a, 0, 0, "dynare_version")
    return "7.2"                     # the Dynare that pydyn reproduces (M_.dynare_version)


@bi("user_has_matlab_license")
def _user_has_matlab_license(I, a, nout):
    """There is no MATLAB toolbox here, and Dynare run under Octave says so too (license('checkout', ...) is 0 for these names):
    a steady-state file then takes its branch without the toolbox."""
    _nargs(a, 1, 1, "user_has_matlab_license")
    if a[0] not in ("statistics_toolbox", "optimization_toolbox", "GADS_Toolbox", "control_toolbox"):
        raise Unsupported("user_has_matlab_license of this toolbox", "environment")
    return np.bool_(False)


@bi("isoctave")
def _isoctave(I, a, nout):
    return np.bool_(getattr(I, "isoctave", ISOCTAVE))


_ERR_ID_RE = re.compile(r"[^%\s:][^%\s]*:[^%\s]*[^%\s:]")


def _error_args(a, what="error"):
    """(message, identifier) of error(...) arguments, as MATLAB and Octave read them: a first argument
    without white space or '%' that contains ':' (not at either end) is an identifier when more
    arguments follow; the message is formatted by sprintf only when there is more than one argument."""
    if not a or not isinstance(a[0], str):
        raise Unsupported(f"{what} with a non-char first argument")
    ident = ""
    if _ERR_ID_RE.fullmatch(a[0]):
        if len(a) == 1:
            raise Unsupported(f"{what} with only a message identifier (MATLAB and Octave give different messages)")
        ident, a = a[0], a[1:]
        if not isinstance(a[0], str):
            raise Unsupported(f"{what} with a non-char message")
        msg = _sprintf(a[0], a[1:])
    elif len(a) == 1:
        msg = a[0]
    else:
        msg = _sprintf(a[0], a[1:])
    return msg, ident


@bi("error")
def _error(I, a, nout):
    if not a:
        raise MatlabError("Invalid call to error")
    if isinstance(a[0], Struct):
        e = a[0]
        msg, ident = e.get("message", ""), e.get("identifier", "")
        if not isinstance(msg, str) or not isinstance(ident, str):
            raise Unsupported("error(struct) with non-char fields")
        if msg == "":
            return []                       # MATLAB and Octave: an empty message raises nothing
        raise MatlabError(msg, ident)
    msg, ident = _error_args(a)
    if msg.endswith("\n") and len(a) > 1:
        msg = msg[:-1]                      # a trailing newline is not part of the message
    raise MatlabError(msg, ident)


@bi("rethrow")
def _rethrow(I, a, nout):
    _nargs(a, 1, 1, "rethrow")
    e = a[0]
    if not isinstance(e, Struct) or not isinstance(e.get("message"), str) or not isinstance(e.get("identifier", ""), str):
        raise Unsupported("rethrow of a value that is not an error structure")
    raise MatlabError(e["message"], e.get("identifier", ""))


@bi("assert")
def _assert(I, a, nout):
    if not a:
        raise MatlabError("Invalid call to assert")
    cond = a[0]
    if len(a) >= 2:
        if not isinstance(a[1], str):
            raise Unsupported("assert(observed, expected, tol) form")
        if _class(cond) != "logical":
            # Octave compares cond with the string (always an error); MATLAB tests cond
            raise Unsupported("assert(cond, message) with a condition that is not logical (MATLAB and Octave differ)")
    if isinstance(cond, (str, Cell, Struct, Handle)) or hasattr(cond, "get_field"):
        raise Unsupported("assert of a non-numeric condition")
    c = arr(cond)
    if c.size == 0 or not bool(np.all(c != 0)):
        if len(a) == 1:
            raise MatlabError("assertion failed")
        msg, ident = _error_args(a[1:], "assert")
        raise MatlabError(msg, ident)
    return []


@bi("exist")
def _exist(I, a, nout):
    name = _str(a[0], "exist")
    kind = a[1] if len(a) > 1 else None
    sc = I.scope_stack[-1]
    if I.has_var(sc, name):
        return _F(1)
    if kind == "var" and not I.open_world:
        return _F(0)
    if kind not in (None, "file", "dir", "var"):
        raise Unsupported(f"exist(name, '{kind}') depends on the MATLAB installation", "environment")
    if kind in (None, "file") and name in getattr(I, "reference_mfiles", ()):
        return _F(2)                    # an m-file of the reference Octave installation (results mode)
    known_fn = name in BUILTINS or name in LAZY or name in I.dir_files()
    if kind in (None, "file", "dir") and I.dir is not None and not name.endswith(".m"):
        has_ext = "/" in name or "." in name
        if has_ext or not known_fn:
            path = _folder_file(I, name, "exist")            # a file or folder name: looked up in the model's folder only
            if path is not None and path.is_dir():
                return _F(7)
            if path is not None and path.is_file() and kind != "dir":
                return _F(2)
            if path is not None or kind == "dir" or has_ext:
                return _F(0)
    if kind in (None, "file") and name in I.dir_files() and name not in BUILTINS and name not in LAZY:
        return _F(2)
    raise Unsupported("exist() for files or functions depends on the MATLAB path", "environment")


@bi("isvarname")
def _isvarname(I, a, nout):
    return np.bool_(isinstance(a[0], str) and bool(re.fullmatch(r"[A-Za-z]\w*", a[0])) and a[0] not in KEYWORDS)


@bi("nargin", "nargout")
def _nargin(I, a, nout):
    raise MatlabError("nargin/nargout used outside a function")


# ---------------------------------------------------------------------- solvers
def _options(a):
    """Options struct of fzero/fsolve as a lower-case dict."""
    if a is None or (isinstance(a, np.ndarray) and a.size == 0):
        return {}
    if isinstance(a, Struct):
        return {k.lower(): v for k, v in a.items()}
    raise MatlabError("solver options must be a struct created by optimset or optimoptions")


#: ``__all_opts__ ()`` of Octave 8.4: the option names ``optimset`` and ``optimget`` know
_ALL_OPTS = ("AutoScaling", "ComplexEqn", "Display", "FinDiffType", "FunValCheck", "GradObj", "Jacobian", "MaxFunEvals", "MaxIter",
             "OutputFcn", "TolFun", "TolX", "TypicalX", "Updating")


def _opt_key(key):
    """``optimset``'s case-insensitive prefix match of an option name: the full name if exactly one matches, else as given
    (Octave warns, and keeps the name, for an unknown or ambiguous one)."""
    hits = [n for n in _ALL_OPTS if n.lower().startswith(key.lower())]
    return hits[0] if len(hits) == 1 and key else key


@bi("optimset", "optimoptions")
def _optimset(I, a, nout):
    s = Struct()
    if len(a) == 1 and a[0] == "fzero":
        # optimset ('fzero') is fzero ('defaults')
        return Struct([("Display", "notify"), ("FunValCheck", "off"), ("MaxFunEvals", _F(math.inf)), ("MaxIter", _F(math.inf)),
                       ("OutputFcn", np.zeros((0, 0))), ("TolX", _F(float(np.finfo(float).eps)))])
    if len(a) == 2 and isinstance(a[0], Struct) and isinstance(a[1], Struct):
        # optimset (old, new): the non-empty fields of new replace those of old
        s.update(a[0])
        for k, v in a[1].items():
            if not (is_num(v) and arr(v).size == 0):
                s[_opt_key(k)] = v
        return s
    if a and isinstance(a[0], Struct):
        s.update(a[0])
        a = a[1:]
    elif a and len(a) % 2 == 1 and (isinstance(a[0], (str, Handle))):
        a = a[1:]                        # optimoptions('fsolve', ...) / optimset('fzero')
    if len(a) % 2:
        raise MatlabError("optimset: arguments must be name/value pairs")
    for k, v in zip(a[::2], a[1::2]):
        s[_opt_key(_str(k, "optimset"))] = v
    return s


def _opt_num(o, *names):
    for n in names:
        v = o.get(n.lower())
        if v is not None and is_num(v) and arr(v).size == 1:
            return float(scalar(v))
    return None


class _SolverNaN(Exception):
    pass


def _callable(I, f):
    if isinstance(f, Handle) or isinstance(f, str):
        if I is None:
            raise MatlabError("a function handle is required")
        return I.callable(f)
    if callable(f):
        return f
    raise MatlabError("a function handle or function name is required")


def _optget(o, name, default=None):
    """``optimget (options, name, default)`` for the full option names: the field of exactly that name, unless empty."""
    v = o.get(name)
    if v is None or (is_num(v) and arr(v).size == 0) or (isinstance(v, str) and v == ""):
        return default
    return v


@bi("conv")
def _conv(I, a, nout):
    """``conv (a, b, shape)`` of Octave 8.4 (conv.m over conv2): the sum runs over the second vector, adding the first times one
    element of the second at a time, which gives Octave's bits."""
    _nargs(a, 2, 3, "conv")
    shape = _str(a[2], "conv").lower() if len(a) > 2 else "full"
    u, v = farr(a[0]), farr(a[1])
    if not all(x.ndim == 2 and min(x.shape) == 1 for x in (u, v)):
        raise MatlabError("conv: both arguments A and B must be vectors")
    if shape not in ("full", "same", "valid"):
        raise MatlabError('conv: SHAPE argument must be "full", "same", or "valid"')
    if np.iscomplexobj(u) or np.iscomplexobj(v):
        raise Unsupported("conv of complex vectors", "function")
    row_u, row_v = u.shape[0] == 1, v.shape[0] == 1
    u, v = u.ravel(order="F").astype(float), v.ravel(order="F").astype(float)
    n, m = u.size, v.size
    y = np.zeros(n + m - 1)
    for j in range(m):
        y[j:j + n] += u * v[j]
    if shape == "full":
        as_row = (n > m and row_u) or (n <= m and row_v)
    else:
        as_row = row_u
        start = (m - 1 + 1) // 2 if shape == "same" else m - 1
        y = y[start:start + (n if shape == "same" else max(n - m + 1, 0))]
    return [ret(y.reshape((1, -1) if as_row else (-1, 1)))]


@bi("fminsearch")
def _fminsearch(I, a, nout):
    """``[x, fval, exitflag, output] = fminsearch (fcn, x0, options, ...)`` of Octave 8.4 (:func:`pydyn.fminsearch.fminsearch`,
    the port mode_compute=7 uses).  Options ``TolX``, ``TolFun``, ``MaxIter``, ``MaxFunEvals``; ``Display`` is accepted and
    nothing is printed; ``FunValCheck`` on and ``OutputFcn`` are refused; other fields are not read, as Octave."""
    from .fminsearch import fminsearch
    if len(a) < 2:
        raise Unsupported("fminsearch with a problem structure", "function")
    f = _callable(I, a[0])
    o = a[2] if len(a) > 2 else Struct()
    if isinstance(o, np.ndarray) and o.size == 0:
        o = Struct()
    if not isinstance(o, Struct):
        raise MatlabError("Invalid call to optimget", "Octave:invalid-fun-call")
    o = Struct((_opt_key(k), v) for k, v in o.items())
    if str(_optget(o, "FunValCheck", "off")).lower() == "on":
        raise Unsupported("fminsearch: FunValCheck = 'on'", "function")
    if _optget(o, "OutputFcn") is not None:
        raise Unsupported("fminsearch: OutputFcn", "function")

    def num(name, default):
        v = _optget(o, name, default)
        return None if v is None else float(scalar(v))
    x0 = farr(a[1])
    shape, extra = x0.shape, list(a[3:])
    if extra and nout > 1:                   # fminsearch.m: fval = feval (fcn, x), without the extra arguments
        raise MatlabError("fminsearch: Octave's fminsearch does not pass the extra arguments to fcn when it computes fval "
                          "(its second output); put them into an anonymous function")

    def fcn(x):
        v = arr(f(ret(np.asarray(x, float).reshape(shape, order="F")), *extra))
        if v.size != 1:
            raise Unsupported("fminsearch of a function whose value is not a scalar", "function")
        return np.real(v.ravel()[0])
    x, fval, flag, out = fminsearch(fcn, x0.ravel(order="F"), tol_x=num("TolX", 1e-4), tol_f=num("TolFun", 1e-4),
                                    max_fun_evals=num("MaxFunEvals", None), max_iter=num("MaxIter", None))
    output = Struct(iterations=_F(out["iterations"]), funcCount=_F(out["funcCount"]), algorithm=out["algorithm"],
                    message=out["message"])
    return [ret(x.reshape(shape, order="F")), _F(fval), _F(flag), output][:max(nout, 1)]


@bi("integral", "quadcc", "quad", "quadgk", "quadl", "quadv")
def _integral(I, a, nout):
    raise Unsupported("numerical integration (integral, quad*) is not ported: Octave's integral runs its adaptive rule quadcc. "
                      "For a steady state, write the file's function in Python (steady_state_fn=..., with scipy.integrate)",
                      "function")


@bi("fzero")
def _fzero(I, a, nout):
    """``[x, fval, info, output] = fzero (fcn, x0, options)`` of Octave 8.4: :func:`pydyn.fzero.fzero`, the port of its
    ``fzero.m`` (Alefeld, Potra and Shi), so the bracketing search from a scalar start, the iterates, ``info`` and the counts
    are Octave's.  Options: ``TolX``, ``MaxIter``, ``MaxFunEvals``, ``FunValCheck``, ``OutputFcn`` (a function handle, called as
    ``outfcn (x, optv, "iter")``) as Octave reads them (``optimset`` names, exact case); ``Display`` is accepted and nothing is
    printed (the interpreter prints nothing of ``disp``/``printf`` either).  Refused, not approximated: a function value that
    is not a scalar (without ``FunValCheck``, Octave compares whole vectors) and a complex or undefined value that the
    interpreter cannot represent."""
    from .fzero import fzero, FzeroError
    _nargs(a, 2, 3, "fzero")
    f = _callable(I, a[0])
    o = a[2] if len(a) > 2 else Struct()
    if not isinstance(o, Struct):
        raise MatlabError("Invalid call to optimget", "Octave:invalid-fun-call")

    def num(name, default):
        v = _optget(o, name, default)
        if not is_num(v) or arr(v).size != 1:
            raise Unsupported(f"fzero: option {name} that is not a numeric scalar")
        return float(scalar(v))

    tolx = num("TolX", float(np.finfo(float).eps))
    maxiter = num("MaxIter", math.inf)
    maxfev = num("MaxFunEvals", math.inf)
    funvalchk = str(_optget(o, "FunValCheck", "off")).lower() == "on" if isinstance(_optget(o, "FunValCheck", "off"), str) else False
    disp = _optget(o, "Display", "notify")
    displev = {"iter": 1, "final": 2, "notify": 3}.get(disp, 0) if isinstance(disp, str) else 0
    outfcn = _optget(o, "OutputFcn")
    if outfcn is not None:
        if not isinstance(outfcn, Handle) and not callable(outfcn):
            raise Unsupported("fzero: OutputFcn that is not a function handle")
        of = _callable(I, outfcn)

        def outfcn(x, optv, what, of=of):
            s = Struct([("funccount", _F(optv["funccount"])), ("fval", _F(optv["fval"])), ("iteration", _F(optv["iteration"]))])
            return truth(of(_F(x), s, what))

    def F(x):
        try:
            v = f(_F(x))
        except (FloatingPointError, Unsupported) as exc:
            if isinstance(exc, Unsupported) and exc.kind != "complex":
                raise
            raise Unsupported("fzero: a complex or undefined value of the function (not representable here)") from None
        if not is_num(v):
            raise MatlabError("fzero: the function must return a number")
        v = arrn(v)
        if np.iscomplexobj(v):
            if funvalchk:
                raise MatlabError("fzero: non-real value encountered", "Octave:fzero:notreal")
            raise Unsupported("fzero: a complex value of the function")
        if funvalchk:
            if v.size == 0:
                raise MatlabError("index (_,1): out of bound; value 1 out of bound 0", "Octave:index-out-of-bounds")
            r = float(v.ravel(order="F")[0])
            if r != r:
                raise MatlabError("fzero: NaN value encountered", "Octave:fzero:isnan")
            return r
        if v.size != 1:
            raise Unsupported("fzero: a function value that is not a scalar (Octave's fzero.m compares the whole vector)")
        return float(v.ravel()[0])

    x0 = farr(a[1])
    if x0.size == 0:
        raise MatlabError(f"x0(1): out of bound 0 (dimensions are {x0.shape[0]}x{x0.shape[1]})", "Octave:index-out-of-bounds")
    x0 = x0.ravel(order="F")
    try:
        x, fval, info, output = fzero(F, [float(v) for v in x0[:2]] if x0.size else [], tolx=tolx, maxiter=maxiter,
                                      maxfev=maxfev, outfcn=outfcn, displev=displev)
    except FzeroError as exc:
        raise MatlabError(str(exc), exc.identifier) from None
    out = Struct([("iterations", _F(output["iterations"])), ("funcCount", _F(output["funcCount"])),
                  ("algorithm", output["algorithm"]), ("bracketx", np.array([output["bracketx"]], float)),
                  ("brackety", np.array([output["brackety"]], float))])
    return [_F(x), _F(fval), _F(info), out][:max(nout, 1)] if nout > 1 else _F(x)


def _vector_fun(I, fh, shape, extra=(), finite=True):
    f = _callable(I, fh)

    def F(v):
        x = ret(np.asarray(v, float).reshape(shape, order="F"))
        try:
            out = farr(f(x, *extra)).ravel(order="F")
        except FloatingPointError:
            raise _SolverNaN from None
        except Unsupported as exc:
            if exc.kind != "complex":
                raise
            raise _SolverNaN from None
        if finite and not np.all(np.isfinite(out)):
            raise _SolverNaN
        return out
    return F


def _root(F, x0):
    """Solve F(x) = 0 from x0; returns (x, f, converged)."""
    sol = optimize.root(F, x0, method="hybr", tol=1e-14)
    x = sol.x
    f = F(x)
    for _ in range(3):                    # polish: hybr can stop a little early
        if np.max(np.abs(f)) < 1e-13 or x.size != f.size:
            break
        try:
            alt = optimize.root(F, x, method="hybr", tol=1e-15)
        except _SolverNaN:
            break
        fa = F(alt.x)
        if np.max(np.abs(fa)) >= np.max(np.abs(f)):
            break
        x, f = alt.x, fa
    return x, f


@bi("fsolve")
def _fsolve(I, a, nout):
    """``[x, fval, info, output, fjac] = fsolve (fcn, x0, options)`` of Octave 8.4: :func:`pydyn.fsolve.fsolve`, the port of its
    ``fsolve.m`` (trust-region dogleg with ``__fdjac__`` finite differences, ``Jacobian='on'`` with the user's second output,
    ``TolX``, ``TolFun``, ``MaxIter``, ``MaxFunEvals``, ``FinDiffType``, ``TypicalX``, ``AutoScaling``, ``FunValCheck``), so the
    iterates, ``info`` and the counts are Octave's.  Refused, not approximated: non-square systems (Octave's Gauss-Newton on a
    rectangular Jacobian), ``Updating``/``ComplexEqn`` on, ``OutputFcn``, options the port does not know (the MATLAB names
    ``FunctionTolerance`` etc. are not options of Octave 8.4's fsolve either), a complex or undefined value of the function."""
    from .fsolve import fsolve, fsolve_kwargs, FsolveOptionError
    _nargs(a, 2, 3, "fsolve")
    opts = _options(a[2] if len(a) > 2 else None)
    try:
        kw = fsolve_kwargs(opts, dict(max_iter=400, max_fun_evals=None, tol_fun=1e-6, tol_x=1e-6, jacobian=False), "fsolve")
    except FsolveOptionError as exc:
        raise Unsupported(str(exc)) from None
    x0 = farr(a[1])
    shape = x0.shape
    f = _callable(I, a[0])
    ref = {}

    def fcn(v, jac):
        xv = ret(np.asarray(v, float).reshape(shape, order="F"))
        try:
            if jac:
                if I is None or not isinstance(a[0], Handle):
                    raise Unsupported("fsolve with Jacobian='on' needs the interpreter (a function returning [f, J])")
                r = I.call_handle(a[0], [xv], 2)
                ref["fshape"] = farr(r[0]).shape
                return farr(r[0]).ravel(order="F"), farr(r[1])
            out = farr(f(xv))
        except FloatingPointError:
            raise Unsupported("fsolve: the function returned a complex or undefined value") from None
        except Unsupported as exc:
            if exc.kind == "complex":
                norm = getattr(getattr(I.host, "res", None), "complex_trial_norm", None) if I is not None and not jac else None
                out = norm(a[0], v) if norm is not None else None
                if out is not None:
                    return out
                raise Unsupported("fsolve: the function returned a complex value (ComplexEqn is not supported)") from None
            raise
        ref.setdefault("fshape", out.shape)
        if out.size != x0.size:
            raise Unsupported("fsolve for a non-square system (Octave solves it by Gauss-Newton on a rectangular Jacobian; "
                              "not ported)")
        return out.ravel(order="F")
    x, fval, info, fjac, output = fsolve(fcn, x0.ravel(order="F"), **kw)
    out_s = Struct()
    out_s["iterations"] = _F(output["iterations"])
    out_s["successful"] = _F(output["successful"])
    out_s["funcCount"] = _F(output["funcCount"])
    fj = np.zeros((0, 0)) if fjac is None else np.asarray(fjac, float)
    out = [ret(np.asarray(x, float).reshape(shape, order="F")), ret(np.asarray(fval, float).reshape(ref["fshape"], order="F")),
           _F(info), out_s, ret(fj)]
    return out[:max(nout, 1)] if nout > 1 else out[0]


@bi("getPowerDeriv")
def _get_power_deriv(I, a, nout):
    """matlab/getPowerDeriv.m: the k-th derivative of x^p (0 where x is within 1e-12 of 0, p a non-negative integer and k > p)."""
    if len(a) != 3:
        raise MatlabError("getPowerDeriv: three arguments are required")
    x, p, k = (float(scalar(v)) for v in a)
    if abs(x) < 1e-12 and p >= 0 and k > p and abs(p - round(p)) < 1e-12:
        return _F(0.0)
    with np.errstate(all="ignore"):
        dxp = _F(x) ** _F(p - k)
        for _ in range(int(k)):
            dxp = dxp * p
            p = p - 1
    return _F(dxp)


@bi("csolve")
def _csolve(I, a, nout):
    """Dynare's csolve(FUN, x, gradfun, crit, itmax, varargin) -> [x, rc]: ``pydyn.csolve`` is a port of ``csolve.m`` (Newton steps
    with a backtracking line search on sum(abs(f)); ``gradfun`` empty: the numerical Jacobian with delta = 1e-6); its random search
    draws from the interpreter's Octave normal stream, as ``randn`` does in Dynare."""
    from . import csolve as _cs
    if len(a) < 5:
        raise MatlabError("csolve: five arguments are required")
    x0 = farr(a[1])
    crit = float(scalar(a[3]))
    itmax = float(scalar(a[4]))
    F = _vector_fun(I, a[0], x0.shape, tuple(a[5:]), finite=False)       # csolve.m goes on with NaN residuals
    G = None
    if not (isinstance(a[2], np.ndarray) and a[2].size == 0) and a[2] is not None:
        gf = _callable(I, a[2])
        extra = tuple(a[5:])

        def G(v):
            r = I.call_handle(a[2], [ret(np.asarray(v, float).reshape(x0.shape, order="F")), *extra], 2) \
                if isinstance(a[2], Handle) else gf(ret(np.asarray(v, float).reshape(x0.shape, order="F")), *extra)
            return farr(r[0]).ravel(order="F"), farr(r[1])
    try:
        x, rc = _cs.csolve(F, x0.ravel(order="F"), G, crit, itmax, randn=lambda k: _draw(I.get_rng(), "n", k, "randn"))
    except _SolverNaN:
        x, rc = x0.ravel(order="F"), 4
    out = [ret(x.reshape(x0.shape, order="F")), _F(rc)]
    return out[:max(nout, 1)] if nout > 1 else out[0]


@bi("feval")
def _feval(I, a, nout):
    if not a:
        raise MatlabError("feval: function missing")
    if isinstance(a[0], Handle):
        return I.call_handle(a[0], list(a[1:]), nout)
    name = _str(a[0], "feval")
    if re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+", name):
        f = I.package_function(name, I.scope_stack[-1])      # feval('<model>.trend_component_ar_a0', ...)
        if f is not None:
            r = f(list(a[1:]), nout)
            return r if type(r) is list else ([] if r is None else [r])
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise Unsupported(f"feval of {name!r}", "function")
    return I.call(name, list(a[1:]), nout, I.scope_stack[-1])


@bi("str2func")
def _str2func(I, a, nout):
    s = _str(a[0], "str2func").strip()
    if re.fullmatch(r"[A-Za-z_]\w*", s):
        return Handle(I, name=s, files=I.scope_stack[-1].funcs)
    body, _ = parse(s)
    if len(body) == 1 and isinstance(body[0], ExprStmt) and isinstance(body[0].e, AnonFunc):
        return I.ev(body[0].e, Scope())
    raise MatlabError("str2func: invalid function string")


@bi("func2str")
def _func2str(I, a, nout):
    if isinstance(a[0], Handle) and a[0].name:
        return a[0].name
    raise Unsupported("func2str of an anonymous function")


_EVAL_CACHE = {}       # parsed eval strings (steady-state files evaluate the same strings at every call)


@bi("eval")
def _eval(I, a, nout):
    _nargs(a, 1, 2, "eval")
    code = a[0]
    if isinstance(code, Tainted) or not isinstance(code, str):
        raise Unsupported("eval of a string that cannot be determined", "eval")
    sc = I.scope_stack[-1]
    cached = _EVAL_CACHE.get(code)
    try:
        body, funcs = cached if cached is not None else parse(code)
    except ParseError as exc:
        if len(a) == 2:
            return I.run_eval(a[1], sc, nout)
        raise Unsupported(f"eval: cannot parse {code[:60]!r}: {exc}", "eval") from None
    if cached is None and len(_EVAL_CACHE) < 5000:
        _EVAL_CACHE[code] = (body, funcs)
    if funcs or any(isinstance(s, Unparsed) for s in body):
        raise Unsupported(f"eval: cannot parse {code[:60]!r}", "eval")
    if len(a) == 2:
        try:
            return I.run_parsed(body, sc, nout)
        except MATLAB_ERRORS:
            return I.run_eval(a[1], sc, nout)
    return I.run_parsed(body, sc, nout)


@bi("evalin", "assignin", "evalc", "source", "dynare", "inputname", "builtin", "structfun", "str2num")
def _dynamic(I, a, nout):
    raise Unsupported("this function manipulates workspaces or runs code that cannot be analysed", "eval")


# ---------------------------------------------------------------------- Dynare interface
@bi("set_param_value")
def _set_param_value(I, a, nout):
    _nargs(a, 2, 2, "set_param_value")
    I.need_host("set_param_value").set_param(_str(a[0], "set_param_value"), a[1])
    I.base_assign(a[0], a[1])                 # set_param_value also does assignin('base', name, value)
    return []


@bi("get_param_by_name")
def _get_param_by_name(I, a, nout):
    _nargs(a, 1, 1, "get_param_by_name")
    return I.need_host("get_param_by_name").get_param(_str(a[0], "get_param_by_name"))


@bi("set_shock_stderr_value")
def _set_shock_stderr_value(I, a, nout):
    _nargs(a, 2, 2, "set_shock_stderr_value")
    I.need_host("set_shock_stderr_value").set_shock_stderr(_str(a[0], "set_shock_stderr_value"), a[1])
    return []


def _print_bytecode(I, a, kind):
    _nargs(a, 0, 0, f"print_bytecode_{kind}_model")
    res = getattr(I, "res", None)          # the results mode: M_, options_ and oo_ are live structs
    if res is None:
        raise Unsupported(f"print_bytecode_{kind}_model needs the live oo_ (pydyn.dynare)", "results")
    from . import bytecode as bc
    model = res.model
    if not bc.uses_bytecode(model):
        print(f"You have to use bytecode option in model command to use print_bytecode_{kind}_model")
        return []
    oo = res.oo_

    def vec(name):
        v = oo.get(name) if hasattr(oo, "get") else None
        return np.zeros(0) if v is None else np.asarray(farr(v), float).reshape(-1, order="F")
    bc.print_model(model, kind, vec("steady_state"), np.concatenate([vec("exo_steady_state"), vec("exo_det_steady_state")]),
                   np.asarray(farr(res.M_["params"]), float).reshape(-1, order="F"))
    return []


@bi("print_bytecode_static_model")
def _print_bytecode_static(I, a, nout):
    return _print_bytecode(I, a, "static")


@bi("print_bytecode_dynamic_model")
def _print_bytecode_dynamic(I, a, nout):
    return _print_bytecode(I, a, "dynamic")


def _map_fun(I, a, nout, who):
    """cellfun / arrayfun with a function handle or function name, the 'UniformOutput' option (an ErrorHandler is refused)."""
    a = list(a)
    uniform = True
    while len(a) >= 3 and isinstance(a[-2], str) and a[-2].lower() in ("uniformoutput", "errorhandler"):
        if a[-2].lower() == "errorhandler":
            raise Unsupported(f"{who}: the ErrorHandler option", "function")
        uniform = bool(truth(a[-1]))
        a = a[:-2]
    if len(a) < 2:
        raise MatlabError(f"Invalid call to {who}")
    f, ins = a[0], a[1:]
    if not (isinstance(f, Handle) or (isinstance(f, str) and re.fullmatch(r"[A-Za-z_]\w*", f))):
        raise MatlabError(f"{who}: argument NAME must be a string or function handle")
    lists, shape = [], None
    for k, x in enumerate(ins):
        if who == "cellfun":
            if not isinstance(x, Cell):
                raise MatlabError("cellfun: C must be a cell array")
            items, sh = x.items, tuple(x.shape)
        else:
            if isinstance(x, Cell):
                items, sh = [Cell([v], (1, 1)) for v in x.items], tuple(x.shape)
            elif isinstance(x, np.ndarray) and x.ndim == 2:
                items, sh = list(x.ravel(order="F")), x.shape
            elif isinstance(x, _SCAL):
                items, sh = [x], (1, 1)
            elif type(x) is StructArray:
                items, sh = [Struct(e) for e in x.elems], x.shape
            elif type(x) is Struct:
                items, sh = [x], (1, 1)
            else:
                raise Unsupported(f"arrayfun over a {type(x).__name__}", "function")
        if shape is None:
            shape = sh
        elif sh != shape:
            raise MatlabError(f"{who}: all the input arguments must have the same size and shape (arg 1 and arg {k + 1})")
        lists.append(items)
    n = len(lists[0])
    no = max(nout, 1)
    sc = I.scope_stack[-1]
    outs = [[] for _ in range(no)]
    for i in range(n):
        args = [l[i] for l in lists]
        r = I.call_handle(f, args, nout if nout > 0 else 0) if isinstance(f, Handle) else I.call(f, args, nout if nout > 0 else 0, sc)
        if len(r) < no and (nout > 0 or uniform):
            if nout == 0 and not r:
                continue
            raise MatlabError(f"{who}: function returned fewer than nargout values")
        for j in range(no):
            outs[j].append(r[j])
    res = []
    for j in range(no):
        vals = outs[j]
        if not uniform:
            res.append(Cell(vals, shape))
            continue
        if len(vals) != n:
            return []                                       # a function without output values
        if vals and all(type(v) is Struct for v in vals):          # Octave collects scalar structs into a struct array
            res.append(struct_array(shape, [Struct(v) for v in vals], list(vals[0].keys())) if len(vals) != 1
                       else vals[0])
            continue
        flat = []
        for v in vals:
            if isinstance(v, np.ndarray) and v.size == 1:
                v = v.reshape(-1)[0]
            if not isinstance(v, _SCAL):
                raise MatlabError(f"{who}: all values must be scalars when UniformOutput = true; use the 'UniformOutput', false option")
            flat.append(v)
        if flat and all(isinstance(v, (bool, np.bool_)) for v in flat):
            arrv = np.array(flat, dtype=bool)
        else:
            arrv = np.array([float(v) for v in flat], dtype=float)
        res.append(ret(arrv.reshape(shape, order="F")) if n else np.zeros(shape))
    return res


@bi("cellfun")
def _cellfun(I, a, nout):
    return _map_fun(I, a, nout, "cellfun")


@bi("arrayfun")
def _arrayfun(I, a, nout):
    return _map_fun(I, a, nout, "arrayfun")


@bi("send_endogenous_variables_to_workspace", "send_exogenous_variables_to_workspace", "send_irfs_to_workspace")
def _send(I, a, nout):
    raise Unsupported("simulation results are not available while the model is loaded", "results")


#: functions known to modify the model or the workspace behind the interpreter's back: a statement
#: calling one of them cannot be skipped
MUTATORS = {"evalin", "assignin", "run", "source", "dynare", "set_shock_skew_value", "set_all_parameters",
            "set_parameters_locally", "load_params_and_steady_state", "dynare_estimation", "dynare_estimation_1",
            "set_dynare_random_generator_state", "initvalf", "histvalf", "global_initialization", "clearvars",
            "set_local_param_value", "set_shock_stderr_value", "set_param_value", "eval", "evalc", "builtin",
            "str2num", "cellfun", "arrayfun", "structfun", "feval", "set_measurement_errors", "set_exogenous_variables_for_simulation",
            # Dynare estimation routines that write their estimates into M_.params through the global
            "sur", "surgibbs", "dyn_ols", "olseqs", "pooled_ols", "pooled_fgls", "olsgibbs", "dynare_estimation_init",
            "set_prior", "osr1", "simulated_moments_estimation", "prior_posterior_statistics"}
#: Result of a scan of Dynare 7.2's matlab/ tree (see tools/sweep_matlab.py, command "mutators"):
#: every function that declares ``global M_`` or returns M_ and assigns M_.params, M_.Sigma_e, M_.H,
#: M_.Correlation_matrix or M_.Skew_e, or replaces M_, plus the functions that call one of those
#: writing through the global.  Dotted names are covered by MUTATOR_PACKAGES.
MUTATORS |= {"discretionary_policy", "draw_init_state_from_smoother", "dsge_conditional_likelihood_1", "dsge_likelihood",
             "dyn_ols", "dynare_estimation", "dynare_estimation_1", "dynare_estimation_init", "evaluate_smoother",
             "global_initialization", "non_linear_dsge_likelihood", "olsgibbs", "pooled_fgls", "pooled_ols", "prior",
             "set_all_parameters", "set_local_param_value", "set_measurement_errors", "set_param_value",
             "set_param_value_locally", "set_parameters", "set_parameters_locally", "set_prior", "set_shock_skew_value",
             "set_shock_stderr_value", "set_shock_stderr_value_locally", "shock_decomposition",
             "solve_model_for_online_filter", "sur", "surgibbs", "write_latex_prior_table"}
# (steady and stoch_simul, also found by the scan, only write back what the steady state sets: SOLVE_FUNCS)
#: packages whose functions write into M_ (pac.estimate.nls, var_expectation.update, ...)
MUTATOR_DOTTED = {"backward_model.initialize", "cli.evaluate.smoother", "estimate.nls", "gsa.set_shocks_param",
                  "mom.run", "occbin.IVF_posterior", "occbin.kalman_update_algo_1", "occbin.kalman_update_algo_3",
                  "occbin.kalman_update_engine", "occbin.match_function", "occbin.setup", "osr.run",
                  "pac.estimate.iterative_ols", "pac.estimate.nls", "pac.mce.parameters", "pac.update.expectation",
                  "pac.update.parameters", "pac.update.equation", "var_expectation.update",
                  "var_expectation.update_parameters",
                  "gsa.run", "gsa.map_calibration", "gsa.stability_mapping"}      # M_.params from resol()
MUTATOR_PACKAGES = {d.split(".")[0] for d in MUTATOR_DOTTED}


def _dotted(n):
    """'pac.estimate.nls' for the syntax tree of that name, else None."""
    parts = []
    while type(n) is Field and n.name is not None:
        parts.append(n.name)
        n = n.base
    if type(n) is not Id:
        return None
    return ".".join([n.name] + parts[::-1])
#: Dynare functions whose M_/M_.params output only reflects what the steady-state file changed
SOLVE_FUNCS = {"resol", "PCL_resol", "evaluate_steady_state", "dynare_resolve", "stoch_simul", "steady_", "resid", "check",
               "evaluate_steady_state_file", "dyn_first_order_solver", "stochastic_solvers", "compute_decision_rules"}


# ====================================================================== interpreter
class _BreakSig(Exception):
    pass


class _ContinueSig(Exception):
    pass


class _ReturnSig(Exception):
    pass


_MISSING = object()
_HOST_GLOBALS = ("M_", "options_", "oo_")


class Scope:
    __slots__ = ("vars", "global_names", "funcs", "is_base", "nargin", "nargout", "func")

    def __init__(self, vars=None, funcs=None, is_base=False):
        self.vars = {} if vars is None else vars
        self.global_names = set(_HOST_GLOBALS) if is_base else set()
        self.funcs = funcs or {}
        self.is_base = is_base
        self.nargin = self.nargout = None
        self.func = None                 # the FuncDef that runs in this scope


class Unit:
    """A parsed .m file."""
    __slots__ = ("path", "body", "funcs", "main", "foreign", "shadows")

    def __init__(self, path, body, funcs, foreign=False, shadows=False):
        self.path, self.body, self.funcs = path, body, funcs
        self.foreign, self.shadows = foreign, shadows
        self.main = next(iter(funcs.values())) if funcs and not body else None

    @property
    def is_script(self):
        return self.main is None


def walk(node):
    """Yield every syntax-tree node below (and including) ``node``."""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Node):
            yield n
            for f in n._fields:
                stack.append(getattr(n, f))
        elif isinstance(n, (list, tuple)):
            stack.extend(n)


def _err_struct(exc):
    """The value a ``catch err`` clause binds."""
    return Struct(message=str(exc), identifier=getattr(exc, "identifier", ""), stack=Struct())


_PLAIN_NAME = re.compile(r"[A-Za-z]\w*")
_PARAM_LOOP = re.compile(r"\s*(?P<p>[A-Za-z]\w*)\s*=\s*(?P<d>deblank\(\s*)?M_\.param_names\{\s*(?P<i>\w+)\s*(?P<c>,\s*:\s*)?\}\s*(?(d)\)\s*);\s*\n"
                         r"\s*eval\(\s*\[\s*(?P<q>\w+)(?:\s*,\s*|\s+)' = M_\.params\('(?:\s*,\s*|\s+)int2str\(\s*(?P<j>\w+)\s*\)(?:\s*,\s*|\s+)'\);'\s*\]\s*\)\s*;\s*")


_EVAL_TEXTS: dict = {}


def _parse_eval(code):
    """The statements of the text of an ``eval`` (kept: files that read parameters by name evaluate the same texts at every call; a
    syntax tree is never changed)."""
    body = _EVAL_TEXTS.get(code)
    if body is None:
        body, _ = parse(code)
        if len(_EVAL_TEXTS) > 5000:
            _EVAL_TEXTS.clear()
        _EVAL_TEXTS[code] = body
    return body


def _loops():
    from . import matlab_loops
    return matlab_loops


#: what the interpreters made anew for every call of a steady-state file or helper function (once per evaluation of a likelihood) find again:
#: folder -> (its time stamp, the function files in it), file -> (time stamp, size, the parsed file)
_FOLDERS: dict = {}
_PARSED: dict = {}


def _settled(stamp):
    """False for a time stamp so recent that a later change could have the same one."""
    return abs(time.time_ns() - stamp) > 2_000_000_000


def _function_files(folder):
    """name -> path of the ``.m`` files in ``folder``, listed again when the folder has changed (not to be written to)."""
    try:
        stamp = os.stat(folder).st_mtime_ns
    except OSError:
        return {}
    key = os.path.abspath(folder)
    kept = _FOLDERS.get(key)
    if kept is not None and kept[0] == stamp:
        return kept[1]
    files = {}
    if folder.is_dir():
        for p in folder.iterdir():
            if p.suffix == ".m" and re.fullmatch(r"[A-Za-z_]\w*", p.stem):
                files[p.stem] = p
    if len(_FOLDERS) > 50:
        _FOLDERS.clear()
    if _settled(stamp):
        _FOLDERS[key] = stamp, files
    return files


def _parsed_file(path):
    """The :class:`Unit` of a file, parsed again when the file has changed."""
    st = os.stat(path)
    key = st.st_mtime_ns, st.st_size, st.st_ino
    name = os.path.abspath(path)
    kept = _PARSED.get(name)
    if kept is not None and kept[0] == key:
        return kept[1]
    u = Unit(path, *parse(path.read_text(errors="replace")))
    if len(_PARSED) > 200:
        _PARSED.clear()
    if _settled(st.st_mtime_ns):
        _PARSED[name] = key, u
    return u


class Interpreter:
    """Evaluates syntax trees.  ``host`` gives access to the model (``M_``, ``options_``, ``oo_``)."""

    #: True in the interpreter that runs a file for pydyn.dynare(): disp, fprintf, warning ... print
    printing = False
    format_long = False
    warn_all = True

    def __init__(self, directory=None, host=None):
        self.dir = Path(directory) if directory is not None else None
        self.host = host
        self.globals = {}
        if host is not None:
            self.globals.update(M_=host.M, options_=host.options, oo_=host.oo)
        self.base = Scope(is_base=True)
        self.scope_stack = [self.base]
        self.end_stack = []
        self.steps = 0
        self.depth = 0
        self.open_world = False     # True once an unknown script or load may have created variables
        self._rng = None
        self.foreign_paths = []     # folders added by addpath (results mode records them; nothing is read there)
        self.rng_unknown = None     # why the state of the random stream is unknown (code that may draw was skipped)
        #: False for the interpreters of steady-state files and helper functions that pydyn's solvers call
        #: (as often as they need): Dynare draws from its global stream at each of its own calls
        self.random_ok = True
        self._units = {}
        self._dir_files = None
        self._foreign_names = set()
        self.path_dirs = []         # folders added by addpath, highest priority first (function files only)
        self.warn_ids = {}          # warning('off', id) / warning('on', id)

    # ---- files
    def reserved(self, name):
        """Names pydyn implements itself: a function file of the same name in a folder added by addpath is refused
        (MATLAB would run the file; pydyn would silently run its own function)."""
        return name in BUILTINS or name in LAZY

    def dir_files(self):
        """name -> path of the .m files the code can call: the model's own folder, then the folders added by
        ``addpath`` (an earlier folder wins)."""
        if self._dir_files is None:
            self._dir_files = _function_files(self.dir) if self.dir is not None else {}
            self._foreign_names = set()
            if self.path_dirs:
                self._dir_files = dict(self._dir_files)
            for d in self.path_dirs:
                try:
                    items = sorted(d.iterdir())
                except OSError:
                    continue
                for p in items:
                    if p.suffix == ".m" and re.fullmatch(r"[A-Za-z_]\w*", p.stem) and p.stem not in self._dir_files \
                            and p.is_file():
                        self._dir_files[p.stem] = p
                        self._foreign_names.add(p.stem)
        return self._dir_files

    def add_path(self, args, remove=False):
        """``addpath(dir, ...)`` / ``rmpath(dir)``: relative folders are relative to the model's folder (where Dynare
        runs the file).  Only function files found there can be called; they are interpreted, with the same
        refusals as the model folder's own files.  Folders that do not exist are ignored (MATLAB warns)."""
        front, dirs = True, []
        for a in args:
            if isinstance(a, str):
                if a in ("-begin", "-end", "-frozen"):
                    if a == "-end":
                        front = False
                    elif a == "-frozen":
                        raise Unsupported("addpath -frozen", "file")
                    continue
                dirs.extend(x for x in a.split(os.pathsep) if x)
            elif isinstance(a, (np.ndarray, float, int, np.floating)) and not remove and np.size(a) == 1:
                front = not bool(np.asarray(a).reshape(-1)[0])      # addpath(dir, 1) appends
            else:
                raise Unsupported("addpath/rmpath with arguments that are not folder names", "file")
        if self.dir is None:
            raise Unsupported("addpath needs the folder of the model file", "file")
        found = []
        for d in dirs:
            if "*" in d or "?" in d or "\0" in d:
                raise Unsupported(f"addpath of {d!r}", "file")
            q = Path(d).expanduser()
            q = q if q.is_absolute() else self.dir / q
            try:
                q = Path(os.path.normpath(q))
                ok = q.is_dir()
            except OSError:
                ok = False
            found.append((q, ok))
        for q, ok in found:
            self.foreign_paths.append(str(q))
            if remove:
                self.path_dirs = [x for x in self.path_dirs if x != q]
            elif ok:
                self.path_dirs = [x for x in self.path_dirs if x != q]
                if q == self.dir:
                    continue
                self.path_dirs = [q] + self.path_dirs if front else self.path_dirs + [q]
        if found:
            self._dir_files = None
            self._units = {}

    def unit(self, name):
        """Parsed ``name.m`` from the model directory, or None."""
        if name in self._units:
            return self._units[name]
        p = self.dir_files().get(name)
        u = None
        if p is not None:
            try:
                foreign = name in self._foreign_names
                if foreign and p.stat().st_size > 2_000_000:
                    raise Unsupported(f"{p} is too large to interpret", "file")
                u = _parsed_file(p) if not foreign else Unit(p, *parse(p.read_text(errors="replace")), foreign=True)
                if foreign and self.reserved(name):
                    raise Unsupported(f"{p} (on the path added by addpath) has the name of a function pydyn implements "
                                      f"itself ({name}): pydyn cannot tell which one the code means", "function")
                if foreign and u.is_script:
                    raise Unsupported(f"{p} is a script in a folder added by addpath: only function files are read "
                                      "from there", "file")
            except ParseError as exc:
                u = exc
        self._units[name] = u
        return u

    def get_rng(self):
        """The random stream of rand/randn/randi/randperm (pydyn.octave_rng.OctaveRandom), at Dynare's
        initial state (seed 0) until the code seeds it."""
        if not self.random_ok:
            raise Unsupported("random numbers in a steady-state file or a helper function that pydyn's solvers call "
                              "(Dynare draws them from its global stream at each of its calls)", "random")
        if self.rng_unknown:
            raise Unsupported(f"random numbers after code that was not executed ({self.rng_unknown!r}): the state of "
                              "Dynare's random stream is unknown", "random")
        if self._rng is None:
            from .octave_rng import OctaveRandom
            self._rng = OctaveRandom(0)
        return self._rng

    def need_host(self, what):
        if self.host is None:
            raise Unsupported(f"{what} needs a model", "function")
        return self.host

    def tick(self):
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise Unsupported("step limit exceeded (endless loop?)")

    # ---- variables
    def has_var(self, sc, name):
        return name in sc.vars or (name in sc.global_names and name in self.globals)

    def getvar(self, sc, name):
        v = sc.vars.get(name, _MISSING)
        if v is _MISSING and name in sc.global_names:
            v = self.globals.get(name, _MISSING)
        return v

    def setvar(self, sc, name, value):
        if name in sc.global_names:
            if name in _HOST_GLOBALS and self.host is not None:
                g = self.globals.get(name)
                if value is not g:
                    g.restore(value)             # M_ = M_saved: accepted for a copy made earlier
                return
            self.globals[name] = value
        else:
            sc.vars[name] = value

    def base_assign(self, name, value):
        self.base.vars[name] = value

    # ---- expressions
    def ev(self, n, sc):
        return self._ev[type(n)](self, n, sc)

    def _num(self, n, sc):
        return n.v

    def _strn(self, n, sc):
        return n.v

    def _id(self, n, sc):
        v = sc.vars.get(n.name, _MISSING)
        if v is _MISSING:
            if n.name in sc.global_names and n.name in self.globals:
                g = self.globals[n.name]
                return g.snapshot() if hasattr(g, "snapshot") else g      # M_ used as a value is a copy
            if n.name == "nargin" and sc.nargin is not None:
                return _F(sc.nargin)
            if n.name == "nargout" and sc.nargout is not None:
                return _F(sc.nargout)
            r = self.call(n.name, [], 1, sc)
            if not r:
                raise MatlabError(f"'{n.name}' returns no value")
            return r[0]
        if type(v) is Tainted:
            raise Unsupported(f"'{n.name}' is unknown: {v.why}", "tainted")
        return v

    def _end(self, n, sc):
        if not self.end_stack:
            raise Unsupported("'end' inside a call to an unknown function or variable", "function")
        v, k, nargs = self.end_stack[-1]
        if type(v) is DatesV:
            if nargs != 1:
                raise MatlabError("dates only has one dimension")
            return _F(v.ndat)
        shp = (0, 0) if v is None else shape_of(v)
        return _F(redim(shp, nargs)[k]) if nargs > 1 else _F(int(np.prod(shp, dtype=np.int64)))

    def _unop(self, n, sc):
        v = self.ev(n.e, sc)
        op = n.op
        if op == "()":
            return v
        if hasattr(v, "ml_unop") and op in ("-", "+"):
            if type(v) is DatesV:
                held = sys.getrefcount(v) > _FRESH_REFS
                return v.ml_unop(op, held, getattr(getattr(self.host, "model", None), "_replicate_dynare_bugs", False))
            return v.ml_unop(op)
        if op == "-":
            return uminus(v)
        if op == "+":
            return ret(farrn(v)) if not isinstance(v, np.float64) else v
        if op == "~":
            return lnot(v)
        return transpose(v)

    _BIN = {"+": plus, "-": minus, "*": mtimes, "/": mrdivide, "\\": mldivide, "^": mpower, ".*": times, "./": rdivide,
            ".\\": ldivide, ".^": power, "<": lt, ">": gt, "<=": le, ">=": ge, "==": eq, "~=": ne, "&": el_and, "|": el_or}

    def _binop(self, n, sc):
        op = n.op
        if op == "&&" or op == "||":
            a = self._sc_bool(self.ev(n.l, sc))
            if (op == "&&") != a:
                return np.bool_(a)
            return np.bool_(self._sc_bool(self.ev(n.r, sc)))
        a, b = self.ev(n.l, sc), self.ev(n.r, sc)
        if type(a) in _OBJ or type(b) in _OBJ:
            return _dates_binop(op, a, b)
        if hasattr(a, "ml_binop"):
            return a.ml_binop(op, b, True)
        if hasattr(b, "ml_binop"):
            return b.ml_binop(op, a, False)
        return self._BIN[op](a, b)

    @staticmethod
    def _display_only(block):
        for st in block or []:
            if type(st) is ExprStmt:
                e = st.e
                head = e.base.name if type(e) is Index and type(e.base) is Id else (e.name if type(e) is Id else None)
                if head in ("disp", "display", "fprintf", "printf", "warning", "skipline", "dprintf", "fdisp"):
                    continue
            elif type(st) is Command and st.name in _SILENT:
                continue
            return False
        return True

    @staticmethod
    def _sc_bool(v):
        if isinstance(v, str):
            raise MatlabError("operands of && and || must be logical scalars")
        a = arr(v)
        if a.size != 1:
            raise MatlabError("operands of && and || must be convertible to logical scalar values")
        return truth(a.flat[0])

    def _range(self, n, sc):
        a = self.ev(n.a, sc)
        c = self.ev(n.c, sc)
        if type(a) in _OBJ or type(c) in _OBJ:
            return _dates_colon(a, c) if n.b is None else _dates_colon(a, self.ev(n.b, sc), c)
        return colon(a, c) if n.b is None else colon(a, self.ev(n.b, sc), c)

    def _matrix(self, n, sc):
        rows = []
        for row in n.rows:
            for e in row:
                if isinstance(e, Str) and e.dq:
                    raise Unsupported("string objects (double quotes) in a concatenation")
            vals = []
            for e in row:
                te = type(e)
                if te is Field or (te is Index and e.brace):
                    it = self._cs_items(e, sc)
                    if it is None:
                        vals.append(self.ev(e, sc))
                    else:
                        vals.extend(it)
                else:
                    vals.append(self.ev(e, sc))
            rows.append(hcat(vals))
        return vcat(rows) if len(rows) != 1 else rows[0]

    def _celllit(self, n, sc):
        if not n.rows:
            return Cell([], (0, 0))
        rows = []
        for row in n.rows:
            vals = []
            for e in row:
                te = type(e)
                it = self._cs_items(e, sc) if (te is Field or (te is Index and e.brace)) else None
                if it is None:
                    vals.append(self.ev(e, sc))
                else:
                    vals.extend(it)
            rows.append(vals)
        if len(rows) == 1 and not rows[0]:
            return Cell([], (0, 0))
        w = len(rows[0])
        if any(len(r) != w for r in rows):
            raise MatlabError("cell array rows must have the same length")
        return Cell([rows[i][j] for j in range(w) for i in range(len(rows))], (len(rows), w))

    def _anon(self, n, sc):
        names = {x.name for x in walk(n.body) if isinstance(x, Id)} - set(n.params)
        env = {}
        for nm in names:
            v = self.getvar(sc, nm)
            if v is not _MISSING:
                env[nm] = v.snapshot() if hasattr(v, "snapshot") else v      # captured by value
        return Handle(self, params=n.params, body=n.body, env=env, files=sc.funcs)

    def _fhandle(self, n, sc):
        if "." in n.name and self.package_function(n.name, sc) is not None:      # @nk.bgpfun: a function of a package
            return Handle(self, name=n.name, files=sc.funcs)
        if not re.fullmatch(r"[A-Za-z_]\w*", n.name):
            raise Unsupported(f"handle to {n.name}", "function")
        return Handle(self, name=n.name, files=sc.funcs)

    def _bad(self, n, sc):
        raise Unsupported(f"cannot parse {n.text[:80]!r}: {n.why}", "syntax")

    def _colonall(self, n, sc):
        raise MatlabError("':' used outside an index")

    def index_args(self, v, argnodes, sc):
        out, n = [], len(argnodes)
        for k, a in enumerate(argnodes):
            if type(a) is ColonAll:
                out.append(COLON)
                continue
            if type(a) is Num:
                out.append(a.v)
                continue
            self.end_stack.append((v, k, n))
            try:
                out.append(self.ev(a, sc))
            finally:
                self.end_stack.pop()
        return out

    def package_function(self, path, sc):
        """The host's function for the dotted name ``path`` (``pac.update.expectation``) or None."""
        return None

    def package_call(self, n, sc, nargout):
        """``pkg.fn(args)`` where ``pkg`` is not a variable and the host has a function of that dotted name:
        the list of its outputs, else None."""
        path = _dotted(n.base)
        if path is None or "." not in path or self.getvar(sc, path.split(".")[0]) is not _MISSING:
            return None
        f = self.package_function(path, sc)
        if f is None:
            return None
        args = [":" if type(a) is ColonAll else self.ev(a, sc) for a in n.args]
        self.scope_stack.append(sc)
        try:
            r = f(args, nargout)
        finally:
            self.scope_stack.pop()
        return r if type(r) is list else ([] if r is None else [r])

    def _index(self, n, sc, evaluated=_MISSING):
        """``evaluated``: the value of the base when the caller has it already (a base such as ``r.addPage().addSection``
        must not be evaluated twice: it runs ``addPage``)."""
        base = n.base
        if type(base) is Field and not n.brace:
            r = self.package_call(n, sc, 1)
            if r is not None:
                if not r:
                    raise MatlabError(f"'{_dotted(base)}' returns no value")
                return r[0]
        if type(base) is Id:
            v = self.getvar(sc, base.name)
            if v is _MISSING:
                if n.brace:
                    raise MatlabError(f"'{base.name}' undefined")
                r = self.call_node(base.name, n.args, 1, sc)
                if not r:
                    raise MatlabError(f"'{base.name}' returns no value")
                return r[0]
            if type(v) is Tainted:
                raise Unsupported(f"'{base.name}' is unknown: {v.why}", "tainted")
        elif evaluated is not _MISSING:
            v = evaluated
        else:
            v = self._member(base, sc) if type(base) is Field and not n.brace else self.ev(base, sc)
        if isinstance(v, Handle) and not n.brace:
            r = self.call_handle(v, [self.ev(a, sc) for a in n.args], 1)
            if not r:
                raise MatlabError("function handle returns no value")
            return r[0]
        if hasattr(v, "snapshot"):
            v = v.snapshot()
        if not n.args and type(base) is Field and base.name in ("freq", "time") and not n.brace \
                and type(self.ev(base.base, sc)) is DatesV:
            raise MatlabError(f"dates::subsref: {base.name} is not a method but a member!")
        args = self.index_args(v, n.args, sc)
        if hasattr(v, "ml_index"):
            return v.ml_index(args, n.brace)
        try:
            return index_brace(v, args) if n.brace else index(v, args)
        except PY_ERRORS as exc:
            err = _python_error(exc, "index")
            if err is None:
                raise
            raise err from exc

    def getfield(self, v, name):
        if type(v) is StructArray:
            vals = sa_field_list(v, name)
            if len(vals) != 1:
                raise MatlabError("some elements undefined in argument list")
            return vals[0]
        if hasattr(v, "get_field"):
            return v.get_field(name)
        if isinstance(v, Struct):
            if name not in v:
                if isinstance(v, Snapshot):
                    v.has_field(name)
                raise MatlabError(f"reference to non-existent field '{name}'")
            if type(v) is ReadHooks and name in v.hooks:
                v.hooks[name]()
            return v[name]
        if isinstance(v, Tainted):
            arr(v)
        raise Unsupported(f"field access '.{name}' on a {_class(v)} value (objects and packages are not supported)", "function")

    def _field_base(self, n, sc):
        """(value of the base of ``base.name``, the field name)."""
        b = n.base
        if type(b) is Id:
            v = self.getvar(sc, b.name)
            if v is _MISSING:
                if self.host is not None and b.name in self.host.model._ip and not self.open_world:
                    raise MatlabError(f"'{b.name}' undefined")
                raise Unsupported(f"unknown variable, package or object '{b.name}'", "results" if b.name in _HOST_GLOBALS else "function")
            if type(v) is Tainted:
                raise Unsupported(f"'{b.name}' is unknown: {v.why}", "tainted")
        else:
            v = self.ev(b, sc)
        name = n.name if n.name is not None else self.ev(n.dyn, sc)
        if not isinstance(name, str):
            raise MatlabError("dynamic field name must be a char array")
        return v, name

    def _field(self, n, sc):
        """``base.name``; a method of a series that needs no argument is called (``a.ydiff * 2``, ``size(a.log)``)."""
        return _property(self._member(n, sc))

    def _member(self, n, sc):
        """``base.name`` as it stands: what ``base.name(args)`` indexes or calls."""
        v, name = self._field_base(n, sc)
        return self.getfield(v, name)

    def _cs_items(self, e, sc):
        """The values of ``c{...}`` (a cell array) or ``s.f`` / ``s(idx).f`` (a struct array) as a comma-separated list, a one-element
        list for ``x.f`` of anything else; None when ``e`` is neither (the caller evaluates it) or ``c`` is not a cell array."""
        t = type(e)
        if t is Field:
            v, name = self._field_base(e, sc)
            if type(v) is StructArray:
                return sa_field_list(v, name)
            return [_property(self.getfield(v, name))]
        if t is Index and e.brace:
            return self._cs_list(e, sc)
        return None

    _ev = {}

    def ev_multi(self, n, sc, nargout):
        """Evaluate an expression that may return several values (a call)."""
        t = type(n)
        if t is Index and not n.brace:
            base = n.base
            if type(base) is Id and self.getvar(sc, base.name) is _MISSING:
                return self.call_node(base.name, n.args, nargout, sc)
            if type(base) is Field:
                r = self.package_call(n, sc, nargout)
                if r is not None:
                    return r
            if type(base) is not Id or isinstance(self.getvar(sc, base.name), Handle):
                v = self._member(base, sc) if type(base) is Field else self.ev(base, sc)
                if isinstance(v, Handle):
                    return self.call_handle(v, [self.ev(a, sc) for a in n.args], nargout)
                if type(base) is not Id:
                    return [self._index(n, sc, v)]
        elif t is Id and self.getvar(sc, n.name) is _MISSING and n.name not in ("nargin", "nargout"):
            return self.call(n.name, [], nargout, sc)
        elif t is Field or (t is Index and n.brace):
            it = self._cs_items(n, sc)
            if it is not None:
                return it
        return [self.ev(n, sc)]

    # ---- calls
    def call_node(self, name, argnodes, nargout, sc):
        if name in LAZY and name not in sc.funcs and name not in self.dir_files():
            return LAZY[name](self, argnodes, sc, nargout) or []
        args = []
        for a in argnodes:
            if type(a) is ColonAll:
                args.append(":")
            elif (type(a) is Index and a.brace) or type(a) is Field:
                vals = self._cs_items(a, sc)        # f(c{:}), f(s.a): a cell's elements are separate arguments
                if vals is None:
                    args.append(self.ev(a, sc))
                else:
                    args.extend(vals)
            else:
                args.append(self.ev(a, sc))
        return self.call(name, args, nargout, sc)

    def _cs_list(self, a, sc):
        """The elements ``c{...}`` of a cell array as a comma-separated list, or None when the base is not a cell array."""
        v = self.ev(a.base, sc)
        if hasattr(v, "snapshot"):
            v = v.snapshot()
        if not isinstance(v, Cell):
            return None
        try:
            return list(index(v, self.index_args(v, a.args, sc)).items)
        except PY_ERRORS as exc:
            err = _python_error(exc, "index")
            if err is None:
                raise
            raise err from exc

    def call(self, name, args, nargout, sc):
        if "." in name:                                  # a handle to a function of a package (_fhandle)
            r = self.package_function(name, sc)(args, nargout)
            return r if type(r) is list else ([] if r is None else [r])
        f = sc.funcs.get(name)
        if f is not None:
            return self.call_user(f, sc.funcs, args, nargout)
        if name in self.dir_files():
            u = self.unit(name)
            if isinstance(u, ParseError):
                raise Unsupported(f"{name}.m cannot be parsed: {u}", "syntax")
            if u.is_script:
                if args or nargout > 1:
                    raise MatlabError(f"{name} is a script")
                self.run_script(u, sc)
                return []
            return self.call_user(u.main, u.funcs, args, nargout)
        f = BUILTINS.get(name)
        if f is not None:
            self.scope_stack.append(sc)
            try:
                r = f(self, args, nargout)
            except _Lacks as exc:
                raise _refused(name, exc) from exc
            except PY_ERRORS as exc:
                err = _python_error(exc, name)
                if err is None:
                    raise
                raise err from exc
            finally:
                self.scope_stack.pop()
            return r if type(r) is list else [r]
        if name in LAZY:
            return LAZY[name](self, [], sc, nargout) or []
        if self.host is not None and name in self.host.model._ip and not self.open_world:
            # a parameter exists as a MATLAB variable only once it has been given a value
            raise MatlabError(f"'{name}' undefined (the parameter has no value yet)")
        hint = ""
        if self.foreign_paths:
            hint = (f" (the code adds {sorted(set(self.foreign_paths))} to the path: pydyn reads function files only "
                    "from the .mod file's own folder and from the folders it adds with addpath that exist and hold "
                    f"{name}.m)")
        raise Unsupported(f"unknown function or variable '{name}'{hint}", "function")

    #: run straight-line functions through pydyn.matlab_compile (opt in: the block functions of the preprocessor)
    compile_straight = False
    #: run functions that are called again and again through pydyn.matlab_loops
    compile_loops = True

    def call_user(self, f, funcs, args, nargout):
        plain = type(f) is FuncDef               # no nested functions: the translators may take it
        if plain and self.compile_straight:
            from . import matlab_compile
            r = matlab_compile.try_call(self, f, funcs, args, nargout)
            if r is not None:
                return r
        r = _loops().try_function(self, f, funcs, args, nargout) if plain and self.compile_loops else None
        if r is not None:
            return r
        varargin = bool(f.ins) and f.ins[-1] == "varargin"
        nfixed = len(f.ins) - (1 if varargin else 0)
        if len(args) > nfixed and not varargin:
            raise MatlabError(f"{f.name}: called with too many inputs")
        if nargout > len(f.outs) and not (f.outs and f.outs[-1] == "varargout"):
            raise MatlabError(f"{f.name}: called with too many outputs")
        if f.outs and f.outs[-1] == "varargout":
            raise Unsupported("varargout")
        sc = Scope(funcs=funcs)
        sc.func = f
        if type(f) is NestedFunc:
            outer = next((s for s in reversed(self.scope_stack) if s.func is f.parent), None)
            if outer is None:
                raise Unsupported(f"the nested function {f.name} called after {f.parent.name}, which holds its variables, "
                                  "has returned", "function")
            sc.vars = _SharedVars(outer.vars, f.shared)
            sc.global_names |= outer.global_names & f.shared
        for nm, v in zip(f.ins[:nfixed], args):
            if nm != "~":
                sc.vars[nm] = v
        if varargin:
            sc.vars["varargin"] = Cell(args[nfixed:], (1, len(args) - nfixed)) if len(args) > nfixed else Cell([], (1, 0))
        sc.nargin, sc.nargout = len(args), nargout
        self.depth += 1
        if self.depth > 60:
            self.depth -= 1
            raise MatlabError("maximum recursion depth exceeded")
        self.scope_stack.append(sc)
        try:
            self.exec_block(f.body, sc)
        except _ReturnSig:
            pass
        except (_BreakSig, _ContinueSig):
            raise MatlabError("break/continue outside a loop") from None
        finally:
            self.depth -= 1
            self.scope_stack.pop()
        outs = []
        for i, o in enumerate(f.outs[:max(nargout, 1)]):
            v = sc.vars.get(o, _MISSING)
            if v is _MISSING:
                if i == 0 and nargout == 0:
                    break
                raise MatlabError(f"{f.name}: output argument '{o}' is not assigned")
            if type(v) is Tainted:
                arr(v)
            outs.append(v)
        return outs

    def call_handle(self, h, args, nargout):
        self.tick()
        if h.name is not None:
            return self.call(h.name, args, nargout, Scope(funcs=h.files or {}))
        if len(args) > len(h.params):
            raise MatlabError("anonymous function called with too many inputs")
        sc = Scope(dict(h.env), funcs=h.files or {})
        for nm, v in zip(h.params, args):
            if nm != "~":
                sc.vars[nm] = v
        self.scope_stack.append(sc)
        try:
            return self.ev_multi(h.body, sc, nargout)
        finally:
            self.scope_stack.pop()

    def callable(self, f):
        """Python callable for a function argument of fzero/fsolve (handle or function name)."""
        if isinstance(f, Handle):
            return lambda *a: self._one(self.call_handle(f, list(a), 1))
        if isinstance(f, str) and re.fullmatch(r"[A-Za-z_]\w*", f):
            sc = self.scope_stack[-1]
            return lambda *a: self._one(self.call(f, list(a), 1, sc))
        raise MatlabError("a function handle or function name is required")

    @staticmethod
    def _one(r):
        if not r:
            raise MatlabError("function returns no value")
        return r[0]

    # ---- statements
    def run_script(self, u, sc):
        saved = sc.funcs
        sc.funcs = {**saved, **u.funcs}
        try:
            self.exec_block(u.body, sc)
        except _ReturnSig:
            pass
        finally:
            sc.funcs = saved

    def run_parsed(self, body, sc, nout):
        """Body of an ``eval``."""
        if nout > 0:
            if len(body) != 1 or not isinstance(body[0], ExprStmt):
                raise MatlabError("eval: the string must be an expression when outputs are requested")
            return self.ev_multi(body[0].e, sc, nout)
        self.exec_block(body, sc)
        return []

    def run_eval(self, code, sc, nout):
        if not isinstance(code, str):
            raise Unsupported("eval of a non-string", "eval")
        try:
            body = _parse_eval(code)
        except ParseError as exc:
            raise Unsupported(f"eval: cannot parse {code[:60]!r}: {exc}", "eval") from None
        return self.run_parsed(body, sc, nout)

    def exec_block(self, stmts, sc):
        for s in stmts:
            self.exec(s, sc)

    def exec(self, s, sc):
        self.tick()
        t = type(s)
        if t is Assign or t is ExprStmt or t is Command or t is Global or t is Unparsed:
            return self.exec_simple(s, sc)
        if t is If:
            for cond, body in s.clauses:
                cv = self.ev(cond, sc)
                if isinstance(cv, Clock):
                    blocks = [b for _, b in s.clauses] + [s.orelse]
                    if not all(self._display_only(b) for b in blocks):
                        raise Unsupported("a branch on an elapsed time (toc) may only contain display statements", "environment")
                    return None            # display-only branches: nothing observable is lost in a silent run
                if truth(cv):
                    return self.exec_block(body, sc)
            return self.exec_block(s.orelse, sc)
        if t is For:
            values = self.for_values(s, sc)
            if not values:
                self.setvar(sc, s.var, self.empty_loop_value)      # MATLAB: the variable becomes empty
            elif self._parameter_loop(s, sc, values):
                return None
            again = _loops().for_plan(s, len(values))
            for k, v in enumerate(values):
                if k == again:                                    # pydyn.matlab_loops: the rest of the passes in one piece
                    r = _loops().run_for(self, s, sc, values, k)
                    if r is not None:
                        if r:
                            raise _ReturnSig
                        return None
                    again = _loops().next_try(k)
                self.tick()
                self.setvar(sc, s.var, v)
                try:
                    self.exec_block(s.body, sc)
                except _BreakSig:
                    break
                except _ContinueSig:
                    continue
            return None
        if t is While:
            again, k = _loops().while_plan(s), 0
            while True:
                if k == again:
                    r = _loops().run_while(self, s, sc)
                    if r is not None:
                        if r:
                            raise _ReturnSig
                        return None
                    again = _loops().next_try(k)
                if not truth(self.ev(s.cond, sc)):
                    break
                k += 1
                self.tick()
                try:
                    self.exec_block(s.body, sc)
                except _BreakSig:
                    break
                except _ContinueSig:
                    continue
            _loops().while_done(s, k)
            return None
        if t is Switch:
            body = self.switch_body(s, sc)
            return self.exec_block(body, sc) if body else None
        if t is Try:
            saved_scopes, saved_end, saved_depth = len(self.scope_stack), len(self.end_stack), self.depth
            try:
                try:
                    return self.exec_block(s.body, sc)
                except PY_ERRORS as exc:          # e.g. an operator applied to values numpy rejects
                    err = _python_error(exc, "error")
                    if err is None:
                        raise
                    raise err from exc
            except MATLAB_ERRORS as exc:
                del self.scope_stack[saved_scopes:], self.end_stack[saved_end:]
                self.depth = saved_depth
                if s.ident:
                    self.setvar(sc, s.ident, _err_struct(exc))
                return self.exec_block(s.handler, sc)
        if t is Break:
            raise _BreakSig
        if t is Continue:
            raise _ContinueSig
        if t is Return:
            raise _ReturnSig
        if t is Dyn:
            raise Unsupported("Dynare statement inside a function")
        raise Unsupported(f"statement {t.__name__}")

    def _parameter_loop(self, s, sc, values):
        """The loop by which Dynare's manual tells steady-state files and prior restrictions to read the parameters::

            for ii = 1:n;  paramname = M_.param_names{ii};  eval([ paramname ' = M_.params(' int2str(ii) ');']);  end

        done as the assignments it amounts to.  Returns False, with nothing changed, for any other loop or where a name could make the
        text mean something else: the loop is then run statement by statement."""
        body = s.body
        if len(body) != 2 or type(body[0]) is not Assign or type(body[1]) is not ExprStmt or not hasattr(body[1], "text"):
            return False
        m = _PARAM_LOOP.fullmatch(f"{body[0].text}\n{body[1].text}")
        if m is None or m["i"] != s.var or m["j"] != s.var or m["p"] != m["q"] or "M_" not in sc.vars:
            return False
        M = sc.vars["M_"]
        if type(M) is Tainted or not isinstance(M, Struct) or "param_names" not in M or "params" not in M:
            return False
        names, params = M["param_names"], M["params"]
        if type(names) is not Cell or type(params) is not np.ndarray or params.dtype != np.float64 \
                or not all(type(v) is _F for v in values):
            return False
        n = len(values)
        if [float(v) for v in values] != list(range(1, n + 1)) or n > len(names.items) or n > params.size:
            return False
        if m["c"] and names.shape[1] != 1:                 # {ii,:} is one name only in a column
            return False
        names = names.items[:n]
        taken = {"M_", "eval", "int2str", "deblank", s.var, m["p"]}
        for k in ("eval", "int2str") + (("deblank",) if m["d"] else ()):
            if k in sc.vars or k in sc.funcs or k in self.dir_files():
                return False
        if sc.global_names or not all(type(v) is str and v not in taken and _PLAIN_NAME.fullmatch(v) and v not in KEYWORDS for v in names):
            return False
        for v, name, x in zip(values, names, params.ravel(order="F")[:n]):
            self.setvar(sc, s.var, v)
            self.setvar(sc, m["p"], name)
            self.setvar(sc, name, x)
        return True

    def for_values(self, s, sc):
        v = self.ev(s.e, sc)
        if type(v) is IntV:
            a = v.array()
            return [IntV(v.cls, _F(x)) for x in a[0]] if a.shape[0] == 1 else _unsup(f"for over an {v.cls} matrix")
        self.empty_loop_value = np.zeros((1, 0)) if not (isinstance(v, np.ndarray) and v.shape == (0, 0)) else np.zeros((0, 0))
        if isinstance(v, Cell):
            return [Cell([x], (1, 1)) for x in v.items] if v.shape[0] <= 1 else _unsup("for over a cell matrix")
        if isinstance(v, str):
            return list(v)
        if type(v) is StructArray:
            return [sa_index(v, [COLON, _F(j + 1)]) for j in range(v.shape[1])]
        if type(v) is Struct:
            return [v]
        a = arrn(v)
        if a.ndim > 2:
            a = a.reshape((a.shape[0], -1), order="F")
        if a.size == 0:
            return []
        if a.shape[0] == 1:
            return [_F(x) if a.dtype != bool else x for x in a[0]]
        return [ret(a[:, [j]]) for j in range(a.shape[1])]

    def switch_body(self, s, sc):
        v = self.ev(s.e, sc)

        def match(c):
            if isinstance(c, Cell):
                return any(match(x) for x in c.items)
            if isinstance(v, str) or isinstance(c, str):
                return isinstance(v, str) and isinstance(c, str) and v == c
            a, b = arr(v), arr(c)
            if a.size != 1:
                raise MatlabError("switch expression must be a scalar or a char array")
            return b.size == 1 and bool(a.flat[0] == b.flat[0])
        for ce, body in s.cases:
            if match(self.ev(ce, sc)):
                return body
        return s.default

    def exec_simple(self, s, sc):
        t = type(s)
        if t is Assign:
            tg = s.targets
            if s.brk:
                tg = self._expand_cs_targets(tg, sc)
            if len(tg) == 1:
                rhs = s.rhs
                if type(rhs) is Matrix and not rhs.rows and type(tg[0]) is Index and not tg[0].brace:
                    return self.assign_to(tg[0], np.zeros((0, 0)), sc)       # x(idx) = []
                if type(rhs) is Unop and type(rhs.e) is Id and type(tg[0]) is Id and rhs.e.name == tg[0].name \
                        and type(sc.vars.get(tg[0].name)) is DatesV:
                    return self._shift_itself(rhs, sc)
                vals = self.ev_multi(rhs, sc, 1)
                if not vals:
                    raise MatlabError("the right-hand side of the assignment returns no value")
                if getattr(vals[0], "ml_property", False):          # ``x = ts.cumsum``: a method without parentheses
                    vals = [vals[0].ml_index([])]
                if type(tg[0]) is not Id and getattr(vals[0], "obj_kind", None) == "dseries":
                    self.rhs_held = sys.getrefcount(vals[0]) > _FRESH_REFS       # is it a series that the user still has?
                return self.assign_to(tg[0], vals[0], sc)
            vals = self.ev_multi(s.rhs, sc, len(tg))
            last = max((i for i, x in enumerate(tg) if x is not None), default=-1)
            if len(vals) <= last:
                raise MatlabError(f"the right-hand side returns {len(vals)} value(s), {last + 1} requested")
            for x, v in zip(tg, vals):
                if x is not None:
                    self.assign_to(x, v, sc)
            return None
        if t is ExprStmt:
            e = s.e
            vals = self.ev_multi(e, sc, 0)
            if vals and getattr(vals[0], "ml_autocall", False):       # ``r.write;``: a method called without parentheses
                vals = [vals[0].ml_index([])]
            if vals and type(e) is not Id:
                sc.vars["ans"] = vals[0]
            return None
        if t is Command:
            return self.command(s, sc)
        if t is Global:
            for nm in s.names:
                if nm in sc.vars:
                    raise Unsupported(f"global declaration of the existing local variable '{nm}'")
                if nm in _HOST_GLOBALS and self.host is None:
                    raise Unsupported(f"global {nm} without a model", "function")
                sc.global_names.add(nm)
                self.globals.setdefault(nm, np.zeros((0, 0)))
            return None
        if t is Unparsed:
            raise Unsupported(f"cannot parse: {s.why}", "syntax")
        raise Unsupported(f"statement {t.__name__}")

    def _shift_itself(self, n, sc):
        """``d = +d``: that the object moves shows only where something else than ``d`` has it."""
        name = n.e.name
        v = sc.vars.pop(name)
        held = sys.getrefcount(v) > _FRESH_REFS
        sc.vars[name] = v
        if n.op not in ("+", "-") or held:
            v = self._unop(n, sc)
        else:
            v = v.ml_unop(n.op, held=False)
        self.setvar(sc, name, v)

    def _expand_cs_targets(self, tg, sc):
        """``[s.a] = ...`` / ``[s(idx).a] = ...`` of a struct array: one target ``s(k).a`` per element."""
        out = []
        for x in tg:
            if type(x) is Field:
                b = x.base
                root = b if type(b) is Id else (b.base if type(b) is Index and not b.brace and type(b.base) is Id else None)
                if root is not None:
                    cur = self.getvar(sc, root.name)
                    if type(cur) is StructArray:
                        pos = _sa_positions(cur.shape)
                        if b is not root:
                            pos = _index_arr(pos, self.index_args(cur, b.args, sc), keep=True)
                        for q in pos.ravel(order="F"):
                            out.append(Field(Index(root, [Num(_F(q))], False), x.name, x.dyn))
                        continue
            out.append(x)
        return out

    def command(self, s, sc):
        name, args = s.name, s.args.split()
        if name in ("clear", "clearvars"):
            if any(a.startswith("-") or a in ("all", "global", "functions", "classes", "mex", "java", "import") for a in args):
                # "clear all" and "clear global" also remove the global M_, options_ and oo_ in MATLAB
                raise Unsupported(f"'{' '.join(s.text.split())}' (clears more than local variables)", "eval")
            if not args or args == ["variables"]:
                for k in list(sc.vars):
                    del sc.vars[k]
            else:
                for a in args:
                    if "*" in a or "?" in a:
                        pat = re.compile(re.escape(a).replace(r"\*", ".*").replace(r"\?", ".") + r"\Z")
                        for k in [k for k in sc.vars if pat.match(k)]:
                            del sc.vars[k]
                    elif a in sc.vars:
                        del sc.vars[a]
            return None
        if name == "load":
            return self.load_file(args, sc)
        if name in ("addpath", "rmpath"):
            self.add_path([a.strip("'\"") for a in args], remove=name == "rmpath")
            return None
        if name == "run":
            self.scope_stack.append(sc)
            try:
                return BUILTINS["run"](self, [" ".join(args).strip("'\"")], 0)
            finally:
                self.scope_stack.pop()
        if name in _mlgfx.COMMANDS:                      # figure, hold on, close all, axis tight, grid on ...
            self.scope_stack.append(sc)
            try:
                BUILTINS[name](self, [a.strip("'\"") for a in args], 0)
            finally:
                self.scope_stack.pop()
            return None
        if name == "disp" or name in LAZY and LAZY[name] is _noop:
            return None
        if name == "rng":
            self.call(name, [a.strip("'\"") for a in args], 0, sc)
            return None
        if name in LAZY:
            return LAZY[name](self, [], sc, 0)
        raise Unsupported(f"command '{name}'", "function")

    def load_file(self, args, sc):
        raise Unsupported("load", "file")

    def assign_to(self, t, value, sc):
        if type(value) is Tainted:
            arr(value)
        if type(t) is Id:
            return self.setvar(sc, t.name, value)
        chain, e = [], t
        while type(e) is not Id:
            chain.append(e)
            e = e.base
        chain.reverse()
        cur = self.getvar(sc, e.name)
        if cur is _MISSING:
            cur = None
        try:
            new = self._assign_chain(cur, chain, 0, value, sc)
        except PY_ERRORS as exc:
            err = _python_error(exc, "indexed assignment")
            if err is None:
                raise
            raise err from exc
        self.setvar(sc, e.name, new)

    def _assign_chain(self, cur, chain, i, value, sc):
        if type(cur) is Tainted:
            arr(cur)
        if hasattr(cur, "ml_assign"):                        # objects (dseries) assign to themselves
            return cur.ml_assign(self, sc, chain[i:], value)
        acc = chain[i]
        last = i == len(chain) - 1
        if type(acc) is Field:
            name = acc.name if acc.name is not None else self.ev(acc.dyn, sc)
            if not isinstance(name, str):
                raise MatlabError("dynamic field name must be a char array")
            if hasattr(cur, "set_field"):
                if not last and i == len(chain) - 2 and type(chain[i + 1]) is Index and not chain[i + 1].brace \
                        and hasattr(cur, "assign_sub"):
                    sub = cur.peek_field(name, raw=True)
                    args = self.index_args(sub, chain[i + 1].args, sc)
                    cur.assign_sub(name, args, value)
                    return cur
                cur.set_field(name, value if last else self._assign_chain(cur.peek_field(name), chain, i + 1, value, sc))
                return cur
            if cur is None or (isinstance(cur, np.ndarray) and cur.size == 0):
                cur = Struct()
            if not isinstance(cur, Struct):
                raise MatlabError(f"field assignment to a {_class(cur)} value")
            s = cur.clone()
            s[name] = value if last else self._assign_chain(s.get(name), chain, i + 1, value, sc)
            return s
        args = self.index_args(cur, acc.args, sc)
        if acc.brace:
            if last:
                return assign_brace(cur, args, value)
            try:
                sub = index_brace(cur, args) if isinstance(cur, Cell) else None
            except MatlabError:
                sub = None
            return assign_brace(cur, args, self._assign_chain(sub, chain, i + 1, value, sc))
        if last:
            return assign_index(cur, args, value)
        if (cur is None or isinstance(cur, Struct)) and all(type(x) in _SCALT and x == 1 for x in args):
            return self._assign_chain(cur, chain, i + 1, value, sc)
        if type(chain[i + 1]) is Field and (cur is None or type(cur) in (Struct, StructArray)
                                            or (isinstance(cur, np.ndarray) and cur.size == 0)):
            return sa_assign_field_elem(cur, args, None, lambda el: self._assign_chain(el, chain, i + 1, value, sc))
        raise Unsupported("indexed assignment into a value that is not a struct array")


Interpreter._ev = {Num: Interpreter._num, Str: Interpreter._strn, Id: Interpreter._id, End: Interpreter._end,
                   Unop: Interpreter._unop, Binop: Interpreter._binop, Range: Interpreter._range,
                   Matrix: Interpreter._matrix, CellLit: Interpreter._celllit, AnonFunc: Interpreter._anon,
                   FuncHandle: Interpreter._fhandle, BadExpr: Interpreter._bad, ColonAll: Interpreter._colonall,
                   Index: Interpreter._index, Field: Interpreter._field}


def _property(v):
    """A method that was named without parentheses where a value is needed: called without arguments."""
    return v.ml_index([]) if getattr(v, "ml_property", False) else v


def _obj_wrap(name, fn):
    """``name(...)`` calls ``fn`` when an argument is a dates or dseries object, the built-in there was otherwise."""
    old = BUILTINS.get(name)

    def f(I, a, nout):
        if a and any(type(x) in _OBJ or getattr(x, "obj_kind", None) == "dseries" for x in a):
            return fn(I, a, nout)
        if old is None:
            raise Unsupported(f"unknown function or variable '{name}'", "function")
        return old(I, a, nout)
    BUILTINS[name] = f


def _obj_builtins():
    """Built-ins that accept dates / dseries objects (the other built-ins refuse them: ``arrn`` raises Unsupported)."""
    wrap = _obj_wrap
    def need_dates(name, a, k=1):
        for x in a:
            if type(x) is not DatesV:
                raise MatlabError(f"dates:{name}:ArgCheck: All input arguments must be dates objects.")

    def length(I, a, nout):
        if len(a) == 1 and type(a[0]) is DatesV:
            return _F(a[0].ndat)
        if len(a) == 1 and getattr(a[0], "obj_kind", None) == "dseries":
            return _F(a[0].nobs)
        raise Unsupported("length of this object", "function")

    def isempty(I, a, nout):
        if len(a) == 1 and type(a[0]) is DatesV:
            return np.bool_(a[0].ndat == 0)
        if len(a) == 1 and getattr(a[0], "obj_kind", None) == "dseries":
            return np.bool_(a[0].nobs == 0)
        raise Unsupported("isempty of this object", "function")

    def isequal(I, a, nout):
        if len(a) == 2 and type(a[0]) is DatesV and type(a[1]) is DatesV:
            return np.bool_(a[0].freq == a[1].freq and np.array_equal(a[0].time, a[1].time))
        if len(a) >= 2 and any(type(x) is DatesV for x in a):
            raise MatlabError("dates:isequal:ArgCheck: Both inputs must be dates objects!")
        from .dseries import _isequal
        return _isequal(*a)

    def char(I, a, nout):
        if len(a) == 1 and type(a[0]) is DatesV:
            return a[0].get_field("char")
        raise Unsupported("char of this object", "function")

    def strings(I, a, nout):
        if len(a) == 1 and type(a[0]) is DatesV:
            return a[0].get_field("strings")
        raise Unsupported("strings of this object", "function")

    def mn(I, a, nout):
        need_dates("min", a)
        out = _make_dates(a) if len(a) > 1 else a[0]
        if out.ndat == 0:
            return DatesV(out.freq, [])
        return DatesV(out.freq, [out.time.min()])

    def mx(I, a, nout):
        need_dates("max", a)
        out = _make_dates(a) if len(a) > 1 else a[0]
        if out.ndat == 0:
            return DatesV(out.freq, [])
        return DatesV(out.freq, [out.time.max()])

    def _ds_math(nm, f):
        def g(I, a, nout):
            if len(a) == 1 and getattr(a[0], "obj_kind", None) == "dseries":
                from .dseries import DSeries
                with np.errstate(all="ignore"):
                    return a[0]._with(f(a[0].data))
            raise Unsupported(f"{nm} of this object", "function")
        wrap(nm, g)
    for nm, f in (("abs", np.abs), ("exp", _libm(np.exp, math.exp)), ("log", _libm(np.log, math.log)), ("sqrt", np.sqrt)):
        _ds_math(nm, f)

    for nm, fn in (("length", length), ("isempty", isempty), ("isequal", isequal), ("char", char),
                   ("strings", strings), ("min", mn), ("max", mx)):
        wrap(nm, fn)
    BUILTINS["dates"] = lambda I, a, nout: _make_dates(a)
    BUILTINS["isdates"] = lambda I, a, nout: np.bool_(len(a) == 1 and type(a[0]) is DatesV)
    BUILTINS["isdseries"] = lambda I, a, nout: np.bool_(len(a) == 1 and getattr(a[0], "obj_kind", None) == "dseries")

    def dseries(I, a, nout):
        from . import dseries as _d
        return _d.make(a)
    BUILTINS["dseries"] = dseries

    def report(I, a, nout):
        from .reporting.mod import ml_report                 # the report builder, an optional part
        return ml_report(getattr(I.host, "res", I.host), a)                   # the workspace of the run
    BUILTINS["report"] = report


_obj_builtins()


def run(text, variables=None, directory=None):
    """Run MATLAB source in a fresh interpreter (no model); returns the workspace as a dict."""
    I = Interpreter(directory)
    I.base.vars.update(variables or {})
    body, funcs = parse(text)
    I.base.funcs = funcs
    with np.errstate(**_ERRSTATE):
        try:
            I.exec_block(body, I.base)
        except _ReturnSig:
            pass
        except PY_ERRORS as exc:
            err = _python_error(exc, "error")
            if err is None:
                raise
            raise err from exc
    return I.base.vars


@bi("clear", "clearvars")
def _clear(I, a, nout):
    if nout > 0 or not all(isinstance(x, str) for x in a):
        raise MatlabError("clear: arguments must be char arrays")
    c = Command("clear", " ".join(a), "clear " + " ".join(a))
    return I.command(c, I.scope_stack[-1]) or []


@bi("load")
def _load(I, a, nout):
    if nout > 0 or not a or not all(isinstance(x, str) for x in a):
        raise Unsupported("load with an output or computed arguments", "file")
    return I.load_file(list(a), I.scope_stack[-1]) or []


# ====================================================================== the model seen from MATLAB
class _HostM:
    """``M_``: a live view of the model's calibration."""
    _SCALARS = {"param_nbr": lambda m: len(m.param_names), "endo_nbr": lambda m: m.n_endo, "exo_nbr": lambda m: m.n_exo,
                "orig_endo_nbr": lambda m: m.raw.get("orig_endo_nbr", m.n_endo), "exo_det_nbr": lambda m: 0,
                "maximum_lag": lambda m: m.info["maximum_lag"], "maximum_lead": lambda m: m.info["maximum_lead"],
                "maximum_endo_lag": lambda m: m.info["maximum_endo_lag"],
                "maximum_endo_lead": lambda m: m.info["maximum_endo_lead"]}
    _NAMES = {"param_names": "param_names", "endo_names": "endo_names", "exo_names": "exo_names"}

    def __init__(self, host):
        self.h = host
        self._cells = {}

    def field_names(self):
        return ["params", "Sigma_e", "fname", "dname"] + list(self._SCALARS) + list(self._NAMES)

    def snapshot(self):
        snap = Snapshot()
        for f in self.field_names():
            snap[f] = self.get_field(f)
        return snap

    def restore(self, value):
        if not isinstance(value, Snapshot) or value.kind != "M_":
            raise Unsupported("replacing M_ by something that is not a copy of M_")
        cur = self.snapshot_static()
        for f, v in value.items():
            if f in ("params", "Sigma_e"):
                continue
            if f not in cur or not (v is cur[f] or (is_num(v) and is_num(cur[f]) and np.array_equal(arr(v), arr(cur[f])))
                                    or (isinstance(v, str) and v == cur[f])):
                raise Unsupported(f"M_ is replaced by a struct whose field '{f}' was changed")
        if set(cur) - set(value) - {"params", "Sigma_e"}:
            raise Unsupported("M_ is replaced by a struct with fewer fields")
        self.set_field("params", value["params"])
        self.set_field("Sigma_e", value["Sigma_e"])

    def snapshot_static(self):
        return {f: self.peek_field(f, raw=True) for f in self.field_names() if f not in ("params", "Sigma_e")}

    def has_field(self, name):
        if name in self.field_names():
            return True
        raise Unsupported(f"pydyn does not know whether M_ has a field '{name}'", "results")

    def get_field(self, name):
        return self.peek_field(name)

    def peek_field(self, name, raw=False):
        h, m = self.h, self.h.model
        if name == "params":
            if h.tainted and not raw:
                bad = [m.param_names[i] for i in sorted(h.tainted)][:5]
                raise Unsupported(f"M_.params: the value of {bad} is unknown ({h.taint_why})", "tainted")
            if h.params.size == 1:
                return _F(h.params[0])
            return h.params.reshape(1, -1).copy() if h.params_row else h.params.reshape(-1, 1).copy()
        if name == "Sigma_e":
            if h.sigma_tainted and not raw:
                raise Unsupported(f"M_.Sigma_e is unknown ({h.taint_why})", "tainted")
            return ret(h.sigma.copy())
        if name in self._SCALARS:
            return _F(self._SCALARS[name](m))
        if name in self._NAMES:
            if name not in self._cells:
                names = list(getattr(m, self._NAMES[name]))
                self._cells[name] = Cell(names, (len(names), 1))
            return self._cells[name]
        if name in ("fname", "dname"):
            return m.json_dir.parents[1].name
        raise Unsupported(f"M_.{name} is not available in pydyn", "results")

    def set_field(self, name, value):
        h = self.h
        if h.readonly:
            raise Unsupported("a steady-state file or helper function writes to the global M_")
        if name == "params":
            v = farr(value)
            if v.shape == (1, h.params.size) and h.params.size > 1:
                h.params_row = True          # MATLAB keeps the row; Dynare reads it element by element
            elif v.shape == (h.params.size, 1) or (v.size == 1 and h.params.size == 1):
                h.params_row = False
            else:
                raise MatlabError(f"M_.params must remain a vector of {h.params.size} elements (assigned {v.shape[0]}x{v.shape[1]})")
            h.params[:] = v.ravel()
            h.tainted.clear()
            h.nwrites += 1
        elif name == "Sigma_e":
            v = farr(value)
            n = h.sigma.shape[0]
            if v.shape != (n, n):
                raise MatlabError(f"M_.Sigma_e must remain a {n}x{n} matrix")
            h.sigma[:] = v
            h.sigma_tainted = False
            h.nwrites += 1
        else:
            raise Unsupported(f"assignment to M_.{name} is not supported")

    def assign_sub(self, name, args, value):
        h = self.h
        if h.readonly:
            raise Unsupported("a steady-state file or helper function writes to the global M_")
        if name == "params":
            n = h.params.size
            col = h.params.reshape(1, -1) if h.params_row else h.params.reshape(-1, 1)
            new = arr(assign_index(col, args, value))
            if new.shape != col.shape:
                raise MatlabError("M_.params must not change size")
            if len(args) == 1:
                k = _lin_index(args[0], n)
            elif len(args) == 2:
                k = _lin_index(args[0], n)
            else:
                raise Unsupported("M_.params indexed with more than two subscripts")
            h.params[:] = new.ravel()
            h.tainted.difference_update(int(i) for i in k)
            h.nwrites += 1
        elif name == "Sigma_e":
            new = farr(assign_index(h.sigma, args, value))
            if new.shape != h.sigma.shape:
                raise MatlabError("M_.Sigma_e must not change size")
            h.sigma[:] = new
            h.nwrites += 1
        else:
            raise Unsupported(f"assignment to M_.{name} is not supported")


class _HostOptions:
    """``options_``: values assigned by the .mod file are stored, nothing is acted upon."""

    #: Dynare 7.2 defaults (matlab/default_option_values.m) that do not depend on the command line;
    #: they are valid until a Dynare command runs, since commands write their options into options_
    DEFAULTS = {"order": 2.0, "irf": 40.0, "periods": 0.0, "drop": 100.0, "replic": 50.0, "ar": 5.0, "solve_algo": 4.0,
                "solve_tolf": float(np.finfo(float).eps) ** (1 / 3), "solve_tolx": float(np.finfo(float).eps) ** (2 / 3),
                "hp_filter": 0.0, "pruning": False, "loglinear": False, "linear": False, "nocorr": False,
                "nomoments": False, "k_order_solver": False}

    def __init__(self, store):
        self.store = store              # model.matlab_options: what the .mod file assigned
        self.unknown = set()            # fields a Dynare command has overwritten since
        self.defaults_valid = True

    def field_names(self):
        return list(self.store)

    def snapshot(self):
        snap = Snapshot({k: v for k, v in self.store.items() if k not in self.unknown})
        snap.kind = "options_"
        return snap

    def restore(self, value):
        if not isinstance(value, Snapshot) or value.kind != "options_":
            raise Unsupported("replacing options_ by something that is not a copy of options_")
        self.store.clear()
        self.store.update(value)
        self.unknown.clear()

    def has_field(self, name):
        if name in self.store or (self.defaults_valid and name in self.DEFAULTS):
            return True
        raise Unsupported(f"pydyn does not know Dynare's default for options_.{name}", "results")

    def forget(self, options):
        """A Dynare command was given these options: the fields of options_ it sets are no longer known."""
        for key in options:
            self.unknown.add(str(key).split(".")[0])

    def get_field(self, name):
        if name in self.unknown:
            raise Unsupported(f"options_.{name} was changed by a Dynare command; its value is not known to pydyn", "results")
        if name in self.store:
            return self.store[name]
        if self.defaults_valid and name in self.DEFAULTS:
            v = self.DEFAULTS[name]
            return np.bool_(v) if isinstance(v, bool) else _F(v)
        raise Unsupported(f"options_.{name} has not been set in the .mod file (Dynare's defaults are not known to pydyn)", "results")

    def peek_field(self, name, raw=False):
        if name in self.unknown:
            raise Unsupported(f"options_.{name} was changed by a Dynare command; its value is not known to pydyn", "results")
        return self.store.get(name)

    session = None                      # the ModSession of a live host: it knows the index of the last Dynare statement run

    def set_field(self, name, value):
        self.store[name] = value
        self.unknown.discard(name)
        if self.session is not None:     # (index of the last Dynare statement before the write, field, value): see pydyn.options
            self.session.model.matlab_options_log.append((self.session.last_k, name, value))


class _HostOO:
    def snapshot(self):
        raise Unsupported("oo_ (results) is not available while the model is loaded", "results")

    def restore(self, value):
        raise Unsupported("assignment to oo_", "results")

    def has_field(self, name):
        raise Unsupported("oo_ (results) is not available while the model is loaded", "results")

    session = None

    def get_field(self, name):
        if self.session is not None and name in ("steady_state", "exo_steady_state"):
            return self.session.oo_vector(name)
        raise Unsupported(f"oo_.{name}: results are not available while the model is loaded", "results")

    def peek_field(self, name, raw=False):
        if self.session is not None and name in ("steady_state", "exo_steady_state"):
            return self.session.oo_vector(name)
        raise Unsupported(f"oo_.{name}: results are not available while the model is loaded", "results")

    def set_field(self, name, value):
        if self.session is not None and name in ("steady_state", "exo_steady_state"):
            return self.session.oo_write(name, value)
        raise Unsupported(f"assignment to oo_.{name}", "results")


class Host:
    """What MATLAB code can see of a model.  ``live`` hosts write through to the model."""

    def __init__(self, model, params=None, live=False):
        self.model = model
        self.params = model.params if live else np.array(model.params if params is None else params, float)
        self.sigma = model.Sigma_e if live else np.array(model.Sigma_e, float)
        self.sigma_tainted = False
        self.params_row = False
        self.readonly = False           # True for the M_ a steady-state file or helper sees through "global"
        self.tainted = set()            # indices of parameters whose value in Dynare is unknown to pydyn
        self.taint_why = ""
        self.nwrites = 0
        if not hasattr(model, "matlab_options"):
            model.matlab_options = Struct()
        self.M, self.options, self.oo = _HostM(self), _HostOptions(model.matlab_options), _HostOO()

    def _pidx(self, name, what):
        i = self.model._ip.get(name)
        if i is None:
            raise MatlabError(f"{what}: parameter name {name} doesn't exist")
        return i

    def set_param(self, name, value):
        i = self._pidx(name, "set_param_value")
        if self.readonly:
            raise Unsupported("a steady-state file or helper function calls set_param_value")
        self.params[i] = scalar(value, "parameter value")
        self.tainted.discard(i)
        self.nwrites += 1

    def get_param(self, name):
        i = self._pidx(name, "get_param_by_name")
        if i in self.tainted:
            raise Unsupported(f"the value of parameter {name} is unknown ({self.taint_why})", "tainted")
        return _F(self.params[i])

    def set_shock_stderr(self, name, value):
        i = self.model._ix.get(name)
        if i is None:
            raise MatlabError(f"Shock name {name} doesn't exist")
        if self.readonly:
            raise Unsupported("a steady-state file or helper function calls set_shock_stderr_value")
        self.sigma[i, i] = scalar(value) ** 2
        self.nwrites += 1


# ====================================================================== .mod-file session
class _Escape(Exception):
    def __init__(self, u):
        self.u = u


class _TryUnknown(Exception):
    def __init__(self, u):
        self.u = u


class _Info:
    def __init__(self):
        self.writes, self.calib, self.dyn, self.all, self.paths = set(), None, [], False, False
        self.oo_whole = False           # assigns to oo_ as a whole (oo_ = f(...))
        self.oo_input = None            # assigns to oo_.steady_state / oo_.exo_steady_state
        self.has_return = self.has_break = False
        self.solves = False
        self.count = 0


class Workspace(dict):
    """Base workspace; scalar numeric variables are mirrored into ``model.workspace``."""

    def __init__(self, model):
        super().__init__()
        self._m = model

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        if type(v) in (np.float64, np.bool_):
            self._m.workspace[k] = _F(v)         # numpy scalars: 1/x with x = 0 is Inf, as in MATLAB
        else:
            self._m.workspace.pop(k, None)

    def __delitem__(self, k):
        super().__delitem__(k)
        self._m.workspace.pop(k, None)

    def update(self, other=(), **kw):
        for k, v in dict(other, **kw).items():
            self[k] = v


#: Dynare statements that only declare or store something (they never call the steady-state file)
DECL_KINDS = {"param_init", "initval", "endval", "histval", "shocks", "mshocks", "heteroskedastic_shocks", "varobs",
              "estimated_params", "estimated_params_init", "estimated_params_bounds", "estimated_params_remove",
              "occbin_constraints", "observation_trends", "native", "verbatim", "write_latex_dynamic_model",
              "write_latex_static_model", "write_latex_original_model", "write_latex_steady_state_model",
              "collect_latex_files", "write_latex_definitions", "set_time", "estimation_data", "planner_objective",
              "osr_params", "optim_weights", "matched_moments", "matched_irfs", "matched_irfs_weights", "var_model",
              "pac_model", "trend_component_model", "var_expectation_model", "perfect_foresight_setup",
              "perfect_foresight_solver", "initval_file", "histval_file", "homotopy", "occbin_setup",
              "load_params_and_steady_state", "save_params_and_steady_state", "options", "model_info",
              "perfect_foresight_controlled_paths"}
#: Dynare statements that compute or display: inside a MATLAB block whose condition is unknown they
#: are skipped (with a warning); any other Dynare statement there is an error
COMPUTE_KINDS = {"steady", "check", "stoch_simul", "estimation", "osr", "forecast", "calib_smoother", "identification",
                 "model_diagnostics", "model_info", "resid", "rplot", "perfect_foresight_setup",
                 "perfect_foresight_solver", "shock_decomposition", "realtime_shock_decomposition",
                 "plot_shock_decomposition", "initial_condition_decomposition", "conditional_forecast",
                 "plot_conditional_forecast", "sensitivity", "dynare_sensitivity", "extended_path", "simul",
                 "write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model",
                 "write_latex_steady_state_model", "collect_latex_files", "write_latex_definitions", "occbin_solver",
                 "occbin_graph", "occbin_write_regimes_xls", "method_of_moments", "ramsey_policy", "discretionary_policy",
                 "evaluate_planner_objective", "save_params_and_steady_state", "smoother2histval", "dynasave",
                 "dynatype", "bvar_density", "bvar_forecast", "bvar_irf", "ms_sbvar_estimation", "ms_sbvar_simulation",
                 "ms_sbvar_compute_mdd", "ms_sbvar_compute_probabilities", "ms_sbvar_irf", "ms_sbvar_forecast",
                 "ms_sbvar_variance_decomposition", "sbvar", "prior_posterior_function", "generate_irfs",
                 "perfect_foresight_with_expectation_errors_setup", "perfect_foresight_with_expectation_errors_solver",
                 "heterogeneity_solve", "heterogeneity_simulate", "heterogeneity_compute_steady_state"}
#: Dynare statements that leave options_ as it is
_OPTION_FREE_KINDS = {"param_init", "initval", "endval", "histval", "shocks", "mshocks", "native", "verbatim",
                      "estimated_params", "estimated_params_init", "estimated_params_bounds", "varobs"}
#: Dynare statements whose expressions pydyn evaluates (they may refer to MATLAB variables)
_EVALUATED_KINDS = {"param_init", "initval", "endval", "shocks", "load_params_and_steady_state",
                    "perfect_foresight_controlled_paths"}
_ESTIMATING = {"estimation", "method_of_moments", "osr", "dynare_sensitivity", "sensitivity", "ms_sbvar_estimation"}
_OO_INPUTS = ("steady_state", "exo_steady_state", "exo_det_steady_state")
#: Dynare statements that start from the content of oo_.steady_state / oo_.exo_steady_state
_USES_OO = (COMPUTE_KINDS - {"rplot", "write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model",
                             "write_latex_steady_state_model", "collect_latex_files", "write_latex_definitions",
                             "occbin_graph", "dynatype", "plot_shock_decomposition", "plot_conditional_forecast",
                             "perfect_foresight_solver", "perfect_foresight_with_expectation_errors_solver"}) \
    | {"histval_file", "initval_file", "smoother2histval"}
#: ... and those that use it as it is (not only as the starting point of a steady-state computation)
_USES_OO_PATHS = {"perfect_foresight_setup", "perfect_foresight_with_expectation_errors_setup", "simul", "extended_path",
                  "save_params_and_steady_state", "histval_file", "initval_file", "smoother2histval"}


class _ModInterp(Interpreter):
    def load_file(self, args, sc):
        name = args[0].strip("'\"")
        names = [a.strip("'\"") for a in args[1:]]
        if any(n.startswith("-") for n in names) or not re.fullmatch(r"[\w.-]+", name) or ".." in name or self.dir is None:
            raise Unsupported("load with options or a path", "file")
        path = next((p for p in (self.dir / name, self.dir / (name + ".mat")) if p.is_file()), None)
        if path is None:
            raise Unsupported(f"load: {name} does not exist next to the .mod file (yet)", "file")
        try:
            from scipy.io import loadmat, whosmat
            listed = [w[0] for w in whosmat(str(path))]
        except Exception:  # noqa: BLE001 - not a MAT-file scipy can read
            raise Unsupported(f"load: {path.name} is not a MAT-file that can be read", "file") from None
        wanted = [n for n in listed if not names or n in names]
        if any(n in _HOST_GLOBALS for n in wanted):
            raise self.session.error(f"'load {name}' would replace {sorted(set(wanted) & set(_HOST_GLOBALS))}: "
                                     "pydyn cannot follow this")
        data = loadmat(str(path), variable_names=wanted, squeeze_me=False, chars_as_strings=True)
        for n in wanted:
            v = data.get(n)
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.dtype.kind in "fiub" and not np.iscomplexobj(v):
                sc.vars[n] = ret(v.astype(float) if v.dtype.kind != "b" else v)
            elif isinstance(v, np.ndarray) and v.dtype.kind == "U" and v.size <= 1:
                sc.vars[n] = str(v.flat[0]) if v.size else ""
            else:
                sc.vars[n] = Tainted(f"loaded from {path.name} with a class pydyn does not read")
        return None


class ModSession:
    """Runs the statements of a ``.mod`` file: Dynare statements through ``model._exec_statement``,
    native MATLAB lines through the interpreter, in source order and under the same control flow."""

    def __init__(self, model, error_cls):
        self.model = model
        self.error_cls = error_cls
        self.host = Host(model, live=True)
        mod_dir = model.json_dir.parents[2]
        self.I = _ModInterp(mod_dir, self.host)
        self.I.session = self
        self.I.base.vars = Workspace(model)
        self.sc = self.I.base
        self.skipped = []               # (text, kind, reason, number of statements)
        self._skipped_keys = set()
        self.path_edits = False
        self.est_params = set()
        self.current = None
        self.in_try = 0
        self._ss_params = None
        self.any_taint = False
        self._ss_warned = False
        self.oo_numeric = False
        self.host.oo.session = self
        self.host.options.session = self
        self.oo_written = set()         # variables given a value by initval/endval since the last steady
        self.pending = None             # (params, oo) of a 'steady' whose result has not been needed yet
        self.oo_failed = None           # why the steady state of an earlier 'steady' is unknown
        self.oo_xfailed = None          # why oo_.exo_steady_state is unknown
        self.oo_matlab_unknown = None   # why MATLAB code left oo_.steady_state unknown (Dynare statements using it are refused)
        self.last_k = -1                # index (in model.statements) of the last Dynare statement run
        self._num_warned = False

    # ---- reporting
    def error(self, msg):
        return self.error_cls(msg)

    def record(self, text, kind, why, n=1):
        # code that was skipped may have drawn random numbers in Dynare: the stream's state is unknown from here
        self.I.rng_unknown = self.I.rng_unknown or " ".join(str(text).split())[:60]
        key = (" ".join(str(text).split())[:120], kind)
        if key not in self._skipped_keys:        # a statement skipped in every pass of a loop is reported once
            self._skipped_keys.add(key)
            self.skipped.append((key[0], kind, str(why)[:160], n))

    def warn(self):
        if self.path_edits:
            warnings.warn("MATLAB code in the .mod file writes simulation paths or results (oo_.*); pydyn ignores "
                          "these assignments, so a perfect-foresight simulation may differ from Dynare's")
        if not self.skipped:
            return
        kinds = {}
        for _, k, _, n in self.skipped:
            kinds[k] = kinds.get(k, 0) + n
        label = {"plot": "plotting", "results": "use of results (oo_, options_ defaults, ...)", "function": "unknown functions",
                 "file": "file input/output", "random": "random numbers", "syntax": "unsupported syntax",
                 "tainted": "dependent on skipped statements", "eval": "dynamic code", "environment": "MATLAB environment",
                 "display": "display", "block": "blocks with an unknown condition", "feature": "unsupported features"}
        parts = ", ".join(f"{n} {label.get(k, k)}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]))
        first = "; ".join(f"{t!r} ({w})" for t, _, w, _ in self.skipped[:3])
        warnings.warn(f"MATLAB code in the .mod file: {sum(kinds.values())} statement(s) not executed ({parts}). In them pydyn "
                      f"found no write to M_ or to a parameter; variables they assign are treated as unknown. First: {first}. Full list: model.matlab_skipped")

    # ---- static analysis
    def _scan_expr(self, e, info, seen):
        nodes = list(walk(e))
        literal_eval = {id(n.base) for n in nodes if type(n) is Index and type(n.base) is Id and n.base.name == "eval"
                        and len(n.args) == 1 and type(n.args[0]) is Str}
        for n in nodes:
            if id(n) in literal_eval:
                continue
            name = None
            if type(n) is Index and type(n.base) is Id:
                name = n.base.name
            elif type(n) is Id:
                name = n.name
            elif type(n) is Field:
                path = _dotted(n)
                if path in MUTATOR_DOTTED and not self.I.has_var(self.sc, path.split(".")[0]):
                    info.calib = info.calib or f"it calls the Dynare function {path}, which writes to M_"
            if name is None or self.I.has_var(self.sc, name):
                continue
            if name == "eval" and type(n) is Index and len(n.args) == 1 and type(n.args[0]) is Str:
                try:
                    body, funcs = parse(n.args[0].v)
                    if funcs:
                        raise ParseError("function")
                    self._scan(body, info, seen)
                except ParseError:
                    info.calib = info.calib or "eval of text that cannot be parsed"
                continue
            if name == "load":
                info.all = True
            if name in SOLVE_FUNCS:
                info.solves = True
            if name in ("clear", "clearvars"):
                info.calib = info.calib or "it clears variables in a way pydyn cannot follow"
            if name in MUTATORS:
                info.calib = info.calib or f"it calls {name}"
            elif name in self.I.dir_files() and name not in seen:
                seen.add(name)
                try:
                    u = self.I.unit(name)
                except Unsupported as exc:
                    info.calib = info.calib or f"{name}.m cannot be interpreted ({exc})"
                    continue
                if isinstance(u, ParseError):
                    info.calib = info.calib or f"{name}.m cannot be parsed"
                elif u.is_script:
                    self._scan(u.body, info, seen)
                else:
                    sub = _Info()
                    for f in u.funcs.values():
                        self._scan(f.body, sub, seen)
                        if any(type(x) is Global for x in walk(f.body)):
                            sub.calib = sub.calib or f"{name}.m declares global variables"
                    info.calib = info.calib or sub.calib

    def _target(self, t, info):
        e, first = t, None
        while type(e) is not Id:
            if type(e) is Field and type(e.base) is Id:
                first = e.name
            e = e.base
        if e.name == "M_":
            info.calib = info.calib or "it assigns to M_"
        elif e.name == "oo_":
            if first in _OO_INPUTS:
                info.oo_input = first          # not run: oo_.steady_state becomes unknown (see oo_unknown)
            if t is e:
                info.oo_whole = True
            info.paths = True
        elif e.name != "options_":
            info.writes.add(e.name)

    def _scan(self, stmts, info, seen):
        for s in stmts:
            t = type(s)
            if t is Dyn:
                info.dyn.append(s)
                continue
            info.count += 1
            if t is Assign:
                for x in s.targets:
                    if x is not None:
                        self._target(x, info)
                        self._scan_expr([a for n in walk(x) if type(n) is Index for a in n.args], info, seen)
                self._scan_expr(s.rhs, info, seen)
            elif t is ExprStmt:
                self._scan_expr(s.e, info, seen)
                if type(s.e) is Id and not self.I.has_var(self.sc, s.e.name) and s.e.name not in BUILTINS \
                        and s.e.name not in LAZY and s.e.name not in self.I.dir_files():
                    info.all = True          # could be a script that is not next to the .mod file
            elif t is Command:
                if s.name in ("load", "clear", "clearvars"):
                    info.all = True
                if s.name in ("dynare", "run") or (s.name in ("clear", "clearvars") and s.args.strip()):
                    info.calib = info.calib or f"it runs '{' '.join(s.text.split())[:60]}'"
            elif t is Unparsed:
                # one statement that could not be parsed: everything it might write is assumed written
                txt = re.sub(r"'[^']*'", "''", s.text)
                ids = set(re.findall(r"(?<![\w.])([A-Za-z]\w*)", txt))
                assign = re.search(r"(?<![=<>~!])=(?!=)", txt)
                plain = assign is not None and not re.search(r"\+\+|--|[-+*/^|&\\]=", txt) and "unterminated" not in s.why
                target = txt[:assign.start()] if plain else txt
                if re.search(r"\b(M_|oo_|global|persistent)\b", target) or ids & MUTATORS or any(d in txt for d in MUTATOR_DOTTED):
                    info.calib = info.calib or "it cannot be parsed and may write to the model"
                written = set(re.findall(r"(?<![\w.])([A-Za-z]\w*)", target)) - set(_HOST_GLOBALS)
                info.writes.update(written)
                if not plain and (not assign) and re.fullmatch(r"\s*[A-Za-z]\w*\s*", txt):
                    info.all = True              # a bare name: possibly a script
            elif t is If:
                for c, b in s.clauses:
                    self._scan_expr(c, info, seen)
                    self._scan(b, info, seen)
                self._scan(s.orelse, info, seen)
            elif t is For:
                if s.var:
                    info.writes.add(s.var)
                self._scan_expr(s.e, info, seen)
                sub = _Info()
                self._scan(s.body, sub, seen)
                self._merge(info, sub, loop=True)
            elif t is While:
                self._scan_expr(s.cond, info, seen)
                sub = _Info()
                self._scan(s.body, sub, seen)
                self._merge(info, sub, loop=True)
            elif t is Switch:
                self._scan_expr(s.e, info, seen)
                for c, b in s.cases:
                    self._scan_expr(c, info, seen)
                    self._scan(b, info, seen)
                self._scan(s.default or [], info, seen)
            elif t is Try:
                self._scan(s.body, info, seen)
                self._scan(s.handler, info, seen)
                if s.ident:
                    info.writes.add(s.ident)
            elif t is Return:
                info.has_return = True
            elif t in (Break, Continue):
                info.has_break = True
            elif t is Global:
                pass

    @staticmethod
    def _merge(info, sub, loop=False):
        info.writes |= sub.writes
        info.calib = info.calib or sub.calib
        info.dyn += sub.dyn
        info.all |= sub.all
        info.paths |= sub.paths
        info.oo_whole |= sub.oo_whole
        info.oo_input = info.oo_input or sub.oo_input
        info.count += sub.count
        info.has_return |= sub.has_return
        info.solves |= sub.solves
        if not loop:
            info.has_break |= sub.has_break

    def analyze(self, stmts):
        info = _Info()
        self._scan(stmts, info, set())
        return info

    # ---- taints
    def taint(self, info, why):
        ws = self.sc.vars
        self.any_taint = True
        self.I.rng_unknown = self.I.rng_unknown or str(why)[:60]
        if info.solves and self.ss_params():
            self.host.tainted |= self.ss_params()
            self.host.taint_why = "a Dynare solution function was called in code that was not executed"
        if info.all:
            self.I.open_world = True
            for k in list(ws):
                ws[k] = Tainted(why)
        for k in info.writes:
            ws[k] = Tainted(why)
        if info.paths:
            self.path_edits = True
        if info.oo_whole or info.oo_input:
            what = "oo_" if info.oo_whole else f"oo_.{info.oo_input}"
            self.oo_unknown(f"{what} was assigned by MATLAB code that pydyn did not run ({why})")

    def ss_params(self):
        """Indices of the parameters a steady-state computation may change."""
        if self._ss_params is None:
            m = self.model
            if getattr(m, "steady_state_fn", None) is not None and not isinstance(m.steady_state_fn, SteadyStateFile):
                idx = set(range(len(m.param_names)))
            elif m.steady_state_model is not None:
                names = set()
                for lhs, _ in m.steady_state_model:
                    names.update([lhs] if isinstance(lhs, str) else lhs)
                idx = {m._ip[n] for n in names if n in m._ip}
            elif m.steady_state_file is not None:
                idx = set(range(len(m.param_names)))
                try:
                    body, funcs = parse(Path(m.steady_state_file).read_text(errors="replace"))
                    main = next(iter(funcs.values()))
                    out = main.outs[1] if len(main.outs) >= 3 else None
                    direct = any(type(n) is Assign and any(x is not None and type(x) is not Id and _root_name(x) in (out, "M_")
                                                           for x in n.targets) for n in walk(main.body))
                    if not direct:
                        assigned = {_root_name(x) for n in walk(main.body) if type(n) is Assign for x in n.targets if x is not None}
                        idx = {m._ip[n] for n in assigned if n in m._ip}
                except (ParseError, StopIteration, OSError):
                    pass
            else:
                idx = set()
            self._ss_params = idx
        return self._ss_params

    def after_compute(self, kind, why):
        h = self.host
        new = set(self.ss_params())
        if kind in _ESTIMATING:
            new |= {self.model._ip[n] for n in self.est_params if n in self.model._ip}
            h.sigma_tainted = True
            h.taint_why = why
        if new:
            h.tainted |= new
            h.taint_why = why
        ws = self.sc.vars
        m = self.model
        for k in list(ws):
            if k in m._ie or k in m._ix or ("_" in k and k.rsplit("_", 1)[0] in m._ie):
                if type(ws[k]) is not Tainted and k not in m._ip:
                    ws[k] = Tainted(f"Dynare's '{kind}' may overwrite this workspace variable")

    # ---- execution
    def run(self, statements):
        self.statements = statements
        if any(st["statementName"] in ("native", "verbatim") for st in statements):
            lines = [(native_dates(st["string"]) if st["statementName"] == "native" else st["string"])
                     if st["statementName"] in ("native", "verbatim") else ("dyn", k)
                     for k, st in enumerate(statements)]
            try:
                body, funcs = parse(lines)
            except ParseError as exc:
                raise self.error(f"MATLAB code in the .mod file cannot be parsed: {exc}") from None
        else:                           # no MATLAB at all: nothing to parse
            body, funcs = [Dyn(k, None) for k in range(len(statements))], {}
        self.sc.funcs = funcs
        with np.errstate(**_ERRSTATE):
            for i, s in enumerate(body):
                try:
                    self.run_stmt(s)
                except _ReturnSig:
                    break
                except (_BreakSig, _ContinueSig):
                    raise self.error("MATLAB break/continue outside a loop in the .mod file") from None
                except _Escape as esc:
                    rest = body[i + 1:]
                    info = self.analyze(rest)
                    self._refuse_if_calibrating(info, "the rest of the file after a 'return' whose condition is unknown", esc.u)
                    self.taint(info, "not executed")
                    self.record("(rest of the file after a conditional return)", "block", esc.u, info.count)
                    break
                except Unsupported as u:
                    raise self.error(f"MATLAB code in the .mod file cannot be interpreted at {self._where()}: {u}") from None
                except MATLAB_ERRORS as exc:
                    raise self.error(f"MATLAB error in the .mod file at {self._where()}: {exc}") from None
                except PY_ERRORS as exc:
                    err = _python_error(exc, "error")
                    if err is None:
                        raise
                    raise self.error(f"MATLAB code in the .mod file cannot be interpreted at {self._where()}: {err}") from None
                except ArithmeticError as exc:
                    raise self.error(f"MATLAB code in the .mod file cannot be interpreted at {self._where()}: {exc}") from None
        self.model.matlab_skipped = [(t, k, w) for t, k, w, _ in self.skipped]
        self.warn()
        from . import options as _opt
        _opt.warn_unhonoured_matlab_options(self.model)

    def _where(self):
        s = self.current
        return repr(" ".join(str(getattr(s, "text", "")).split())[:100]) if s is not None else "?"

    def _refuse_if_calibrating(self, info, what, u):
        bad = [self.statements[d.k]["statementName"] for d in info.dyn
               if self.statements[d.k]["statementName"] not in COMPUTE_KINDS]
        if info.calib or bad:
            why = info.calib or f"it contains the Dynare statement(s) {sorted(set(bad))}"
            raise self.error(f"MATLAB code changes the model and cannot be interpreted: {what}: {why}. Reason: {u}")

    def undecidable(self, s, u):
        info = self.analyze([s])
        self._refuse_if_calibrating(info, f"block {' '.join(s.text.split())[:100]!r}", u)
        self.taint(info, f"block {s.text[:50]!r} was not executed")
        for d in info.dyn:
            kind = self.statements[d.k]["statementName"]
            self.after_compute(kind, f"'{kind}' inside a block that was not executed")
            self.host.options.forget(self.statements[d.k].get("options", {}))
            if kind == "steady":
                self.oo_unknown("a 'steady' statement is inside a block that was not executed", exo=False)
        self.record(s.text, "block", u, info.count)
        if info.has_return or (info.has_break and type(s) not in (For, While)):
            raise _Escape(u)

    def run_block(self, stmts):
        for s in stmts:
            self.run_stmt(s)

    def run_stmt(self, s):
        I, sc = self.I, self.sc
        I.tick()
        t = type(s)
        if t is Dyn:
            self.current = s
            return self.exec_dyn(s)
        if t is Assign or t is ExprStmt or t is Command or t is Global or t is Unparsed:
            self.current = s
            n0 = self.host.nwrites
            try:
                if t is Assign and type(s.rhs) is Index and type(s.rhs.base) is Id and s.rhs.base.name in SOLVE_FUNCS \
                        and not I.has_var(sc, s.rhs.base.name):
                    if self.in_try:
                        raise _TryUnknown(Unsupported(f"{s.rhs.base.name} is not run while loading", "function"))
                    info = self.analyze([s])
                    info.calib = None
                    self.taint(info, f"output of {s.rhs.base.name}")
                    self.on_solve(False)                    # what the call writes back into M_.params
                    if info.paths:
                        self.oo_unknown(f"oo_ was assigned from {s.rhs.base.name}, which pydyn does not run while "
                                        "loading", exo=info.oo_whole)
                    return self.record(s.text, "function", f"{s.rhs.base.name} is not run while loading")
                return I.exec_simple(s, sc)
            except Unsupported as u:
                if self.host.nwrites != n0:
                    raise self.error(f"MATLAB statement changed the model before failing: {self._where()}: {u}") from None
                info = self.analyze([s])
                if info.calib:
                    raise self.error(f"MATLAB statement changes the model and cannot be interpreted: {self._where()}: "
                                     f"{info.calib}. Reason: {u}") from None
                if self.in_try:
                    raise _TryUnknown(u) from None      # the statement might have raised an error in MATLAB
                self.taint(info, f"{' '.join(s.text.split())[:60]!r} was not executed")
                return self.record(s.text, u.kind, u)
        try:
            if t is If:
                for cond, body in s.clauses:
                    self.current = s
                    if truth(I.ev(cond, sc)):
                        return self.run_block(body)
                return self.run_block(s.orelse)
            if t is Switch:
                self.current = s
                body = I.switch_body(s, sc)
                return self.run_block(body) if body else None
        except Unsupported as u:
            if self.current is not s:
                raise
            return self.undecidable(s, u)
        if t is For:
            self.current = s
            try:
                values = I.for_values(s, sc)
            except Unsupported as u:
                return self.undecidable(s, u)
            if not values:
                sc.vars[s.var] = I.empty_loop_value
            again = _loops().for_plan(s, len(values))
            for k, v in enumerate(values):
                if k == again:                                    # pydyn.matlab_loops: the rest of the passes in one piece
                    r = _loops().run_for(I, s, sc, values, k, base=True)
                    if r is not None:
                        if r:
                            raise _ReturnSig
                        return None
                    again = _loops().next_try(k)
                I.tick()
                sc.vars[s.var] = v
                try:
                    self.run_block(s.body)
                except _BreakSig:
                    break
                except _ContinueSig:
                    continue
                except _Escape as esc:
                    return self.undecidable(s, esc.u)
            return None
        if t is While:
            again, k = _loops().while_plan(s), 0
            while True:
                if k == again:
                    r = _loops().run_while(I, s, sc, base=True)
                    if r is not None:
                        if r:
                            raise _ReturnSig
                        return None
                    again = _loops().next_try(k)
                k += 1
                I.tick()
                self.current = s
                try:
                    if not truth(I.ev(s.cond, sc)):
                        break
                except Unsupported as u:
                    return self.undecidable(s, u)
                try:
                    self.run_block(s.body)
                except _BreakSig:
                    break
                except _ContinueSig:
                    continue
                except _Escape as esc:
                    return self.undecidable(s, esc.u)
            return None
        if t is Try:
            n0 = self.host.nwrites
            self.in_try += 1
            try:
                try:
                    return self.run_block(s.body)
                except PY_ERRORS as exc:
                    err = _python_error(exc, "error")
                    if err is None:
                        raise
                    raise _TryUnknown(err) from exc
            except _TryUnknown as tu:
                self.in_try -= 1
                if self.host.nwrites != n0:
                    raise self.error(f"MATLAB try block changed the model before a statement that cannot be interpreted: {tu.u}") from None
                try:
                    return self.undecidable(s, tu.u)
                finally:
                    self.in_try += 1
            except MATLAB_ERRORS as exc:
                self.in_try -= 1
                try:
                    if s.ident:
                        sc.vars[s.ident] = _err_struct(exc)
                    return self.run_block(s.handler)
                finally:
                    self.in_try += 1
            finally:
                self.in_try -= 1
        if t is Break:
            raise _BreakSig
        if t is Continue:
            raise _ContinueSig
        if t is Return:
            raise _ReturnSig
        raise self.error(f"unsupported MATLAB statement in the .mod file: {s.text!r}")

    def exec_dyn(self, s):
        st = self.statements[s.k]
        kind = st["statementName"]
        self.last_k = s.k
        if self.oo_matlab_unknown and kind in _USES_OO and not (kind not in _USES_OO_PATHS and not self.oo_xfailed
                                                                and self._guess_free()):
            raise self.error(f"the Dynare statement <{kind}> starts from oo_.steady_state / oo_.exo_steady_state, which "
                             f"MATLAB code changed in a way pydyn cannot reproduce: {self.oo_matlab_unknown}")
        m, ws, h = self.model, self.sc.vars, self.host
        s.text = f"<{kind}{' ' + st['name'] if kind == 'param_init' else ''}>"
        if kind in _EVALUATED_KINDS:
            payload = st.get("value", "") if kind == "param_init" else st
            ids = set(re.findall(r"[A-Za-z_]\w*", payload if isinstance(payload, str) else _json_text(payload)))
            ids -= set(m._ie) | set(m._ix)
            bad = sorted(n for n in ids if type(ws.get(n)) is Tainted and n not in m._ip)
            if bad:
                raise self.error(f"the Dynare statement {s.text} uses the MATLAB variable(s) {bad}, whose value pydyn "
                                 f"could not compute: {ws[bad[0]].why}")
            badp = sorted(n for n in ids if n in m._ip and m._ip[n] in h.tainted)
            if badp:
                raise self.error(f"the Dynare statement {s.text} uses parameter(s) {badp}, whose value at this point "
                                 f"pydyn does not know: {h.taint_why}")
        try:
            m._exec_statement(st)
            m._record_calibration(st)
        except (NameError, TypeError, ValueError, SyntaxError) as exc:
            raise self.error(f"cannot evaluate the Dynare statement {s.text}: {exc}") from None
        if kind == "param_init":
            i = m._ip[st["name"]]
            h.tainted.discard(i)
            h.nwrites += 1
            ws[st["name"]] = _F(m.params[i])         # Dynare's driver also creates this workspace variable
        elif kind in ("estimated_params", "osr_params"):
            if st.get("overwrite"):
                self.est_params.clear()
            self.est_params |= {n for n in re.findall(r"[A-Za-z_]\w*", _json_text(st)) if n in m._ip}
        elif kind == "estimated_params_remove":
            pass
        if kind not in _OPTION_FREE_KINDS:
            self.host.options.defaults_valid = False       # Dynare commands change options_
            self.host.options.forget(st.get("options", {}))
        if kind == "steady":
            self.on_solve(True)
            self.shadow_results(kind)
        elif kind == "stoch_simul":
            self.on_solve(False)
            self.shadow_results(kind)
        elif kind in ("check", "resid"):
            pass                                            # these do not write M_.params back
        elif kind not in DECL_KINDS:
            self.after_compute(kind, f"it may have been changed by '{kind}'")

    # ---- what 'steady' and 'stoch_simul' leave in M_ and oo_
    def _steady_at(self, params, oo):
        """Steady state for the calibration and starting values Dynare had at a 'steady' statement."""
        from .steady import steady_state
        m = self.model
        saved = m.initval
        m.initval = dict(oo)
        try:
            with quiet_numerics():
                # the solver of Dynare's 'steady' command (its solve_algo, default 4: pydyn's port), so that a
                # numerical steady state read by MATLAB code stops where Dynare's does
                return steady_state(m, params=np.array(params, float),
                                    exo=np.array([oo.get(v, 0.0) for v in m.exo_names], float),
                                    solve_algo=int(m.options.get("steady", {}).get("solve_algo", 4)))
        finally:
            m.initval = saved

    def on_solve(self, is_steady):
        """Dynare's steady and stoch_simul store in M_.params the parameters the steady state sets;
        steady also stores the steady state in oo_.steady_state.  Parameters are updated now (an
        analytical steady state is cheap); the steady state itself is only computed if a later
        statement refers to it."""
        m, h = self.model, self.host
        idx = self.ss_params()
        if is_steady and self.pending is not None and not set(m.endo_names) <= self.oo_written:
            self.resolve()              # the new computation starts from the previous steady state
        if idx:
            try:
                ys, p = self._steady_at(m.params, m._oo)
            except Exception as exc:  # noqa: BLE001 - any failure leaves these parameters unknown
                why = f"{type(exc).__name__}: {str(exc)[:150]}"
                h.tainted |= idx
                h.taint_why = f"the steady state could not be computed while loading ({why})"
                if is_steady:
                    self.pending, self.oo_failed = None, h.taint_why
                    self.oo_written = set()
                names = [m.param_names[i] for i in sorted(idx)]
                if not self._ss_warned:
                    self._ss_warned = True
                    warnings.warn(f"the steady state could not be computed while loading ({why}): the parameters it sets "
                                  f"({names[:8]}{'...' if len(names) > 8 else ''}) keep the values of the .mod file, "
                                  "where Dynare's M_.params holds the computed ones")
                return
            for i in idx:
                m.params[i] = p[i]
            h.tainted -= idx
            h.nwrites += 1
            if is_steady:
                for name, v in zip(m.endo_names, ys):
                    m._oo[name] = float(v)
                self.pending, self.oo_failed, self.oo_written, self.oo_numeric = None, None, set(), False
        elif is_steady:
            self.pending = (m.params.copy(), dict(m._oo))
            self.oo_failed, self.oo_written, self.oo_numeric = None, set(), False

    def resolve(self):
        """Compute the steady state of the pending 'steady' statement."""
        m = self.model
        params, oo = self.pending
        self.pending = None
        if m.steady_state_fn is None and m.steady_state_model is None and m.steady_state_file is None:
            self.oo_numeric = True      # values are only as accurate as the nonlinear solver
        try:
            ys, _ = self._steady_at(params, oo)
        except Exception as exc:  # noqa: BLE001
            self.oo_failed = f"{type(exc).__name__}: {str(exc)[:150]}"
            return
        for name, v in zip(m.endo_names, ys):
            if name not in self.oo_written:
                m._oo[name] = float(v)
        if self.oo_written:
            m._set_oo_auxiliary()       # initval/endval blocks after the steady: set_auxiliary_variables

    def oo_unknown(self, why, exo=True):
        """oo_.steady_state (and oo_.exo_steady_state) now hold values pydyn cannot reproduce: a later
        Dynare statement that starts from them is refused (exec_dyn), as is MATLAB code reading them."""
        self.pending, self.oo_failed = None, why
        self.oo_written = set()                 # no value of oo_.steady_state is known any more
        if exo:
            self.oo_xfailed = why
        self.oo_matlab_unknown = why
        self.model._oo_events.append((self.last_k, "unknown", why))

    def _guess_free(self):
        """True when the steady state does not depend on the content of oo_.steady_state: a
        steady_state_model block that sets every declared variable."""
        m = self.model
        if m.steady_state_model is None or m.steady_state_fn is not None:
            return False
        names = set()
        for lhs, _ in m.steady_state_model:
            names.update([lhs] if isinstance(lhs, str) else lhs)
        return set(m.orig_endo_names) <= names

    def _note_numerical(self):
        """MATLAB code read a steady state that pydyn computed numerically (Dynare's differs from it
        by up to the solver tolerance)."""
        from .steady import DYNARE_TOLF
        m = self.model
        tol = float(m.options.get("steady", {}).get("solve_tolf", DYNARE_TOLF))
        m.calibration_tolerance = max(tol, m.calibration_tolerance or 0.0)
        if not self._num_warned:
            self._num_warned = True
            warnings.warn("MATLAB code in the .mod file reads oo_.steady_state after a steady state computed numerically: "
                          "pydyn uses its own solution, which agrees with Dynare's only up to the steady-state "
                          f"tolerance ({tol:.1e}); values computed from it are only that accurate "
                          "(model.calibration_tolerance)")

    def oo_vector(self, name):
        """oo_.steady_state / oo_.exo_steady_state for MATLAB code: the initval/endval values, a
        steady state given by a steady_state_model block or file, or pydyn's numerical solution
        (then model.calibration_tolerance records that later values are only that accurate)."""
        m = self.model
        if name == "exo_steady_state":
            if self.oo_xfailed:
                raise Unsupported(f"oo_.exo_steady_state is not known ({self.oo_xfailed})", "results")
            return ret(np.array([m._oo.get(v, 0.0) for v in m.exo_names], float).reshape(-1, 1))
        if self.pending is not None and not set(m.endo_names) <= self.oo_written:
            self.resolve()
        if self.oo_failed:
            raise Unsupported(f"oo_.steady_state is not known ({self.oo_failed})", "results")
        if self.oo_numeric:
            self._note_numerical()
        return ret(np.array([m._oo.get(v, 0.0) for v in m.endo_names], float).reshape(-1, 1))

    def oo_write(self, name, value):
        """``oo_.steady_state = ...`` / ``oo_.exo_steady_state(i) = ...``: the new content is what later
        Dynare statements see (initval/endval expressions, steady, perfect_foresight_setup, ...)."""
        m = self.model
        names = m.endo_names if name == "steady_state" else m.exo_names
        if type(value) is Tainted:
            arr(value)
        try:
            v = np.asarray(farr(value), float).ravel(order="F")
        except (MatlabError, TypeError, ValueError):
            raise Unsupported(f"oo_.{name} assigned a value that is not numeric", "results") from None
        if v.size != len(names):
            raise Unsupported(f"oo_.{name} assigned {v.size} values for {len(names)} variables", "results")
        if name == "steady_state":
            if self.pending is not None:                     # the computed values are replaced
                self.pending = None
            self.oo_failed, self.oo_numeric = None, False
        else:
            self.oo_xfailed = None
        if not self.oo_failed and not self.oo_xfailed:
            self.oo_matlab_unknown = None
        values = {k: float(x) for k, x in zip(names, v)}
        m._oo.update(values)
        self.oo_written.update(values)
        m._oo_assign(values)
        m._oo_events.append((self.last_k, name, {k: float(x) for k, x in zip(names, v)}))
        self.host.nwrites += 1

    def oo_value(self, name):
        """oo_.steady_state(name) / oo_.exo_steady_state(name) as a Dynare statement would read it now."""
        m = self.model
        if name in m._ix:
            if self.oo_xfailed:
                raise self.error(f"an initval/endval block refers to '{name}', whose value in oo_.exo_steady_state "
                                 f"pydyn does not know ({self.oo_xfailed})")
            return _F(m._oo.get(name, 0.0))
        if name not in self.oo_written:
            if self.pending is not None:
                self.resolve()
            if self.oo_failed:
                raise self.error(f"an initval/endval block refers to '{name}' after 'steady': in Dynare that is the "
                                 f"computed steady state, which pydyn could not compute ({self.oo_failed})")
        return _F(m._oo.get(name, 0.0))

    def shadow_results(self, kind):
        """Dynare commands create workspace variables named after the model's variables."""
        ws, m = self.sc.vars, self.model
        for k in list(ws):
            if k in m._ie or k in m._ix or ("_" in k and k.rsplit("_", 1)[0] in m._ie):
                if type(ws[k]) is not Tainted and k not in m._ip:
                    ws[k] = Tainted(f"Dynare's '{kind}' may overwrite this workspace variable")
                    self.any_taint = True

    def eval_value(self, text, local=None, vector=False):
        """Value of an expression in a Dynare statement, computed by the MATLAB interpreter (it
        indexes a MATLAB matrix, calls a MATLAB function, or its plain evaluation was not finite).
        Parameter names mean M_.params, as in the driver file Dynare writes. ``vector=True``
        accepts a vector (returned as a 1-d float array in column-major order)."""
        m, h = self.model, self.host
        try:
            text = str(text)
            cached = _EVAL_CACHE.get(text)
            body, funcs = cached if cached is not None else parse(text)
            if funcs or len(body) != 1 or type(body[0]) is not ExprStmt:
                raise ParseError("not an expression")
            if cached is None and len(_EVAL_CACHE) < 5000:
                _EVAL_CACHE[text] = (body, funcs)
            sc = Scope(dict(self.sc.vars), funcs=self.sc.funcs)
            sc.global_names = set(_HOST_GLOBALS)
            for name in {n.name for n in walk(body[0].e) if type(n) is Id}:
                if name in m._ip:
                    if m._ip[name] in h.tainted:
                        raise Unsupported(f"the value of parameter {name} is unknown ({h.taint_why})", "tainted")
                    sc.vars[name] = _F(m.params[m._ip[name]])
            for k, v in (local or {}).items():
                sc.vars[k] = _F(v)
            with np.errstate(**_ERRSTATE):
                self.I.scope_stack.append(sc)
                try:
                    v = self.I.ev(body[0].e, sc)
                    if vector:
                        a = np.asarray(farr(v), float)
                        if a.ndim == 2 and min(a.shape) > 1:
                            raise MatlabError("value must be a scalar or a vector")
                        return a.ravel(order="F")
                    return float(scalar(v, "value"))
                finally:
                    self.I.scope_stack.pop()
        except (ParseError, Unsupported) as exc:
            raise self.error(f"cannot evaluate {str(text)[:80]!r}: {exc}") from None
        except MATLAB_ERRORS as exc:
            raise self.error(f"MATLAB error while evaluating {str(text)[:80]!r}: {exc}") from None


def _json_text(obj):
    out = []
    stack = [obj]
    while stack:
        o = stack.pop()
        if isinstance(o, str):
            out.append(o)
        elif isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple)):
            stack.extend(o)
    return " ".join(out)


def _root_name(t):
    while type(t) is not Id:
        t = t.base
    return t.name


# ====================================================================== function files
_NARGOUT = [None]


class nargout:
    """Context manager: number of outputs requested from a ``MatlabFunction`` called inside."""

    def __init__(self, n):
        self.n = n

    def __enter__(self):
        _NARGOUT.append(self.n)

    def __exit__(self, *exc):
        _NARGOUT.pop()


def _to_python(v):
    if isinstance(v, (np.float64, float, int)):
        return float(v)
    if isinstance(v, (np.bool_, bool)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.astype(float)
    raise MatlabError(f"a {_class(v)} value was returned where a number is expected")


def _to_matlab(v):
    if isinstance(v, (float, int, np.floating, np.integer)):
        return _F(v)
    if isinstance(v, (bool, np.bool_)):
        return np.bool_(v)
    if isinstance(v, str):
        return v
    a = np.asarray(v, float)
    return ret(a.reshape(-1, 1) if a.ndim == 1 else a)


class InterpretedCodeWarning(UserWarning):
    """A MATLAB file that may run often (a steady-state file, a helper of a ``steady_state_model`` block) runs through the
    interpreter rather than as translated Python: correct, but much slower.  Python's warning registry shows each message once
    (per file); a call made while warnings are silenced does not use that up."""


def _warn_interpreted(path, why, python_route):
    """Warn that ``path`` runs interpreted, why, and how to make it fast (README, "Steady states in Python")."""
    from .dynare_bugs import warn_outer
    warn_outer(f"{Path(path).name} runs through pydyn's MATLAB interpreter, not as translated Python ({why}). The results are "
               f"the same but each call is much slower; during an estimation it runs on every likelihood evaluation. For "
               f"speed, {python_route} (README, \"Steady states in Python\").", InterpretedCodeWarning, stacklevel=2)


_SHOWN_CALLS = frozenset(("disp", "display", "fprintf", "printf", "fdisp", "dprintf", "skipline", "warning"))


def _shows_output(unit, directory, seen):
    """Does the code of ``unit``, or of an .m file of ``directory`` that it names, print: a display function, or an assignment
    with no semicolon?  A static look: steady-state files and the helpers that solvers call run silently."""
    todo = [unit.body] + [f.body for f in unit.funcs.values()]
    while todo:
        n = todo.pop()
        if isinstance(n, (list, tuple)):
            todo.extend(n)
            continue
        if not isinstance(n, Node):
            continue
        if type(n) is Assign and n.echo:
            return True
        if type(n) is Command and n.name in _SHOWN_CALLS - {"warning"}:
            return True
        name = None
        if type(n) is Id:
            name = n.name
        elif type(n) is ExprStmt:
            e = n.e
            head = e.base.name if type(e) is Index and type(e.base) is Id else (e.name if type(e) is Id else None)
            switch = head == "warning" and type(e) is Index and e.args and type(e.args[0]) is Str and e.args[0].v in ("off", "on")
            if head in _SHOWN_CALLS and not switch:
                return True
        if name and name not in seen:
            seen.add(name)
            other = directory / f"{name}.m"
            if other.is_file():
                try:
                    body, funcs = parse(other.read_text(errors="replace"))
                except ParseError:
                    continue
                todo.append(body)
                todo.extend(f.body for f in funcs.values())
        todo.extend(getattr(n, f) for f in n._fields)


def _warn_silent(path):
    from .dynare_bugs import warn_outer
    warn_outer(f"{Path(path).name} prints in MATLAB (disp, fprintf, warning, or a statement with no semicolon); pydyn does not "
               "show the output of steady-state files and of the functions that solvers call", UserWarning, stacklevel=2)


class MatlabFunction:
    """A MATLAB function file as a Python callable (numbers in, numbers out).

    The file is translated to Python when it only uses scalar code; otherwise it is interpreted."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.stem
        self.mode = None            # "compiled" or "interpreted", set at the first call
        self.why_interpreted = None
        self._fn = self._unit = self._interp = None

    def _prepare(self):
        try:
            body, funcs = parse(self.path.read_text(errors="replace"))
        except ParseError as exc:
            raise Unsupported(f"{self.path.name} cannot be parsed: {exc}", "syntax") from None
        self._unit = Unit(self.path, body, funcs)
        if self._unit.is_script:
            raise Unsupported(f"{self.path.name} is a script, not a function", "function")
        if _shows_output(self._unit, self.path.parent, {self.name}):
            _warn_silent(self.path)
        self._interp = Interpreter(self.path.parent)
        self._interp.random_ok = False
        try:
            src = _Translator(self._unit, self.path.name).function_module()
            self._fn = _compile(src, self.path)[_pyname(self._unit.main.name)]
            self.mode = "compiled"
        except TranslationError as exc:
            self.mode, self.why_interpreted = "interpreted", str(exc)

    def _python_route(self):
        return (f"if it is called often (for example from a steady_state_model block during an estimation), pass an equivalent "
                f"Python function as functions={{'{self.name}': fn}}")

    def __call__(self, *args):
        if self.mode is None:
            self._prepare()
        n = _NARGOUT[-1] or 1
        if self.mode == "compiled":
            with np.errstate(**_ERRSTATE_COMPILED):
                try:
                    out = self._fn(*[_F(a) for a in args])
                    out = out if isinstance(out, tuple) else (out,)
                    if len(out) < n:
                        raise MatlabError(f"{self.name}: output argument {len(out) + 1} is not assigned")
                    out = [_to_python(v) for v in out[:n]]
                    return out[0] if _NARGOUT[-1] is None else tuple(out)
                except ArithmeticError:
                    pass                # 0/0, overflow, sqrt(-1), ...: the interpreter decides (this call only)
                except _FALLBACK as exc:
                    self.mode, self.why_interpreted = "interpreted", f"{type(exc).__name__}: {exc}"
        if self.why_interpreted:
            _warn_interpreted(self.path, self.why_interpreted, self._python_route())
        with np.errstate(**_ERRSTATE):
            host = None
            if _CONTEXT:                # called while a steady state is computed: "global M_" is readable
                host = Host(_CONTEXT[-1][0], params=_CONTEXT[-1][1])
                host.readonly = True
            I = Interpreter(self.path.parent, host) if host is not None else self._interp
            I.random_ok = False
            I.steps = 0
            try:
                out = I.call_user(self._unit.main, self._unit.funcs, [_to_matlab(a) for a in args], n)
            except ArithmeticError as exc:
                raise Unsupported(f"{self.name}: arithmetic error in the interpreter: {exc}") from None
            out = [_to_python(v) for v in out]
            return out[0] if _NARGOUT[-1] is None else tuple(out)


_CONTEXT = []      # (model, params) while a steady state is being computed


class steady_context:
    """Context manager used by pydyn.steady: MATLAB helpers called inside see these parameters as M_.params."""

    def __init__(self, model, params):
        self.item = (model, params)

    def __enter__(self):
        _CONTEXT.append(self.item)

    def __exit__(self, *exc):
        _CONTEXT.pop()


#: exceptions of translated code that mean "the translation's assumptions do not hold": the
#: interpreter takes over (it either gives the MATLAB result or the proper MATLAB error)
_FALLBACK = (NameError, KeyError, IndexError, TypeError, AttributeError, ValueError)


def _file_failure(err, ys, params=None):
    """info = [19, NaN] of evaluate_steady_state_file.m when the file returns check ~= 0: the point it returned goes with the code."""
    try:
        err.ys = np.array(farr(ys), float).ravel(order="F")
    except (TypeError, ValueError, Unsupported):
        return err
    if params is not None:
        err.params = np.array(params, float)
    return err


_SS_ROUTE = "pass an equivalent Python function as steady_state_fn=... to pydyn.dynare() or pydyn.Model()"


class SteadyStateFile:
    """``<model>_steadystate.m`` as a pydyn ``steady_state_fn``: ``f(model, params, exo) -> (ys, params)``."""

    def __init__(self, path):
        self.path = Path(path)
        self.mode = None
        self.why_interpreted = None
        self.source = None          # Python source used when mode == "compiled"
        self._fn = self._unit = None
        self._static = {}

    def _prepare(self):
        try:
            body, funcs = parse(self.path.read_text(errors="replace"))
        except ParseError as exc:
            raise Unsupported(f"{self.path.name} cannot be parsed: {exc}", "syntax") from None
        self._unit = Unit(self.path, body, funcs)
        main = self._unit.main
        if main is None:
            raise Unsupported(f"{self.path.name} is not a function file", "function")
        if _shows_output(self._unit, self.path.parent, {self.path.stem}):
            _warn_silent(self.path)
        try:
            self.source = _Translator(self._unit, self.path.name).steady_state_module()
            self._fn = _compile(self.source, self.path)["steady_state"]
            self.mode = "compiled"
        except TranslationError as exc:
            self.mode, self.why_interpreted = "interpreted", str(exc)

    def __call__(self, model, params, exo):
        from .steady import SteadyStateCodeError, SteadyStateError
        if self.mode is None:
            self._prepare()
        if self.mode == "compiled":
            with np.errstate(**_ERRSTATE_COMPILED):
                try:
                    return self._fn(model, params, exo)
                except ArithmeticError:
                    pass                # 0/0, overflow, sqrt(-1), ...: the interpreter decides (this call only)
                except _FALLBACK as exc:
                    self.mode, self.why_interpreted = "interpreted", f"{type(exc).__name__}: {exc}"
                except SteadyStateError:
                    raise
                except MATLAB_ERRORS as exc:
                    raise SteadyStateCodeError(f"{self.path.name}: MATLAB error: {exc}") from None
        if self.why_interpreted:
            _warn_interpreted(self.path, self.why_interpreted, _SS_ROUTE)
        with np.errstate(**_ERRSTATE):
            try:
                return self._interpret(model, params, exo)
            except MATLAB_ERRORS as exc:
                raise SteadyStateCodeError(f"{self.path.name}: MATLAB error: {exc}") from None
            except ArithmeticError as exc:
                raise Unsupported(f"arithmetic error in the interpreter: {exc}") from None

    def _interpret(self, model, params, exo):
        from .steady import SteadyStateError
        main = self._unit.main
        host = Host(model, params=params)
        host.readonly = True
        I = Interpreter(self.path.parent, host)
        I.random_ok = False
        M_ = host.M.snapshot()
        ys0 = np.array([model.initval.get(v, 0.0) for v in model.endo_names], float).reshape(-1, 1)
        # Dynare 7 calls [ys, params, info] = f(ys, exo, M_, options_): a file declaring fewer inputs or
        # outputs fails there with MATLAB's "called with too many inputs/outputs", and so it does here
        opts = host.options.snapshot()
        from .optimal_policy import _instrument_names       # options_.instruments of ramsey_model(instruments=(...))
        ins = _instrument_names(model)
        if ins:
            opts["instruments"] = Cell([str(n) for n in ins], (len(ins), 1))
        args = [ret(ys0), ret(np.asarray(exo, float).reshape(-1, 1)), M_, opts]
        ys, new, check = I.call_user(main, self._unit.funcs, args, 3)
        if truth(check):
            raise _file_failure(SteadyStateError(f"{self.path.name} signalled failure (check = {float(scalar(check)):g})", 19), ys, params)
        new = farr(new).ravel(order="F")
        if new.size != len(model.param_names):
            raise SteadyStateError(f"{self.path.name} returned {new.size} parameters, the model has {len(model.param_names)}")
        return farr(ys).ravel(order="F"), new


# ====================================================================== translation to Python
class _RT:
    """Run-time helpers of translated code (``rt.<name>``)."""
    MatlabError = MatlabError
    MATLAB_ERRORS = MATLAB_ERRORS       # (MatlabError,): arithmetic events are left to the caller
    exp, log = staticmethod(_libm(np.exp, math.exp)), staticmethod(_libm(np.log, math.log))      # the C library's exp, log
    sqrt, abs = np.sqrt, np.abs

    def __getattr__(self, name):
        f = BUILTINS.get(name)
        if f is None:
            raise AttributeError(name)

        def call(*args):
            try:
                r = f(None, list(args), 1)
            except _Lacks as exc:
                raise _refused(name, exc) from exc
            return r[0] if type(r) is list else r
        setattr(self, name, call)
        return call

    @staticmethod
    def multi(name, nout, *args):
        """Built-in called with ``nout`` outputs."""
        try:
            r = BUILTINS[name](None, list(args), nout)
        except _Lacks as exc:
            raise _refused(name, exc) from exc
        r = r if type(r) is list else [r]
        if len(r) < nout:
            raise MatlabError(f"{name}: too many outputs requested")
        return r[:nout]

    @staticmethod
    def true(x):
        return truth(x)

    @staticmethod
    def irange(a, b, step=1.0):
        r = colon(a, step, b)
        if r.size == 0:
            # MATLAB leaves the loop variable empty: not expressible with scalars, the interpreter takes over
            raise FloatingPointError("for loop over an empty range")
        return [_F(v) for v in r.ravel()]

    @staticmethod
    def ix(k, n):
        """0-based position for the MATLAB index k into a vector of length n."""
        if k != int(k) or k < 1:
            raise MatlabError("subscript indices must be positive integers")
        if k > n:
            raise IndexError("index beyond the end of the vector")
        return int(k) - 1

    @staticmethod
    def initial_ys(model):
        return np.array([model.initval.get(v, 0.0) for v in model.endo_names], float)

    @staticmethod
    def orig_endo_nbr(model):
        return model.raw.get("orig_endo_nbr", model.n_endo)

    @staticmethod
    def collect_params(model, p, loc, names):
        """``params(i) = <variable named like parameter i>`` for every parameter."""
        out = np.empty(len(model.param_names))
        for i, n in enumerate(model.param_names):
            py = names.get(n)
            out[i] = loc[py] if py is not None and py in loc else p[n]
        return out

    @staticmethod
    def collect_ys(model, ys, loc, names, n):
        ys = np.array(ys, float)
        for i, v in enumerate(model.endo_names[:int(n)]):
            py = names.get(v)
            if py is None or py not in loc:
                raise MatlabError(f"the steady-state file does not define '{v}'")
            ys[i] = loc[py]
        return ys

    @staticmethod
    def outs(loc, *names):
        out = []
        for n in names:
            if n not in loc:
                break
            out.append(loc[n])
        return tuple(out)

    @staticmethod
    def finish(ys, params, check, name="steady-state file"):
        from .steady import SteadyStateError
        if truth(check):
            raise _file_failure(SteadyStateError(f"{name} signalled failure (check = {float(check):g})", 19), ys)
        return np.asarray(ys, float), np.asarray(params, float)


rt = _RT()
_PY_BUILTINS = {"float": float, "len": len, "locals": locals, "bool": bool, "int": int, "dict": dict, "zip": zip}
_RESERVED = set(keyword.kwlist) | set(_PY_BUILTINS) | {"np", "rt", "model", "params_in", "exo_in", "steady_state",
                                                       "True", "False", "None"}


def _pyname(name):
    if not re.fullmatch(r"[A-Za-z]\w*", name):
        raise TranslationError(f"bad identifier {name!r}")
    # injective: lambda -> lambda_, lambda_ -> lambda__ (names used by the generated code start with "_")
    return name + "_" if name.rstrip("_") in _RESERVED else name


def _compile(src, path):
    body = "\n".join(l for l in src.split("\n") if not l.startswith(("import ", "from ")))
    ns = {"__builtins__": {}, "np": np, "rt": rt, **_PY_BUILTINS}
    exec(compile(body, f"<pydyn.matlab translation of {Path(path).name}>", "exec"), ns)  # noqa: S102 - generated from a validated syntax tree
    return ns


_NUMFUNCS = {"exp", "log", "sqrt", "abs", "log2", "log10", "sign", "floor", "ceil", "fix", "round", "sin", "cos", "tan",
             "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "gamma", "gammaln", "erf", "erfc",
             "log1p", "expm1", "factorial", "normcdf", "normpdf", "norminv", "max", "min", "mod", "rem", "atan2",
             "nthroot", "hypot", "power", "times", "plus", "minus", "rdivide", "real", "double"}
_BOOLFUNCS = {"isnan", "isinf", "isfinite"}
_CONSTS = {"pi": "np.pi", "Inf": "np.inf", "inf": "np.inf", "NaN": "np.nan", "nan": "np.nan", "eps": "np.finfo(float).eps",
           "true": "True", "false": "False"}
_SILENT = {"disp", "display", "fprintf", "printf", "warning", "skipline", "dprintf", "tic", "fflush"}
_ATOM, _POW, _UNA, _MUL, _ADD, _CMP, _NOT, _AND, _OR, _LAM = 100, 90, 80, 70, 60, 50, 45, 40, 30, 10


class _Translator:
    """Emit Python for a function file whose code is scalar (see ``translate_steady_state``)."""

    def __init__(self, unit, filename):
        self.unit, self.filename = unit, filename
        self.funcs = unit.funcs
        if unit.is_script or unit.body:
            raise TranslationError("not a pure function file")
        if any(type(x) is not FuncDef for x in self.funcs.values()):
            raise TranslationError("nested functions")
        for f in self.funcs:
            _pyname(f)

    # ---- helpers
    def fail(self, msg, node=None):
        raise TranslationError(msg)

    @staticmethod
    def par(x, level):
        return f"({x[0]})" if x[2] < level else x[0]

    def num(self, x):
        """Code of a numeric (float) expression."""
        if x[1] == "bool":
            return (f"float({x[0]})", "num", _ATOM)
        if x[1] != "num":
            self.fail(f"a {x[1]} value is used as a number")
        return x

    def cond(self, x):
        if x[1] == "bool":
            return x
        if x[1] == "num":
            return (f"rt.true({x[0]})", "bool", _ATOM)
        self.fail(f"a {x[1]} value is used as a condition")

    # ---- expressions: returns (code, type, precedence[, is_literal])
    def ex(self, n, env):
        t = type(n)
        if t is Num:
            v = float(n.v)
            return (repr(v), "num", _ATOM if v >= 0 else _UNA, True)
        if t is Str:
            if n.dq:
                self.fail("string object")
            return (repr(n.v), "str", _ATOM)
        if t is Id:
            ty = env.get(n.name)
            if ty is not None:
                return (_pyname(n.name), ty, _ATOM)
            if n.name in _CONSTS and n.name not in self.maybe_params:
                return (_CONSTS[n.name], "bool" if n.name in ("true", "false") else "num", _ATOM)
            if n.name in self.maybe_params:
                return (_pyname(n.name), "num", _ATOM)
            self.fail(f"'{n.name}' is not a known variable")
        if t is Unop:
            if n.op == "()":
                x = self.ex(n.e, env)
                return (f"({x[0]})", x[1], _ATOM) + tuple(x[3:])
            if n.op == "'":
                x = self.ex(n.e, env)
                if x[1] not in ("num", "bool"):
                    self.fail("transpose of a non-scalar")
                return x
            if n.op == "~":
                x = self.cond(self.ex(n.e, env))
                return (f"not {self.par(x, _NOT)}", "bool", _NOT)
            x = self.num(self.ex(n.e, env))
            if n.op == "+":
                return x
            return (f"-{self.par(x, _UNA)}", "num", _UNA) + tuple(x[3:])
        if t is Binop:
            op = n.op
            if op in ("&&", "||", "&", "|"):
                a, b = self.cond(self.ex(n.l, env)), self.cond(self.ex(n.r, env))
                if op in ("&&", "&"):
                    return (f"{self.par(a, _AND)} and {self.par(b, _AND + 1)}", "bool", _AND)
                return (f"{self.par(a, _OR)} or {self.par(b, _OR + 1)}", "bool", _OR)
            a, b = self.ex(n.l, env), self.ex(n.r, env)
            if op in ("==", "~=") and a[1] == "str" and b[1] == "str":
                self.fail("comparison of char arrays")
            a, b = self.num(a), self.num(b)
            lit = len(a) > 3 and len(b) > 3
            if op in ("<", ">", "<=", ">=", "==", "~="):
                return (f"{self.par(a, _CMP + 1)} {'!=' if op == '~=' else op} {self.par(b, _CMP + 1)}", "bool", _CMP)
            if op in ("+", "-"):
                return (f"{self.par(a, _ADD)} {op} {self.par(b, _ADD + 1)}", "num", _ADD) + ((True,) if lit else ())
            if op in ("*", ".*"):
                return (f"{self.par(a, _MUL)}*{self.par(b, _MUL + 1)}", "num", _MUL) + ((True,) if lit else ())
            if op in ("/", "./", "\\", ".\\"):
                if op in ("\\", ".\\"):
                    a, b = b, a
                left = f"np.float64({a[0]})" if lit else self.par(a, _MUL)
                return (f"{left}/{self.par(b, _MUL + 1)}", "num", _MUL)
            if op in ("^", ".^"):
                left = f"np.float64({a[0]})" if lit else self.par(a, _ATOM)
                return (f"{left}**{self.par(b, _UNA)}", "num", _POW)
            self.fail(f"operator {op}")
        if t is AnonFunc:
            return self.lam(n, env)
        if t is Field:
            return self.field(n, env)
        if t is Index:
            return self.index(n, env)
        if t is Matrix and len(n.rows) == 1 and len(n.rows[0]) == 1:
            return self.ex(n.rows[0][0], env)
        self.fail(f"{t.__name__} expression")

    def lam(self, n, env):
        inner = dict(env)
        for p in n.params:
            inner[p] = "num"
        body = self.f64(self.num(self.ex(n.body, inner)))
        return (f"lambda {', '.join(_pyname(p) for p in n.params)}: {body[0]}", "fn", _LAM)

    def field(self, n, env):
        if type(n.base) is Id and n.base.name == self.M and n.name is not None and n.base.name not in env:
            if n.name == "params":
                return ("_m_params", "vec", _ATOM)
            code = {"param_nbr": "float(len(_m_params))", "orig_endo_nbr": "float(rt.orig_endo_nbr(model))",
                    "endo_nbr": "float(model.n_endo)", "exo_nbr": "float(model.n_exo)"}.get(n.name)
            if code:
                return (code, "num", _ATOM)
        self.fail("field access other than M_.params and the M_ counters")

    def args_num(self, args, env):
        return ", ".join(self.f64(self.num(self.ex(a, env)))[0] for a in args)

    @staticmethod
    def f64(x):
        """Literals stay numpy scalars when stored or passed on (1/0 must be Inf, not ZeroDivisionError)."""
        return (f"np.float64({x[0]})", x[1], _ATOM) if len(x) > 3 else x

    def solver_args(self, name, args, env):
        if len(args) < 2 or len(args) > 3:
            self.fail(f"{name} with {len(args)} arguments")
        f = self.ex(args[0], env) if type(args[0]) is not FuncHandle else self.handle(args[0])
        if f[1] != "fn":
            self.fail(f"first argument of {name} must be a function handle")
        out = [f"({f[0]})" if f[2] == _LAM else f[0], self.num(self.ex(args[1], env))[0]]
        if len(args) == 3:
            o = self.ex(args[2], env)
            if o[1] != "opts":
                self.fail("solver options must come from optimset")
            out.append(o[0])
        return ", ".join(out)

    def handle(self, n):
        if n.name in self.funcs:
            return (_pyname(n.name) if len(self.funcs[n.name].outs) == 1 else f"(lambda *a: {_pyname(n.name)}(*a)[0])", "fn", _ATOM)
        self.fail(f"handle to {n.name}")

    def optimset(self, args, env):
        parts = []
        for a in args:
            x = self.ex(a, env)
            if x[1] not in ("str", "num", "bool", "opts"):
                self.fail("optimset argument")
            parts.append(x[0])
        return (f"rt.optimset({', '.join(parts)})", "opts", _ATOM)

    def vec_len(self, n, env):
        """Code for the length of a vector-valued expression used in zeros(size(v)) etc."""
        x = self.ex(n, env)
        if x[1] != "vec":
            self.fail("size of a non-vector")
        return f"len({x[0]})"

    def index(self, n, env):
        if n.brace:
            self.fail("cell indexing")
        b = n.base
        if type(b) is Field:
            x = self.field(b, env)
            if x[1] == "vec" and len(n.args) == 1:
                return (f"{x[0]}[{self.pos(n.args[0], env, x[0])}]", "num", _ATOM)
            self.fail("indexing")
        if type(b) is not Id:
            self.fail("indexing of an expression")
        name, args = b.name, n.args
        ty = env.get(name)
        if ty == "vec":
            if len(args) == 2 and type(args[1]) is Num and args[1].v == 1:
                args = args[:1]
            if len(args) != 1 or type(args[0]) is ColonAll:
                self.fail("vector indexing other than v(k)")
            return (f"{_pyname(name)}[{self.pos(args[0], env, _pyname(name))}]", "num", _ATOM)
        if ty == "fn":
            return (f"{_pyname(name)}({self.args_num(args, env)})", "num", _ATOM)
        if ty is not None or name in self.maybe_params:
            if len(args) == 1 and type(args[0]) is Num and args[0].v == 1 and ty in (None, "num"):
                return (_pyname(name), "num", _ATOM)
            self.fail(f"indexing of the scalar '{name}'")
        if name in self.funcs:
            f = self.funcs[name]
            if len(args) > len(f.ins) or not f.outs:
                self.fail(f"call of {name}")
            code = f"{_pyname(name)}({self.args_num(args, env)})"
            return (code if len(f.outs) == 1 else code + "[0]", "num", _ATOM)
        if name in ("fzero", "fsolve"):
            return (f"rt.multi({name!r}, 1, {self.solver_args(name, args, env)})[0]", "num", _ATOM)
        if name in ("optimset", "optimoptions"):
            return self.optimset(args, env)
        if name in _NUMFUNCS or name in _BOOLFUNCS:
            if name in ("max", "min") and len(args) != 2:
                self.fail(f"{name} with {len(args)} arguments")
            return (f"rt.{name}({self.args_num(args, env)})", "bool" if name in _BOOLFUNCS else "num", _ATOM)
        if name == "isreal" and len(args) == 1:
            self.num(self.ex(args[0], env))
            return ("True", "bool", _ATOM)
        if name in ("length", "numel") and len(args) == 1:
            return (f"float({self.vec_len(args[0], env)})", "num", _ATOM)
        if name == "size" and len(args) == 2 and type(args[1]) is Num and args[1].v == 1:
            return (f"float({self.vec_len(args[0], env)})", "num", _ATOM)
        if name in ("zeros", "ones", "NaN", "nan", "Inf", "inf") and not args:
            return ({"zeros": "0.0", "ones": "1.0"}.get(name, _CONSTS.get(name)), "num", _ATOM)
        self.fail(f"call of '{name}'")

    def pos(self, a, env, vec):
        """0-based index code for the MATLAB index expression ``a`` into vector ``vec``."""
        if type(a) is Num:
            k = float(a.v)
            if k != int(k) or k < 1:
                self.fail("bad constant index")
            return str(int(k) - 1)
        if type(a) in (ColonAll, End, Range):
            self.fail("index with ':' or 'end'")
        return f"rt.ix({self.num(self.ex(a, env))[0]}, len({vec}))"

    def vec_expr(self, n, env):
        """Code of an expression that creates a column vector, or None."""
        if type(n) is Field:
            x = self.field(n, env)
            return f"{x[0]}.copy()" if x[1] == "vec" else None
        if type(n) is Id and env.get(n.name) == "vec":
            return f"{_pyname(n.name)}.copy()"
        if type(n) is Index and type(n.base) is Id and n.base.name in ("zeros", "ones", "NaN", "nan") and n.base.name not in env:
            fill = {"zeros": "0.0", "ones": "1.0"}.get(n.base.name, "np.nan")
            a = n.args
            if len(a) == 2 and type(a[1]) is Num and a[1].v == 1:
                return f"np.full(int({self.num(self.ex(a[0], env))[0]}), {fill})"
            if len(a) == 1 and type(a[0]) is Index and type(a[0].base) is Id and a[0].base.name == "size" and len(a[0].args) == 1:
                return f"np.full({self.vec_len(a[0].args[0], env)}, {fill})"
            if len(a) >= 1:
                self.fail("matrix creation")
        return None

    # ---- statements
    def setvar(self, name, ty, env):
        old = env.get(name)
        if old is not None and old != ty and not ({old, ty} <= {"num", "bool"}):
            self.fail(f"'{name}' changes type ({old} -> {ty})")
        env[name] = "num" if {old, ty} == {"num", "bool"} else ty
        self.assigned.add(name)

    def block(self, stmts, env, ind):
        out = []
        for s in stmts:
            out += self.stmt(s, env, ind)
        if not any(not l.lstrip().startswith("#") for l in out):      # only comments (silenced disp/fprintf): Python needs a statement
            out.append(ind + "pass")
        return out

    def stmt(self, s, env, ind):
        t = type(s)
        if t is Assign:
            return self.assign(s, env, ind)
        if t is ExprStmt:
            e = s.e
            head = e.base.name if type(e) is Index and type(e.base) is Id else (e.name if type(e) is Id else None)
            if head in _SILENT and head not in env:
                return [f"{ind}# {' '.join(s.text.split())[:90]}"]
            if head == "error" and type(e) is Index:
                parts = [self.ex(a, env) for a in e.args]
                if any(p[1] not in ("str", "num", "bool") for p in parts):
                    self.fail("error() arguments")
                return [f"{ind}rt.error({', '.join(p[0] for p in parts)})"]
            self.fail(f"statement {' '.join(s.text.split())[:50]!r}")
        if t is If:
            out = []
            for k, (c, body) in enumerate(s.clauses):
                out.append(f"{ind}{'if' if k == 0 else 'elif'} {self.cond(self.ex(c, env))[0]}:")
                out += self.block(body, env, ind + "    ")
            if s.orelse:
                out.append(f"{ind}else:")
                out += self.block(s.orelse, env, ind + "    ")
            return out
        if t is While:
            self.loop_depth += 1
            out = [f"{ind}while {self.cond(self.ex(s.cond, env))[0]}:"] + self.block(s.body, env, ind + "    ")
            self.loop_depth -= 1
            return out
        if t is For:
            idiom = self.idiom(s, env, ind) if self.ss else None
            if idiom is not None:
                return idiom
            e = s.e
            if type(e) is Unop and e.op == "()":
                e = e.e
            if type(e) is not Range or s.var is None:
                self.fail("for loop over something else than a range")
            a, c = self.num(self.ex(e.a, env))[0], self.num(self.ex(e.c, env))[0]
            rng = f"rt.irange({a}, {c})" if e.b is None else f"rt.irange({a}, {c}, {self.num(self.ex(e.b, env))[0]})"
            self.setvar(s.var, "num", env)
            self.loop_depth += 1
            out = [f"{ind}for {_pyname(s.var)} in {rng}:"] + self.block(s.body, env, ind + "    ")
            self.loop_depth -= 1
            return out
        if t is Try:
            if s.ident:
                self.fail("catch with an identifier")
            out = [f"{ind}try:"] + self.block(s.body, env, ind + "    ")
            out += [f"{ind}except rt.MATLAB_ERRORS:"] + self.block(s.handler, env, ind + "    ")
            return out
        if t is Break:
            return [ind + "break"]
        if t is Continue:
            return [ind + "continue"]
        if t is Return:
            return [ind + self.ret_code]
        if t is Command and s.name in _SILENT:
            return []
        self.fail(f"statement {' '.join(str(getattr(s, 'text', t.__name__)).split())[:50]!r}")

    def assign(self, s, env, ind):
        tg = s.targets
        rhs = s.rhs
        if len(tg) > 1:
            if type(rhs) is not Index or type(rhs.base) is not Id or rhs.base.name in env:
                self.fail("multiple assignment from something else than a function call")
            name = rhs.base.name
            names = []
            for x in tg:
                if x is None:
                    names.append("_")
                elif type(x) is Id:
                    names.append(_pyname(x.name))
                else:
                    self.fail("indexed target in a multiple assignment")
            if name in ("fzero", "fsolve"):
                code = f"rt.multi({name!r}, {len(tg)}, {self.solver_args(name, rhs.args, env)})"
                types = ["num", "num", "num", "opts"]
            elif name == "csolve":
                self.fail("csolve")
            elif name in self.funcs:
                f = self.funcs[name]
                if len(tg) > len(f.outs) or len(rhs.args) > len(f.ins):
                    self.fail(f"call of {name}")
                code = f"{_pyname(name)}({self.args_num(rhs.args, env)})[:{len(tg)}]"
                types = ["num"] * len(tg)
            else:
                self.fail(f"multiple outputs of '{name}'")
            for x, ty in zip(tg, types):
                if x is not None:
                    self.setvar(x.name, ty, env)
            return [f"{ind}{', '.join(names)} = {code}"]
        x = tg[0]
        if type(x) is Id:
            v = self.vec_expr(rhs, env)
            if v is not None:
                self.setvar(x.name, "vec", env)
                return [f"{ind}{_pyname(x.name)} = {v}"]
            if type(rhs) is AnonFunc:
                if self.loop_depth:
                    self.fail("function handle created inside a loop")
                self.stored_handles.append((x.name, {i.name for i in walk(rhs.body) if type(i) is Id} - set(rhs.params)))
            r = self.ex(rhs, env)
            if r[1] == "vec":
                self.fail("vector expression")
            for nm, captured in self.stored_handles:
                if x.name in captured and nm != x.name:
                    self.fail(f"'{x.name}' is reassigned after being captured by the function handle '{nm}'")
            if r[1] == "bool":
                r = (f"np.float64({r[0]})", "num", _ATOM)
            elif r[1] == "num":
                r = self.f64(r)
            self.setvar(x.name, r[1], env)
            return [f"{ind}{_pyname(x.name)} = {r[0]}"]
        if type(x) is Index and not x.brace and type(x.base) is Id and env.get(x.base.name) == "vec":
            args = x.args
            if len(args) == 2 and type(args[1]) is Num and args[1].v == 1:
                args = args[:1]
            if len(args) != 1:
                self.fail("vector assignment other than v(k) = x")
            v = _pyname(x.base.name)
            return [f"{ind}{v}[{self.pos(args[0], env, v)}] = {self.f64(self.num(self.ex(rhs, env)))[0]}"]
        self.fail(f"assignment {' '.join(s.text.split())[:50]!r}")

    # ---- functions
    def function(self, f, ss=False):
        self.ss, self.loop_depth, self.assigned, self.stored_handles = ss, 0, set(), []
        self.maybe_params = set()
        self.M = None
        env = {}
        if any(i in ("varargin", "~") for i in f.ins) or "varargout" in f.outs:
            self.fail("varargin/varargout")
        for i in f.ins:
            env[i] = "num"
        if len(f.outs) == 1:
            self.ret_code = f"return {_pyname(f.outs[0])}"
        else:
            self.ret_code = "return rt.outs(locals(), " + ", ".join(repr(_pyname(o)) for o in f.outs) + ")"
        if any(n.name in ("nargin", "nargout") for n in walk(f.body) if type(n) is Id):
            self.fail("nargin/nargout")
        lines = [f"def {_pyname(f.name)}({', '.join(_pyname(i) for i in f.ins)}):"]
        lines += self.block(f.body, env, "    ")
        lines.append("    " + self.ret_code)
        return lines

    def header(self, what):
        return [f'"""Python translation of {self.filename}, generated by pydyn.matlab ({what}).',
                "", "Scalars are numpy float64 values, so that arithmetic follows IEEE rules as in MATLAB (x/0 is Inf).",
                'Run inside ``with np.errstate(invalid="raise", divide="ignore", over="ignore")`` to turn results',
                'that MATLAB would make complex or NaN (sqrt(-1), 0/0) into errors, as pydyn does."""',
                "import numpy as np", "from pydyn.matlab import rt", ""]

    def function_module(self):
        lines = self.header("function file")
        for f in self.funcs.values():
            lines += self.function(f) + ["", ""]
        return "\n".join(lines).rstrip() + "\n"

    # ---- steady-state files
    def bound(self, e, env):
        """Symbolic value of a loop bound: 'param', 'orig' or 'endo'."""
        if type(e) is Id:
            return self.symbols.get(e.name)
        if type(e) is Field and type(e.base) is Id and e.base.name == self.M:
            return {"param_nbr": "param", "orig_endo_nbr": "orig", "endo_nbr": "endo"}.get(e.name)
        if type(e) is Index and type(e.base) is Id and e.base.name in ("length", "numel") and len(e.args) == 1:
            a = e.args[0]
            if type(a) is Field and type(a.base) is Id and a.base.name == self.M:
                return {"params": "param", "param_names": "param", "endo_names": "endo"}.get(a.name)
        if type(e) is Index and type(e.base) is Id and e.base.name == "size" and len(e.args) == 2 \
                and type(e.args[1]) is Num and e.args[1].v == 1:
            a = e.args[0]
            if type(a) is Field and type(a.base) is Id and a.base.name == self.M:
                return {"params": "param", "param_names": "param", "endo_names": "endo"}.get(a.name)
        return None

    def idiom(self, s, env, ind):
        """The eval loops of the steady-state template; returns Python lines or None."""
        e = s.e
        if type(e) is Unop and e.op == "()":
            e = e.e
        if type(e) is not Range or e.b is not None or type(e.a) is not Num or e.a.v != 1 or not s.body:
            return None
        ev = s.body[-1]
        if not (type(ev) is ExprStmt and type(ev.e) is Index and type(ev.e.base) is Id and ev.e.base.name == "eval"
                and len(ev.e.args) == 1 and type(ev.e.args[0]) is Matrix and len(ev.e.args[0].rows) == 1):
            return None
        which = {}

        def names_of(x):
            if type(x) is Index and x.brace and len(x.args) == 1 and type(x.args[0]) is Id and x.args[0].name == s.var \
                    and type(x.base) is Field and type(x.base.base) is Id and x.base.base.name == self.M:
                return x.base.name
            return None
        for pre in s.body[:-1]:
            if type(pre) is Assign and len(pre.targets) == 1 and type(pre.targets[0]) is Id and names_of(pre.rhs):
                which[pre.targets[0].name] = names_of(pre.rhs)
            else:
                self.fail("unrecognised eval loop")
        pieces, lists = [], set()
        for p in ev.e.args[0].rows[0]:
            if type(p) is Str:
                pieces.append(p.v)
            elif type(p) is Id and p.name in which:
                pieces.append("\0N")
                lists.add(which[p.name])
            elif names_of(p):
                pieces.append("\0N")
                lists.add(names_of(p))
            elif type(p) is Index and type(p.base) is Id and p.base.name in ("int2str", "num2str") and len(p.args) == 1 \
                    and type(p.args[0]) is Id and p.args[0].name == s.var:
                pieces.append("\0I")
            else:
                self.fail("unrecognised eval loop")
        text = "".join(pieces).strip()
        bound = self.bound(e.c, env)
        main = self.unit.main
        M = re.escape(self.M)
        for tmp in list(which) + [s.var]:
            self.setvar(tmp, "str" if tmp in which else "num", env)
            self.idiom_temps.add(tmp)
        if re.fullmatch(rf"\0N\s*=\s*{M}\.params\(\s*\0I\s*\)\s*;?", text) and lists == {"param_names"} and bound == "param":
            if ind != "    " or self.read_done:
                self.fail("parameter loop is not at the top level of the function")
            self.read_done = True
            return ["\0READ"]
        out_p, out_y = main.outs[1], main.outs[0]
        if re.fullmatch(rf"{re.escape(out_p)}\(\s*\0I\s*\)\s*=\s*\0N\s*;?", text) and lists == {"param_names"} and bound == "param":
            if not self.read_done:
                self.fail("parameters written back before being read")
            self.setvar(out_p, "vec", env)
            return [f"{ind}{_pyname(out_p)} = rt.collect_params(model, _m_p, locals(), _m_vars)"]
        if re.fullmatch(rf"{re.escape(out_y)}\(\s*\0I\s*\)\s*=\s*\0N\s*;?", text) and lists == {"endo_names"} and bound in ("orig", "endo"):
            n = "rt.orig_endo_nbr(model)" if bound == "orig" else "model.n_endo"
            return [f"{ind}{_pyname(out_y)} = rt.collect_ys(model, {_pyname(out_y)}, locals(), _m_vars, {n})"]
        self.fail("unrecognised eval loop")

    def steady_state_module(self):
        main = self.unit.main
        if len(main.outs) != 3 or len(main.ins) != 4:
            raise TranslationError("only [ys, params, check] = f(ys, exo, M_, options_) files are translated")
        lines = self.header("steady-state file; use as Model(..., steady_state_fn=steady_state)")
        for f in list(self.funcs.values())[1:]:
            lines += self.function(f) + ["", ""]
        self.ss, self.loop_depth, self.assigned, self.stored_handles = True, 0, set(), []
        self.read_done, self.idiom_temps, self.symbols = False, set(), {}
        self.M = main.ins[2] if len(main.ins) > 2 else "M_"
        opt = main.ins[3] if len(main.ins) > 3 else None
        nodes = list(walk(main.body))
        if opt and any(type(n) is Id and n.name == opt for n in nodes):
            raise TranslationError("the file reads options_")
        if any(type(n) is Global for n in nodes) or any(type(n) is Id and n.name in ("nargin", "nargout") for n in nodes):
            raise TranslationError("global variables or nargin")
        # names that may be parameters: read somewhere, and either never assigned or possibly read first
        assigned = {_root_name(x) for n in nodes if type(n) is Assign for x in n.targets if x is not None}
        assigned |= {n.var for n in nodes if type(n) is For and n.var}
        called = {n.base.name for n in nodes if type(n) is Index and type(n.base) is Id}
        read = {n.name for n in nodes if type(n) is Id}
        known_fn = set(self.funcs) | set(BUILTINS) | set(LAZY)
        special = {self.M, opt, main.ins[0], main.ins[1]}
        has_read_loop = any(type(n) is For and n.body and type(n.body[-1]) is ExprStmt and "eval" in
                            {x.base.name for x in walk(n.body[-1]) if type(x) is Index and type(x.base) is Id} for n in main.body)
        self.maybe_params = set()
        if has_read_loop:
            self.maybe_params = {n for n in read if n not in assigned and n not in special
                                 and not (n in called and n in known_fn) and (n not in known_fn or n in _CONSTS)}
            for n in self.maybe_params & called:
                if n not in _CONSTS:
                    raise TranslationError(f"'{n}' is used like a function but is not one")
        for n in self.maybe_params | assigned:
            _pyname(n)
        # symbols for loop bounds
        for n in main.body:
            if type(n) is Assign and len(n.targets) == 1 and type(n.targets[0]) is Id:
                b = self.bound(n.rhs, {})
                if b and sum(1 for m in nodes if type(m) is Assign and any(x is not None and _root_name(x) == n.targets[0].name for x in m.targets)) == 1:
                    self.symbols[n.targets[0].name] = b
        env = {main.ins[0]: "vec", main.ins[1]: "vec"}
        self.ret_code = f"return rt.finish({_pyname(main.outs[0])}, {_pyname(main.outs[1])}, {_pyname(main.outs[2])}, {self.filename!r})"
        body = []
        pre_declared, order = [], []
        for s in main.body:
            chunk = self.stmt(s, env, "    ")
            if chunk == ["\0READ"]:
                pre_declared = sorted(self.assigned - self.idiom_temps)
                body.append("\0READ")
                continue
            body += chunk
            order.append(s)
        # which variables assigned after the parameter loop may be read before they are assigned?
        cond_load = set(pre_declared)
        if self.read_done:
            definite, seen_read = set(pre_declared), False
            for s in main.body:
                if not seen_read:
                    seen_read = type(s) is For and bool(s.body) and type(s.body[-1]) is ExprStmt and any(
                        type(x) is Index and type(x.base) is Id and x.base.name == "eval" for x in walk(s.body[-1])) \
                        and self.read_done and not any(type(x) is Assign for x in s.body[-1:])
                    continue
                reads = _free_ids(s)
                if type(s) is Assign:
                    reads = _free_ids(s.rhs) | {n for x in s.targets if x is not None and type(x) is not Id for n in _free_ids(x)}
                cond_load |= {n for n in reads if n in assigned and n not in definite and n not in special}
                if type(s) is Assign:
                    definite |= {x.name for x in s.targets if type(x) is Id}
        cond_load -= self.idiom_temps | {main.outs[0], main.outs[1]}
        cond_load = {n for n in cond_load if env.get(n) in ("num", "bool")}
        load = []
        for n in sorted(self.maybe_params):
            if n in _CONSTS:
                load.append(f"    {_pyname(n)} = _m_p.get({n!r}, {_CONSTS[n]})")
            else:
                load.append(f"    {_pyname(n)} = _m_p[{n!r}]")
        for n in sorted(cond_load):
            load.append(f"    if {n!r} in _m_p:")
            load.append(f"        {_pyname(n)} = _m_p[{n!r}]")
        names = sorted((self.maybe_params | {n for n in self.assigned if env.get(n) in ("num", "bool")}) - self.idiom_temps)
        vars_line = "_m_vars = {" + ", ".join(f"{n!r}: {_pyname(n)!r}" for n in names) + "}"
        lines += ["#: MATLAB variable -> Python variable, for the loops that write parameters and variables back",
                  "\n".join(_wrap(vars_line)), "", "",
                  "def steady_state(model, params_in, exo_in):",
                  "    _m_params = np.array(params_in, float)             # M_.params",
                  "    _m_p = dict(zip(model.param_names, _m_params))     # parameters by name",
                  f"    {_pyname(main.ins[0])} = rt.initial_ys(model)                      # initial values of the endogenous variables",
                  f"    {_pyname(main.ins[1])} = np.array(exo_in, float)"]
        for l in body:
            if l == "\0READ":
                lines.append("    # parameters by name (the eval loop over M_.param_names)")
                lines += load
            else:
                lines.append(l)
        lines.append("    " + self.ret_code)
        return "\n".join(lines) + "\n"


def _free_ids(node):
    """Identifiers read in ``node``, without the parameters of anonymous functions."""
    if type(node) is AnonFunc:
        return _free_ids(node.body) - set(node.params)
    if type(node) is Id:
        return {node.name}
    out = set()
    if isinstance(node, Node):
        for f in node._fields:
            out |= _free_ids(getattr(node, f))
    elif isinstance(node, (list, tuple)):
        for x in node:
            out |= _free_ids(x)
    return out


def _wrap(line, width=110):
    out, cur = [], ""
    for part in line.split(", "):
        if len(cur) + len(part) > width and cur:
            out.append(cur.rstrip() + ",")
            cur = "           " + part
        else:
            cur = part if not cur else cur + ", " + part
    out.append(cur)
    return out


def translate_steady_state(path) -> str:
    """Python source equivalent to the MATLAB steady-state file ``path``.

    The source defines ``steady_state(model, params, exo) -> (ys, params)``, to be used as
    ``Model(..., steady_state_fn=steady_state)``.  Raises ``TranslationError`` when the file uses
    MATLAB features outside the scalar subset that can be expressed directly (pydyn then interprets
    the file instead)."""
    path = Path(path)
    try:
        body, funcs = parse(path.read_text(errors="replace"))
    except ParseError as exc:
        raise TranslationError(f"{path.name} cannot be parsed: {exc}") from None
    return _Translator(Unit(path, body, funcs), path.name).steady_state_module()


def helper_functions(mod_dir, names_used, taken=()):
    """``MatlabFunction`` objects for the function files next to the .mod file whose names occur in
    ``names_used`` (and are not in ``taken``)."""
    out = {}
    mod_dir = Path(mod_dir)
    if not mod_dir.is_dir():
        return out
    for p in sorted(mod_dir.glob("*.m")):
        n = p.stem
        if n in names_used and n not in taken and re.fullmatch(r"[A-Za-z_]\w*", n) and not n.endswith("_steadystate"):
            try:
                head = p.read_text(errors="replace")
            except OSError:
                continue
            if re.search(r"^\s*function\b", re.sub(r"(?m)^\s*%.*$", "", head).lstrip()[:200]):
                out[n] = MatlabFunction(p)
    return out


# ---------------------------------------------------------------------- regexp (Octave 8.4 / PCRE semantics)
_RX_OPTS = {"once", "matchcase", "ignorecase", "stringanchors", "lineanchors", "literalspacing", "freespacing",
            "noemptymatch", "emptymatch", "dotall", "dotexceptnewline", "start", "end", "tokenextents", "match",
            "tokens", "names", "split"}
_RX_OUT = ("start", "end", "tokenextents", "match", "tokens", "names", "split")
_RX_ESC_OK = set("dDwWsSbBAntrfa")


def _rx_translate(pat):
    """PCRE pattern (Octave) -> Python ``re`` pattern with the same meaning; anything whose meaning could differ is refused."""
    if not pat.isascii():
        raise Unsupported("regexp with non-ASCII characters", "function")
    out, i, n, in_cls = [], 0, len(pat), False
    while i < n:
        c = pat[i]
        if c == "\\":
            if i + 1 >= n:
                raise Unsupported("regexp: pattern ends with a backslash", "function")
            d = pat[i + 1]
            if d in _RX_ESC_OK:
                out.append("\\" + d)
                i += 2
            elif d == "x":
                m = re.match(r"[0-9A-Fa-f]{2}", pat[i + 2:])
                if not m:
                    raise Unsupported("regexp: \\x escape that is not followed by two hexadecimal digits", "function")
                out.append(pat[i:i + 4])
                i += 4
            elif d in "123456789" and not in_cls:
                if i + 2 < n and pat[i + 2].isdigit():
                    raise Unsupported("regexp: back-reference with several digits", "function")
                out.append("\\" + d)
                i += 2
            elif d in "<>":
                raise Unsupported("regexp: \\< and \\> word boundaries", "function")
            elif not d.isalnum():
                out.append("\\" + d)
                i += 2
            else:
                raise Unsupported(f"regexp: the escape \\{d} (PCRE and Python differ or it is not supported)", "function")
            continue
        if in_cls:
            if c == "[" and pat[i + 1:i + 2] in (":", ".", "="):
                raise Unsupported("regexp: POSIX character classes", "function")
            if c == "]":
                in_cls = False
            out.append("\\[" if c == "[" else c)
            i += 1
            continue
        if c == "[":
            in_cls = True
            out.append("[")
            i += 1
            if pat[i:i + 1] == "^":
                out.append("^")
                i += 1
            if pat[i:i + 1] == "]":                       # a leading ] is a literal in PCRE and in re
                out.append("\\]")
                i += 1
            continue
        if c == "(" and pat[i + 1:i + 2] == "?":
            rest = pat[i + 2:]
            if rest.startswith("<") and not rest.startswith(("<=", "<!")):
                m = re.match(r"<([A-Za-z_]\w*)>", rest)
                if not m:
                    raise Unsupported("regexp: malformed named group", "function")
                out.append(f"(?P<{m.group(1)}>")
                i += 2 + m.end()
            elif rest.startswith(("<=", "<!", ":", "=", "!", ">", "#")):
                out.append("(?")
                i += 2
            elif rest.startswith("P<"):
                out.append("(?")
                i += 2
            else:
                m = re.match(r"([imsx]*)(?:-([imsx]+))?(:|\))", rest)
                if not m or not (m.group(1) or m.group(2)):
                    raise Unsupported("regexp: this (?...) construct is not supported", "function")
                if m.group(3) == ")" and i != 0:
                    raise Unsupported("regexp: an inline option group inside the pattern (PCRE and Python scope it differently)", "function")
                out.append("(?")
                i += 2
            continue
        if c == "{" and pat[i + 1:i + 2] == ",":
            raise Unsupported("regexp: {,n} (a literal in PCRE, a quantifier in Python)", "function")
        out.append(c)
        i += 1
    if in_cls:
        raise Unsupported("regexp: unterminated character class", "function")
    return "".join(out)


def _rx_one(s, pat, o):
    """All outputs of one string / one pattern: a dict keyed by _RX_OUT, with the 'once' variants where asked."""
    if not isinstance(s, str) or not isinstance(pat, str):
        raise Unsupported("regexp: arguments that are not strings or cell arrays of strings (Octave converts numbers with a warning)", "function")
    if not s.isascii():
        raise Unsupported("regexp on non-ASCII text", "function")
    flags = re.ASCII
    if o["dotall"]:
        flags |= re.S
    if o["ignorecase"]:
        flags |= re.I
    if o["lineanchors"]:
        flags |= re.M
    if o["freespacing"]:
        flags |= re.X
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            rx = re.compile(_rx_translate(pat), flags)
        except re.error as e:
            raise Unsupported(f"regexp: the pattern is not supported ({e})", "function") from None
    names = {v: k for k, v in rx.groupindex.items()}
    once = o["once"]
    ng = rx.groups
    matches, idx = [], 0
    while idx <= len(s):
        m = rx.search(s, idx)
        if m is None:
            break
        if m.end() <= m.start():
            if o["emptymatch"]:
                matches.append(m)
            idx = m.end() + 1
            if idx > len(s):
                break
            continue
        matches.append(m)
        idx = m.end()
        if once or idx >= len(s):
            break
    if once:
        matches = matches[:1]

    def tokens_of(m):
        toks, ext, named = [], [], {}
        for g in range(1, ng + 1):
            a, b = m.span(g)
            if a >= 0 and b > 0 and (g == 1 or (a, b) != m.span(g - 1)):
                toks.append(s[a:b])
                ext.append([a + 1.0, float(b)])
                if g in names:
                    named[names[g]] = s[a:b]
        if ng == 0:
            toks, ext = [m.group(0)], []            # no groups: the whole match is the token, there are no token extents
        return toks, ext, named

    if names and "names" in o["want"] and not (len(matches) == 1):
        raise Unsupported("regexp: 'names' with named tokens and zero or several matches (struct arrays)", "function")
    if once and o["emptymatch"]:
        raise Unsupported("regexp: 'once' together with 'emptymatch'", "function")
    if once and ng == 0 and "tokens" in o["want"]:
        raise Unsupported("regexp: 'once' tokens of a pattern without groups (Octave's result is not the usual one)", "function")
    res = {}
    if once:
        m = matches[0] if matches else None
        res["start"] = _F(m.start() + 1.0) if m else np.zeros((0, 0))
        res["end"] = _F(m.end()) if m else np.zeros((0, 0))
        res["match"] = m.group(0) if m else ""
        if m:
            toks, ext, named = tokens_of(m)
            if not toks and "tokenextents" in o["want"]:
                raise Unsupported("regexp: 'once' token extents without tokens", "function")
            res["tokens"] = Cell(toks, (1, len(toks)))
            res["tokenextents"] = ret(np.array(ext, float).reshape(-1, 2))
            res["names"] = Struct({k: named.get(k, "") for k in rx.groupindex})
            res["split"] = Cell([s[:m.start()], s[m.end():]], (1, 2))
        else:
            res["tokens"] = Cell([], (0, 0))
            res["tokenextents"] = np.zeros((0, 0))
            res["names"] = Struct({k: "" for k in rx.groupindex}) if not rx.groupindex else None
            res["split"] = s
        return res
    res["start"] = np.array([[m.start() + 1.0 for m in matches]]).reshape(1, -1)
    res["end"] = np.array([[float(m.end()) for m in matches]]).reshape(1, -1)
    res["match"] = Cell([m.group(0) for m in matches], (1, len(matches)))
    tk, te = [], []
    for m in matches:
        toks, ext, _ = tokens_of(m)
        tk.append(Cell(toks, (1, len(toks))))
        te.append(ret(np.array(ext, float).reshape(-1, 2)))
    res["tokens"] = Cell(tk, (1, len(tk)))
    res["tokenextents"] = Cell(te, (1, len(te)))
    if matches:
        _, _, named = tokens_of(matches[0])
        res["names"] = Struct({k: named.get(k, "") for k in rx.groupindex})
    else:
        res["names"] = Struct()
    pieces, last = [], 0
    for m in matches:
        pieces.append(s[last:m.start()])
        last = m.end()
    pieces.append(s[last:])
    res["split"] = Cell(pieces, (1, len(pieces)))
    return res


@bi("regexp")
def _regexp(I, a, nout):
    if len(a) < 2:
        raise MatlabError("Invalid call to regexp")
    s, pat, opts = a[0], a[1], a[2:]
    o = {"once": False, "dotall": True, "ignorecase": False, "lineanchors": False, "freespacing": False, "emptymatch": False,
         "want": set()}
    order = []
    for op in opts:
        if not isinstance(op, str):
            raise Unsupported("regexp with a non-char option", "function")
        k = op.lower()
        if k not in _RX_OPTS:
            raise Unsupported(f"regexp: unknown option '{op}'", "function")
        if k == "once":
            o["once"] = True
        elif k == "matchcase":
            o["ignorecase"] = False
        elif k == "ignorecase":
            o["ignorecase"] = True
        elif k == "stringanchors":
            o["lineanchors"] = False
        elif k == "lineanchors":
            o["lineanchors"] = True
        elif k == "literalspacing":
            o["freespacing"] = False
        elif k == "freespacing":
            o["freespacing"] = True
        elif k == "noemptymatch":
            o["emptymatch"] = False
        elif k == "emptymatch":
            o["emptymatch"] = True
        elif k == "dotall":
            o["dotall"] = True
        elif k == "dotexceptnewline":
            o["dotall"] = False
        else:
            if k not in order:
                order.append(k)
    outs = order + [k for k in _RX_OUT if k not in order]
    o["want"] = set(order) if order else set(_RX_OUT)
    want = outs[:max(nout, 1)]
    o["want"] = set(want)
    if isinstance(s, Cell) and isinstance(pat, Cell):
        raise Unsupported("regexp with both a cell array of strings and a cell array of patterns", "function")
    if isinstance(s, Cell) or isinstance(pat, Cell):
        cell = s if isinstance(s, Cell) else pat
        results = [_rx_one(x if isinstance(s, Cell) else s, pat if isinstance(s, Cell) else x, o) for x in cell.items]
        out = [Cell([r[k] for r in results], cell.shape) for k in want]
    else:
        r = _rx_one(s, pat, o)
        out = [r[k] for k in want]
    if any(v is None for v in out):
        raise Unsupported("regexp: result not representable", "function")
    return out if nout > 1 else out[0]


# ---------------------------------------------------------------------- intersect, struct2cell, cell2mat
def _setop_items(v, name):
    """(kind, list of items, is_row, is_empty) of an argument of intersect: a double array, a char row or a cellstr."""
    if isinstance(v, str):
        if len(v) == 0:
            return "char", [], False, True
        return "char", list(v), True, False
    if isinstance(v, Cell):
        if not all(isinstance(x, str) for x in v.items):
            raise Unsupported(f"{name}: a cell array with elements that are not strings", "function")
        if not v.items:
            return "cell", [], False, True
        if len(v.shape) != 2:
            raise Unsupported(f"{name}: N-d cell arrays", "function")
        return "cell", list(v.items), v.shape[0] == 1, False        # items are stored column-major
    if isinstance(v, (Struct, Handle)) or hasattr(v, "get_field"):
        raise Unsupported(f"{name} of a {_class(v)} value", "function")
    if _class(v) != "double":
        raise Unsupported(f"{name} of a {_class(v)} value (Octave keeps the class; only doubles, strings and cellstr are implemented)", "function")
    x = arrn(v)
    if x.ndim > 2:
        raise Unsupported(f"{name} of an N-d array", "function")
    if x.size == 0:
        return "num", [], False, True
    return "num", [float(t) for t in x.ravel(order="F")], x.shape[0] == 1, False


@bi("intersect")
def _intersect(I, a, nout):
    """Octave 8.4 intersect(a, b[, 'sorted'|'stable']): numbers, a char row or cellstr; index outputs are first occurrences, as columns."""
    if len(a) < 2:
        raise MatlabError("Invalid call to intersect")
    stable = False
    for o in a[2:]:
        if not isinstance(o, str):
            raise Unsupported("intersect with a non-char option", "function")
        if o == "stable":
            stable = True
        elif o == "sorted":
            stable = False
        else:
            raise Unsupported(f"intersect option '{o}'", "function")
    ka, xa, ra, ea = _setop_items(a[0], "intersect")
    kb, xb, rb, eb = _setop_items(a[1], "intersect")
    if ka != kb:
        if {ka, kb} == {"char", "cell"} and not (ea or eb):
            if ka == "char":
                xa, ra, ka = [a[0]], True, "cell"
            else:
                xb, rb, kb = [a[1]], True, "cell"
        else:
            raise Unsupported("intersect of values of different kinds (or an empty one of another kind)", "function")
    kind = ka
    if ea or eb:
        if kind == "char":
            raise Unsupported("intersect with an empty char", "function")
        c = Cell([], (0, 0)) if kind == "cell" else np.zeros((0, 0))
        e = np.zeros((0, 0))
        return [c, e, e][:nout] if nout > 1 else c
    first_a, first_b = {}, {}
    for i, v in enumerate(xa):
        if v == v:
            first_a.setdefault(v, i)
    for i, v in enumerate(xb):
        if v == v:
            first_b.setdefault(v, i)
    common = [v for v in first_a if v in first_b]
    common = sorted(common, key=lambda v: first_a[v]) if stable else sorted(common)
    isrow = ra and rb
    ia = [first_a[v] + 1.0 for v in common]
    ib = [first_b[v] + 1.0 for v in common]
    if kind == "char":
        c = "".join(common)
        if not isrow and len(common) != 1:
            raise Unsupported("intersect of char arrays that are not rows", "function")
    elif kind == "cell":
        c = Cell(common, (1, len(common)) if isrow else (len(common), 1))
    else:
        v = np.array(common, float)
        c = ret(v.reshape(1, -1) if isrow else v.reshape(-1, 1))
    outs = [c, ret(np.array(ia, float).reshape(-1, 1)), ret(np.array(ib, float).reshape(-1, 1))]
    return outs[:nout] if nout > 1 else outs[0]


@bi("struct2cell")
def _struct2cell(I, a, nout):
    _nargs(a, 1, 1, "struct2cell")
    s = a[0]
    if hasattr(s, "field_names") and hasattr(s, "get_field"):
        names = s.field_names()
        vals = [s.get_field(n) for n in names]
    elif isinstance(s, Struct):
        names, vals = list(s), list(s.values())
    elif type(s) is StructArray:
        raise Unsupported("struct2cell of a struct array (an N-d cell array)", "function")
    else:
        raise MatlabError("struct2cell: argument must be of type structure")
    return Cell(vals, (len(vals), 1))


@bi("cell2struct")
def _cell2struct(I, a, nout):
    """Octave's cell2struct(c, fields, dim) for a 2-D cell."""
    if len(a) < 2 or len(a) > 3:
        raise MatlabError("Invalid call to cell2struct")
    c, f = a[0], a[1]
    dim = 1 if len(a) == 2 else as_index_int(a[2], "cell2struct: DIM")
    if not isinstance(c, Cell):
        raise MatlabError("cell2struct: argument CELL must be of type cell array")
    if isinstance(f, str):
        fn = [f]
    elif isinstance(f, Cell) and all(isinstance(x, str) for x in f.items):
        fn = list(f.items)
    else:
        raise Unsupported("cell2struct with field names that are not a cellstr or a char row", "function")
    if dim not in (1, 2):
        raise Unsupported("cell2struct along a dimension above 2", "function")
    if len(c.shape) != 2:
        raise Unsupported("cell2struct of an N-d cell", "function")
    nr, nc = c.shape
    if (nr, nc)[dim - 1] != len(fn):
        raise MatlabError("cell2struct: number of FIELDS does not match dimension")
    if len(set(fn)) != len(fn):
        raise Unsupported("cell2struct with repeated field names", "function")
    other = (nc if dim == 1 else nr)
    shape = (other, 1)
    elems = []
    for q in range(other):
        e = Struct()
        for k, name in enumerate(fn):
            e[name] = c.items[k + q * nr] if dim == 1 else c.items[q + k * nr]
        elems.append(e)
    return struct_array(shape, elems, fn)


@bi("orderfields")
def _orderfields(I, a, nout):
    if len(a) != 1:
        raise Unsupported("orderfields with a second argument", "function")
    s = a[0]
    if type(s) is Struct:
        return Struct((k, s[k]) for k in sorted(s))
    if type(s) is StructArray:
        fields = sorted(s.fields)
        return StructArray(s.shape, [Struct((f, e[f]) for f in fields) for e in s.elems], fields)
    raise MatlabError("orderfields: argument must be a structure")


@bi("numfields")
def _numfields(I, a, nout):
    _nargs(a, 1, 1, "numfields")
    s = a[0]
    if type(s) is Struct:
        return _F(len(s))
    if type(s) is StructArray:
        return _F(len(s.fields))
    return _F(0)


@bi("cell2mat")
def _cell2mat(I, a, nout):
    _nargs(a, 1, 1, "cell2mat")
    c = a[0]
    if not isinstance(c, Cell):
        raise MatlabError("cell2mat: C must be a cell array")
    if not c.items:
        return np.zeros((0, 0))
    if len(c.shape) != 2:
        raise Unsupported("cell2mat of an N-d cell array", "function")
    if all(isinstance(x, str) for x in c.items):
        if c.shape[0] != 1:
            raise Unsupported("cell2mat of strings in several rows (char matrix)", "function")
        return "".join(c.items)
    cls = {_class(x) for x in c.items}
    if not cls <= {"double", "logical"}:
        raise MatlabError("cell2mat: wrong type elements or mixed cells")
    nr, nc = c.shape
    rows = []
    for i in range(nr):
        rows.append(hcat([c.items[i + j * nr] for j in range(nc)]))
    return vcat(rows) if nr > 1 else rows[0]


# ---------------------------------------------------------------------- read-only file queries and path strings
def _folder_file(I, name, what):
    """Path of ``name`` inside the model's folder (relative names, no '..' or symlink escapes), or None if it does not exist.
    Anything outside the model's folder is refused: these functions only look at the folder the .mod file lives in."""
    if I.dir is None:
        raise Unsupported(f"{what}: no model folder to look in", "file")
    if name == "":
        return None
    if not name.isascii() or "\0" in name:
        raise Unsupported(f"{what}: unusual characters in the file name", "file")
    if name.startswith(("/", "~")) or name[1:2] == ":" or any(c in name for c in "*?[]\\") or ".." in name.split("/"):
        raise Unsupported(f"{what}: {name!r} is not a plain relative path inside the model's folder", "file")
    base = Path(I.dir)
    path = base / name
    real, rbase = os.path.realpath(path), os.path.realpath(base)
    if real != rbase and not real.startswith(rbase + os.sep):
        raise Unsupported(f"{what}: {name!r} leaves the model's folder", "file")
    return path if os.path.exists(path) else None


def _file_query(what, test):
    def f(I, a, nout):
        _nargs(a, 1, 1, what)
        x = a[0]
        if isinstance(x, str):
            p = _folder_file(I, x, what)
            return np.bool_(p is not None and test(p))
        if isinstance(x, Cell) and all(isinstance(t, str) for t in x.items):
            vals = []
            for t in x.items:
                p = _folder_file(I, t, what)
                vals.append(p is not None and test(p))
            if not vals:
                return np.zeros(x.shape, bool)
            return ret(np.array(vals, bool).reshape(x.shape, order="F"))
        raise MatlabError(f"{what}: F must be a string or cell array of strings")
    return f


BUILTINS["isfile"] = _file_query("isfile", lambda p: p.is_file())
BUILTINS["isfolder"] = BUILTINS["isdir"] = _file_query("isfolder", lambda p: p.is_dir())


@bi("fullfile")
def _fullfile(I, a, nout):
    """Octave's fullfile for char arguments: joined by '/', repeated separators collapsed, empty parts skipped."""
    if not a or not all(isinstance(x, str) for x in a):
        raise Unsupported("fullfile of non-char arguments", "function")
    parts = [x for x in a if x != ""]
    return re.sub(r"/{2,}", "/", "/".join(parts)) if parts else ""


@bi("fileparts")
def _fileparts(I, a, nout):
    _nargs(a, 1, 1, "fileparts")
    if not isinstance(a[0], str):
        raise MatlabError("fileparts: FILENAME must be a single string")
    f = a[0]
    k = f.rfind("/")
    d, rest = (f[:k] if k > 0 else ("/" if k == 0 else ""), f[k + 1:])
    dot = rest.rfind(".")
    nm, ext = (rest[:dot], rest[dot:]) if dot >= 0 else (rest, "")
    return [d, nm, ext][:max(nout, 1)] if nout > 1 else d


@bi("pwd")
def _pwd(I, a, nout):
    """The folder Dynare runs the .mod file in: the model's folder."""
    if a or I.dir is None:
        raise Unsupported("pwd without a model folder", "file")
    return os.path.realpath(I.dir)


from ._lazy import optimize
from . import mlchar as _mlchar  # noqa: E402,F401  (char matrices)
from . import mlgfx as _mlgfx  # noqa: E402,F401  (graphics calls of .mod code: registers its built-ins)
def _gfx_lazy(name, fallback):
    """Graphics calls: pydyn.dynare()'s interpreter runs them (pydyn/mlgfx.py); any other keeps its earlier behaviour (the
    arguments are not evaluated: they are results that do not exist yet)."""
    def f(I, argnodes, sc, nout):
        if not getattr(I, "graphics_enabled", False):
            return fallback(I, argnodes, sc, nout)
        args = [":" if type(a) is ColonAll else I.ev(a, sc) for a in argnodes]
        return I.call(name, args, nout, sc)
    return f


for _n in tuple(PLOT_FUNCS) + _mlgfx.COMMANDS:
    if _n in BUILTINS:
        LAZY[_n] = _gfx_lazy(_n, LAZY.get(_n) or _plot)


@bi("diff")
def _diff(I, a, nout):
    """diff(x[, order[, dim]]) of a real numeric array (Octave's data.cc); the corner where the order reaches the length of the
    dimension (Octave then moves on to the next dimension) is refused."""
    _nargs(a, 1, 3, "diff")
    if len(a) >= 2 and isinstance(a[1], str) or any(isinstance(v, str) for v in a):
        raise Unsupported("diff of a char array or with an option")
    x = farrn(a[0])
    k = 1
    if len(a) >= 2 and not (isinstance(a[1], np.ndarray) and a[1].size == 0):
        k = scalar(a[1])
        if k != int(k) or k < 0:
            raise MatlabError("diff: order K must be a scalar non-negative integer")
        k = int(k)
    if x.size == 0:
        return ret(x)
    ax = _dim_arg(x, a, 2)
    if ax is None:
        raise Unsupported("diff along a singleton dimension")
    if x.shape[ax] <= k:
        raise Unsupported("diff of an order that reaches the length of the dimension")
    return ret(np.diff(x, n=k, axis=ax))


@bi("sample_hp_filter")
def _sample_hp_filter(I, a, nout):
    """[hptrend, hpcycle] = sample_hp_filter(y[, s]): Dynare's sample_hp_filter.m (Hodrick-Prescott trend by solving the
    pentadiagonal system with the boundary rows of that file), columnwise for a matrix y."""
    from scipy.sparse.linalg import splu
    from .moments import hp_matrix
    _nargs(a, 1, 2, "sample_hp_filter")
    y = farrn(a[0])
    if y.ndim != 2 or y.shape[0] < 4:
        raise MatlabError("sample_hp_filter: y must be a matrix with at least 4 rows")
    T = y.shape[0]
    s = 1600.0 if len(a) < 2 or (isinstance(a[1], np.ndarray) and a[1].size == 0) else scalar(a[1], "s")
    from . import _ckernel
    if _ckernel.lib() is not None and np.isrealobj(y) and s > 0 and np.isfinite(y).all():
        from .moments import hp_filter
        trend, cycle = hp_filter(y, s)
        return [ret(trend), ret(cycle)][:max(nout, 1)]
    last = getattr(I, "_hp_factor", None)                 # the factors of the last length and s: a script filters its variables one by one
    if last is None or last[0] != (T, s):
        last = I._hp_factor = ((T, s), splu(hp_matrix(T, s)))
    trend = last[1].solve(y)
    return [ret(trend), ret(y - trend)][:max(nout, 1)]


@bi("cov")
def _cov(I, a, nout):
    """cov(x) and cov(x, opt) of one numeric vector or matrix (Octave 8: rows are observations, a vector is one variable,
    opt 0 divides by N-1 and opt 1 by N); the two-array forms are refused."""
    _nargs(a, 1, 2, "cov")
    opt = 0
    if len(a) == 2:
        o = farrn(a[1])
        if o.size != 1 or float(o.ravel()[0]) not in (0.0, 1.0):
            raise Unsupported("cov of two arrays (cov(x, y))")
        opt = int(o.ravel()[0])
    x = farrn(a[0])
    if x.ndim != 2 or x.size == 0:
        raise Unsupported("cov of an empty or N-d array")
    if x.shape[0] == 1:
        x = x.T
    n = x.shape[0]
    d = x - x.mean(axis=0)
    c = d.T @ d / (n - 1 if (n > 1 and opt == 0) else n)
    return ret(np.atleast_2d(c))


@bi("sample_autocovariance")
def _sample_autocovariance(I, a, nout):
    """[autocov, autocor] = sample_autocovariance(data, q) (Dynare's sample_autocovariance.m)."""
    _nargs(a, 2, 2, "sample_autocovariance")
    x = farrn(a[0]).ravel(order="F")
    q = as_index_int(a[1], "q")
    d = x - x.mean()
    size = d.size - q
    if q < 0 or size < 1:
        raise MatlabError("sample_autocovariance: q must be smaller than the number of observations")
    ac = np.array([np.dot(d[q:], d[q - k:d.size - k]) for k in range(q + 1)]).reshape(-1, 1) / size
    return [ret(ac), ret(ac / ac[0, 0])][:max(nout, 1)]


def _setop_pack(kind, vals, row, empty_shape=None):
    if kind == "cell":
        return Cell(vals, (1, len(vals)) if row else (len(vals), 1)) if vals or row else Cell([], (0, 1))
    v = np.array(vals, float)
    return ret(v.reshape(1, -1) if row else v.reshape(-1, 1))


def _setop_two(name, a):
    if len(a) not in (2,) or any(isinstance(x, str) and not isinstance(x, Cell) for x in a[2:]):
        raise Unsupported(f"{name} with options or other than two arguments", "function")
    ka, xa, ra, ea = _setop_items(a[0], name)
    kb, xb, rb, eb = _setop_items(a[1], name)
    if ka == "char" or kb == "char" or (ka != kb and not (ea or eb)):
        raise Unsupported(f"{name} of char arrays or of values of different kinds", "function")
    if ea and eb or (ka != kb):
        raise Unsupported(f"{name} with an empty argument of another kind", "function")
    return ka, xa, ra, ea, xb, rb, eb, a


def _is_row(v):
    if isinstance(v, Cell):
        return len(v.shape) == 2 and v.shape[0] == 1
    x = arrn(v)
    return x.ndim == 2 and x.shape[0] == 1


@bi("setdiff")
def _setdiff(I, a, nout):
    """Octave 8.4 setdiff(a, b) of numbers or cellstr: the sorted unique elements of a that are not in b (row if a is a
    row vector, else column); one output."""
    if nout > 1:
        raise Unsupported("setdiff with an index output", "function")
    kind, xa, ra, ea, xb, rb, eb, _ = _setop_two("setdiff", a)
    if ea:
        return a[0] if isinstance(a[0], Cell) else np.zeros((0, 0))
    bs = set(xb)
    out = sorted({v for v in xa if v == v} - bs) if kind == "num" else sorted(set(xa) - bs)
    if kind == "num" and any(v != v for v in xa):
        raise Unsupported("setdiff with NaN", "function")
    row = _is_row(a[0])
    return _setop_pack(kind, out, row)


@bi("union")
def _union(I, a, nout):
    """Octave 8.4 union(a, b) of numbers or cellstr: the sorted unique elements of both (row if both are row vectors)."""
    if nout > 1:
        raise Unsupported("union with index outputs", "function")
    kind, xa, ra, ea, xb, rb, eb, _ = _setop_two("union", a)
    if kind == "num" and any(v != v for v in xa + xb):
        raise Unsupported("union with NaN", "function")
    out = sorted(set(xa) | set(xb))
    return _setop_pack(kind, out, _is_row(a[0]) and _is_row(a[1]))


# ---------------------------------------------------------------------- built-ins on integer values
#: built-ins that give a result of the integer class of their arguments (computed in double, then rounded and saturated)
_INT_KEEP = ("abs", "sign", "round", "floor", "ceil", "fix", "max", "min", "mod", "rem", "diff", "reshape", "repmat", "diag", "fliplr", "flipud", "sort", "unique", "permute", "transpose", "circshift",
             "plus", "minus", "times", "rdivide", "ldivide", "power", "cat")
#: built-ins that only look at the numbers
_INT_LOOK = ("isnan", "isinf", "isfinite", "any", "all", "find", "isequal", "isequaln", "double", "logical", "mean", "num2str",
             "int2str", "sum", "prod", "cumsum", "cumprod", "mat2str", "sprintf", "fprintf", "printf", "zeros", "ones", "eye", "NaN", "nan", "size", "ismember",
             "not", "and", "or", "eq", "ne", "lt", "le", "gt", "ge")


def _int_builtin(name, fn, keep):
    def f(I, a, nout):
        if not any(type(x) is IntV for x in a):
            return fn(I, a, nout)
        if name in ("sum", "prod", "cumsum", "cumprod") and any(isinstance(x, str) for x in a[1:]):
            raise Unsupported(f"{name} of integer values with a type option")
        if keep:
            if name in ("plus", "minus", "times", "rdivide", "ldivide", "power") and len(a) == 2:
                return _int_binop({"plus": "+", "minus": "-", "times": ".*", "rdivide": "./", "ldivide": ".\\",
                                   "power": ".^"}[name], a[0], a[1])
            cls = _int_class([x for x in a], name)
        out = fn(I, [x.value if type(x) is IntV else x for x in a], nout)
        if not keep:
            return out
        if type(out) is list:                                            # [m, k] = max(x): the positions stay double
            return [IntV(cls, out[0]), *out[1:]] if out else out
        return IntV(cls, out)
    return f


for _n, _keep in [(n, True) for n in _INT_KEEP] + [(n, False) for n in _INT_LOOK]:
    if _n in BUILTINS:
        BUILTINS[_n] = _int_builtin(_n, BUILTINS[_n], _keep)


def _dseries_functions():
    """The methods of dates and dseries objects written as functions (``diff(a)``, ``merge(a, b)``, ``remove(d, e)``).
    Last in the module: they go over the built-ins of the same name."""
    from .dseries import _NATIVE, _STATS, _Method, merge

    def method(nm):
        def g(I, a, nout):
            if getattr(a[0], "obj_kind", None) != "dseries":
                raise Unsupported(f"{nm} of this object", "function")
            with np.errstate(all="ignore"):
                return _Method(a[0], nm).ml_index(a[1:])
        _obj_wrap(nm, g)
    for nm in [*_NATIVE, *(n + "_" for n in _NATIVE), *_STATS, "tag", "tex_rename", "tex_rename_"]:
        if nm not in ("log", "exp", "abs", "isempty", "exist"):
            method(nm)
    for nm in ("vobs", "nobs"):
        def shape(I, a, nout, nm=nm):
            if len(a) != 1 or getattr(a[0], "obj_kind", None) != "dseries":
                raise Unsupported(f"{nm} of this object", "function")
            return _F(getattr(a[0], nm))
        _obj_wrap(nm, shape)
    numel = BUILTINS["numel"]                            # @dseries/numel.m: 1
    _obj_wrap("numel", lambda I, a, nout: _F(1) if len(a) == 1 and type(a[0]) is not DatesV else numel(I, a, nout))
    _obj_wrap("merge", lambda I, a, nout: merge(*a))
    for nm in ("setdiff", "union", "intersect"):
        _obj_wrap(nm, lambda I, a, nout, nm=nm: _dates_set(nm, a))
    series_copy = BUILTINS["copy"]
    _obj_wrap("copy", lambda I, a, nout: DatesV(a[0].freq, a[0].time) if type(a[0]) is DatesV else series_copy(I, a, nout))
    series_remove = BUILTINS["remove"]
    _obj_wrap("remove", lambda I, a, nout: _dates_set("remove", a) if type(a[0]) is DatesV else series_remove(I, a, nout))


_dseries_functions()
