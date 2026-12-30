# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# The names and layouts of the fields of M_, options_ and oo_, and the order of the operations of the
# commands, follow Dynare 7.2 (matlab/*.m, Copyright (C) Dynare Team, GPL-3.0-or-later).
"""MATLAB-style results: ``dynare()`` runs a .mod file as Dynare does and leaves ``M_``, ``options_`` and ``oo_``.

``pydyn.dynare("model.mod")`` runs the statements of the file in file order. Dynare statements run where
they stand and fill ``oo_`` with Dynare's field names and shapes (``oo_.steady_state`` a column in
declaration order, ``oo_.dr.ghx`` in decision-rule order with ``order_var``/``inv_order_var``,
``oo_.irfs.y_e`` a row, ``oo_.endo_simul`` an ``n_endo x T`` matrix, ...). MATLAB lines of the file run in
the same interpreter (:mod:`pydyn.matlab`) and see the live ``M_``, ``options_`` and ``oo_``: they can read
them (Dynare's own test files check their results this way), write them (``M_.params(2) = 0.5``,
``options_.irf = 20``, ``oo_.exo_simul = ...``) and call Dynare's functions on the live workspace without
preprocessing again (``set_param_value``, ``steady``, ``check``, ``stoch_simul``,
``perfect_foresight_setup``/``perfect_foresight_solver``, ``occbin_solver``, ...).

    ws = pydyn.dynare("rbc.mod")
    ws.oo_.dr.ghx             # Dynare's oo_.dr.ghx
    ws.M_.params; ws.options_.irf; ws.oo_.irfs.y_e
    ws.set_param_value("rho", 0.5); ws.stoch_simul(order=1, irf=20)      # re-run on the live workspace
    ws.vars                   # the MATLAB workspace of the file (variables the MATLAB lines defined)

The structs are :class:`pydyn.matlab.Struct` (attribute access works) holding numpy matrices with
MATLAB's shapes (a 1 x 1 matrix is a ``numpy.float64``). ``pydyn.Model`` and the rest of the package are
unchanged: ``ws.model`` is the usual :class:`pydyn.Model`, and ``dynare()`` is an additional mode.
What pydyn does not compute faithfully is refused: reading a field Dynare would have filled and
pydyn does not raises :class:`ResultsError` naming the field; a statement pydyn cannot run
raises it too (see ``dynare()``).
"""
from __future__ import annotations

import contextlib
import copy
import json
import operator
import io
import itertools
import re
import time as _time
import warnings
from pathlib import Path

import numpy as np

from . import option_policy as _opt_policy
from . import options as _opt
from . import dates as _dates
from .blocks import BlockError as _BlockError
from .dynare_bugs import run_scope
from . import matlab as _ml
from .matlab import (Cell, Interpreter, MatlabError, Struct, Tainted, Unsupported, arr, farr, ret, truth, _F, _HOST_GLOBALS)
from .model import Model, ModelError
from .perturbation import SolverOptionError as _SolverOptionError, dr_ordering
from .results_oo import CommandsMixin
from .results_est import EstimationMixin
from .results_bwd import BackwardMixin
from .results_ep import ExtendedPathMixin
from .bgp import BgpMixin
from .results_var import VarModelMixin
from .results_cf import ConditionalForecastMixin
from .results_nx import NextMixin
from .results_ident import IdentificationMixin
from .identification_plots import IdentificationPlotsMixin
from .latex_posterior import PosteriorTablesMixin
from .results_bvar import BvarMixin
from .results_ms import MsSbvarMixin
from .results_het import HeterogeneityMixin
from .results_pinfo import PartialInformationMixin
from .results_gsa import GsaMixin
from .results_mi import MiMixin
from .results_prior import PriorMixin
from .results_occis import OccbinImportanceMixin
from .results_ppf import PriorPosteriorFunctionMixin
from .printing import PrintingMixin
from .latex import LatexMixin
from .pruned_ss import PrunedStateSpaceMixin
from .results_skew import SkewMixin
from .trace_plots import TracePlotsMixin
from .results_sp import ShockPathsMixin
from .results_occ import OccbinMixin
from .results_mom import MethodOfMomentsMixin
from .results_pf import DetShocksMixin
from .gfx import Gfx as _Gfx
from .figures import FiguresMixin

__all__ = ["dynare", "Results", "ResultsError"]


class ResultsError(Exception):
    """A statement or MATLAB line of the .mod file cannot be run (or failed) in the results mode."""

    def __init__(self, msg, matlab_message=None):
        super().__init__(msg)
        self.matlab_message = matlab_message


# ======================================================================================= value helpers
def mat(a):
    """A 2-D float matrix as the interpreter holds it (1 x 1 becomes a scalar)."""
    a = np.asarray(a, float)
    if a.ndim == 0:
        return _F(a)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return ret(a.copy())


def col(a, complex_ok=False):
    """An n x 1 column (a scalar for n = 1; ``zeros(0, 0)`` for an empty list).  ``complex_ok``: keep a complex array
    (oo_.dr.eigval) complex when it has a non-zero imaginary part."""
    a = np.asarray(a)
    if np.iscomplexobj(a) and not np.any(a.imag != 0):
        a = a.real                                   # Octave narrows a complex array whose imaginary parts are all zero to real
    a = a.astype(complex if complex_ok and np.iscomplexobj(a) else float).ravel(order="F")
    return ret(a.reshape(-1, 1).copy()) if a.size else np.zeros((0, 0))


def row(a):
    """A 1 x n row (a scalar for n = 1; ``zeros(0, 0)`` for an empty list)."""
    a = np.asarray(a, float).ravel(order="F")
    return ret(a.reshape(1, -1).copy()) if a.size else np.zeros((0, 0))


def empty():
    return np.zeros((0, 0))


def cellstr(names, column=True):
    names = [str(n) for n in names]
    if not names:
        return Cell([], (0, 0))
    return Cell(names, (len(names), 1) if column else (1, len(names)))


def S(**kw):
    s = Struct()
    s.update(kw)
    return s


def struct_set(s, path, value):
    """A copy of struct ``s`` with the field at ``path`` (a name or dotted name) set; structs along the
    way are copied (values are never changed in place: a MATLAB copy ``x = oo_`` stays what it was)."""
    first, _, rest = path.partition(".")
    out = s.clone() if isinstance(s, Struct) else Struct()
    out[first] = struct_set(out.get(first), rest, value) if rest else value
    return out


def struct_get(s, path, default=None):
    for part in path.split("."):
        if not isinstance(s, Struct) or part not in s:
            return default
        s = s[part]
    return s


def py_value(v):
    """A MATLAB value as the Python value pydyn's option readers expect (JSON-like): integral doubles
    become ints, 1 x 1 stays scalar, vectors lists, char strings, cell arrays lists of strings."""
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.float64, float)):
        f = float(v)
        return int(f) if np.isfinite(f) and f == int(f) and abs(f) < 1e15 else f
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        return v
    if isinstance(v, Cell):
        return [py_value(x) for x in v.items]
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return []
        flat = v.ravel(order="F")
        if v.dtype == bool:
            return [bool(x) for x in flat]
        return [py_value(_F(x)) for x in flat]
    if isinstance(v, _ml.DatesV):             # dates() is the empty value of options such as first_simulation_period
        s = v.strings()
        return [] if not s else (s[0] if len(s) == 1 else s)
    return v


def flatten(s, prefix="", out=None):
    """``{dotted name: value}`` of the leaves of a struct (nested structs are walked)."""
    if out is None:
        out = {}
    for k, v in s.items():
        if isinstance(v, Struct):
            flatten(v, prefix + k + ".", out)
        else:
            out[prefix + k] = v
    return out


class _Snapshot:
    """The fields and the very leaf objects of a struct and of the structs below it, to find out what has been written since.  ``options_`` has
    about a hundred structs and is looked at before every statement and every command called from MATLAB code (once or more per draw of a
    user function), so the leaves are compared in C (``map``) and only the structs are walked in Python."""
    __slots__ = ("kids", "prefixes", "structs", "keys", "lens", "vals", "_names")

    def __init__(self, s):
        structs, prefixes, kids = [s], [""], []
        for i, d in enumerate(structs):                  # (parent's number, field) of every struct below ``s``; the list grows as it is read
            for k in itertools.compress(d, map(isinstance, d.values(), itertools.repeat(Struct))):
                kids.append((i, k))
                structs.append(d[k])
                prefixes.append(prefixes[i] + k + ".")
        self.kids, self.prefixes, self.structs, self._names = kids, prefixes, structs, None
        self.keys = list(itertools.chain.from_iterable(structs))
        self.lens = list(map(len, structs))
        self.vals = list(itertools.chain.from_iterable(map(dict.values, structs)))

    def names(self):
        """The dotted name of every field, None where it holds a struct."""
        if self._names is None:
            fields, structs = iter(self.keys), set(self.kids)
            self._names = [None if (i, k) in structs else self.prefixes[i] + k
                           for i, n in enumerate(self.lens) for k in itertools.islice(fields, n)]
        return self._names

    def diff(self, s, adopt=False):
        """``[(dotted name, value)]`` of the leaves of ``s`` that are not the very objects of the snapshot; None if a struct has other fields
        or another order of them, or a field has become or stopped being a struct.  The structs themselves may be others (``struct_set``
        copies them) or the same ones changed in place.  ``adopt``: the snapshot is of ``s`` afterwards (unless None is returned)."""
        structs = self.structs
        if s is structs[0] and list(map(len, structs)) == self.lens and all(map(operator.is_, itertools.chain.from_iterable(
                map(dict.values, structs)), self.vals)) and list(itertools.chain.from_iterable(structs)) == self.keys:
            return []                                        # nothing was written, the structs below included: no loop in Python
        structs = [s]
        for i, k in self.kids:
            d = structs[i].get(k)
            if not isinstance(d, Struct):
                return None
            structs.append(d)
        if list(map(len, structs)) != self.lens or list(itertools.chain.from_iterable(structs)) != self.keys:
            return None
        now = list(itertools.chain.from_iterable(map(dict.values, structs)))
        changed = []
        if not all(map(operator.is_, now, self.vals)):
            names = self.names()
            for j in itertools.compress(range(len(now)), map(operator.is_not, now, self.vals)):
                if names[j] is not None:
                    if isinstance(now[j], Struct):
                        return None
                    changed.append((names[j], now[j]))
            if adopt:
                self.vals = now
        if adopt:
            self.structs = structs
        return changed

    def unchanged(self, s):
        return self.diff(s) == []


def _same_objects(a, b):
    """Whether two dicts hold the same keys in the same order with the very same values."""
    return a is b or (len(a) == len(b) and all(map(operator.is_, a.values(), b.values())) and list(a) == list(b))


def same_value(a, b):
    if a is b:
        return True
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True)) and a.dtype == b.dtype
    if isinstance(a, Cell) and isinstance(b, Cell):
        return a.shape == b.shape and len(a.items) == len(b.items) and all(same_value(x, y) for x, y in zip(a.items, b.items))
    if isinstance(a, Struct) and isinstance(b, Struct):
        return list(a) == list(b) and all(same_value(a[k], b[k]) for k in a)
    if getattr(a, "obj_kind", None) == "dseries" and getattr(b, "obj_kind", None) == "dseries":
        return list(a.names) == list(b.names) and (a.nobs == 0 or a.init == b.init) and same_value(a.data, b.data)
    try:
        if isinstance(a, (np.floating, float)) and isinstance(b, (np.floating, float)):
            return bool(a == b) or (a != a and b != b)
        return type(a) is type(b) and bool(a == b)
    except Exception:  # noqa: BLE001
        return False


# ======================================================================================= options_ defaults
_DEFAULT_OPTIONS = None


def _dec(v):
    """Decode the JSON written by tools/make_default_options.py."""
    if isinstance(v, dict):
        kind = v.get("$")
        if kind is None:
            return Struct({k: _dec(x) for k, x in v.items()})
        if kind == "s0":
            return ""                           # '': ischar() is true, isempty() too
        if kind == "x":
            return Tainted("a struct array that pydyn does not represent")
        shape = tuple(v["shape"])
        if kind == "c":
            return Cell([_dec(x) for x in v["data"]], shape)
        data = [float(x) if isinstance(x, str) else x for x in v["data"]]
        a = np.array(data, dtype=bool if kind == "b" else float)
        a = a.reshape(shape, order="F") if a.size else np.zeros(shape, a.dtype)
        return ret(a) if a.dtype == float else (np.bool_(a[0, 0]) if a.shape == (1, 1) else a)
    if isinstance(v, bool):
        return np.bool_(v)
    if isinstance(v, (int, float)):
        return _F(v)
    return v


def default_options() -> Struct:
    """Dynare 7.2's ``options_`` after the driver of a model without commands (a fresh copy)."""
    global _DEFAULT_OPTIONS
    if _DEFAULT_OPTIONS is None:
        p = Path(__file__).parent / "data" / "default_options.json"
        _DEFAULT_OPTIONS = _dec(json.loads(p.read_text()))
    return _copy_tree(_DEFAULT_OPTIONS)


def _copy_tree(s):
    return Struct({k: _copy_tree(v) if isinstance(v, Struct) else v for k, v in s.items()})


#: options the preprocessor holds as vectors of integers (``driver.option_vec_int`` in DynareBison.yy): its driver writes them as
#: columns (``[1;2]``).  Every other numeric list (``option_vec_value``: ``[0 1]``) is written as a row; the JSON does not tell them apart
_VEC_INT = {"additional_optimizer_steps", "bandpass.passband", "conditional_variance_decomposition", "convergence.geweke.taper_steps",
            "filter.particle.diagnostics.graph_periods", "filter_step_ahead", "first_obs", "ms.equations", "nobs",
            "shock_decomp.fast_realtime", "shock_decomp.forecast_params", "shock_decomp.save_realtime",
            "write_regimes.periods"}
_DATE_OPTION = re.compile(r"\s*dates\(\s*'[^']*'\s*\)\s*")


def option_value(v, name=None):
    """The MATLAB value of an option as the preprocessor's driver writes it (see Statement.cc,
    OptionsList::writeOutputCommon): numbers are doubles, booleans logicals, strings char (the doubled quotes of the driver's
    string literal are single ones in the value), dates ``dates`` objects, a list of integers a column vector if the option is one
    of the preprocessor's integer vectors (``_VEC_INT``) and a row otherwise, a list of names a cell column."""
    if isinstance(v, bool):
        return np.bool_(v)
    if isinstance(v, (int, float)):
        return _F(v)
    if isinstance(v, str):
        if _DATE_OPTION.fullmatch(v):
            d = _dates.Date.parse(v)
            return _ml.DatesV(d.freq, [d.time])
        return v.replace("''", "'")
    if isinstance(v, dict):
        if "symbol_list" in v:
            return cellstr(v["symbol_list"], column=False) if len(v["symbol_list"]) <= 1 else cellstr(v["symbol_list"])
        return Struct({k: option_value(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        if name == "heterogeneity.calibration.target_equations":       # names and numbers: {'capital_market_clearing', 3}
            return Cell([option_value(x) for x in v], (1, len(v)))
        if not v:
            return empty()
        if all(isinstance(x, str) for x in v):
            if len(v) == 1:
                return Cell(list(v), (1, 1))
            return cellstr(v)
        try:
            vals = [float(x) for x in v]
        except (TypeError, ValueError):
            return Cell([option_value(x) for x in v], (len(v), 1))
        if len(vals) == 1:
            return _F(vals[0])
        return col(vals) if name in _VEC_INT else row(vals)
    return v


# ======================================================================================= structs
class RStruct(Struct):
    """A struct of ``M_``/``options_``/``oo_``: attribute access in Python, and a tag that lets the
    interpreter tell a field Dynare has and pydyn does not fill (refused) from a field Dynare has not."""

    def __getattr__(self, name):
        if name.startswith("__") or name == "_dyn":
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __dir__(self):
        return list(self.keys())


def rstruct(tag, **fields):
    s = RStruct()
    s.update(fields)
    s._dyn = tag
    return s


def tag_tree(s, tag):
    """Tag struct ``s`` (and the structs below it) with the path ``tag`` for the interpreter's messages."""
    if not isinstance(s, RStruct):
        r = RStruct()
        r.update(s)
        s = r
    s._dyn = tag
    for k, v in list(s.items()):
        if isinstance(v, Struct):
            s[k] = tag_tree(v, f"{tag}.{k}")
    return s


def attribute_access(value):
    """``value`` with every struct in it (also in struct arrays and cells) readable by attribute (``oo_.irfs.y_e``): the plain
    :class:`Struct` values become :class:`RStruct`, without a tag (the interpreter treats them as before).  In place below the top."""
    if type(value) is Struct:
        r = RStruct(value)
        r.__dict__.update(value.__dict__)
        value = r
    if isinstance(value, Struct):
        for k, v in list(dict.items(value)):
            new = attribute_access(v)
            if new is not v:
                dict.__setitem__(value, k, new)
    elif isinstance(value, _ml.StructArray):
        value.elems[:] = [attribute_access(v) for v in value.elems]
    elif isinstance(value, np.ndarray) and value.dtype == object:
        for i, v in enumerate(value.flat):
            value.flat[i] = attribute_access(v)
    return value


# ======================================================================================= interpreter
class _LiveHost:
    """What ``set_param_value`` & co. see in the interpreter (see pydyn.matlab.Host)."""

    def __init__(self, res):
        self.res = res
        self.model = res.model
        self.readonly = False
        self.M = self.options = self.oo = None          # the structs live in the interpreter's globals

    def set_param(self, name, value):
        i = self.model._ip.get(name)
        if i is None:
            raise MatlabError(f"set_param_value: parameter name {name} doesn't exist")
        v = float(_ml.scalar(value, "parameter value"))
        self.res.set_M("params", _setitem(self.res.M_["params"], i, v))

    def get_param(self, name):
        i = self.model._ip.get(name)
        if i is None:
            raise MatlabError(f"get_param_by_name: parameter name {name} doesn't exist")
        return _F(np.asarray(farr(self.res.M_["params"])).ravel(order="F")[i])

    def set_shock_stderr(self, name, value):
        i = self.model._ix.get(name)
        if i is None:
            raise MatlabError(f"Shock name {name} doesn't exist")
        S = np.array(farr(self.res.M_["Sigma_e"]), float)
        S[i, i] = float(_ml.scalar(value)) ** 2
        self.res.set_M("Sigma_e", mat(S))


def _setitem(v, i, x):
    a = np.array(farr(v), float)
    flat = a.ravel(order="F")
    flat[i] = x
    return ret(flat.reshape(a.shape, order="F"))


class LiveInterp(Interpreter):
    """The interpreter of the results mode: ``M_``, ``options_`` and ``oo_`` are ordinary structs, Dynare
    statements run where they stand, and Dynare's functions act on the live workspace."""

    #: the results mode reproduces Dynare under Octave (reference runs, Octave's random generators): isoctave is true
    isoctave = True
    #: graphics calls run (pydyn/mlgfx.py): the figures show results that exist here
    graphics_enabled = True
    #: disp, fprintf, warning ... print while the file runs (pydyn.matlab.print_call)
    printing = True
    echo_warned = False
    #: m-file functions of the reference Octave 8.4 installation (core ``scripts/optimization`` and the optim package, which
    #: REFERENCE_OCTAVE_PACKAGES lists) that pydyn implements and Dynare's tests look for with ``exist(name[, 'file'])``
    #: (answer 2); the Dynare optimiser m-files are on the path of a Dynare run
    reference_mfiles = frozenset({"fminunc", "fminsearch", "fmincon", "csminwel1", "newrat", "cmaes", "simpsa", "solvopt",
                                  "simulated_annealing", "simplex_optimization_routine"})

    def __init__(self, directory, host, res):
        super().__init__(directory, host)
        self.res = res
        self.globals = {}

    # --- one random stream: MATLAB code and Dynare's commands draw from the results' stream
    def get_rng(self):
        return self.res.rng

    @property
    def dynare_seed_value(self):
        return self.res.seed

    @dynare_seed_value.setter
    def dynare_seed_value(self, v):
        self.res.seed = v

    _tries = 0                              # how many try blocks are being executed

    # --- Dynare statements inside the file
    def exec(self, s, sc):
        if type(s) is _ml.Dyn:
            if not self._tries:
                return self.res.exec_dyn(s.k)
            try:
                return self.res.exec_dyn(s.k)
            except ResultsError as exc:
                if exc.matlab_message is None:                        # a refusal of pydyn's own stops the run
                    raise
                raise MatlabError(exc.matlab_message) from None       # an error of Dynare's own: try/catch sees it
        if type(s) is _ml.Try:
            self._tries += 1
            try:
                return super().exec(s, sc)
            finally:
                self._tries -= 1
        return super().exec(s, sc)

    # --- the three globals are plain structs here
    def setvar(self, sc, name, value):
        if name in sc.global_names and name in _HOST_GLOBALS:
            self.res.set_global(name, value)
            return
        super().setvar(sc, name, value)

    def getfield(self, v, name):
        tag = getattr(v, "_dyn", None)
        if tag == "M_" and name in _PARTITION_FIELDS and name not in v:
            v = self.res.load_partitions()                     # the driver's M_.*_partitions (pydyn/results_mi.py)
        if isinstance(v, Struct) and name not in v:
            tag = getattr(v, "_dyn", None)
            if tag is not None:
                why = self.res.refused.get((tag, name))
                if why is not None:
                    raise Unsupported(f"{tag}.{name}: Dynare fills this field and pydyn does not ({why})", "results")
        return super().getfield(v, name)

    # --- Dynare's functions and the functions the results mode replaces
    def reserved(self, name):
        return super().reserved(name) or name in self.res.functions or name in self.res.noops

    def _live(self, name, sc):
        if name in sc.funcs or name in self.dir_files():
            return None
        return self.res.functions.get(name)

    def package_function(self, path, sc):
        f = self.res.functions.get(path)
        if f is None:
            f = self.res.var_refusal(path)
        return f

    def _prints(self, name, sc):
        return name in _ml.PRINT_FUNCS and name not in sc.funcs and name not in self.dir_files()

    def _print(self, name, args, nargout):
        if nargout > 0:
            if name == "fprintf" and args and not isinstance(args[0], str):
                return self.res.fn_fprintf(args, nargout)       # the number of characters written to a file
            raise Unsupported(f"output of {name}", "display")
        _ml.print_call(self, name, args)
        return []

    def exec_simple(self, s, sc):
        if type(s) is not _ml.Assign or not _ml.assigns_options(s):
            return self._exec_shown(s, sc)
        before = self.res._flat_options()
        self._exec_shown(s, sc)
        after = self.res._flat_options()
        if after is before:
            return None
        theirs = set()
        if any(type(x) is _ml.Id and x.name == "options_" for x in s.targets):
            e = s.rhs.base if type(s.rhs) is _ml.Index else s.rhs
            if type(e) is _ml.Id and e.name != "options_" and e.name not in sc.vars and e.name not in sc.global_names \
                    and e.name not in sc.funcs and e.name not in self.dir_files():
                return None          # [..., options_] = <a function of Dynare>(...): what it writes is its own
            # "options_ = saved_copy" puts back what Dynare's commands have written since: those fields are theirs
            theirs = set(self.res._json_opts) | self.res._command_fields
        changed = [(k, k in before, v) for k, v in after.items()
                   if not (k in before and (v is before[k] or same_value(v, before[k])))
                   and not (theirs and any(k == t or k.startswith(t + ".") for t in theirs))]
        try:
            _opt.check_matlab_option_writes(self.res.model, changed)
        except _opt.UnhonouredOption as exc:
            raise Unsupported(str(exc), "option") from None
        for k, _, v in changed:
            if k == "DynareRandomStreams.seed":   # the chains and SMC samplers seed from it; the generators are not reseeded
                self.res.seed = float(np.asarray(v, float).ravel()[0]) if np.size(v) == 1 else v
        return None

    def _exec_shown(self, s, sc):
        """The statement, and its value shown if it has no semicolon."""
        if not s.echo or type(s) not in (_ml.Assign, _ml.ExprStmt):
            return super().exec_simple(s, sc)
        if type(s) is _ml.Assign:
            super().exec_simple(s, sc)
            if type(s.rhs) is _ml.Range and len(s.targets) == 1 and type(s.targets[0]) is _ml.Id:
                v = np.asarray(sc.vars.get(s.targets[0].name, 0), float)
                if not np.all(v == np.floor(v)):    # Octave keeps a range and prints a non-integer one with wider columns
                    self._not_shown(s.targets[0].name)
                    return None
            targets = [x for x in (self._expand_cs_targets(s.targets, sc) if s.brk else s.targets) if x is not None]
            for x in targets:
                e = x
                while type(e) is not _ml.Id and hasattr(e, "base"):
                    e = e.base
                self._echo(getattr(e, "name", None), sc)
            return None
        e = s.e
        if type(e) is _ml.Id and e.name in sc.vars:
            self._echo(e.name, sc)
            return None
        vals = self.ev_multi(e, sc, 0)
        if vals:
            if type(e) is not _ml.Id:
                sc.vars["ans"] = vals[0]
            self._show("ans", vals[0])
        return None

    def _echo(self, name, sc):
        if name in sc.vars:
            self._show(name, sc.vars[name])
        else:                                       # a global, or a target that is not a plain variable
            self._not_shown(name)

    def _show(self, name, value):
        text = _ml.echo_text(self, name, value)
        if text is None:
            self._not_shown(name)
        else:
            _ml._emit(text)

    def _not_shown(self, name):
        if not self.echo_warned:
            self.echo_warned = True
            warnings.warn("MATLAB code in the .mod file: a statement with no semicolon shows its value in MATLAB; pydyn shows real "
                          f"numbers, logicals and one-row text only, so {name or 'a value'} (and any other such value of this run) "
                          "is not shown")

    def call_node(self, name, argnodes, nargout, sc):
        if self._prints(name, sc):
            args = []
            try:
                for a in argnodes:
                    if type(a) is _ml.ColonAll:
                        args.append(":")
                        continue
                    cs = self._cs_items(a, sc) if type(a) is _ml.Field or type(a) is _ml.Index and a.brace else None
                    if type(a) is _ml.Str and a.dq:
                        args.append(_ml.dq_value(a.v))
                    elif cs is None:
                        args.append(self.ev(a, sc))
                    else:
                        args.extend(cs)
            except Unsupported as u:
                if getattr(u, "kind", None) != "clock":
                    raise
                warnings.warn(f"MATLAB code in the .mod file: {name} of an elapsed time (toc) is not printed by pydyn")
                return []
            return self._print(name, args, nargout)
        if self._live(name, sc) is not None:
            args = []
            for a in argnodes:
                if type(a) is _ml.ColonAll:
                    args.append(":")
                    continue
                cs = self._cs_list(a, sc) if type(a) is _ml.Index and a.brace else None
                if cs is None:
                    args.append(self.ev(a, sc))
                else:
                    args.extend(cs)
            return self.call(name, args, nargout, sc)
        if name in self.res.noops and name not in sc.funcs and name not in self.dir_files():
            for a in argnodes:                         # arguments are evaluated: they may fail or have effects
                if type(a) not in (_ml.Str, _ml.Num, _ml.ColonAll):
                    self.ev_multi(a, sc, 1)
            if nargout > 0:
                raise Unsupported(f"{name}: its output is not available (pydyn draws nothing)", "display")
            return []
        return super().call_node(name, argnodes, nargout, sc)

    def call(self, name, args, nargout, sc):
        if self._prints(name, sc):                  # feval, cellfun ... of a printing function
            return self._print(name, args, nargout)
        f = self._live(name, sc)
        if f is not None:
            self.scope_stack.append(sc)
            try:
                r = f(args, nargout)
            finally:
                self.scope_stack.pop()
            return r if type(r) is list else ([] if r is None else [r])
        return super().call(name, args, nargout, sc)

    def command(self, s, sc):
        name = s.name
        if self._prints(name, sc):                  # command syntax: warning off, format long, disp hello
            return self._print(name, [a.strip("'\"") for a in s.args.split()], 0)
        if name in self.res.functions and name not in sc.funcs and name not in self.dir_files():
            words = [a.strip("'\"") for a in s.args.split()]
            return self.call(name, words, 0, sc)
        return super().command(s, sc)

    def load_file(self, args, sc):
        return self.res.fn_load([a.strip("'\"") for a in args], 0, sc=sc)


# ======================================================================================= MAT files
def _to_mat_file(v, name):
    """An interpreter value as scipy.io.savemat writes it (the inverse of mat_value)."""
    if isinstance(v, (np.floating, float, int)):
        return np.array([[float(v)]])
    if isinstance(v, (np.bool_, bool)):
        return np.array([[bool(v)]])
    if isinstance(v, np.ndarray) and v.dtype.kind in "fb":
        return v.copy()
    if isinstance(v, str):
        return v if v else np.zeros((0, 0))
    if isinstance(v, Cell):
        out = np.empty(v.shape, dtype=object)
        for k, x in enumerate(v.items):
            out[np.unravel_index(k, v.shape, order="F")] = _to_mat_file(x, name)
        return out
    if isinstance(v, Struct) and not hasattr(v, "get_field"):
        return {k: _to_mat_file(x, name) for k, x in v.items()}
    if hasattr(v, "as_mat_array"):               # a computed struct array (pydyn.matlab.StructGrid)
        return v.as_mat_array(lambda x: _to_mat_file(x, name))
    if isinstance(v, Tainted):
        raise Unsupported(f"save: '{name}' is unknown ({v.why})", "tainted")
    if hasattr(v, "as_mat_struct"):              # a dseries is written as a struct (data, name, init, freq): read back as a struct
        return {k: _to_mat_file(x, name) for k, x in v.as_mat_struct().items()}
    raise Unsupported(f"save: '{name}' is a {_ml._class(v)} value pydyn does not write", "file")


def mat_value(v):
    """A value read from a MAT-file (``scipy.io.loadmat`` with ``struct_as_record=True``) as the interpreter holds it."""
    if isinstance(v, np.ndarray) and v.dtype.names:
        if v.size == 1:
            s = Struct()
            for n in v.dtype.names:
                s[n] = mat_value(v[n].ravel()[0] if v[n].size == 1 else v[n])
            return s
        if v.ndim != 2:
            return Tainted("an N-dimensional struct array read from a MAT-file")
        names = list(v.dtype.names)
        cols = {n: v[n].ravel(order="F") for n in names}
        elems = [Struct((n, mat_value(cols[n][k])) for n in names) for k in range(v.size)]
        return _ml.struct_array(v.shape, elems, names)
    if isinstance(v, np.ndarray) and v.dtype == object:
        if v.size == 1 and v.ravel()[0] is None:                    # a struct without fields
            return Struct()
        if v.ndim > 2:
            return Tainted("an N-dimensional cell array read from a MAT-file")
        return Cell([mat_value(x) for x in v.ravel(order="F")], v.shape if v.ndim == 2 else (1, v.size))
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "U":
            if v.ndim <= 1 or v.shape[0] == 1:
                return str("".join(v.ravel())) if v.size else ""
            return Cell([str(x).rstrip() for x in v], (v.shape[0], 1))
        if v.dtype.kind == "b":
            if v.ndim > 2:
                return ret(v.copy())
            return ret(v.reshape(v.shape if v.ndim == 2 else (1, -1))) if v.size else np.zeros((0, 0), bool)
        if v.dtype.kind in "fiu":
            if np.iscomplexobj(v):
                return Tainted("a complex array read from a MAT-file")
            a = v.astype(float) if v.ndim >= 2 else v.astype(float).reshape(1, -1)
            return ret(a)
        return Tainted(f"a MAT-file value of class {v.dtype}")
    if isinstance(v, (bool, np.bool_)):
        return np.bool_(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return _F(v)
    if isinstance(v, str):
        return v
    return Tainted(f"a MAT-file value of type {type(v).__name__}")


# ======================================================================================= the workspace
#: Dynare statements that only declare (they run through ``Model._exec_statement``)
DECLARATIONS = {"param_init", "initval", "endval", "histval", "shocks", "mshocks", "varobs", "estimated_params",
                "estimated_params_init", "estimated_params_bounds", "estimated_params_remove", "occbin_constraints",
                "observation_trends", "estimation_data", "planner_objective", "osr_params", "optim_weights",
                "osr_params_bounds", "homotopy", "load_params_and_steady_state", "heteroskedastic_shocks",
                "conditional_forecast_paths", "perfect_foresight_controlled_paths", "initval_file", "histval_file",
                "set_time", "shock_groups", "init2shocks", "filter_initial_state", "irf_calibration", "moment_calibration"}
#: statements that print or write files only: skipped
IGNORED = {"write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model",
           "write_latex_steady_state_model", "model_info", "resid", "model_diagnostics",
           "dsample", "dynatype", "dynasave"}
#: statements whose options Dynare's driver writes into options_ (the rest declare)
_NO_OPTIONS_KINDS = {"param_init", "initval", "endval", "histval", "shocks", "mshocks", "estimated_params",
                     "estimated_params_init", "estimated_params_bounds", "varobs"}
#: options of ``steady`` (and ``check``, which takes them) that the steady-state code reads
STEADY_KEYS = {"solve_algo", "solve_tolf", "solve_tolx", "steadystate.nocheck", "steady.maxit", "homotopy_mode",
               "homotopy_steps", "homotopy_force_continue", "homotopy_from_initval_to_endval", "qz_criterium", "qz_zero_threshold",
               "markowitz", "fsolve_options"}
#: options_ fields whose pydyn readers have another default than Dynare: always passed on
_ALWAYS_OPTIONS = ("order",)
#: what the driver remembers about the live structs (:meth:`_Core._with_structs`)
_STRUCT_STATE = ("_last_ss", "_ss_logged", "_flag_kept", "_flat", "touched", "_json_opts", "_left_options", "refused")


def _text_matrix(path):
    """The matrix that Octave's ``load`` reads from a text file of numbers (rows of equal length, blank- or comma-separated,
    ``%`` or ``#`` comments), or None where the file is something else."""
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return None
    if re.search(r"^\s*# name:", text, re.M):                     # Octave's own text format
        return None
    number = r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[Ii]nf|NaN)"
    rows = []
    for line in text.splitlines():
        line = re.split("[%#]", line, maxsplit=1)[0].strip()
        if not line:
            continue
        cells = re.split(r"\s*,\s*|\s+", line)
        if not all(re.fullmatch(number, c) for c in cells) or (rows and len(cells) != len(rows[0])):
            return None
        rows.append(cells)
    return np.array(rows, float) if rows else None


class _Core(CommandsMixin):
    """The workspace of a .mod file run by :func:`dynare`: ``M_``, ``options_``, ``oo_``, the MATLAB variables
    (``vars``), the :class:`pydyn.Model` (``model``) and Dynare's commands as methods."""

    def __init__(self, model: Model, mod_file, *, shocks=None, seed=None, nograph=True):
        from .octave_rng import OctaveRandom
        from .results_m import build_M
        self.model = model
        model._sigma_e_flag = True                  # M_.sigma_e_is_diagonal as Dynare's driver and commands set it
        model.declared.series_file = self.series_file
        self.mod_file = Path(mod_file)
        self.name = self.mod_file.stem
        self.refused: dict = {}
        self.touched = set(_ALWAYS_OPTIONS)
        self._json_opts: dict = {}
        self._flat: dict = {}
        self._left_options: dict = {}               # see leave_options
        self._command_fields: set = set()           # fields of options_ that commands have written
        self.shocks = dict(shocks or {})            # {k: exo path}: shocks reused by the k-th stoch_simul with periods > 0
        self._n_simul = 0
        self.seed = 0 if seed is None else seed
        self.rng = OctaveRandom(self.seed)         # Dynare's default stream under Octave: randn('state', 0)
        self._ss_logged = False
        self._flag_kept = False                     # Dynare's options_.logged_steady_state would be 1 with levels in oo_
        self._info = (0.0,)                         # info of the last stoch_simul
        self.last_k = -1
        self.current = None
        self.warnings = []
        self.host = _LiveHost(self)
        mod_dir = model.json_dir.parents[2]
        self.I = LiveInterp(mod_dir, self.host, self)
        from .gfx import Ledger as _Ledger
        self.gfx = _Gfx(root=mod_dir, ledger=_Ledger(mod_dir, model.json_dir.parents[1] / self._WRITTEN))
        self.I.session = self
        self.I.base.vars = _ml.Workspace(model)
        self.I.base.global_names = set(_HOST_GLOBALS)
        model._matlab = _LiveMatlab(self)
        opts = default_options()
        opts["dirname"] = self.name
        opts["dynare_version"] = "7.2"
        opts["nograph"] = np.bool_(bool(nograph))
        self._no_figures = bool(nograph)                           # of the run; options_.nograph may be set by one command for the later ones
        # ModFile.cc writes these from the options of the model block; default_option_values.m sets steadystate_flag from the files
        # that are there and options_.ms.file_tag to the name of the .mod file
        from .blocks import model_block_options
        block_opts = model_block_options(model)
        for key in ("linear", "block", "bytecode", "use_dll"):
            opts[key] = np.bool_(key in block_opts or (key == "linear" and bool(model.linear)))
        opts["ms"]["file_tag"] = self.name
        opts["steadystate_flag"] = _F(self._steadystate_flag())
        from .optimal_policy import is_ramsey
        opts["ramsey_policy"] = np.bool_(is_ramsey(model))      # ModFile.cc: options_.ramsey_policy = ramsey_model_present
        M = build_M(model, self.name)
        _set_epilogue_names(M, model, self.mod_file)
        self.I.globals["M_"] = tag_tree(M, "M_")
        self.I.globals["options_"] = tag_tree(opts, "options_")
        self.I.globals["oo_"] = tag_tree(self._initial_oo(), "oo_")
        self._flat = flatten(self.options_)
        self.functions = self._build_functions()
        self._mi_install()
        self.noops = _NOOP_NAMES
        self.het_declare()
        self._last_ss = None
        self._stmt_keys = {}
        self._push_all()

    # ------------------------------------------------------------------ the three structs
    @property
    def M_(self):
        return self.I.globals["M_"]

    @property
    def options_(self):
        return self.I.globals["options_"]

    @property
    def oo_(self):
        return self.I.globals["oo_"]

    @property
    def vars(self):
        """The MATLAB workspace of the .mod file (dict)."""
        return self.I.base.vars

    def set_global(self, name, value):
        if not isinstance(value, Struct):
            raise Unsupported(f"{name} is replaced by a value that is not a struct", "results")
        if not isinstance(value, RStruct) or getattr(value, "_dyn", None) != name:
            value = tag_tree(value, name)
        self.I.globals[name] = value

    def set_M(self, path, value):
        self.I.globals["M_"] = struct_set(self.M_, path, value)

    def set_oo(self, path, value):
        self.I.globals["oo_"] = struct_set(self.oo_, path, value)
        if path == "steady_state":
            # a command that computes oo_.steady_state leaves levels.  options_.logged_steady_state keeps its value, as in
            # Dynare (steady.m does not reset it), but pydyn does not read the levels as logs
            self._ss_logged = False

    def ss_is_logged(self):
        """Whether oo_.steady_state holds logs: after stoch_simul(loglinear) (options_.logged_steady_state = 1), until a
        command writes oo_.steady_state again."""
        return bool(getattr(self, "_ss_logged", False))

    def log_variable_mask(self):
        from .perturbation import log_mask
        return log_mask(self.model)

    def oo_steady_levels(self, key="steady_state"):
        """oo_.steady_state (or another vector of oo_) in levels: the undo of the logging that stoch_simul.m does."""
        # without a model block Dynare's driver does not create oo_.steady_state
        ys = np.asarray(farr(self.oo_.get(key, np.zeros((self.model.n_endo, 1)))), float).ravel(order="F")
        if key == "steady_state" and self.ss_is_logged() and ys.size == self.model.n_endo:
            ys = ys.copy()
            k = self.log_variable_mask()
            ys[k] = np.exp(ys[k])
        return ys

    def set_options(self, path, value):
        self.I.globals["options_"] = struct_set(self.options_, path, value)
        self._command_fields.add(path)

    def leave_options(self, path, value):
        """A field of options_ that Dynare's own code sets as a by-product (not an option of the .mod file): it can be read, and it is
        not handed to the option readers as a request, unless the .mod file changes it afterwards."""
        self.set_options(path, value)
        self._left_options[path] = value

    def refuse(self, tag, names, why):
        for n in names:
            self.refused[(tag, n)] = why

    def unrefuse(self, tag, names):
        for n in names:
            self.refused.pop((tag, n), None)

    def _initial_oo(self):
        m = self.model
        oo = rstruct("oo_")
        oo["dynare_version"] = "7.2"
        oo["exo_simul"] = empty()
        oo["endo_simul"] = empty()
        oo["dr"] = empty()
        oo["exo_steady_state"] = col(np.zeros(m.n_exo)) if m.n_exo else empty()
        oo["exo_det_steady_state"] = col(np.zeros(m.n_exo_det)) if m.n_exo_det else empty()
        oo["exo_det_simul"] = empty()
        oo["initial_steady_state"] = empty()
        oo["initial_exo_steady_state"] = empty()
        oo["initval_series"] = _ds_empty()              # global_initialization.m
        oo["gui"] = Struct(ran_estimation=np.bool_(False), ran_stoch_simul=np.bool_(False),
                           ran_calib_smoother=np.bool_(False), ran_perfect_foresight=np.bool_(False),
                           ran_shock_decomposition=np.bool_(False), ran_realtime_shock_decomposition=np.bool_(False))
        if m.raw.get("model", True):                     # DynamicModel::writeDriverOutput, not called without equations
            oo["steady_state"] = col(np.zeros(m.n_endo))
        return oo

    # ------------------------------------------------------------------ MATLAB <-> model
    def dname_dir(self):
        """``M_.dname``'s folder under the .mod file's folder: where Dynare writes ``Output/``, ``metropolis/`` and the results
        file.  ``dynare_estimation.m`` moves ``M_.dname`` to ``<fname>_<nobs>`` for each sample end of a recursive estimation."""
        d = self.M_.get("dname") if hasattr(self.M_, "get") else None
        d = str(d) if isinstance(d, str) and d else self.model.json_dir.parents[1].name
        return self.model.json_dir.parents[2] / d

    def pull(self):
        """MATLAB-side state (M_, options_, oo_) into the model, before a Dynare statement or function runs."""
        m, M = self.model, self.M_
        try:
            p = np.asarray(farr(M["params"]), float).ravel(order="F")
            if p.size != len(m.param_names):
                raise ResultsError(f"M_.params must have {len(m.param_names)} elements (it has {p.size})")
            m.params[:] = p
            S = np.asarray(farr(M["Sigma_e"]), float)
            if S.shape != (m.n_exo, m.n_exo):
                raise ResultsError(f"M_.Sigma_e must be {m.n_exo}x{m.n_exo}")
            m.Sigma_e[:] = S
            C = np.asarray(farr(M["Correlation_matrix"]), float)
            if C.shape == (m.n_exo, m.n_exo):
                m.Correlation_matrix = C.copy()
            K = np.asarray(farr(M["Skew_e"]), float) if "Skew_e" in M else np.zeros((0, 4))
            if K.size and (K.ndim != 2 or K.shape[1] != 4):
                raise ResultsError("M_.Skew_e must have four columns (three indices of shocks and a value)")
            m.Skew_e = K.reshape(-1, 4).copy()
            m._csn = self.pull_csn()
            H = np.asarray(farr(M["H"]), float)
            if m.varobs and H.shape == (len(m.varobs), len(m.varobs)):
                C = np.asarray(farr(M["Correlation_matrix_ME"]), float) if "Correlation_matrix_ME" in M else None
                m.set_me_H(H, m.varobs, C if C is not None and C.shape == H.shape else None)
        except Unsupported:
            raise
        self._pull_det_shocks()
        ep = self.I.base.vars.get("estim_params_") if hasattr(self.I.base.vars, "get") else None
        ep = self.I.globals.get("estim_params_") if ep is None else ep
        if isinstance(ep, np.ndarray) and ep.size == 0:             # ``estim_params_ = [];``: no estimated parameter is left
            m.declared.estimated, m.declared.has_estimated = [], False
        self._pull_steady()
        self._pull_options()
        self._pull_restrictions()
        m._dynare_solve_algo = int(self.opt("solve_algo", 4))
        m._kalman_algo = self.opt("kalman_algo", 0)
        m._dynare_stream = self.rng                 # dynare_solve.m's random initial guesses come from the run's Octave stream
        # DsgeSmoother.m and the filters read these options_ fields as they stand when they run, not as the statements of the whole
        # file would leave them (pydyn.smoother._resolve_options)
        m._smoother_live = self._live_options()

    def _live_options(self):
        """The options_ fields of ``pydyn.smoother.LIVE_OPTIONS`` as the model takes them; worked out again only when one of them was written."""
        from .smoother import LIVE_OPTIONS
        csn = ("prune_tol", "mvnlogcdf", "rank_deficiency_transform")
        flat = self._flat_options()
        read = [flat.get(k) for k in LIVE_OPTIONS] + [flat.get("skewed_kalman." + k) for k in csn]
        last = self.__dict__.get("_live_last")
        if last is None or len(last[0]) != len(read) or not all(map(operator.is_, last[0], read)) \
                or any(isinstance(v, np.ndarray) and v.size > 1 for v in read):       # a vector may have been written into
            live = {}
            for k in LIVE_OPTIONS:
                v = self.opt(k)
                if k in ("first_obs", "nobs") and (v is None or (np.ndim(v) == 0 and v != v)):
                    v = 1 if k == "first_obs" else None
                live[k] = v if v is None or isinstance(v, (list, str)) else (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
            live["skewed_kalman"] = {k: self.opt("skewed_kalman." + k) for k in csn if self.opt("skewed_kalman." + k) is not None}
            last = self._live_last = (read, live)
        return {k: list(v) if type(v) is list else dict(v) if type(v) is dict else v for k, v in last[1].items()}

    def _pull_steady(self):
        """oo_.steady_state / oo_.exo_steady_state into the model's initval (guess) and its record of oo_."""
        m, oo = self.model, self.oo_
        ys_raw = np.asarray(farr(oo["steady_state"]) if "steady_state" in oo else np.zeros(m.n_endo), float).ravel(order="F")
        xs = np.asarray(farr(oo["exo_steady_state"]), float).ravel(order="F") if m.n_exo else np.zeros(0)
        if m.n_exo_det:
            xd = np.asarray(farr(oo["exo_det_steady_state"]), float).ravel(order="F")
            if xd.size != m.n_exo_det:
                raise ResultsError("oo_.exo_det_steady_state has the wrong size")
            for v, x in zip(m.exo_det_names, xd):
                m._oo[v] = m.initval[v] = float(x)
        if ys_raw.size != m.n_endo or xs.size != m.n_exo:
            raise ResultsError("oo_.steady_state / oo_.exo_steady_state have the wrong size")
        ys = self.oo_steady_levels()                 # the model works with levels; _last_ss keeps what oo_ holds
        last = self._last_ss
        if last is not None and (not np.array_equal(last[0], ys_raw, equal_nan=True) or not np.array_equal(last[1], xs, equal_nan=True)):
            # MATLAB code assigned oo_.steady_state / oo_.exo_steady_state: later steady-state computations start
            # from it and the perfect-foresight replay sees the new values (as the loader's oo_write does)
            names = list(m.endo_names) if not np.array_equal(last[0], ys_raw, equal_nan=True) else list(m.exo_names)
            vals = ys if names == list(m.endo_names) else xs
            ev = {k: float(v) for k, v in zip(names, vals)}
            m._oo.update(ev)
            m._oo_assign(ev)
            m._oo_events.append((self.last_k, "steady_state" if names == list(m.endo_names) else "exo_steady_state", ev))
        for v, x in zip(m.endo_names, ys):
            m._oo[v] = float(x)
            m.initval[v] = float(x)
        for v, x in zip(m.exo_names, xs):
            m._oo[v] = float(x)
            m.initval[v] = float(x)
        self._last_ss = (ys_raw.copy(), xs.copy())

    def _pull_options(self):
        """options_ is the source of truth for re-runs: what any statement or MATLAB line wrote becomes the
        options the model's statement-options dicts hold (pydyn.options.accumulated)."""
        flat = self._flat_options()
        # nothing written since the last time (a user function called for every draw): the values are the same objects
        kept = self.__dict__.setdefault("_pulled", [])
        if _same_objects(flat, self._flat):
            for flat0, touched, js, left, legacy, tree in kept:
                if _same_objects(flat, flat0) and self.touched == touched and _same_objects(self._json_opts, js) \
                        and _same_objects(self._left_options, left):
                    return self._give_options(legacy, tree)
        for k, v in flat.items():
            old = self._flat.get(k, _MISSING)
            if v is old and k not in self._left_options:
                continue
            if k in self._left_options and same_value(v, self._left_options[k]):
                self.touched.discard(k)
            elif old is _MISSING or not same_value(v, old):
                self.touched.add(k)
        self._flat = flat
        legacy = {}
        for k in self.touched:
            if k not in flat:
                continue
            v = flat[k]
            orig = self._json_opts.get(k)
            if orig is not None and same_value(v, orig[0]):
                legacy[k] = orig[1]
                continue
            pv = py_value(v)
            if isinstance(pv, (list, str)) and not pv:
                continue                                # [] (and '') is "not set" in options_
            legacy[k] = pv
        tree = _tree(flat)
        kept.insert(0, (flat, set(self.touched), dict(self._json_opts), dict(self._left_options), legacy, tree))
        del kept[3:]                                    # a function called with structs of its own switches between a few states
        self._give_options(legacy, tree)

    def _flat_options(self):
        """``flatten(options_)``; the dict made last (nobody writes to it) while options_ has the same leaves."""
        last = self.__dict__.get("_flat_last")
        changed = None if last is None else last[0].diff(self.options_, adopt=True)
        if changed == []:
            return last[1]
        if changed is None:
            flat, snapshot = flatten(self.options_), _Snapshot(self.options_)
        else:                                               # some leaves were written: the others as before
            flat, snapshot = dict(last[1]), last[0]
            flat.update(changed)
        self._flat_last = (snapshot, flat)
        return flat

    def _give_options(self, legacy, tree):
        """``legacy``: the options set by statements or MATLAB lines, as the model's option readers expect them; ``tree``: options_ itself (the
        model gets a copy: its own code may write to it)."""
        legacy = {k: list(v) if type(v) is list else v for k, v in legacy.items()}
        m = self.model
        steady = {k: v for k, v in legacy.items() if k in STEADY_KEYS}
        for kind in ("steady", "check"):
            m.options[kind] = dict(steady)
            m._options_parsed[kind] = m.options[kind]
        for kind in ("stoch_simul", "estimation", "calib_smoother"):
            m.options[kind] = dict(legacy)
            m._options_parsed[kind] = m.options[kind]
        m.options_sequence = [(kind, m.options[kind]) for kind in ("steady", "check", "stoch_simul", "estimation",
                                                                    "calib_smoother")]
        m.declared.dataset = {k[len("dataset."):]: v for k, v in legacy.items() if k.startswith("dataset.")}
        # options_.x = ... assignments, which some readers (forecast, perfect foresight, steady-state files) look at
        given = self.__dict__.get("_given_tree")
        if given is None or given[0] is not tree or m.matlab_options is not given[1] or not given[2].unchanged(given[1]):
            copy = _copy_tree(tree)
            given = self._given_tree = (tree, copy, _Snapshot(copy))
        m.matlab_options = given[1]

    def push(self):
        """The model's calibration into M_ (after a statement that may have changed it)."""
        m = self.model
        shape = row if m.heterogeneous and not m.n_endo else col          # without aggregate equations the driver fills M_.params = [] in
        self.set_M("params", shape(m.params) if len(m.params) else np.full((0, 1), np.nan))      # NaN(0, 1) of the driver
        S = mat(m.Sigma_e)
        self.set_M("Sigma_e", S)
        self.set_M("Correlation_matrix", mat(m.Correlation_matrix))
        self.set_M("Skew_e", np.array(m.Skew_e, float).reshape(-1, 4))
        diagonal = not np.any(m.Sigma_e - np.diag(np.diag(m.Sigma_e)))
        self.set_M("sigma_e_is_diagonal", np.bool_(m._sigma_e_flag if getattr(m, "_replicate_dynare_bugs", False) else diagonal))
        if m.varobs:
            h = m.me_H(m.varobs)
            # Dynare: the scalar 0 without measurement errors (set_prior.m makes it a matrix when their variances are estimated)
            declared = getattr(m, "_me_declared", False)     # the driver: M_.H = zeros(n, n), then filled
            self.set_M("H", mat(h) if np.any(h != 0) or declared or getattr(self, "_H_matrix", False) else _F(0.0))
            # M_.Correlation_matrix_ME: the identity (the scalar 1 without calibrated measurement errors), with the
            # correlations of 'corr' statements
            has_me = bool(np.any(h != 0)) or declared
            self.set_M("Correlation_matrix_ME", mat(m.me_corr_matrix(m.varobs)) if has_me else _F(1.0))

    def _steadystate_flag(self):
        """default_option_values.m: 2 with a steady_state_model block (the preprocessor's +<fname>/steadystate.m), 1 with a
        <fname>_steadystate.m file, else 0."""
        if self.model.steady_state_model:
            return 2.0
        return 1.0 if (self.model.json_dir.parents[2] / f"{self.name}_steadystate.m").is_file() else 0.0

    def _push_all(self):
        self.push()
        self.push_steady()

    def push_steady(self):
        m = self.model
        ys = np.array([m._oo.get(v, 0.0) for v in m.endo_names], float)
        xs = np.array([m._oo.get(v, 0.0) for v in m.exo_names], float)
        if m.raw.get("model", True):
            self.set_oo("steady_state", col(ys))
        if m.n_exo:
            self.set_oo("exo_steady_state", col(xs))
        if m.n_exo_det:
            self.set_oo("exo_det_steady_state", col(m.exo_det_steady()))
        self._last_ss = (ys.copy(), xs.copy())

    def write_options(self, opts):
        """Dynare's driver writes the options of a statement into options_ (``options_.x = ...``)."""
        for key, val in (opts or {}).items():
            old = self._json_opts.get(key)
            if old is not None and type(val) in (bool, int, float, str) and type(old[1]) is type(val) and repr(old[1]) == repr(val) \
                    and struct_get(self.options_, key) is old[0]:
                self.touched.add(key)                   # the statement before wrote this value, and it is still there
                continue
            v = option_value(val, key)
            self.set_options(key, v)
            self._json_opts[key] = (v, val)
            self.touched.add(key)
        self._flat = self._flat_options()

    # ------------------------------------------------------------------ the run
    def run(self):
        m = self.model
        sts = m.statements
        self.install_preprocessor_latex()              # the .tex files Dynare's preprocessor writes while it preprocesses
        if any(st["statementName"] in ("native", "verbatim") for st in sts):
            lines = [(_ml.native_dates(st["string"]) if st["statementName"] == "native" else st["string"])
                     .replace("occbin.unpack_simulations", "occbin_unpack_simulations")
                     .replace("occbin.forecast(", "occbin_forecast(")
                     .replace("occbin.make_chart(", "occbin_make_chart(")
                     .replace("identification.get_minimal_state_representation(", "identification_get_minimal_state_representation(")
                     if st["statementName"] in ("native", "verbatim") else ("dyn", k)
                     for k, st in enumerate(sts)]
            try:
                body, funcs = _ml.parse(lines)
            except _ml.ParseError as exc:
                raise ResultsError(f"MATLAB code in the .mod file cannot be parsed: {exc}") from None
            if "occbin_make_chart" not in funcs and any(isinstance(x, str) and "occbin_make_chart(" in x for x in lines):
                text = (Path(__file__).parent / "data" / "occbin_make_chart.m").read_text()
                funcs = {**funcs, **_ml.parse(text)[1]}
        else:
            body, funcs = [_ml.Dyn(k, None) for k in range(len(sts))], {}
        self.I.base.funcs = funcs
        #: the Dynare statements that run whatever the file's MATLAB code decides (those outside its blocks, up to a ``return``)
        self._unconditional_statements = []
        for node in body:
            if isinstance(node, _ml.Return):
                break
            if isinstance(node, _ml.Dyn):
                self._unconditional_statements.append(node.k)
        with np.errstate(**_ml._ERRSTATE):
            t0 = _time.perf_counter()
            self._guard(lambda: self.I.exec_block(body, self.I.base), top=True)
        self.set_oo("time", _F(_time.perf_counter() - t0))           # the driver's last lines: oo_.time = toc(tic0)
        self._save_results()
        for name in ("M_", "options_", "oo_"):                       # what the caller reads, at any depth
            self.I.globals[name] = attribute_access(self.I.globals[name])
        return self

    def _guard(self, fn, top=False, what=""):
        """Run ``fn``, turning the interpreter's exceptions into ResultsError."""
        try:
            with run_scope(self.model):
                return fn()
        except _ml._ReturnSig:
            if not top:
                raise
        except (_ml._BreakSig, _ml._ContinueSig):
            raise ResultsError("MATLAB break/continue outside a loop in the .mod file") from None
        except ResultsError:
            raise
        except MatlabError as exc:
            raise ResultsError(f"MATLAB error in the .mod file{self._where()}{what}: {exc}", str(exc)) from None
        except Unsupported as u:
            raise ResultsError(f"cannot run the .mod file{self._where()}{what}: {u}") from None
        except _ml.PY_ERRORS as exc:
            err = _ml._python_error(exc, "error")
            if err is None:
                raise
            raise ResultsError(f"cannot run the .mod file{self._where()}{what}: {err}") from None
        except ArithmeticError as exc:
            raise ResultsError(f"arithmetic error in the .mod file{self._where()}{what}: {exc}") from None

    def _where(self):
        k = self.last_k
        if k is not None and 0 <= k < len(self.model.statements):
            return f" (after the statement <{self.model.statements[k]['statementName']}> number {k + 1})"
        return ""

    def _histval_file_to_M(self, st):
        """``[M_.endo_histval, M_.exo_histval, M_.exo_det_histval] = histvalf(M_, options_histvalf)``"""
        import importlib
        pf = importlib.import_module(__package__ + ".perfect_foresight")
        m = self.model
        try:
            s = pf.histvalf_initvalf(m, "HISTVAL", st.get("options", {}), st.get("_series"))[0]
        except (ValueError, NotImplementedError, OSError) as exc:
            raise ResultsError(f"histval_file: {exc}") from None
        L, ml = int(m.info.get("orig_maximum_lag", 1)), int(m.info["maximum_lag"])
        if len(next(iter(s.values()))) != L:
            msg = "histval_file: number of observations does not correspond to the number of lags in the model"
            raise ResultsError(msg, msg)
        for field, names in (("endo_histval", m.endo_names), ("exo_histval", m.exo_names)):
            self.set_M(field, mat(np.array([s[v][L - ml:] for v in names], float).reshape(len(names), ml)) if names else empty())

    def _histval_to_M(self, st):
        """M_.endo_histval / M_.exo_histval: one column per lag (Dynare: column maximum_lag + lag)."""
        m = self.model
        ml = max(int(m.info["maximum_lag"]), 1)
        if any(a.get("type") != 6 for a in m.raw.get("aux_vars", [])):
            # auxiliary variables (lags beyond the first, diff(), exogenous lags): the driver's histval_dseries and
            # dynamic_set_auxiliary_series (pydyn.backward.histval_matrices)
            from .backward import BackwardError, histval_matrices
            try:
                live = self._sim_live()
                endo, exo = histval_matrices(m, m._stmt_values.get(id(st), {}), m.params.copy(), live["ss"])
            except BackwardError as exc:
                raise ResultsError(f"histval: {exc}") from None
            self.set_M("endo_histval", mat(endo))
            self.set_M("exo_histval", mat(exo))
            return
        endo, exo = np.zeros((m.n_endo, ml)), np.zeros((m.n_exo, ml))
        for (name, lag), v in m._stmt_values.get(id(st), {}).items():
            col_ = ml + int(lag) - 1
            if not 0 <= col_ < ml:
                continue
            if name in m._ie:
                endo[m._ie[name], col_] = v
            elif name in m._ix:
                exo[m._ix[name], col_] = v
        self.set_M("endo_histval", mat(endo))
        self.set_M("exo_histval", mat(exo))

    def exec_dyn(self, k):
        """One Dynare statement of the file."""
        m = self.model
        st = m.statements[k]
        kind = st["statementName"]
        self.last_k = k
        why = _opt_policy.check_statement(kind, st.get("options"))
        if why:                                         # an option pydyn does not act on is never silently dropped
            raise ResultsError(f"<{kind}>: {why}")
        for text in _opt_policy.no_effect(kind, st.get("options"), getattr(m, "_replicate_dynare_bugs", False)):
            from .options import warn_once
            warn_once(m, text)
        self.pull()
        m._reduction_default = None             # set again by the statements that solve with dr=cycle/logarithmic_reduction
        if kind in _VAR_LIST_STATEMENTS:                # the driver's ``var_list_ = {...};`` before the call
            self.vars["var_list_"] = cellstr([str(x) for x in (st.get("symbol_list") or [])])
        try:
            if kind in IGNORED:
                self._ignored_statement_options(st)
            elif kind in DECLARATIONS:
                self.declare(st)
            else:
                handler = getattr(self, "st_" + kind, None)
                if handler is None:
                    raise ResultsError(f"the Dynare statement <{kind}> is not supported by pydyn.dynare()")
                handler(st)
        except ModelError as exc:
            raise ResultsError(f"<{kind}>: {exc}") from None
        except _SolverOptionError as exc:              # an error() of Dynare's solver (options, AIM): Dynare's message stops the run
            raise ResultsError(f"{kind}: {exc}", matlab_message=getattr(exc, "matlab_message", str(exc))) from None
        except NotImplementedError as exc:             # a feature pydyn's core does not implement: a clean refusal
            raise ResultsError(f"<{kind}>: {exc}") from None
        except (_dates.DateError, _BlockError) as exc:
            raise ResultsError(f"<{kind}>: {exc}") from None
        except RuntimeError as exc:
            from .analytic_derivation import AnalyticDerivationError
            if not isinstance(exc, AnalyticDerivationError):
                raise
            raise ResultsError(f"{kind}: {exc}") from None
        finally:
            m._reduction_default = None
        if kind == "estimation":                       # dynare_estimation_1.m sets the flag from M_.Sigma_e
            m._sigma_e_flag = not np.any(m.Sigma_e - np.diag(np.diag(m.Sigma_e)))
        self.push()

    def _ignored_statement_options(self, st):
        """What the statements that only print leave in options_."""
        kind = st["statementName"]
        if kind == "resid":
            if st.get("options"):
                self.write_options(st["options"])
            self.print_resid()
        elif kind == "model_info":
            self.print_model_info()
        elif kind == "model_diagnostics" and not self.quiet:        # it only prints: nothing to do when quiet
            from . import diagnostics
            diagnostics.run(self)
        elif kind == "dsample":                         # dsample.m
            self.set_options("smpl", col([float(st["value1"]), float(st["value2"])]))

    def declare(self, st):
        m = self.model
        kind = st["statementName"]
        if kind == "shocks" and "heterogeneity" in st:
            from .heterogeneity.host import shocks_block
            return shocks_block(self, st)
        n0 = len(m.unhandled_statements)
        if kind == "endval" and "learnt_in" not in st:
            old = self.oo_.get("initial_steady_state")
            if old is None or (isinstance(old, np.ndarray) and old.size == 0):       # several endval blocks: the first one's stay
                self.set_oo("initial_steady_state", self.oo_["steady_state"])
                if m.n_exo:
                    self.set_oo("initial_exo_steady_state", self.oo_["exo_steady_state"])
        if kind in ("initval_file", "histval_file") and "series" in (st.get("options") or {}):
            self._bind_series_option(st, kind)
        m._exec_statement(st)
        if len(m.unhandled_statements) > n0:
            raise ResultsError(f"the Dynare statement <{kind}> is not supported by pydyn.dynare() "
                               f"({m.unhandled_statements[-1]})")
        if kind == "estimation_data":                   # EstimationDataStatement::writeOutput: the fields of options_.dataset
            self.write_options({f"dataset.{k}": v for k, v in (st.get("options") or {}).items()})
        elif kind in ("initval_file", "histval_file"):
            # InitvalFileStatement / HistvalFileStatement::writeOutput: the options go to options_initvalf / options_histvalf, not to
            # options_ (a later estimation must not see this datafile or first_obs)
            self.set_options(kind, np.bool_(True))
            if kind == "initval_file":
                self._set_initval_periods(st)
            else:
                self._histval_file_to_M(st)
        elif kind not in _NO_OPTIONS_KINDS:
            self.write_options(st.get("options"))
        if kind in ("irf_calibration", "moment_calibration"):
            self._declare_calibration(st)
        if kind == "shock_groups":                     # ShockGroupsStatement::writeOutput
            for i, g in enumerate(st.get("groups") or [], 1):
                at = f"shock_groups.{st.get('name') or 'default'}.group{i}"
                self.set_M(at + ".label", str(g["group_name"]))
                self.set_M(at + ".shocks", cellstr(g["shocks"], column=False))
        if kind == "set_time":
            d = _dates.Date.parse(st["period"])
            self.set_options("initial_period", _ml.DatesV(d.freq, [d.time]))
        if kind in ("initval", "endval", "load_params_and_steady_state", "homotopy") or \
                (kind == "steady" and st.get("options", {}).get("homotopy_mode")):
            self.push_steady()
        if kind == "initval_file":
            self._set_initval_series(st)
        if kind == "homotopy":                         # HomotopySetupStatement::writeOutput
            rows = [[*((4.0, m._ip[d["name"]]) if d["name"] in m._ip else (1.0, m._ix[d["name"]]) if d["name"] in m._ix
                       else (2.0, m._ixd[d["name"]])), d["initial_value"], d["final_value"]] for d in m._homotopy]
            hv = np.array(rows, float).reshape(-1, 4)
            hv[:, 1] += 1.0
            self.leave_options("homotopy_values", mat(hv))
            self.leave_options("homotopy_from_initval_to_endval", np.bool_(m._homotopy_endval))
        if kind == "histval" and "learnt_in" not in st:
            self._histval_to_M(st)
        if kind == "shocks" and not st.get("surprise") and "learnt_in" not in st:         # ShocksStatement::writeOutput
            if st.get("covariance") or st.get("correlation"):
                m._sigma_e_flag = False
            elif st.get("overwrite"):
                m._sigma_e_flag = True
        if kind == "param_init":
            nm = st["name"]                                # the driver also defines the variable
            self.vars[nm] = _F(m.params[m._ip[nm]] if nm in m._ip else m.workspace[nm])
        if kind == "occbin_constraints":                # OccbinConstraintsStatement::writeOutput: oo_.dr=set_state_space(oo_.dr,M_);
            self.set_state_space_dr()
            self._occbin_constraints_state(st)
        if kind == "shocks" and st.get("surprise"):
            self._surprise_shocks_state(m.options["shock_paths"][-1])
        elif kind in ("shocks", "mshocks") or (kind == "endval" and "learnt_in" in st):
            self._det_shocks_state(st)
        if kind == "estimated_params":                  # estim_params_ is a struct again after an ``estim_params_ = [];``
            self.reset_estim_params()
        if kind == "estimated_params_init" and (st.get("options") or {}).get("use_calibration") or st.get("use_calibration_initialization"):
            self.set_options("use_calibration_initialization", _F(1.0))
        if kind == "varobs":
            names = list(st.get("varobs", m.varobs))
            self.set_options("varobs", cellstr(names))
            self.set_options("varobs_id", row([m._ie[v] + 1 for v in names]))


    def _bind_series_option(self, st, kind):
        """histvalf_initvalf.m: ``series = evalin('base', options.series)``. The dseries of the .mod file's workspace goes into
        the statement (``_series``: a dict of columns), and options given as dates become observation numbers of that dseries."""
        from . import dseries as _ds
        opts = dict(st["options"])
        ds = self.vars.get(opts["series"]) if hasattr(self.vars, "get") else None
        if not isinstance(ds, _ds.DSeries):
            raise ResultsError(f"{kind}: the series option names '{opts['series']}', which is not a dseries of the workspace")
        for key in ("datafile", "filename"):
            if key in opts:
                raise ResultsError(f"{kind.upper().replace('_FILE', '')}_FILE: you can't use option {key.upper()} and option "
                                   "SERIES at the same time")
        for key in ("first_obs", "last_obs", "first_simulation_period", "last_simulation_period"):
            v = opts.get(key)
            if isinstance(v, str):
                mt = re.fullmatch(r"\s*dates\(\s*'([^']*)'\s*\)\s*", v)
                if mt is None:
                    raise ResultsError(f"{kind}: option {key} = {v!r} is not a number or a date")
                d = _dates.Date.parse(mt.group(1))
                if d.freq != ds.init.freq:
                    raise ResultsError(f"{kind}: {key} is a date of another frequency than the series")
                opts[key] = int(d - ds.init) + 1
        st["options"] = opts
        st["_series"] = {n: np.array(ds.data[:, k], float) for k, n in enumerate(ds.names)}
        st["_series_init"] = ds.init

    def _set_initval_periods(self, st):
        """``options_.periods``: the second output of histvalf_initvalf.m, the periods between the initial and terminal ones."""
        import importlib
        pf = importlib.import_module(__package__ + ".perfect_foresight")
        try:
            p = pf.histvalf_initvalf(self.model, "INITVAL", st.get("options", {}), st.get("_series"))[1]
        except (ValueError, NotImplementedError, OSError):
            return                                      # the simulation that needs the file reports the error
        if p is not None:
            self.set_options("periods", _F(float(p)))

    def _set_initval_series(self, st):
        """``oo_.initval_series``: the series of initval_file restricted to the observations used, with the auxiliary variables."""
        from . import dseries as _ds
        import importlib
        pf = importlib.import_module(__package__ + ".perfect_foresight")       # the package attribute is the function
        series, init = st.get("_series"), st.get("_series_init")
        try:
            sub, _p, first = pf._histvalf_initvalf(self.model, "INITVAL", st.get("options", {}), series)
        except (ValueError, NotImplementedError, OSError) as exc:
            if series is None:
                return                                  # the simulation that needs the file reports the error
            raise ResultsError(f"initval_file: {exc}") from None
        if init is None:                                # a data file: its first date as dseries reads it (1Y without dates)
            init = self._datafile_init(st["options"].get("datafile") or st["options"].get("filename"))
        names = list(sub)
        self.set_oo("initval_series", _ds.DSeries(np.column_stack([sub[n] for n in names]), names, init + (first - 1)))

    def _datafile_initval_series(self, st):
        """The driver line of ``simul(datafile=)`` / ``perfect_foresight_setup(datafile=)``:
        ``oo_.initval_series = histvalf_initvalf('INITVALF', M_, struct('datafile', ...))``."""
        f = (st.get("options") or {}).get("datafile")
        if f:
            self._set_initval_series({"options": {"datafile": f}})

    def _datafile_init(self, name):
        base, name = self.model.json_dir.parents[2], str(name).strip("'\"")
        if not (base / name).suffix:
            name = next((name + e for e in (".m", ".mat", ".csv") if (base / (name + e)).is_file()), name)
        if name.endswith((".csv", ".mat")):
            try:
                return self.dseries_read(name).init
            except (Unsupported, _ml.MatlabError):      # a MAT-file of plain vectors
                pass
        return _dates.Date(1, 1)


def _set_epilogue_names(M, model, mod_file):
    """``M_.epilogue_names`` and ``M_.epilogue_var_list_`` (Epilogue::writeOutput): the variables of the epilogue block and the
    endogenous variables they use, in the order of declaration."""
    from .epilogue import Epilogue
    try:
        epi = Epilogue(model, mod_file=mod_file)
    except Exception:                        # no .mod file next to the JSON, or a block that cannot be read (reported when used)
        return
    used = set().union(*epi._uses) if epi.names else set()
    for field, names in (("epilogue_names", epi.names), ("epilogue_var_list_", [v for v in model.endo_names if v in used])):
        M[field] = Cell(list(names), (len(names), 1) if names else (0, 0))


def _ds_empty():
    from . import dseries as _ds
    return _ds.make([])


_MISSING = object()
_PARTITION_FIELDS = ("exo_partitions", "endo_partitions", "param_partitions", "observed_exo_names")
#: statements before which Dynare 7.2's driver sets ``var_list_`` (ComputingTasks.cc: symbol_list.writeOutput("var_list_"))
#: the functions of the optional package pydyn.semistructural (loaded when one is called)
_SEMISTRUCTURAL = ("dyn_ols", "sur", "pooled_ols", "pooled_fgls", "olsgibbs", "surgibbs", "cherrypick", "aggregate",
                   "equation.evaluate", "plot_contributions", "create_sur_report")


_VAR_LIST_STATEMENTS = {"stoch_simul", "forecast", "ramsey_policy", "discretionary_policy", "occbin_graph", "estimation", "rplot", "osr",
                        "dynasave", "dynatype", "ms_sbvar_irf", "shock_decomposition", "realtime_shock_decomposition",
                        "plot_shock_decomposition", "initial_condition_decomposition", "squeeze_shock_decomposition",
                        "plot_conditional_forecast", "calib_smoother", "heterogeneity_simulate"}
_NOOP_NAMES = (set(_ml.PLOT_FUNCS) | {"fclose", "dyn_figure", "search"}) - set(_ml.BUILTINS)    # graphics built-ins: pydyn/mlgfx.py


_PARTS = {}             # dotted name -> (its parent's name, its last part)


def _tree(flat):
    """Nested struct from ``{dotted name: value}``."""
    out = Struct()
    nodes = {"": out}
    for k, v in flat.items():
        at = _PARTS.get(k)
        if at is None:
            up, _, last = k.rpartition(".")
            at = _PARTS[k] = (up, last)
        d = nodes.get(at[0])
        if d is None:
            d = out
            name = ""
            for p in at[0].split("."):
                name = f"{name}.{p}" if name else p
                if not isinstance(d.get(p), Struct):
                    d[p] = Struct()
                d = nodes[name] = d[p]
        d[at[1]] = v
    return out


class _LiveMatlab:
    """What ``Model`` expects of its MATLAB session (``model._matlab``): the oo_ values an initval block reads, and
    the evaluation of expressions that need the interpreter."""

    def __init__(self, res):
        self.res = res
        self.oo_written = set()

    def oo_value(self, name):
        m = self.res.model
        return _F(m._oo.get(name, 0.0))

    def endo_steady(self, name):
        """oo_.steady_state(i) of the endogenous variable ``name`` (the preprocessor's rewriting in conditional_forecast_paths)."""
        res = self.res
        ss = res.oo_.get("steady_state")
        i = list(res.model.endo_names).index(name)
        if ss is None or np.size(ss) <= i:
            raise MatlabError("index out of bound; oo_.steady_state is empty")
        return float(np.asarray(farr(ss), float).ravel()[i])

    def eval_value(self, text, local=None, vector=False):
        res = self.res
        m = res.model
        text = str(text)
        try:
            cached = _ml._EVAL_CACHE.get(text)
            body, funcs = cached if cached is not None else _ml.parse(text)
            if funcs or len(body) != 1 or type(body[0]) is not _ml.ExprStmt:
                raise _ml.ParseError("not an expression")
            if cached is None and len(_ml._EVAL_CACHE) < 5000:
                _ml._EVAL_CACHE[text] = (body, funcs)
            sc = _ml.Scope(dict(res.vars), funcs=res.I.base.funcs)
            sc.global_names = set(_HOST_GLOBALS)
            for name in {n.name for n in _ml.walk(body[0].e) if type(n) is _ml.Id}:
                if name in m._ip:
                    sc.vars[name] = _F(m.params[m._ip[name]])
            for k, v in (local or {}).items():
                sc.vars[k] = _F(v)
            with np.errstate(**_ml._ERRSTATE):
                res.I.scope_stack.append(sc)
                try:
                    v = res.I.ev(body[0].e, sc)
                    if vector:
                        a = np.asarray(farr(v), float)
                        if a.ndim == 2 and min(a.shape) > 1:
                            raise MatlabError("value must be a scalar or a vector")
                        return a.ravel(order="F")
                    return float(_ml.scalar(v, "value"))
                finally:
                    res.I.scope_stack.pop()
        except (_ml.ParseError, Unsupported) as exc:
            raise ModelError(f"cannot evaluate {text[:80]!r}: {exc}") from None
        except MatlabError as exc:
            raise ModelError(f"MATLAB error while evaluating {text[:80]!r}: {exc}") from None


# ======================================================================================= functions of the interpreter
def _names(arg):
    """A variable list given as a cell array of names, a name, or several names."""
    if isinstance(arg, Cell):
        return [str(x) for x in arg.items]
    if isinstance(arg, str):
        return arg.split()
    if isinstance(arg, np.ndarray) and arg.size == 0:
        return []
    raise Unsupported("a variable list must be a cell array of names")


class _FunctionsMixin:
    def _build_functions(self):
        return {
            "load": self.fn_load,
            "steady": self.fn_steady, "steady_": self.fn_steady,
            "check": self.fn_check,
            "stoch_simul": self.fn_stoch_simul,
            "set_dynare_seed": self.fn_seed,
            "perfect_foresight_setup": self.fn_command("perfect_foresight_setup"),
            "perfect_foresight_solver": self.fn_command("perfect_foresight_solver"),
            "perfect_foresight_with_expectation_errors_setup": self.fn_command("perfect_foresight_with_expectation_errors_setup"),
            "perfect_foresight_with_expectation_errors_solver": self.fn_command("perfect_foresight_with_expectation_errors_solver"),
            "occbin_solver": self.fn_command("occbin_solver"),
            "isfield": self.fn_isfield,
            "csminwel1": self.fn_csminwel1, "__pydyn_objective__": self.fn___pydyn_objective__,
            "occbin_unpack_simulations": self.fn_unpack_simulations,
            "occbin_forecast": self.fn_occbin_forecast,
            "occbin.solver": self.fn_occbin_solver, "occbin.setup": self.fn_occbin_setup, "occbin.irf": self.fn_occbin_irf,
            "occbin.shock_decomposition": self.fn_occbin_shock_decomposition,
            "occbin.squeeze_shock_decomposition": self.fn_occbin_squeeze_shock_decomposition,
            "occbin.plot_regimes": self.fn_occbin_plot_regimes, "occbin.plot_irfs": self.fn_occbin_plot_irfs,
            "resol": self.fn_resol, "PCL_resol": self.fn_pcl_resol, "set_state_space": self.fn_set_state_space,
            # dynare() reproduces Dynare run under Octave (Octave's random streams, the reference outputs of the tests):
            # the Octave branch of `if isoctave` is the one whose tolerances Dynare's own tests were tuned to there
            "isoctave": lambda args, nargout: [np.bool_(True)],
            "user_has_octave_package": self.fn_user_has_octave_package,
            "make_ex_": self.fn_make_paths("ex"),
            "make_y_": self.fn_make_paths("y"),
            "evaluate_steady_state": self.fn_evaluate_steady_state,
            "set_all_parameters": self.fn_set_all_parameters,
            "prior_posterior_statistics": self.fn_prior_posterior_statistics,
            "save": self.fn_save,
            "fataltest": self.fn_fataltest,
            "dynare_resolve": self.fn_dynare_resolve,
            "compute_Pinf_Pstar": self.fn_compute_Pinf_Pstar,
            "mult_elimination": self.fn_mult_elimination,
            "perfect_foresight_problem": self.fn_perfect_foresight_problem,
            "evaluate_planner_objective": self.fn_evaluate_planner_objective,
            "k_order_welfare": self.fn_k_order_welfare,
            **self._functions_backward(),
            **self._functions_var(),
            **self._functions_bgp(),
            **self._functions_nx(),
            **self._functions_skew(),
            **self._functions_ident(),
            **self._functions_gsa(),
            **self._functions_bvar(),
            **self._functions_ms(),
            **self._functions_het(),
            **self._functions_mi(),
            **self._functions_ppf(),
            **self._functions_occis(),
            **self._functions_pruned(),
            **self._functions_mom(),
            **{n: self.fn_semistructural(n) for n in _SEMISTRUCTURAL},
        }

    def fn_semistructural(self, name):
        """The semi-structural tools (an optional part, loaded at their first call)."""
        def run(args, nargout):
            from .semistructural import host
            return host.call(self, name, args, nargout)
        return run

    def fn_command(self, kind):
        def run(args, nargout):
            if args and isinstance(args[0], Struct):
                # oo_ = perfect_foresight_solver(M_, options_, oo_): the structs are values; the globals are untouched
                if len(args) < 3 or not all(isinstance(a, Struct) for a in args[:3]):
                    raise Unsupported(f"{kind}(M_, options_, oo_) needs the three structs")
                saved = {k: self.I.globals[k] for k in _HOST_GLOBALS}
                for k, v in zip(("M_", "options_", "oo_"), args[:3]):
                    self.set_global(k, v)
                series = nargout > 1 and kind in ("perfect_foresight_solver", "perfect_foresight_with_expectation_errors_solver")
                ts, name = None, "Simulated_time_series"              # what the statement calls the second output
                old = self.vars.get(name)
                try:
                    self.run_command({"statementName": kind, "options": {}, "function_call": not series})
                    out = self.oo_
                    if series:
                        ts = self.vars.get(name)
                finally:
                    for k, v in saved.items():
                        self.I.globals[k] = v
                    if series:
                        self.vars.pop(name, None)
                        if old is not None:
                            self.vars[name] = old
                if nargout > 1:
                    if ts is None:
                        raise MatlabError(f"{kind}: function called with too many outputs")
                    return [out, ts]
                return [out]
            self.run_command({"statementName": kind, "options": {}})
            return []
        return run

    def fn_make_paths(self, which):
        name = f"make_{which}_"

        def run(args, nargout):
            if len(args) != 3 or not all(isinstance(a, Struct) for a in args):
                raise Unsupported(f"{name}(M_, options_, oo_) needs the three structs")
            saved = {k: self.I.globals[k] for k in _HOST_GLOBALS}
            for k, v in zip(("M_", "options_", "oo_"), args):
                self.set_global(k, v)
            try:
                self.pull()
                self.make_paths(which)
                out = self.oo_
            finally:
                for k, v in saved.items():
                    self.I.globals[k] = v
            return [out]
        return run

    def fn_fataltest(self, args, nargout):
        """tests/utils/fataltest.m (Dynare's test helper): ``fataltest(a, b, n)`` errors when max(max(abs(a-b))) > 1e-5."""
        if nargout or len(args) != 3:
            raise MatlabError("Invalid call to fataltest")
        a, b = farr(args[0]), farr(args[1])
        if a.shape != b.shape and a.size != 1 and b.size != 1:
            raise MatlabError("operator -: nonconformant arguments")
        d = np.abs(a - b)
        # max(max(.)) of an empty difference is [] and [] > 1e-5 is false; NaN never exceeds
        if d.size and np.nanmax(np.where(np.isnan(d), -np.inf, d)) > 1e-5:
            raise MatlabError("Test error in test " + str(int(round(float(farr(args[2]).ravel()[0])))))
        return []

    def fn_evaluate_planner_objective(self, args, nargout):
        """``planner_objective_value = evaluate_planner_objective(M_, options_, oo_)``: the value of the statement of that name,
        returned instead of stored in oo_."""
        if len(args) != 3 or not all(isinstance(a, Struct) for a in args):
            raise Unsupported("evaluate_planner_objective(M_, options_, oo_) needs the three structs")
        with self._with_structs(M_=args[0], options_=args[1], oo_=args[2]):
            try:
                self.run_command({"statementName": "evaluate_planner_objective", "options": {}})
            except ResultsError as exc:
                raise MatlabError(exc.matlab_message or str(exc)) from None
            return [self.oo_["planner_objective_value"]]

    def fn_k_order_welfare(self, args, nargout):
        """``W = k_order_welfare(dr, M_, options_)``: Dynare's MEX file (mex/sources/k_order_welfare, compiled into the k-order
        library): the k-order rule at ``options_.order`` from ``dr.ys``, ``dr.order_var``, ``M_.params`` and ``M_.Sigma_e``,
        then the folded derivatives ``W_0 ... W_k`` of the conditional welfare. Only for the live model (the derivatives of
        its dynamic model and planner objective)."""
        from . import korder
        if nargout > 1 or len(args) != 3:
            raise MatlabError("Must have exactly 3 input arguments and 1 output argument")
        dr, M, o = args
        if not all(isinstance(a, Struct) for a in args):
            raise MatlabError("k_order_welfare: dr, M_ and options_ must be structs")
        if M is not self.M_:
            raise Unsupported("k_order_welfare with an M_ other than the live one", "function")
        rp = o.get("ramsey_policy")
        if rp is None or np.size(rp) != 1 or np.asarray(rp).dtype != bool:
            raise MatlabError("options_.ramsey_policy should be a logical scalar")
        if not bool(np.asarray(rp).ravel()[0]):
            raise MatlabError("The considered model must be a Ramsey-typed model !")
        order = int(round(float(np.asarray(farr(o["order"])).ravel()[0])))
        m = self.model
        ov = np.asarray(farr(dr["order_var"]), float).ravel().astype(int) - 1
        if not np.array_equal(ov, np.asarray(dr_ordering(m.lead_lag_incidence)[0], int)):
            raise Unsupported("k_order_welfare with a dr.order_var other than the model's", "function")
        try:
            W = korder.k_order_welfare(m, order=order, ys=np.asarray(farr(dr["ys"]), float).ravel(),
                                       params=np.asarray(farr(M["params"]), float).ravel(),
                                       pruning=bool(np.asarray(farr(o.get("pruning", 0))).ravel()[0]),
                                       qz_criterium=(float(np.asarray(farr(o["qz_criterium"])).ravel()[0])
                                                     if np.size(farr(o.get("qz_criterium", np.zeros((0, 0))))) else None),
                                       Sigma_e=np.asarray(farr(M["Sigma_e"]), float))
        except korder.KOrderError as exc:
            raise MatlabError(f"k_order_welfare: {exc}") from None
        return [Struct({k: mat(v) for k, v in W.items()})]

    def fn_evaluate_steady_state(self, args, nargout):
        """[ys, params, info] = evaluate_steady_state(ys_init, exo_ss, M_, options_, steadystate_check_flag): a failure is returned
        as Dynare's info code, with the point the solver or the file stopped at."""
        from .dynare_errors import info_vector
        from .steady import SteadyStateError
        if len(args) not in (4, 5) or not isinstance(args[2], Struct) or not isinstance(args[3], Struct):
            raise Unsupported("evaluate_steady_state(ys_init, exo_ss, M_, options_[, check_flag]) needs four or five arguments")
        y0 = farr(args[0])
        with self._with_structs(M_=args[2], options_=args[3]):
            info, p0 = (0.0,), self.model.params.copy()
            try:
                ys, p = self._evaluate_ss(y0, farr(args[1]), truth(args[4]) if len(args) == 5 else False)
            except SteadyStateError as exc:
                info = info_vector(exc)
                if info is None:
                    raise MatlabError(str(exc)) from None
                ys, p = getattr(exc, "ys", y0), getattr(exc, "params", p0)
        return [col(ys), col(p), row(info)][:max(nargout, 1)]

    @contextlib.contextmanager
    def _with_structs(self, **structs):
        """The commands called as functions on their own arguments, ``f(M_, options_, oo_)``: inside, the structs given are the live
        ones and the model follows them; afterwards the workspace's structs and everything the model took from them are back."""
        m, G = self.model, self.I.globals
        if all(v is G[k] for k, v in structs.items()):
            globals_ = {k: G[k] for k in _HOST_GLOBALS}
            self.pull()
            state = None
        else:
            globals_ = {k: G[k] for k in _HOST_GLOBALS}
            self.pull()
            state = {k: copy.copy(getattr(self, k)) for k in _STRUCT_STATE}
            mstate = {k: copy.copy(m.__dict__[k]) for k in ("_oo", "initval", "endval", "_oo_events") if k in m.__dict__}
            for k, v in structs.items():
                self.set_global(k, v)
            self.pull()
        try:
            yield
        finally:
            for k, v in globals_.items():
                G[k] = v
            if state is not None:
                for k, v in state.items():
                    setattr(self, k, v)
                for k, v in mstate.items():
                    cur = m.__dict__[k]                     # in place: others hold these containers
                    cur.clear()
                    cur.extend(v) if isinstance(cur, list) else cur.update(v)
            self.pull()

    def run_command(self, st):
        """Run a command called from MATLAB code like the statement ``st`` (options come from options_)."""
        self.last_k = self.last_k
        self.pull()
        handler = getattr(self, "st_" + st["statementName"], None)
        if handler is None:
            raise ResultsError(f"{st['statementName']} is not supported by pydyn.dynare()")
        try:
            handler(st)
        except ModelError as exc:
            raise ResultsError(f"{st['statementName']}: {exc}") from None
        self.push()

    def fn_steady(self, args, nargout):
        self.run_command({"statementName": "steady", "options": {}})
        return []

    def fn_check(self, args, nargout):
        """[eigenvalues_, result, info] = check(M_, options_, oo_): nothing is stored (the driver's ``oo_.dr.eigval = check(...)`` is
        the statement's, :meth:`st_check`)."""
        if len(args) < 3 or not all(isinstance(a, Struct) for a in args[:3]):       # the three arguments have no default in check.m
            if args and not isinstance(args[0], Struct):
                raise Unsupported("check(...) called with arguments that are not M_, options_, oo_")
            raise MatlabError(f"'{('M_', 'options_', 'oo_')[min(len(args), 2)]}' undefined")
        with self._with_structs(M_=args[0], options_=args[1], oo_=args[2]):
            try:
                eig, ok, info = self.compute_check()
            except ResultsError as exc:
                raise MatlabError(exc.matlab_message or str(exc)) from None
        return [col(eig, True), np.bool_(ok), row(info)][:max(nargout, 1)]

    def fn_stoch_simul(self, args, nargout):
        """[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list_)"""
        if len(args) < 3:                                 # M_ and the rest are arguments of the function: a shorter call fails
            raise MatlabError("'options_' undefined" if len(args) < 2 else "'oo_' undefined")
        if not all(isinstance(a, Struct) for a in args[:3]):
            raise Unsupported("stoch_simul(M_, options_, oo_, var_list) needs the three structs")
        if len(args) < 4:
            raise MatlabError("'var_list' undefined")
        var_list = _names(args[3])
        with self._with_structs(M_=args[0], options_=args[1], oo_=args[2]):
            self._info = (0.0,)
            try:
                self.run_command({"statementName": "stoch_simul", "options": {}, "symbol_list": var_list})
            except ResultsError as exc:
                if exc.matlab_message is None:
                    raise
                raise MatlabError(exc.matlab_message) from None       # an error of Dynare's own: try/catch sees it
            out = [row(self._info), self.oo_, self.options_, self.M_]
        return out[:max(nargout, 1)]

    def fn_seed(self, args, nargout):
        """set_dynare_seed: Dynare 7.2 under Octave (matlab.dynare_seed); the stream is the interpreter's."""
        if nargout > 0:
            raise MatlabError("set_dynare_seed: function called with too many outputs")
        seed = _ml.dynare_seed(self.I, args)
        self.set_options("DynareRandomStreams.seed", _F(float(seed)))
        return []

    # ---------------------------------------------------------------- save (sandboxed)
    #: the record of the files pydyn.dynare() wrote, in the preprocessor's folder <mod folder>/<name>/
    _WRITTEN = "pydyn_written_files.json"

    def fn_save(self, args, nargout):
        """``save file.mat a b`` / ``save('file', 'a', 'b')``: a MAT-file (MATLAB's format) in the .mod file's own
        folder.  Sandbox: a plain file name (no path), extension .mat, options ``-append`` and ``-struct``; a file that exists is overwritten
        only if pydyn.dynare() wrote it (recorded with its SHA-256 in <mod folder>/<name>/pydyn_written_files.json)
        and nobody changed it since.  Numeric, logical and char arrays, cell arrays and scalar structs of them."""
        import hashlib
        from .matio import savemat
        if nargout > 0:
            raise MatlabError("save: function called with too many outputs")
        if not args or not all(isinstance(a, str) for a in args):
            raise Unsupported("save with computed (non-char) arguments", "file")
        append = "-append" in args
        as_fields = "-struct" in args                     # save('file', '-struct', 's'[, 'a', 'b']): the fields of s as variables
        plain = ("-append", "-struct", "-v7", "-v6", "-7", "-6", "-mat", "-mat7-binary", "-mat-binary")     # (one file format is written)
        if any(a.startswith("-") and a not in plain for a in args):
            raise Unsupported(f"save with options {[a for a in args if a.startswith('-') and a not in plain]}", "file")
        args = [a for a in args if a not in plain]
        if not args:
            raise Unsupported("save: no file name", "file")
        fname, names = args[0], list(args[1:])
        parts = fname.split("/")
        if not all(re.fullmatch(r"[A-Za-z0-9_][\w.-]*", q) for q in parts) or ".." in fname:
            raise Unsupported(f"save: {fname!r} is not a plain file name or a relative path below the .mod file's folder", "file")
        if "." not in parts[-1]:
            fname += ".mat"
        if not fname.endswith(".mat"):
            raise Unsupported(f"save: {fname!r} is not a MAT-file (only .mat files are written)", "file")
        if any(("*" in n or "?" in n) for n in names):
            raise Unsupported("save with wildcards", "file")
        sc = self.I.scope_stack[-1]
        if not names:
            names = [n for n in sc.vars if n not in _HOST_GLOBALS]
        data = {}
        omitted = []
        if as_fields:
            if len(args) < 2:
                raise MatlabError("save: missing struct name")
            whole = sc.vars.get(names[0]) if names[0] not in _HOST_GLOBALS else getattr(self, names[0])
            if not isinstance(whole, Struct):
                raise MatlabError(f"save: '{names[0]}' is not a scalar structure")
            fields = names[1:] or list(whole)
            for n in fields:
                if n not in whole:
                    raise MatlabError(f"save: no such field '{names[0]}.{n}'")
                data[n] = _to_mat_file(whole[n], n)
            names = []
        for n in names:
            if n in _HOST_GLOBALS:
                d = self._mat_host_struct(n, getattr(self, n), omitted)
                if d is None:
                    raise Unsupported(f"save of {n}: it holds values pydyn cannot write", "file")
                data[n] = d
                continue
            v = sc.vars.get(n)
            if v is None:
                raise MatlabError(f"save: no such variable '{n}'")
            data[n] = _to_mat_file(v, n)
        base = self.model.json_dir.parents[2]
        path = base / fname
        if not path.parent.is_dir():
            raise MatlabError(f"save: unable to open output file '{fname}'")
        rec_path = self.model.json_dir.parents[1] / self._WRITTEN
        try:
            rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            rec = {}
        if path.exists():
            ok = False
            if path.is_file() and not path.is_symlink():
                dig = hashlib.sha256(path.read_bytes()).hexdigest()
                ok = rec.get(fname) == dig
                if not ok:
                    # a file written by a sibling model run in the same folder (same record rule as delete)
                    for sib in sorted(base.glob(f"*/{self._WRITTEN}")):
                        try:
                            if json.loads(sib.read_text()).get(fname) == dig:
                                ok = True
                                break
                        except (OSError, json.JSONDecodeError):
                            continue
            if not ok:
                if not path.is_file() or path.is_symlink() or path.suffix.lower() != ".mat":
                    raise Unsupported(f"save: {fname} exists and was not written by pydyn.dynare(); it is not overwritten", "file")
                kept = self._keep_original(path)     # Octave replaces the file; so does pydyn, after a copy of it
                warnings.warn(f"save: {fname} was not written by pydyn.dynare() and is replaced, as in Dynare; the original is kept as "
                              f"{kept.name}", UserWarning, stacklevel=2)
        if omitted:
            data["pydyn_omitted"] = np.array(omitted, dtype=object).reshape(-1, 1)
        if append and path.exists():                 # save -append: the variables of the file stay, the named ones are replaced
            from scipy.io import loadmat
            old = loadmat(str(path), squeeze_me=False, chars_as_strings=True, struct_as_record=True)
            data = {**{k: v for k, v in old.items() if not k.startswith("__") and k not in data}, **data}
        savemat(str(path), data, do_compression=False, oned_as="column", long_field_names=True)
        rec[fname] = hashlib.sha256(path.read_bytes()).hexdigest()
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(json.dumps(rec, indent=0))
        return []

    @staticmethod
    def _keep_original(path):
        """A copy of ``path`` next to it: ``<name>.orig``, or ``<name>.orig2`` ... where that name holds something else."""
        data = path.read_bytes()
        k = 1
        while True:
            to = path.with_name(f"{path.name}.orig{'' if k == 1 else k}")
            if not to.exists() and not to.is_symlink():
                to.write_bytes(data)
                return to
            if to.is_file() and to.read_bytes() == data:
                return to
            k += 1

    #: the Octave packages of the reference runs (Octave 8.4 where the references of the acceptance tests were produced:
    #: ``pkg list``).  ``dynare()`` reproduces Dynare run under Octave (isoctave is true), so Dynare's
    #: ``user_has_octave_package(name[, min_version])`` answers for that installation.
    REFERENCE_OCTAVE_PACKAGES = {"control": "4.0.1", "io": "2.6.4", "optim": "1.6.2", "statistics": "1.6.3",
                                 "struct": "1.0.18"}

    def fn_user_has_octave_package(self, args, nargout):
        """user_has_octave_package.m: ``pkg describe`` of the package and ``compare_versions(version, min_version, '<')``."""
        if not 1 <= len(args) <= 2 or not all(isinstance(a, str) for a in args):
            raise Unsupported("user_has_octave_package: the package name and the minimal version must be char arrays")
        have = self.REFERENCE_OCTAVE_PACKAGES.get(args[0])
        if have is None:
            return [np.bool_(False)]
        if len(args) == 2:
            def parts(v):
                return [int(x) for x in re.findall(r"\d+", v)]
            a, b = parts(have), parts(args[1])
            n = max(len(a), len(b))
            if a + [0] * (n - len(a)) < b + [0] * (n - len(b)):
                return [np.bool_(False)]
        return [np.bool_(True)]

    def fn_isfield(self, args, nargout):
        if len(args) == 2 and isinstance(args[0], Struct) and isinstance(args[1], str) and args[1] not in args[0]:
            tag = getattr(args[0], "_dyn", None)
            why = self.refused.get((tag, args[1])) if tag else None
            if why is not None:
                raise Unsupported(f"{tag}.{args[1]}: Dynare fills this field and pydyn does not ({why})", "results")
        return _ml.BUILTINS["isfield"](self.I, args, nargout)

    def fn_load(self, args, nargout, sc=None):
        """``s = load('file.mat')`` / ``load file.mat``: MAT-files next to the .mod file."""
        from scipy.io import loadmat
        names = [a for a in args if isinstance(a, str)]
        if not names or len(names) != len(args):
            raise Unsupported("load with computed arguments", "file")
        as_mat = "-mat" in names
        names = [n for n in names if n != "-mat"]
        if not names:
            raise Unsupported("load: no file name", "file")
        fname = names[0]
        if any(n.startswith("-") for n in names) or (".." in fname and not fname.startswith("../")) or fname.startswith("/"):
            raise Unsupported("load with options or a path", "file")
        base = self.model.json_dir.parents[2]
        if fname.startswith("../"):
            # a file of a neighbouring folder: only one pydyn.dynare() wrote there (read-only; same record as delete)
            cands = [self._sibling_written_path(f, "load") for f in (fname, fname + ".mat")]
            cands = [c for c in cands if c]
            path = next((p for b, p in cands if self._written_by_pydyn(b, p)[0]), None)
            if path is None:
                raise Unsupported(f"load: {fname} is not a file of the .mod file's folder or one that pydyn.dynare() wrote in a "
                                  "neighbouring folder (reads outside the .mod folder are refused)", "file")
        else:
            path = next((p for p in (base / fname, base / (fname + ".mat")) if p.is_file()), None)
        if path is None:
            raise MatlabError(f"load: unable to find file {fname}")
        table = None if as_mat or path.suffix.lower() == ".mat" else _text_matrix(path)
        if table is not None:                                # a text file of numbers: one matrix, named after the file
            if len(names) > 1 or not path.stem.isidentifier():
                raise Unsupported(f"load: {path.name} is a text file; its variable is named after the file, which must be a name",
                                  "file")
            if nargout > 0:
                return [ret(table)]
            if path.stem in _HOST_GLOBALS:
                raise Unsupported(f"'load {fname}' would replace {path.stem}", "file")
            (sc or self.I.scope_stack[-1]).vars[path.stem] = ret(table)
            return []
        try:
            data = loadmat(str(path), squeeze_me=False, chars_as_strings=True, struct_as_record=True)
        except NotImplementedError as exc:        # MATLAB v7.3 (HDF5): the numeric variables, read without h5py
            from .mat73 import read_mat73
            try:
                data = read_mat73(path)
            except Exception:  # noqa: BLE001
                raise Unsupported(f"load: {path.name} is not a MAT-file that can be read ({exc})", "file") from None
        except Exception as exc:  # noqa: BLE001
            raise Unsupported(f"load: {path.name} is not a MAT-file that can be read ({exc})", "file") from None
        wanted = [k for k in data if not k.startswith("__") and k != "pydyn_omitted" and (len(names) == 1 or k in names[1:])]
        omitted = [str(x).rstrip() for x in np.ravel(data["pydyn_omitted"])] if "pydyn_omitted" in data else []

        def value(k):
            v = mat_value(data[k])
            for path in omitted:                # what pydyn.dynare() could not write: unknown when the file is read back
                first, _, rest = path.partition(".")
                if first != k or not rest or not isinstance(v, Struct):
                    continue
                parts = rest.split(".")
                d = v
                for q in parts[:-1]:
                    d = d.get(q) if isinstance(d, Struct) else None
                if isinstance(d, Struct):
                    d[parts[-1]] = Tainted(f"{path} was not written by pydyn.dynare() to {path_name}: pydyn cannot represent it")
            return v

        path_name = path.name
        if nargout > 0:
            s = Struct()
            for k in wanted:
                s[k] = value(k)
            return s
        sc = sc or self.I.scope_stack[-1]
        for k in wanted:
            if k in _HOST_GLOBALS:
                raise Unsupported(f"'load {fname}' would replace {k}", "file")
            sc.vars[k] = value(k)
        return []



class Results(_Core, _FunctionsMixin, PrintingMixin, OccbinMixin, DetShocksMixin, EstimationMixin, BackwardMixin, ExtendedPathMixin, VarModelMixin, ConditionalForecastMixin, FiguresMixin,
              NextMixin, IdentificationMixin, MiMixin, PriorMixin, PriorPosteriorFunctionMixin, OccbinImportanceMixin, PrunedStateSpaceMixin, ShockPathsMixin,
              MethodOfMomentsMixin, LatexMixin, PosteriorTablesMixin, IdentificationPlotsMixin, GsaMixin, BvarMixin, MsSbvarMixin, HeterogeneityMixin,
              PartialInformationMixin, SkewMixin, TracePlotsMixin, BgpMixin):
    """The workspace of a .mod file run by :func:`dynare` (see the module docstring).

    Dynare's commands are methods acting on the live workspace: keyword arguments are written into
    ``options_`` first (``ws.stoch_simul(order=1, irf=20)`` is ``options_.order = 1; options_.irf = 20;
    stoch_simul``) and stay there, as in Dynare."""

    def __repr__(self):
        m = self.model
        fields = [str(k) for k in self.oo_.keys()]
        shown = ", ".join(fields[:12]) + (", ..." if len(fields) > 12 else "")
        return (f"<pydyn results of {self.name}.mod: {len(m.orig_endo_names)} endogenous variables, {m.n_exo} shocks, "
                f"{len(m.param_names)} parameters\n oo_: {shown}\n M_, options_, oo_ as in Dynare>")

    def _command(self, kind, opts, **extra):
        st = {"statementName": kind, "options": dict(opts), **extra}
        self.write_options(st["options"])
        self.run_command({**st, "options": {}})
        return self

    def set_param_value(self, name, value):
        """Dynare's ``set_param_value``: M_.params and the MATLAB variable of that name."""
        self._guard(lambda: self.host.set_param(name, _F(value)))
        self.vars[name] = _F(value)
        return self

    def get_param_by_name(self, name):
        return float(self.host.get_param(name))

    def steady(self, **opts):
        return self._guard_command("steady", opts)

    def check(self, **opts):
        return self._guard_command("check", opts)

    def stoch_simul(self, var_list=None, **opts):
        return self._guard_command("stoch_simul", opts, symbol_list=list(var_list or []))

    def perfect_foresight_setup(self, **opts):
        return self._guard_command("perfect_foresight_setup", opts)

    def perfect_foresight_solver(self, **opts):
        return self._guard_command("perfect_foresight_solver", opts)

    def occbin_solver(self, **opts):
        return self._guard_command("occbin_solver", opts)

    def _guard_command(self, kind, opts, **extra):
        from .options import HONOURED_MATLAB_OPTIONS, MATLAB_COSMETIC, check_names
        from .option_policy import SPECS
        known = set(self.options_.keys()) | {k for s in SPECS.values() for part in ("honoured", "harmless", "refused")
                                             for k in s[part]}
        known |= set(HONOURED_MATLAB_OPTIONS) | MATLAB_COSMETIC          # pydyn's own options and those of MATLAB lines
        check_names(opts, sorted(known), kind)
        return self._guard(lambda: self._command(kind, opts, **extra))


def dynare(mod_file, *options, shocks=None, seed=None, preprocessor=None, functions=None, steady_state_fn=None,
           run=True, nograph=True, nosave=False, steady_state_reuse=True, parallel_workers=None,
           heteroskedastic_steady_state_gain=False, replicate_dynare_bugs=False, order2_solver=None,
           octave_exact=None, quiet=False, palette=None, palette_pins=None) -> Results:
    """Run a .mod file as Dynare does and return its workspace (:class:`Results`: ``M_``, ``options_``, ``oo_``).

    Dynare's results tables (steady state, model summary, decision rules, moments, estimation results ...) are printed as
    Dynare prints them; ``noprint``, ``nomoments``, ``nocorr``, ``nofunctions`` and the like are honoured. ``quiet=True``
    prints nothing at all, the ``disp`` and ``fprintf`` lines of the .mod file included (warnings are still issued).

    ``mod_file`` is a path (the preprocessor runs on it, as ``pydyn.run_preprocessor`` does) or the folder of
    JSON files of an earlier run. ``options`` are Dynare's command-line macro options, passed to the preprocessor as ``dynare``
    does: ``-D<name>[=<value>]`` (a macro variable, e.g. ``pydyn.dynare("sw.mod", "-DParallel=false")``) and ``-I<path>`` (a
    folder for ``@#include``), and the preprocessor's ``nostrict``, ``stochastic``, ``exclude_eqs=...`` and
    ``include_eqs=...``; any other command-line option is refused (most have a keyword here, e.g. ``nograph``, ``nosave``). ``shocks`` maps the number k of a ``stoch_simul`` with ``periods > 0`` to the
    exogenous path it should use (rows = periods): without it the shocks are Octave's ``randn`` draws from
    Dynare's default seed (``randn('state', 0)``), in Dynare's order, so that a run reproduces Dynare run under
    Octave; ``seed`` replaces that seed. ``nograph`` (default true, as in ``dynare file nograph``) is the initial value
    of ``options_.nograph``; ``nosave`` (``dynare file nosave``) leaves out the <name>/Output/<name>_results.mat that Dynare writes at the end; with ``nograph=False`` the commands write Dynare's figures under ``<name>/graphs/``
    (``graph_format`` eps and pdf; needs matplotlib), unless the file itself says ``nograph``. ``functions`` and ``steady_state_fn`` are as for ``pydyn.Model``.

    ``steady_state_reuse`` (pydyn extension, default true): during estimation, reuse the steady state and the first-order
    solution when the parameters they depend on have not changed (when only shock or measurement-error variances move,
    as in finite-difference gradients and Hessians). The results are identical to recomputing; ``False`` recomputes at
    every evaluation, as Dynare does. ``parallel_workers`` (pydyn extension): processes for the independent
    MCMC chains (default: automatic, on Linux; 1 runs them one after the other); the draws are the same. With 2 or more,
    the figure files of a statement (``nograph=False``) are drawn by as many processes too; the files are the same.
    ``heteroskedastic_steady_state_gain`` (pydyn extension, default false as in Dynare): with ``heteroskedastic_filter``,
    let the Kalman filter switch to its steady-state gain once the shock variances stay constant to the end of the
    sample; faster, and the likelihood moves by the ``riccati_tol`` approximation.
    ``replicate_dynare_bugs`` (pydyn extension, default false): where pydyn corrects a known bug of Dynare 7.2, reproduce
    Dynare's output instead (the list is in docs/DYNARE_BUGS.md): the smoother's ``kalman_algo=3`` diffuse
    recursion and ``filter_initial_state`` period 0, and the date labels of ``plot`` of a ``dseries``.
    ``order2_solver`` (pydyn extension, ``'korder'`` or ``'dynare'``; default ``'dynare'``, ``pydyn.second_order.DYNARE_DEFAULT_ORDER2_SOLVER``): the
    algorithm for order-2 decision rules when the .mod file does not set ``k_order_solver``. ``'dynare'`` is what Dynare 7.2 does
    by default: ``dyn_first_order_solver.m`` and ``dyn_second_order_solver.m`` (pydyn's first-order solver, then Dynare's own C++
    ``gensylv`` and Kronecker kernels; it also fills ``oo_.dr.fuu``); ``'korder'`` is Dynare's C++ k-order library (the algorithm
    of ``k_order_solver``, faster on large models). With ``k_order_solver`` in the .mod file (and at order 3) the k-order library is
    used whatever this says, and ``dr=cycle_reduction`` / ``dr=logarithmic_reduction`` always take the ``'dynare'`` path at order 2
    (the library cannot start from a reduction-based first-order solution), as in Dynare.

    ``octave_exact`` (pydyn extension; default ``None``: the process setting, off unless ``PYDYN_OCTAVE_EXACT=1``): ``True`` runs
    the file in Octave mode (Octave 8.4's arithmetic: reference BLAS/LAPACK, Octave's operator dispatch, the C library's
    elementary functions; needs the reference libraries, see ``pydyn.reflapack``), ``False`` on the default numpy/OpenBLAS
    path. It applies to the run made here (``run=True``); otherwise use ``pydyn.reflapack.set_exact``. README, "Two arithmetic modes".

    ``palette`` (pydyn extension): the colour list of every figure that colours shocks, groups or variables (a name, a
    sequence of colours or an n x 3 matrix; ``options_.palette``), ``palette_pins``: ``{shock name: colour}``
    (``docs/PALETTES.md``).

    Raises :class:`ResultsError` where Dynare would stop with an error (``error()`` in a MATLAB line, a failed
    solution) and where pydyn cannot run a statement or MATLAB line faithfully."""
    from .preprocessor import run_preprocessor
    for o in options:
        if not isinstance(o, str) or not (o.startswith("-D") and len(o) > 2 and o[2] != "=" or o.startswith("-I") and len(o) > 2
                                          or o in ("nostrict", "stochastic") or o.startswith(("exclude_eqs=", "include_eqs="))):
            raise ValueError(f"pydyn.dynare: command-line option {o!r} is not supported (only -D<name>[=<value>], -I<path>, "
                             "nostrict, stochastic, exclude_eqs= and include_eqs=; other options are keyword arguments of pydyn.dynare)")
    from ._memory import collect_finished_runs
    collect_finished_runs()
    p = Path(mod_file)
    if p.is_dir():
        if options:
            raise ValueError("pydyn.dynare: command-line options act on the preprocessor, which does not run on a folder of JSON files")
        json_dir = p
        mod_path = p.parents[2] / (p.parents[1].name + ".mod")
    else:
        json_dir = run_preprocessor(p, preprocessor=preprocessor, extra_args=tuple(options))
        mod_path = p
    model = Model(json_dir, functions=functions, steady_state_fn=steady_state_fn, run_statements=False)
    model._steady_state_reuse = bool(steady_state_reuse)
    model._parallel_workers = parallel_workers
    model._heteroskedastic_steady_state_gain = bool(heteroskedastic_steady_state_gain)
    model._replicate_dynare_bugs = bool(replicate_dynare_bugs)
    model._dynare_bug_seen = set()                 # the bugs already warned about in this run (pydyn.dynare_bugs)
    from .second_order import DYNARE_DEFAULT_ORDER2_SOLVER, resolve_order2_solver
    model.order2_solver = resolve_order2_solver(model, order2_solver if order2_solver is not None else DYNARE_DEFAULT_ORDER2_SOLVER)
    model._order2_as_dynare = order2_solver == "dynare"             # asked for: the steps of Dynare's m-file also for large models
    res = Results(model, mod_path, shocks=shocks, seed=seed, nograph=nograph)
    res.nosave = nosave
    res.quiet = bool(quiet)
    if palette is not None:
        from .palettes import _as_list
        res.set_options("palette", palette if isinstance(palette, str) else np.array(_as_list(palette), float))
    if palette_pins:
        from .palettes import to_rgb
        for key, colour in palette_pins.items():
            res.set_options(f"palette_pins.{key}", np.array(to_rgb(colour), float))
    res._palette_sync()
    if not run:
        return res
    shown = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    with run_scope(model), shown:
        try:
            if octave_exact is None:
                return res.run()
            from . import reflapack
            with reflapack.octave_exact(octave_exact):
                return res.run()
        finally:
            res.gfx.release()
            res._palette_sync()
