# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Higher-order perturbation through Dynare's own C++ k-order library (libkorder).

The library is compiled as a plain shared library (see ``korder/build.sh``) and called with
ctypes. Model derivatives are evaluated in Python from the preprocessor's JSON output and
passed in; no MATLAB or Octave is involved.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import threading
from pathlib import Path

import numpy as np

from .dynare_bugs import dynare_bug, scoped as _scoped
from .perturbation import SolverOptionError, dr_ordering
from .reflapack import regroup
from .steady import steady_state

_NAMES = ["gy", "gu", "gyy", "gyu", "guu", "gss", "gyyy", "gyyu", "gyuu", "guuu", "gyss", "guss"]
#: Dynare's names for the same objects in oo_.dr
DYNARE_NAMES = {"gy": "ghx", "gu": "ghu", "gyy": "ghxx", "gyu": "ghxu", "guu": "ghuu", "gss": "ghs2",
                "gyyy": "ghxxx", "gyyu": "ghxxu", "gyuu": "ghxuu", "guuu": "ghuuu",
                "gyss": "ghxss", "guss": "ghuss"}
_lib = None
_lock = threading.Lock()      # the C++ library keeps process-wide state
_pid = None
#: The last solutions by the bytes of their inputs.  The library's results are not reproducible bit for bit
#: (the linear algebra it calls depends on the alignment of its buffers: the same inputs give ghxx that differ by 1e-15),
#: while Dynare's solvers are deterministic: the same call twice gives identical rules (a .mod file can test
#: isequal(oo_.var, ...) of two stoch_simul calls).  Identical inputs therefore return the first result.
_CACHE: dict = {}
_CACHE_MAX = 8


class KOrderError(Exception):
    """The k-order solver could not compute the rules at this point (k_order_pert.m turns this into ``info`` 9).  ``info``, when
    set, is Dynare's info code (and info(2)) of a failure reported through order2_rules' MATLAB path."""
    info = None


class KOrderOptionError(KOrderError, SolverOptionError):
    """A Dynare ``error()`` (or a set-up error of pydyn's) that stops the run wherever it occurs, never a penalty of one draw."""


def _truthy(v):
    return str(np.ravel(v)[0]).lower() in ("true", "1", "1.0") if np.size(v) else False


def _derivative_point(model, order, yy, x, params, ys):
    """The exogenous values at which the derivatives of the dynamic model are taken: their steady state.  Dynare's MEX files take
    them at zero (libkordersim's KordpDynare), a bug where the derivatives depend on them."""
    if not np.any(x):
        return x
    rep = bool(getattr(model, "_replicate_dynare_bugs", False))
    if model.__dict__.get("_exo_derivative_bug") is None:              # looked at once: at the first solution
        zero = np.zeros_like(x)
        with np.errstate(all="ignore"):
            model._exo_derivative_bug = any(
                not np.array_equal(model.dynamic_sparse_derivs(o, yy, x, params, ys)[2],
                                   model.dynamic_sparse_derivs(o, yy, zero, params, ys)[2], equal_nan=True) for o in range(1, order + 1))
    if model._exo_derivative_bug and dynare_bug("k-order-zero-exogenous", rep, model):
        return np.zeros_like(x)
    return x


def check_lead_lag(model):
    """stochastic_solvers.m and k_order_pert.m: no solution above order 1 without an endogenous lag, or without a lead (Dynare's
    errors; Dynare++ itself fails on such models)."""
    for key, kind in (("maximum_endo_lag", "forward"), ("maximum_endo_lead", "backward")):
        if not model.info[key]:
            raise KOrderOptionError(f"2nd and 3rd order approximation not implemented for purely {kind} models")


def _blas_table(lib):
    """scipy's BLAS and LAPACK (OpenBLAS in its wheels) for the table of ``korder/blas_switch.c``; None where scipy does not give all of
    the routines with 32-bit integers, or the library was built without the table."""
    if not hasattr(lib, "pydyn_blas_select"):
        return None
    try:
        from scipy.linalg import cython_blas, cython_lapack
    except ImportError:
        return None
    name, ptr = ctypes.pythonapi.PyCapsule_GetName, ctypes.pythonapi.PyCapsule_GetPointer
    name.restype, name.argtypes = ctypes.c_char_p, [ctypes.py_object]
    ptr.restype, ptr.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    lib.pydyn_blas_names.restype = ctypes.c_char_p
    out = []
    for f in lib.pydyn_blas_names().decode().split():
        cap = getattr(cython_blas, "__pyx_capi__", {}).get(f) or getattr(cython_lapack, "__pyx_capi__", {}).get(f)
        sig = name(cap) if cap is not None else b"long"
        if b"int64" in sig or b"long" in sig:
            return None
        out.append(ptr(cap, sig))
    return (ctypes.c_void_p * len(out))(*out)


def _select_blas(lib):
    """The BLAS that the library's next calls use: the one it is linked with (the reference BLAS and LAPACK, whose bits Octave mode
    reproduces), or scipy's where other last digits are allowed (``reflapack.regroup()``)."""
    want = regroup()
    if lib.__dict__.get("_pydyn_blas", False) != want:
        table = lib.__dict__.setdefault("_pydyn_blas_table", None) or (_blas_table(lib) if want else None)
        lib._pydyn_blas_table = table
        if hasattr(lib, "pydyn_blas_select"):
            lib.pydyn_blas_select.restype = None
            lib.pydyn_blas_select.argtypes = [ctypes.c_void_p]
            lib.pydyn_blas_select(table if want else None)
        lib._pydyn_blas = want
    return lib


def user_lib_dir() -> Path:
    """The user's folder of compiled parts, where korder/build.sh and msbvar/build.sh put a copy so that an installed pydyn
    (``pip install .``) finds them: ``$PYDYN_LIB_DIR``, else ``$XDG_DATA_HOME/pydyn``, else ``~/.local/share/pydyn``."""
    d = os.environ.get("PYDYN_LIB_DIR")
    if d:
        return Path(d)
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "pydyn"


def library_candidates(path=None) -> list:
    """Where the k-order library is looked for, in this order."""
    here = Path(__file__).resolve().parent
    return [path, os.environ.get("PYDYN_KORDER_LIB"), here / "libpydyn_korder.so",
            here.parent / "korder" / "libpydyn_korder.so", user_lib_dir() / "libpydyn_korder.so"]


def load_library(path: str | os.PathLike | None = None):
    """The compiled library, with the BLAS of the present mode (:func:`_select_blas`): to be called before every use."""
    return _select_blas(_load(path))


def _load(path):
    global _lib
    if _lib is not None and path is None:
        return _lib
    cands = library_candidates(path)
    for c in cands:
        if c and Path(c).exists():
            lib = ctypes.CDLL(str(c))
            break
    else:
        raise FileNotFoundError("libpydyn_korder.so not found; build it with korder/build.sh <Dynare 7.2 source tree> "
                                "or set PYDYN_KORDER_LIB.  Looked for: " + ", ".join(str(c) for c in cands if c))
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    lib.pydyn_korder_solve.restype = ctypes.c_void_p
    lib.pydyn_korder_solve.argtypes = [ctypes.c_int] * 7 + [dp, dp, dp, ip, ip, ip, ip, dp,
                                                            ctypes.c_double, ctypes.c_int, ctypes.c_int]
    lib.pydyn_korder_error.restype = ctypes.c_char_p
    lib.pydyn_korder_error.argtypes = [ctypes.c_void_p]
    lib.pydyn_korder_dims.restype = ctypes.c_int
    lib.pydyn_korder_dims.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ip, ip]
    lib.pydyn_korder_copy.argtypes = [ctypes.c_void_p, ctypes.c_char_p, dp]
    lib.pydyn_korder_free.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "pydyn_korder_welfare"):
        lib.pydyn_korder_welfare.restype = ctypes.c_void_p
        lib.pydyn_korder_welfare.argtypes = ([ctypes.c_int] * 7 + [dp, dp, dp, ip, ip, ip, ip, dp, ctypes.c_double,
                                             ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ip, ip, dp,
                                             ctypes.c_int])
    if hasattr(lib, "pydyn_mex_call"):
        vp = ctypes.c_void_p
        lib.pydyn_mx_reset.argtypes = []
        lib.pydyn_mx_double.restype = vp
        lib.pydyn_mx_double.argtypes = [ctypes.c_int, ctypes.c_int, dp]
        lib.pydyn_mx_logical.restype = vp
        lib.pydyn_mx_logical.argtypes = [ctypes.c_int]
        lib.pydyn_mx_struct.restype = vp
        lib.pydyn_mx_struct.argtypes = []
        lib.pydyn_mx_string.restype = vp
        lib.pydyn_mx_string.argtypes = [ctypes.c_char_p]
        lib.pydyn_mx_cell.restype = vp
        lib.pydyn_mx_cell.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.pydyn_mx_cell_set.argtypes = [vp, ctypes.c_int, vp]
        lib.pydyn_mx_struct_set.argtypes = [vp, ctypes.c_char_p, vp]
        lib.pydyn_mx_info.restype = ctypes.c_int
        lib.pydyn_mx_info.argtypes = [vp, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        lib.pydyn_mx_data.restype = dp
        lib.pydyn_mx_data.argtypes = [vp]
        lib.pydyn_mx_nfields.restype = ctypes.c_int
        lib.pydyn_mx_nfields.argtypes = [vp]
        lib.pydyn_mx_fieldname.restype = ctypes.c_char_p
        lib.pydyn_mx_fieldname.argtypes = [vp, ctypes.c_int]
        lib.pydyn_mx_fieldvalue.restype = vp
        lib.pydyn_mx_fieldvalue.argtypes = [vp, ctypes.c_int]
        if hasattr(lib, "pydyn_mx_nel"):
            lib.pydyn_mx_nel.restype = ctypes.c_size_t
            lib.pydyn_mx_nel.argtypes = [vp]
            lib.pydyn_mx_fieldvalue_at.restype = vp
            lib.pydyn_mx_fieldvalue_at.argtypes = [vp, ctypes.c_size_t, ctypes.c_int]
        lib.pydyn_mx_printed.restype = ctypes.c_char_p
        lib.pydyn_mx_printed.argtypes = []
        lib.pydyn_mex_call.restype = ctypes.c_int
        lib.pydyn_mex_call.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(vp), ctypes.c_int,
                                       ctypes.POINTER(vp), ctypes.c_char_p, ctypes.c_int]
    _lib = lib
    return lib


class MexError(KOrderError):
    """An error raised by one of Dynare's Fortran MEX files (its own message)."""


#: Dynare's Fortran MEX files compiled into the library (korder/build.sh, korder/mex_capi.cc)
MEX_FILES = ("k_order_simul", "k_order_mean", "folded_to_unfolded_dr", "local_state_space_iteration_k",
             "local_state_space_iteration_3", "bytecode")


def have_mex(name=None) -> bool:
    """True if the compiled library holds Dynare's Fortran MEX files (``name``: one of :data:`MEX_FILES`)."""
    try:
        lib = load_library()
    except (FileNotFoundError, OSError):
        return False
    return hasattr(lib, "pydyn_mex_call") and (name is None or name in MEX_FILES)


def from_matlab(v):
    """A value of pydyn's MATLAB interpreter as :func:`mex_call` takes it: structs as dicts (fields that are neither
    numeric, logical nor structs are left out: Dynare's Fortran MEX files read none of them), logical scalars as
    ``bool``, numeric arrays as float arrays."""
    from .matlab import Struct, farr
    if isinstance(v, Struct):
        out = {}
        for k, x in v.items():
            try:
                out[k] = from_matlab(x)
            except Exception:  # noqa: BLE001 - cells, strings, objects: not read by the MEX files
                continue
        return out
    a = np.asarray(v)
    if a.dtype == bool and a.size == 1:
        return bool(a.ravel()[0])
    if a.dtype.kind not in "biuf":
        raise TypeError("not numeric")
    return np.asarray(farr(v), float)


def mex_call(name, nlhs, *args, printed_to=None):
    """Call Dynare 7.2's MEX file ``name`` (one of :data:`MEX_FILES`, compiled from Dynare's own Fortran sources) as
    MATLAB would: ``args`` are numpy arrays (double matrices; 1-d arrays are columns), Python/numpy booleans (logical
    scalars), numbers (double scalars), strings (char row vectors), lists of strings (cell arrays) or dicts (1x1 structs,
    recursively). Returns the list of the ``nlhs`` outputs: double matrices as 2-d arrays (column-major copies), structs
    as dicts. Raises :class:`MexError` with the MEX file's own message when it calls ``mexErrMsgTxt``; anything it
    prints with ``mexPrintf`` is printed, or, if ``printed_to`` is a list, appended to it (also when the call fails)."""
    lib = load_library()
    if not hasattr(lib, "pydyn_mex_call"):
        raise KOrderError("the k-order library was built without Dynare's Fortran MEX files; rebuild it with "
                          "korder/build.sh (it needs gfortran)")
    vp = ctypes.c_void_p
    dp = ctypes.POINTER(ctypes.c_double)

    def to_mx(a):
        if isinstance(a, dict):
            st = lib.pydyn_mx_struct()
            for k, v in a.items():
                lib.pydyn_mx_struct_set(st, str(k).encode(), to_mx(v))
            return st
        if isinstance(a, (bool, np.bool_)):
            return lib.pydyn_mx_logical(int(bool(a)))
        if isinstance(a, str):
            return lib.pydyn_mx_string(a.encode())
        if isinstance(a, (list, tuple)) and all(isinstance(v, str) for v in a):
            c = lib.pydyn_mx_cell(len(a), 1)
            for i, v in enumerate(a):
                lib.pydyn_mx_cell_set(c, i, lib.pydyn_mx_string(v.encode()))
            return c
        arr = np.asarray(a, dtype=float)
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        elif arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim > 2:
            raise ValueError("mex_call: N-d arrays are not supported")
        arr = np.asfortranarray(arr)
        return lib.pydyn_mx_double(arr.shape[0], arr.shape[1], arr.ctypes.data_as(dp) if arr.size else None)

    def from_mx(p):
        m, n = ctypes.c_size_t(), ctypes.c_size_t()
        cls = lib.pydyn_mx_info(p, ctypes.byref(m), ctypes.byref(n))
        if cls == 2:
            nel = lib.pydyn_mx_nel(p) if hasattr(lib, "pydyn_mx_nel") else 1
            if nel != 1:                  # a struct array: a list with one dict per element
                return [{lib.pydyn_mx_fieldname(p, i).decode(): from_mx(lib.pydyn_mx_fieldvalue_at(p, e, i))
                         for i in range(lib.pydyn_mx_nfields(p)) if lib.pydyn_mx_fieldvalue_at(p, e, i)}
                        for e in range(nel)]
            return {lib.pydyn_mx_fieldname(p, i).decode(): from_mx(lib.pydyn_mx_fieldvalue(p, i))
                    for i in range(lib.pydyn_mx_nfields(p)) if lib.pydyn_mx_fieldvalue(p, i)}
        if cls != 6:
            raise KOrderError(f"mex_call: unexpected output class {cls} from {name}")
        size = m.value * n.value
        if size == 0:
            return np.zeros((m.value, n.value))
        data = np.ctypeslib.as_array(lib.pydyn_mx_data(p), shape=(size,))
        return data.copy().reshape((m.value, n.value), order="F")

    err = ctypes.create_string_buffer(2048)
    with _lock:
        lib.pydyn_mx_reset()
        try:
            prhs = (vp * max(len(args), 1))(*[to_mx(a) for a in args])
            plhs = (vp * max(nlhs, 1))()
            rc = lib.pydyn_mex_call(name.encode(), int(nlhs), plhs, len(args), prhs, err, len(err))
            printed = lib.pydyn_mx_printed().decode(errors="replace")
            out = None if rc else [None if plhs[i] is None else from_mx(plhs[i]) for i in range(nlhs)]
        finally:
            lib.pydyn_mx_reset()
    if printed:
        if printed_to is None:
            print(printed, end="")
        else:
            printed_to.append(printed)
    if rc:
        raise MexError(err.value.decode(errors="replace"))
    return out


@_scoped
def k_order(model, order=None, ys=None, params=None, pruning=None, threads=1, library=None,
            qz_criterium=None, loglinear=None, Sigma_e=None, k_order_solver=False) -> dict:
    """Solve the model by perturbation at ``order`` (1 to 3) with Dynare's C++ solver.

    Returns a dict with Dynare's decision-rule arrays (``ghx``, ``ghu``, ``ghxx``, ``ghxu``,
    ``ghuu``, ``ghs2``, ... as in ``oo_.dr``), the folded tensors ``g_0`` ... ``g_k``, plus
    ``ys``, ``order_var`` and ``state_var`` (0-based declaration indices).
    Rows are in decision-rule order; state columns are (state variables, shocks).
    ``Sigma_e`` replaces ``model.Sigma_e`` (the covariance matrix of the shocks, which enters ``ghs2``).  ``k_order_solver``:
    ``options_.k_order_solver`` of a run, where an earlier statement set it.
    """
    from . import options as _opt
    so = _opt.stoch_options(model)
    if order is None:                      # as in the .mod file; Dynare's own default is 2
        order = int(so.get("order", 2))
    if pruning is None:
        pruning = bool(so.get("pruning", False))
    if loglinear is None:
        loglinear = bool(so.get("loglinear", False))
    from .optimal_policy import _hessian_eq_zero
    from .perturbation import check_aim_solver
    # stochastic_solvers.m and k_order_pert.m: aim_solver at order >= 2, or with k_order_solver (set by the preprocessor for order >= 3)
    kos = str(np.ravel(so.get("k_order_solver", False))[0]).lower() in ("true", "1") or float(np.ravel(so.get("order", 0))[0]) >= 3
    check_aim_solver(model, 1 if _hessian_eq_zero(model) else order, k_order_solver=kos)
    if order > 1 and not _hessian_eq_zero(model):
        check_lead_lag(model)
    if loglinear and order > 1:
        raise KOrderOptionError("Loglinear options currently only works at order 1")      # as Dynare
    qz = _opt.qz_criterium(model, qz_criterium)
    if order > model.max_deriv_order:
        raise KOrderOptionError(f"the preprocessor output only has derivatives up to order "
                          f"{model.max_deriv_order}; rerun it with output=third or set order in the .mod file")
    global _pid
    lib = load_library(library)
    if _pid is None:
        _pid = os.getpid()
    elif _pid != os.getpid():
        raise KOrderOptionError("the k-order library was already used in the parent process; its worker "
                          "threads do not survive fork(). Use the 'spawn' start method.")
    if ys is None:
        ys, params = steady_state(model, params)
    params = np.ascontiguousarray(model.params if params is None else params, dtype=float)
    ys = np.ascontiguousarray(ys, dtype=float)
    order_var, state_var, cnt = dr_ordering(model.lead_lag_incidence)

    Sigma_e = np.asarray(model.Sigma_e if Sigma_e is None else Sigma_e, dtype=float)
    if not (np.all(np.isfinite(ys)) and np.all(np.isfinite(Sigma_e))):
        raise KOrderError("steady state or Sigma_e contain NaN or Inf")
    # Dynare's k_order_perturbation MEX (order 3, or the k_order_solver option) refuses any non-finite
    # parameter; at orders 1 and 2 Dynare's MATLAB solvers only check the derivatives (below), so a
    # parameter left uninitialised (NaN) that the model does not use does not stop them
    if (model.n_exo_det and (order >= 3 or so.get("k_order_solver"))
            and dynare_bug("korder-varexo-det", getattr(model, "_replicate_dynare_bugs", False), model)):
        # Dynare 7.2's k_order_perturbation evaluates the dynamic model with exo_nbr exogenous values only, so the model's
        # varexo_det columns are out of bound (the M-file: an index error; k_order_pert.m turns it into info 9, "k_order_pert
        # was unable to compute the solution"). pydyn evaluates them at their steady state.
        nx = model.n_exo
        raise KOrderError(f"x({nx + 1}): out of bound {nx} (dimensions are 1x{nx}): k_order_pert was unable to compute the "
                          "solution (Dynare 7.2: varexo_det with the k-order solver)")
    bad = [n for n, v in zip(model.param_names, params) if not np.isfinite(v)] \
        if order >= 3 or so.get("k_order_solver") or k_order_solver else []
    if bad == ["optimal_policy_discount_factor"] and not dynare_bug(
            "osr-discount-factor-blocks-order-3", getattr(model, "_replicate_dynare_bugs", False), model):
        bad = []          # the preprocessor's parameter for osr, NaN until osr runs; no equation of the model has it
    if bad:
        raise KOrderError(f"M_.params contains NaN or Inf ({', '.join(bad)}): Dynare's k_order_perturbation, used at "
                          "order 3 and with the k_order_solver option, refuses them too")
    yy, x0 = np.tile(ys, 3), model.exo_steady()
    if order >= 3 or _truthy(so.get("k_order_solver")):               # solved by the k_order_perturbation MEX file in Dynare
        x0 = _derivative_point(model, order, yy, x0, params, ys)
    nnz, rows, cols, vals = [], [], [], []
    for o in range(1, order + 1):
        r, c, v = model.dynamic_sparse_derivs(o, yy, x0, params, ys)
        if o > 1 and len(r):
            key = np.column_stack([r, np.sort(c, axis=1)])
            if len(np.unique(key, axis=0)) != len(key):
                raise KOrderOptionError("duplicate symmetric entries in the derivative list")
        nnz.append(len(r)); rows.append(r); cols.append(c.ravel()); vals.append(v)
    nnz = np.array(nnz, dtype=np.int32)
    rows = np.ascontiguousarray(np.concatenate(rows), dtype=np.int32)
    derivative_columns = [c.reshape(len(c) // o, o) for o, c in enumerate(cols, 1)]
    cols = np.ascontiguousarray(np.concatenate(cols), dtype=np.int32)
    vals = np.ascontiguousarray(np.concatenate(vals), dtype=float)
    if not np.all(np.isfinite(vals)):              # stochastic_solvers.m: info 8, 10, 11, 12
        bad = [o + 1 for o, v in enumerate(np.split(vals, np.cumsum(nnz)[:-1])) if not np.all(np.isfinite(v))]
        raise KOrderError(f"the derivatives of order {', '.join(map(str, bad))} of the dynamic model contain NaN or Inf "
                          "at the steady state (check that the parameters the model uses are set)")
    sigma = np.asfortranarray(Sigma_e, dtype=float)
    dr = np.ascontiguousarray(order_var, dtype=np.int32)

    key = hashlib.blake2b(b"".join(a.tobytes() for a in (ys, sigma, params, dr, nnz, rows, cols, vals)) +
                          repr((order, cnt, model.n_exo, qz, bool(pruning), regroup())).encode(), digest_size=20).digest()
    with _lock:
        cached = _CACHE.get(key)
    if cached is not None:
        res = {k: (v.copy(order="K") if isinstance(v, np.ndarray) else v) for k, v in cached.items()}
        res["ys"], res["params"] = ys, params.copy()
    else:
        res = None
        if library is None and order in (2, 3) and regroup():
            from .third_order import solve
            cut = np.cumsum(nnz)[:-1]
            res = solve(model, list(zip(np.split(rows, cut), derivative_columns, np.split(vals, cut))), ys, sigma, qz, pruning)
            if res is not None:
                res.update(ys=ys, order_var=order_var, state_var=state_var, order=order, pruning=bool(pruning), params=params.copy(), _counts=dict(cnt))
        if res is None:
            res = _solve_raw(lib, model, order, cnt, ys, sigma, params, dr, nnz, rows, cols, vals, qz, pruning, threads, order_var, state_var)
        with _lock:
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = {k: (v.copy(order="K") if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    if loglinear:                                    # order 1 only (checked above)
        from .perturbation import log_mask
        mask = log_mask(model)
        d = np.where(mask, ys, 1.0)
        if np.any(ys[~mask] != 1.0) and dynare_bug("loglinear-korder-aux-nan", getattr(model, "_replicate_dynare_bugs", False), model):
            d = ys.copy()                            # k_order_pert.m scales the auxiliary exogenous variables as well
        if np.any(ys[mask] <= 0):
            raise KOrderError("The loglinearization of the model cannot be performed, because the "
                              "steady state is not strictly positive")
        with np.errstate(all="ignore"):
            inv = 1.0 / d[order_var][:, None]
            res["ghx"] = inv * res["ghx"] * d[state_var][None, :]
            res["ghu"] = inv * res["ghu"]
        res["steady_state"] = ys.copy()
        res["ys"] = np.where(mask, np.log(np.where(mask, ys, 1.0)), ys)
        res["loglinear"] = True                      # the folded tensors g_0, g_1 stay in levels, as Dynare's
    return res


#: the inputs (a digest of all that goes to the library) and the result of the last k_order_welfare: evaluate_planner_objective and a line
#: ``W = k_order_welfare(oo_.dr, M_, options_)`` behind it ask for the same solution
_last_welfare = [None, None]


@_scoped
def k_order_welfare(model, order=None, ys=None, params=None, pruning=None, qz_criterium=None, Sigma_e=None,
                    threads=1, replicate_bugs=None) -> dict:
    """Dynare's ``k_order_welfare`` MEX file (mex/sources/k_order_welfare): the k-order rule, then the derivatives of the
    conditional welfare of a Ramsey model, ``{'W_0': ..., 'W_order': ...}`` (folded tensors, one row, as the MEX file
    returns them), from the planner objective's derivatives (``planner_objective``) and the planner discount factor
    (the ``optimal_policy_discount_factor`` parameter). ``replicate_bugs``: reproduce Dynare 7.2's assertion failure
    when the planner objective depends on several variables whose decision-rule order is not their declaration order
    (``objective_m.cc`` asserts that the mapped index is sorted; MATLAB/Octave aborts)."""
    from . import options as _opt
    from .optimal_policy import planner_objective, planner_discount, is_ramsey
    if not is_ramsey(model):
        raise KOrderError("The considered model must be a Ramsey-typed model !")
    so = _opt.stoch_options(model)
    if order is None:
        order = int(so.get("order", 2))
    if order < 1:
        raise KOrderError("options_.order must be at least 1")
    if pruning is None:
        pruning = bool(so.get("pruning", False))
    if replicate_bugs is None:
        replicate_bugs = bool(getattr(model, "_replicate_dynare_bugs", False))
    qz = _opt.qz_criterium(model, qz_criterium)
    if order > model.max_deriv_order:
        raise KOrderError(f"the preprocessor output only has derivatives up to order {model.max_deriv_order}")
    lib = load_library()
    if not hasattr(lib, "pydyn_korder_welfare"):
        raise KOrderError("the k-order library was built without k_order_welfare; rebuild it with korder/build.sh")
    if ys is None:
        ys, params = steady_state(model, params)
    params = np.ascontiguousarray(model.params if params is None else params, dtype=float)
    ys = np.ascontiguousarray(ys, dtype=float)
    if not np.all(np.isfinite(params)):
        raise KOrderError("M_.params contains NaN or Inf")
    Sigma_e = np.asfortranarray(model.Sigma_e if Sigma_e is None else Sigma_e, dtype=float)
    if not np.all(np.isfinite(Sigma_e)):
        raise KOrderError("M_.Sigma_e contains NaN or Inf")
    if not np.all(np.isfinite(ys)):
        raise KOrderError("dr.ys contains NaN or Inf")
    beta = planner_discount(model, params)
    order_var, _, cnt = dr_ordering(model.lead_lag_incidence)
    yy = np.tile(ys, 3)
    x0 = _derivative_point(model, order, yy, model.exo_steady(), params, ys)
    nnz, rows, cols, vals = [], [], [], []
    for o in range(1, order + 1):
        r, c, v = model.dynamic_sparse_derivs(o, yy, x0, params, ys)
        nnz.append(len(r)); rows.append(r); cols.append(c.ravel()); vals.append(v)
    po = planner_objective(model)
    onnz, ocols, ovals = [], [], []
    for o in range(1, order + 1):
        c, v = po.sparse_derivatives(o, ys, params)
        if o == 1:                    # objective_g1 is a MATLAB sparse matrix: explicit zeros are not stored
            keep = v != 0
            c, v = c[keep], v[keep]
        onnz.append(len(v)); ocols.append(c.ravel()); ovals.append(v)
    U = po.value(ys, params)
    as_i = lambda a: np.ascontiguousarray(np.concatenate(a) if a else np.zeros(0), dtype=np.int32)  # noqa: E731
    as_d = lambda a: np.ascontiguousarray(np.concatenate(a) if a else np.zeros(0), dtype=float)  # noqa: E731
    nnz_a, rows_a, cols_a, vals_a = np.array(nnz, np.int32), as_i(rows), as_i(cols), as_d(vals)
    onnz_a, ocols_a, ovals_a = np.array(onnz, np.int32), as_i(ocols), as_d(ovals)
    dr = np.ascontiguousarray(order_var, dtype=np.int32)
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    D = lambda a: a.ctypes.data_as(dp)  # noqa: E731
    I = lambda a: a.ctypes.data_as(ip)  # noqa: E731, E741
    def call(sort_keys):
        with _lock:
            return lib.pydyn_korder_welfare(order, cnt["nstatic"], cnt["npred"], cnt["nboth"], cnt["nfwrd"], model.n_exo,
                                            len(params), D(ys), D(Sigma_e), D(params), I(dr), I(nnz_a), I(rows_a), I(cols_a),
                                            D(vals_a), qz, int(bool(pruning)), int(threads), float(beta), float(U),
                                            I(onnz_a), I(ocols_a), D(ovals_a), sort_keys)

    from . import reflapack
    head = (order, *(cnt[k] for k in ("nstatic", "npred", "nboth", "nfwrd")), model.n_exo, qz, bool(pruning), float(beta), float(U),
            reflapack.exact(), reflapack.regroup(), id(lib))
    digest = hashlib.sha256(repr(head).encode())
    for a in (ys, Sigma_e, params, dr, nnz_a, rows_a, cols_a, vals_a, onnz_a, ocols_a, ovals_a):
        digest.update(repr((a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes(order="A"))
    key = digest.digest() if int(threads) == 1 else None              # (with more threads the last digits vary from call to call)
    if key is not None and _last_welfare[0] == key:
        return {k: v.copy(order="K") for k, v in _last_welfare[1].items()}

    # strict first (Dynare's objective_m.cc asserts that every mapped derivative index is sorted); only a model that
    # reaches the assertion is a case of the Dynare bug, and then the index is sorted unless the bug is replicated
    h, sorted_keys = call(0), False
    if "isSorted" in lib.pydyn_korder_error(h).decode():
        if dynare_bug("korder-welfare-index-order", replicate_bugs):
            try:
                raise KOrderError(lib.pydyn_korder_error(h).decode())
            finally:
                lib.pydyn_korder_free(h)
        lib.pydyn_korder_free(h)
        h, sorted_keys = call(1), True
    try:
        err = lib.pydyn_korder_error(h).decode()
        if err:
            raise KOrderError(err)
        out = {}
        for i in range(order + 1):
            nr, nc = ctypes.c_int(), ctypes.c_int()
            lib.pydyn_korder_dims(h, f"W_{i}".encode(), ctypes.byref(nr), ctypes.byref(nc))
            a = np.empty(nr.value * nc.value)
            lib.pydyn_korder_copy(h, f"W_{i}".encode(), D(a))
            out[f"W_{i}"] = a.reshape((nr.value, nc.value), order="F")
        if key is not None and not sorted_keys:                       # (a model of the bug above is solved, and warned about, each time)
            _last_welfare[:] = key, {k: v.copy(order="K") for k, v in out.items()}
        return out
    finally:
        lib.pydyn_korder_free(h)


def _solve_raw(lib, model, order, cnt, ys, sigma, params, dr, nnz, rows, cols, vals, qz, pruning, threads, order_var, state_var):
    """One call of the C++ solver: the result dict before the loglinear transformation."""
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    as_d = lambda a: a.ctypes.data_as(dp)  # noqa: E731
    as_i = lambda a: a.ctypes.data_as(ip)  # noqa: E731
    with _lock:
        h = lib.pydyn_korder_solve(order, cnt["nstatic"], cnt["npred"], cnt["nboth"], cnt["nfwrd"],
                                   model.n_exo, len(params), as_d(ys), as_d(sigma), as_d(params),
                                   as_i(dr), as_i(nnz), as_i(rows), as_i(cols), as_d(vals),
                                   qz, int(bool(pruning)), int(threads))
    try:
        err = lib.pydyn_korder_error(h).decode()
        if err:
            raise KOrderError(err)

        def get(name):
            nr, nc = ctypes.c_int(), ctypes.c_int()
            if not lib.pydyn_korder_dims(h, name.encode(), ctypes.byref(nr), ctypes.byref(nc)):
                return None
            out = np.empty(nr.value * nc.value)
            lib.pydyn_korder_copy(h, name.encode(), as_d(out))
            return out.reshape((nr.value, nc.value), order="F")

        res = {"ys": ys, "order_var": order_var, "state_var": state_var, "order": order, "pruning": bool(pruning),
               "params": params.copy(), "_counts": dict(cnt)}
        for nm in _NAMES:
            a = get(nm)
            if a is not None:
                res[DYNARE_NAMES[nm]] = a
        for i in range(order + 1):
            res[f"g_{i}"] = get(f"g_{i}")
            if pruning:
                res[f"pruning_g_{i}"] = get(f"pruning_g_{i}")
        return res
    finally:
        lib.pydyn_korder_free(h)
