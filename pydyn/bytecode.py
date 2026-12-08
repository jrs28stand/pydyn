# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's bytecode MEX file (``model(bytecode)``, ``model_options(bytecode)``), run in pydyn.

Dynare 7.2's ``mex/sources/bytecode`` (Interpreter.cc, Evaluate.cc, Mem_Mngr.cc, BasicSymbolTable.cc, bytecode.cc: its
block Newton solver, its Markowitz sparse elimination, its UMFPACK calls for the stacked problem) is compiled unchanged into
``korder/libpydyn_korder.so`` (``korder/build.sh``; ``korder/mex_capi.cc`` is the in-memory MEX API it runs on) and called from
here with what Dynare's MATLAB code gives it: the ``M_`` and ``options_`` structures it reads (only the fields it reads), the
endogenous and exogenous matrices, the parameters, and the preprocessor's ``<fname>/model/bytecode/{static,dynamic}.{cod,bin}``
and ``block/`` files, which pydyn has the preprocessor write in a scratch folder (removed when Python exits).

What runs in the MEX file, as in Dynare: the perfect foresight simulation (``stack_solve_algo`` 0, 4 and 5, with and without
``block``; 7 is refused by the MEX file itself, as in Dynare), the static steady-state solvers (``solve_algo`` 5 and 6, the other
values through ``dynare_solve`` with the MEX file's residuals and Jacobian, per block with ``block``), and the residual and
Jacobian evaluations of the ``evaluate`` calls.  Options that need MATLAB functions the MEX file calls back (``ilu``, ``gmres``,
``bicgstab`` for ``stack_solve_algo`` 2 and 3 and ``solve_algo`` 7 and 8, the user's external functions) or MATLAB code of
Dynare's own that is not ported (``sim1_lbj.m`` for ``stack_solve_algo`` 1 and 6) are refused with :class:`BytecodeError`.
"""
from __future__ import annotations

import atexit
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import korder as _korder


class BytecodeError(NotImplementedError):
    """A bytecode configuration pydyn does not run (it never falls back to its own solver), or the library is missing."""


class BytecodeFailure(Exception):
    """The MEX file stopped with ``mexErrMsgTxt`` (Dynare's own message): Dynare's MATLAB code catches it, prints it at
    ``verbosity >= 1`` and treats it as a failed solve."""


#: bytecode's options that pydyn passes on to the MEX file, with Dynare's defaults (options_.*)
DEFAULT_MARKOWITZ = 0.5
DEFAULT_MINIMAL_SOLVING_PERIODS = 1


def available() -> bool:
    """True if the compiled library holds the bytecode MEX file (built when SuiteSparse's umfpack.h is installed)."""
    try:
        lib = _korder.load_library()
    except (FileNotFoundError, OSError):
        return False
    return hasattr(lib, "pydyn_mex_call") and hasattr(lib, "pydyn_mex_bytecode")


def require():
    if not available():
        raise BytecodeError("the model uses the bytecode option, which pydyn runs with Dynare's bytecode MEX file compiled into "
                            "korder/libpydyn_korder.so; this build of the library does not have it (build it with "
                            "korder/build.sh <dynare source>; it needs SuiteSparse's umfpack.h). pydyn does not substitute "
                            "its own solvers for the bytecode option.")


def uses_bytecode(model) -> bool:
    from .blocks import model_block_options
    return "bytecode" in model_block_options(model)


def uses_block(model) -> bool:
    from .blocks import model_block_options
    return "block" in model_block_options(model)


# ------------------------------------------------------------------------------------------------------------ the files
_DIRS: list[Path] = []


def _cleanup():
    for d in _DIRS:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup)


def model_dir(model, preprocessor=None) -> str:
    """The absolute path that plays the part of ``M_.fname``: ``<path>/model/bytecode/[block/]{static,dynamic}.{cod,bin}`` are the
    files Dynare's preprocessor writes for the model.  Written once per model, by the preprocessor on the macro-expanded source in a
    scratch folder."""
    cached = getattr(model, "_bytecode_dir", None)
    if cached is not None and (Path(cached) / "model" / "bytecode" / "dynamic.cod").is_file():
        return cached
    from .blocks import _locate_mod, _strip_use_dll
    from .epilogue import macro_expanded_text
    from .preprocessor import find_preprocessor
    mod = _locate_mod(model)
    exe = find_preprocessor(preprocessor)
    text = _strip_use_dll(macro_expanded_text(mod, preprocessor=preprocessor))
    tmp = Path(tempfile.mkdtemp(prefix="pydyn_bytecode_"))
    _DIRS.append(tmp)
    (tmp / f"{mod.stem}.mod").write_text(text)
    res = subprocess.run([exe, f"{mod.stem}.mod", "onlymodel", f"-I{mod.parent}"], cwd=tmp, capture_output=True, text=True)
    out = tmp / mod.stem
    if res.returncode != 0 or not (out / "model" / "bytecode" / "dynamic.cod").is_file():
        raise BytecodeError(f"the preprocessor wrote no bytecode files for the model:\n{res.stdout}\n{res.stderr}")
    model._bytecode_dir = str(out)
    driver = tmp / f"+{mod.stem}" / "driver.m"
    model._bytecode_time_recursive = None
    from .blocks import parse_block_structure
    if driver.is_file():
        try:
            model._bytecode_time_recursive = bool(parse_block_structure(driver.read_text())["time_recursive"])
        except Exception:  # noqa: BLE001 - a model without a block decomposition in the driver
            model._bytecode_time_recursive = None
    model._bytecode_static_blocks = None
    if driver.is_file():
        try:
            model._bytecode_static_blocks = parse_block_structure(driver.read_text(), field="block_structure_stat")
        except Exception:  # noqa: BLE001
            pass
    return model._bytecode_dir


def static_blocks(model, preprocessor=None):
    """``M_.block_structure_stat`` of the preprocessor's driver: ``{"blocks": {k: {Simulation_Type, endo_nbr, mfs, variable, ...}},
    "tmp_nbr": ...}`` (blocks 1-based)."""
    model_dir(model, preprocessor)
    return model._bytecode_static_blocks


def time_recursive(model, preprocessor=None) -> bool:
    """``M_.block_structure.time_recursive`` of the preprocessor's block decomposition (a purely backward, purely forward or static
    model)."""
    model_dir(model, preprocessor)
    return bool(getattr(model, "_bytecode_time_recursive", False))


# ----------------------------------------------------------------------------------------------------------- the structs
def _M(model, fname) -> dict:
    info = model.info
    return {"maximum_lag": float(info["maximum_lag"]), "maximum_lead": float(info["maximum_lead"]), "fname": fname,
            "endo_names": list(model.endo_names), "exo_names": list(model.exo_names),
            "exo_det_names": list(model.exo_det_names), "param_names": list(model.param_names)}


def _options(*, stack_solve_algo, solve_algo, tolf, maxit, markowitz, minimal_solving_periods, verbosity) -> dict:
    """The fields of ``options_`` that bytecode.cc and Interpreter.cc read.  ``tolf`` is ``options_.dynatol.f`` for the dynamic
    problem and ``options_.solve_tolf`` for the static one (the MEX file picks by the call type), ``maxit`` is
    ``options_.simul.maxit`` and ``options_.steady.maxit``; the iterative-solver fields (iter_tol ..., read for stack_solve_algo
    2 and 3 and solve_algo 7 and 8, refused here) hold Dynare's defaults."""
    ilu = {"type": "ilutp", "droptol": 1e-12, "udiag": True}
    return {"verbosity": float(verbosity),
            "simul": {"maxit": float(maxit), "iter_tol": np.zeros((0, 0)), "iter_maxit": 500.0, "gmres_restart": 100.0,
                      "incomplete_lu": ilu, "preconditioner": "incomplete_lu"},
            "steady": {"maxit": float(maxit), "incomplete_lu": ilu},
            "markowitz": float(markowitz), "minimal_solving_periods": float(minimal_solving_periods),
            "stack_solve_algo": float(stack_solve_algo), "solve_algo": float(solve_algo),
            "solve_tolf": float(tolf), "dynatol": {"f": float(tolf)}}


def refuse_unsupported(stack_solve_algo=None, solve_algo=None, static=False, block=False):
    """Refuse what the MEX file would hand to MATLAB (or what Dynare's MATLAB code runs instead of the MEX file)."""
    if static:
        a = None if solve_algo is None else int(solve_algo)
        if a in (7, 8):
            raise BytecodeError(f"solve_algo={a} with the bytecode option is GMRES/BiCGStab with an incomplete LU preconditioner, "
                                "which the bytecode MEX file runs with MATLAB's ilu, gmres and bicgstab; pydyn has no such "
                                "callbacks and does not substitute another solver")
        return
    a = None if stack_solve_algo is None else int(stack_solve_algo)
    if a in (2, 3):
        raise BytecodeError(f"stack_solve_algo={a} with the bytecode option is GMRES/BiCGStab with an incomplete LU "
                            "preconditioner, which the bytecode MEX file runs with MATLAB's ilu, gmres and bicgstab; "
                            "pydyn has no such callbacks and does not substitute another solver")
    if a in (8, 9, 10):
        raise ValueError(f"perfect_foresight_solver: bytecode is not compatible with stack_solve_algo={a}")


# --------------------------------------------------------------------------------------------------------------- calls
def _call(model, nlhs, args, printed_to=None, preprocessor=None):
    require()
    try:
        return _korder.mex_call("bytecode", nlhs, *args, printed_to=printed_to)
    except _korder.MexError as e:
        if "is not available outside MATLAB/Octave" in str(e):          # a callback into MATLAB: refused, not a failed solve
            raise BytecodeError(f"{e}; pydyn does not substitute another solver or function for it") from None
        raise BytecodeFailure(str(e)) from None


def _show(printed, verbose):
    if verbose and printed:
        print("".join(printed), end="")


def simulate(model, endo, exo, params, steady_state, periods, *, stack_solve_algo, tolf, maxit, markowitz, minimal_solving_periods,
             solve_algo, block, verbose=False, preprocessor=None):
    """``bytecode('dynamic'[, 'block_decomposed'], M_, options_, y, exo_simul, M_.params, steady_state, periods)`` of
    perfect_foresight_solver_core.m.  ``endo`` has one row per period (lag + periods + lead rows), ``exo`` too.  Returns
    ``(endo, success)``: where the MEX file stops with an error the input comes back and ``success`` is False (Dynare's
    ``catch``), the message being printed when ``verbose`` (``options_.verbosity >= 1``)."""
    refuse_unsupported(stack_solve_algo)
    require()
    fname = model_dir(model, preprocessor)
    o = _options(stack_solve_algo=stack_solve_algo, solve_algo=solve_algo, tolf=tolf, maxit=maxit, markowitz=markowitz,
                 minimal_solving_periods=minimal_solving_periods, verbosity=1 if verbose else 0)
    ss = np.asarray(steady_state, float).reshape(-1)
    args = ["dynamic"] + (["block_decomposed"] if block else []) + [
        _M(model, fname), o, np.asarray(endo, float).T, np.asarray(exo, float), np.asarray(params, float).reshape(-1, 1),
        ss.reshape(-1, 1) if block else np.tile(ss.reshape(-1, 1), (1, periods + 2)), float(periods)]
    printed = []
    try:
        out = _call(model, 1, args, printed)
    except BytecodeFailure as e:
        printed.append(str(e) + "\n")
        _show(printed, verbose)
        return np.asarray(endo, float).copy(), False
    _show(printed, verbose)
    return np.asarray(out[0], float).T.copy(), True


def evaluate_period(model, y3n, x3n, params, steady_state, preprocessor=None):
    """``dynamicmodel`` of sim1_lbj.m for ``options_.bytecode``: ``[r, s] = bytecode('dynamic', 'evaluate', M_, options_, y3n, x3n,
    M_.params, steadystate, 1)`` with ``y3n`` the ``endo_nbr x 3`` and ``x3n`` the ``3 x exo_nbr`` values of the period.  Returns
    the residuals (a vector) and ``s.g1`` (the dense ``endo_nbr x (nyp + endo_nbr + nyf)`` Jacobian of the existing entries)."""
    require()
    fname = model_dir(model, preprocessor)
    o = _options(stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50, markowitz=DEFAULT_MARKOWITZ,
                 minimal_solving_periods=DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=0)
    try:
        out = _call(model, 2, ["dynamic", "evaluate", _M(model, fname), o, np.asarray(y3n, float),
                               np.asarray(x3n, float), np.asarray(params, float).reshape(-1, 1),
                               np.asarray(steady_state, float).reshape(-1, 1), 1.0])
    except BytecodeFailure as e:
        raise BytecodeError(f"bytecode evaluate failed: {e}") from None
    loc = out[1][0] if isinstance(out[1], list) else out[1]
    return np.asarray(out[0], float).reshape(-1), np.asarray(loc["g1"], float)


def evaluate_block_dynamic(model, block_number, ypath, xpath, params, steady_state, T, preprocessor=None):
    """The ``bytecode_wrapper`` of solve_block_decomposed_problem.m: ``[r, g1, ypath, T] = bytecode('evaluate', 'dynamic',
    'block_decomposed', 'block=<k>', M_, options_, ypath, xpath, params, ys, 1, true, T)`` for one period of block ``k`` (1-based);
    ``ypath`` is ``endo_nbr x 3``, ``xpath`` ``3 x exo_nbr`` and ``T`` the period's temporary terms."""
    require()
    fname = model_dir(model, preprocessor)
    o = _options(stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50, markowitz=DEFAULT_MARKOWITZ,
                 minimal_solving_periods=DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=0)
    try:
        out = _call(model, 4, ["evaluate", "dynamic", "block_decomposed", f"block={int(block_number)}", _M(model, fname), o,
                               np.asarray(ypath, float), np.asarray(xpath, float), np.asarray(params, float).reshape(-1, 1),
                               np.asarray(steady_state, float).reshape(-1, 1), 1.0, True,
                               np.asarray(T, float).reshape(-1, 1)])
    except BytecodeFailure as e:
        raise BytecodeError(f"bytecode evaluate failed: {e}") from None
    return (np.asarray(out[0], float).reshape(-1), np.asarray(out[1], float), np.asarray(out[2], float),
            np.asarray(out[3], float).reshape(-1))


def residuals(model, endo, exo, params, steady_state, periods, preprocessor=None):
    """compute_maxerror.m's ``bytecode('dynamic', 'evaluate', M_, options_, endo_simul, exo_simul, M_.params, steady_state,
    periods)``: the residuals, one row per period (the MEX file returns them as an ``endo_nbr x periods`` matrix)."""
    require()
    fname = model_dir(model, preprocessor)
    o = _options(stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50, markowitz=DEFAULT_MARKOWITZ,
                 minimal_solving_periods=DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=0)
    ss = np.asarray(steady_state, float).reshape(-1, 1)
    try:
        out = _call(model, 1, ["dynamic", "evaluate", _M(model, fname), o, np.asarray(endo, float).T, np.asarray(exo, float),
                               np.asarray(params, float).reshape(-1, 1), ss, float(periods)])
    except BytecodeFailure as e:
        raise BytecodeError(f"bytecode evaluate failed: {e}") from None
    return np.asarray(out[0], float).T


def static_solve(model, ys_init, exo_ss, params, *, solve_algo, tolf, maxit, markowitz, block, verbose=False, preprocessor=None):
    """evaluate_steady_state.m's ``bytecode('static'[, 'block_decomposed'], M_, options_, ys_init, exo_ss, params)`` for
    ``solve_algo`` 5 to 8.  Returns ``(ys, failed)``: ``failed`` where the MEX file stops with an error (Dynare: ``check = 1``)."""
    refuse_unsupported(solve_algo=solve_algo, static=True)
    require()
    fname = model_dir(model, preprocessor)
    o = _options(stack_solve_algo=0, solve_algo=solve_algo, tolf=tolf, maxit=maxit, markowitz=markowitz,
                 minimal_solving_periods=DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=1 if verbose else 0)
    args = ["static"] + (["block_decomposed"] if block else []) + [
        _M(model, fname), o, np.asarray(ys_init, float).reshape(-1, 1), np.asarray(exo_ss, float).reshape(-1, 1),
        np.asarray(params, float).reshape(-1, 1)]
    printed = []
    try:
        out = _call(model, 1, args, printed)
    except BytecodeFailure as e:
        printed.append(str(e) + "\n")
        _show(printed, verbose)
        return np.asarray(ys_init, float).copy(), True
    _show(printed, verbose)
    return np.asarray(out[0], float).reshape(-1), False


def static_evaluate(model, y, x, params, *, block_number=None, T=None, preprocessor=None):
    """The static residual and Jacobian.  Without ``block_number``: ``bytecode(M_, options_, y, exo, params, y, 1, exo,
    'evaluate', 'static')`` of evaluate_steady_state.m (``[r, g1]``, the Jacobian a dense matrix), the second output being a
    struct array there.  With ``block_number`` (1-based): the block's ``[r, g1, y, T]`` of ``block_bytecode_mfs_steadystate`` and the
    per-block evaluation, ``T`` the temporary terms vector (NaN-filled at the first call)."""
    require()
    fname = model_dir(model, preprocessor)
    o = _options(stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50, markowitz=DEFAULT_MARKOWITZ,
                 minimal_solving_periods=DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=0)
    y = np.asarray(y, float).reshape(-1, 1)
    x = np.asarray(x, float).reshape(-1, 1)
    p = np.asarray(params, float).reshape(-1, 1)
    if block_number is None:
        args = [_M(model, fname), o, y, x, p, y, 1.0, x, "evaluate", "static"]
        nlhs = 2
    else:
        args = [_M(model, fname), o, y, x, p, y, 1.0, y, np.asarray(T, float).reshape(-1, 1), "evaluate", "static",
                "block_decomposed", f"block={int(block_number)}"]
        nlhs = 4
    try:
        return _call(model, nlhs, args)
    except BytecodeFailure as e:
        raise BytecodeError(f"bytecode evaluate failed: {e}") from None


def static_residual(model, y, x, params, preprocessor=None):
    """evaluate_static_model.m for ``options_.bytecode``: ``bytecode('evaluate', 'static', M_, options_, ys, exo_ss, params, ys,
    1)``, the residuals of the static model (the order of the MEX file's ``evaluate``)."""
    require()
    fname = model_dir(model, preprocessor)
    o = _options(stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50, markowitz=DEFAULT_MARKOWITZ,
                 minimal_solving_periods=DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=0)
    y = np.asarray(y, float).reshape(-1, 1)
    try:
        out = _call(model, 1, ["evaluate", "static", _M(model, fname), o, y, np.asarray(x, float).reshape(-1, 1),
                               np.asarray(params, float).reshape(-1, 1), y, 1.0])
    except BytecodeFailure as e:
        raise BytecodeError(f"bytecode evaluate failed: {e}") from None
    return np.asarray(out[0], float).reshape(-1)


def steady_state_solve(model, y0, x, params, tol, tolx, maxit, solve_algo, markowitz=None, verbose=False, stream=None,
                       replicate_dynare_bugs=False):
    """The numerical branch of evaluate_steady_state.m for ``options_.bytecode``.  ``solve_algo`` 5, 6 (7 and 8 are refused): the
    MEX file's static solver on the whole model (``block_decomposed`` with ``block``).  The other values: dynare_solve on the MEX
    file's residual and Jacobian (no ``block``), or block after block with ``block_bytecode_mfs_steadystate`` and the MEX file's
    ``evaluate`` of each block (``block``).  Returns ``(ys, failed)``."""
    from .steady import PORTED_SOLVE_ALGOS, dynare_solve
    algo = 4 if solve_algo is None else int(solve_algo)
    block = uses_block(model)
    mk = DEFAULT_MARKOWITZ if markowitz is None else float(markowitz)
    maxit = 50 if maxit is None else int(maxit)
    if 5 <= algo <= 8:
        return static_solve(model, y0, x, params, solve_algo=algo, tolf=tol, maxit=maxit, markowitz=mk, block=block, verbose=verbose)
    if algo not in tuple(PORTED_SOLVE_ALGOS) + (1, 12):
        raise BytecodeError(f"solve_algo={algo} with the bytecode option: dynare_solve's algorithm {algo} is not ported to pydyn, "
                            "and pydyn does not substitute another solver for the bytecode option")
    kw = dict(stream=stream, replicate_dynare_bugs=replicate_dynare_bugs)
    if not block:
        def fun(y):
            out = static_evaluate(model, y, x, params)
            return out[0].reshape(-1), np.asarray(out[1], float)
        ys, err, _ = dynare_solve(fun, np.asarray(y0, float), tol, tolx, maxit, algo, **kw)
        return ys, bool(err)
    st = static_blocks(model)
    ys = np.asarray(y0, float).copy()
    T = np.full(st["tmp_nbr"], np.nan)
    for b in sorted(st["blocks"]):
        blk = st["blocks"][b]
        if blk["Simulation_Type"] not in (1, 2):
            idx = np.array(blk["variable"][blk["endo_nbr"] - blk["mfs"]:], int) - 1 if blk["mfs"] else np.zeros(0, int)
            mfs = blk["mfs"]

            def fun(z, b=b, idx=idx, mfs=mfs, base=ys.copy(), T=T):
                y_all = base.copy()
                y_all[idx] = z
                out = static_evaluate(model, y_all, x, params, block_number=b, T=T)
                g1 = np.asarray(out[1], float)
                return out[0].reshape(-1), g1[:, g1.shape[1] - mfs:]
            z, err, _ = dynare_solve(fun, ys[idx], tol, tolx, maxit, algo, **kw)
            if err:
                return ys, True
            ys[idx] = z
        try:
            out = static_evaluate(model, ys, x, params, block_number=b, T=T)
        except BytecodeError:
            return ys, True
        ys, T = np.asarray(out[2], float).reshape(-1), np.asarray(out[3], float).reshape(-1)
    return ys, False


def print_model(model, kind, ss, exo, params, preprocessor=None):
    """print_bytecode_static_model.m and print_bytecode_dynamic_model.m: ``bytecode('print', 'static'|'dynamic', ...)`` prints the
    bytecode listing (the MEX file's own text)."""
    require()
    fname = model_dir(model, preprocessor)
    block = uses_block(model)
    o = _options(stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50, markowitz=DEFAULT_MARKOWITZ,
                 minimal_solving_periods=DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=1)
    ss = np.asarray(ss, float).reshape(-1, 1)
    exo = np.asarray(exo, float).reshape(-1)
    p = np.asarray(params, float).reshape(-1, 1)
    mid = ["block_decomposed"] if block else []
    if kind == "static":
        args = ["print", "static", *mid, _M(model, fname), o, ss, exo.reshape(-1, 1), p]
    else:
        k = int(model.info["maximum_lead"]) + int(model.info["maximum_lag"]) + 1
        args = ["print", "dynamic", *mid, _M(model, fname), o, np.tile(ss, (1, k)), np.tile(exo.reshape(1, -1), (k, 1)), p, ss, 1.0]
    try:
        _call(model, 0, args)
    except BytecodeFailure as e:
        raise BytecodeError(f"bytecode print failed: {e}") from None


def dynamic_jacobian(model, ys, params, exo, preprocessor=None):
    """The first-order Jacobian of stochastic_solvers.m (and model_diagnostics.m) for ``options_.bytecode``:
    ``bytecode('dynamic', 'evaluate', M_, options_, z, exo_simul, M_.params, dr.ys, 1)`` at the steady state, its ``g1`` (the
    columns in the order of the lead-lag incidence), ``g1_x`` and ``g1_xd`` placed into the columns [y(-1), y, y(+1), exogenous,
    deterministic exogenous] as Dynare's MATLAB code does (including its ``M_.endo_nbr`` offset of the lead columns).  Returns the
    dense ``endo_nbr x (3 endo_nbr + exo_nbr)`` matrix pydyn's own Jacobian has (the deterministic-exogenous columns are left
    out)."""
    require()
    fname = model_dir(model, preprocessor)
    n, info = model.n_endo, model.info
    klen = int(info["maximum_lag"]) + int(info["maximum_lead"]) + 1
    ys = np.asarray(ys, float).reshape(-1, 1)
    exo = np.asarray(exo, float).reshape(1, -1)
    o = _options(stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50, markowitz=DEFAULT_MARKOWITZ,
                 minimal_solving_periods=DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=0)
    try:
        out = _call(model, 2, ["dynamic", "evaluate", _M(model, fname), o, np.tile(ys, (1, klen)), np.tile(exo, (klen, 1)),
                               np.asarray(params, float).reshape(-1, 1), ys, 1.0])
    except BytecodeFailure as e:
        raise BytecodeError(f"bytecode evaluate failed: {e}") from None
    loc = out[1][0] if isinstance(out[1], list) else out[1]
    lli = np.asarray(model.lead_lag_incidence)
    nspred, nsfwrd = int((lli[:, 0] > 0).sum()), int((lli[:, 2] > 0).sum())
    g1 = np.zeros((n, 3 * n + model.n_exo + model.n_exo_det))
    gg = np.asarray(loc["g1"], float)
    if info["maximum_endo_lag"] > 0:
        g1[:, np.flatnonzero(lli[:, 0])] = gg[:, :nspred]
    icurr = np.flatnonzero(lli[:, 1])
    g1[:, n + icurr] = gg[:, nspred:nspred + len(icurr)]
    if info["maximum_endo_lead"] > 0:
        g1[:, 2 * n + np.flatnonzero(lli[:, 2])] = gg[:, nspred + n:nspred + n + nsfwrd]
    g1[:, 3 * n:3 * n + model.n_exo] = np.asarray(loc["g1_x"], float).reshape(n, -1)[:, :model.n_exo]
    return g1[:, :3 * n + model.n_exo]
