# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 2012-2025 Dynare Team, https://www.dynare.org), modified in
# 2026: matlab/perfect-foresight-models/setup_time_recursive_block_simul.m, sim1_purely_backward.m, sim1_purely_forward.m,
# sim1_purely_static.m and matlab/+backward_model/simul_nonlinear_model.m (the ``solve_algo`` 12 and 14 branches), which run
# the functions ``+<fname>/+block/dynamic_<k>.m`` and the ``M_.block_structure`` that the Dynare preprocessor writes.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The time-recursive block decomposition of purely backward, purely forward and static models (``solve_algo`` 12 and 14).

For a model that is purely backward, purely forward or static (and has no ``block`` option) the preprocessor decomposes the
dynamic model into blocks of a single period (``M_.block_structure.time_recursive``), normalises every equation (``log(y) = ...``
is solved for ``y``) and writes, for every block, a function ``dynamic_<k>`` that *evaluates* the recursive variables of the block
exactly and, for a simultaneous block, returns the residuals and the Jacobian with respect to its feedback variables
(``mfs``).  Dynare simulates a period by going through the blocks in order: an evaluation block is evaluated, a simultaneous block
is solved for its feedback variables with ``dynare_solve`` and then evaluated for its recursive variables.

pydyn does the same.  The preprocessor's JSON output has no trace of the blocks, so the preprocessor is run once more on the macro
expanded model (without ``use_dll``, which only selects how Dynare evaluates the same code: compiled MEX files instead of
.m files) in a scratch folder; ``M_.block_structure`` is read from the driver it writes and the block functions are run by pydyn's
interpreter of MATLAB.  Nothing is written in the folder of the model.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import matlab as _ml


class BlockError(Exception):
    """The block decomposition is not available (Dynare's errors of ``setup_time_recursive_block_simul``) or a block function failed."""


_NUM = r"[-+0-9.eEInfa ]*"


def _vec(text):
    return [int(float(v)) for v in re.split(r"[\s,;]+", text.strip()) if v]


def parse_block_structure(driver_text, nblocks_hint=None):
    """The fields of ``M_.block_structure`` (``time_recursive``, ``dyn_tmp_nbr`` and, per block, ``Simulation_Type``, ``endo_nbr``,
    ``mfs``, ``variable`` and the ``g1_sparse_*`` vectors) from the driver file the preprocessor writes."""
    out = {"blocks": {}}
    m = re.search(r"^M_\.block_structure\.time_recursive\s*=\s*(true|false)\s*;", driver_text, re.M)
    out["time_recursive"] = bool(m and m.group(1) == "true")
    m = re.search(r"^M_\.block_structure\.dyn_tmp_nbr\s*=\s*(\d+)\s*;", driver_text, re.M)
    out["dyn_tmp_nbr"] = int(m.group(1)) if m else 0
    for m in re.finditer(r"^M_\.block_structure\.block\((\d+)\)\.(\w+)\s*=\s*(?:int32\()?\[?([^\]\n;)]*)\]?\)?\s*;", driver_text, re.M):
        k, field, val = int(m.group(1)), m.group(2), m.group(3)
        blk = out["blocks"].setdefault(k, {})
        if field in ("Simulation_Type", "endo_nbr", "mfs"):
            blk[field] = int(float(val))
        elif field in ("variable", "equation", "g1_sparse_rowval", "g1_sparse_colval", "g1_sparse_colptr"):
            blk[field] = _vec(val)
    return out


def _strip_use_dll(text):
    """``model(use_dll)`` -> ``model`` (the compiled functions are the same code)."""
    def fix(m):
        opts = [o.strip() for o in m.group(1).split(",")]
        opts = [o for o in opts if o and o != "use_dll"]
        return "model" + (f"({', '.join(opts)})" if opts else "")
    return re.sub(r"\bmodel\s*\(([^)]*)\)", fix, text)


class BlockModel:
    """The blocks of a model: ``blocks[k]`` (0-based) is a dict with ``Simulation_Type``, ``endo_nbr``, ``mfs``, the sparse
    pattern vectors, the function definition (``func``) and ``feedback`` (0-based positions of the feedback variables in the
    dynamic ``y`` vector of size 3n: ``M_.endo_nbr + variable(endo_nbr-mfs+1:end)``)."""

    def __init__(self, n_endo, structure, funcs, defs):
        self.n = n_endo
        self.time_recursive = structure["time_recursive"]
        self.dyn_tmp_nbr = structure["dyn_tmp_nbr"]
        self.blocks = []
        for k in sorted(structure["blocks"]):
            b = dict(structure["blocks"][k])
            b["func"] = defs[k]
            b["feedback"] = np.array([n_endo + v - 1 for v in b["variable"][b["endo_nbr"] - b["mfs"]:]], dtype=int)
            b["rowval"] = np.array(b.get("g1_sparse_rowval", []), float).reshape(1, -1)
            b["colval"] = np.array(b.get("g1_sparse_colval", []), float).reshape(1, -1)
            b["colptr"] = np.array(b.get("g1_sparse_colptr", []), float).reshape(1, -1)
            self.blocks.append(b)
        self._funcs = funcs
        self._interp = _ml.Interpreter(None)

    def call(self, blk, y, x, params, ss, T, nargout):
        """``[y, T, residual, g1] = dynamic_<blk>(y, x, params, steady_state, rowval, colval, colptr, T)``."""
        b = self.blocks[blk]
        self._interp.steps = 0
        args = [np.asarray(y, float).reshape(-1, 1).copy(), np.asarray(x, float).reshape(1, -1),
                np.asarray(params, float).reshape(-1, 1), np.asarray(ss, float).reshape(-1, 1),
                b["rowval"], b["colval"], b["colptr"], T.copy()]
        try:
            with np.errstate(all="ignore"):
                outs = self._interp.call_user(b["func"], self._funcs, args, nargout)
        except _ml.MatlabError as exc:
            raise BlockError(str(exc)) from exc
        except _ml.Unsupported as exc:
            raise BlockError(f"block {blk + 1}: {exc}") from exc
        return outs

    def new_T(self):
        """``NaN(M_.block_structure.dyn_tmp_nbr)`` (a square matrix, as in Dynare)."""
        return np.full((self.dyn_tmp_nbr, self.dyn_tmp_nbr), np.nan)

    def run_period(self, y_dynamic, x, params, ss, eval_type, solve, stop_on_failure=False):
        """One period of ``simul_nonlinear_model.m`` / ``sim1_purely_*.m``: through the blocks in order; a block whose
        ``Simulation_Type`` is not ``eval_type`` (1: evaluate backward, 2: evaluate forward) is solved for its feedback variables
        by ``solve(fun, z0) -> (z, errorflag, errorcode?)`` with ``fun(z) -> (residuals, Jacobian)``. Returns
        ``(y_dynamic, failures)``: ``failures`` lists the numbers (1-based) of the blocks whose solver failed (the
        block is still evaluated with the solver's returned point, as ``sim1_purely_*`` do); with ``stop_on_failure`` the
        first failure ends the period at once (``simul_nonlinear_model`` raises an error there)."""
        y = np.array(y_dynamic, float)
        T = self.new_T()
        failures = []
        for blk, b in enumerate(self.blocks):
            if b["Simulation_Type"] != eval_type:
                yy, TT = y, T

                def fun(z, blk=blk, b=b, yy=yy, TT=TT):
                    v = yy.copy()
                    v[b["feedback"]] = z
                    outs = self.call(blk, v, x, params, ss, TT, 4)
                    r = np.asarray(outs[2], float).reshape(-1)
                    J = np.asarray(outs[3], float)
                    nf = len(b["feedback"])
                    return r, J.reshape(nf, nf) if J.size == nf * nf else J
                z, err = solve(fun, y[b["feedback"]].copy())
                if err:
                    failures.append(blk + 1)
                    if stop_on_failure:
                        return y, failures
                y[b["feedback"]] = z
            outs = self.call(blk, y, x, params, ss, T, 2)
            y, T = np.asarray(outs[0], float).reshape(-1), np.asarray(outs[1], float)
        return y, failures


def _locate_mod(model):
    jd = Path(model.json_dir)
    return jd.parents[2] / f"{jd.parents[1].name}.mod"


def block_model(model, preprocessor=None):
    """The :class:`BlockModel` of ``model`` (cached on it). Raises :class:`BlockError` with Dynare's messages where
    ``setup_time_recursive_block_simul`` stops."""
    cached = getattr(model, "_block_model", None)
    if cached is not None:
        return cached
    from .epilogue import macro_expanded_text
    from .preprocessor import find_preprocessor
    mod = _locate_mod(model)
    exe = find_preprocessor(preprocessor)
    text = _strip_use_dll(macro_expanded_text(mod, preprocessor=preprocessor))
    fname = mod.stem
    tmp = Path(tempfile.mkdtemp(prefix="pydyn_blocks_"))
    try:
        src = tmp / f"{fname}.mod"
        src.write_text(text)
        res = subprocess.run([exe, src.name, "onlymodel", f"-I{mod.parent}"], cwd=tmp,
                             capture_output=True, text=True)
        driver = tmp / f"+{fname}" / "driver.m"
        if res.returncode != 0 or not driver.exists():
            raise BlockError(f"the preprocessor failed on the model without use_dll:\n{res.stdout}\n{res.stderr}")
        structure = parse_block_structure(driver.read_text())
        if not structure["blocks"]:
            raise BlockError("Can't use solve_algo=12 nor solve_algo=14, because the block decomposition of the dynamic model failed")
        if not structure["time_recursive"]:
            raise BlockError("Can't use solve_algo=12 nor solve_algo=14, because the model is not purely backward/static/forward "
                             "or you gave the 'block' option to the 'model' block")
        funcs, defs = {}, {}
        for k in structure["blocks"]:
            f = tmp / f"+{fname}" / "+block" / f"dynamic_{k}.m"
            if not f.exists():
                raise BlockError(f"{f.name} was not written by the preprocessor (is the model written for the bytecode?)")
            _, fs = _ml.parse(f.read_text())
            funcs.update(fs)
            defs[k] = fs[f"dynamic_{k}"]
        bm = BlockModel(model.n_endo, structure, funcs, defs)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    model._block_model = bm
    return bm


def solver(o, rng=None, model=None):
    """The ``dynare_solve`` call of the block loops: ``solve(fun, z0) -> (z, errorflag)`` with ``options_.solve_algo`` (12 or 14),
    ``dynatol.f``, ``dynatol.x`` and ``simul.maxit`` of ``o``."""
    from .steady import dynare_solve
    algo = int(o["solve_algo"])

    def solve(fun, z0):
        z, err, _ = dynare_solve(fun, z0, o["dynatol.f"], o["dynatol.x"], o["simul.maxit"], algo, stream=rng,
                                 replicate_dynare_bugs=bool(getattr(model, "_replicate_dynare_bugs", False)), run=model)
        return z, err
    return solve
