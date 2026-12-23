# This file is part of pydyn.
#
# It follows matlab/perfect-foresight-models/perfect_foresight_with_expectation_errors_setup.m of Dynare 7.2 (Copyright (C)
# 2021-2025 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The ``shock_paths`` block with ``perfect_foresight_with_expectation_errors_setup``.

The JSON output of the preprocessor of Dynare 7.2 does not hold the block faithfully (the text is not valid JSON and the
lead and lag offsets of expressions such as ``learnt_in(2019Y).x(+1)`` are lost).  What Dynare runs is the function
``<fname>.shock_paths_<n>`` that the preprocessor writes for every block, with the ``M_.shock_paths`` entry in ``driver.m``:
pydyn takes both from a second run of the preprocessor (:func:`pydyn.submodels.run_generator`) and runs the functions with
its MATLAB interpreter, in the loop of the setup command."""
from __future__ import annotations

import re

import numpy as np

from . import matlab as _ml
from .matlab import Struct, Unsupported, MatlabError, farr, _F


def _R():
    from . import results
    return results


class ShockPathsMixin:
    def st_shock_paths(self, st):
        R = _R()
        from . import submodels as _sub
        try:
            gen = _sub.run_generator(self.mod_file)
        except _sub.SubModelError as exc:
            raise R.ResultsError(f"shock_paths: {exc}") from None
        k = st["_block"]
        if k >= len(gen.shock_paths):
            raise R.ResultsError("shock_paths: the second run of the preprocessor does not give this block; run the .mod file "
                                 "itself, not an old JSON folder")
        e = gen.shock_paths[k]
        if e["text"] is None:
            raise R.ResultsError("shock_paths: the preprocessor wrote no function for the block")
        try:
            _, funcs = _ml.parse(e["text"])
        except _ml.ParseError as exc:
            raise R.ResultsError(f"shock_paths: cannot parse the generated {e['name']}.m: {exc}") from None
        m_ = re.fullmatch(r"dates\('([^']+)'\)", e["learnt_in"].strip())
        if m_:
            learnt = ("date", m_.group(1))
        else:
            try:
                learnt = ("num", int(float(e["learnt_in"])))
            except ValueError:
                raise R.ResultsError(f"shock_paths: unexpected learnt_in {e['learnt_in']!r} in the driver") from None
        if not hasattr(self, "_shock_paths"):
            self._shock_paths = []
        if st.get("overwrite"):                        # only the block learnt in the same period
            self._shock_paths = [e_ for e_ in self._shock_paths if e_["learnt_in"] != learnt]
        self._shock_paths.append({"learnt_in": learnt, "name": e["name"], "funcs": funcs,
                                  "contains_date": e["contains_date"], "contains_endval": e["contains_endval"]})

    def _call_shock_path(self, e, args):
        fn = e["funcs"][e["name"]] if e["name"] in e["funcs"] else next(iter(e["funcs"].values()))
        return self.I.call_user(fn, e["funcs"], args, 1)[0]

    def _pf_shock_paths(self, x, T, first_date):
        """The end of make_ex_.m: ``oo_.exo_simul`` with the paths of the shock_paths blocks (all learnt in period 1); an ``end`` period
        gives the terminal exogenous steady state."""
        R = _R()
        m = self.model
        nx, lag = m.n_exo, int(m.info["maximum_lag"])
        endval = any(e["contains_endval"] for e in self._shock_paths)
        n = T + int(endval)
        paths = np.asarray(x, float)[lag:lag + n].T.copy()
        if paths.shape[1] != n:
            raise R.ResultsError(f"perfect_foresight_setup: shock_paths: index (_,{lag + n}): out of bound {len(x)}")
        first = np.zeros((0, 0)) if first_date is None else _ml._make_dates([str(first_date)])
        try:
            for e in self._shock_paths:
                if e["learnt_in"] != ("num", 1):
                    raise MatlabError("assert (M_.shock_paths (i).learnt_in == 1) failed")
                for p in range(1, T + int(e["contains_endval"]) + 1):
                    out = self._call_shock_path(e, [R.mat(paths), _F(float(p)), _F(float(T)), first, self.M_, self.oo_])
                    paths = np.asarray(farr(out), float).reshape(nx, n, order="F")
        except (MatlabError, Unsupported) as exc:
            raise R.ResultsError(f"perfect_foresight_setup: shock_paths: {exc}") from None
        x = np.array(x, float)
        x[lag:lag + T] = paths[:, :T].T
        if endval:
            self.set_oo("exo_steady_state", R.col(paths[:, T]))
            x[lag + T:] = paths[:, T]
        return x

    def _pfwee_shock_paths(self, T, first_date):
        """The ``else`` branch of perfect_foresight_with_expectation_errors_setup.m (shock_paths blocks): ``(shocks_info
        [exo, real time, information time], terminal_info [exo, information time])``."""
        from .dates import Date
        R = _R()
        m = self.model
        sps = self._shock_paths
        if first_date is None and any(e["contains_date"] or e["learnt_in"][0] == "date" for e in sps):
            raise R.ResultsError("perfect_foresight_with_expectations_error_setup: at least one periods statement, or "
                                 "learnt_in option, or learnt_in() namespace in shock_paths block is specified using a date "
                                 "but neither first_simulation_period nor last_simulation_period option was passed")
        nx = m.n_exo
        xss = np.asarray(farr(self.oo_["exo_steady_state"]), float).reshape(-1, 1)
        if xss.shape[0] != nx:
            xss = np.zeros((nx, 1))
        first = np.zeros((0, 0)) if first_date is None else _ml._make_dates([str(first_date)])
        paths = np.full((nx, T + 1, T), np.nan)
        base = self.I.base
        try:
            for ip in range(1, T + 1):
                paths[:, :, ip - 1] = np.repeat(xss, T + 1, axis=1) if ip == 1 else paths[:, :, ip - 2]
                idx = [i for i, e in enumerate(sps) if e["learnt_in"] == ("num", ip)]
                if first_date is not None:
                    idx += [i for i, e in enumerate(sps)
                            if e["learnt_in"][0] == "date" and Date.parse(e["learnt_in"][1]) == first_date + ip - 1]
                for i in idx:
                    e = sps[i]
                    for p in range(ip, T + int(e["contains_endval"]) + 1):
                        out = self._call_shock_path(e, [paths.copy(), _F(float(p)), _F(float(T)), first, self.M_, self.oo_])
                        paths = np.asarray(out, float).reshape(nx, T + 1, T, order="F") if np.ndim(out) != 3 else np.asarray(out, float)
        except (MatlabError, Unsupported) as exc:
            raise R.ResultsError(f"perfect_foresight_with_expectation_errors_setup: shock_paths: {exc}") from None
        return paths[:, :T, :].copy(), paths[:, T, :].reshape(nx, T).copy()
