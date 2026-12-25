# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# The statements follow Heterogeneity*Statement::writeOutput in preprocessor/src/ComputingTasks.cc of Dynare 7.2
# (Copyright (C) 2003-2026 Dynare Team, GPL-3.0-or-later).
"""The commands ``heterogeneity_*`` in :func:`pydyn.dynare`.  This module only translates them; the work is done by the optional package
:mod:`pydyn.heterogeneity`, imported when the first of them runs (docs/HETEROGENEITY.md)."""
from __future__ import annotations

import sys

import numpy as np

from . import matlab as _ml
from .matlab import MatlabError, Struct

#: the functions of the package that MATLAB lines may call
HET_FUNCTIONS = ("heterogeneity.load_steady_state", "heterogeneity.compute_steady_state", "heterogeneity.solve",
                 "heterogeneity.check_steady_state_input", "heterogeneity.simulate", "heterogeneity.simulate_irfs",
                 "heterogeneity.simulate_stochastic_shocks", "heterogeneity.simulate_news_shocks", "heterogeneity.plot_irfs",
                 "heterogeneity.plot_simulation", "rouwenhorst", "find_bracket_linear_weight")


class HeterogeneityMixin:
    def _functions_het(self):
        def make(name):
            def run(args, nargout):
                from .heterogeneity.host import FUNCTIONS
                return FUNCTIONS[name](self, args, nargout)
            return run
        return {n: make(n) for n in HET_FUNCTIONS}

    def het_declare(self):
        if self.model.heterogeneous:
            from .heterogeneity.host import declare
            declare(self)

    def het_warning(self, text):
        from .heterogeneity.host import warner
        warner(self)(text)

    @staticmethod
    def het_print(text):
        sys.stdout.write(text)

    # ------------------------------------------------------------------ statements
    def _het_steady(self, st, run, given=None):
        self.write_options({"heterogeneity." + k: v for k, v in (st.get("options") or {}).items()})
        self.set_oo("heterogeneity", Struct())
        return run(self, self.M_, self.options_["heterogeneity"], given)

    def st_heterogeneity_load_steady_state(self, st, given=None):
        from .heterogeneity.host import do_load
        self.set_oo("heterogeneity", self._het_steady(st, do_load, given))

    def st_heterogeneity_compute_steady_state(self, st, given=None):
        from .heterogeneity.host import do_compute
        fields, params = self._het_steady(st, do_compute, given)
        self.set_oo("heterogeneity", fields)
        self.set_M("params", params)
        self.model.params[:] = np.ravel(params)

    def st_heterogeneity_solve(self, st):
        from .heterogeneity.host import do_solve
        self.write_options({"heterogeneity.solve." + k: v for k, v in (st.get("options") or {}).items()})
        het = self.oo_.get("heterogeneity")
        if not isinstance(het, Struct):
            raise MatlabError("invalid use of undefined value (run heterogeneity_load_steady_state or heterogeneity_compute_steady_state first)")
        self.set_oo("heterogeneity.dr", do_solve(self, self.M_, self.options_["heterogeneity"]["solve"], het))

    def st_heterogeneity_simulate(self, st):
        from .heterogeneity.simulate import simulate
        self.write_options(st.get("options"))
        self._pull_options()
        simulate(self, [str(v) for v in st.get("symbol_list") or []])

    # ------------------------------------------------------------------ Python
    def _het_run(self, kind, options, prefix="", **extra):
        from .option_policy import check_statement
        from .results import ResultsError
        opts = {self._HET_NAMES.get(kind, {}).get(k, k): v for k, v in options.items()}
        why = check_statement(kind, opts)
        if why:
            raise ResultsError(why)
        self.pull()
        self._guard(lambda: getattr(self, "st_" + kind)(dict(statementName=kind, options=opts, **{k: v for k, v in extra.items() if k != "given"}),
                                                       **({"given": extra["given"]} if "given" in extra else {})))
        self.push()
        return self

    #: names of the manual -> fields of options_.heterogeneity, where they differ
    _HET_NAMES = {k: {"filename": "steady_state_file_name", "variable": "steady_state_variable_name", "tolf": "check.tolf",
                      **{f"{g}_{o}": f"{g}.{o}" for g, os in (
                          ("forward", ("max_iter", "tol", "check_every", "verbosity")),
                          ("time_iteration", ("max_iter", "tol", "learning_rate", "early_stopping", "verbosity", "solver_tolf", "solver_tolx",
                                              "solver_factor", "solver_max_iter", "solver_stop_on_error")),
                          ("calibration", ("tolf", "max_iter", "verbosity", "target_equations"))) for o in os}}
                  for k in ("heterogeneity_load_steady_state", "heterogeneity_compute_steady_state")}

    @staticmethod
    def _het_struct(d):
        """A steady state given as nested dicts of numpy arrays, as the MATLAB struct."""
        if isinstance(d, dict):
            return Struct((str(k), HeterogeneityMixin._het_struct(v)) for k, v in d.items())
        if isinstance(d, (list, tuple)) and all(isinstance(x, str) for x in d):
            return _ml.Cell(list(d), (1, len(d)))
        if isinstance(d, (str, _ml.Cell)) or hasattr(d, "obj_kind"):
            return d
        a = np.asarray(d, float)
        return _ml.ret(np.asfortranarray(a if a.ndim != 1 else a.reshape(-1, 1))) if a.ndim else np.float64(a)

    def heterogeneity_load_steady_state(self, steady_state=None, **options):
        """The command of that name.  ``steady_state``: the structure of the manual as nested dicts of arrays, instead of ``filename``."""
        extra = {} if steady_state is None else {"given": self._het_struct(steady_state)}
        return self._het_run("heterogeneity_load_steady_state", options, **extra)

    def heterogeneity_compute_steady_state(self, steady_state=None, **options):
        """The command of that name, with the options of the manual; ``steady_state`` as for :meth:`heterogeneity_load_steady_state`."""
        extra = {} if steady_state is None else {"given": self._het_struct(steady_state)}
        return self._het_run("heterogeneity_compute_steady_state", options, **extra)

    def heterogeneity_solve(self, **options):
        """The command of that name (option ``truncation_horizon``)."""
        return self._het_run("heterogeneity_solve", options)

    def heterogeneity_simulate(self, *variables, **options):
        """The command of that name: ``heterogeneity_simulate("Y", "K", irf=60)``."""
        return self._het_run("heterogeneity_simulate", options, symbol_list=list(variables))
