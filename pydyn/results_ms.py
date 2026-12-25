# This file is part of pydyn.
#
# The MATLAB lines of declare_ms follow MarkovSwitchingStatement, SvarStatement and SvarIdentificationStatement::writeOutput in
# preprocessor/src/ComputingTasks.cc of Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The statements and functions of the Markov-switching SBVAR toolbox in :func:`pydyn.dynare`.  This module only translates them; the toolbox
itself, the optional package :mod:`pydyn.ms_sbvar`, is imported when the first of them runs (docs/MS_SBVAR.md)."""
from __future__ import annotations

from . import matlab as _ml
from .matlab import MatlabError, Struct

#: statement in the preprocessor's JSON -> m-file
MS_COMMANDS = {"ms_sbvar_estimation": "ms_estimation", "ms_sbvar_simulation": "ms_simulation", "ms_sbvar_compute_mdd": "ms_compute_mdd",
               "ms_sbvar_compute_probabilities": "ms_compute_probabilities", "ms_sbvar_irf": "ms_irf", "ms_sbvar_forecast": "ms_forecast",
               "ms_sbvar_variance_decomposition": "ms_variance_decomposition"}


def _number(v):
    return repr(v) if not isinstance(v, str) else v


def markov_lines(o):
    """``markov_switching(...)``."""
    c, d = int(o["ms.chain"]), o["ms.duration"]
    many = isinstance(d, list)
    out = ["options_.ms.duration = " + ("[" + ", ".join(map(_number, d)) + "]" if many else _number(d)) + ";"]
    for i in range(1, int(o["ms.number_of_regimes"]) + 1):
        out.append(f"options_.ms.ms_chain({c}).regime({i}).duration = options_.ms.duration" + (f"({i})" if many else "") + ";")
    rows = {(int(r[0]), int(r[1])): r[2] for r in o.get("ms.restrictions") or []}
    for k, ((a, b), p) in enumerate(sorted(rows.items()), 1):
        out.append(f"options_.ms.ms_chain({c}).restrictions({k}) = {{[{a}, {b}, {_number(p)}]}};")
    return out


def svar_lines(o):
    """``svar(...)``."""
    what = next(o[k] for k in ("ms.coefficients", "ms.variances", "ms.constants") if k in o)
    eq = o.get("ms.equations")
    value = "'ALL'" if not eq else str(int(eq[0])) if len(eq) == 1 else "[" + "".join(f"{int(e)};" for e in eq) + "]"
    return [f"options_.ms.ms_chain({int(o['ms.chain'])}).{what}.equations = {value};"]


def identification_lines(st, names):
    """``svar_identification; ... end;``: the driver's own lines; without them (the full run of the preprocessor failed) from the JSON, which has
    the restrictions without their lags.  ``names``: the endogenous variables in declaration order."""
    if st.get("driver_lines"):
        return list(st["driver_lines"])
    out = [f"options_.ms.{k}=1;" for k in ("upper_cholesky", "lower_cholesky", "constants_exclusion") if st.get(k)]
    if not st.get("upper_cholesky") and not st.get("lower_cholesky"):
        if int(st.get("nlags", 0)):
            raise MatlabError("svar_identification: the lags of the restrictions could not be read (Dynare's preprocessor leaves them out of its "
                              "JSON output, and its full run failed)")
        out += [f"options_.ms.{k} = cell({len(names)},1);" for k in ("Qi", "Ri")]
        out += [f"options_.ms.Qi{{{int(r['equation_number'])}}}({int(r['restriction_number'])}, {names.index(r['variable']) + 1}) = {r['expression']};"
                for r in st.get("restrictions") or []] + ["options_.ms.nlags = 0;"]
    return out


class MsSbvarMixin:
    def _toolbox_ms(self):
        from .ms_sbvar.commands import Toolbox
        return Toolbox(self)

    def _run_lines(self, lines):
        body, _ = _ml.parse(["\n".join(lines) + "\n"])
        self.I.exec_block(body, self.I.base)

    # ------------------------------------------------------------------ declarations
    def st_markov_switching(self, st):
        self._run_lines(markov_lines(st["options"]))

    def st_svar(self, st):
        self._run_lines(svar_lines(st["options"]))

    def st_svar_identification(self, st):
        self._run_lines(identification_lines(st, list(self.model.endo_names)))

    # ------------------------------------------------------------------ commands
    def _st_ms(self, st):
        box, opts = self._toolbox_ms(), st.get("options") or {}
        if st.get("initialize", True):
            box.initialize()
            if st["statementName"] == "ms_sbvar_estimation":
                self.set_options("datafile", "")
        self.write_options(opts)
        if st["statementName"] == "ms_sbvar_simulation" and ("ms.mh_replic" in opts or "ms.thinning_factor" in opts) and "ms.drop" not in opts:
            box.put("drop", _ml._F(0.1 * box.number("mh_replic") * box.number("thinning_factor")))
        self._ms_command(MS_COMMANDS[st["statementName"]], [str(v) for v in st.get("symbol_list") or []])

    def _ms_command(self, name, varlist=()):
        box = self._toolbox_ms()
        box.ms_irf(varlist) if name == "ms_irf" else getattr(box, name)()

    def st_sbvar(self, st):
        self.write_options(st.get("options"))
        self._toolbox_ms().sbvar()

    def st_svar_global_identification(self, st):
        self._toolbox_ms().global_identification()

    # ------------------------------------------------------------------ Python
    def ms_command(self, name, varlist=(), **options):
        """One of Dynare's commands ``ms_estimation``, ``ms_simulation``, ``ms_compute_mdd``, ``ms_compute_probabilities``, ``ms_irf``,
        ``ms_forecast``, ``ms_variance_decomposition`` with the options of ``options_.ms`` by name (``datafile``, ``xls_sheet``, ``xls_range``
        too); as in a .mod file, the options not given take Dynare's defaults."""
        kind = {v: k for k, v in MS_COMMANDS.items()}.get(name)
        if kind is None:
            raise ValueError(f"{name} is not a command of the MS-SBVAR toolbox")
        top = ("datafile", "xls_sheet", "xls_range")
        opts = {k if k in top else "ms." + MS_NAMES.get(k, k): v for k, v in options.items()}
        self._ms_checked(kind, opts)
        self.run_command({"statementName": kind, "options": opts, "symbol_list": list(varlist)})
        return self

    def sbvar(self, **options):
        """The command ``sbvar(...)``: returns what it computes (``vlogY`` ...) as a dict."""
        top = ("datafile", "forecast")
        opts = {k if k in top else "ms." + MS_NAMES.get(k, k): v for k, v in options.items()}
        self._ms_checked("sbvar", opts)
        self.run_command({"statementName": "sbvar", "options": opts})
        return self.sbvar_result

    @staticmethod
    def _ms_checked(kind, opts):
        from .option_policy import check_statement
        from .results import ResultsError
        why = check_statement(kind, opts)
        if why:
            raise ResultsError(why)

    # ------------------------------------------------------------------ MATLAB lines
    def _functions_ms(self):
        def command(name):
            def f(args, nargout):
                k = 1 if name == "ms_irf" else 0
                if len(args) != 3 + k or nargout > 2 or not all(isinstance(a, Struct) for a in args[k:]):
                    raise MatlabError(f"Invalid call to {name}")
                varlist = _names(args[0]) if k else []
                with self._with_structs(M_=args[k], options_=args[k + 1], oo_=args[k + 2]):
                    self._ms_command(name, varlist)
                    out = [self.options_, self.oo_]
                return out[:max(nargout, 1)]
            return f

        def initialize(args, nargout):
            if len(args) != 2 or not all(isinstance(a, Struct) for a in args):
                raise MatlabError("Invalid call to initialize_ms_sbvar_options")
            with self._with_structs(M_=args[0], options_=args[1]):
                self._toolbox_ms().initialize()
                return [self.options_]

        def check(args, nargout):
            if len(args) != 1 or not isinstance(args[0], Struct) or nargout:
                raise MatlabError("Invalid call to svar_global_identification_check")
            with self._with_structs(options_=args[0]):
                self._toolbox_ms().global_identification()
            return []

        def sbvar(args, nargout):
            if len(args) != 2 or not all(isinstance(a, Struct) for a in args) or nargout:
                raise MatlabError("Invalid call to sbvar")
            with self._with_structs(M_=args[0], options_=args[1]):
                self._toolbox_ms().sbvar()
            return []

        def flat(args, nargout):
            from .ms_sbvar.commands import load_flat_file
            if len(args) != 1 or not isinstance(args[0], str):
                raise MatlabError("Invalid call to load_flat_file")
            d = load_flat_file(args[0], self.model.json_dir.parents[2])
            return [_ml.ret(d[k]) for k in ("Q", "A0", "Aplus", "Zeta")][:max(nargout, 1)]
        return {**{n: command(n) for n in MS_COMMANDS.values()}, "initialize_ms_sbvar_options": initialize,
                "svar_global_identification_check": check, "sbvar": sbvar, "load_flat_file": flat}


def _stored(self, st):
    """The priors and options by statement (``alpha.prior(shape = ...)``, ``std(e).options(init = 3)`` ...), made for an estimation of
    Markov-switching DSGE models that Dynare 7.2 does not have: its driver writes them to ``estimation_info``, which no command reads."""
    from .options import warn_once
    warn_once(self.model, "the statements name.prior(...), name.options(...) and subsamples have no effect in Dynare 7.2 (it stores them in "
                          "estimation_info, which no command reads), nor in pydyn, which does not fill estimation_info; priors for "
                          "estimation go into the estimated_params block", stacklevel=2)


for _k in ("prior", "std_prior", "corr_prior", "joint_prior", "options", "std_options", "corr_options", "subsamples", "prior_equal", "options_equal",
           "subsamples_equal"):
    setattr(MsSbvarMixin, "st_" + _k, _stored)
for _k in MS_COMMANDS:
    setattr(MsSbvarMixin, "st_" + _k, MsSbvarMixin._st_ms)

#: names of the manual -> fields of options_.ms, where they differ
MS_NAMES = {"error_band_percentiles": "percentiles", "data_obs_nbr": "forecast_data_obs", "real_time_smoothed": "real_time_smoothed_probabilities",
            "free_parameters": "free_parameters"}


def _names(v):
    if isinstance(v, str):
        return [v]
    items = getattr(v, "items", None)
    return [str(x) for x in items] if isinstance(items, list) else []
