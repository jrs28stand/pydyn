# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 1996-2026 Dynare Team,
# https://www.dynare.org), modified in 2026: the writeOutput functions of preprocessor/src/ComputingTasks.cc and
# preprocessor/src/Shocks.cc for the statements listed below.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""What the declarative blocks of an estimation leave behind, as Dynare's driver builds it statement by statement.

The driver runs each block when it reaches it: the numbers of ``estimated_params`` (``estim_params_``),
``estimated_params_init``, ``estimated_params_bounds`` and ``heteroskedastic_shocks``
(``M_.heteroskedastic_shocks.Qvalue_orig``, ``Qscale_orig``) are evaluated there, once, with the parameters and MATLAB
variables of that moment, and a command sees the blocks above it only.  ``observation_trends`` (``options_.trend_coeffs``) and
``filter_initial_state`` (``M_.filter_initial_state``) store the text of the expressions, which the likelihood evaluates at its
own parameters.  The options of the ``data`` command go to ``options_.dataset``, one field at a time.

:class:`Declared` is that state.  ``Model.declared`` holds it, ``Model._exec_statement`` feeds it, and every reader (estimation,
smoother, identification, forecasts) takes it from there, not from the list of the file's statements.
"""
import warnings

from .dynare_bugs import dynare_bug


class DeclaredError(ValueError):
    """The driver stops at the statement."""


#: statements kept in ``Declared.statements`` for readers that need the block itself
_KEPT = {"shock_groups", "init2shocks", "observation_trends", "filter_initial_state", "heteroskedastic_shocks", "estimation_data",
         "set_time"}
_NUMBERS = ("init_val", "lower_bound", "upper_bound", "mean", "std", "p3", "p4", "jscale")


def _key(e):
    if "param" in e:
        return ("param", e["param"])
    if "var" in e:
        return ("var", e["var"])
    return ("corr", frozenset((e["var1"], e["var2"])))


def _label(e):
    if "param" in e:
        return f"parameter {e['param']}"
    if "var" in e:
        return f"standard deviation of {e['var']}"
    return f"correlation between {e['var1']} and {e['var2']}"


def _upper(s):
    return s[0].upper() + s[1:]


class Declared:
    def __init__(self, model):
        self.model = model
        #: rows of estim_params_: the preprocessor's entries with their numbers evaluated
        self.estimated = []
        self.has_estimated = False              # an estimated_params block has run (estim_params_ is a struct)
        self.use_calibration = False            # options_.use_calibration_initialization
        # observation_trends: the entries of the last block, and Dynare's options_.trend_coeffs, which keeps those of all blocks
        self._trends_last = self._trends_all = None
        self.initial_state = None               # M_.filter_initial_state: the entries of the last block
        self.het_values, self.het_scales = [], []       # Qvalue_orig, Qscale_orig: (exo index, period 1, period 2, value)
        self.dataset = {}                       # options_.dataset
        #: name of a dseries of the MATLAB workspace -> data file holding it (set by pydyn.dynare's session)
        self.series_file = None
        self.statements = []

    @property
    def trends(self):
        """{observed variable: expression} of the ``observation_trends`` slopes a command uses (None: no block)."""
        if self._trends_all is None or set(self._trends_all) == set(self._trends_last):
            return self._trends_last
        if dynare_bug("observation-trends-not-reset", getattr(self.model, "_replicate_dynare_bugs", False)):
            return self._trends_all
        return self._trends_last

    # ------------------------------------------------------------------ the statements
    def execute(self, st):
        kind = st["statementName"]
        if kind in _KEPT:
            self.statements.append(st)
        fn = getattr(self, "_" + kind, None) if kind in _HANDLED else None
        if fn is not None:
            fn(st)

    def of_kind(self, *kinds):
        """The statements of these kinds that have run so far, in order."""
        return [st for st in self.statements if st.get("statementName") in kinds]

    def data_options(self):
        """``options_.dataset`` for makedataset.m, its ``series`` (read from the workspace when the data are needed) as a file."""
        d = dict(self.dataset)
        name = d.pop("series", None)
        if name and not d.get("file"):
            if self.series_file is None:
                raise NotImplementedError("data(series=...) is not supported by the plain pydyn.Model API: use a .m, .mat or .csv file")
            d["file"] = self.series_file(name)
        return d

    def _number(self, s):
        if not isinstance(s, str):
            return float(s)
        if s == "NaN":
            return float("nan")
        return float(self.model._value(s))

    def _find(self, e):
        k = _key(e)
        return next((o for o in self.estimated if _key(o) == k), None)

    def _estimated_params(self, st):
        """``estim_params_.<group> = [estim_params_.<group>; ...]``, with the driver's error for a repeated entry."""
        for e in st.get("params", []):
            if e.get("type") == "skewness":      # `skew <shock>, ...;`: estim_params_.skew_exo (the skewed Kalman filter)
                raise NotImplementedError(
                    f"estimated_params: skew {e.get('var')} (estim_params_.skew_exo, the skewness of a shock estimated with the "
                    "skewed Kalman filter) is not supported; pydyn would otherwise read it as a standard deviation")
        if st.get("overwrite"):
            self.estimated = []
        self.has_estimated = True
        for e in st.get("params", []):
            if self._find(e) is not None:
                raise DeclaredError(f"{_upper(_label(e) if 'param' in e else 'the ' + _label(e))} has been specified twice in two "
                                    "concatenated 'estimated_params' blocks. Depending on your intention, you may want to use "
                                    "the 'overwrite' option or an 'estimated_params_remove' block.")
            self.estimated.append({**e, **{k: self._number(e[k]) for k in _NUMBERS if k in e}})

    def _need_estimated(self, kind, st):
        if not self.has_estimated and st.get("params"):
            raise DeclaredError(f"{kind}: there is no estimated_params block before it (Dynare's estim_params_ is empty)")

    def _estimated_params_init(self, st):
        self.use_calibration = self.use_calibration or bool(st.get("use_calibration_initialization") or st.get("use_calibration"))
        self._need_estimated("estimated_params_init", st)
        for e in st.get("params", []):
            row = self._find(e)
            if row is None:
                warnings.warn(f"The {_label(e)} is not estimated (the value provided in estimated_params_init is not used).",
                              stacklevel=2)
            else:
                row["init_val"] = self._number(e["init_val"])

    def _estimated_params_bounds(self, st):
        self._need_estimated("estimated_params_bounds", st)
        for e in st.get("params", []):
            row = self._find(e)                         # the driver assigns to an empty index: nothing happens
            if row is not None:
                row["lower_bound"], row["upper_bound"] = self._number(e["lower_bound"]), self._number(e["upper_bound"])

    def _estimated_params_remove(self, st):
        self._need_estimated("estimated_params_remove", st)
        for e in st.get("params", []):
            row = self._find(e)
            if row is None:
                raise DeclaredError(f"estimated_params_remove: the {_label(e)} is not estimated.")
            self.estimated.remove(row)

    def _observation_trends(self, st):
        # the driver empties options_.trend_coeff, not options_.trend_coeffs: in Dynare a second block adds to the first
        tr = st.get("trends", st.get("vals", {}))
        tr = {d.get("var", d.get("name")): d.get("trend", d.get("value")) for d in tr} if isinstance(tr, list) else dict(tr)
        self._trends_last = tr
        self._trends_all = {**(self._trends_all or {}), **tr}

    def _filter_initial_state(self, st):
        self.initial_state = list(st.get("states", []))

    def _heteroskedastic_shocks(self, st):
        from .dates import Date, is_date_value
        m = self.model
        if st.get("overwrite"):
            self.het_values, self.het_scales = [], []
        for key, sub, out in (("shocks_values", "values", self.het_values), ("shocks_scales", "scales", self.het_scales)):
            for d in st.get(key, []):
                if d["var"] not in m._ix:
                    raise DeclaredError(f"heteroskedastic_shocks: {d['var']} is not a stochastic shock")
                for v in d[sub]:
                    p1, p2 = (Date.parse(x) if is_date_value(x) else int(x) for x in (v["period1"], v["period2"]))
                    out.append((m._ix[d["var"]], p1, p2, self._number(v["value"])))

    def _estimation_data(self, st):
        self.dataset.update(st.get("options") or {})


_HANDLED = {"estimated_params", "estimated_params_init", "estimated_params_bounds", "estimated_params_remove", "observation_trends",
            "filter_initial_state", "heteroskedastic_shocks", "estimation_data"}
