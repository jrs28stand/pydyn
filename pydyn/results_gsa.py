# This file is part of pydyn.
#
# It follows matlab/+gsa/*.m of Dynare 7.2 (Copyright (C) 2012-2016 European Commission, Copyright (C) 2012-2025 Dynare Team,
# GPL-3.0-or-later; written by Marco Ratto, Joint Research Centre), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The ``sensitivity`` command and the ``irf_calibration`` / ``moment_calibration`` blocks of :func:`pydyn.dynare`.

================================  ===================================================================================
here (methods of ``GsaRun``)      m-file (``matlab/+gsa``)
================================  ===================================================================================
``run``                           ``run.m``
``stability_mapping``             ``stability_mapping.m``
``mcf_analysis``                  ``monte_carlo_filtering_analysis.m`` (with ``stability_mapping_univariate.m``)
``bivariate``                     ``stability_mapping_bivariate.m`` (without its figure, which no caller asks for)
``scatter_mcf``                   ``scatter_mcf.m``
``scatter_plots``                 ``scatter_analysis.m``, ``scatter_plots.m``
``map_calibration``               ``map_calibration.m``
``map_identification``            ``map_identification.m``, ``monte_carlo_moments.m``, ``th_moments.m``, ``set_shocks_param.m``
``reduced_form_mapping``          ``reduced_form_mapping.m`` with ``threshold_redform`` (Monte Carlo filtering)
``reduced_form_screening``        ``reduced_form_screening.m``
``monte_carlo_filtering``         ``monte_carlo_filtering.m`` (RMSE analysis)
``posterior_statistics_gsa``      ``prior_posterior_statistics.m``, type ``gsa``
``glue``                          the last block of ``run.m``
================================  ===================================================================================

The numerical functions are in :mod:`pydyn.gsa`; the methods in :mod:`pydyn.gsa_stability`, :mod:`pydyn.gsa_mapping` and
:mod:`pydyn.gsa_rmse`.  ``gsa.run`` returns nothing and changes none of ``M_``, ``oo_`` and ``options_``: the
results are the files under ``<dname>/gsa`` (``gsa/screen`` with ``morris=1``), the printed tables, the figures and, with
``options_.TeX``, the LaTeX tables and eps-loaders.  See docs/GSA.md for the options and the differences."""
from __future__ import annotations

import math
import warnings

import numpy as np

from . import gsa as _g
from .gsa_mapping import MappingMixin
from .gsa_rmse import RmseMixin
from .gsa_stability import StabilityMixin
from .matlab import Cell, MatlabError, Struct, Unsupported, farr, _F
from .mh_files import MHStore
from .perturbation import dr_ordering

#: options read by gsa.run that the grammar of ``sensitivity`` does not have: only MATLAB lines that call gsa.run can set them
MATLAB_ONLY = ("trans_ident", "glue")


def _R():
    from . import results
    return results


def _num2str(x, prec=None):
    """``num2str(x)`` / ``num2str(x, prec)`` of a real scalar."""
    from .results_prior import _num2str as f
    x = float(x)
    if prec is None or not math.isfinite(x):
        return f(x)
    return (f"%.{int(prec)}g" % x).strip()


def _num2str_row(v):
    """``num2str`` of a row vector (Octave 8.4)."""
    v = np.asarray(v, float).ravel()
    if v.size == 1:
        return _num2str(v[0])
    fin = v[np.isfinite(v)]
    if np.all(v == np.floor(v)):
        ndgt = math.floor(math.log10(np.max(np.abs(fin)))) if fin.size and np.max(np.abs(fin)) > 0 else 0
        ndgt = max(ndgt + (4 if np.any(v < 0) else 3), 5)
        ndgt = min(ndgt, 16)
        txt = "".join(f"%{ndgt}d" % int(x) if math.isfinite(x) else ("NaN" if x != x else "Inf" if x > 0 else "-Inf").rjust(ndgt) for x in v)
    else:
        m = np.max(np.abs(fin)) if fin.size else 0
        ndgt = math.floor(math.log10(m)) if m > 0 else 0
        ndgt = min(max(ndgt + 5, 5), 16)
        width = ndgt + 7 + int(np.any(v < 0))
        txt = "".join((f"%{width}.{ndgt}g" % x) if math.isfinite(x) else ("NaN" if x != x else "Inf" if x > 0 else "-Inf").rjust(width) for x in v)
    return txt.strip()


def _col(x):
    return np.asarray(x).reshape(-1, 1)


def _row(x):
    a = np.asarray(x, float).reshape(1, -1)
    return a


def _names_cell(names):
    out = np.empty((len(names), 1), dtype=object)
    for i, n in enumerate(names):
        out[i, 0] = str(n)
    return out


class GsaMixin:
    """The statements and functions of the toolbox."""

    # ------------------------------------------------------------------ irf_calibration, moment_calibration
    def _declare_calibration(self, st):
        """IrfCalibration::writeOutput / MomentCalibration::writeOutput (Shocks.cc)."""
        spec = self.model.endogenous_restrictions
        key = "irf" if st["statementName"] == "irf_calibration" else "moment"
        self.leave_options("endogenous_prior_restrictions." + key, self._restrictions_cell(spec[key]))
        self.__dict__["_restrictions_seen"] = None

    @staticmethod
    def _restrictions_cell(rows):
        R = _R()
        cols = [[a for a, _, _, _ in rows], [b for _, b, _, _ in rows], [R.row(p) for _, _, p, _ in rows], [R.row(q) for _, _, _, q in rows]]
        return Cell([x for c in cols for x in c], (len(rows), 4)) if rows else Cell([], (0, 0))

    def _pull_restrictions(self):
        """``options_.endogenous_prior_restrictions`` and ``options_.relative_irf`` as they stand now, for the model."""
        from .results import struct_get
        o = self.options_
        kept = self.__dict__.get("_restrictions_seen")
        now = [struct_get(o, "endogenous_prior_restrictions.irf"), struct_get(o, "endogenous_prior_restrictions.moment"),
               bool(self.opt_flag("relative_irf"))]
        if kept is not None and all(a is b for a, b in zip(kept[:2], now[:2])) and kept[2] == now[2]:
            return
        self._restrictions_seen = now
        spec = {"relative_irf": now[2]}
        for key, c in zip(("irf", "moment"), now[:2]):
            rows = []
            if isinstance(c, Cell) and c.items:
                n = c.shape[0]
                if len(c.shape) != 2 or c.shape[1] != 4:
                    raise Unsupported("options_.endogenous_prior_restrictions." + key + " must be a cell array with four columns", "results")
                for i in range(n):
                    a, b, p, q = (c.items[i + n * k] for k in range(4))
                    rows.append((str(a), str(b), np.asarray(farr(p), float).ravel(), np.asarray(farr(q), float).ravel()))
            spec[key] = rows
        self.model.endogenous_restrictions = spec if spec["irf"] or spec["moment"] else None

    # ------------------------------------------------------------------ sensitivity
    def _functions_gsa(self):
        return {"gsa.run": self.fn_gsa_run, "gsa.smirnov_test": self.fn_gsa_smirnov_test,
                "endogenous_prior_restrictions": self.fn_refuse_restrictions}

    def fn_refuse_restrictions(self, args, nargout):
        raise Unsupported("endogenous_prior_restrictions: the function is not provided to MATLAB lines (the restrictions are applied in the "
                          "likelihood, the prior sampler and the sensitivity command)", "function")

    def fn_gsa_smirnov_test(self, args, nargout):
        """``[H, prob, d] = gsa.smirnov_test(x1, x2, alpha, iflag)``."""
        if not 2 <= len(args) <= 4:
            raise MatlabError("Invalid call to smirnov_test")
        a = [np.asarray(farr(x), float) for x in args]
        h, p, d = _g.smirnov_test(a[0], a[1], float(a[2].ravel()[0]) if len(a) > 2 else 0.05, int(a[3].ravel()[0]) if len(a) > 3 else 0)
        return [np.bool_(h), _F(p), _F(d)][:max(nargout, 1)]

    def st_sensitivity(self, st):
        """The driver's lines (SensitivityStatement::writeOutput): ``options_gsa = struct(); options_gsa.<option> = ...``,
        ``nodisplay``, ``nograph`` and ``graph_format`` also in ``options_``, then ``gsa.run(...)``."""
        R = _R()
        opts = dict(st.get("options") or {})
        self.write_options({k: opts[k] for k in ("nodisplay", "nograph", "graph_format") if k in opts})
        s = Struct()
        for k, v in opts.items():
            s = R.struct_set(s, k, R.option_value(v, k))
        self.vars["options_gsa"] = s
        self._gsa_run(s)

    def fn_gsa_run(self, args, nargout):
        """``gsa.run(M_, oo_, options_, bayestopt_, estim_params_, options_gsa)`` from MATLAB lines."""
        if nargout or len(args) != 6:
            raise MatlabError("Invalid call to run")
        if not all(isinstance(args[k], Struct) for k in (0, 1, 2, 5)):
            raise Unsupported("gsa.run(M_, oo_, options_, bayestopt_, estim_params_, options_gsa) needs structs", "function")
        self._check_gsa_fields(args[5])
        with self._with_structs(M_=args[0], oo_=args[1], options_=args[2]):
            self._gsa_run(args[5])
        return []

    def _check_gsa_fields(self, options_gsa):
        """The fields of a struct written in MATLAB lines: the command's options and the ones only gsa.run knows."""
        from . import option_policy
        for k in options_gsa:
            if k in _MATLAB_FIELDS or option_policy.classify("sensitivity", k) in ("honoured", "harmless"):
                continue
            if k in ("namendo_tex", "namexo_tex", "namlagendo_tex"):
                raise Unsupported(f"options_gsa.{k}: the TeX names are taken from the model", "function")
            self.warnings.append(f"gsa.run: options_gsa.{k} has no effect: no code of matlab/+gsa reads this field")

    def _gsa_run(self, options_gsa):
        R = _R()
        og = {}
        for k, v in options_gsa.items():
            og[k] = R.py_value(v) if not isinstance(v, Struct) else v
        from .estimation import EstimationError
        self.pull()
        with self._with_structs(options_=self.options_.clone()):
            self.set_global("options_", self.options_.clone())
            try:
                GsaRun(self, og).run()
            except EstimationError as exc:
                raise R.ResultsError(f"sensitivity: {exc}") from None
            except MatlabError as exc:
                raise R.ResultsError(f"sensitivity: {exc}", matlab_message=str(exc)) from None


class _Store(MHStore):
    """The folders of the toolbox under the sandbox rule of every file pydyn.dynare() writes; MAT-files stay in memory while the command
    runs, so ``save -append`` and the later ``load`` of the same file cost nothing."""

    who = "sensitivity"                                          # the command named in the messages

    def __init__(self, sess):
        super().__init__(sess)
        self.root = self.dir.parent                             # M_.dname
        self.kept = {}

    def _check(self, path, what):
        if not self.ledger.may_write(path):
            raise _R().ResultsError(f"{self.who}: {what}: {path.relative_to(self.base).as_posix()} exists and was not written by "
                                    "pydyn.dynare() (or was changed since); pydyn does not overwrite or delete it. Move it away, or run "
                                    "the .mod file in a folder where Dynare's old output is not present.")

    def save(self, path, variables):
        from .matio import savemat
        from .mh_files import _to_mat
        self._check(path, "save")
        path.parent.mkdir(parents=True, exist_ok=True)
        # appendmat=False: some m-files give save a name without extension, which Octave keeps as it is (MATLAB adds .mat)
        savemat(str(path), {k: _to_mat(v) for k, v in variables.items()}, appendmat=False, do_compression=False, oned_as="column",
                long_field_names=True)
        self.ledger.record(path)
        self.kept[path] = dict(variables)

    def _read(self, f, path):
        from scipy.io import loadmat
        try:
            return loadmat(f, squeeze_me=False, chars_as_strings=True, struct_as_record=True)
        except Exception as exc:                                  # noqa: BLE001 - whatever scipy says about the file
            raise _R().ResultsError(f"{self.who}: {path.name} cannot be read as a MAT-file ({exc})") from None

    def append(self, path, variables):
        self.save(path, {**self.load(path), **variables})

    def load(self, path, names=None):
        if path not in self.kept:
            found = next((p for p in (path, path.with_name(path.name + ".mat")) if p.is_file()), None)
            if found is None:
                raise MatlabError(f"load: unable to find file {path.relative_to(self.base).as_posix()}")
            from .mh_files import _to_py
            with open(found, "rb") as f:                         # by handle: scipy would add .mat to the name
                self.kept[path] = {k: _to_py(v) for k, v in self._read(f, path).items() if not k.startswith("__")}
        d = self.kept[path]
        return dict(d) if names is None else {k: d[k] for k in names if k in d}

    def clean(self, folder, pattern):
        """``delete([folder pattern])``: the files pydyn wrote (others are left alone)."""
        import fnmatch
        if not folder.is_dir():
            return
        for p in sorted(folder.iterdir()):
            if p.is_file() and fnmatch.fnmatchcase(p.name, pattern) and self.ledger.may_write(p):
                self.delete(p)
                self.kept.pop(p, None)


#: fields of options_gsa that the command has no option for; run.m fills or reads them
_MATLAB_FIELDS = {"glue", "irf_calibration", "moment_calibration", "trans_ident", "varobs_tex", "var_rmse_tex"}

class GsaRun(StabilityMixin, MappingMixin, RmseMixin):
    """One ``gsa.run``: ``res`` is the session, ``og`` the struct ``options_gsa`` as Python values."""

    def __init__(self, res, og):
        self.res, self.og, self.m = res, og, res.model
        self.replicate = bool(getattr(self.m, "_replicate_dynare_bugs", False))     # for dynare_bug()
        self.name = res.name
        self.store = _Store(res)
        self._no_gfx = type(res.gfx)(enabled=False)
        self.rng = res.rng
        order_var, state_var, self.counts = dr_ordering(self.m.lead_lag_incidence)
        self.order_var, self.state_var = np.asarray(order_var, int), np.asarray(state_var, int)
        self.has_moments = bool((self.m.endogenous_restrictions or {}).get("moment"))

    # ================================================================== options
    def default(self, **kw):
        """``set_default_option``: a field that is absent or empty gets the default."""
        for k, v in kw.items():
            old = self.og.get(k)
            if old is None or (isinstance(old, (list, str)) and len(old) == 0) or (isinstance(old, float) and old != old):
                self.og[k] = v

    def given(self, name):
        """``isfield(options_gsa, name) && options_gsa.name``."""
        v = self.og.get(name)
        return bool(v) if not isinstance(v, list) else bool(v) and all(v)

    def set_opt(self, name, value):
        """A field of the function's own copy of ``options_``."""
        self.res.set_options(name, _R().option_value(value, name) if value is not None else np.zeros((0, 0)))
        self.res.touched.add(name)

    def opt(self, name, default=None):
        return self.res.opt(name, default)

    @property
    def fig(self):
        return self.res.fig_on()

    @property
    def gfx(self):
        """What the figures are drawn on: under ``nograph`` (of the command or of the run) it takes the calls and does nothing."""
        return self.res.gfx if self.fig else self._no_gfx

    def _say_unused(self, given):
        """Options that are written and that this run does not read, or resets (as Dynare 7.2, which is silent): one message
        per reason.  ``given``: the fields of options_gsa before the defaults."""
        og = self.og
        morris, ident, rmse = og["morris"] == 1, bool(og["identification"]), bool(og["rmse"])
        redform = bool(og["redform"]) and bool(og["namendo"])
        flags = {"load_redform", "load_rmse", "load_stab", "lik_only", "logtrans_redform", "useautocorr", "rmse", "glue", "ppost",
                 "redform", "identification"}                  # 0 is what the run does anyway: nothing to say
        said = {}

        def unused(why, *names):
            for k in names:
                if k in given and not (k in flags and not np.any(given[k])) and not any(k in v for v in said.values()):
                    said.setdefault(why, []).append(k)

        if morris:
            why = "identification=1 runs the Morris screening (morris=1), which resets it" if ident else "morris=1 resets it"
            unused(why, *(k for k in ("rmse", "load_rmse", "ppost", "glue") if np.any(given.get(k, 0))),
                   *(k for k in ("pprior", "alpha2_stab", "pvalue_ks", "pvalue_corr", "redform")
                     if k in given and given[k] != og[k]))
        elif ident and np.any(given.get("redform", 0)):
            unused("identification=1 resets it", "redform")
        if not rmse:
            unused("read only with rmse=1", "lik_only", "load_rmse", "pfilt_rmse", "istart_rmse", "alpha_rmse", "alpha2_rmse",
                   "var_rmse")
        if not ident:
            unused("read only with identification=1", "load_ident_files", "useautocorr", "ar")
        if not morris:
            unused("read only with morris=1", "morris_ntra")
            if not ident:
                unused("read only with morris=1 or identification=1", "morris_nliv")
        else:
            unused("morris=1 takes the points of the Morris design", "Nsam", "ilptau")
        if og["ppost"]:
            unused("ppost=1 takes the draws of the posterior", "Nsam", "ilptau", "pprior", "prior_range", "load_stab")
        elif not og["stab"]:
            unused("stab=0 draws no sample", "Nsam", "ilptau")
        elif og["load_stab"]:
            unused("load_stab=1 loads the sample", "Nsam", "ilptau")
        if not og["redform"] or morris:
            unused("read only by the reduced-form mapping (redform=1, without morris=1)", "threshold_redform", "ksstat_redform",
                   "alpha2_redform", "load_redform", "logtrans_redform")
        else:
            unused("read only by the SS-ANOVA mapping, without threshold_redform", "logtrans_redform")
        if not redform:
            unused("read only with redform=1", "namendo", "namlagendo", "namexo")
            if not og["pprior"]:
                unused("this sample is not drawn from the prior ranges", "prior_range")
        if og["pprior"] and not og["neighborhood_width"]:
            unused("read only with pprior=0 or neighborhood_width", *(() if self._estimation_init else ("mode_file",)))
        if not rmse and self._estimation_init and not (ident and og["morris"] == 2):
            # dynare_estimation_init.m takes them (diffuse_filter, loglinear and prefilter also act there); no likelihood is computed
            unused("they concern the likelihood and the smoother, which only rmse=1 computes",
                   "datafile", "nobs", *(k for k in _INIT_OPTIONS if k not in ("loglinear", "prefilter", "diffuse_filter")
                                         and not (k == "lik_init" and given.get(k) == 3)))
        for why, names in said.items():
            self.res.warnings.append(f"sensitivity: {', '.join(names)}: no effect here ({why})")

    # ================================================================== run.m
    def run(self):
        res, og, R = self.res, self.og, _R()
        given = dict(og)
        if res.opt_flag("dsge_var"):
            raise MatlabError("Identification does not support DSGE-VARs at the current stage")
        if self.given("neighborhood_width"):
            if self.given("pprior"):
                raise MatlabError("sensitivity:: neighborhood_width is incompatible with prior sampling")
            if self.given("ppost"):
                raise MatlabError("sensitivity:: neighborhood_width is incompatible with posterior sampling")
        if og.get("morris") == 1:
            if self.given("ppost"):
                raise MatlabError("sensitivity:: Morris is incompatible with posterior sampling")
            if "pprior" in og and og["pprior"] == 0 and not self.given("neighborhood_width"):
                raise MatlabError("sensitivity:: Morris is incompatible with MC sampling with correlation matrix")
            if self.given("rmse"):
                raise MatlabError("sensitivity:: Morris is incompatible with rmse analysis")
            if ("alpha2_stab" in og and og["alpha2_stab"] < 1) or self.given("pvalue_ks") or self.given("pvalue_corr"):
                raise MatlabError("sensitivity:: Morris is incompatible with Monte Carlo filtering")
        self.default(datafile=None, rmse=0, useautocorr=0)
        spec = self.m.endogenous_restrictions or {}
        self.default(moment_calibration=spec.get("moment") or [], irf_calibration=spec.get("irf") or [])
        for k in ("nograph", "nodisplay", "graph_format", "mode_file"):
            if k in og:
                self.set_opt(k, og[k])
        if "mode_file" not in og and self.given("neighborhood_width"):
            self.set_opt("mode_file", None)
        if self.opt("order", 2) != 1:
            res.warnings.append("sensitivity: sensitivity does only support order=1, resetting to order=1.")
        self.set_opt("order", 1)
        self._setup()
        if not self.m.n_exo:
            raise MatlabError("sensitivity does not support having no varexo in the model. As a workaround you could define a dummy exogenous "
                              "variable.")
        self._first_solution()

        self.default(identification=0)
        if og["identification"]:
            og["redform"] = 0
            self.default(morris=1, trans_ident=0, load_ident_files=0, ar=1)
            self.set_opt("ar", og["ar"])
            if og["morris"] == 0:
                print("The option morris = 0 is no longer supported (Type I errors)")
                print("This option is reset at morris = 2 (local identification analysis).")
                og["morris"] = 2
        self.default(stab=1, pprior=1, prior_range=1, ppost=0, neighborhood_width=0, ilptau=1, morris=0, glue=0, morris_nliv=6, morris_ntra=20,
                     Nsam=2048, load_stab=0, alpha2_stab=0, pvalue_ks=0.001, pvalue_corr=1e-5)
        self.default(redform=0, load_redform=0, logtrans_redform=0, threshold_redform=[], ksstat_redform=0.001, alpha2_redform=1e-5, namendo=[],
                     namlagendo=[], namexo=[])
        endo = list(self.m.orig_endo_names)
        for k, full in (("namendo", endo), ("namexo", list(self.m.exo_names)), ("namlagendo", endo)):
            v = og[k]
            v = [v] if isinstance(v, str) else list(v)
            og[k] = list(full) if ":" in v else v
        self.default(load_rmse=0, lik_only=0, var_rmse=list(self.m.varobs), pfilt_rmse=0.1, istart_rmse=int(self.opt("presample", 0) or 0) + 1,
                     alpha_rmse=0.001, alpha2_rmse=1e-5)
        if isinstance(og["var_rmse"], str):
            og["var_rmse"] = [og["var_rmse"]]
        for v in og["var_rmse"]:
            if v not in self.m.endo_names:                       # M_.endo_names_tex{strmatch(...)} with an empty index
                raise MatlabError("some elements undefined in argument list" if v != ":" else
                                  "sensitivity: var_rmse=(:): Dynare 7.2 looks for a variable named ':' and stops")
        if og["neighborhood_width"]:
            og["pprior"] = og["ppost"] = 0
        if og["redform"] and og["neighborhood_width"] == 0 and not np.size(og["threshold_redform"]):
            og["pprior"], og["ppost"] = 1, 0
        if og["morris"] > 2:
            print("The option morris = 3 is no longer supported")
            print("the option is reset at morris = 1 .")
            og["morris"] = 1
        self.out = self.store.root / "gsa"
        if og["morris"] == 1:
            if not og["identification"]:
                og["redform"] = 1
            og["pprior"] = 0 if og["neighborhood_width"] else 1
            og.update(ppost=0, glue=0, rmse=0, load_rmse=0, alpha2_stab=1, pvalue_ks=0, pvalue_corr=0)
            self.out = self.out / "screen"
        self._say_unused(given)
        if (og["load_stab"] or og["load_rmse"] or og["load_redform"]) and og["pprior"]:
            path = self.sample_file()
            if not path.is_file():
                print(f"{self.rel(path)} not found!")
                print("You asked to load a non existent analysis")
                return
            self._check_saved_prior(path)
        x0 = None
        if og["stab"] and not og["ppost"]:
            x0 = self.stability_mapping()
            if x0 is None:
                print()
                print("Sensitivity computations stopped: no parameter set provided a unique solution")
                return
        if og["moment_calibration"] or og["irf_calibration"]:
            self.map_calibration()
        if og["identification"]:
            self.map_identification()
        if og["redform"] and og["namendo"]:
            if og["ppost"]:
                x = self.posterior_draws()
                ns = self.nshock
                self.store.save(self.out / f"{self.name}_mc.mat", {
                    "lpmat": x[:, ns:], "lpmat0": x[:, :ns], "istable": _row(np.arange(1, len(x) + 1)), "iunstable": np.zeros((0, 0)),
                    "iwrong": np.zeros((0, 0)), "iindeterm": np.zeros((0, 0))})
                og["load_stab"] = 1
                self.stability_mapping()
            if og["morris"] == 1:
                self.reduced_form_screening()
            else:
                if not np.size(og["threshold_redform"]):
                    print('\nThe "SS-ANOVA-R: MATLAB Toolbox for the estimation of Smoothing Spline ANOVA models with Recursive algorithms" is '
                          "missing.")
                    print("To obtain it, go to:\n")
                    print("https://joint-research-centre.ec.europa.eu/system/files/2025-01/ss_anova_recurs.zip \n")
                    print("and follow the instructions there.")
                    print("After obtaining the files, you need to unpack them and set a MATLAB Path to those files.")
                    raise R.ResultsError("sensitivity: SS-ANOVA-R Toolbox missing! (the reduced-form mapping without threshold_redform uses this "
                                         "external MATLAB toolbox, which is not part of Dynare; pydyn has the mapping with threshold_redform and "
                                         "the screening with morris=1)", matlab_message="SS-ANOVA-R Toolbox missing!")
                self.reduced_form_mapping()
        if og["rmse"]:
            if not og["ppost"] and "logpo2" not in self.store.load(self.sample_file()):
                self.posterior_statistics_gsa()
                og["load_rmse"] = 0
            self.monte_carlo_filtering()
        if og["glue"]:
            self.glue()

    # ------------------------------------------------------------------ dynare_estimation_init.m with gsa_flag, set_prior.m, the bounds
    def _setup(self):
        res, og = self.res, self.og
        from .estimation import Estimation, EstimationError
        datafile = og["datafile"]
        first = getattr(res, "_est_ctx", None) is None and not getattr(res, "_bayestopt_ready", False)
        self._estimation_init = bool(datafile or first or og["rmse"])          # gsa/run.m runs dynare_estimation_init
        if self._estimation_init:
            if not datafile and og["rmse"]:
                print("The data file and all relevant estimation options ")
                print("[first_obs, nobs, presample, prefilter, loglinear, lik_init, kalman_algo, ...]")
                print("must be specified for RMSE analysis!")
                raise MatlabError("Sensitivity anaysis error!")
            if "nobs" in og:
                self.set_opt("nobs", og["nobs"])
            n = self.opt("nobs")
            if isinstance(n, list) and len(n) != 1:
                raise MatlabError("sensitivity does not support recursive estimation. Please specify nobs as a scalar, not a vector.")
            self.set_opt("datafile", datafile)
            for k in _INIT_OPTIONS:
                if k in og:
                    self.set_opt(k, og[k])
            self.set_opt("mode_compute", 0)
            self.set_opt("filtered_vars", True)
            self.set_opt("plot_priors", 0)
            if datafile:
                res.pull()
                res._estimation_order({}, "sensitivity")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est = Estimation(self.m)
                res._attach_prior_restrictions(est)
                self.set_opt("nobs", est.nobs)
            else:
                est = res._prior_estimation("sensitivity")
            self.set_opt("qz_criterium", float(est.options["qz_criterium"]))
            mode_file = self.opt("mode_file")
            if isinstance(mode_file, str) and mode_file:   # check_mode_file.m, whether or not the file is used later
                est.load_mode(mode_file, partial=True)
        else:
            unused = [k for k in ("nobs",) + _INIT_OPTIONS if k in og]
            if unused:
                res.warnings.append(f"sensitivity: {', '.join(unused)}: without the datafile option the command uses the settings of the "
                                    "estimation before it (as Dynare 7.2); these options have no effect")
            if self.opt("qz_criterium") is None:
                self.set_opt("qz_criterium", 1 + 1e-6)
            if not self.opt("prior_trunc", 0):
                self.set_opt("prior_trunc", 1e-10)
            ctx = getattr(res, "_est_ctx", None)
            est = res._prior_estimation("sensitivity") if ctx is None or type(ctx["est"]) is not Estimation else ctx["est"]
            # options_.endogenous_prior_restrictions as it is now: the calibration blocks may stand after the estimation
            import copy
            est = copy.copy(est)
            est.endogenous_restrictions = None
            est._setup_restrictions()
        self.est = est
        self.qz = float(self.opt("qz_criterium"))
        g = est._groups
        if g["i"]:
            raise EstimationError("the sensitivity analysis with estimated initial states is not supported")
        self.nshock = len(g["vx"]) + len(g["vn"]) + len(g["cx"]) + len(g["cn"]) + len(g["sx"])
        self.np = len(g["p"])
        from .results_post import _dynare_parameter_name
        self.plain = [_dynare_parameter_name(est, n) for n in est.names]
        self.tex = res._tex_on()
        self.tex_names = res._tex_names_of_estimated(est) if self.tex else None
        self.graph_eps = res._tex_graph_eps()

    def bounds(self, trunc):
        """``prior_bounds(bayestopt_, trunc)`` within the bounds of the estimated_params block (``set_prior``)."""
        est = self.est
        if est.prior.is_bayesian:
            lb, ub = est.prior.bounds(trunc)
            return np.fmax(lb, est.user_lb), np.fmin(ub, est.user_ub)
        return est.user_lb.copy(), est.user_ub.copy()

    def _first_solution(self):
        """``dynare_resolve`` at the parameters as they stand: the size of dr.eigval and the unit-root message."""
        info, sol = self.solve(None)
        self.first = sol if info == 0 else None
        if sol is not None and sol.eig is not None and self.qz < 1 and np.any(np.abs(sol.eig - 1) < abs(1 - self.qz)):
            print("\ngsa: The model features a unit root, but qz_criterium<1. Check whether that is intended.", end="")
            print("\ngsa: If not, use the diffuse_filter option.")

    def rel(self, path):
        """The path as Dynare writes it (relative to the .mod file's folder)."""
        return path.relative_to(self.store.base).as_posix()

    def sample_file(self):
        return self.out / f"{self.name}_{'prior' if self.og['pprior'] else 'mc'}.mat"

    def _check_saved_prior(self, path):
        d = self.store.load(path)
        if "bkpprior" not in d:
            print("Warning! Missing prior info for saved sample")
            print("The saved files are generated with previous version of GSA package")
            return
        bk, p = d["bkpprior"], self.est.prior
        same = np.size(bk["p1"]) == len(p)
        if same:
            for k, v in (("pshape", p.shape), ("p1", p.p1), ("p2", p.p2), ("p3", p.p3), ("p4", p.p4)):
                a, b = np.asarray(v, float).ravel(), np.asarray(bk[k], float).ravel()
                ok = ~np.isnan(a) & ~np.isnan(b) if k in ("p3", "p4") else np.ones(a.size, bool)
                same = same and bool(np.all(a[ok] == b[ok]))
        if not same:
            print("WARNING!")
            print("The saved sample has different priors w.r.t. to current ones!!")
            print()
            self.res.warnings.append("sensitivity: the saved sample has different priors with respect to the current ones (Dynare waits for ENTER here)")

    # ================================================================== the model at a draw
    def solve(self, theta):
        """``dynare_resolve`` at the estimated parameters ``theta`` (None: the parameters as they stand): ``(info(1), solution)``;
        with a failure the solution holds what Dynare leaves in dr (``ys``, ``eig``), None for an error Octave would throw."""
        from .perturbation import BlanchardKahnError, LoglinearError, first_order
        from .steady import SteadyStateError
        from .dynare_errors import info_from_exception
        m, est = self.m, self.est
        cal = None if theta is None else est.calibration(theta)
        p = np.array(m.params, float) if theta is None else cal["params"]
        try:
            sol = first_order(m, params=p, qz_criterium=self.qz, loglinear=bool(est.options["loglinear"]))
        except (SteadyStateError, BlanchardKahnError, LoglinearError) as exc:
            info = info_from_exception(exc)
            code = int(info[0]) if info else self.res._prior_info_code(est, theta if theta is not None else est.x0, exc)
            part = getattr(exc, "partial", None) or {}
            ys = getattr(exc, "ys", None)
            return code, _Solution(ys=part.get("ys", ys), eig=part.get("eigval"), cal=cal)
        return 0, _Solution(ys=np.asarray(sol.steady_state, float), eig=sol.eigenvalues, cal=cal, G=sol.G, H=sol.H, sol=sol)

    def restrictions(self, s, data=False, restrict=True):
        """``endogenous_prior_restrictions`` at a solution."""
        if self.est.endogenous_restrictions is None:
            return [0.0, 0.0] if not data else ([0.0, 0.0], None, None, None, None)
        return self.est.restrictions_info(s.ys, s.G, s.H, s.cal["Sigma_e"], data=data, restrict=restrict)

    def posterior_draws(self):
        """The draws of ``<dname>/metropolis/<fname>_param_irf*.mat`` (written by the posterior impulse responses, ``bayesian_irf``)."""
        d = self.store.dir
        files = sorted(p for p in d.glob(f"{self.name}_param_irf*.mat")) if d.is_dir() else []
        if not files:
            raise _R().ResultsError(f"sensitivity: ppost=1 reads {self.rel(d)}/{self.name}_param_irf*.mat, the draws of an estimation with "
                                    "bayesian_irf in this .mod file: there is none", matlab_message="no posterior sample")
        files = [d / f"{self.name}_param_irf{j}.mat" for j in range(1, len(files) + 1)]
        return np.vstack([np.atleast_2d(np.asarray(self.store.load(p, ["stock"])["stock"], float)) for p in files])


class _Solution:
    __slots__ = ("ys", "eig", "cal", "G", "H", "sol")

    def __init__(self, ys=None, eig=None, cal=None, G=None, H=None, sol=None):
        self.ys, self.eig, self.cal, self.G, self.H, self.sol = ys, eig, cal, G, H, sol


#: the options gsa.run copies from options_gsa to its options_ (list_of_options_to_check)
_INIT_OPTIONS = ("first_obs", "presample", "prefilter", "loglinear", "lik_init", "diffuse_filter", "kalman_algo", "kalman_tol",
                 "use_univariate_filters_if_singularity_is_detected", "diffuse_kalman_tol", "heteroskedastic_filter", "smoother_redux",
                 "filter_decomposition", "smoothed_state_uncertainty", "filter_covariance", "updated_covariance",
                 "use_univariate_smoother_if_singularity_is_detected")
