# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Behaviour follows Dynare 7.2 (matlab/send_{endogenous,exogenous}_variables_to_workspace.m, send_irfs_to_workspace.m,
# smoother2histval.m; Copyright (C) Dynare Team, GPL-3.0-or-later).
"""Small commands of the results layer: ``send_*_to_workspace`` and ``smoother2histval``."""
from __future__ import annotations

import re

import numpy as np

from .dynare_bugs import dynare_bug
from .matlab import Cell, MatlabError, Struct, Unsupported, farr, _F


def _R():
    from . import results
    return results


from .results_pacest import PacEstimateMixin
from .results_fd import ForecastDecompMixin


class _Omit(Exception):
    pass


class NextMixin(PacEstimateMixin, ForecastDecompMixin):
    _RESULTS_MAX_FIELD = 4_000_000             # bytes: larger top-level fields of oo_ are not written to <name>_results.mat
    def _functions_nx(self):
        return {**self._functions_pacest(), "forecasts.run": self.fn_forecasts_run,
                "send_endogenous_variables_to_workspace": self.fn_send_endo,
                "send_exogenous_variables_to_workspace": self.fn_send_exo,
                "send_irfs_to_workspace": self.fn_send_irfs,
                "collect_latex_files": self.fn_collect_latex_files,
                "write_latex_prior_table": self.fn_write_latex_prior_table,
                "write_latex_parameter_table": self.fn_write_latex_parameter_table,
                "write_latex_definitions": self.fn_write_latex_definitions,
                "get_smooth": self.fn_get_smooth, "evaluate_prior": self.fn_evaluate_prior,
                "get_update": self.fn_get_update, "get_irf": self.fn_get_irf, "irf": self.fn_irf,
                "get_mean": self.fn_get_mean, "get_shock_stderr_by_name": self.fn_get_shock_stderr_by_name,
                **self._functions_traces(), "system": self.fn_system}

    # ------------------------------------------------------------------ <fname>/Output/<fname>_results.mat
    def _save_results(self):
        """Dynare's driver ends with ``save([M_.dname '/Output/' M_.fname '_results.mat'], 'oo_', 'M_', 'options_')`` (unless
        ``nosave``): other files of the Dynare test suite load it.  Values pydyn cannot represent in a MAT-file (struct arrays
        such as M_.aux_vars, unknown values) are left out and listed in ``pydyn_omitted``: ``load`` gives them back as unknown
        values, which refuse when they are used."""
        import hashlib
        import json
        from .matio import savemat
        if getattr(self, "nosave", False):
            return
        omitted = []
        data = {}
        for name, v in (("oo_", self.oo_), ("M_", self.M_), ("options_", self.options_)):
            d = self._mat_host_struct(name, v, omitted)
            if d is None:
                return
            data[name] = d
        if omitted:
            data["pydyn_omitted"] = np.array(omitted, dtype=object).reshape(-1, 1)
        base = self.dname_dir()
        path = base / "Output" / f"{self.model.json_dir.parents[1].name}_results.mat"
        rec_path = base / self._WRITTEN
        try:
            rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            rec = {}
        key = f"{base.name}/Output/{path.name}"
        if path.exists():
            if not (path.is_file() and not path.is_symlink() and rec.get(key) == hashlib.sha256(path.read_bytes()).hexdigest()):
                return                      # not written by pydyn.dynare(): left alone
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            savemat(str(path), data, do_compression=False, oned_as="column", long_field_names=True)
        except (OSError, ValueError, TypeError, NotImplementedError):          # a value the MAT writer cannot take: no file
            path.unlink(missing_ok=True)
            return
        rec[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        rec_path.write_text(json.dumps(rec, indent=0))

    def _mat_host_struct(self, name, v, omitted):
        """``oo_``, ``M_`` or ``options_`` as a MAT-file struct: values pydyn cannot represent (struct arrays such as M_.aux_vars,
        unknown values) and top-level fields over ``_RESULTS_MAX_FIELD`` bytes are left out and their paths appended to
        ``omitted``; None when the whole value cannot be written."""
        R = _R()

        def conv(v, path):
            try:
                return R._to_mat_file(v, path)
            except (Unsupported, MatlabError):
                if isinstance(v, Struct) and not hasattr(v, "get_field"):
                    out = {}
                    for k, x in v.items():
                        try:
                            out[k] = conv(x, f"{path}.{k}")
                        except _Omit:
                            pass
                    return out
                omitted.append(path)
                raise _Omit() from None

        def nbytes(x):
            if isinstance(x, np.ndarray):
                return x.nbytes
            if isinstance(x, dict):
                return sum(nbytes(y) for y in x.values())
            return 0

        try:
            d = conv(v, name)
        except _Omit:
            return None
        for k in [k for k, x in d.items() if nbytes(x) > self._RESULTS_MAX_FIELD]:     # posterior densities, ...
            del d[k]
            omitted.append(f"{name}.{k}")
        return d

    def _write_output_mat(self, name, data):
        """A MAT-file Dynare's commands write under ``<name>/Output/`` (e.g. ``<name>_mode.mat``), with the sandbox rule of
        ``_save_results``: an existing file is replaced only if pydyn.dynare() wrote it and nobody changed it since.  Returns
        whether the file was written (``nosave`` does not stop it: Dynare's mode file is an input of later commands)."""
        import hashlib
        import json
        from .matio import savemat
        base = self.dname_dir()
        path = base / "Output" / name
        rec_path = base / self._WRITTEN
        try:
            rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            rec = {}
        key = f"{base.name}/Output/{path.name}"
        if path.exists():
            if not (path.is_file() and not path.is_symlink() and rec.get(key) == hashlib.sha256(path.read_bytes()).hexdigest()):
                return False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            savemat(str(path), data, do_compression=False, oned_as="column", long_field_names=True)
        except (OSError, ValueError, TypeError, NotImplementedError):
            path.unlink(missing_ok=True)
            return False
        rec[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        rec_path.write_text(json.dumps(rec, indent=0))
        return True

    def fn_write_latex_prior_table(self, args, nargout):
        """``write_latex_prior_table`` written as a function call in a .mod file (matlab/latex/write_latex_prior_table.m)."""
        if args or nargout:
            raise MatlabError("write_latex_prior_table: invalid call")
        self.pull()
        self.st_write_latex_prior_table({})
        return []

    def fn_get_smooth(self, args, nargout):
        """get_smooth.m: ``y = get_smooth('a', 'b', ...)``, the smoothed variables or shocks as columns."""
        if not args or not all(isinstance(a, str) for a in args):
            raise Unsupported("get_smooth with other than variable names", "function")
        cols = []
        for name in args:
            found = None
            for tree in ("SmoothedVariables", "SmoothedShocks"):
                t = self.oo_.get(tree)
                if isinstance(t, Struct) and name in t and not isinstance(t[name], Struct):
                    found = np.asarray(farr(t[name]), float).ravel(order="F")
            if found is None:
                raise Unsupported(f"get_smooth('{name}'): oo_ has no smoothed series of this name", "results")
            cols.append(found)
        if len({c.size for c in cols}) > 1:
            raise MatlabError("get_smooth: nonconformant arguments")
        return [_R().mat(np.column_stack(cols))]

    # ------------------------------------------------------------------ matlab/accessors and stochastic_solver/irf.m
    def fn_get_irf(self, args, nargout):
        """matlab/accessors/get_irf.m, ``x = get_irf('shock', 'var', ...)``: the IRFs of oo_.irfs with the steady state added,
        a zero deviation in the first row.  As written, without a list of variables the names are cut from the FIRST
        ``numel(matches)`` fields of oo_.irfs, not from the fields of this shock (``get-irf-without-list``)."""
        if not args or not all(isinstance(a, str) for a in args):
            raise Unsupported("get_irf with other than names", "function")
        exo, want = args[0], list(args[1:])
        irfs = self.oo_.get("irfs")
        if irfs is None:
            raise MatlabError("get_irf: No IRFs detected in oo_")
        fields = list(irfs)
        matches = [f for f in fields if f.endswith("_" + exo)]
        if not matches:
            raise MatlabError(f"get_irf: No IRFs for shock {exo} detected in oo_")
        endo = [str(x) for x in self.M_["endo_names"].items]
        if want:
            names, i_var = want, [endo.index(v) for v in want if v in endo]
        else:
            def cut_name(f):
                return f[:max(len(f) - len(exo) - 1, 0)]
            # the variables of this shock's own fields (a field of a shock whose name ends in "_<exo>" is not one)
            own = [cut_name(f) for f in matches if cut_name(f) in endo]
            cuts = [cut_name(f) for f in fields[:len(matches)]]
            if own and cuts != own and not dynare_bug("get-irf-without-list", getattr(self.model, "_replicate_dynare_bugs", False),
                                                      self.model):
                cuts = own
            names, i_var = [], []
            for cut in cuts:
                if cut:                                  # [endo_cell, ''] adds nothing to the cell
                    names.append(cut)
                if not names:
                    raise MatlabError("endo_cell(0): subscripts must be either integers 1 to (2^63)-1 or logicals")
                i_var += [endo.index(names[-1])] if names[-1] in endo else []

        def series(v):
            if v + "_" + exo not in irfs:
                raise MatlabError(f"invalid use of undefined value (oo_.irfs.{v}_{exo})")
            return np.asarray(farr(irfs[v + "_" + exo]), float).ravel(order="F")
        ys = np.asarray(farr(self.oo_["steady_state"]), float).ravel(order="F")
        y0 = np.zeros((series(names[0]).size + 1, len(names)))
        for j, v in enumerate(names):
            x = np.concatenate([[0.0], series(v)])
            if j >= len(i_var):
                raise MatlabError(f"get_irf: index ({j + 1}): out of bound; value {j + 1} out of bound {len(i_var)}")
            if x.size != y0.shape[0]:
                raise MatlabError("get_irf: nonconformant arguments")
            y0[:, j] = x + ys[i_var[j]]
        return [_R().mat(y0)]

    def fn_irf(self, args, nargout):
        """matlab/stochastic_solver/irf.m: ``y = irf(M_, options_, dr, e1, long, drop, replic, iorder)`` (deviations from the
        steady state, one row per variable); above order 1 it draws from the random stream, as Dynare does."""
        R = _R()
        if len(args) != 8 or not all(isinstance(args[k], Struct) for k in (0, 1, 2)):
            raise Unsupported("irf(M_, options_, dr, e1, long, drop, replic, iorder) needs the structs M_, options_ and dr",
                              "function")
        M, o, dr, e1 = args[0], Struct(args[1]), Struct(args[2]), np.asarray(farr(args[3]), float).ravel(order="F")
        long, drop, replic, order = (int(np.asarray(farr(x)).ravel()[0]) for x in args[4:])

        def flag(name):
            return bool(np.asarray(farr(o.get(name, 0.0))).all())
        ys = np.asarray(farr(dr["ys"]), float).ravel(order="F")
        if flag("loglinear") and not flag("logged_steady_state"):
            from .perturbation import log_mask
            k = log_mask(self.model)
            ys = ys.copy()
            ys[k] = np.log(ys[k])
            dr["ys"], o["logged_steady_state"] = R.mat(ys.reshape(-1, 1)), _F(1.0)
        ml, nexo, n = int(np.asarray(farr(M["maximum_lag"])).ravel()[0]), e1.size, ys.size
        temps = R.mat(np.tile(ys.reshape(-1, 1), (1, ml)) if ml >= 1 else np.zeros((n, 1)))
        if order != 1 and bool(np.asarray(farr(M.get("hessian_eq_zero", 0.0))).all()):
            order = 1

        def simult(ex):
            return np.asarray(farr(self.fn_simult_([M, o, temps, dr, R.mat(ex), _F(order)], 1)[0]), float)
        if order == 1:
            ex = np.zeros((long, nexo))
            ex[0] = e1
            return [R.mat(simult(ex)[:, ml:] - ys.reshape(-1, 1))]
        S = np.asarray(farr(M["Sigma_e"]), float)
        ix = np.flatnonzero(np.diag(S) != 0)
        chol = np.linalg.cholesky(S[np.ix_(ix, ix)]).T
        ex1 = np.zeros((long + drop, nexo))
        y = 0.0
        for _ in range(replic):
            z = np.asarray(farr(self.I.call("randn", [_F(long + drop), _F(ix.size)], 1, self.I.base)[0]), float)
            ex1[:, ix] = z @ chol
            ex2 = ex1.copy()
            ex2[drop] += e1
            y = y + (simult(ex2)[:, ml + drop:] - simult(ex1)[:, ml + drop:])
        with np.errstate(invalid="ignore", divide="ignore"):
            return [R.mat(np.atleast_2d(np.divide(y, replic)))]

    def fn_get_mean(self, args, nargout):
        """matlab/accessors/get_mean_no_globals.m: ``y = get_mean('a', 'b', ... [, '2'])``: the steady state (order 1) or the
        steady state plus ghs2/2 (order 2), in declaration order of the requested names, as a column."""
        if not args or not all(isinstance(a, str) for a in args):
            raise Unsupported("get_mean with other than names (the order is given as text, e.g. '2')", "function")
        names, order = list(args), 1
        if re.fullmatch(r"\d+", names[-1]):
            order, names = int(names[-1]), names[:-1]
        if order not in (1, 2):
            raise MatlabError("get_mean: order>2 not implemented")
        dr = self.oo_.get("dr")
        if not (isinstance(dr, Struct) and "ys" in dr):
            if order == 2:
                raise MatlabError("get_mean: decision rules need to be present in oo_ to compute mean")
            raise Unsupported("get_mean before the decision rules are computed", "results")
        ys = np.array(farr(dr["ys"]), float).ravel(order="F")
        if order == 2:
            if "ghs2" not in dr:
                raise MatlabError("get_mean: ghs2 needs to be present in oo_ to compute mean at order=2")
            ov = np.asarray(farr(dr["order_var"]), float).ravel(order="F").astype(int) - 1
            ys[ov] = ys[ov] + np.asarray(farr(dr["ghs2"]), float).ravel(order="F") / 2
        endo = [str(x) for x in self.M_["endo_names"].items]
        for v in names:
            if v not in endo:
                raise MatlabError(f"get_mean: unknown variables {v} requested")
        return [_R().mat(ys[[endo.index(v) for v in names]].reshape(-1, 1))]

    def fn_get_shock_stderr_by_name(self, args, nargout):
        """matlab/accessors/get_shock_stderr_by_name.m."""
        if len(args) != 1 or not isinstance(args[0], str):
            raise Unsupported("get_shock_stderr_by_name needs one name", "function")
        i = self._shock_index(args[0])
        return [_F(np.sqrt(np.asarray(farr(self.M_["Sigma_e"]), float)[i, i]))]

    def _shock_index(self, name):
        exo = [str(x) for x in self.M_["exo_names"].items]
        if name not in exo:
            raise MatlabError(f"Can't find shock {name}")
        return exo.index(name)

    def fn_get_update(self, args, nargout):
        """matlab/accessors/get_update.m: ``y = get_update('a', ...)``, columns of oo_.UpdatedVariables."""
        if not args or not all(isinstance(a, str) for a in args):
            raise Unsupported("get_update with other than variable names", "function")
        t = self.oo_.get("UpdatedVariables")
        cols = []
        for name in args:
            if not (isinstance(t, Struct) and name in t) or isinstance(t[name], Struct):
                raise Unsupported(f"get_update('{name}'): oo_.UpdatedVariables has no series of this name", "results")
            cols.append(np.asarray(farr(t[name]), float).ravel(order="F"))
        if len({c.size for c in cols}) > 1:
            raise MatlabError("get_update: nonconformant arguments")
        return [_R().mat(np.column_stack(cols))]

    def fn_evaluate_prior(self, args, nargout):
        """evaluate_prior.m: ``[ldens, parameters] = evaluate_prior(parameters, M_, estim_params_, oo_, options_, bayestopt_)``."""
        R = _R()
        if len(args) != 6:
            raise Unsupported("evaluate_prior with other than (parameters, M_, estim_params_, oo_, options_, bayestopt_)", "function")
        self.pull()
        if not self.model.estimated_entries():
            raise Unsupported("evaluate_prior without estimated parameters", "results")
        est = self._prior_estimation("evaluate_prior")
        what = args[0]
        if isinstance(what, str):
            if what in ("prior mean", "prior mode"):
                x = self._mi_bayestopt_prior("p1" if what == "prior mean" else "p5")
                x = np.asarray(farr(x), float)
            elif what in ("posterior mode", "posterior mean", "posterior median"):
                try:
                    x = np.array(self._get_posterior_parameters(what.split()[1], est), float).reshape(-1, 1)
                except NotImplementedError as exc:
                    raise R.ResultsError(f"evaluate_prior: {exc}") from None
            else:
                raise Unsupported(f"evaluate_prior('{what}')", "function")
        else:
            x = np.asarray(farr(what), float)
        if x.size != len(est.names):
            raise Unsupported(f"evaluate_prior with {x.size} values for {len(est.names)} estimated parameters", "function")
        return [_F(est.prior.logpdf(x.ravel(order="F"))), R.mat(x)][:max(nargout, 1)]

    def fn_write_latex_parameter_table(self, args, nargout):
        """``write_latex_parameter_table`` in a .mod file (a MATLAB call in Dynare's driver)."""
        if args or nargout:
            raise MatlabError("write_latex_parameter_table: invalid call")
        self.pull()
        self.st_write_latex_parameter_table({})
        return []

    def fn_write_latex_definitions(self, args, nargout):
        """``write_latex_definitions`` in a .mod file (a MATLAB call in Dynare's driver)."""
        if args or nargout:
            raise MatlabError("write_latex_definitions: invalid call")
        self.pull()
        self.st_write_latex_definitions({})
        return []

    def fn_collect_latex_files(self, args, nargout):
        """``collect_latex_files`` written as a function call in a .mod file."""
        if args or nargout:
            raise MatlabError("collect_latex_files: invalid call")
        self.collect_latex_files()
        return []

    def fn_system(self, args, nargout):
        from .latex import system_call
        return system_call(self, args, nargout)

    # ------------------------------------------------------------------ forecasts.run
    def fn_forecasts_run(self, args, nargout):
        """``forecast = forecasts.run(var_list_, M_, options_, oo_, 'smoother')``: the forecast from the end-of-sample smoothed
        state of the last ``estimation`` (the one ``estimation(forecast=N)`` stores in oo_.forecast); the task 'simul' is not
        supported."""
        R = _R()
        if len(args) not in (5, 6) or not isinstance(args[4], str):
            raise MatlabError("forecasts.run: invalid call")
        if args[4] != "smoother":
            raise Unsupported(f"forecasts.run with the task '{args[4]}' (only 'smoother')", "function")
        if len(args) == 6:
            raise Unsupported("forecasts.run with a dataset_info argument", "function")
        res = getattr(self, "_smooth_res", None)
        if res is None or self.oo_.get("SmoothedVariables") is None:
            raise MatlabError("Reference to non-existent field 'SmoothedVariables'.")
        if not isinstance(args[1], Struct) or not isinstance(args[3], Struct):
            raise MatlabError("forecasts.run: M_ and oo_ must be structures")
        if args[1] is not self.M_ and args[1] != self.M_ or args[3] is not self.oo_ and args[3] != self.oo_:
            raise Unsupported("forecasts.run with an M_ or oo_ that is not the current one", "function")
        names = args[0].items if isinstance(args[0], Cell) else []
        names = [str(x) for x in names] or list(self.model.endo_names[:self.model.raw.get("orig_endo_nbr", self.model.n_endo)])
        h = int(np.asarray(farr(self.options_["forecast"]), float).ravel()[0])
        from .dynare_bugs import DynareBugWarning
        from .forecast import forecast_at
        import warnings
        cs = self.opt("forecasts.conf_sig", 0.9)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fc = forecast_at(self.model, smoothed=res, horizon=h, conf_sig=float(cs), var_list=names)
        except (NotImplementedError, ValueError, KeyError) as exc:
            raise MatlabError(f"forecasts.run: {exc}") from None
        for w in caught:
            if issubclass(w.category, DynareBugWarning):        # the corrections of Dynare bugs are always announced
                warnings.warn(w.message, stacklevel=2)
        return [self._forecast_struct(fc)]

    # ------------------------------------------------------------------ send_*_to_workspace
    def fn_send_endo(self, args, nargout):
        """``assignin('base', M_.endo_names{i}, oo_.endo_simul(i,:)')`` for every endogenous variable."""
        R = _R()
        self.pull()
        sim = self.oo_.get("endo_simul")
        if sim is None:
            raise MatlabError("Reference to non-existent field 'endo_simul'.")
        sim = np.atleast_2d(np.asarray(farr(sim), float))
        for i, nm in enumerate(self.model.endo_names):
            if i >= sim.shape[0]:
                raise MatlabError(f"index ({i + 1},_): out of bound {sim.shape[0]}")
            self.I.base_assign(nm, R.col(sim[i]))
        return []

    def fn_send_exo(self, args, nargout):
        """``assignin('base', M_.exo_names{i}, oo_.exo_simul(:,i)')`` for every exogenous variable (a row)."""
        R = _R()
        self.pull()
        sim = self.oo_.get("exo_simul")
        sim = np.atleast_2d(np.asarray(farr(sim), float)) if sim is not None else np.zeros((0, 0))
        for i, nm in enumerate(self.model.exo_names):
            if i >= sim.shape[1]:
                raise MatlabError(f"index (_,{i + 1}): out of bound {sim.shape[1]}")
            self.I.base_assign(nm, R.row(sim[:, i]))
        return []

    def fn_send_irfs(self, args, nargout):
        """``assignin('base', name, oo_.irfs.(name)')`` for every field of oo_.irfs."""
        irfs = self.oo_.get("irfs")
        if isinstance(irfs, Struct):
            for nm, v in irfs.items():
                a = np.asarray(farr(v), float)
                self.I.base_assign(nm, _R().mat(a.T) if a.ndim == 2 else v)
        return []

    # ------------------------------------------------------------------ smoother2histval
    def _smoother_trends(self, post_metropolis, n):
        """``{variable: trend}`` from oo_.Smoother.Trend (its posterior mean after a Metropolis): what the smoothed observed
        variables hold on top of the model's variables."""
        sm = self.oo_.get("Smoother")
        t = sm.get("Trend") if isinstance(sm, Struct) else None
        if post_metropolis and isinstance(t, Struct) and isinstance(t.get("Mean"), Struct):
            t = t["Mean"]
        out = {}
        for k, v in (t.items() if isinstance(t, Struct) else ()):
            x = None if isinstance(v, Struct) else np.asarray(farr(v), float).ravel()
            if x is not None and x.size == n and np.all(np.isfinite(x)) and np.any(x):
                out[k] = x
        return out

    def _smoother_mean_shifts(self, post_metropolis, steady_state, loglinear):
        """``{variable: mean of the data - steady state}`` (in logs under loglinear) of the observed variables when the smoother ran on
        prefiltered data, as in +forecasts/run.m: smoothed value - oo_.Smoother.Constant + steady state."""
        if not self.__dict__.get("_smooth_prefilter", self.opt_flag("prefilter")):
            return {}
        sm = self.oo_.get("Smoother")
        c = sm.get("Constant") if isinstance(sm, Struct) else None
        if post_metropolis and isinstance(self.oo_.get("Constant"), Struct) and isinstance(self.oo_["Constant"].get("Mean"), Struct):
            c = self.oo_["Constant"]["Mean"]
        out = {}
        for k in self.model.varobs:
            if isinstance(c, Struct) and k in c:
                ys = steady_state[self.model.endo_names.index(k)]
                d = float(np.asarray(farr(c[k]), float).ravel()[-1]) - (np.log(ys) if loglinear else ys)
                if np.isfinite(d) and d:
                    out[k] = d
        return out

    def st_smoother_2_histval(self, st):
        """``smoother2histval(options)`` (matlab/smoother2histval.m): the smoothed values of ``period`` (and the
        ``maximum_lag - 1`` periods before it) become ``M_.endo_histval`` / ``M_.exo_histval``, or, with ``outfile``, a
        dseries saved in a MAT-file (``histval_file`` reads it)."""
        R = _R()
        from . import dseries as _ds
        from .dates import Date
        opts = st.get("options") or {}
        self.pull()
        m = self.model
        sv, ss = self.oo_.get("SmoothedVariables"), self.oo_.get("SmoothedShocks")
        if not isinstance(sv, Struct):
            raise R.ResultsError("MATLAB error in the .mod file: Could not find smoothed variables, did you compute them? "
                                 '(either by the "smoother" option of the "estimation" command, or the "calib_smoother" command')
        first = next(iter(sv.values()), None)
        post_metropolis = isinstance(first, Struct)
        if post_metropolis:
            sv, ss = sv["Mean"], ss["Mean"]
        names_v, names_x = list(sv), list(ss) if isinstance(ss, Struct) else []
        n = np.asarray(farr(sv[names_v[0]])).size
        ml = int(m.info["maximum_lag"])
        oml = int(m.info.get("orig_maximum_lag", ml))
        if n < int(m.info["maximum_endo_lag"]):
            raise R.ResultsError("MATLAB error in the .mod file: Not enough observations to create initial conditions")
        invars = opts.get("invars", names_v + names_x)
        invars = [invars] if isinstance(invars, str) else list(invars.get("symbol_list", invars)) if isinstance(invars, dict) else list(invars)
        period = int(opts["period"]) if "period" in opts else n
        if "period" in opts:
            if period > n:
                raise R.ResultsError("MATLAB error in the .mod file: The period that you indicated is beyond the data sample")
            if period < int(m.info["maximum_endo_lag"]):
                raise R.ResultsError("MATLAB error in the .mod file: The period that you indicated is too small to "
                                     "construct initial conditions")
        outvars = opts.get("outvars", invars)
        outvars = [outvars] if isinstance(outvars, str) else list(outvars.get("symbol_list", outvars)) if isinstance(outvars, dict) else list(outvars)
        if len(invars) != len(outvars):
            raise R.ResultsError("MATLAB error in the .mod file: The number of input and output variables is not the same")
        outfile = opts.get("outfile")
        loglin = bool(self.oo_["Smoother"]["loglinear"]) if isinstance(self.oo_.get("Smoother"), Struct) and \
            "loglinear" in self.oo_["Smoother"] else False
        ssv = np.asarray(farr(self.oo_["steady_state"]), float).ravel(order="F")
        xsv = np.asarray(farr(self.oo_["exo_steady_state"]), float).ravel(order="F") if m.n_exo else np.zeros(0)
        if outfile is None:
            eh = np.repeat(ssv.reshape(-1, 1), ml, axis=1)
            xh = np.repeat(xsv.reshape(-1, 1), ml, axis=1) if m.n_exo else np.zeros((0, ml))
        else:
            data = np.zeros((oml, len(invars)))
            for i, nm in enumerate(outvars):
                if nm in m.endo_names:
                    data[:, i] = ssv[m.endo_names.index(nm)]
        rows = slice(period - (ml if outfile is None else oml), period)
        trends = self._smoother_trends(post_metropolis, n)
        if any(nm in m.endo_names and np.any(trends[nm][rows]) for nm in invars if nm in trends) and dynare_bug(
                "smoother2histval-observation-trends", getattr(m, "_replicate_dynare_bugs", False), m):
            trends = {}
        shifts = self._smoother_mean_shifts(post_metropolis, ssv, loglin)
        if any(nm in m.endo_names and shifts.get(nm) for nm in invars) and dynare_bug(
                "smoother2histval-prefilter", getattr(m, "_replicate_dynare_bugs", False), m):
            shifts = {}
        for i, nm in enumerate(invars):
            if nm in m.endo_names:
                s = np.asarray(farr(sv[nm]), float).ravel()
                s = s - trends[nm] if nm in trends else s
                s = s - shifts[nm] if nm in shifts else s
                s = np.exp(s) if loglin else s
            elif nm in m.exo_names:
                s = np.asarray(farr(ss[nm]), float).ravel()
            else:
                raise R.ResultsError("MATLAB error in the .mod file: smoother2histval: unknown input variable")
            if outfile is None:
                v = s[period - ml:period]
                j, jx = (m.endo_names.index(outvars[i]) if outvars[i] in m.endo_names else None,
                         m.exo_names.index(outvars[i]) if outvars[i] in m.exo_names else None)
                if j is not None:
                    eh[j, :] = v
                if jx is not None:
                    xh[jx, :] = v
                if j is None and jx is None:
                    raise R.ResultsError(f"MATLAB error in the .mod file: smoother2histval: output variable {outvars[i]} does not exist.")
            else:
                data[:, i] = s[period - oml:period]
        if outfile is None:
            self.set_M("endo_histval", R.mat(eh))
            self.set_M("exo_histval", R.mat(xh) if m.n_exo else np.zeros((0, 0)))
            return
        import os
        d, f = os.path.split(outfile)
        base, ext = os.path.splitext(f)
        if ext not in ("", ".mat"):
            raise R.ResultsError("MATLAB error in the .mod file: smoother2hisvtval: if outfile has an extension, it must be .mat")
        if d:
            raise Unsupported("smoother2histval: an outfile with a folder (Dynare writes [dir fname] without a separator)", "file")
        _ds.HOST = self
        self.dseries_method(_ds.DSeries(data, invars, Date(1, 1)), "save", [base])
