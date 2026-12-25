# This file is part of pydyn.
#
# It follows matlab/partial_information/{PCL_resol,dr1_PI,PCL_Part_info_irf,PCL_Part_info_moments}.m and the partial_information branches of
# matlab/stochastic_solver/stoch_simul.m of Dynare 7.2 (Copyright (C) 2001-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``stoch_simul(partial_information)`` of :func:`pydyn.dynare`: the solution when agents observe only the variables in ``varobs``.

The numbers are in :mod:`pydyn.partial_info`; this module evaluates the steady state and the Jacobian, fills ``oo_.dr``, ``oo_.irfs``,
``oo_.autocorr`` and ``oo_.contemporaneous_correlation`` and writes Dynare's files.  See docs/PARTIAL_INFORMATION.md."""
from __future__ import annotations

import warnings

import numpy as np

from . import partial_info as _pi
from .matlab import Cell, Struct, farr, _F
from .results_gsa import _Store as _FileStore


#: Places where Dynare 7.2 looks wrong and no ruling has been given yet: pydyn does as Dynare in both modes.  A key taken out of
#: this set gives the default mode the corrected behaviour; with ``replicate_dynare_bugs`` Dynare's behaviour stays.  See
#: docs/PARTIAL_INFORMATION.md.
AS_DYNARE = {
    "added_measurement_error",             # a measurement error of variance 1e-6 on every variable, whatever the size of the shocks
    "measurement_error_size",              # M_.H is added to a matrix of another size: stops, or goes to all its elements
    "responses_without_measurement_error",  # the responses ignore M_.H, which the moments use
    "responses_correlated_shocks",         # the impulse is the diagonal of Sigma_e^0.5, not a column of the Cholesky factor
    "loglinear_not_applied",               # loglinear logs the steady state and leaves the solution in levels
    "unit_roots_finite_moments",           # non-stationary variables get finite moments
    "explosive_called_indeterminacy",      # every failure of the Blanchard-Kahn conditions is reported as indeterminacy
    "steady_state_params_lost",            # parameters set by the steady-state file do not reach M_.params
    "near_singular_loops",                 # a badly conditioned but regular matrix is reduced again and again until Dynare stops
    "singular_A22_goes_on",                # a division by a singular matrix gives responses and moments that are rounding errors
    "row_of_names_first_only",             # options_.varobs set as a row cell array in a MATLAB line: only its first name counts
    "noprint_stops",                       # noprint: 'PCL_varobs' undefined
    "nocorr_stops",                        # nocorr with ar > 0: 'DELTA' undefined
}

#: options of stoch_simul that stoch_simul.m does not use with partial_information: name -> (default, what happens)
_UNUSED = {"periods": 0, "simul_replic": 1, "hp_filter": 0, "one_sided_hp_filter": 0, "bandpass.indicator": False,
           "conditional_variance_decomposition": None, "pruning": False, "k_order_solver": False, "dr_cycle_reduction": False,
           "dr_logarithmic_reduction": False}


def _R():
    from . import results
    return results


class _Store(_FileStore):
    who = "stoch_simul(partial_information)"


class PartialInformationMixin:
    """The partial information branch of ``stoch_simul``."""

    def _pinfo_as_dynare(self, key):
        """Whether the doubtful behaviour ``key`` of Dynare is reproduced (:data:`AS_DYNARE`)."""
        return key in AS_DYNARE or bool(getattr(self.model, "_replicate_dynare_bugs", False))

    def fn_pcl_resol(self, args, nargout):
        """``[dr, info] = PCL_resol(M_, options_, oo_)`` in MATLAB lines."""
        from .dynare_errors import info_vector
        from .matlab import MatlabError
        if len(args) != 3 or nargout > 2 or not all(isinstance(a, Struct) for a in args):
            raise MatlabError("Invalid call to PCL_resol")
        with self._with_structs(M_=args[0], options_=args[1]):
            self.set_global("oo_", args[2])
            self.pull()
            try:
                dr, _, exc = self._pcl_resol()
            except _R().ResultsError as err:
                raise MatlabError(err.matlab_message or str(err)) from None
        return [dr, _F(0.0) if exc is None else _R().row(info_vector(exc) or (9.0,))][:max(nargout, 1)]

    def _pinfo_error(self, message):
        return _R().ResultsError(f"stoch_simul(partial_information): {message}", matlab_message=message)

    def _pcl_resol(self):
        """``PCL_resol.m`` and ``dr1_PI.m``: ``(dr, solution, exception)``; the exception carries Dynare's info code."""
        R, m = _R(), self.model
        from .steady import SteadyStateError
        dr = R.rstruct("oo_.dr")
        if self.opt_flag("discretionary_policy"):
            raise self._pinfo_error("discretionary_policy has no solution under partial information (Dynare 7.2 stops: it gives the solver the "
                                    "model without an equation for the policy instrument)")
        try:
            start = farr(self.oo_["steady_state"]).ravel(order="F") if self.ss_is_logged() else self._ss_start()       # (logs as Dynare leaves them)
            ys, params = self._evaluate_ss(start, m.exo_steady(), not self.opt_flag("steadystate.nocheck"))
        except SteadyStateError as exc:
            if getattr(exc, "ys", None) is not None:
                dr["ys"] = R.col(np.asarray(exc.ys, float))
            return dr, None, exc
        ys = np.asarray(ys, float)
        dr["ys"] = R.col(ys)
        if self.opt_flag("aim_solver"):
            raise self._pinfo_error("Anderson and Moore AIM solver is not compatible with Partial Information models")
        n, nx = m.n_endo, m.n_exo
        J = np.array(m.dynamic_jac(np.concatenate((ys, ys, ys)), m.exo_steady(), params, ys), float)
        if any(str(v).startswith("AUX_EXPECT_LEAD_0_") for v in m.endo_names[len(m.orig_endo_names):]):
            raise self._pinfo_error("Partial Information does not support EXPECTATION(0) operators")
        if m.n_exo_det:
            raise self._pinfo_error("the model has deterministic exogenous variables (varexo_det), which the solver does not know "
                                    "(Dynare stops here too: vertical dimensions mismatch)")
        if self.opt_flag("loglinear") and not self._pinfo_as_dynare("loglinear_not_applied"):
            from .perturbation import LoglinearError, log_mask
            k = log_mask(m)
            if np.any(~(ys[k] > 0)):
                exc = LoglinearError("The loglinearization of the model cannot be performed, because the steady state is not strictly positive")
                exc.info = (26, float(np.sum(ys[ys < 1e-16] ** 2)))
                return dr, None, exc
            J[:, :3 * n] *= np.tile(np.where(k, ys, 1.0), 3)
        if not self._pinfo_as_dynare("steady_state_params_lost"):
            m.params[:] = params
            self.push()
        try:
            sol = _pi.gensys(J[:, 2 * n:3 * n], J[:, n:2 * n], -J[:, :n], -J[:, 3 * n:], nx,
                             not self._pinfo_as_dynare("near_singular_loops"))
        except _pi.PartialInfoError as exc:
            raise self._pinfo_error(str(exc)) from None
        from . import reflapack as _rl
        gev = sol.gev if sol.gev.imag.any() else sol.gev.real
        for k, v in (("PI_ghx", R.mat(sol.G1pi)), ("PI_ghu", R.mat(sol.impact)), ("PI_TT1", R.mat(sol.TT1)), ("PI_TT2", R.mat(sol.TT2)),
                     ("PI_nmat", R.empty() if sol.nmat is None else R.mat(sol.nmat)), ("PI_CC", _F(0.0)), ("PI_gev", np.array(gev)),
                     ("PI_eu", R.col(sol.eu)), ("PI_FL_RANK", _F(sol.FL_RANK)), ("ghx", R.mat(sol.G1pi)), ("ghu", R.mat(sol.impact)),
                     ("eigval", R.col(_rl.eig(sol.G1pi) if _rl.exact() else np.linalg.eigvals(sol.G1pi), True)), ("rank", _F(sol.FL_RANK))):
            dr[k] = v
        if sol.nmat is None:
            print(f"Number of unstable variables {sol.nunstab}\ndoes not match number of expectational equations {sol.FL_RANK}")
            exc = R.ResultsError("Blanchard & Kahn conditions are not satisfied")
            many = sol.nunstab > sol.FL_RANK and not self._pinfo_as_dynare("explosive_called_indeterminacy")
            exc.info = (3.0 if many else 4.0, 1.0e8)
            return dr, sol, exc
        return dr, sol, None

    def _stoch_simul_partial(self, names, ivar):
        """``stoch_simul.m`` with ``options_.partial_information``, after its checks."""
        R, m = _R(), self.model
        self._pinfo_unused_options()
        dr, sol, exc = self._pcl_resol()
        self.set_oo("dr", dr)
        if self.opt_flag("loglinear") and "ys" in dr and not self.ss_flag():
            with np.errstate(all="ignore"):
                self._log_steady()
        if exc is not None:
            from .dynare_errors import info_vector
            self._info = info_vector(exc) or (9.0,)
            if self.opt_flag("noprint"):
                return
            raise self._info_error("stoch_simul", exc) from None
        self._info = (0.0,)
        self.tex_model_summary()
        if self.opt_flag("noprint") and self._pinfo_as_dynare("noprint_stops") and (not self.opt_flag("nomoments") or int(self.opt("irf", 40)) > 0):
            raise self._pinfo_error("'PCL_varobs' undefined (Dynare 7.2 stops with the option noprint; take it out)")
        endo = [str(v) for v in m.endo_names]
        observed = [str(v) for v in (self.opt("varobs") or [])] or endo
        cell = self.options_.get("varobs")
        if isinstance(cell, Cell) and cell.items and self._pinfo_as_dynare("row_of_names_first_only"):
            observed = observed[:cell.shape[0]]                    # for i=1:rows(varobs)
        obs = [endo.index(v) for v in observed]
        Sigma = np.array(m.Sigma_e, float)
        store = _Store(self)
        try:
            if not self.opt_flag("nomoments"):
                self._pinfo_moments(sol, obs, Sigma, ivar, store)
            if int(self.opt("irf", 40)) > 0:
                self._pinfo_irfs(sol, obs, Sigma, names, ivar, store)
        except _pi.PartialInfoError as err:
            raise self._pinfo_error(str(err)) from None
        if self.opt_flag("SpectralDensity.trigger"):
            raise self._pinfo_error("structure has no member 'order_var' (spectral_density needs decision rules that the partial information "
                                    "solver does not give; Dynare 7.2 stops here too)")
        self.set_options("partial_information", _F(0.0))
        self.set_oo("gui.ran_stoch_simul", np.bool_(True))

    def _pinfo_unused_options(self):
        """Dynare accepts these options and does nothing with them here: say so."""
        from .options import warn_once
        used = []
        for k, default in _UNUSED.items():
            v = self.opt(k, default)
            if v is None or (isinstance(v, list) and not v) or np.size(v) == 0 or (not isinstance(v, (list, str)) and v == (default or 0)):
                continue
            used.append(k)
        if used:
            warn_once(self.model, "stoch_simul(partial_information): Dynare 7.2 does not use the options " + ", ".join(used) + " with "
                      "partial_information, nor does pydyn: moments are theoretical and unfiltered, there is no simulation and no variance "
                      "decomposition")

    def _pinfo_filter(self, sol, obs, Sigma, for_irf):
        H = np.atleast_2d(farr(self.M_["H"]))
        if for_irf and self._pinfo_as_dynare("responses_without_measurement_error"):
            H = 0.0
        bad = _pi.a22_size(sol) < _pi.A22_SMALL
        if bad and self._pinfo_as_dynare("singular_A22_goes_on"):
            from .options import warn_once
            warn_once(self.model, "stoch_simul(partial_information): " + _pi.A22_MESSAGE + " or nearly so: the responses and moments "
                      "have large rounding errors or are meaningless, as in Dynare 7.2")
        elif bad and len(set(obs)) < self.model.n_endo:
            raise _pi.PartialInfoError(_pi.A22_MESSAGE)
        return _pi.agents_filter(sol, obs, Sigma, H, for_irf, own_scale=not self._pinfo_as_dynare("added_measurement_error"),
                                 H_as_is=self._pinfo_as_dynare("measurement_error_size"))

    # ------------------------------------------------------------------ PCL_Part_info_moments.m
    def _pinfo_moments(self, sol, obs, Sigma, ivar, store):
        R, m = _R(), self.model
        from .kalman import lyapunov_solver
        from .latex import cellofchararraymaxlength, get_labels_transformed_vars
        o = {k: self.opt(k, d) for k, d in (("lyapunov_fp", False), ("lyapunov_db", False), ("lyapunov_srs", False),
                                            ("lyapunov_complex_threshold", 1e-15), ("lyapunov_fixed_point_tol", 1e-10),
                                            ("lyapunov_doubling_tol", 1e-16))}
        o["qz_criterium"] = self._qz()
        nocorr, ar = self.opt_flag("nocorr"), int(self.opt("ar", 5))
        if nocorr and ar > 0 and self._pinfo_as_dynare("nocorr_stops"):
            raise self._pinfo_error("'DELTA' undefined (Dynare 7.2 stops with the option nocorr unless ar = 0)")
        flt = self._pinfo_filter(sol, obs, Sigma, False)
        C0, d, Ck = _pi.moments(sol, flt, ar, lambda T, B, Q: lyapunov_solver(m, T, B, Q, o),
                                None if self._pinfo_as_dynare("unit_roots_finite_moments") else 2 - o["qz_criterium"])
        corr, auto = np.zeros((0, 0)), np.zeros((0, 0))
        ivar = np.asarray(ivar, int)
        tex = []
        endo_tex = self._tex_names("endo")[1]
        sd = np.sqrt(d)
        some = ~(sd <= 1e-10)
        D = np.zeros(len(d))
        D[some] = 1.0 / sd[some]
        i1 = np.intersect1d(np.flatnonzero(some), ivar)
        labels = get_labels_transformed_vars(endo_tex, [int(i) for i in i1], self.opt_flag("loglinear"), True) if self._tex_on() else []
        lh = cellofchararraymaxlength(labels) + 2 if labels else 0

        def scaled(C):
            return (D[:, None] * C) * D
        if not nocorr:
            corr = scaled(C0)
            if self.opt_flag("contemporaneous_correlation"):
                self.set_oo("contemporaneous_correlation", R.mat(corr[np.ix_(ivar, ivar)]))
            tex.append(("MATRIX OF CORRELATIONS", "th_corr_matrix", ["Variables"] + labels, labels, corr[np.ix_(i1, i1)], lh))
        if ar > 0:
            with np.errstate(all="ignore"):
                auto = np.column_stack([np.diag(C) / d for C in Ck])
            cells = [R.mat(scaled(C)[np.ix_(ivar, ivar)]) for C in Ck]
            old = self.oo_.get("autocorr") if getattr(m, "_replicate_dynare_bugs", False) else None
            if isinstance(old, Cell):
                cells += list(old.items)[len(cells):]
            self.set_oo("autocorr", Cell(cells, (1, len(cells))))
            tex.append(("COEFFICIENTS OF AUTOCORRELATION", "th_autocorr_matrix", ["Order "] + [str(k) for k in range(1, ar + 1)], labels,
                        auto[i1], lh))
        if self._tex_on():
            for title, name, headers, labels, values, lh in tex:
                self.dyn_latex_table(title, name, headers, labels, values, lh, 8, 4, caller="PCL_Part_info_moments")
        store.save(store.root / "Output" / f"{self.name}_PCL_moments", {"COV_YR0": C0, "AutoCOR_YRk": auto, "COR_Y": corr})

    # ------------------------------------------------------------------ the responses (stoch_simul.m, PCL_Part_info_irf.m)
    def _pinfo_irfs(self, sol, obs, Sigma, names, ivar, store):
        R, m = _R(), self.model
        from .moments import get_lower_cholesky_covariance
        irf = int(self.opt("irf", 40))
        cs = get_lower_cholesky_covariance(Sigma, float(self.opt("add_tiny_number_to_cholesky", 1e-14)))
        shocks = self.opt("irf_shocks")
        sel = sorted({m._ix[s] for s in (shocks if isinstance(shocks, list) else [shocks])}) if shocks else range(m.n_exo)
        relative = self.opt_flag("relative_irf")
        irfs = Struct()
        if isinstance(self.oo_.get("irfs"), Struct):
            irfs.update(self.oo_["irfs"])
        thr = float(self.opt("impulse_responses.plot_threshold", 1e-10))
        flt = None
        self.tex_irf_open()
        for i in sel:
            if not cs[i, i] > 5e-7:
                continue
            if flt is None:
                flt = self._pinfo_filter(sol, obs, Sigma, True)
            irfmat, irfst = _pi.irf(sol, flt, i, irf, None if self._pinfo_as_dynare("responses_correlated_shocks") else cs[:, i])
            store.save(store.base / f"{self.name}_PCL_PtInfoIRFs_{i + 1}_{m.exo_names[i]}", {"irfmat": irfmat, "irfst": irfst})
            y = irfmat[:, :irf]
            if relative:
                y = 100 * y / cs[i, i]
            rows = []
            for j, name in zip(ivar, names):
                irfs[f"{name}_{m.exo_names[i]}"] = R.row(y[j])
                if np.max(np.abs(y[j])) >= thr:
                    rows.append((name, y[j]))
            self.fig_irf(m.exo_names[i], rows)
            self.tex_irf_shock(m.exo_names[i], len(rows), relative)
        self.tex_irf_close()
        if irfs:
            self.set_oo("irfs", irfs)
