# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# The state and the outputs follow Dynare 7.2 (matlab/+occbin/set_default_options.m, setup.m, solver.m, solve_one_constraint.m, irf.m,
# forecast.m, unpack_simulations.m; Copyright (C) Dynare Team, GPL-3.0-or-later).
"""OccBin on the live workspace of :mod:`pydyn.results`.

``options_.occbin`` holds what Dynare's holds: ``occbin_constraints`` fills in the defaults, ``occbin_setup`` copies its options and
builds ``simul.SHOCKS`` / ``simul.exo_pos`` from ``M_.surprise_shocks``, ``occbin_solver`` writes its options.  MATLAB lines can read
and change any of it, and the solver reads nothing else."""
from __future__ import annotations

import warnings

import numpy as np

from . import matlab as _ml
from .matlab import Cell, MatlabError, Struct, StructArray, farr, _F
from .dynare_bugs import dynare_bug, quiet_numerics
from .mlchar import _char
from .perturbation import BlanchardKahnError as _BlanchardKahnError
from .steady import SteadyStateError as _SteadyStateError


def _R():
    from . import results
    return results


def _num(v):
    return np.asarray(farr(v), float)


def _int(v):
    return int(_num(v).ravel(order="F")[0])


def _empty():
    return np.zeros((0, 0))


#: occbin.set_default_options (flag 'all'), without the fields that depend on the model (``occbin_defaults``)
_DEFAULTS = {
    "solver": dict(solve_algo=3, solve_tolx=1e-10, solve_tolf=1e-5, maxit=10),
    "write_regimes": dict(periods=[], type="simul"),
    "filter": dict(
        particle=dict(
            draw_states_from_empirical_density=True, empirical_data_density=dict(kernel_density=True, status=False),
            ensemble_kalman_filter=False,
            state_importance_sampling=dict(logpost_crit_threshold=5, pkf_init=True, slice_override_iteration=100, slice_burnin=10),
            initial_state_ergodic_simul=False, diagnostics=dict(status=False, graph_periods=[], nograph=True),
            number_of_particles=127, number_of_shocks_per_particle=1, state_draws=[], status=False, tobit=False,
            use_pkf_updated_state_threshold=1),
        init_periods_using_particles=False, state_covariance=False, guess_regime=False, periodic_solution=True, use_relaxation=False,
        use_relaxation_tol_period=1),
    "forecast": dict(check_ahead_periods=30, debug_flag=False, frcst_regimes=[], maxit=30, qmc=0, replic=0, SHOCKS0=[], waitbar=True),
    "irf": dict(check_ahead_periods=30, exo_names=None, init_regime=[], maxit=30, shocksize=[], shocksigns=("pos", "neg"), t0=0),
    "likelihood": dict(
        brute_force_regime_guess=True, brute_force_extra_regime_guess=True, curb_retrench=False, first_period_binding_regime_allowed=1,
        first_period_occbin_update=1, full_output=False, IF_likelihood=False, init_regime_history=[],
        init_binding_indicator=np.zeros((0, 0), bool), inversion_filter=False, IVF_shock_observable_mapping=[],
        loss_function_regime_guess=False, maxit=30, max_number_of_iterations=10, max_check_ahead_periods=np.inf,
        number_of_initial_periods_with_extra_regime_guess=0, periods=3, check_ahead_periods=200, periodic_solution=False,
        piecewise_only=True, restrict_state_space=True, status=True, use_updated_regime=True, waitbar=False),
    "plot_irf": dict(add_steadystate=0, endo_scaling_factor=[], grid=True, ncols=3, nrows=3, shocksigns=("pos", "neg"), simulname=""),
    "plot_shock_decomp": dict(
        add_steadystate=False, add_zero_line=False, decomp_type="qoq", figure_size=np.array([[200., 100., 650., 850.]]), grid=False,
        graph_line=False, graph_regime=False, graph_zoom=False, init_names_=[], lw=2, mystyles=(":", "--", ":", "-."), ncol=3,
        no_legend=False, no_others=False, T0=[], TINIT=_ml.DatesV(None, [])),
    "plot_simul": dict(
        add_steadystate=False, add_vertical_line=False, cutoff=False, figure_size=np.array([[50., 50., 850., 850.]]),
        labels=("Linear", "Piecewise", "Simulation 3", "Simulation 4"), legend=True, length_simul=[], linewidth=2,
        log_normalize_graph=False, marg_h=np.array([[0.08, 0.055]]),
        mycolors=np.array([[0, .447, .741], [.85, .325, .098], [.929, .694, .125], [.494, .184, .556], [.466, .674, .188],
                           [.301, .745, .933], [.635, .078, .184]]), my_dir="OccBinSimul", mystyles=("-", "--", ":", "-."),
        mystst_simul_pos=False, ncols=3, normalization_point=1, nrows=3, print_emf=False, scale_y=False, scale_y1=True, scale_y2=True,
        simulname="occbin_simul", subplot_gap=0.07, threshold=10.0 ** -6, timeaxis=[], use_grid=True),
    "posterior_importance_sampling": dict(status=False, filter="pkf", orig_dname=None, orig_fname=None, orig_filter="linear",
                                          sub_draws=[]),
    "shock_decomp": dict(
        additive=False, curb_retrench=False, debug=False, init_in_others=False, init_names_=[], init_total=False, init2shocks=False,
        main_effect=False, main_effect_init=False, maxit=100, nfrcst=0, periods=60, check_ahead_periods=200, shocks_only=False,
        total_effect=False, conditional_only=True, use_shock_groups="", TINIT=_ml.DatesV(None, [])),
    "simul": dict(
        algo_truncation=1, debug=False, curb_retrench=False, endo_init=None, full_output=True, init_regime=[],
        init_binding_indicator=np.zeros((0, 0), bool), exo_pos=None, maxit=30, max_check_ahead_periods=np.inf, periods=100,
        check_ahead_periods=200, periodic_solution=False, periodic_solution_threshold=1, periodic_solution_strict=True,
        piecewise_only=False, reset_check_ahead_periods_in_new_period=False, reset_regime_in_new_period=False,
        restrict_state_space=False, SHOCKS=None, waitbar=True),
    "smoother": dict(
        curb_retrench=False, debug=False, fast=False, first_period_occbin_update=1, full_output=False, init_regime_history=[],
        init_binding_indicator=np.zeros((0, 0), bool), inversion_filter=False, linear_smoother=True, maxit=30,
        max_check_ahead_periods=np.inf, max_number_of_iterations=10, periods=3, check_ahead_periods=200, periodic_solution=False,
        piecewise_only=True, plot=True, status=True, store_results=True, waitbar=True),
    "graph": dict(steady_state=True),
}


def _value(v):
    if isinstance(v, dict):
        return Struct((k, _value(x)) for k, x in v.items())
    if isinstance(v, bool):
        return np.bool_(v)
    if isinstance(v, (int, float)):
        return _F(v)
    if isinstance(v, tuple):
        return Cell(list(v), (1, len(v)))
    if isinstance(v, list):
        return _empty()
    return v


def occbin_defaults(model, M) -> Struct:
    """``occbin.set_default_options(struct(), M_)``."""
    R = _R()
    d = _value(_DEFAULTS)
    d["plot_shock_decomp"].update(graph_simul=_char(None, ["total", "linear"], 1),
                                  graph_simul_zoom=_char(None, ["total", "piecewise", "linear"], 1))
    d["write_regimes"]["filename"] = f"{M['fname']}_occbin_regimes"
    d["irf"]["exo_names"] = R.cellstr(model.exo_names)
    d["posterior_importance_sampling"].update(orig_dname=M["dname"], orig_fname=M["fname"])
    d["simul"].update(endo_init=R.col(np.zeros(model.n_endo)), exo_pos=R.row(np.arange(model.n_exo) + 1.0),
                      SHOCKS=R.mat(np.zeros((1, model.n_exo))))
    return d


def _regimes(v, k):
    """``init_regime`` (a struct or struct array with ``regime`` / ``regimestart``, numbered with two constraints) as
    ``Occbin.simulate`` takes it, None if empty."""
    if isinstance(v, StructArray):
        elems = v.elems
    elif isinstance(v, Struct):
        elems = [v]
    elif np.size(v) == 0:
        return None
    else:
        raise MatlabError("scalar cannot be indexed with .")
    out = []
    for e in elems:
        per = []
        for j in range(k):
            suf = "" if k == 1 else str(j + 1)
            if "regime" + suf not in e or "regimestart" + suf not in e:
                raise MatlabError("invalid use of undefined value")
            per.append(([int(x) for x in _num(e["regime" + suf]).ravel(order="F")],
                        [int(x) for x in _num(e["regimestart" + suf]).ravel(order="F")]))
        out.append(per)
    return out or None


def surprise_elements(st):
    """The elements ``struct('exo_id', .., 'periods', p1:p2, 'value', ..)`` of a ``shocks(surprise)`` block (values evaluated)."""
    R = _R()
    for sh in st["surprise_shocks"]:
        for v in sh["values"]:
            yield sh["var"], R.row(np.arange(int(v["period1"]), int(v["period2"]) + 1.0)), R.row(v["evaluated"])


class OccbinMixin:
    # ------------------------------------------------------------------ state
    def _occbin_constraints_state(self, st):
        """OccbinConstraintsStatement::writeOutput: M_.occbin, and options_.occbin = set_default_options(struct(), M_).  The
        ``obc_*`` fields (pydyn's own) that MATLAB lines have set stay."""
        R = _R()
        m = self.model
        k = len(st["constraints"])
        self.set_M("occbin", R.tag_tree(Struct(constraint_nbr=_F(k), pswitch=R.row(
            [m._ip[f"occbin_{c['name']}_bind"] + 1.0 for c in st["constraints"]])), "M_.occbin"))
        old = self.options_.get("occbin")
        d = occbin_defaults(m, self.M_)
        self.set_options("occbin", R.tag_tree(d, "options_.occbin"))
        for k_, v in R.flatten(d).items():
            self._left_options["occbin." + k_] = v
        for k_, v in (old.items() if isinstance(old, Struct) else ()):
            if k_.startswith("obc_"):
                self.set_options("occbin." + k_, v)

    def _surprise_shocks_state(self, st):
        """ShocksSurpriseStatement::writeOutput: M_.surprise_shocks."""
        m = self.model
        elems = [Struct(exo_id=_F(m._ix[name] + 1.0), periods=per, value=val) for name, per, val in surprise_elements(st)]
        old = _empty() if st.get("overwrite") else self.M_["surprise_shocks"]
        n = len(elems)
        if n:
            old = _ml.sa_cat([old if _ml.sa_parts(old) and _ml.sa_parts(old)[1] else _empty(),
                              _ml.struct_array((n, 1), elems, ["exo_id", "periods", "value"])], 0)
        self.set_M("surprise_shocks", old)

    def _occbin_setup_options(self, M, options, given):
        """``[M_, options_] = occbin.setup(M_, options_, options_occbin_)``: options_ with the options ``given`` (dotted name: value)
        that setup.m copies, and the shocks of M_.surprise_shocks.  Returns the options_ and the names written."""
        from .occbin_filter import setup_copied
        R = _R()
        copied = setup_copied(self.model, given)
        new = {k: v for k, v in given.items() if k in copied}
        parts = _ml.sa_parts(M.get("surprise_shocks")) if "surprise_shocks" in M else None
        if parts and parts[1]:
            nx = self.model.n_exo
            el = [(_int(e["exo_id"]), _num(e["periods"]).ravel(order="F").astype(int), _num(e["value"]).ravel(order="F"))
                  for e in parts[1]]
            temp = np.zeros((max(int(p.max()) for _, p, _ in el), nx))
            for j, p, v in el:
                if v.size not in (1, p.size):
                    raise MatlabError(f"=: nonconformant arguments (op1 is {p.size}x1, op2 is 1x{v.size})")
                temp[p - 1, j - 1] = v
            idx = np.flatnonzero(~np.all(temp == 0, axis=0))
            new["simul.SHOCKS"] = R.mat(temp[:, idx])
            new["simul.exo_pos"] = R.row(idx + 1.0) if idx.size else np.zeros((1, 0))
        for k, v in new.items():
            options = R.struct_set(options, "occbin." + k, v)
        return options, new

    def _delete_surprise_shocks(self):
        """dynare_estimation_init.m: the OccBin filters and smoothers delete the content of earlier shocks(surprise) blocks."""
        R = _R()
        parts = _ml.sa_parts(self.M_.get("surprise_shocks"))
        if parts and parts[1]:
            nx = self.model.n_exo
            self.leave_options("occbin.simul.SHOCKS", R.mat(np.zeros((1, nx))))
            self.leave_options("occbin.simul.exo_pos", R.row(np.arange(nx) + 1.0))
            self.set_M("surprise_shocks", _empty())

    # ------------------------------------------------------------------ statements
    def st_occbin_setup(self, st):
        R = _R()
        self._occ_stmts = list(getattr(self, "_occ_stmts", [])) + [st]
        m = self.model
        m.options["occbin_setup"] = {**m.options.get("occbin_setup", {}), **(st.get("options") or {})}
        given = {k: R.option_value(v, k) for k, v in (st.get("options") or {}).items()}
        for k, v in self._occbin_setup_options(self.M_, self.options_, given)[1].items():
            self.leave_options("occbin." + k, v)

    def st_occbin_write_regimes_xls(self, st):
        """``+occbin/write_regimes_to_xls.m``: the regimes of oo_.occbin.<type>.regime_history in
        <dname>/Output/<filename>.xlsx, sheet Regimes."""
        from .xlswrite import write_sheet, XlsWriteError
        from .occbin_filter import regime_table
        from .dynare_bugs import dynare_bug
        R = _R()
        for k, v in (st.get("options") or {}).items():
            self.set_options("occbin." + k, R.option_value(v, k))
        kind = self.opt_raw("occbin.write_regimes.type")
        kind = "simul" if kind is None else str(kind)
        if kind.lower() not in ("simul", "smoother"):
            raise R.ResultsError("write_regimes_to_xls: output type can only be simul or smoother.")
        occ = self.oo_.get("occbin")
        part = occ.get(kind) if isinstance(occ, Struct) else None
        if not (isinstance(part, Struct) and "regime_history" in part):
            raise R.ResultsError("write_regimes_to_xls: the required field does not exist")
        history = part["regime_history"]
        history = [history] if isinstance(history, Struct) else list(history.elems)
        periods = self.opt_raw("occbin.write_regimes.periods")
        periods = [] if periods is None else [float(v) for v in np.asarray(farr(periods), float).ravel(order="F")]
        periods = periods or [float(i + 1) for i in range(len(history))]
        if len(periods) > len(history):
            raise R.ResultsError(f"write_regimes_to_xls: {len(periods)} periods asked, the regime history has {len(history)}")
        sufs = [""] if "regime" in history[0] else ["1", "2"]
        head = ["time"]
        for s in sufs:
            head += ["regime_sequence" + ("_" + s if s else ""), "starting_period_of_regime" + ("_" + s if s else "")]

        rh = [[tuple(np.asarray(farr(h[k + s]), float).ravel().tolist() for k in ("regime", "regimestart")) for s in sufs]
              for h in history]
        # write_regimes_to_xls.m labels the rows with ``periods`` but reads regime_history(tp), the tp-th period
        # (occbin-write-regimes-rows)
        replicate = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        labels = [int(p) for p in periods]
        if not all(1 <= t <= len(history) for t in labels):
            if not dynare_bug("occbin-write-regimes-rows", replicate, self.model):
                raise R.ResultsError(f"write_regimes_to_xls: periods must lie in 1..{len(history)} (the regime history has one entry "
                                     "per period with shocks); replicate_dynare_bugs=True labels the first regimes with them, as Dynare does")
            table = regime_table(rh[:len(labels)], dynare_indexing=True)
        else:
            table = regime_table(rh, labels, replicate_dynare_bugs=replicate, run=self.model)
        rows = [head] + [[time] + [row[k] for k in list(row)[1:]] for time, row in zip(periods, table)]
        name = self.opt_raw("occbin.write_regimes.filename")
        name = f"{self.name}_occbin_regimes" if name is None else str(name)
        path = self.dname_dir() / "Output" / f"{name}.xlsx"
        try:
            path.unlink(missing_ok=True)
            write_sheet(path, "Regimes", rows)
        except XlsWriteError as exc:
            raise R.ResultsError(f"occbin_write_regimes_xls: {exc}") from None

    def st_occbin_solver(self, st):
        """``[oo_.dr, oo_.occbin.simul] = occbin.solver(M_, options_, oo_.dr, ...)``."""
        R = _R()
        self._occ_stmts = list(getattr(self, "_occ_stmts", [])) + [st]
        self.model._exec_statement(st)
        for k, v in (st.get("options") or {}).items():
            self.leave_options("occbin." + k, R.option_value(v, k))
        dr, out, _ = self._occbin_solve("occbin_solver")
        if dr is not None:
            self.set_oo("dr", dr)
        prev = self.oo_.get("occbin")            # the other fields (unpacked simulations, smoother results) stay
        occ = prev if isinstance(prev, Struct) else R.rstruct("oo_.occbin")
        occ = R.struct_set(occ, "simul", out)
        news = self._occbin_news()
        if news is not None:
            occ = R.struct_set(occ, "news", news)
        elif "news" in occ:                      # an earlier occbin_solver with obc_method='news': not of this simulation
            occ = occ.clone()
            del occ["news"]
        self.set_oo("occbin", occ)
        if self._occ_run is not None:
            self._occbin_dynareobc(*self._occ_run)       # options_.occbin.obc_moments / obc_irf: oo_.occbin.moments / irfs

    def _occbin_news(self):
        """``oo_.occbin.news`` (docs/OBC_CONTRACT.md, section 6): what obc_method='news' / 'minnorm' adds to the simulation just made;
        None after OccBin's own solver."""
        if self._occ_run is None or getattr(self._occ_run[1], "news", None) is None:
            return None
        R = _R()
        ob, res, _ = self._occ_run
        nw = res.news
        st = R.rstruct("oo_.occbin.news")
        st["method"], st["horizon"] = str(nw["method"]), _F(float(nw["horizon"]))
        names = [c["name"] for c in self.model.occbin_constraints]
        st["constraints"] = Cell(names, (1, len(names)))
        st["wedges"] = R.mat(np.atleast_2d(nw["wedges"]))
        nper = st["wedges"].shape[0]
        st["status"] = Cell(["ok"] * nper, (nper, 1))         # a period without a solution stops the run
        st["formulation"] = str(nw["formulation"])
        solver = ob._news_solver
        d = getattr(solver, "m_diag", None)
        if d is None and hasattr(solver, "diagnostics"):         # depends on the parameters only, as the solver kept by ``ob``
            d = solver.m_diag = solver.diagnostics()
        if isinstance(d, dict):
            ds = R.rstruct("oo_.occbin.news.diagnostics")
            for k, v in ((k, v) for k, v in d.items() if k not in ("seconds", "level")):
                ds[k] = "undecided" if v is None else np.bool_(v) if isinstance(v, (bool, np.bool_)) else _F(float(v)) \
                    if np.isscalar(v) and not isinstance(v, str) else v
            st["diagnostics"] = ds
        for k in ("order", "linearisation", "pruning"):
            if k in nw:
                st[k] = nw[k] if isinstance(nw[k], str) else _F(float(nw[k]))
        if "approximation_point" in nw:
            st["approximation_point"] = R.col(nw["approximation_point"])
        return st

    def _occbin_dynareobc(self, ob, res, sim):
        """DynareOBC's simulated moments and averaged IRFs after ``occbin_solver``, when the mod file asks for them
        (``options_.occbin.obc_moments`` / ``obc_irf``): ``oo_.occbin.moments`` and ``oo_.occbin.irfs`` (with
        ``irfs_without_bounds`` and ``irfs_offsets``).  Nothing that ``stoch_simul`` stores is touched.
        ``sim``: the keywords of the run just made (options_.occbin.simul); a separate simulation starts afresh."""
        from . import obc_options as op
        from .obc import OBCError
        from .obc_irf import averaged_irfs, draw_shocks, irf_settings
        R = _R()
        m = self.model
        opts = {**op.native_options(m, op.MOMENT_FIELDS), **op.native_options(m, op.IRF_FIELDS)}
        moments, method = opts.get("obc_moments", False), opts.get("obc_irf", "occbin")
        unused = sorted(k for k in opts if (k.startswith("obc_moments_") and not moments)
                        or (k.startswith("obc_irf_") and method == "occbin"))
        if unused:
            raise R.ResultsError(f"occbin_solver: options_.occbin.{unused[0]} has no effect without "
                                 f"options_.occbin.{'obc_moments' if unused[0].startswith('obc_moments') else 'obc_irf'}")
        prev = self.oo_.get("occbin")
        occ = prev
        try:
            if moments:
                mres = res
                nper = opts.get("obc_moments_periods", 0)
                if nper:                              # a separate stochastic simulation, as stoch_simul(periods=)
                    rng = np.random.default_rng(opts.get("obc_irf_seed", 0))
                    kw = {k: v for k, v in sim.items() if k not in ("init", "init_regime", "init_binding_indicator")}
                    kw = {**kw, "periods": nper, "obc_moments": True, "obc_moments_drop": opts.get("obc_moments_drop", 100)}
                    mres = ob.simulate(draw_shocks(m.Sigma_e, (nper,), rng), **kw)
                if mres.moments is None:
                    raise ValueError("obc_moments: no moments were computed")
                st = R.rstruct("oo_.occbin.moments")
                mo = mres.moments
                for k in ("mean", "std", "variance", "skewness", "kurtosis", "binding_share"):
                    st[k] = R.col(mo[k])
                st["var"], st["corr"] = R.mat(mo["var"]), R.mat(mo["corr"])
                st["autocorr"] = Cell([R.mat(a) for a in mo["autocorr"]], (1, len(mo["autocorr"])))
                st["nobs"], st["drop"] = _F(float(mo["nobs"])), _F(float(mo["drop"]))
                occ = R.struct_set(occ, "moments", st)
            if method != "occbin":
                irfs = averaged_irfs(ob, periods=opts.get("obc_irf_periods", 40), shocksigns=("pos",),
                                     settings=irf_settings(native=opts), **op.native_options(m))
                for field, key in (("irfs", "piecewise"), ("irfs_without_bounds", "linear"), ("irfs_offsets", "offset")):
                    st = R.rstruct(f"oo_.occbin.{field}")
                    for (exo, _sign), v in irfs.items():
                        for j, name in enumerate(m.endo_names):
                            st[f"{name}_{exo}"] = R.row(v[key][:, j]) if key != "offset" else _F(float(v[key][j]))
                    occ = R.struct_set(occ, field, st)
        except (ValueError, NotImplementedError, OBCError) as exc:
            raise R.ResultsError(f"occbin_solver: {exc}") from None
        self.set_oo("occbin", occ)

    def _occbin_estimation_checks(self):
        """The option checks of initial_estimation_checks.m for OccBin."""
        ivf = self.opt_flag("occbin.likelihood.inversion_filter")
        for bad, why in ((self.opt_flag("prefilter"), "the prefilter option due to the sample mean generally not corresponding to the steady "
                                                      "state with an occasionally binding constraint."),
                         (not ivf and int(self.opt("kalman_algo", 0) or 0) in (2, 4), "the selected univariate Kalman filter."),
                         (self.opt_flag("fast_kalman_filter"), "the fast Kalman filter."),
                         (self.opt_flag("bayesian_irf"), "the bayesian_irf option."),
                         (self.opt_flag("moments_varendo"), "the moments_varendo option.")):
            if bad:
                msg = f"initial_estimation_checks:: OccBin is incompatible with {why}"
                raise _R().ResultsError(f"estimation: {msg}", matlab_message=msg)

    # ------------------------------------------------------------------ occbin.solver
    def _occbin_simul_options(self, options, k):
        """The keywords of ``Occbin.simulate`` for options_.occbin.simul (without SHOCKS), and pydyn's obc_* options."""
        from . import obc_options as _op
        R = _R()
        s = R.struct_get(options, "occbin.simul")
        if not isinstance(s, Struct):
            raise MatlabError("invalid use of a N_-D array in indexed assignment")

        def g(name):
            if name not in s:
                raise MatlabError(f"invalid use of undefined value (options_.occbin.simul.{name})")
            return s[name]

        def num(name, typ):
            a = _num(g(name)).ravel(order="F")
            if a.size != 1:
                raise MatlabError(f"options_.occbin.simul.{name} must be a scalar")
            return typ(a[0])
        out = {n: num(n, int) for n in ("periods", "maxit", "check_ahead_periods", "periodic_solution_threshold", "algo_truncation")}
        out["max_check_ahead_periods"] = num("max_check_ahead_periods", float)
        if "max_rule_size" in s:                       # pydyn's own
            out["max_rule_size"] = num("max_rule_size", float)
        out.update({n: num(n, bool) for n in ("curb_retrench", "periodic_solution", "periodic_solution_strict",
                                              "reset_check_ahead_periods_in_new_period", "reset_regime_in_new_period")})
        out["init_regime"] = _regimes(g("init_regime"), k)
        bi = _num(g("init_binding_indicator"))
        out["init_binding_indicator"] = None if bi.size == 0 else np.atleast_2d(bi).reshape(-1, k, order="F")
        init = _num(g("endo_init")).ravel(order="F")
        if init.size not in (0, self.model.n_endo):
            raise MatlabError(f"operator *: nonconformant arguments (op1 is {self.model.n_endo}x{self.model.n_endo}, op2 is {init.size}x1)")
        # the zeros that Dynare's defaults leave there are no start given by the user: without one, a run at order 2 or 3 or around
        # another point starts at its own point of approximation (order 1: the steady state, the same zeros)
        default = g("endo_init") is self._left_options.get("occbin.simul.endo_init")
        out["init"] = init if init.size and not default else None
        out.update(_op.native_options(self.model))
        return out, num("piecewise_only", bool)

    def _occbin_model(self, what):
        """The solved piecewise-linear model at the live parameters and steady state; kept while they do not change."""
        from .occbin import Occbin
        R = _R()
        m = self.model
        self.pull()
        if self.opt_flag("loglinear"):
            from .occbin_estimation import _LOGLINEAR_REFUSAL
            raise R.ResultsError(f"{what}: {_LOGLINEAR_REFUSAL}")
        key = (m.params.tobytes(), _num(self.oo_["steady_state"]).tobytes(), _num(self.oo_["exo_steady_state"]).tobytes(), self._qz())
        kept = getattr(self, "_occ_model", None)
        if kept is None or kept[0] != key:
            with quiet_numerics():
                ob = Occbin(m, qz_criterium=self._qz())
            if kept is not None and kept[0][0] == key[0]:
                # solver.m solves again only if M_.params has changed (persistent sto_M, sto_dr)
                old = kept[1]
                moved = not all(np.allclose(a, b, rtol=1e-10, atol=1e-12) for a, b in ((ob.ys, old.ys), (ob.P, old.P), (ob.Q, old.Q)))
                if moved and dynare_bug("occbin-persistent-steady-state", getattr(m, "_replicate_dynare_bugs", False), m):
                    return old, kept[2]
            kept = self._occ_model = (key, ob, self._make_dr(ob.ref, ob.ref.as_dr(), 1, self._qz()))
        return kept[1], kept[2]

    def _occbin_solve(self, what):
        """``[dr, out, ss] = occbin.solver(...)`` for the live M_, options_ and oo_."""
        from . import obc_options as _op
        from .occbin import OccbinError
        from .dynare_errors import get_error_message, info_from_exception
        R = _R()
        m = self.model
        k = len(m.occbin_constraints)
        self._occ_run = None
        out = R.rstruct("oo_.occbin.simul")
        ss = Struct()
        try:
            ob, dr = self._occbin_model(what)
        except (_BlanchardKahnError, _SteadyStateError) as exc:      # resol's info, print_info
            info = info_from_exception(exc)
            if not (self.opt_flag("noprint") and info and info[0]):
                raise self._info_error(what, exc) from None
            out["error_flag"] = R.row(info)
            return self._failed_dr(exc, self._qz()), out, ss
        except (ValueError, NotImplementedError) as exc:
            raise R.ResultsError(f"{what}: {exc}") from None
        sim, piecewise_only = self._occbin_simul_options(self.options_, k)
        s = self.options_["occbin"]["simul"]
        shocks, pos = np.atleast_2d(_num(s["SHOCKS"])), _num(s["exo_pos"]).ravel(order="F")
        if pos.size and (pos.min() < 1 or pos.max() > m.n_exo or np.any(pos != np.round(pos))):
            bad = pos[(pos < 1) | (pos > m.n_exo) | (pos != np.round(pos))][0]
            raise MatlabError(f"index (_,{bad:g}): out of bound {m.n_exo} (dimensions are {m.n_endo}x{m.n_exo})")
        if shocks.shape[1] != pos.size:
            raise MatlabError(f"operator *: nonconformant arguments (op1 is {m.n_endo}x{pos.size}, op2 is {shocks.shape[1]}x1): "
                              "the columns of options_.occbin.simul.SHOCKS and options_.occbin.simul.exo_pos do not match")
        out["shocks_sequence"] = s["SHOCKS"]
        out["exo_pos"] = s["exo_pos"]
        out["ys"] = R.col(ob.ys)
        try:
            with quiet_numerics():
                mom = {} if what != "occbin_solver" else _op.native_options(m, _op.MOMENT_FIELDS)
                if mom.pop("obc_moments_periods", 0):    # the moments come from a simulation of their own (_occbin_dynareobc)
                    mom = {}
                res = ob.simulate(shocks, exo_pos=pos.astype(int) - 1, **sim, **mom)
        except OccbinError as exc:
            # occbin.solver: print_info(error_flag, options_.noprint); under noprint it returns what out holds by then
            flag = int(getattr(exc, "error_flag", 0) or 0)
            if not flag:
                raise R.ResultsError(f"{what}: {exc}", matlab_message=str(exc)) from None
            if not self.opt_flag("noprint"):
                msg = get_error_message(flag)
                raise R.ResultsError(f"{what}: {msg} ({exc})", matlab_message=msg) from None
            out["error_flag"] = _F(float(flag))
            return dr, out, ss
        except (ValueError, NotImplementedError) as exc:
            raise R.ResultsError(f"{what}: {exc}", matlab_message=getattr(exc, "matlab_message", None)) from None
        ahead = int(sim["check_ahead_periods"])
        if ahead < 200 and not np.isfinite(sim["max_check_ahead_periods"]) and sim.get("obc_method", "occbin") == "occbin" \
                and sim.get("obc_order", 1) == 1:
            try:
                with quiet_numerics():
                    gap = float(np.max(np.abs(ob.simulate(shocks, exo_pos=pos.astype(int) - 1, **{**sim, "check_ahead_periods": 200}).piecewise - res.piecewise)))
            except (OccbinError, ValueError):
                gap = 0.0
            if gap > 1e-9:
                from .occbin import short_window_message
                short_window_message(what, "simul_check_ahead_periods", ahead, f"the path differs by up to {gap:.2g} from that with 200 periods.")
        out["piecewise"] = R.mat(res.piecewise)
        out["regime_history"] = self._occbin_regime_grid(res.regime_history, "oo_.occbin.simul.regime_history", ob.k)
        if not piecewise_only:
            out["linear"] = R.mat(res.linear)
        out["error_flag"] = _F(float(res.error_flag))
        self._occ_rules = res.ss
        self._occ_run = (ob, res, sim)
        return dr, out, ss

    def _run_with_structs(self, structs, fn):
        """``fn()`` with the global structs replaced by the values given, which are put back afterwards."""
        saved = {k: self.I.globals[k] for k in ("M_", "options_", "oo_")}
        try:
            for k, v in structs.items():
                self.set_global(k, v)
            return fn()
        except _R().ResultsError as exc:
            if exc.matlab_message is None:
                raise
            raise MatlabError(exc.matlab_message) from None            # an error of Dynare's own: try/catch sees it
        finally:
            for k, v in saved.items():
                self.I.globals[k] = v

    def fn_occbin_solver(self, args, nargout):
        """``[dr, out, ss] = occbin.solver(M_, options_, dr, steady_state, exo_steady_state, exo_det_steady_state)``."""
        R = _R()
        if len(args) != 6 or not all(isinstance(a, Struct) for a in args[:2]):
            raise MatlabError("Invalid call to occbin.solver")
        oo = R.struct_set(R.struct_set(self.oo_, "steady_state", args[3]), "exo_steady_state", args[4])
        dr, out, _ = self._run_with_structs({"M_": args[0], "options_": args[1], "oo_": oo}, lambda: self._occbin_solve("occbin.solver"))
        ss = Struct()
        if nargout > 2 and "piecewise" in out:
            T, Rm, C = (np.stack([np.asarray(r[j], float) for r in self._occ_rules], axis=-1) for j in range(3))
            if T.shape[2] == 1:
                T, Rm = T[:, :, 0], Rm[:, :, 0]
            ss = Struct(T=T, R=Rm, C=C)
        return [dr, out, ss][:max(nargout, 1)]

    def fn_occbin_setup(self, args, nargout):
        """``[M_, options_] = occbin.setup(M_, options_, options_occbin_)``."""
        if len(args) != 3 or not all(isinstance(a, Struct) for a in args):
            raise MatlabError("Invalid call to occbin.setup")
        return [args[0], self._occbin_setup_options(args[0], args[1], _R().flatten(args[2]))[0]][:max(nargout, 1)]

    def fn_occbin_plot_regimes(self, args, nargout):
        """``occbin.plot_regimes(regime_history, M_, options_)``."""
        if len(args) != 3 or nargout > 0:
            raise MatlabError("Invalid call to occbin.plot_regimes")
        self.fig_occbin_regimes(args[0])
        return []

    def fn_occbin_plot_irfs(self, args, nargout):
        """``occbin.plot_irfs(M_, irfs, options_, var_list)``."""
        if len(args) != 4 or nargout > 0:
            raise MatlabError("Invalid call to occbin.plot_irfs")
        _M, irfs, options, var_list = args
        names = [str(x) for x in var_list.items] if isinstance(var_list, Cell) else [str(var_list)] if np.size(var_list) else []
        self.fig_occbin_irfs(irfs, options, names)
        return []

    def fn_occbin_irf(self, args, nargout):
        """``irfs = occbin.irf(M_, oo_, options_)`` (irf.m)."""
        R = _R()
        if len(args) != 3 or not all(isinstance(a, Struct) for a in args):
            raise MatlabError("Invalid call to occbin.irf")
        M, oo, options = args
        m = self.model
        o = R.struct_get(options, "occbin.irf")
        if not isinstance(o, Struct):
            raise MatlabError("invalid use of undefined value")
        for k, v in (("init_regime", o["init_regime"]), ("check_ahead_periods", o["check_ahead_periods"]), ("maxit", o["maxit"]),
                     ("periods", options["irf"])):
            options = R.struct_set(options, "occbin.simul." + k, v)
        nper, t0 = _int(options["irf"]), _int(o["t0"])
        base = np.zeros((nper + 1, m.n_exo))
        init = _empty()
        if t0:
            sm = R.struct_get(oo, "occbin.smoother")
            if not isinstance(sm, Struct):
                raise MatlabError("occbin.irfs: smoother must be run before requesting GIRFs based on smoothed results")
            if "etahat" not in sm:
                raise MatlabError("occbin.irfs: GIRFs based on smoothed results need the smoother's results, which "
                                  "options_.occbin.smoother.store_results = false left out of oo_")
            base[0] = _num(sm["etahat"])[:, t0]
            init = R.col(_num(sm["alphahat"])[_num(oo["dr"]["inv_order_var"]).ravel(order="F").astype(int) - 1, t0 - 1])
        options = R.struct_set(options, "occbin.simul.endo_init", init)

        def solve(shocks):
            opts = R.struct_set(options, "occbin.simul.SHOCKS", R.mat(shocks))
            return self._run_with_structs({"M_": M, "options_": opts, "oo_": oo}, lambda: self._occbin_solve("occbin.irf"))[1]

        def paths(out):
            if "linear" not in out:
                raise MatlabError("invalid use of undefined value")
            return {f: np.atleast_2d(_num(out[f])) for f in ("linear", "piecewise")}
        out = solve(base)
        if "piecewise" not in out:
            raise MatlabError("occbin.irfs: could not compute the solution")
        b = paths(out)
        names, signs = ([str(x) for x in (o[f].items if isinstance(o[f], Cell) else [o[f]])] for f in ("exo_names", "shocksigns"))
        unknown = [n for n in names if n not in m._ix]
        if unknown:
            raise MatlabError(f"=: nonconformant arguments (op1 is 1x1, op2 is 0x0): options_.occbin.irf.exo_names: {unknown[0]} is not "
                              "an exogenous variable")
        idx = [m._ix[n] for n in names]
        size = _num(o["shocksize"]).ravel(order="F")
        if size.size == 0:
            size = np.sqrt(np.diag(_num(M["Sigma_e"]).reshape(m.n_exo, m.n_exo))[idx])
            size[size < 1e-9] = 0.01
        if size.size == 1:
            size = np.repeat(size, len(idx))
        if size.size < len(idx):
            raise MatlabError(f"index ({size.size + 1}): out of bound {size.size}")
        irfs = {"linear": Struct(), "piecewise": Struct()}
        if "pos" not in signs:
            warnings.warn("occbin.irf returns nothing without 'pos' among options_.occbin.irf.shocksigns, as in Dynare 7.2: write "
                          "shocksigns={'pos','neg'} and use the fields that end in _neg")
        for sign in signs:
            for j, sz in zip(idx, size):
                sh = base.copy()
                # ismember('pos', shocksigns{i}): the sign is one of the two words, anything else leaves the shocks as they are
                sh[0, j] += sz if sign == "pos" else (-sz if sign == "neg" else 0.0)
                hit = solve(sh)
                if "piecewise" not in hit:
                    raise MatlabError("'skip' undefined")
                h = paths(hit)
                if "pos" in signs:                         # irf.m stores the responses (of both signs) only if 'pos' is among the signs
                    for i, v in enumerate(m.endo_names):
                        for f in ("piecewise", "linear"):
                            irfs[f][f"{v}_{m.exo_names[j]}_{sign}"] = R.col(h[f][:, i] - b[f][:, i])
        return [Struct(linear=irfs["linear"], piecewise=irfs["piecewise"])]

    def _occbin_forecast_options(self, opts, horizon):
        """options_.occbin.forecast as (a function that reads one of its fields, the keywords of :func:`occbin_forecast`)."""
        R = _R()
        m = self.model
        k = len(m.occbin_constraints)
        g = lambda k, d=None: (lambda v: d if v is None or (isinstance(v, np.ndarray) and v.size == 0) else R.py_value(v))(
            R.struct_get(opts, "occbin.forecast." + k))
        sh = R.struct_get(opts, "occbin.forecast.SHOCKS0")
        shocks = None
        if isinstance(sh, np.ndarray) and sh.size:
            shocks = np.asarray(sh, float)
        elif isinstance(sh, Cell) and len(sh.items):
            # forecast.m: n_shocks = size(shocks_input,1), and shocks_input{j} counts down the first column
            rows = sh.shape[0]
            elems = list(sh.items)
            if len(elems) > rows and dynare_bug("occbin-forecast-row-cell", getattr(m, "_replicate_dynare_bugs", False), m):
                elems = elems[:rows]
            if not all(isinstance(c, Cell) and len(c.items) >= 2 for c in elems):
                raise MatlabError("occbin.forecast: options_.occbin.forecast.SHOCKS0 must be a cell {{'shock',[values]};{..}} or a matrix")
            shocks = [(str(c.items[0]), _num(c.items[1]).ravel(order="F")) for c in elems]
        if shocks is not None:
            sizes = {shocks.shape[1]} if isinstance(shocks, np.ndarray) and shocks.ndim == 2 else \
                {v.size for _, v in shocks} if isinstance(shocks, list) else {1}
            if len(sizes) == 1 and not sizes <= {1, horizon}:
                raise MatlabError(f"=: nonconformant arguments (op1 is {horizon}x1, op2 is 1x{sizes.pop()}): options_.occbin.forecast."
                                  "SHOCKS0 must hold one value, or one for every period of the forecast, for each shock")
        saved = self.I.globals["options_"]
        self.set_global("options_", opts)
        try:
            sim, _ = self._occbin_simul_options(opts, k)
        finally:
            self.I.globals["options_"] = saved
        for name in ("init", "init_regime", "init_binding_indicator"):       # forecast.m sets them itself
            sim.pop(name)
        fr = R.struct_get(opts, "occbin.forecast.frcst_regimes")
        return g, dict(shocks=shocks, maxit=int(g("maxit", 30)), check_ahead_periods=int(g("check_ahead_periods", 30)),
                       simul_options=sim, frcst_regimes=None if fr is None else _regimes(fr, k))

    def fn_occbin_forecast(self, args, nargout):
        """``[forecast, error_flag, yf] = occbin.forecast(options_, M_, dr, ys, exo_ys, exo_det_ys, horizon)`` for the
        model of the .mod file at its current parameters."""
        from .occbin_forecast import occbin_forecast, STATISTICS
        R = _R()
        m = self.model
        if len(args) != 7:
            raise R.ResultsError("occbin.forecast needs seven arguments")
        horizon = int(np.asarray(farr(args[6])).ravel()[0])
        self.pull()
        opts = args[0]
        k = len(m.occbin_constraints)
        g, fo = self._occbin_forecast_options(opts, horizon)
        eh = np.asarray(farr(args[1]["endo_histval"]), float)
        if eh.size == 0:
            raise R.ResultsError("occbin.forecast: M_.endo_histval is empty (set the initial state first)")
        ob = self._occbin_model("occbin.forecast")[0]
        with quiet_numerics():
            fc = occbin_forecast(ob, horizon, eh.reshape(eh.shape[0], -1, order="F")[:, 0],
                                 replic=int(g("replic", 0)), qmc=bool(g("qmc", 0)),
                                 conf_sig=float(R.py_value(R.struct_get(opts, "forecasts.conf_sig")) or 0.9),
                                 sigma_e=np.asarray(farr(args[1]["Sigma_e"]), float), rng=self.rng, **fo)
        if fc.replic == 0 and fc.error_flag:
            from .dynare_errors import get_error_message
            raise MatlabError("'forecast' undefined" if self.opt_flag("noprint") else get_error_message(int(fc.error_flag)))
        out = R.rstruct("forecast")
        for fld in ("linear", "piecewise"):
            d = R.rstruct(f"forecast.{fld}")
            for stat, per in getattr(fc, fld).items():
                sv = R.rstruct(f"forecast.{fld}.{stat}")
                for nm, v in per.items():
                    sv[nm] = R.mat(v) if np.ndim(v) == 2 else R.col(v)
                d[stat] = sv
            out[fld] = d
        out["regimes"] = self._forecast_regimes(fc, k)
        if fc.replic:                                        # one flag per replication
            flags = np.ones((fc.replic, 1), bool)
            flags[np.asarray(fc.successful, int)] = False
        res = [out, R.ret(flags.astype(float)) if fc.replic else _F(float(fc.error_flag))]
        res.append(R.mat(fc.yf) if fc.yf is not None else np.zeros((0, 0)))
        return res[:max(nargout, 1)]

    # ------------------------------------------------------------------ occbin.shock_decomposition
    def fn_occbin_shock_decomposition(self, args, nargout):
        """``oo_ = occbin.shock_decomposition(oo_, M_, options_, vname)`` (+occbin/shock_decomposition.m): the smoothed variables of
        OccBin's smoother split into the shocks with the rules of each period's regime (oo_.occbin.smoother.decomp, .wdecomp,
        .init_decomp), and the linear smoother's with the rules of the reference regime (oo_.occbin.linear_smoother).
        ``vname`` is checked and, as in Dynare, selects nothing."""
        from .occbin_filter import OccbinSmootherResult, occbin_shock_decomposition
        R = _R()
        if len(args) not in (3, 4) or not all(isinstance(a, Struct) for a in args[:3]):
            raise MatlabError("Invalid call to occbin.shock_decomposition")
        oo, M, options = args[:3]
        opts = R.struct_get(options, "occbin.shock_decomp")
        sm, lin = (R.struct_get(oo, "occbin." + k) for k in ("smoother", "linear_smoother"))
        need = ("alphahat", "etahat", "T0", "R0")
        if not isinstance(opts, Struct) or not isinstance(sm, Struct) or not isinstance(lin, Struct) \
                or any(k not in s for s in (sm, lin) for k in need) or "C0" not in sm:
            raise MatlabError("invalid use of undefined value: occbin.shock_decomposition needs the results of OccBin's smoother in "
                              "oo_.occbin.smoother and oo_.occbin.linear_smoother (calib_smoother, or estimation with the smoother option; "
                              "the inversion filter's smoother does not store them)")
        groups = opts.get("use_shock_groups")
        if isinstance(groups, str) and groups and not isinstance(R.struct_get(M, "shock_groups." + groups), Struct):
            raise MatlabError(f"invalid use of undefined value: there is no shock_groups block named {groups}")
        for v in args[3].items if len(args) == 4 and isinstance(args[3], Cell) else ():
            it = v.items if isinstance(v, Cell) else ()
            if len(it) > 1 and str(it[1]).lower() == "aoa" and (len(it) < 4 or str(it[3]).lower() not in ("flow", "deflator", "stock")):
                raise MatlabError("wrong var type for aoa decomp")
        dr = oo["dr"]
        ov, inv = (_num(dr[k]).ravel(order="F").astype(int) - 1 for k in ("order_var", "inv_order_var"))
        endo, exo = ([str(x) for x in M[k].items] for k in ("endo_names", "exo_names"))
        init_names = opts.get("init_names_")
        init_names = [str(x) for x in init_names.items] if isinstance(init_names, Cell) else [init_names] if isinstance(init_names, str) and init_names else []
        for v in init_names:
            if v not in endo:
                raise MatlabError(f"=: nonconformant arguments (op1 is 1x1, op2 is 0x0): options_.occbin.shock_decomp.init_names_: {v} is not "
                                  "an endogenous variable")

        def pages(v, cols):
            return np.moveaxis(np.asarray(v, float).reshape(n, cols, -1, order="F"), -1, 0)
        n, nexo = len(endo), len(exo)
        alpha, eta, la, le = (np.atleast_2d(_num(x)) for x in (sm["alphahat"], sm["etahat"], lin["alphahat"], lin["etahat"]))
        TT, RR, CC = pages(sm["T0"], n), pages(sm["R0"], nexo), np.atleast_2d(_num(sm["C0"])).T
        P, Q = _num(lin["T0"]), _num(lin["R0"]).reshape(n, nexo)
        nobs = eta.shape[1]
        if opts.get("debug") is not None and bool(np.all(_num(opts["debug"]))):
            again = alpha[:, :1]
            for j in range(1, nobs):
                again = np.hstack([again, (TT[j] @ again[:, -1] + RR[j] @ eta[:, j] + CC[j])[:, None]])
            err = float(np.max(np.abs(alpha - again)))
            if err > 1e-8:
                print(f"WARNING CHECK SMOOTHER:\nsimulated model with smoothed shocks differs from stored smoother by {err:.5g}")
            else:
                print("CHECK SMOOTHER OK:\nsimulated model with smoothed shocks differs from stored smoother by less than 1e-8 "
                      f"(err={err:.5g})")
        ahead = _num(opts.get("nfrcst", 0.0)).ravel()
        ahead = int(ahead[0]) if ahead.size else 0
        if ahead > 0:
            if dynare_bug("occbin-decomposition-forecast-stops", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
                raise MatlabError(f"oo_(_,{nobs + ahead}): out of bound {nobs} (dimensions are {n}x{nobs})")
            alpha, eta, la, le, TT, RR, CC = self._occbin_after_sample(ahead, opts, options, inv, ov, P, Q, alpha, eta, la, le, TT, RR, CC)
        res = OccbinSmootherResult(smoothed=alpha.T, shocks=eta.T, updated=None, filtered=None, smoothed0=None, regime_history=None,
                                   realtime_regime_history=None, linear_smoothed=la.T, linear_shocks=le.T)
        res.TT, res.RR, res.CC = TT, RR, CC
        d = occbin_shock_decomposition(res, P, Q, [endo[i] for i in ov], exo, tinit=self._occbin_first_period(opts, options, nobs + ahead))
        out = oo
        for path, key in (("linear_smoother.decomp", "linear"), ("linear_smoother.init_decomp", "linear_init"),
                          ("smoother.decomp", "decomp"), ("smoother.init_decomp", "init_decomp"), ("smoother.wdecomp", "wdecomp")):
            z = d[key].z[inv]
            if key in ("linear_init", "init_decomp"):
                z = z[:, inv]                          # inv_order_var drops the two last columns (all shocks, and the variable)
            out = R.struct_set(out, "occbin." + path, R.mat(z))
        return [out]

    def _occbin_after_sample(self, ahead, opts, options, inv, ov, P, Q, alpha, eta, la, le, TT, RR, CC):
        """The ``ahead`` periods after the sample for the decomposition: no shocks, the linear path from the linear smoother's last state,
        and OccBin's solution from the piecewise smoother's (its regimes and rules; ``check_ahead_periods`` and ``maxit`` of
        options_.occbin.shock_decomp).  Everything in decision-rule order."""
        from .occbin import OccbinError
        R = _R()
        ob = self._occbin_model("occbin.shock_decomposition")[0]
        for key in ("maxit", "check_ahead_periods"):
            if key in opts:
                options = R.struct_set(options, "occbin.simul." + key, opts[key])
        kw, _ = self._run_with_structs({"options_": options}, lambda: self._occbin_simul_options(options, len(self.model.occbin_constraints)))
        kw.update(init=alpha[inv, -1], init_regime=None, init_binding_indicator=None, periods=ahead, obc_method="occbin")
        for k in [k for k in kw if k.startswith("obc_") and k != "obc_method"]:
            del kw[k]
        nexo, last = eta.shape[0], alpha.shape[1]
        try:
            with quiet_numerics():
                fc = ob.simulate(np.zeros((ahead, nexo)), **kw)
        except OccbinError as exc:
            raise MatlabError(f"occbin.shock_decomposition: no solution for the {ahead} periods after the sample: {exc}") from None
        z = (fc.piecewise[:ahead] - ob.ys)[:, ov].T
        linear = np.empty((la.shape[0], ahead))
        x = la[:, -1]
        for t in range(ahead):
            linear[:, t] = x = P @ x
        rules = list(fc.ss)
        ix = np.ix_(ov, ov)
        zero = np.zeros((nexo, ahead))
        return (np.hstack([alpha, z]), np.hstack([eta, zero]), np.hstack([la, linear]), np.hstack([le, zero]),
                np.concatenate([TT[:last], np.stack([np.asarray(r[0], float)[ix] for r in rules])]),
                np.concatenate([RR[:last], np.stack([np.asarray(r[1], float)[ov] for r in rules])]),
                np.concatenate([CC[:last], np.stack([np.asarray(r[2], float)[ov] for r in rules])]))

    def _occbin_first_period(self, opts, options, gend):
        """``tinit`` of shock_decomposition.m: the period of options_.occbin.shock_decomp.TINIT (a date; the sample starts in 0Q1, moved by
        T(first_obs) years where the data file holds a variable T), 1 if it is empty or outside the sample."""
        R = _R()
        year = 0
        file = options.get("datafile")
        try:
            if not isinstance(file, str) or not file:
                raise MatlabError("load: there is no data file")
            data = self.fn_load([file, "T"], 1)
            data = data[0] if isinstance(data, (list, tuple)) and data else data
            if isinstance(data, Struct) and "T" in data:
                first = R.struct_get(options, "first_obs")
                first = int(np.nan_to_num(_num(1.0 if first is None else first).ravel()[0], nan=1.0))
                year = float(_num(data["T"]).ravel(order="F")[first - 1])
        except (MatlabError, _ml.Unsupported, OSError) as exc:
            print(f"occbin.shock_decomposition: no dates (a variable T) are read from the data file, and the sample starts in 0Q1 "
                  f"({exc}; Dynare 7.2 stops where it cannot load the file)")
        want = opts.get("TINIT")
        if not isinstance(want, _ml.DatesV) or not want.ndat or want.freq != 4:
            return 1
        at = int(want.time[0]) - int(year * 4)               # 0Q1 is 1
        return at if 1 <= at <= gend else 1

    def fn_occbin_squeeze_shock_decomposition(self, args, nargout):
        """``[oo_, options_] = occbin.squeeze_shock_decomposition(M_, oo_, options_, sd_vlist)``: the decompositions in oo_, those of
        occbin.shock_decomposition too, keep the listed variables."""
        R = _R()
        if len(args) != 4 or not all(isinstance(a, Struct) for a in args[:3]):
            raise MatlabError("Invalid call to occbin.squeeze_shock_decomposition")
        M, oo, options, names = args
        plot = options.get("plot_shock_decomp")
        if not isinstance(plot, Struct):
            raise MatlabError("structure has no member 'plot_shock_decomp'")            # (without q2a there Dynare stops: occbin-squeeze-needs-q2a)
        names = [str(x) for x in names.items] if isinstance(names, Cell) else str(names).split()
        done = {}

        def squeeze():
            self.st_squeeze_shock_decomposition(dict(statementName="squeeze_shock_decomposition", symbol_list=names))
            done["oo_"] = self.oo_
        self._run_with_structs({"M_": M, "oo_": oo, "options_": options}, squeeze)
        oo = done["oo_"]
        info = oo.get("shock_decomposition_info")
        if not isinstance(info, Struct) or "i_var" not in info:
            raise MatlabError("invalid use of undefined value")
        i_var = _num(info["i_var"]).ravel(order="F").astype(int) - 1
        options = R.struct_set(options, "occbin.shock_decomp.i_var", info["i_var"])
        for part, fields in (("smoother", ("decomp", "wdecomp")), ("linear_smoother", ("decomp",)), ("smoother", ("init_decomp",)),
                             ("linear_smoother", ("init_decomp",))):
            for f in fields:
                z = R.struct_get(oo, f"occbin.{part}.{f}")
                if z is not None and np.ndim(z) == 3:
                    oo = R.struct_set(oo, f"occbin.{part}.{f}", R.mat(np.asarray(z, float)[i_var]))
        return [oo, options][:max(nargout, 1)]

    def _forecast_regimes(self, fc, k):
        """forecast.regimes: the regime history, one row per replication up to the last one that succeeded (a failed one has [])."""
        if not fc.replic:
            return self._occbin_regime_grid(fc.regimes, "forecast.regimes", k)
        rows = list(fc.regimes)
        while rows and rows[-1] is None:
            rows.pop()
        if not rows:
            raise MatlabError("'frcst_regime_history' undefined")
        grids = {i: self._occbin_regime_grid(r, "forecast.regimes", k) for i, r in enumerate(rows) if r is not None}
        g0 = next(iter(grids.values()))
        none = Struct((f, _empty()) for f in g0.fields)
        nper = g0.shape[1]
        return _ml.struct_array((len(rows), nper), [grids[i].elems[t] if i in grids else none for t in range(nper) for i in range(len(rows))],
                                g0.fields)

    def fn_unpack_simulations(self, args, nargout):
        """``oo_ = occbin.unpack_simulations(M_, oo_, options_)``."""
        R = _R()
        m = self.model
        if len(args) != 3 or not all(isinstance(a, Struct) for a in args):
            raise MatlabError("Invalid call to occbin.unpack_simulations")
        occ = args[1].get("occbin")
        if not isinstance(occ, Struct) or "simul" not in occ:
            raise R.ResultsError("occbin.unpack_simulations: oo_.occbin.simul is empty: run occbin_solver first")
        sim = occ["simul"]
        lin, pw, ys = (np.asarray(farr(sim[k]), float) for k in ("linear", "piecewise", "ys"))
        ys = ys.ravel(order="F")
        out = {"endo_linear": R.rstruct("oo_.occbin.endo_linear"), "endo_piecewise": R.rstruct("oo_.occbin.endo_piecewise"),
               "endo_ss": R.rstruct("oo_.occbin.endo_ss")}
        for i, v in enumerate(m.endo_names):
            out["endo_linear"][v] = R.col(lin[:, i])
            out["endo_piecewise"][v] = R.col(pw[:, i])
            out["endo_ss"][v] = _F(float(ys[i]))
        ex = R.rstruct("oo_.occbin.exo")
        sh = np.atleast_2d(_num(args[2]["occbin"]["simul"]["SHOCKS"]))
        for k in range(_num(sim["exo_pos"]).size):
            if k >= sh.shape[1]:
                raise MatlabError(f"index (_,{k + 1}): out of bound {sh.shape[1]} (dimensions are {sh.shape[0]}x{sh.shape[1]})")
            ex[m.exo_names[k]] = R.col(sh[:, k])           # unpack_simulations indexes the names by position
        out["exo"] = ex
        new = R.rstruct("oo_.occbin")
        for k, v in occ.items():
            new[k] = v
        new.update(out)
        return [R.struct_set(args[1], "occbin", new)]
