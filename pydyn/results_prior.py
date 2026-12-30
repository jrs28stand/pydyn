# This file is part of pydyn.
#
# It follows matlab/cli/prior.m, matlab/estimation/prior_sampler.m, prior_analysis.m, optimize_prior.m, print_table_prior.m and
# the prior part of set_prior.m of Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The ``prior`` command, ``prior_sampler`` and ``compute_moments_varendo('prior', ...)`` of the results mode (``pydyn.dynare()``).

Files, under ``<fname>/prior`` (all of them through the sandbox ledger of the run, as every file pydyn writes):

* ``definition.mat``: ``bayestopt_`` as ``set_prior.m`` saves it (written when absent or changed);
* ``draws/prior_draws<k>.mat``: ``pdraws`` (the parameter draws, ``info`` and, with ``drsave``, the decision rules) and
  ``estim_params_``; the draws come from :mod:`pydyn.prior_sampler` (``dprior.draw``): the gamma, beta and inverse gamma priors
  from ``randg``, the Weibull prior from ``rande``, which Octave does not seed: use :mod:`pydyn.replay` to follow a recorded run;
* ``<fname>_endogenous_variables_prior_draws.mat`` (``prior moments(distribution)``), ``moments/*`` (not written: pydyn computes
  the moments of ``compute_moments_varendo('prior')`` from the draws in memory).
"""
from __future__ import annotations

import math
import re
import warnings

import numpy as np

from .matlab import Struct, _F, farr
from .dynare_bugs import dynare_bug


def _R():
    from . import results
    return results


#: ``prior`` sub-commands (``matlab/cli/prior.m``); ``irfs(distribution)`` is accepted by the preprocessor and ignored by Dynare 7.2
PRIOR_WORDS = ("plot", "table", "moments", "simulate", "optimize", "moments(distribution)", "irfs(distribution)")

_PRIOR_NAMES = ("Beta", "Gamma", "Gaussian", "Inverted Gamma", "Uniform", "Inverted Gamma -- 2", "Dirichlet", "Weibull")


def _f46(x):
    """``%6.4f`` as Octave prints it (Inf, -Inf, NaN)."""
    x = float(x)
    if np.isnan(x):
        return "   NaN"
    if np.isinf(x):
        return "   Inf" if x > 0 else "  -Inf"
    return f"{x:6.4f}"


def _num2str(x):
    """Octave's ``num2str`` of a real scalar (NaN and Inf as ``NaN`` and ``Inf``)."""
    from .mh_files import _num2str as f
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return f(x)


#: the solutions of the draws of one ``prior`` command are kept for its moments and responses up to this many bytes; the draws
#: beyond are solved again
SHARED_RULES_BYTES = 100_000_000

#: a steady-state .m file that may print does so at every solution, as before
_PRINTS = re.compile(r"\b(disp|display|f?printf|puts|fputs|fdisp|warning)\b")


class SharedRules:
    """The solutions ``prior_sampler`` found, for the moments and responses of the same draws (:func:`posterior_moments._solve_at`).

    ``config`` is everything besides the draw that the solution depends on (:meth:`make_config`): a lookup compares it, so that a
    change of an option, of a parameter that is not estimated or of an initial value makes the draws be solved again."""

    def __init__(self, est, qz, loglinear):
        self.est = est
        self.config = self.make_config(est)
        o = est.options
        #: one decomposition may serve the info code (options of the estimation) and the stored rules (options_)
        self.usable = (self.config is not None and float(o["qz_criterium"]) == float(qz) and bool(o["loglinear"]) == bool(loglinear))
        self.checked = False
        self.kept, self.bytes = {}, 0

    @staticmethod
    def make_config(est):
        from . import bytecode, optimal_policy, options as _opt, steady
        from .perturbation import QZ_ZERO_THRESHOLD, SOLVER, aim_solver_set
        m, o = est.model, est.options
        if (est._reuse_plan() is None or hasattr(est, "full_order2_rules") or optimal_policy.is_ramsey(m) or bytecode.uses_bytecode(m)
                or getattr(m, "_reduction_default", None) is not None or aim_solver_set(m) or SOLVER != "reduced" or m._ext_names):
            return None
        f = getattr(m, "steady_state_file", None) if m.steady_state_model is None else None
        if f is not None and any(_PRINTS.search(p.read_text(errors="replace")) for p in f.parent.glob("*.m")):
            return None
        zero = [QZ_ZERO_THRESHOLD if z is None else float(z) for z in (o["qz_zero_threshold"], _opt.qz_zero_threshold(m))]
        if zero[0] != zero[1]:
            return None
        return (float(o["qz_criterium"]), zero[0], bool(o["loglinear"]), est._ss_context_key(), np.array(m.params, float).tobytes(),
                tuple(est.names), repr(sorted(_opt._kept(m, _opt.STEADY_KINDS)[1].items())), repr(getattr(m, "matlab_options_log", None)),
                steady.DYNARE_CHECKS)

    def put(self, theta, sol):
        G = sol.G[:, sol.state_var]                      # (the other columns are zero)
        size = sum(a.nbytes for a in (sol.ys, G, sol.H, sol.params, sol.steady_state)) + 8 * len(theta) + 1000
        if self.bytes + size > SHARED_RULES_BYTES:
            return
        self.bytes += size
        self.kept[theta.tobytes()] = (sol.ys.copy(), G, sol.H.copy(order="K"), sol.params.copy(), sol.steady_state.copy(), sol.order_var,
                                      sol.state_var, sol.loglinear)

    def lookup(self, est):
        """``rules(theta)`` for :func:`posterior_moments.prior_moments_distribution`, or None when something has changed."""
        if est is not self.est or not self.kept or self.make_config(est) != self.config:
            return None
        from .perturbation import FirstOrderSolution
        n = est.model.n_endo

        def rules(theta):
            k = self.kept.get(np.asarray(theta, float).tobytes())
            if k is None:
                return None
            ys, Gs, H, params, levels, order_var, state_var, loglinear = k
            G = np.zeros((n, n))
            G[:, state_var] = Gs
            return FirstOrderSolution(ys=ys, G=G, H=H, order_var=order_var, state_var=state_var, eigenvalues=None, jacobian=None,
                                      params=params, loglinear=loglinear, steady_state=levels)
        return rules


class PriorMixin:
    # ------------------------------------------------------------------ files
    def _prior_base(self):
        from .mh_files import MHStore
        s = MHStore(self)
        return s, self.dname_dir() / "prior"                # M_.dname (the dirname option), like set_prior.m

    def _write_prior_definition(self, est):
        """``set_prior.m``: ``<fname>/prior/definition.mat`` (``bayestopt_``), written when it is absent or the prior has changed
        (``any(bayestopt_.p1 - old.p1)`` ...; Octave's ``any`` does not count a NaN difference, as for the mode of a uniform prior).  A
        file that pydyn did not write is left alone."""
        store, d = self._prior_base()
        path = d / "definition.mat"
        bayes = self._bayestopt_dict(est)
        if path.exists():
            if not store.ledger.may_write(path):
                return
            try:
                old = store.load(path)["bayestopt_"]
            except Exception:                                                 # noqa: BLE001 - unreadable: replaced
                old = None
            if old is not None and all(np.asarray(old[k]).size == bayes[k].size for k in ("p1", "p2", "p3", "p4", "p5", "p6", "p7")):
                same = True
                for k in ("p1", "p2", "p3", "p4", "p5", "p6", "p7"):
                    diff = bayes[k].ravel() - np.asarray(old[k], float).ravel()
                    if np.any((diff != 0) & ~np.isnan(diff)):                       # Octave's any(NaN) is false
                        same = False
                        break
                if same:
                    return
            store.delete(path)
        store.save(path, {"bayestopt_": bayes})

    @staticmethod
    def _bayestopt_dict(est):
        """The prior fields of ``bayestopt_`` as ``set_prior.m`` builds them, for a MAT-file."""
        from .smoother import prior_mode
        p = est.prior
        mode = np.asarray(prior_mode(p), float).copy()
        mode[np.asarray(p.shape) == 0] = 0.0
        col = lambda v: np.asarray(v, float).reshape(-1, 1)                    # noqa: E731
        names = np.empty((len(est.names), 1), dtype=object)
        for i, nm in enumerate(est.names):
            names[i, 0] = nm
        js = np.asarray(getattr(est, "jscale_individual", np.full(len(est.names), np.nan)), float)
        bayes = {"pshape": col(p.shape), "p1": col(p.p1), "p2": col(p.p2), "p3": col(p.p3), "p4": col(p.p4), "p5": col(mode),
                 "p6": col(p.p6), "p7": col(p.p7), "jscale": col(js), "name": names}
        return bayes

    # ------------------------------------------------------------------ the sampler
    @staticmethod
    def _prior_info_code(est, theta, exc):
        """Dynare's ``info(1)`` of ``dynare_resolve`` for the exception that ``Estimation.solve`` raised."""
        from .perturbation import BlanchardKahnError
        from .steady import SteadyStateError
        msg = str(exc)
        if isinstance(exc, SteadyStateError):
            if "NaN or Inf" in msg:
                return 24
            if "strictly positive" in msg:
                return 26
            return 20
        if isinstance(exc, BlanchardKahnError):
            if "NaN or Inf" in msg:
                return 6
            try:
                return int(est._bk_penalty(theta)[0])
            except Exception:                                                 # noqa: BLE001
                return 3
        return 20

    def _prior_solve_info(self, est, theta, solve=None, restrictions=False):
        """``info(1)`` of dynare_resolve at ``theta``; with ``restrictions`` then of endogenous_prior_restrictions.m (49)."""
        from .perturbation import BlanchardKahnError
        from .steady import SteadyStateError
        try:
            if solve is not None:
                solve(theta)
                return 0
            ys, G, H, _ = est.solve(theta)
        except (SteadyStateError, BlanchardKahnError, ArithmeticError, np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            return self._prior_info_code(est, theta, exc)
        if restrictions and est.endogenous_restrictions is not None:
            return int(est.restrictions_info(ys, G, H, est.covariances(theta)[0])[0])
        return 0

    def _prior_sampler(self, est, drsave, nsim=None):
        """``prior_sampler(drsave, M_, bayestopt_, options_, oo_, estim_params_)``: draws ``options_.prior_mc`` parameter vectors
        from the prior, solves the model at each, writes ``<fname>/prior/draws/prior_draws<k>.mat`` and returns the ``results``
        structure as a dict (``bk``, ``dll``, ``ss``, ``ass``, ``jacobian``, ``endogenous_prior_violation_share``,
        ``garbage_share``, ``prior``: ``mean``, ``variance``, ``mass``).  Returns it with the draws: ``(results, params, info)``."""
        from . import prior_sampler as ps
        from .mh_files import _estim_params_struct
        R = _R()
        pr = est.prior
        store, d = self._prior_base()
        draws_dir = d / "draws"
        npar = len(pr)
        nsim = int(float(self.opt("prior_mc", 20000)) if nsim is None else nsim)
        trunc = float(est.options.get("prior_trunc") or 0.0)
        lb, ub = pr.bounds(trunc)
        nendo = self.model.n_endo
        per_file = int(math.ceil(float(self.opt("MaxNumberOfBytes", 1e8)) / npar / nendo / 8))
        if nsim <= per_file:
            sizes = [nsim]
        else:
            nfiles = int(math.ceil(nsim / per_file))
            sizes = [per_file] * (nfiles - 1) + [nsim - per_file * (nfiles - 1)]
        ep = _estim_params_struct(self)
        shares = ps.Shares()
        mean = np.zeros((npar, 1))
        cov = np.zeros((npar, npar))
        params_all = np.full((nsim, npar), np.nan)
        info_all = np.zeros(nsim)

        def new_block(n):
            if drsave:
                c = np.empty((n, 3), dtype=object)
                for ij in np.ndindex(c.shape):
                    c[ij] = np.zeros((0, 0))
                return c
            return np.full((n, npar + 1), np.nan)

        shared = SharedRules(est, self._qz(), self.opt_flag("loglinear")) if drsave else None
        # (the calibration blocks are checked with the solution of est.solve: no sharing then)
        self._prior_shared = shared if shared is not None and shared.usable and est.endogenous_restrictions is None else None
        found = [None]

        def solve(theta):
            found[0] = est.solution_and_rules(theta)

        block = new_block(sizes[0])
        line = 0
        fnum = 0
        it = 0
        while it < nsim:
            theta = ps.draw(pr, lb, ub, self.rng)
            sharing = self._prior_shared is not None
            found[0] = None
            info = self._prior_solve_info(est, theta, solve if sharing else None, restrictions=True)
            it += 1
            params_all[it - 1] = theta
            info_all[it - 1] = info
            if drsave:
                block[line, 0] = theta.reshape(-1, 1)
                block[line, 1] = np.array([[float(info)]])
                if info == 0:
                    sol = found[0]
                    if sol is None or not shared.checked:          # (the first one as before: it warns about options)
                        dr = self._posterior_draw_rules(est, theta.reshape(1, -1))[0]
                        shared.checked = True
                    else:
                        dr = self._draw_dr(sol, sol.steady_state, self._qz(), self.oo_.get("dr"))
                    if sol is not None:
                        shared.put(theta, sol)
                    first = ("inv_order_var", "order_var", "restrict_var_list", "restrict_columns", "ys", "ghx", "ghu", "state_var",
                             "eigval", "sdim", "edim", "gx", "Gy")                        # the order of the fields in Dynare's files
                    dr = {**{k: dr[k] for k in first if k in dr}, **{k: v for k, v in dr.items() if k not in first}}
                    block[line, 2] = {k: (v.copy() if isinstance(v, np.ndarray) and v.dtype.kind == "c" else R._to_mat_file(v, "dr"))
                                      for k, v in dr.items()}
            else:
                block[line, :npar] = theta
                block[line, npar] = info
            line += 1
            shares.add(info)
            if info == 0:
                mean, cov = ps.recursive_prior_moments(mean, cov, theta, it)
            if line == sizes[fnum]:
                fnum += 1
                store.save(draws_dir / f"prior_draws{fnum}.mat", {"pdraws": block, "estim_params_": ep})
                if fnum < len(sizes):
                    block = new_block(sizes[fnum])
                line = 0
        return shares.results(mean, cov), params_all, info_all

    # ------------------------------------------------------------------ prior moments
    def _prior_draw_files(self):
        """``dir([priorpath 'prior_draws*'])``: the files in the order ``dir`` lists them (by name)."""
        _, d = self._prior_base()
        draws = d / "draws"
        if not draws.is_dir():
            return []
        return sorted(p for p in draws.iterdir() if p.is_file() and p.name.startswith("prior_draws"))

    def _prior_draws_from_files(self, store, npar, only_solved=True):
        """The parameter draws (``info == 0``) of the files, in file and row order, and the number of draws read.  Without
        ``only_solved`` the other draws are rows of NaN."""
        out = []
        total = 0
        for p in self._prior_draw_files():
            pd = np.asarray(store.load(p)["pdraws"])
            if pd.dtype == object:
                for j in range(pd.shape[0]):
                    total += 1
                    ok = float(np.ravel(pd[j, 1])[0]) == 0
                    if ok or not only_solved:
                        out.append(np.ravel(np.asarray(pd[j, 0], float)) * (1.0 if ok else np.nan))
            else:
                for j in range(pd.shape[0]):
                    total += 1
                    if pd[j, -1] == 0 or not only_solved:
                        out.append(pd[j, :-1] * (1.0 if pd[j, -1] == 0 else np.nan))
        return (np.array(out) if out else np.zeros((0, npar))), total

    # ------------------------------------------------------------------ the estimation object of the prior command
    def _prior_estimation(self, command):
        from .estimation import Estimation, EstimationError
        R = _R()
        m = self.model
        st = {"statementName": "estimation", "options": {}, "symbol_list": []}
        self._refresh_options(st)
        kept_logged = self._estimation_init_logged()    # cli/prior.m's dynare_estimation_init does not undo it (a Dynare bug)
        self._init_filter_options()
        self.pull()
        self._estimation_order(st, "estimation")
        try:
            def _num(name, default):
                v = np.asarray(self.opt(name, default), float).ravel()
                v = v[np.isfinite(v)]
                return int(v.max()) if v.size else default
            rows = max(_num("first_obs", 1), 1) - 1 + max(2, _num("nobs", 0))       # makedataset.m reads no data: any first_obs runs
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # the priors do not depend on the data (``prior`` runs without a datafile): a placeholder sample builds the object
                est = Estimation(m, data=np.zeros((rows, len(m.varobs)))) if m.varobs else Estimation(m)
        except EstimationError as exc:
            if "qz_criterium is too large" not in str(exc):
                raise R.ResultsError(f"{command}: {exc}") from None
            # these commands do not run dynare_estimation_init: its check of qz_criterium does not apply, the value is used as set
            qz = self.opt("qz_criterium")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = Estimation(m, data=np.zeros((rows, len(m.varobs))), qz_criterium=None) if m.varobs else Estimation(m, qz_criterium=None)
            est.options["qz_criterium"] = float(qz)
        except NotImplementedError as exc:
            raise R.ResultsError(f"{command}: {exc}") from None
        if kept_logged or command == "prior":           # cli/prior.m: oo_ is the global struct
            self._estimation_init_steady_from_logged(command, est.calibration(est.x0)["params"])
        return est

    # ------------------------------------------------------------------ displays
    def _prior_print_table(self, est):
        """``print_table_prior.m`` (the table of the priors); printed, not saved."""
        from .smoother import prior_mode
        from .results_post import _dynare_parameter_name
        p = est.prior
        q = (1.0 - float(self.opt("prior_interval", 0.9))) / 2.0
        hlb, hub = p.bounds(q)
        lb, ub = p.bounds(float(est.options.get("prior_trunc") or 0.0))
        mode = np.asarray(prior_mode(p), float)
        print("\n")
        width = max(len(n) for n in est.names + ["PARAMETER "])
        print("-" * width)
        print("PARAMETER ".ljust(width))
        print("-" * width)
        rows = []
        for i, nm in enumerate(est.names):
            sh = int(p.shape[i])
            lo, hi = p.p3[i], p.p4[i]
            if not np.isinf(lb[i]):
                lo = max(lo, lb[i]) if sh in (1, 2, 3, 4, 5, 6, 8) else lo
            if sh in (1, 5):
                hi = min(hi, ub[i]) if not np.isinf(ub[i]) else hi
            elif sh in (2, 4, 6, 8):
                hi = ub[i] if not np.isinf(ub[i]) else np.inf
            elif sh == 3:
                hi = min(hi, ub[i]) if not np.isinf(ub[i]) else hi
            mstr = "NaN" if np.isnan(mode[i]) else _f46(mode[i])
            rows.append(f"{_PRIOR_NAMES[sh - 1]} \t {_f46(p.p1[i])} \t {mstr} \t {_f46(p.p2[i])} \t {_f46(lo)} \t {_f46(hi)} \t "
                        f"{_f46(hlb[i])} \t {_f46(hub[i])}")
            print(_dynare_parameter_name(est, nm).ljust(width))
        print("-" * width)
        print("-" * 133)
        print("Prior shape      \t Prior mean \t Prior mode \t Prior std. \t Prior lb \t Prior ub \t Prior HPD lb \t Prior HPH ub")
        print("-" * 133)
        for r in rows:
            print(r)
        print("-" * 133)
        print("\n")

    def _prior_print_results(self, res):
        """The lines ``prior simulate`` prints."""
        print("\n")
        print(f"Prior mass = {_num2str(res['prior']['mass'])}")
        print(f"BK indeterminacy share                = {_num2str(res['bk']['indeterminacy_share'])}")
        print(f"BK unstability share                  = {_num2str(res['bk']['unstability_share'])}")
        print(f"BK singularity share                  = {_num2str(res['bk']['singularity_share'])}")
        print(f"Complex Jacobian share                = {_num2str(res['jacobian']['problem_share'])}")
        print(f"mjdgges crash share                   = {_num2str(res['dll']['problem_share'])}")
        print(f"Steady state problem share            = {_num2str(res['ss']['problem_share'])}")
        print(f"Complex steady state share            = {_num2str(res['ss']['complex_share'])}")
        print(f"Endogenous prior violation share      = {_num2str(res['endogenous_prior_violation_share'])}")
        if self.opt_flag("loglinear"):
            print(f"Nonpositive steady state share        = {_num2str(res['ss']['nonpositive_share'])}")
        print(f"Analytical steady state problem share = {_num2str(res['ass']['problem_share'])}")
        print("\n")

    def _prior_moments_at_mode(self, est):
        """``prior moments``: the theoretical moments at the prior mode (``p5``; ``p1`` where there is no mode)."""
        from . import moments as _mom
        from .perturbation import BlanchardKahnError
        from .posterior_moments import _solve_at
        from .steady import SteadyStateError
        from .smoother import prior_mode
        x = np.asarray(prior_mode(est.prior), float).copy()
        k = np.isnan(x)
        x[k] = est.prior.p1[k]
        try:
            sol, cal = _solve_at(est, x)
        except (SteadyStateError, BlanchardKahnError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            info = self._prior_info_code(est, x, exc)
            from .dynare_errors import get_error_message, info_from_exception
            vec = info_from_exception(exc)
            vec = (info,) + tuple(vec[1:]) if vec is not None else (info,)
            print("\n")
            # cli/prior.m: fprintf('Cannot solve the model on the prior mode (info = %d, %s)\n', info(1), get_error_message(info))
            print(f"Cannot solve the model on the prior mode (info = {info}, {get_error_message(vec, self._error_options())})")
            print("\n")
            # prior.m sets options_.order = 1 for the command and restores it at the end, but returns here first (Dynare bug
            # prior-order-not-restored, JDyn's id): the later statements see order 1. pydyn never changes options_.order.
            if dynare_bug("prior-order-not-restored", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                self.set_options("order", 1.0)
            return None
        if est.endogenous_restrictions is not None:                 # irf_calibration, moment_calibration
            vec = tuple(est.restrictions_info(np.asarray(sol.ys, float), sol.G, sol.H, cal["Sigma_e"]))
            if vec[0]:
                from .dynare_errors import get_error_message
                print(f"\nCannot solve the model on the prior mode (info = {int(vec[0])}, {get_error_message(vec, self._error_options())})\n")
                if dynare_bug("prior-order-not-restored", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                    self.set_options("order", 1.0)
                return None
        mom = _mom.theoretical_moments(self.model, sol.as_dr(), None, Sigma_e=cal["Sigma_e"], H=np.diag(cal["H"]), order=1,
                                       ar=int(self.opt("ar", 5)))
        if not self.opt_flag("noprint"):
            print("\n" + _mom.format_moments(mom))
        names = list(self.model.orig_endo_names)
        self.tex_moments(mom, names, [self.model._ie[v] for v in names], order=1)      # disp_th_moments(oo__.dr, [], ...) with TeX
        return mom

    def _prior_distribution(self, est, want_moments, want_irfs):
        """``prior moments(distribution)`` and ``prior irfs(distribution)`` (``prior.m`` of Dynare 7.2): the first and second order
        moments and the impulse responses of the draws of ``prior_sampler(1, ...)`` (column ``iter`` of the arrays is draw number
        ``iter`` of the files in ``dir`` order; draws that do not solve leave NaN), saved in
        ``<fname>/prior/<fname>_endogenous_variables_prior_draws.mat`` (``FirstOrderMoments``, ``SecondOrderMoments``,
        ``ImpulseResponseFunctions``), and the priors the moments imply (printed)."""
        from .moments import get_lower_cholesky_covariance
        from .posterior_moments import _solve_at
        from .perturbation import BlanchardKahnError
        from .steady import SteadyStateError
        R = _R()
        m = self.model
        store, d = self._prior_base()
        params, _ = self._prior_draws_from_files(store, len(est.names), only_solved=False)
        n = len(m.orig_endo_names)
        nsim = int(float(self.opt("prior_mc", 20000)))
        out = {}
        shared = self.__dict__.pop("_prior_shared", None)
        rules = None if shared is None else shared.lookup(est)
        irfs = one_irf = None
        solved = 0                          # the draws 0 .. solved-1 have had their responses computed while their moments were
        if want_irfs:
            nirf = int(float(self.opt("irf", 40)))
            refused = len(m.orig_endo_names) != m.n_endo and \
                getattr(m, "_replicate_dynare_bugs", False)
            if not refused:
                shocks = self.opt("irf_shocks")
                if shocks:
                    sel = sorted({m._ix[x] for x in (shocks if isinstance(shocks, list) else [shocks])})
                else:
                    sel = list(range(m.n_exo))
                relative = self.opt_flag("relative_irf")
                irfs = {m.exo_names[i]: np.full((n, nirf, nsim), np.nan) for i in sel}
                tiny = float(self.opt("add_tiny_number_to_cholesky", 1e-14))

                def one_irf(it, sol, cal):
                    cs = get_lower_cholesky_covariance(cal["Sigma_e"], tiny)
                    for i in sel:
                        if cs[i, i] > 5e-7:
                            y = sol.irf(cs[:, i], nirf).T[:n, :]
                            if relative:
                                y = 100.0 * y / cs[i, i]
                            irfs[m.exo_names[i]][:, :, it] = y
        if want_moments:
            from .posterior_moments import prior_moments_distribution
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pm = prior_moments_distribution(est, params=params, var_list=list(m.orig_endo_names), each=one_irf,
                                                rules=rules) if len(params) else None
            solved = len(params) if one_irf is not None else 0
            F = np.full((n, nsim), np.nan)
            S = np.full((n, n, nsim), np.nan)
            if pm is not None:
                k = pm["FirstOrderMoments"].shape[1]
                F[:, :k] = pm["FirstOrderMoments"]
                S[:, :, :k] = pm["SecondOrderMoments"]
            out["FirstOrderMoments"] = F
            out["SecondOrderMoments"] = S
            if pm is not None and not self.opt_flag("noprint"):
                self._prior_print_implied(pm)
        # prior.m sets options_.noprint = 1 for the draws and restores it in its moments(distribution) branch only; pydyn
        # leaves noprint alone unless replicate_dynare_bugs (no warning: the owner's ruling)
        if want_irfs and not want_moments and getattr(m, "_replicate_dynare_bugs", False):
            self.set_options("noprint", np.bool_(True))
        if want_irfs:
            if len(m.orig_endo_names) != m.n_endo and dynare_bug("prior-irfs-auxiliary-variables", getattr(m, "_replicate_dynare_bugs", False), m):
                raise R.ResultsError(f"prior: =: nonconformant arguments (op1 is {n}x{nirf}, op2 is {m.n_endo}x{nirf}) "
                                     "(Dynare 7.2's irfs(distribution) stores the responses of all the endogenous variables, "
                                     "auxiliary ones included, in arrays of the original ones)", "=: nonconformant arguments")
            for it, th in enumerate(params[solved:], solved):
                if np.isnan(th).any():                              # the draw did not solve or violates the calibration blocks
                    continue
                try:
                    sol = None if rules is None else rules(th)
                    sol, cal = _solve_at(est, th) if sol is None else (sol, est.calibration(th))
                except (SteadyStateError, BlanchardKahnError, ArithmeticError, ValueError, np.linalg.LinAlgError):
                    continue
                one_irf(it, sol, cal)
            out["ImpulseResponseFunctions"] = irfs
        if out:
            store.save(d / f"{self.name}_endogenous_variables_prior_draws.mat", out)
        return out

    def _prior_print_implied(self, pm):
        """``print_moments_implied_prior.m``: expectation and variance of the first and second order moments (printed)."""
        names = list(self.model.orig_endo_names)
        print("\nPrior expectation and variance of the first order moments (implied prior)")
        for i, nm in enumerate(names):
            print(f"{nm:<12s} {pm['PriorExpectationOfFirstOrderMoments'][i]:12.4f} {pm['PriorVarianceOfFirstOrderMoments'][i]:12.4f}")
        print()

    def _prior_optimize(self, est):
        """``prior optimize`` (``optimize_prior.m``): the prior density maximised from a random initial guess (``xparam1 +
        scale * randn``, the first one inside the support at which the model solves) by the optimiser of ``mode_compute``
        (newrat, Dynare's default, or csminwel); the objective is ``minus_logged_prior_density`` (a point outside the support,
        or where the model does not solve, is penalised as in the estimation)."""
        from .estimation import csminwel
        from .newrat import newrat
        from .results_post import _dynare_parameter_name
        from .smoother import prior_mode
        R = _R()
        from .estimation import refuse_use_parallel, EstimationError
        try:
            refuse_use_parallel(self.opt("optim_opt", "") or "", "prior optimize (maximize_prior_density)")
        except EstimationError as exc:
            raise R.ResultsError(str(exc)) from None
        mc = self.opt("mode_compute", 5)
        mc = 5 if mc is None or isinstance(mc, (list, str)) else int(float(mc))
        if mc not in (4, 5):
            raise R.ResultsError("prior optimize: pydyn.dynare() maximises the prior density with newrat (mode_compute=5) or "
                                 f"csminwel (mode_compute=4) only; got mode_compute={mc}")
        p = est.prior
        x1 = np.asarray(p.p1, float)
        scale, it = 1.0, 0
        while True:
            xinit = x1 + scale * np.ravel(self.rng.randn(len(x1)))
            if np.all(xinit > p.p3) and np.all(xinit < p.p4):
                if self._prior_solve_info(est, xinit) == 0:
                    break
            else:
                if it == 2000:
                    scale /= 1.1
                    it = 0
                else:
                    it += 1

        def fcn(x):
            x = np.asarray(x, float)
            if np.any(x < p.p3):
                return np.inf, 41, float(np.sum((p.p3[x < p.p3] - x[x < p.p3]) ** 2)), None
            if np.any(x > p.p4):
                return np.inf, 42, float(np.sum((x[x > p.p4] - p.p4[x > p.p4]) ** 2)), None
            info = self._prior_solve_info(est, x)
            if info:
                try:
                    pen = float(est._bk_penalty(x)[1]) if info in (3, 4, 5) else 0.1
                except Exception:                                             # noqa: BLE001
                    pen = 0.1
                return np.inf, info, (pen if np.isfinite(pen) else 0.1), None
            v = -float(p.density(x))
            if not np.isfinite(v):
                return np.inf, 40, 0.1, None
            return v, 0, 0.0, None

        o = est.options
        if mc == 5:
            crit = float(self.opt("optim_opt_TolFun", 1e-5) or 1e-5)
            hess_info = dict(gstep=o["gstep"], htol=crit, htol_rel=np.nan, h1=float(o["gradient_epsilon"]) * np.ones(est.n),
                             robust=False)
            res = newrat(fcn, xinit, np.column_stack([p.p3, p.p4]), ftol0=crit, nit=1000, flagg=0, hess_info=hess_info,
                         prior_std=p.p2, gradient_epsilon=float(o["gradient_epsilon"]))
        else:
            res = csminwel(lambda x: fcn(x)[:3], xinit, crit=1e-7)
        xp = np.asarray(res["x"], float)
        mode = np.asarray(prior_mode(p), float)
        print("\n")
        print("------------------")
        print("PRIOR OPTIMIZATION")
        print("------------------")
        print()
        for i, nm in enumerate(est.names):
            print(f"parameter {i + 1}: {_dynare_parameter_name(est, nm)}.")
            print(f"  Initial condition ........ {_num2str(xinit[i])}.")
            print(f"  Prior mode ............... {_num2str(mode[i])}.")
            print(f"  Optimized prior mode ..... {_num2str(xp[i])}.")
            print()
        print("\n")
        return xp

    # ------------------------------------------------------------------ compute_moments_varendo('prior')
    def _prior_theoretical_moments(self, est, var_list):
        """``compute_moments_varendo('prior', ...)``: ``oo_.PriorTheoreticalMoments.dsge`` from ``prior_analysis``.  As
        ``check_prior_analysis_data`` decides, the draws of ``prior_sampler`` are made (no draws folder, no file, or
        ``definition.mat`` newer than the last draws file) or the existing files are used; the statistics are those of the moments
        of the draws that solve (Dynare stops at a draw that does not: its ``pdraws{j,2}`` is empty)."""
        from .posterior_moments import prior_theoretical_moments
        store, d = self._prior_base()
        files = self._prior_draw_files()
        defn = d / "definition.mat"
        stale = bool(files) and defn.exists() and defn.stat().st_mtime > files[-1].stat().st_mtime
        if not (d / "draws").is_dir():
            print("check_prior_analysis_data:: Can't find any prior draws file!")
        rep = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        drsave = self._prior_drsave(est)
        if not files or stale:
            res, params, info = self._prior_sampler(est, 1 if drsave else 0)
            ok = params[info == 0]
            nfail = int(np.sum(info != 0))
        else:
            ok, nread = self._prior_draws_from_files(store, len(est.names))
            nfail = int(nread) - len(ok)
        R = _R()
        # Dynare 7.2's dsge_simulated_theoretical_covariance reads pdraws{j,1}/{j,2}: without saved decision rules pdraws is numeric
        # (prior-moments-no-saved-dr), and a draw that did not solve has an empty rule (prior-moments-failed-draws); either way
        # the command stops. pydyn re-solves each draw and uses the draws that solve (JDyn's ids and behaviour).
        if not drsave and len(ok) and dynare_bug("prior-moments-no-saved-dr", rep, self.model):
            raise R.ResultsError("compute_moments_varendo('prior'): matrix cannot be indexed with { (Dynare 7.2 stops: the "
                                 "decision rules of the prior draws were not saved, size * prior_mc > MaximumNumberOfMegaBytes)")
        if nfail and dynare_bug("prior-moments-failed-draws", rep, self.model):
            raise R.ResultsError("compute_moments_varendo('prior'): matrix cannot be indexed with . (Dynare 7.2 stops at the "
                                 f"first prior draw that does not solve the model; {nfail} of the draws do not)")
        V = self._prior_varlist()
        miss = [v for v in var_list if v not in V]
        if miss:
            raise R.ResultsError(f"compute_moments_varendo: {miss[0]} is not in options_.varlist (the variables whose moments the "
                                 "prior draws are processed for)")
        steps = self.opt("conditional_variance_decomposition", None)
        steps = [] if steps is None else [int(s) for s in np.atleast_1d(steps)]
        key = "endo_vars_for_moment_computations_in_estimation"
        flag = est.options.get(key)
        est.options[key] = None             # the list is options_.varlist (set by the estimation command), not a consider_* choice
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shared = self.__dict__.pop("_prior_shared", None)
                rules = None if shared is None else shared.lookup(est)
                pm = prior_theoretical_moments(
                    est, params=ok, stored_rules=None if rules is None else _RulesAt(rules, ok), var_list=list(V), ar=int(self.opt("ar", 5)), steps=steps,
                    nodecomposition=self.opt_flag("nodecomposition"),
                    contemporaneous_correlation=self.opt_flag("contemporaneous_correlation"),
                    mh_conf_sig=float(self.opt("mh_conf_sig", 0.9)),
                    density=self.opt_flag("estimation.moments_posterior_density.indicator"))
        finally:
            est.options[key] = flag
        return self._moments_struct(_ListView(pm, list(var_list)))

    def _prior_varlist(self):
        """``get_variables_list``: ``options_.varlist``, or ``options_.varobs`` when it is empty (the variables whose moments are
        computed for every draw; the correlations are reported for all of them)."""
        v = self.opt("varlist", None)
        if v is not None and not isinstance(v, str):
            v = [str(x) for x in (v.items if hasattr(v, "items") and not isinstance(v, (dict, list)) else v)]
        elif isinstance(v, str) and v:
            v = [v]
        return list(v) if v else list(self.model.varobs)

    def _prior_drsave(self, est):
        """``prior_analysis.m``: the decision rules go into the draws files when they fit in ``MaximumNumberOfMegaBytes``."""
        from .mh_files import _dr_megabytes
        dr0 = self.oo_.get("dr")
        mb = self._opt_scalar("MaximumNumberOfMegaBytes")
        mb = 111.0 if mb is None else mb
        size = _dr_megabytes(dr0) if dr0 is not None else 0.0
        return not (size * float(self.opt("prior_mc", 20000)) > mb)

    def _run_prior_words(self, est, words):
        """The sub-commands of ``prior`` in the order of ``prior.m`` (plot, table, simulate, optimize, moments, then
        moments(distribution) and irfs(distribution))."""
        ws = set(words)
        dist = "moments(distribution)" in ws or "irfs(distribution)" in ws
        if "plot" in ws:
            self.fig_priors(est, always=True)
        if "table" in ws:
            self._prior_print_table(est)
        if "simulate" in ws:
            res, _, _ = self._prior_sampler(est, 1 if dist else 0)
            self._prior_print_results(res)
        if "optimize" in ws:
            self._prior_optimize(est)
        if "moments" in ws:
            self._prior_moments_at_mode(est)
        if dist:
            if "simulate" not in ws:
                self._prior_sampler(est, 1)
            self._prior_distribution(est, "moments(distribution)" in ws, "irfs(distribution)" in ws)


class _RulesAt:
    """``stored_rules`` of :func:`posterior_moments.posterior_theoretical_moments`: made one at a time."""

    def __init__(self, rules, params):
        self.rules, self.params = rules, params

    def __getitem__(self, k):
        return self.rules(self.params[k])


class _ListView:
    """What ``prior_analysis`` reports of the moments computed over ``options_.varlist``: the covariances, contemporaneous
    correlations and the decompositions for the variables of the list given to ``compute_moments_varendo`` (pairs in the order of
    the list), the correlations for all the variables of ``options_.varlist``."""

    def __init__(self, pm, var_list):
        self.pm = pm
        self.var_list = var_list

    def oo(self):
        res = self.pm.oo()
        keep = list(self.var_list)
        out = {}
        for fam, tree in res.items():
            if fam in ("covariance", "contemporeaneous_correlation"):
                new = {}
                for stat, byvar in tree.items():
                    new[stat] = {}
                    for i, a in enumerate(keep):
                        new[stat][a] = {}
                        for b in keep[i:]:
                            src = byvar[a][b] if b in byvar.get(a, {}) else byvar[b][a]
                            new[stat][a][b] = src
                out[fam] = new
            elif fam == "correlation":
                out[fam] = tree
            else:                                           # decompositions: rows are variables
                new = {}
                for stat, byvar in tree.items():
                    if stat == "Steps":
                        new[stat] = byvar
                    else:
                        new[stat] = {a: v for a, v in byvar.items() if a in keep}
                out[fam] = new
        return out
