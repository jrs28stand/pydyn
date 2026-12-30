# This file is part of pydyn.
#
# It follows matlab/ms-sbvar/{initialize_ms_sbvar_options,ms_estimation,ms_simulation,ms_compute_mdd,ms_compute_probabilities,ms_irf,ms_forecast,
# ms_variance_decomposition,set_file_tags,set_ms_estimation_file,set_ms_simulation_file,clean_ms_*_files,reshape_ascii_*_data,load_flat_file,
# sbvar,ms_mardd,msstart2,msstart_setup,svar_global_identification_check}.m of Dynare 7.2 (Copyright (C) 2011-2026 Dynare Team,
# GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The commands of the MS-SBVAR toolbox on a session of :func:`pydyn.dynare`: they read ``options_``, run the C programs
(:mod:`pydyn.ms_sbvar.programs`), move the files to Dynare's places, fill ``oo_.ms`` and draw the figures (:mod:`pydyn.ms_sbvar.figures`)."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np

from .. import reflapack as _rl
from ..dynare_bugs import dynare_bug
from ..matlab import _F, Cell, MatlabError, Struct, StructArray, Unsupported, farr, ret
from ..results_gsa import _Store as _FileStore
from . import figures, numerics, programs, setup
from . import sbvar as _s

_ALL = object()
#: ``initialize_ms_sbvar_options.m``: the fields every ms_* command starts from (``drop`` follows from ``mh_replic``)
DEFAULTS = {
    "mh_file": "", "free_param_file": "", "output_file_tag": "", "simulation_file_tag": "", "create_init": True,
    "coefficients_prior_hyperparameters": [1.0, 1.0, 0.1, 1.2, 1.0, 1.0], "freq": 4, "initial_subperiod": 1, "final_subperiod": "", "nlags": 1,
    "cross_restrictions": 0, "contemp_reduced_form": 0, "bayesian_prior": True, "alpha": 1, "beta": 1, "gsig2_lmdm": 2500, "specification": 2,
    "initial_year": "", "final_year": "", "convergence_starting_value": 1e-3, "convergence_ending_value": 1e-6,
    "convergence_increment_value": 0.1, "max_iterations_starting_value": 50, "max_iterations_increment_value": 2, "max_block_iterations": 100,
    "max_repeated_optimization_runs": 10, "function_convergence_criterion": 0.1, "parameter_convergence_criterion": 0.1,
    "number_of_large_perturbations": 5, "number_of_small_perturbations": 5, "number_of_posterior_draws_after_perturbation": 1,
    "max_number_of_stages": 20, "random_function_convergence_criterion": 0.1, "random_parameter_convergence_criterion": 0.1, "mh_replic": 10000,
    "thinning_factor": 1, "drop": 1000, "adaptive_mh_draws": 30000, "save_draws": False, "proposal_draws": 100000, "use_mean_center": False,
    "proposal_type": 3, "proposal_lower_bound": 0.1, "proposal_upper_bound": 0.9, "filtered_probabilities": False,
    "real_time_smoothed_probabilities": False, "horizon": 12, "percentiles": [.16, .5, .84], "parameter_uncertainty": False,
    "shock_draws": 10000, "shocks_per_parameter": 10, "median": 0, "regime": 0, "regimes": False, "forecast_data_obs": 0, "error_bands": True,
}
#: the seed passed for Dynare's seed 0 (ms-seed-zero): std::mt19937's own default
SEED_FOR_ZERO = 5489


def _R():
    from .. import results
    return results


class _Store(_FileStore):
    who = "MS-SBVAR"


def _value(v):
    if isinstance(v, (bool, str)):
        return np.bool_(v) if isinstance(v, bool) else v
    return ret(np.array([v], float)) if isinstance(v, list) else _F(float(v))


class Toolbox:
    """One command on the session ``sess`` (a :class:`pydyn.results.Results`)."""

    def __init__(self, sess):
        self.s, self.store = sess, _Store(sess)
        self.base = self.store.base                              # the .mod file's folder, Dynare's current folder

    # ------------------------------------------------------------------ options_.ms
    @property
    def rep(self):
        return bool(getattr(self.s.model, "_replicate_dynare_bugs", False))

    def ms(self, name, default=None):
        return self.s.opt("ms." + name, default)

    def flag(self, name):
        return self.s.opt_flag("ms." + name)

    def number(self, name, default=None):
        v = self.ms(name, default)
        if v is None:
            return None
        v = np.ravel(np.asarray(v, float)) if not isinstance(v, str) else np.zeros(0)
        if v.size != 1:
            raise MatlabError(f"options_.ms.{name} must be a number")
        return float(v[0])

    def integer(self, name, default=None, least=None):
        v = self.number(name, default)
        if v is None:
            return None
        if v != int(v) or (least is not None and v < least):
            raise MatlabError(f"options_.ms.{name} must be an integer" + (f" of at least {least}" if least is not None else ""))
        return int(v)

    def put(self, name, value):
        self.s.set_options("ms." + name, value)

    def initialize(self):
        """``options_ = initialize_ms_sbvar_options(M_, options_)``."""
        self.put("file_tag", self.s.name)
        for k, v in DEFAULTS.items():
            self.put(k, _value(v))

    def say(self, *text):
        if not self.s.opt_flag("noprint"):
            print(*text)

    # ------------------------------------------------------------------ tags and files
    def tag(self, name):
        t = self.ms(name)
        if t is None:
            return None
        if not isinstance(t, str) or not re.fullmatch(r"[^\s/\\]+", t) or t in (".", ".."):
            raise MatlabError(f"options_.ms.{name}: '{t}' cannot be a tag: it becomes part of file names that Dynare's C programs open in the "
                              "current folder (no space, no folder)")
        return t

    def set_tags(self):
        """``set_file_tags.m``: ``(file_tag, output_file_tag)``."""
        ft = self.tag("file_tag")
        if ft is None:
            raise MatlabError("options_.ms.file_tag is empty")
        if self.tag("output_file_tag") is None:
            self.put("output_file_tag", ft)
        return ft, self.tag("output_file_tag")

    def delete(self, *names):
        for n in names:
            p = self.base / n
            if p.is_dir() and not p.is_symlink():
                for f in sorted(p.rglob("*"), reverse=True):
                    f.rmdir() if f.is_dir() else self.store.delete(f)
                p.rmdir()
            elif p.is_file():
                self.store.delete(p)

    def clean_estimation(self, tag):
        self.delete(*(f"est_{k}_{tag}.out" for k in ("aux", "csminwel", "final", "flat_header", "flat", "free", "intermediate")),
                    f"est_final_{tag}.out.tmp")

    def clean_folder(self, tag, name):
        self.delete(f"{tag}/{name}", f"{tag}/Output/{name}")

    def estimation_file(self, tag, folder=None, new=False):
        """``set_ms_estimation_file.m``: the results of the estimation ``tag`` into ``oo_.ms``.  ``new``: just estimated, so that the log
        densities stored there are of an earlier estimation and go, as in Dynare."""
        R, folder = _R(), folder or self.base
        free, mat = f"est_free_{tag}.out", f"{tag}.mat"
        self.put("free_param_file", free)
        if not (folder / free).is_file():
            raise MatlabError(f"ERROR: Could not find free parameter file: {free}")
        params = _numbers(folder / free).ravel()[2:]
        self.put("VAR_parameters_file", mat)
        if not (folder / mat).is_file():
            raise MatlabError(f"ERROR: Could not find VAR parameters file: {mat}")
        from scipy.io import loadmat
        d = loadmat(str(folder / mat))
        fields = {k: ret(np.array(d[k], float)) for k in ("A0", "Aplus", "Zeta", "Q")}
        ms = self.s.oo_["ms"] if "ms" in self.s.oo_ else {}
        replicate = self.rep
        if not new and ("mueller_log_mdd" in ms or "bridged_log_mdd" in ms):       # Dynare would lose a stored log density
            replicate = dynare_bug("ms-oo-replaced", self.rep, self.s.model)
        if replicate:
            self.s.set_oo("ms", R.rstruct("oo_.ms", **fields))       # also drops maxparams
        elif new:
            self.s.set_oo("ms", R.rstruct("oo_.ms", maxparams=R.col(params), **fields))
        else:
            for k, v in {"maxparams": R.col(params), **fields}.items():
                self.s.set_oo("ms." + k, v)

    def simulation_file(self, ft):
        """``set_ms_simulation_file.m``: the tag of the posterior draws."""
        if self.tag("simulation_file_tag") is None:
            self.put("simulation_file_tag", ft)
        st = self.tag("simulation_file_tag")
        self.put("mh_file", f"simulation_{st}.out")
        if not (self.base / f"simulation_{st}.out").is_file():
            raise MatlabError(f"ERROR: Could not find Metropolis Hastings file: simulation_{st}.out")
        return st

    def inputs(self, *tags, draws=None):
        """The files of ``tags`` that the C program may read; ``draws``: ``{tag: tag whose posterior draws it gets}``."""
        out = {}
        for t in tags:
            for n in (f"init_{t}.dat", f"matlab_{t}.prn", f"{t}_markov_file.dat", *(f"est_{k}_{t}.out" for k in ("final", "intermediate", "free", "flat",
                      "aux", "csminwel", "flat_header"))):
                if (self.base / n).is_file():
                    out[n] = (self.base / n, False)
        for t, source in (draws or {}).items():
            out[f"simulation_{t}.out"] = (self.base / f"simulation_{source}.out", True)
        return out

    def seed(self):
        v = self.s.opt("DynareRandomStreams.seed", 0)
        try:
            v = int(float(v))
        except (TypeError, ValueError):
            raise MatlabError("options_.DynareRandomStreams.seed must be a number") from None
        if v == 0 and not dynare_bug("ms-seed-zero", self.rep, self.s.model):
            return SEED_FOR_ZERO
        return v

    def command(self, kind, ft, fto, args, sources, folder=None, keep=()):
        """``ms_sbvar_command_line``: run the program and move what it wrote to its place.  ``args``: names and values in Dynare's order (a value
        None: a flag); ``keep``: files of the scratch folder that must be there afterwards."""
        words = [f"-{kind}", "-seed", self.num(self.seed())]
        if folder:
            words += ["-do", folder]
        words += ["-ft", ft, "-fto", fto]
        for name, v in args:
            words.append("-" + name)
            words += [] if v is None else [self.num(x) for x in v] if isinstance(v, (list, tuple)) else [v if isinstance(v, str) else self.num(v)]
        with programs.scratch(sources) as d:
            if folder:
                (d / folder).mkdir(parents=True)
            before = {n: (d / n).stat().st_mtime_ns for n in sources}
            last = self.program(programs.COMMAND, words, d)
            for n in keep:
                if not (d / n).is_file() or not (d / n).stat().st_size:
                    raise MatlabError(f"ms_sbvar_command_line -{kind} wrote no {Path(n).name}" + (": " + " | ".join(last) if last else ""))
            for f in sorted(p for p in d.rglob("*") if p.is_file() and not p.is_symlink()):
                n = f.relative_to(d).as_posix()
                if n not in before or f.stat().st_mtime_ns != before[n]:
                    self.move(f, n)

    @staticmethod
    def need(*names):
        """The programs must be there before any file is deleted."""
        try:
            for n in (programs.COMMAND, *names):
                programs.find(n)
        except programs.ProgramError as exc:
            raise MatlabError(str(exc)) from None

    def program(self, name, words, folder):
        try:
            return programs.run(name, words, folder, None if self.s.opt_flag("noprint") else print)
        except programs.ProgramError as exc:
            raise MatlabError(str(exc)) from None

    def move(self, f, name):
        to = self.base / name
        self.store._check(to, "save")
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(to))
        self.store.ledger.record(to)

    @staticmethod
    def num(x):
        """``num2str``."""
        from ..results_prior import _num2str
        return _num2str(float(x))

    # ------------------------------------------------------------------ model
    def names(self):
        """The observed variables, in the order of the data."""
        return self.s._bvar_names()

    def labels(self):
        """The names Dynare writes on the figures for the variables 1, 2, ..."""
        names, obs = list(self.s.model.endo_names), self.names()
        if len(names) == len(obs) and names != obs and dynare_bug("ms-labels-variable-order", self.rep, self.s.model):
            return names
        return obs

    def chains(self):
        """``options_.ms.ms_chain``: a list of :class:`pydyn.ms_sbvar.setup.Chain`, with the transition restrictions of each."""
        ms = self.s.options_.get("ms")
        out, limits, free = [], [], []
        for i, c in enumerate(_elements(ms.get("ms_chain")), 1):
            regimes = _elements(c.get("regime"))
            if not regimes:
                raise MatlabError(f"Chain {i} does not feature any regime states. Did you forget to specify them?")
            durations = [float(np.ravel(farr(r.get("duration")))[0]) for r in regimes]
            which = []
            for f in ("svar_coefficients", "svar_variances"):
                v = c.get(f)
                eq = v.get("equations") if isinstance(v, Struct) else None
                which.append("ALL" if isinstance(eq, str) and eq == "ALL" else [int(x) for x in np.ravel(farr(eq))] if eq is not None and not
                             isinstance(eq, str) else [])
            r = c.get("restrictions")
            rows = [] if r is None else [np.ravel(farr(x)).tolist() for x in (r.items if isinstance(r, Cell) else [r])]
            limits.append([x for x in rows if len(x) == 3])
            free.append(isinstance(r, Cell) and not r.items)
            out.append(setup.Chain(durations, *which))
        if not out:
            raise MatlabError("options_.ms.ms_chain is missing: declare a Markov chain with markov_switching")
        self.transitions(out, limits, free)
        return out

    def transitions(self, chains, limits, free):
        """The transitions each chain allows.  Without restrictions: Dynare's matrix (only to a neighbouring regime, up and down
        equally likely; Sims, Waggoner and Zha, 2006, equation 2), in both modes.  ``limits``: the rows of
        ``markov_switching(restrictions=)`` of each chain; ``free``: the chains whose restrictions are an empty cell."""
        if any(limits) or any(free):
            theirs = setup.markov_file(chains, 1, 1)
            corrected = [setup.Chain(c.durations, c.coefficients, c.variances) for c in chains]
            refused = None
            try:
                for c, rows, unrestricted in zip(corrected, limits, free):
                    if rows or unrestricted:
                        c.restrict(rows)
                changes = setup.markov_file(corrected, 1, 1) != theirs
            except MatlabError as exc:                               # probabilities the C programs cannot fix
                refused, changes = exc, True
            if changes and not dynare_bug("ms-transition-restrictions", self.rep, self.s.model):
                if refused:
                    raise refused
                for c, new in zip(chains, corrected):
                    c.targets = new.targets
        if any(len(c.durations) > 2 and not (rows or unrestricted) for c, rows, unrestricted in zip(chains, limits, free)):
            from ..options import warn_once
            warn_once(self.s.model, "markov_switching without restrictions, three regimes or more: a regime can only be followed by itself or "
                      "a neighbouring regime (1 by 2, not by 3), up and down with equal probabilities. This is deliberate (Sims, Waggoner and "
                      "Zha, FRB Atlanta WP 2006-22, equation 2), though Dynare's manual does not say it. For a free transition matrix put the "
                      "line  options_.ms.ms_chain(1).restrictions = {};  after markov_switching (ignored with replicate_dynare_bugs=True)",
                      stacklevel=2)

    def regimes(self):
        """``n_regimes``: the number of combinations of the regimes of all chains."""
        return int(np.prod([len(c.durations) for c in self.chains()]))

    def restrictions(self, nvar, nlags):
        """``feval(options_.ms.restriction_fname, ...)`` as :func:`pydyn.ms_sbvar.numerics.estimate` takes it, and the name."""
        const = self.flag("constants_exclusion")
        Q, R = self.cells("Qi"), self.cells("Ri")
        upper, lower = self.flag("upper_cholesky"), self.flag("lower_cholesky")
        if upper and lower:
            raise MatlabError("Upper Cholesky and lower Cholesky decomposition can't be requested at the same time!")
        if upper or lower:
            name = "upper_cholesky" if upper else "lower_cholesky"
        else:
            name = "exclusions" if Q is not None and R is not None else self.ms("restriction_fname")
        self.identification = name
        if name in ("upper_cholesky", "lower_cholesky"):
            return lambda: numerics.cholesky(nvar, nlags, const, name == "upper_cholesky")
        if name == "exclusions" and Q is not None and R is not None:
            return lambda: numerics.exclusions(nvar, nlags, *self.ordered(Q, R, nvar), const)[:2]

        def missing():
            if isinstance(name, str):
                raise Unsupported(f"restriction_fname = {name}: a restriction function of your own (pydyn has upper_cholesky, lower_cholesky and "
                                  "exclusions)", "function")
            raise MatlabError("feval: FUNC must be a string or a function handle (no identifying restrictions: use the svar_identification block)")
        return missing

    def cells(self, name):
        v = self.s.options_["ms"].get(name)
        if not isinstance(v, Cell) or not v.items:
            return None
        return [np.atleast_2d(farr(x)) if np.size(farr(x)) else np.zeros((0, 0)) for x in v.items]

    def ordered(self, Q, R, nvar):
        """``Qi`` and ``Ri`` with their columns in the order of the data (Dynare leaves them in the order of the var statement)."""
        var, obs = list(self.s.model.endo_names), self.names()
        if var == obs:
            return Q, R
        if sorted(var) != sorted(obs):
            from ..options import warn_once
            warn_once(self.s.model, "svar_identification: the restrictions number the variables in the order of the var statement ("
                      + " ".join(var) + ") and the data are those of varobs (" + " ".join(obs) + "), another set: they are not matched",
                      stacklevel=2)
            return Q, R
        at = [var.index(v) for v in obs]

        def padded(M):
            P = np.zeros((M.shape[0], -(-M.shape[1] // nvar) * nvar))
            P[:, :M.shape[1]] = M
            return P

        def columns(M):
            if not M.size:
                return M
            P = padded(M)
            return P[:, [b * nvar + j for b in range(P.shape[1] // nvar) for j in at]]
        Q2, R2 = [columns(M) for M in Q], [columns(M) for M in R]
        same = all(not M.size or np.array_equal(padded(M), N) for M, N in zip([*Q, *R], [*Q2, *R2]))
        if not same and dynare_bug("ms-restrictions-variable-order", self.rep, self.s.model):
            return Q, R
        return Q2, R2

    def data(self):
        """``(observations of the sample, freq, first (year, subperiod), last (year, subperiod), all observations)``."""
        data = self.s._bvar_data()
        freq, year, sub = self.integer("freq", 4), self.integer("initial_year"), self.integer("initial_subperiod", 1)
        last = setup.sample_dates(len(data), freq, year, sub, self.integer("final_year"), self.integer("final_subperiod"))
        return data, freq, (year, sub), last

    def hyperparameters(self):
        mu = np.ravel(np.asarray(self.ms("coefficients_prior_hyperparameters"), float))
        if mu.size != 6:
            raise MatlabError("When specifying the coefficients_prior_hyperparameters, you must pass a vector of 6 numbers")
        return [float(x) for x in mu]

    def refuse_cross(self):
        if self.flag("cross_restrictions") and not self.flag("contemp_reduced_form"):
            raise MatlabError("cross_restrictions: Dynare 7.2 stops with an error for every model (no identification file gives the cross "
                              "restrictions, and ms_sbvar_setup.m uses the undefined Fhat); there is nothing to reproduce")

    def estimate(self, z, freq, log):
        """The constant-parameter estimate that both ``ms_estimation`` and ``sbvar`` start from."""
        nlags = self.integer("nlags", 1, 1)
        return numerics.estimate(z, nlags, freq, self.hyperparameters(), self.restrictions(z.shape[1], nlags), self.flag("bayesian_prior"),
                                 self.flag("contemp_reduced_form"), self.s.rng, log)

    # ------------------------------------------------------------------ ms_estimation.m
    def ms_estimation(self):
        self.say("MS-SBVAR Estimation")
        ft, fto = self.set_tags()
        self.need(programs.INIT)
        if self.flag("create_init"):
            made = self.create_init(ft, fto)
            self.delete(f"init_{ft}.dat", f"matlab_{ft}.prn", f"{ft}_markov_file.dat")
            for name, text in made.items():
                self.write(name, text)
            self.clean_estimation(ft)
            self.clean_estimation(fto)
        else:
            if not all((self.base / n).is_file() for n in (f"init_{ft}.dat", f"matlab_{ft}.prn", f"{ft}_markov_file.dat")):
                raise MatlabError("You must run ms_estimation without no_create_init as you are missing an initialization file it needs.")
            if ft != fto:
                self.clean_estimation(fto)
        o = [(c, self.number(n)) for c, n in (
            ("cb", "convergence_starting_value"), ("ce", "convergence_ending_value"), ("ci", "convergence_increment_value"),
            ("ib", "max_iterations_starting_value"), ("ii", "max_iterations_increment_value"), ("mb", "max_block_iterations"),
            ("repeat_max", "max_repeated_optimization_runs"), ("repeat_tol_obj", "function_convergence_criterion"),
            ("repeat_tol_parms", "parameter_convergence_criterion"), ("random", "number_of_large_perturbations"),
            ("random_small", "number_of_small_perturbations"), ("random_small_ndraws", "number_of_posterior_draws_after_perturbation"),
            ("random_max", "max_number_of_stages"), ("random_tol_obj", "random_function_convergence_criterion"),
            ("random_tol_parms", "random_parameter_convergence_criterion"))]
        self.command("estimate", ft, fto, o, self.inputs(ft), keep=(f"est_final_{fto}.out", f"est_free_{fto}.out", f"{fto}.mat"))
        self.estimation_file(fto, new=True)

    def create_init(self, ft, fto):
        """``ms_sbvar_setup.m``: ``{name: text}`` of the three initialisation files.  The search for the constant-parameter mode runs in Octave's
        arithmetic in both modes (it takes milliseconds): the C programs then start from the same bits as in Dynare."""
        self.refuse_cross()
        data, freq, first, last = self.data()
        if freq not in (4, 12):
            raise MatlabError("data must be monthly or quarterly! (freq = 4 or 12)")
        z = setup.sample(data, freq, *first, *last)
        if not self.flag("bayesian_prior"):
            raise MatlabError("'H0multi' undefined (ms_estimation(no_bayesian_prior): Dynare 7.2 stops there, its C programs need the prior)")
        chains = self.chains()
        with _rl.octave_exact(_rl.available()):
            est = self.estimate(z, freq, self.say)
        nlags = self.integer("nlags")
        text = setup.matlab_file(est, nlags, self.number("alpha"), self.number("beta"), self.number("gsig2_lmdm"), self.integer("specification"))
        markov = setup.markov_file(chains, z.shape[1], nlags)
        with programs.scratch({}) as d:
            (d / "matlab.prn").write_text(text)
            (d / "markov.dat").write_text(markov)
            last = self.program(programs.INIT, ["matlab.prn", "markov.dat", ft], d)
            f = d / f"init_{ft}.dat"
            if not f.is_file():
                raise MatlabError("ms_sbvar_create_init_file wrote no initialization file" + (": " + " | ".join(last) if last else ""))
            init = f.read_text()
        # ms_sbvar_setup.m names its two files after the output tag, which is what a later no_create_init run looks for when both agree
        return {f"matlab_{fto}.prn": text, f"{fto}_markov_file.dat": markov, f"init_{ft}.dat": init}

    def write(self, name, text):
        p = self.base / name
        self.store._check(p, "save")
        p.write_text(text)
        self.store.ledger.record(p)

    # ------------------------------------------------------------------ ms_simulation.m
    def ms_simulation(self):
        self.say("MS-SBVAR Simulation")
        ft, fto = self.set_tags()
        self.need()
        self.delete(*(f"{k}_{fto}.out" for k in ("simulation", "simulation_info", "draws_test", "draws_header")))
        self.estimation_file(ft)
        o = [("ndraws", self.number("mh_replic")), ("burnin", self.number("drop")), ("thin", self.number("thinning_factor")),
             ("mh", self.number("adaptive_mh_draws"))]
        if self.flag("save_draws"):
            o.append(("flat", None))
        self.command("simulate", ft, fto, o, self.inputs(ft), keep=(f"simulation_{fto}.out",))

    # ------------------------------------------------------------------ ms_compute_mdd.m
    def ms_compute_mdd(self):
        self.say("MS-SBVAR Marginal Data Density")
        ft, fto = self.set_tags()
        self.need()
        kind = self.integer("proposal_type")
        if not 1 <= kind <= 6:
            raise MatlabError(f"ms_compute_mdd: unknown proposal_type {kind} (1 to 5)")
        mdd = f"mdd_t{kind}_{fto}.out"
        self.delete(mdd, f"proposal_t{kind}_{fto}.out")
        self.estimation_file(ft)
        st = self.simulation_file(ft)
        o = [("pf", f"simulation_{st}.out"), ("d", self.number("proposal_draws")), ("pt", kind), ("l", self.number("proposal_lower_bound")),
             ("h", self.number("proposal_upper_bound"))]
        if self.flag("use_mean_center"):
            o.append(("use_mean", None))
            if not dynare_bug("ms-mean-center-ignored", self.rep, self.s.model):
                o.append(("mean", None))
        written = st
        if fto != st and not dynare_bug("ms-mdd-output-tag", self.rep, self.s.model):
            o.append(("outtag", fto))
            written = fto
        if written != fto:
            self.delete(f"mdd_t{kind}_{written}.out", f"proposal_t{kind}_{written}.out")
        self.command("mdd", st, fto, o, self.inputs(st, draws={st: st}), keep=(f"mdd_t{kind}_{written}.out",))
        if (self.base / mdd).is_file():
            text = (self.base / mdd).read_text()
            muller, bridge = log_densities(text)
            if (not np.array_equal([muller, bridge], log_densities(text, True), equal_nan=True)
                    and dynare_bug("ms-mdd-negative", self.rep, self.s.model)):
                muller, bridge = log_densities(text, True)
            self.s.set_oo("ms.mueller_log_mdd", _F(muller))
            self.s.set_oo("ms.bridged_log_mdd", _F(bridge))

    # ------------------------------------------------------------------ ms_compute_probabilities.m
    def ms_compute_probabilities(self):
        self.say("MS-SBVAR Compute Regime Probabilities")
        ft, fto = self.set_tags()
        self.need()
        chains = self.chains()
        self.delete(*(f"{k}_{fto}.out" for k in ("smoothed", "filtered", "real_time_smoothed")), f"{fto}/Output/Probabilities")
        self.estimation_file(ft)
        kind = "filtered" if self.flag("filtered_probabilities") else "real_time_smoothed" if self.flag("real_time_smoothed_probabilities") else "smoothed"
        name = f"{kind}_{fto}.out"
        self.command("probabilities", ft, fto, [(kind, None)], self.inputs(ft), keep=(name,))
        if kind != "real_time_smoothed":
            figures.probabilities(self, _numbers(self.base / name), [len(c.durations) for c in chains], fto)

    # ------------------------------------------------------------------ ms_irf.m, ms_forecast.m, ms_variance_decomposition.m
    def after(self, title, folder, kind, extra, percentiles):
        """The common part of the three commands: options, run, and the files of the regimes asked for: ``[(file, what, regime)]``."""
        self.say(title)
        ft, fto = self.set_tags()
        self.need()
        n = len(self.names())
        if n != len(self.s.model.endo_names):
            raise MatlabError(f"the model has {len(self.s.model.endo_names)} endogenous and {n} observed variables: ms_irf, ms_forecast and "
                              "ms_variance_decomposition need all of them observed")
        self.integer("horizon", 12, 1)
        self.estimation_file(ft)
        self.clean_folder(fto, folder)
        where = f"{fto}/{folder}"
        o = [("horizon", self.number("horizon")), ("thin", self.number("thinning_factor")), *extra]
        regime, filtered = self.integer("regime", 0, 0), kind != "forecast" and self.flag("filtered_probabilities")
        if self.flag("regimes"):
            o.append(("regimes", None))
            runs = [f"regime_{i}" for i in range(self.regimes())]
        elif regime:
            if regime > self.regimes():
                raise MatlabError(f"regime = {regime}: there are {self.regimes()} regimes")
            o.append(("regime", regime - 1))
            runs = [f"regime_{regime - 1}"]
        else:
            if filtered:
                o.append(("filtered", None))
            runs = ["filtered" if filtered else "ergodic"]
        draws = None
        if self.flag("parameter_uncertainty"):
            st = self.simulation_file(ft)
            source = ft if st != ft and dynare_bug("ms-simulation-tag-ignored", self.rep, self.s.model) else st
            if not (self.base / f"simulation_{source}.out").is_file():
                raise MatlabError(f"Unable to open posterior draws file: simulation_{source}.out (Dynare 7.2 checks that the file of "
                                  f"simulation_file_tag is there and then reads the one of file_tag)")
            draws = {ft: source}
            o += [("parameter_uncertainty", None), ("shocks_per_parameter", self.number("shocks_per_parameter"))]
        else:
            o.append(("shocks_per_parameter", self.number("shock_draws")))
        size = 1
        if percentiles:
            p = [0.5] if self.flag("median") and kind != "variance_decomposition" else np.ravel(np.asarray(self.ms("percentiles"), float)).tolist()
            if not p or not all(0 < x < 1 for x in p):
                raise MatlabError("options_.ms.percentiles must lie between 0 and 1")
            size = len(p)
            o.append(("percentiles", [size, *p]))
        stem = {"ir": "ir_percentiles_", "forecast": "forecasts_percentiles_",
                "variance_decomposition": "var_decomp_percentiles_" if percentiles else "var_decomp_mean_"}[kind]
        files = [f"{stem}{'' if kind == 'forecast' and r == 'ergodic' else r + '_'}{fto}.out" for r in runs]
        self.command(kind, ft, fto, o, self.inputs(ft, draws=draws), folder=where, keep=[f"{where}/{f}" for f in files])
        return fto, where, size, [(self.base / where / f, r) for f, r in zip(files, runs)]

    def table(self, file, size, columns, rows=None):
        """``reshape_ascii_*_data.m``: horizon by columns for one percentile, else percentiles by horizon by columns."""
        h = self.integer("horizon")
        a = _numbers(file)
        rows = rows or h
        if a.shape[1] < columns or len(a) < rows * size:
            raise MatlabError(f"{file.name} holds a {a.shape[0]}x{a.shape[1]} table where {rows * size}x{columns} is needed")
        if size <= 1:
            return a
        return np.stack([a[rows * j:rows * (j + 1), :columns] for j in range(size)])

    def save(self, where, name, variable, value):
        self.store.save(self.base / where / name, {variable: ret(value.copy())})

    def ms_irf(self, varlist=()):
        varlist = [str(v) for v in varlist]
        bad = [v for v in varlist if v not in self.s.model.endo_names]
        if bad:
            raise MatlabError(f"{bad[0]} isn't and endogenous variable")
        fto, where, size, runs = self.after("MS-SBVAR Impulse Response Function", "IRF", "ir", [], True)
        n = len(self.names())
        for file, r in runs:
            data = self.table(file, size, n * n)
            i = r[7:] if r.startswith("regime_") else None
            self.save(where, f"irf_regime_{i}.mat" if i else "irf.mat", "irf_data", data)
            title = f"Impulse Response{'s' if self.flag('regimes') else ''}, Regime {int(i) + 1}" if i else f"Impulse Response {r.capitalize()}"
            if varlist and dynare_bug("ms-irf-variable-list", self.rep, self.s.model):
                raise MatlabError("'var_list' undefined (plot_ms_irf.m: Dynare 7.2 stops when ms_irf has a list of variables; the results are in "
                                  f"{where})")
            figures.irf(self, data, title, fto, varlist)

    def ms_forecast(self):
        d = self.integer("forecast_data_obs", 0, 0)
        fto, where, size, runs = self.after("MS-SBVAR Forecasts", "Forecast", "forecast", [("nodate", None), ("data", d)], True)
        n = len(self.names())
        for file, r in runs:
            rows = self.integer("horizon") + d                     # the program writes the data rows as well
            if d and size > 1 and dynare_bug("ms-forecast-data-rows", self.rep, self.s.model):
                rows = None
            data = self.table(file, size, n, rows)
            i = r[7:] if r.startswith("regime_") else None
            self.save(where, f"forecast_regime_{i}.mat" if i else "forecast.mat", "forecast_data", data)
            title = f"Forecast, Regime{'s' if self.flag('regimes') else ''} {int(i) + 1}" if i else "Forecast"
            figures.forecast(self, data, title, fto, i if self.flag("regimes") else None)

    def ms_variance_decomposition(self):
        fto, where, size, runs = self.after("MS-SBVAR Variance Decomposition", "Variance_Decomposition", "variance_decomposition", [],
                                            self.flag("error_bands"))
        n = len(self.names())
        for file, r in runs:
            data = self.table(file, size, n * n)
            i = r[7:] if r.startswith("regime_") else None
            self.save(where, f"variance_decomposition_regime_{i}.mat" if i else "variance_decomposition.mat", "vd_data", data)
            title = f"Variance Decomposition, Regime {int(i) + 1}" if i else f"Variance Decomposition {r.capitalize()}"
            figures.variance_decomposition(self, data, title, fto, i if self.flag("regimes") else None)

    # ------------------------------------------------------------------ svar_global_identification_check.m
    def global_identification(self):
        name = self.ms("restriction_fname")
        if ((self.flag("upper_cholesky") or self.flag("lower_cholesky")) and name not in ("upper_cholesky", "lower_cholesky")
                and not dynare_bug("ms-check-with-cholesky", self.rep, self.s.model)):
            name = "upper_cholesky"
        if name in ("upper_cholesky", "lower_cholesky"):
            self.say("\nSBVAR: Cholesky identification is always identified\n")
            return True
        Q, R, n = self.cells("Qi"), self.cells("Ri"), len(self.names())
        if Q is None or R is None:
            raise MatlabError("matrix cannot be indexed with { (svar_global_identification_check reads the exclusions of the "
                              "svar_identification block; Dynare 7.2 does not look for upper_cholesky or lower_cholesky there)")
        ok = numerics.globally_identified(n, self.integer("nlags", 1, 0), *self.ordered(Q, R, n), self.s.rng)
        self.say("\nThe sufficient condition for SBVAR identification is met\n" if ok else
                 "\nWARNGING: The sufficient condition for SBVAR identification is not met\n")
        return ok

    # ------------------------------------------------------------------ sbvar.m, ms_mardd.m, msstart2.m
    _NEVER = {"cms": "conditions on future shocks", "ncsk": "conditions on shocks", "dummy_obs": "dummy observations in the sample",
              "real_pseudo_forecast": "pseudo real time forecasts"}

    def sbvar(self):
        """Returns a dict with everything ``msstart2.m`` and ``ms_mardd.m`` compute (Dynare keeps it in the workspace of the function).  Both modes
        use Octave's arithmetic where the reference LAPACK is installed: the matrices are small and the sampler is compiled."""
        with _rl.octave_exact(_rl.available()):
            return self._sbvar()

    def _sbvar(self):
        say = self.say
        self.delete("outm.mat", "outactqmygdata.prn", "outdata_a0dp_const.mat", "outyrqm.prn")
        for k, what in self._NEVER.items():
            if self.flag(k):
                raise MatlabError(f"sbvar({k}): {what}: Dynare 7.2 stops with an error in msstart2.m; there is nothing to reproduce")
        if not self.flag("indxestima"):
            raise MatlabError("You must set IxEstima=1 in msstart to run this program")
        data, freq, first, last = self.data()
        years = int(float(self.s.opt("forecast", 0) or 0)) or 4
        if freq not in (1, 4, 12):
            raise MatlabError("Error: this code is only good for monthly/quarterly/yearly data!!!")
        self.refuse_cross()
        z = setup.sample(data, freq, *first, *last)
        names, n = self.names(), z.shape[1]
        logs = self.logs(names)
        dates = _s.calendar(freq, first, last)
        table = np.column_stack([dates, z])
        begin = first if first[1] == 1 else (first[0] + 1, 1)
        annual, by_period = _s.growth_tables(table, freq, logs, begin, last)
        self.prn("outactqmygdata.prn", by_period)
        rows = "".join("%4.0f %2.0f" % tuple(r[:2]) + "".join(" %8.3f" % v for v in r[2:]) + "\n" for r in annual)
        self.write("outyrqm.prn", rows)
        say(rows)
        figures.sbvar_data(self, by_period, names, freq)
        nlags = self.integer("nlags", 1, 1)
        est = self.estimate(z, freq, say)
        out = {"A0hat": est.A0, "Fhat": est.Aplus}
        A0inv = est.A0inv if est.A0inv is not None else np.asarray(numerics.inv(est.A0))
        B = est.post.P[0] if est.mode is None else _divide(est.Aplus, est.A0)
        self.show("A0hat", est.A0)
        if est.mode is not None:
            m = est.mode
            say(f"fhat = {m.f:.5g}   itct = {m.itct}   fcount = {m.fcount}   retcodehat = {m.retcode}")
            self.store.save(self.base / "outm.mat", {"xhat": m.x[:, None], "A0hat": est.A0, "A0hatinv": A0inv, "grad": m.g[:, None], "fhat": _F(m.f),
                                                     "itct": _F(float(m.itct)), "fcount": _F(float(m.fcount)), "retcodehat": _F(float(m.retcode))})
        self.show("Fhat", est.Aplus)
        out["imfhat"] = _s.impulse(B, A0inv, nlags, 4 * freq)
        figures.sbvar_irf(self, out["imfhat"], names, self.flag("indxgimfhat"))
        d = est.data
        last_x = np.concatenate([d.y[-1], d.phi[-1, :n * (nlags - 1)], [1.0]])
        steps = _s.calendar(freq, (last[0] + 1, 1) if last[1] == freq else (last[0], last[1] + 1), (last[0] + years, last[1]))
        ahead = np.column_stack([steps, _s.forecast(B, last_x, n, len(steps))])
        past = _s.between(table, (last[0] - 4, 1), last)
        out["yforehate"] = ahead
        out["yafyrghate"], _ = _s.growth_tables(np.vstack([past, ahead]), freq, logs)
        actual, _ = _s.growth_tables(past, freq, logs)
        self.show("yafyrghate", out["yafyrghate"])
        want = self.flag("indxgforhat")
        if self.ms("indxgforehat") is not None and self.flag("indxgforehat") != want:
            if not (self.s.fig_on() and dynare_bug("ms-forecast-figure-switch", self.rep, self.s.model)):
                want = self.flag("indxgforehat")
        figures.sbvar_forecast(self, out["yafyrghate"], actual, names, freq, f"{last[0]}:{last[1]} Forecast", want)
        out["rootsinv"] = _s.inverse_roots(B, n, nlags)
        say("Moduli of the roots: " + " ".join("%.5g" % v for v in np.abs(out["rootsinv"])))
        U = est.U
        bhat = numerics.a2b(est.A0, U) if est.mode is not None else est.A0.ravel(order="F")[est.A0.ravel(order="F") != 0]
        n0 = np.array([[u.shape[1]] for u in U], float)
        self.store.save(self.base / "outdata_a0dp_const.mat", {"A0hat": est.A0, "bhat": bhat[:, None], "Aphat": est.Aplus, "n0const": n0})
        dens = _s.log_mdd(est, self.s.rng, log=say)
        out.update(vlog_a0p=dens.vlog_a0p, vlog_Y_a=dens.vlog_Y_a, logMarLHres=dens.logMarLHres, vlog_a0_Yao=dens.vlog_a0_Yao,
                   vlog_ap_Ya0=dens.vlog_ap_Ya0, vlogY=dens.vlogY)
        say("Prior pdf -- log(p(a0hat, a+hat)): %.5g" % dens.vlog_a0p)
        say("LH pdf -- log(p(Y|a0hat, a+hat)): %.5g" % dens.vlog_Y_a)
        say("Posterior Kernal -- logp(ahat) + logp(Y|ahat): %.5g" % (dens.vlog_Y_a + dens.vlog_a0p))
        say("Posterior pdf -- log(p(a0_i_hat|a0_other_hat, Y)): " + " ".join("%.5g" % v for v in dens.vlog_a0_Yao))
        say("Posterior pdf -- log(p(aphat|a0hat, Y)): %.5g" % dens.vlog_ap_Ya0)
        say("\n************ Marginal Likelihood of Y or Marginal Data Density: ************\nvlogY = %.5g" % dens.vlogY)
        self.s.sbvar_result = out
        return out

    def logs(self, names):
        """``options_.ms.vlistlog``: the positions of the variables in logs."""
        v = self.ms("vlistlog")
        v = [v] if isinstance(v, str) else [str(x) for x in (v or [])] if not isinstance(v, np.ndarray) else []
        bad = [x for x in v if x not in names]
        if bad:
            raise MatlabError("The following symbols are not endogenous variables: " + " ".join(bad))
        return sorted(names.index(x) for x in v)

    def show(self, name, M):
        self.say(f"{name} =\n\n" + "\n".join("".join("%13.5g" % v for v in r) for r in np.atleast_2d(M)) + "\n")

    def prn(self, name, M):
        """``save <name> M -ascii``."""
        self.write(name, "".join("".join(" %.8e" % v for v in r) + "\n" for r in M))


def _divide(b, A):
    from ..semistructural.numerics import rsolve
    return np.asarray(rsolve(b, A))


def _elements(v):
    """The elements of a struct array."""
    if isinstance(v, Struct):
        return [v]
    return list(v.elems) if isinstance(v, StructArray) else []


def _numbers(path):
    """``load(path, '-ascii')``."""
    rows = [[float(x) for x in line.replace(",", " ").split()] for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or len({len(r) for r in rows}) != 1:
        raise MatlabError(f"load: unable to determine file format of '{Path(path).name}'")
    return np.array(rows, float)


def log_densities(text, positive_only=False):
    """The Muller and Bridge log marginal data densities in ``mdd_t<k>_<tag>.out`` (-1 where none is found).  ``positive_only``: read them with the
    regular expression of ``ms_compute_mdd.m``, which knows neither a minus sign nor a negative exponent."""
    number = r"(\d+.\d+e\+\d+)" if positive_only else r"([-+]?(?:\d+\.\d+(?:e[-+]?\d+)?|inf|nan))"
    out = []
    for who in ("Muller", "Bridge"):
        found = re.findall(who + r" \w+\(\w+\) = " + number, text)
        try:
            out.append(float(found[-1]) if found else -1.0)
        except ValueError:                                       # str2double of what "." matched
            out.append(float("nan"))
    return tuple(out)


def load_flat_file(tag, folder="."):
    """``[Q, A0, Aplus, Zeta] = load_flat_file(tag)``: the parameters of the estimation ``tag`` from ``est_flat_<tag>.out`` as arrays (one page
    per regime).  Dynare's function rounds every number to about five digits on the way (``eval`` of ``num2str``); this one does not."""
    folder = Path(folder)
    head = folder / f"est_flat_header_{tag}.out"
    if not head.is_file():
        raise MatlabError(f"Can't find est_flat_header_{tag}.out")
    names, values = head.read_text().split(), (folder / f"est_flat_{tag}.out").read_text().split()
    cells = {}
    for name, v in zip(names, values):
        m = re.fullmatch(r"(\w+?)(?:\[(\d+)\])?\((\d+),(\d+)\)", name)
        if m is None:
            raise MatlabError(f"est_flat_header_{tag}.out: '{name}' is not the name of a parameter")
        cells.setdefault(m[1], {})[int(m[3]) - 1, int(m[4]) - 1, int(m[2] or 1) - 1] = float(v)
    out = {}
    for name in ("Q", "A0", "Aplus", "Zeta"):
        c = cells.get(name)
        if not c:
            out[name] = np.zeros((0, 0))
            continue
        a = np.zeros(tuple(max(k[i] for k in c) + 1 for i in range(3)))
        for k, v in c.items():
            a[k] = v
        out[name] = a[:, :, 0] if a.shape[2] == 1 else a
    return out
