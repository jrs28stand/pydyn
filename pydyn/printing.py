# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License for more details.
"""Dynare's results tables, printed by ``pydyn.dynare()`` as Dynare prints them.

Ports of the printing lines of ``dyntable.m``, ``disp_steady_state.m``, ``display_static_residuals.m``, ``check.m``,
``stoch_simul.m``, ``disp_dr.m``, ``disp_th_moments.m``, ``disp_moments.m``, ``display_estimation_results_table.m``,
``GetPosteriorParametersStatistics.m`` and ``+osr/run.m``. Nothing here changes ``oo_``, ``M_`` or ``options_``.
"""

from __future__ import annotations

import numpy as np

from . import matlab as _ml
from .latex import get_labels_transformed_vars
from .matlab import farr
from .moments import _dyntable, _filter_subtitle

_PRIOR_NAMES = ["", "beta", "gamm", "norm", "invg", "unif", "invg2", "", "weibl"]


def _g(x, fmt="%g"):
    """``sprintf`` of one number as Octave writes it (``Inf``, ``NaN``)."""
    x = float(x)
    if np.isfinite(x):
        return fmt % x
    s = "NaN" if np.isnan(x) else ("Inf" if x > 0 else "-Inf")
    width = fmt[1:-1].split(".")[0]
    return s.rjust(int(width)) if width else s


def _width(names):
    return max((len(n) for n in names), default=0)


class PrintingMixin:
    """The printing of :class:`pydyn.results.Results`. ``self.quiet`` (``pydyn.dynare(quiet=True)``) and
    ``options_.noprint`` silence it."""

    quiet = False

    # ------------------------------------------------------------------ plumbing
    def _printing(self):
        return not self.quiet and not self.opt_flag("noprint")

    def _say(self, *lines):
        """One ``disp`` per argument (``""`` is Dynare's ``skipline``)."""
        _ml._emit("".join(line + "\n" for line in lines))

    def _table(self, title, headers, labels, values, label_width, val_width, precision):
        values = np.atleast_2d(np.asarray(values, float))
        self._say(_dyntable(title, list(headers), list(labels), values, label_width, val_width, precision))

    def _names(self, key):
        return [str(x) for x in self.M_[key].items]

    # ------------------------------------------------------------------ steady, resid, check, model_info
    def print_steady_state(self):
        if not self._printing():
            return
        names = self._names("endo_names")
        ss = np.asarray(farr(self.oo_["steady_state"])).ravel(order="F")
        n, w = int(len(self.model.orig_endo_names)), _width(names)
        head = "STEADY-STATE RESULTS FOR THE UNLOGGED VARIABLES:" if self.opt_flag("loglinear") else "STEADY-STATE RESULTS:"
        self._say("", head, "", *[f"{names[i]:<{w}} \t\t {_g(ss[i].real)}" for i in range(n)])

    def print_resid(self):
        """``resid;``: the residuals of the static equations at oo_.steady_state."""
        from .steady import static_residuals
        if not self._printing() or self.opt_flag("ramsey_policy") or self.opt_flag("discretionary_policy"):
            return
        m = self.model
        y = self._ss_start()
        xs = np.asarray(farr(self.oo_["exo_steady_state"]), float).ravel(order="F") if m.n_exo else np.zeros(0)
        params = m.params.copy()
        try:
            with np.errstate(all="ignore"):
                if m.steady_state_model is not None or m.steady_state_fn is not None:
                    y = self.evaluate_steady_state(y, xs, check=False)[0]
                z = np.asarray(static_residuals(m, np.asarray(y, float), xs, params), float).ravel()
        except Exception as exc:                  # noqa: BLE001 - the table is a report; the run goes on as before
            self._say("", f"resid: pydyn cannot evaluate the residuals here ({exc})")
            return
        eqs = m.raw.get("model", [])
        tags = [str(v) for e in eqs for v in (e.get("tags") or {}).values()]
        tw, nw = _width(tags) + 1, len(str(len(z)))
        tol = float(self.opt("solve_tolf", None) or np.finfo(float).eps ** (1 / 3)) / 100
        non_zero = self.opt_flag("steady.non_zero")
        out, any_ = [], False
        for i in range(min(int(len(m.orig_endo_names)), len(z))):
            v = 0.0 if abs(z[i]) < tol else z[i]
            any_ = any_ or v != 0
            if non_zero and v == 0:
                continue
            tag = (eqs[i].get("tags") or {}).get("name") if i < len(eqs) else None
            if tag is None:
                out.append(f"Equation number {i + 1}: {_g(v)}")
            else:
                out.append(f"Equation number {i + 1:>{nw}}: {str(tag):<{tw}}: {_g(v, '%14.6f')}")
        if non_zero and not any_:
            out.append("All residuals are zero")
        self._say("", "", "Residuals of the static equations:", *out, "", "")

    def print_check(self, eig, info):
        if not self._printing():
            return
        eig = np.asarray(eig)
        eig = eig[np.argsort(np.abs(eig), kind="stable")]
        rows = ["".join(_g(v, "%16.4g") + sep for v, sep in ((abs(e), " "), (np.real(e), " "), (np.imag(e), "")))
                for e in eig]
        edim = int(np.sum(np.abs(eig) > self._qz()))
        nsfwrd = int(np.ravel(farr(self.M_["nsfwrd"]))[0])
        if info and info[0] == 5:
            verdict = "The rank condition is NOT verified."
        elif edim != nsfwrd:
            verdict = "The order condition is NOT verified."
        elif info and info[0] in (3, 4):
            verdict = "The rank condition is NOT verified."
        else:
            verdict = "The order and rank conditions are verified."
        self._say("", "EIGENVALUES:", "%16s %16s %16s" % ("Modulus", "Real", "Imaginary"), *rows, "",
                  f"There are {edim} eigenvalue(s) larger than 1 in modulus for {nsfwrd} forward-looking variable(s).",
                  verdict, "")

    def print_model_info(self):
        if not self._printing():
            return
        m = self.model
        lli = np.asarray(m.lead_lag_incidence)             # (variables, [lag, current, lead])
        names = m.endo_names
        lagged = [lli[j, 0] != 0 for j in range(len(names))]
        leading = [lli[j, 2] != 0 for j in range(len(names))]
        states = [f"{v}(-1)" for v, f in zip(names, lagged) if f]
        forward = [f"{v}(1)" for v, f in zip(names, leading) if f]
        static = [v for v, lg, ld in zip(names, lagged, leading) if not lg and not ld]
        self._say("", "Information about a (dynamic model)", "",
                  "The following variables appear with a lag and are therefore states:", *states, "",
                  "The following variables appear with a lead and are therefore forward-looking variables:", *forward, "",
                  "The following variables do not appear with a lead or lag and are therefore purely static variables:",
                  *static, "")

    # ------------------------------------------------------------------ stoch_simul: model summary, decision rules
    def print_model_summary(self):
        if not self._printing():
            return
        if not self.opt_flag("nomodelsummary"):
            self._summary_tables()
        self._say("")                                      # stoch_simul.m: the skipline before disp_dr

    def _summary_tables(self):
        M = self.M_
        num = lambda k: int(np.ravel(farr(M[k]))[0])                                                   # noqa: E731
        self._say("", "MODEL SUMMARY", "",
                  f"  Number of variables:         {num('endo_nbr')}",
                  f"  Number of stochastic shocks: {num('exo_nbr')}",
                  f"  Number of state variables:   {num('nspred')}",
                  f"  Number of jumpers:           {num('nsfwrd')}",
                  f"  Number of static variables:  {num('nstatic')}")
        exo = self._names("exo_names")
        Sigma = np.atleast_2d(np.asarray(farr(M["Sigma_e"]), float))
        self._table("MATRIX OF COVARIANCE OF EXOGENOUS SHOCKS", ["Variables"] + exo, exo, Sigma, _width(exo) + 2, 10, 6)
        skew = np.atleast_2d(np.asarray(farr(M["Skew_e"]), float)) if "Skew_e" in M else np.zeros((0, 4))
        if skew.size and skew.shape[0] > 0:
            labs, vals = [], []
            for row in skew:
                i1, i2, i3 = int(row[0]) - 1, int(row[1]) - 1, int(row[2]) - 1
                labs.append(f"Skew({exo[i1]})" if i1 == i2 == i3 else f"Skew({exo[i1]}, {exo[i2]}, {exo[i3]})")
                vals.append(row[3])
            self._table("COSKEWNESS OF EXOGENOUS SHOCKS", ["Entry", "Value"], labs, np.array(vals).reshape(-1, 1),
                        _width(labs) + 2, 10, 4)
        H = np.atleast_2d(np.asarray(farr(M["H"]), float))
        if not np.all(np.diag(H) == 0):
            labs = [f"SE_{v}" for v in self.model.varobs]
            self._table("MATRIX OF COVARIANCE OF MEASUREMENT ERRORS", ["Variables"] + labs, labs, H, _width(labs) + 2, 10, 6)

    def _aux_name(self, index, lag=-1):
        """``subst_auxvar.m``: the name of endogenous variable ``index`` (0-based) at ``lag``."""
        m = self.model
        names = m.endo_names
        aux = next((a for a in m.raw.get("aux_vars", []) if int(a.get("endo_index", 0)) - 1 == index), None)
        if index < len(m.orig_endo_names) or aux is None:
            return f"{names[index]}({lag})"
        kind = int(aux["type"])
        orig = aux.get("orig_index")
        orig = None if orig is None else int(orig) - 1
        if kind == 1:
            return f"{names[orig]}({int(aux.get('orig_lead_lag', 0)) + lag})"
        if kind == 2:
            return f"{aux.get('orig_expr', names[index])}(+1)"
        if kind == 3:
            shift = int(aux.get("orig_lead_lag", 0))
            return f"{m.exo_names[orig]}({shift + lag - (1 if shift == 0 else 0)})"
        if kind == 4:
            return str(aux.get("orig_expr", names[index]))
        if kind == 7:
            return f"log({names[orig]}({lag}))"
        if kind == 8:
            return f"diff({names[orig]})"
        return f"{names[index]}({lag})"

    def print_decision_rules(self, var_list):
        if not self._printing() or self.opt_flag("nofunctions"):
            return
        m = self.model
        dr = self.oo_["dr"]
        order = int(self.opt("order", 2))
        if self.opt_flag("linear") or "ghxx" not in dr:
            order = 1
        arr = lambda k: np.atleast_2d(np.asarray(farr(dr[k]), float))                                  # noqa: E731
        ghx, ghu = arr("ghx"), arr("ghu")
        nx, nu = ghx.shape[1], ghu.shape[1]
        k1 = np.asarray(farr(dr["order_var"]), float).ravel(order="F").astype(int) - 1
        where = np.empty(len(k1), int)
        where[k1] = np.arange(len(k1))
        endo, exo = m.endo_names, m.exo_names
        iv = [int(where[m._ie[v]]) for v in var_list]
        shown = [endo[k1[i]] for i in iv]
        loglin = self.opt_flag("loglinear")
        width = max([16] + [len(v) + 2 for v in shown]) + (5 if loglin else 0)
        aux = m.raw.get("aux_vars", [])
        extra = 0 if not aux else (17 if any(int(a["type"]) == 4 for a in aux) else 3)
        lw = max(_width(shown) + (5 if loglin else 0), _width(exo))
        lw = max(2 * (lw + extra) + 2, 20) if order > 1 else max(lw + extra, 20)
        tol = self.opt("dr_display_tol", 1e-6)
        tol = float(np.ravel(tol)[0])

        def cell(x):
            if not abs(x) >= tol:
                return "0".rjust(width), False
            s = _g(x, f"%{width}.6f")
            return (s if len(s) <= width else _g(x, f"%{width}.6e")), True

        lines = ["POLICY AND TRANSITION FUNCTIONS",
                 " " * lw + "".join((f"log({v})" if loglin else v).rjust(width) for v in shown)]

        def row(label, values):
            cells = [cell(x) for x in values]
            if any(flag for _, flag in cells):
                lines.append(label.ljust(lw) + "".join(s for s, _ in cells))

        ys = np.asarray(farr(dr["ys"]), float).ravel(order="F")
        ghs2 = np.asarray(farr(dr["ghs2"]), float).ravel(order="F") if order > 1 else None
        row("Constant", [ys[k1[i]] + (ghs2[i] / 2 if order > 1 else 0.0) for i in iv])
        if order > 1:
            row("(correction)", [ghs2[i] / 2 for i in iv])
        nstatic = int(np.ravel(farr(self.M_["nstatic"]))[0])
        if "state_var" in dr:
            state = np.asarray(farr(dr["state_var"]), float).ravel(order="F").astype(int) - 1
        else:
            state = k1[nstatic:nstatic + nx]
        states = [self._aux_name(int(s)) for s in state]
        for k in range(nx):
            row(f"log({states[k]})" if loglin else states[k], [ghx[i, k] for i in iv])
        for k in range(nu):
            row(exo[k], [ghu[i, k] for i in iv])
        if order > 1:
            ghxx, ghuu, ghxu = arr("ghxx"), arr("ghuu"), arr("ghxu")
            for k in range(nx):
                for j in range(k + 1):
                    row(f"{states[k]},{states[j]}", [ghxx[i, k * nx + j] / (2 if k == j else 1) for i in iv])
            for k in range(nu):
                for j in range(k + 1):
                    row(f"{exo[k]},{exo[j]}", [ghuu[i, k * nu + j] / (2 if k == j else 1) for i in iv])
            for k in range(nx):
                for j in range(nu):
                    row(f"{states[k]},{exo[j]}", [ghxu[i, k * nu + j] for i in iv])
        self._say(*lines)

    # ------------------------------------------------------------------ disp_th_moments.m, disp_moments.m
    def print_moments(self, mom, names, ivar, order):
        if not self._printing():
            return
        endo, exo = self.model.endo_names, self.model.exo_names
        ivar = [int(i) for i in ivar]
        loglin = self.opt_flag("loglinear")
        labels = lambda keep=None: get_labels_transformed_vars(                                        # noqa: E731
            endo, ivar if keep is None else [ivar[k] for k in keep], loglin)
        nodecomp = self.opt_flag("nodecomposition")
        nocorr = self.opt_flag("nocorr")
        if mom.kind == "simulated":
            self._print_simulated(mom, names, ivar, order, labels, exo, nodecomp, nocorr)
            return
        approx = "APPROXIMATED " if order == 2 else ""
        z = np.column_stack([mom.mean, mom.std, mom.variance])
        headers = ["VARIABLE", "MEAN", "STD. DEV.", "VARIANCE"]
        i1 = np.nonzero(np.abs(mom.variance) > 1e-12)[0]
        if mom.kind == "pruned":
            plain = [endo[i] for i in ivar]
            self._table("THEORETICAL MOMENTS BASED ON PRUNED STATE SPACE", headers, plain, z, _width(plain) + 2, 11, 4)
            if len(i1) == 0:
                self._nothing_to_correlate()
                return
            if not nocorr and mom.corr is not None:
                self._say("")
                self._table("MATRIX OF CORRELATIONS BASED ON PRUNED STATE SPACE", ["Variables"] + plain, plain, mom.corr,
                            _width(plain) + 2, 8, 4)
            if mom.ar > 0 and mom.autocorr:
                self._say("")
                labs = [plain[k] for k in i1]
                self._table("COEFFICIENTS OF AUTOCORRELATION BASED ON PRUNED STATE SPACE",
                            ["Order "] + [str(i) for i in range(1, mom.ar + 1)], labs,
                            np.column_stack([np.diag(a)[i1] for a in mom.autocorr]), _width(labs) + 2, 8, 4)
            if order == 2 and not nodecomp and len(exo) > 1:
                self._print_variance_decomposition(mom, ivar, np.arange(len(ivar)), approx, labels)
            self._print_conditional(mom, order, names, labels)
            return
        st = np.nonzero(mom.stationary)[0]
        if len(st):
            self._table(_filter_subtitle(approx + "THEORETICAL MOMENTS", mom), headers, labels(), z,
                        _width(labels()) + 2, 11, 4)
            if len(exo) > 1 and not nodecomp:
                self._print_variance_decomposition(mom, ivar, st, approx, labels)
        self._print_conditional(mom, order, names, labels)
        if len(i1) == 0:
            self._nothing_to_correlate()
            return
        if not nocorr and len(st) and mom.corr is not None:
            self._say("")
            labs = labels(i1)
            self._table(_filter_subtitle(approx + "MATRIX OF CORRELATIONS", mom), ["Variables"] + labs, labs,
                        mom.corr[np.ix_(i1, i1)], _width(labs) + 2, 8, 4)
        if mom.ar > 0 and len(st) and mom.autocorr:
            self._say("")
            labs = labels(i1)
            self._table(_filter_subtitle(approx + "COEFFICIENTS OF AUTOCORRELATION", mom),
                        ["Order "] + [str(i) for i in range(1, mom.ar + 1)], labs,
                        np.column_stack([np.diag(a)[i1] for a in mom.autocorr]), _width(labs) + 2, 8, 4)

    def _nothing_to_correlate(self):
        self._say("", "All endogenous are constant or non stationary, not displaying correlations and auto-correlations", "")

    def _print_variance_decomposition(self, mom, ivar, rows, approx, labels):
        if mom.variance_decomposition is None:
            return
        exo = self.model.exo_names
        self._say("")
        title = _filter_subtitle(approx + "VARIANCE DECOMPOSITION (in percent)", mom)
        labs = labels(rows)
        lw = _width(labs) + 2
        if mom.variance_decomposition_me is not None and mom.me_var_names:
            me = list(mom.me_var_names)
            self._table(title + " WITH MEASUREMENT ERROR", [" "] + exo + ["ME"], me, mom.variance_decomposition_me, lw, 8, 2)
        self._table(title, [" "] + exo, labs, mom.variance_decomposition[rows], lw, 8, 2)

    def _print_conditional(self, mom, order, names, labels):
        exo = self.model.exo_names
        for cvd, addon, head in ((mom.conditional_variance_decomposition, "", exo),
                                 (mom.conditional_variance_decomposition_me, " - WITH MEASUREMENT ERROR", exo + ["ME"])):
            if cvd is None:
                continue
            labs = list(mom.me_var_names) if addon else labels()
            self._say("", ("APPROXIMATED " if order == 2 else "") + "CONDITIONAL VARIANCE DECOMPOSITION (in percent)" + addon)
            for j, h in enumerate(mom.conditional_steps):
                self._say(f"Period {int(h)}:")
                self._table("", [" "] + head, labs, 100 * cvd[:, j, :], _width(labs) + 2, 8, 2)

    def _print_simulated(self, mom, names, ivar, order, labels, exo, nodecomp, nocorr):
        labs = labels()
        lw = _width(labs) + 2
        lags = [str(i) for i in range(1, mom.ar + 1)]
        if not self.opt_flag("nomoments"):
            z = np.column_stack([mom.mean, mom.std, mom.variance, mom.skewness, mom.kurtosis])
            self._table(_filter_subtitle("MOMENTS OF SIMULATED VARIABLES", mom),
                        ["VARIABLE", "MEAN", "STD. DEV.", "VARIANCE", "SKEWNESS", "KURTOSIS"], labs, z, lw, 16, 6)
        if not nocorr and mom.corr is not None:
            self._table(_filter_subtitle("CORRELATION OF SIMULATED VARIABLES", mom),
                        ["VARIABLE"] + [self.model.endo_names[i] for i in ivar], labs, mom.corr, lw, 8, 4)
        if mom.ar > 0 and mom.autocorr:
            self._table(_filter_subtitle("AUTOCORRELATION OF SIMULATED VARIABLES", mom), ["VARIABLE"] + lags, labs,
                        np.column_stack([np.diag(a) for a in mom.autocorr]), lw, 8, 4)
        if nodecomp or len(exo) < 2 or mom.variance_decomposition is None:
            return
        self._say("")
        title = _filter_subtitle("VARIANCE DECOMPOSITION SIMULATING ONE SHOCK AT A TIME (in percent)", mom)
        head = [" "] + exo
        vd = mom.variance_decomposition
        width = _width([self.model.endo_names[i] for i in ivar]) + 2
        self._table(title, head + ["Tot. lin. contr."], labs, np.column_stack([vd, np.sum(vd, axis=1)]), width, 8, 2)
        if mom.variance_decomposition_me is not None and mom.me_var_names:
            vm = mom.variance_decomposition_me
            self._table(title + " WITH MEASUREMENT ERROR", head + ["ME", "Tot. lin. contr."], list(mom.me_var_names),
                        np.column_stack([vm, np.sum(vm, axis=1)]), width, 8, 2)
        self._say("Note: numbers do not add up to 100 due to non-zero correlation of simulated shocks in small samples"
                  if order == 1 else "Note: numbers do not add up to 100 due to i) non-zero correlation of simulated shocks "
                  "in small samples and ii) nonlinearity", "")

    # ------------------------------------------------------------------ estimation
    # Dynare prints these whatever options_.noprint says: only quiet silences them
    def _estimated_groups(self, est):
        """``(heading, [(label, position)])`` in the order of Dynare's tables."""
        groups, ip = {}, 0
        for key in ("vx", "vn", "cx", "cn", "sx"):
            for _, _, name in est._groups[key]:
                label = name.split(" ", 1)[1]
                groups.setdefault(key, []).append((",".join(x.strip() for x in label.split(",")), ip))
                ip += 1
        for _, _, name in est._groups["p"]:
            groups.setdefault("p", []).append((name, ip))
            ip += 1
        for name in est.names[ip:]:
            groups.setdefault("init", []).append((name.split(" ", 1)[-1], ip))
            ip += 1
        heads = (("p", "parameters"), ("vx", "standard deviation of shocks"), ("vn", "standard deviation of measurement errors"),
                 ("cx", "correlation of shocks"), ("cn", "correlation of measurement errors"), ("sx", "skewness of shocks"),
                 ("init", "initial states"))
        # row_header_width.m: with structural parameters, the longest of bayestopt_.name ("stderr e" for a shock)
        lengths = [len(label) - (key in ("cx", "cn")) for key, g in groups.items() for label, _ in g]    # corr: no comma
        width = max(lengths + [len(v) for v in est.names if "p" in groups], default=0)
        return width, [(k, title, groups[k]) for k, title in heads if k in groups]

    def print_mode_table(self, est, x, stdh, title, value=None):
        """``display_estimation_results_table.m``."""
        if self.quiet:
            return
        if value is not None:
            self._say("", f"Final value of minus the log posterior (or likelihood):{_g(value, '%f')} ")
        self._say(self.mode_table_text(est, x, stdh, title))

    def mode_table_text(self, est, x, stdh, title, field=None):
        """The text of ``display_estimation_results_table.m`` (also the tables of ``method_of_moments``)."""
        x, stdh = np.asarray(x, float), np.asarray(stdh, float)
        width, groups = self._estimated_groups(est)
        pr = est.prior
        bayes = "posterior" in (field or title).lower()          # contains(field_name, 'posterior')
        out = ["", f"RESULTS FROM {title.upper()} ESTIMATION"]
        if bayes:
            head = f"{'':<{width}} {'prior mean':>10} {'mode':>8} {'s.d.':>7} {'prior':>6} {'pstdev':>6}"
        else:
            head = f"{'':<{width}} {'Estimate':>10} {'s.d.':>7} {'t-stat':>6}"
        for _, heading, rows in groups:
            out += [heading, head, ""]
            for label, i in rows:
                if bayes:
                    out.append(f"{label:<{width}} {_g(pr.p1[i], '%10.4f')} {_g(x[i], '%8.4f')} {_g(stdh[i], '%7.4f')} "
                               f"{_PRIOR_NAMES[int(pr.shape[i])]:>6} {_g(pr.p2[i], '%6.4f')} ")
                else:
                    with np.errstate(all="ignore"):
                        t = abs(x[i]) / stdh[i]
                    out.append(f"{label:<{width}} {_g(x[i], '%10.4f')} {_g(stdh[i], '%7.4f')} {_g(t, '%7.4f')} ")
            out.append("")
        return "\n".join(out)

    def print_laplace(self, value):
        if not self.quiet:
            self._say("", f"Log data density [Laplace approximation] is {_g(value, '%f')}.", "")

    def print_posterior_table(self, est, stats):
        """``GetPosteriorParametersStatistics.m``; ``stats`` are pydyn's posterior statistics of the draws."""
        if self.quiet:
            return
        md = self.oo_.get("MarginalDensity")
        md = md if md is not None else {}
        self._say("", "", "ESTIMATION RESULTS", "")
        newline = True                 # Dynare's MHM line has no newline of its own: the next skipline ends it
        for key, text in (("hssmc", "Log data density is"), ("dsmh", "Log data density is"),
                          ("ModifiedHarmonicMean", "Log data density (Modified Harmonic Mean) is")):
            if key in md:
                newline = key != "ModifiedHarmonicMean"
                self._say(f"{text} {_g(np.ravel(farr(md[key]))[0], '%f')}.")
                break
        width, groups = self._estimated_groups(est)
        pr = est.prior
        level = float(self.opt("mh_conf_sig", 0.9))
        hpd = f"{level * 100:g}% HPD interval"
        head = f"{'':<{width}} {'prior mean':>12} {'post. mean':>12} {hpd:>23} {'prior':>8} {'pstdev':>12}"
        for n, (_, heading, rows) in enumerate(groups):
            out = ([""] if n or newline else []) + [heading, head, ""]
            for label, i in rows:
                out.append(f"{label:<{width}} {_g(pr.p1[i], '%12.3f')} {_g(stats.mean[i], '% 12.4f')} "
                           f"{_g(stats.hpd_inf[i], '%11.4f')} {_g(stats.hpd_sup[i], '%11.4f')} "
                           f"{_PRIOR_NAMES[int(pr.shape[i])]:>8} {_g(pr.p2[i], '%12.4f')}")
            self._say(*out)

    def print_importance_sampling(self, est, orig, new, this_filter, orig_filter, level):
        """The table of ``+occbin/posterior_importance_sampling.m``; ``orig``, ``new``: posterior moments per parameter."""
        if self.quiet:
            return
        self._say("", "", "ESTIMATION RESULTS: OccBin importance sampling from linear MCMC", "")
        width, groups = self._estimated_groups(est)
        pr = est.prior
        hpd = f"{level * 100:g}% HPD interval"
        head = f"{'':<{width}} {'filter':>8} {'prior mean':>12} {'post. mean':>12} {hpd:>23} {'prior':>8} {'pstdev':>12}"

        def moments(m):
            return f"{_g(m['mean'], '%12.4f')} {_g(m['hpd'][0], '%11.4f')} {_g(m['hpd'][1], '%11.4f')}"
        for _, heading, rows in groups:
            out = ["", heading, head, ""]
            for label, i in rows:
                out.append(f"{label:<{width}} {this_filter:<8} {_g(pr.p1[i], '%12.3f')} {moments(new[i])} "
                           f"{_PRIOR_NAMES[int(pr.shape[i])]:>8} {_g(pr.p2[i], '%12.4f')}")
                out.append(f"{'':<{width}} {orig_filter:<20}  {moments(orig[i])}")
            self._say(*out)

    # ------------------------------------------------------------------ posterior_sampler.m, CutSample.m, mcmc_diagnostics.m
    def print_sampler_summary(self, record, max_nruns):
        """The diagnostic output at the end of ``posterior_sampler.m``; ``record``: the last mh-history file."""
        if self.quiet:
            return
        md = np.atleast_2d(np.asarray(record["MhDraws"], float))
        files = int(np.sum(md[:, 1]))
        chains = lambda v, fmt: [f"{'':55}Chain {i + 1:>2}: {fmt(a)}" for i, a in enumerate(np.ravel(v))]     # noqa: E731
        tag = "Estimation::mcmc: "
        acc = np.asarray(record["AcceptanceRatio"], float)
        self._say("", f"{tag}Number of mh files: {files} per block.",
                  f"{tag}Total number of generated files: {files * acc.size}.",
                  f"{tag}Total number of iterations: {(files - 1) * max_nruns + int(md[-1, 2])}.",
                  f"{tag}Current acceptance ratio per chain:", *chains(acc, lambda a: f"{100 * a:g}%"))
        evals = record.get("FunctionEvalPerIteration")
        if evals is not None and np.size(evals) and np.nanmax(np.asarray(evals, float)) > 1:
            self._say(f"{tag}Current function evaluations per iteration:",
                      *chains(np.asarray(evals, float), lambda a: f"{a:g}"))

    def print_cut_sample(self, total_draws, total_files, first_file, first_line, first_draw):
        if self.quiet:
            return
        tag = "Estimation::mcmc: "
        self._say(f"{tag}Total number of MH draws per chain: {total_draws}.",
                  f"{tag}Total number of generated MH files: {total_files}.",
                  f"{tag}I'll use mh-files {first_file} to {total_files}.",
                  f"{tag}In MH-file number {first_file} I'll start at line {first_line}.",
                  f"{tag}Finally I keep {total_draws - first_draw + 1} draws per chain.", "")

    def print_inefficiency_factors(self, names, ifac):
        """``ifac``: chains x parameters."""
        if not self._printing():
            return
        ifac = np.atleast_2d(np.asarray(ifac, float))
        self._table("MCMC Inefficiency factors per block", ["Parameter"] + [f"Block {j + 1}" for j in range(ifac.shape[0])],
                    names, ifac.T, _width(names) + 2, 12, 3)
        self._say("")

    def print_geweke(self, names, table, chain, taper_steps, first, last_begin, first_end, draws):
        """One chain's Geweke table; ``table``: parameters x (mean, std, p-values)."""
        if self.quiet:
            return
        self._say("", "", f"Convergence diagnostics results for chain {chain}.", "",
                  f"Geweke (1992) Convergence Tests, based on means of draws {first} to {last_begin} vs {first_end} to {draws} "
                  f"for chain {chain}.", "p-values are for Chi2-test for equality of means.")
        if not self.opt_flag("noprint"):
            self._table("", ["Parameter", "Post. Mean", "Post. Std", "p-val No Taper"]
                        + [f"p-val {t}% Taper" for t in taper_steps], names, table, 3, 12, 3)
        self._say("", "")

    def print_raftery_lewis(self, names, r, qrs, chain):
        if not self._printing():
            return
        data = np.column_stack([np.ravel(r[k]) for k in ("M_burn", "N_prec", "N_total", "k_thin")]).astype(float)
        data = np.vstack([data, data.max(axis=0)])
        labels = list(names) + ["Maximum"]
        self._table(f"Raftery/Lewis (1992) Convergence Diagnostics, based on quantile q={qrs[0]:4.3f} with precision "
                    f"r={qrs[1]:4.3f} with probability s={qrs[2]:4.3f} for chain {chain}.",
                    ["Variables", "M (burn-in)", "N (req. draws)", "N+M (total draws)", "k (thinning)"], labels, data,
                    _width(labels) + 2, 10, 0)

    # ------------------------------------------------------------------ osr
    def print_osr(self, params, value):
        if not self._printing():
            return
        labels = list(params)
        self._table("OPTIMAL VALUE OF THE PARAMETERS", ["Variables", "Value"], labels,
                    np.array([params[k] for k in labels], float).reshape(-1, 1), _width(labels) + 2, 10, 6)
        self._say("", f"Objective function : {_g(value, '%16.6g')}", "")

    # ------------------------------------------------------------------ welfare
    def print_welfare(self, pv):
        if not self._printing():
            return
        sim = int(self.opt("order", 2)) > 2
        word = "Simulated" if sim else "Approximated"
        cond = pv["conditional"]
        num = lambda v: _g(np.ravel(farr(v))[0], "%10.8f")                                             # noqa: E731
        if self.opt_flag("discretionary_policy"):
            self._say("", f"Approximated value of unconditional welfare with discretionary policy:  {num(pv['unconditional'])}",
                      "", f"Approximated value of conditional welfare with discretionary policy: {num(cond)}")
        elif hasattr(cond, "keys"):
            self._say("", f"{word} value of unconditional welfare:  {num(pv['unconditional'])}",
                      "", f"{word} value of conditional welfare:",
                      f"    - with initial Lagrange multipliers set to 0: {num(cond['zero_initial_multiplier'])}",
                      "    - with initial Lagrange multipliers set to steady state: "
                      f"{num(cond['steady_initial_multiplier'])}", "")
        else:
            self._say("", f"{word} value of unconditional welfare:  {num(pv['unconditional'])}",
                      "", f"{word} value of conditional welfare: {num(cond)}")

    def print_perfect_foresight(self, ok):
        if self._printing():
            self._say("Perfect foresight solution found." if ok else "Failed to solve perfect foresight model", "")
