# This file is part of pydyn.
#
# The code below transliterates routines of Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org;
# GPL-3.0-or-later), modified in 2026: matlab/latex/{dyn_latex_table,write_latex_parameter_table,write_latex_definitions,
# write_latex_prior_table,collect_latex_files}.m and the TeX parts of matlab/stochastic_solver/stoch_simul.m,
# matlab/moments/{disp_th_moments,disp_th_moments_pruned_state_space,disp_moments,display_unconditional_variance_decomposition}.m.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The LaTeX files Dynare 7.2 writes (docs/LATEX.md).

Two sources, as in Dynare:

* the preprocessor writes ``<name>/latex/{original,dynamic,static,steady_state}[_content].tex`` for the statements
  ``write_latex_*_model`` while it preprocesses the .mod file; :func:`pydyn.preprocessor.run_preprocessor` runs it once more (in a
  scratch folder, on the macro-expanded source) when the file has such a statement and keeps the files; ``Results.run`` installs
  them below the .mod folder;
* the MATLAB side: tables (``dyn_latex_table``: ``<name>/latex/<name>_<title>.tex``), eps-loaders (``<name>/graphs/<name>_IRF.tex``),
  ``write_latex_parameter_table`` / ``_definitions`` / ``_prior_table``, ``collect_latex_files`` (``<name>_TeX_binder.tex``).

Every file goes through the ledger of ``pydyn.gfx`` (only inside the .mod folder, never over a file pydyn did not write).  The
``fprintf`` of Dynare's code is Octave's: the transliterations call the interpreter's ``_sprintf`` with the format strings
exactly as Dynare writes them.  The time stamps (``datestr(now,0)``) differ from run to run, as in Dynare.
"""
from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import numpy as np

from .matlab import Cell, MatlabError, Struct, farr, _sprintf

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
#: the names of the preprocessor's model files below ``<name>/latex``
PREPROCESSOR_FILES = ("original", "dynamic", "static", "steady_state")


def datestr_now():
    """``datestr(now, 0)``: ``dd-mmm-yyyy HH:MM:SS``."""
    t = time.localtime()
    return f"{t.tm_mday:02d}-{_MONTHS[t.tm_mon - 1]}-{t.tm_year} {t.tm_hour:02d}:{t.tm_min:02d}:{t.tm_sec:02d}"


class TexFile:
    """A file under construction: ``fprintf`` appends what Octave's ``fprintf(fid, fmt, ...)`` would print; ``close`` writes it
    through the ledger (a file that exists and that pydyn did not write is left alone, with a warning)."""

    def __init__(self, core, rel):
        self.core, self.rel = core, rel
        self.parts = []

    def fprintf(self, fmt, *args):
        self.parts.append(_sprintf(fmt, list(args)))

    def write(self, text):
        self.parts.append(text)

    def close(self):
        rel, text = self.rel, "".join(self.parts)
        name, M = self.core.name, getattr(self.core, "M_", None)
        dname = M.get("dname") if hasattr(M, "get") else None
        if isinstance(dname, str) and dname and dname != name and rel.startswith(name + "/"):
            # M_.dname of an estimation or method_of_moments with dirname: the folders latex/ and graphs/ are below it
            rel = dname + rel[len(name):]
            text = text.replace("{" + name + "/graphs/", "{" + dname + "/graphs/")
        return self.core.gfx.write_text(rel, text)


def cellofchararraymaxlength(strs):
    return max((len(s) for s in strs), default=0)


def _delete_dollar(strs):
    """The ``begin_dollar``/``end_dollar`` step of ``dyn_latex_table``: all strings begin and end with ``$``: drop both."""
    if all(s.startswith("$") for s in strs) and all(s.endswith("$") for s in strs):
        return [s[1:-1] if len(s) > 1 else s[1:][:-1] for s in strs]
    return list(strs)


def get_labels_transformed_vars(endo_names, var_indices, loglinear, tex=False):
    """``get_labels_transformed_vars.m``."""
    if loglinear:
        return [("\\log(" if tex else "log(") + endo_names[i] + ")" for i in var_indices]
    return [endo_names[i] for i in var_indices]


class LatexMixin:
    """The LaTeX writers of :class:`pydyn.results.Results`."""

    # ------------------------------------------------------------------ plumbing
    def _tex_on(self):
        return self.opt_flag("TeX")

    def _tex_cells(self, key):
        c = self.M_[key]
        return [str(x) for x in c.items] if isinstance(c, Cell) else []

    def _tex_names(self, kind):
        """(plain, tex) names of ``endo``, ``exo`` or ``param`` from M_."""
        return self._tex_cells(f"{kind}_names"), self._tex_cells(f"{kind}_names_tex")

    def _tex_graph_eps(self):
        gf = self.opt("graph_format", "eps")
        gf = [gf] if isinstance(gf, str) else list(gf)
        return "eps" in [str(x) for x in gf]

    def tex_open(self, rel):
        return TexFile(self, rel)

    # ------------------------------------------------------------------ dyn_latex_table.m
    def dyn_latex_table(self, title, latex_title, headers, labels, values, label_width, val_width, val_precis,
                        optional_header=None, caller="stoch_simul", headers_row=False, folder=None, noprint=None):
        """``dyn_latex_table(M_, options_, title, LaTeXtitle, headers, labels, values, label_width, val_width, val_precis
        [, optional_header])``: ``<name>/latex/<name>_<LaTeXtitle>.tex``.  ``caller`` is the name of the routine that called it
        (the first line of the file says ``created by <caller>``); ``headers_row`` is true where Dynare's ``headers`` is a row
        cell array (its ``size(headers,1)`` is then 1, the number in the footer's multicolumn).  ``folder``: ``M_.dname`` of the
        call (default the model's name); ``noprint``: the call's own ``options_.noprint``."""
        if self.opt_flag("noprint") if noprint is None else noprint:
            return None
        headers, labels = list(headers), list(labels)
        if len(headers) < 2:
            raise MatlabError("headers length must be >= 2")
        labels = _delete_dollar(labels)
        headers = _delete_dollar(headers)
        values = np.atleast_2d(np.asarray(values, float))
        base_width = cellofchararraymaxlength([headers[0]] + labels) + 2
        label_width = base_width if label_width is None else max(base_width, label_width)
        label_format_leftbound = _sprintf(r'$%%-%ds$', [float(label_width)])
        fin = np.isfinite(values)
        if not fin.any():
            values_length = 4
        else:
            with np.errstate(divide="ignore"):
                values_length = max(np.ceil(np.max(np.log10(np.abs(values[fin])))), 1) + val_precis + 1
        if values.size and np.all(np.any(values < 0, axis=0)):    # ``if any(values < 0)``: true where every column has a negative number
            values_length += 1
        headers_length = cellofchararraymaxlength(headers[1:])
        val_width = max(headers_length, values_length) + 4 if val_width is None else max(max(headers_length, values_length) + 4, val_width)
        val_width = int(val_width)
        value_format = _sprintf(r'%%%d.%df', [float(val_width), float(val_precis)])
        header_string_format = _sprintf(r'$%%%ds$', [float(val_width)])
        header_string = _sprintf(label_format_leftbound, [headers[0].replace("\\", "\\\\")])
        header_code_string = "l" + "c" * (len(headers) - 1)
        for h in headers[1:]:
            header_string = header_string + r'\t & \t ' + _sprintf(header_string_format, [h.replace("\\", "\\\\")])
        header_string = header_string + r'\\\\\n'
        f = self.tex_open(f"{self.name if folder is None else folder}/latex/{self.name}_{latex_title}.tex")
        f.fprintf("%% " + datestr_now() + ", created by " + caller)
        f.fprintf(r' \n')
        f.fprintf(r' \n')
        f.fprintf(r'\\begin{center}\n')
        f.fprintf(r'\\begin{longtable}{%s} \n', header_code_string)
        f.fprintf(r'\\caption{' + title + r'}\\\\\n ')
        f.fprintf(r'\\label{Table:' + latex_title + r'}\\\\\n')
        f.fprintf(r'\\toprule \n')
        for h in (optional_header or []):
            f.fprintf(r'%s\n', h)
        f.fprintf(header_string)
        f.fprintf(r'\\midrule \\endfirsthead \n')
        f.fprintf(r'\\caption{(continued)}\\\\\n ')
        f.fprintf(r'\\toprule \\\\ \n')
        for h in (optional_header or []):
            f.fprintf(r'%s\n', h)
        f.fprintf(header_string)
        f.fprintf(r'\\midrule \\endhead \n')
        f.fprintf(r'\\midrule \\multicolumn{' + str(1 if headers_row else len(headers)) + r'}{r}{(Continued on next page)} \\\\ \\bottomrule \\endfoot \n')
        f.fprintf(r'\\bottomrule \\endlastfoot \n')
        for i in range(values.shape[0]):
            if i >= len(labels):
                raise MatlabError(f"index ({i + 1},_): out of bound {len(labels)} (dimensions are {len(labels)}x1)")
            f.fprintf(label_format_leftbound, labels[i])
            f.fprintf(r'\t & \t' + value_format, *[values[i, j] for j in range(values.shape[1])])
            f.fprintf(r' \\\\ \n')
        f.fprintf(r'\\end{longtable}\n ')
        f.fprintf(r'\\end{center}\n')
        f.fprintf(r'%% End of TeX file.\n')
        return f.close()

    # ------------------------------------------------------------------ stoch_simul.m: covariance of the shocks
    def tex_model_summary(self):
        """The TeX tables of stoch_simul.m's MODEL SUMMARY block (``covar_ex_shocks``, ``coskew_ex_shocks``, ``covar_ME``)."""
        if not self._tex_on() or self.opt_flag("noprint") or self.opt_flag("nomodelsummary"):
            return
        exo, exo_tex = self._tex_names("exo")
        Sigma = np.atleast_2d(np.asarray(farr(self.M_["Sigma_e"]), float))
        title = "MATRIX OF COVARIANCE OF EXOGENOUS SHOCKS"
        labels = exo_tex
        headers = ["Variables"] + labels
        self.dyn_latex_table(title, "covar_ex_shocks", headers, labels, Sigma, cellofchararraymaxlength(labels) + 2, 10, 6)
        skew = np.atleast_2d(np.asarray(farr(self.M_["Skew_e"]), float)) if "Skew_e" in self.M_ else np.zeros((0, 4))
        if skew.size and skew.shape[0] > 0:
            labs, vals = [], []
            for row in skew:
                i1, i2, i3 = int(row[0]) - 1, int(row[1]) - 1, int(row[2]) - 1
                labs.append(f"Skew({exo_tex[i1]})" if i1 == i2 == i3 else f"Skew({exo_tex[i1]}, {exo_tex[i2]}, {exo_tex[i3]})")
                vals.append(row[3])
            self.dyn_latex_table("COSKEWNESS OF EXOGENOUS SHOCKS", "coskew_ex_shocks", ["Entry", "Value"], labs,
                                 np.array(vals).reshape(-1, 1), cellofchararraymaxlength(labs) + 2, 10, 6)
        H = np.atleast_2d(np.asarray(farr(self.M_["H"]), float))
        if not np.all(np.diag(H) == 0):
            # Dynare labels this table with the TeX names of the exogenous variables (not those of the observed ones)
            self.dyn_latex_table("MATRIX OF COVARIANCE OF MEASUREMENT ERRORS", "covar_ME", ["Variables"] + exo_tex, exo_tex, H,
                                 cellofchararraymaxlength(exo_tex) + 2, 10, 6)

    # ------------------------------------------------------------------ disp_th_moments.m, disp_moments.m
    def tex_moments(self, mom, names, ivar, order=None):
        """The TeX tables of the moments (``th_*`` for theoretical moments, ``sim_*`` for simulated ones, the pruned
        state-space variants)."""
        if not self._tex_on():
            return
        from .moments import _filter_subtitle
        endo, endo_tex = self._tex_names("endo")
        exo, exo_tex = self._tex_names("exo")
        ivar = [int(i) for i in ivar]
        loglin = self.opt_flag("loglinear")
        if mom.kind == "simulated":
            self._tex_sim_moments(mom, ivar, endo, endo_tex, exo_tex, loglin)
            return
        if mom.kind == "pruned":
            self._tex_pruned_moments(mom, ivar, endo_tex)
            return
        stationary = np.nonzero(mom.stationary)[0]
        order2 = (int(self.opt("order", 2)) if order is None else order) == 2
        approx = "APPROXIMATED " if order2 else ""
        z = np.column_stack([mom.mean, mom.std, mom.variance])
        if len(stationary) > 0:
            title = _filter_subtitle(approx + "THEORETICAL MOMENTS", mom)
            headers = ["VARIABLE", "MEAN", "STD. DEV.", "VARIANCE"]
            labels = get_labels_transformed_vars(endo_tex, ivar, loglin, True)
            self.dyn_latex_table(title, "th_moments", headers, labels, z, cellofchararraymaxlength(labels) + 2, 11, 4,
                                 caller="disp_th_moments")
            nodecomp = self.opt_flag("nodecomposition")
            if len(exo) > 1 and not nodecomp and mom.variance_decomposition is not None:
                title = _filter_subtitle(approx + "VARIANCE DECOMPOSITION (in percent)", mom)
                headers = [" "] + exo_tex
                labs = get_labels_transformed_vars(endo_tex, [ivar[k] for k in stationary], loglin, True)
                lh = cellofchararraymaxlength(labs) + 2
                self.dyn_latex_table(title, "th_var_decomp_uncond", headers, labs, mom.variance_decomposition[stationary], lh, 8, 2,
                                     caller="display_unconditional_variance_decomposition")
                if mom.variance_decomposition_me is not None and mom.me_var_names:
                    pos = [names.index(v) for v in mom.me_var_names]
                    labs_me = get_labels_transformed_vars(endo_tex, [ivar[k] for k in pos], loglin, True)
                    self.dyn_latex_table(title + " WITH MEASUREMENT ERROR", "th_var_decomp_uncond_ME", headers + ["ME"], labs_me,
                                         mom.variance_decomposition_me, lh, 8, 2,
                                         caller="display_unconditional_variance_decomposition")
        i1 = np.nonzero(np.abs(mom.variance) > 1e-12)[0]
        if len(i1) == 0:
            return
        if not self.opt_flag("nocorr") and len(stationary) > 0 and mom.corr is not None:
            title = _filter_subtitle(approx + "MATRIX OF CORRELATIONS", mom)
            labels = get_labels_transformed_vars(endo_tex, [ivar[k] for k in i1], loglin, True)
            self.dyn_latex_table(title, "th_corr_matrix", ["Variables"] + labels, labels, mom.corr[np.ix_(i1, i1)],
                                 cellofchararraymaxlength(labels) + 2, 8, 4, caller="disp_th_moments")
        if mom.ar > 0 and len(stationary) > 0 and mom.autocorr:
            z = np.column_stack([np.diag(a)[i1] for a in mom.autocorr])
            title = _filter_subtitle(approx + "COEFFICIENTS OF AUTOCORRELATION", mom)
            labels = get_labels_transformed_vars(endo_tex, [ivar[k] for k in i1], loglin, True)
            self.dyn_latex_table(title, "th_autocorr_matrix", ["Order "] + [str(i) for i in range(1, mom.ar + 1)], labels, z,
                                 cellofchararraymaxlength(labels) + 2, 8, 4, caller="disp_th_moments")

    def _tex_sim_moments(self, mom, ivar, endo, endo_tex, exo_tex, loglin):
        from .moments import _filter_subtitle
        labels = get_labels_transformed_vars(endo, ivar, loglin, False)
        labels_tex = get_labels_transformed_vars(endo_tex, ivar, loglin, True)
        if not self.opt_flag("nomoments"):
            z = np.column_stack([mom.mean, mom.std, mom.variance, mom.skewness, mom.kurtosis])
            self.dyn_latex_table(_filter_subtitle("MOMENTS OF SIMULATED VARIABLES", mom), "sim_moments",
                                 ["VARIABLE", "MEAN", "STD. DEV.", "VARIANCE", "SKEWNESS", "KURTOSIS"], labels_tex, z,
                                 cellofchararraymaxlength(labels) + 2, 16, 6, caller="disp_moments")
        if not self.opt_flag("nocorr") and mom.corr is not None:
            self.dyn_latex_table(_filter_subtitle("CORRELATION OF SIMULATED VARIABLES", mom), "sim_corr_matrix",
                                 ["VARIABLE"] + [endo_tex[i] for i in ivar], labels_tex, mom.corr,
                                 cellofchararraymaxlength(labels) + 2, 8, 4, caller="disp_moments")
        if mom.ar > 0 and mom.autocorr:
            z = np.column_stack([np.diag(a) for a in mom.autocorr])
            self.dyn_latex_table(_filter_subtitle("AUTOCORRELATION OF SIMULATED VARIABLES", mom), "sim_autocorr_matrix",
                                 ["VARIABLE"] + [str(i) for i in range(1, mom.ar + 1)], labels_tex, z,
                                 cellofchararraymaxlength(labels_tex) + 2, 8, 4, caller="disp_moments")
        if not self.opt_flag("nodecomposition") and len(exo_tex) > 1 and mom.variance_decomposition is not None:
            title = _filter_subtitle("VARIANCE DECOMPOSITION SIMULATING ONE SHOCK AT A TIME (in percent)", mom)
            headers = [" "] + exo_tex
            vd = mom.variance_decomposition
            lab_tex = [endo_tex[i] for i in ivar]
            self.dyn_latex_table(title, "sim_var_decomp", headers + ["Tot. lin. contr."], labels_tex,
                                 np.column_stack([vd, np.sum(vd, axis=1)]), cellofchararraymaxlength(lab_tex) + 2, 8, 2,
                                 caller="disp_moments")
            if mom.variance_decomposition_me is not None and mom.me_var_names:
                names = [endo[i] for i in ivar]
                pos = [ivar[names.index(v)] for v in mom.me_var_names]
                labs_me = get_labels_transformed_vars(endo_tex, pos, loglin, True)
                vm = mom.variance_decomposition_me
                self.dyn_latex_table(title + " WITH MEASUREMENT ERROR", "sim_var_decomp_ME", headers + ["ME", "Tot. lin. contr."],
                                     labs_me, np.column_stack([vm, np.sum(vm, axis=1)]), cellofchararraymaxlength(lab_tex) + 2, 8, 2,
                                     caller="disp_moments")

    def _tex_pruned_moments(self, mom, ivar, endo_tex):
        """disp_th_moments_pruned_state_space.m: ``labels = M_.endo_names_tex(i_var,:)``, ``headers`` a row for the moments."""
        z = np.column_stack([mom.mean, mom.std, mom.variance])
        labels = [endo_tex[i] for i in ivar]
        title = "THEORETICAL MOMENTS BASED ON PRUNED STATE SPACE"
        self.dyn_latex_table(title, "th_moments", ["VARIABLE", "MEAN", "STD. DEV.", "VARIANCE"], labels, z,
                             cellofchararraymaxlength(labels) + 2, 11, 4, caller="disp_th_moments_pruned_state_space",
                             headers_row=True)
        if not self.opt_flag("nocorr") and mom.corr is not None:
            self.dyn_latex_table("MATRIX OF CORRELATIONS BASED ON PRUNED STATE SPACE", "th_corr_matrix", ["Variables"] + labels,
                                 labels, mom.corr, cellofchararraymaxlength(labels) + 2, 8, 4,
                                 caller="disp_th_moments_pruned_state_space")
        if mom.ar > 0 and mom.autocorr:
            i1 = np.nonzero(np.abs(mom.variance) > 1e-12)[0]
            z = np.column_stack([np.diag(a)[i1] for a in mom.autocorr])
            labs = [endo_tex[ivar[k]] for k in i1]
            self.dyn_latex_table("COEFFICIENTS OF AUTOCORRELATION BASED ON PRUNED STATE SPACE", "th_autocorr_matrix",
                                 ["Order "] + [str(i) for i in range(1, mom.ar + 1)], labs, z, cellofchararraymaxlength(labs) + 2,
                                 8, 4, caller="disp_th_moments_pruned_state_space")

    # ------------------------------------------------------------------ stoch_simul.m: eps-loader of the IRFs
    def tex_irf_open(self):
        """The header of ``<name>/graphs/<name>_IRF.tex`` (an eps-loader; the figures are listed unless ``nograph``)."""
        self._irf_tex = None
        if self._tex_on() and self._tex_graph_eps():
            f = self.tex_open(f"{self.name}/graphs/{self.name}_IRF.tex")
            f.fprintf(r'%% TeX eps-loader file generated by stoch_simul.m (Dynare).\n')
            f.fprintf("%% " + datestr_now() + r'\n')
            f.fprintf(r' \n')
            self._irf_tex = f

    def tex_irf_shock(self, shock, nplots, relative):
        """The ``\\begin{figure}`` entries of one shock's IRF figures (written only when figures are made)."""
        f = getattr(self, "_irf_tex", None)
        if f is None or self.opt_flag("nograph") or nplots <= 0:
            return
        from .figures import pltorg
        exo, exo_tex = self._tex_names("exo")
        ix = exo.index(shock)
        tit, tit_tex = exo[ix], exo_tex[ix]
        nbplt, nr, nc, lr, lc, nstar = pltorg(nplots)
        tw = float(self.opt("figures.textwidth", 0.8))
        base = f"{self.name}/graphs/{self.name}"

        def one(width, suffix, caption, label):
            f.fprintf(r'\\begin{figure}[H]\n')
            f.fprintf(r'\\centering \n')
            f.fprintf(r'\\includegraphics[width=%2.2f\\textwidth]{%s_IRF_%s%s}\n', width, base, tit, suffix)
            f.fprintf(caption)
            f.fprintf(label)
            f.fprintf(r'\\end{figure}\n')
            f.fprintf(r' \n')
        if nbplt == 1:
            one(tw * min(nplots / nc, 1), "", r'\\caption{Impulse response functions (orthogonalized shock to $' + tit_tex + r'$).}\n',
                r'\\label{Fig:IRF:' + tit + r'}\n')
        elif nbplt > 1:
            kind = "Relative impulse" if relative else "Impulse"
            for fig in range(1, nbplt):
                one(tw * min(nstar / nc, 1), str(fig), r'\\caption{' + kind + r' response functions (orthogonalized shock to $' + tit_tex + r'$).}',
                    r'\\label{Fig:IRF:' + tit + ":" + str(fig) + r'}\n')
            m = nplots - (nbplt - 1) * nstar
            one(tw * min(m / lc, 1), str(nbplt), r'\\caption{' + kind + r' response functions (orthogonalized shock to $' + tit_tex + r'$).}',
                r'\\label{Fig:IRF:' + tit + ":" + str(nbplt) + r'}\n')

    def tex_irf_close(self):
        f = getattr(self, "_irf_tex", None)
        if f is None:
            return
        f.fprintf(r' \n')
        f.fprintf(r'%% End Of TeX file. \n')
        f.close()
        self._irf_tex = None

    # ------------------------------------------------------------------ write_latex_parameter_table.m, write_latex_definitions.m
    def st_write_latex_parameter_table(self, st):
        """``write_latex_parameter_table``: ``<name>/latex/<name>_latex_parameters.tex``."""
        M = self.M_
        names = self._tex_cells("param_names")
        tex = self._tex_cells("param_names_tex")
        long = self._tex_cells("param_names_long")
        params = np.asarray(farr(M["params"]), float).ravel(order="F")
        long_present = names != long
        f = self.tex_open(f"{self.name}/latex/{self.name}_latex_parameters.tex")
        f.fprintf(r'\\begin{center}\n')
        f.fprintf(r'\\begin{longtable}{ccc}\n' if long_present else r'\\begin{longtable}{cc}\n')
        f.fprintf(r'\\caption{Parameter Values}\\\\%%\n')
        f.fprintf(r'\\toprule%%\n')
        f.fprintf(r'\\multicolumn{1}{c}{\\textbf{Parameter}} &\n')
        f.fprintf(r'\\multicolumn{1}{c}{\\textbf{Value}} ')
        f.fprintf(r'&\n \\multicolumn{1}{c}{\\textbf{Description}}\\\\%%\n' if long_present else r' \\\\%%\n')
        f.fprintf(r'\\midrule%%\n')
        f.fprintf(r'\\endfirsthead\n')
        f.fprintf(r'\\multicolumn{3}{c}{{\\tablename} \\thetable{} -- Continued}\\\\%%\n' if long_present
                  else r'\\multicolumn{2}{c}{{\\tablename} \\thetable{} -- Continued}\\\\%%\n')
        f.fprintf(r'\\midrule%%\n')
        f.fprintf(r'\\multicolumn{1}{c}{\\textbf{Parameter}} &\n')
        f.fprintf(r'\\multicolumn{1}{c}{\\textbf{Value}} ')
        f.fprintf(r'&\n  \\multicolumn{1}{c}{\\textbf{Description}}\\\\%%\n' if long_present else r'\\\\%%\n')
        f.fprintf(r'\\midrule%%\n')
        f.fprintf(r'\\endhead\n')
        for j in range(len(tex)):
            if long_present:
                lt = long[j].replace("_", r"\_").replace("%", r"\%")
                f.fprintf(r'$%s$ \t & \t %4.3f \t & \t %s\\\\\n', tex[j], params[j], lt)
            else:
                f.fprintf(r'$%s$ \t & \t %4.3f \\\\\n', tex[j], params[j])
        f.fprintf(r'\\bottomrule%%\n')
        f.fprintf(r'\\end{longtable}\n')
        f.fprintf(r'\\end{center}\n')
        f.close()

    def fn_generate_trace_plots(self, args, nargout):
        """``generate_trace_plots(chain_number)``: the trace plots are figures (not drawn by pydyn.dynare()); with ``options_.TeX``
        Dynare also writes one loader per plot, ``<name>/graphs/<name>_TracePlot_<plot>.tex`` (matlab/estimation/trace_plot.m)."""
        from .matlab import MatlabError, Unsupported
        if len(args) != 1 or nargout:
            raise MatlabError("generate_trace_plots: invalid call")
        chains = [int(v) for v in np.ravel(farr(args[0]))]
        ctx = getattr(self, "_est_ctx", None)
        mc = ctx.get("mc") if ctx else None
        if mc is None or hasattr(mc, "log_marginal_density"):
            raise Unsupported("generate_trace_plots: needs the draws of a Metropolis-Hastings-type sampler of the last estimation "
                              "(pydyn does not read them from files, nor does it handle the SMC samplers here)", "function")
        if max(chains) > mc.draws.shape[0]:
            raise MatlabError("generate_trace_plots:: chain number is bigger than existing number of chains")
        if not self.opt_flag("TeX"):
            return []                                  # only the figures: not drawn
        est = ctx["est"]
        m = self.model
        exo, endo, par = (self._tex_cells(k) for k in ("exo_names_tex", "endo_names_tex", "param_names_tex"))
        nb = mc.draws.shape[0]
        suffix_name = "_".join(str(c) for c in chains)
        suffix_tex = ", ".join(str(c) for c in chains)

        def write(plot, caption):
            if len(chains) == 1:
                plot = f"{plot}_blck_{chains[0]}"
                if nb > 1:
                    caption += f" (block number {chains[0]})."
            else:
                plot = f"{plot}_blck_{suffix_name}"
                caption += f" (blocks {suffix_tex})."
            f = self.tex_open(f"{self.name}/graphs/{self.name}_TracePlot_{plot}.tex")
            f.write("\\begin{figure}[H]\n\\centering\n")
            f.write(f"  \\includegraphics[width=0.8\\textwidth]{{{self.name}/graphs/TracePlot_{plot}}}\\\\\n")
            f.write(f"    \\caption{{{caption}}}\n\\end{{figure}}\n")
            f.close()

        write("Posterior", "Trace plot for the posterior density")
        names = list(est.names)
        stderr_x = [n[7:].strip() for n in names if n.startswith("stderr ") and n[7:].strip() in m.exo_names]
        stderr_n = [n[7:].strip() for n in names if n.startswith("stderr ") and n[7:].strip() not in m.exo_names]
        corr = [tuple(x.strip() for x in n[5:].split(",")) for n in names if n.startswith("corr ")]
        corr_x = [c for c in corr if c[0] in m.exo_names]
        corr_n = [c for c in corr if c[0] not in m.exo_names]
        for n in names:
            if not n.startswith(("stderr ", "corr ", "skew ")):
                write(n, f"Trace plot for parameter ${par[m.param_names.index(n)]}$")
        for v in stderr_x:
            write(f"SE_{v}", f"Trace plot for the standard deviation of structural shock ${exo[m.exo_names.index(v)]}$")
        for v in stderr_n:
            write(f"SE_EOBS_{v}", f"Trace plot for the standard deviation of measurement error ${endo[m.endo_names.index(v)]}$")
        for a, b in corr_n:
            write(f"CC_EOBS_{a}_{b}", "Trace plot for the correlation between measurement errors "
                  f"${endo[m.endo_names.index(a)]}$ and ${endo[m.endo_names.index(b)]}$")
        for a, b in corr_x:
            write(f"CC_{a}_{b}", "Trace plot for the correlation between structural shocks "
                  f"${exo[m.exo_names.index(a)]}$ and ${exo[m.exo_names.index(b)]}$")
        for v in (n[5:] for n in names if n.startswith("skew ")):
            write(f"SKEW_{v}", f"Trace plot for the skewness coefficient of structural shock ${exo[m.exo_names.index(v)]}$")
        return []

    def _tex_names_of_estimated(self, est):
        """``get_the_name(i, 1, ...)``: the TeX names of the estimated parameters, in the order of ``est.names``."""
        exo, endo, par = (self._tex_cells(k) for k in ("exo_names_tex", "endo_names_tex", "param_names_tex"))
        m = self.model
        out = []
        for name in est.names:
            if name.startswith("stderr "):
                v = name[7:].strip()
                out.append(f"$ \\sigma_{{{exo[m.exo_names.index(v)]}}} $" if v in m.exo_names
                           else f"$ \\sigma^{{ME}}_{{{endo[m.endo_names.index(v)]}}} $")
            elif name.startswith("corr "):
                a, b = [x.strip() for x in name[5:].split(",")]
                if a in m.exo_names:
                    out.append(f"$ \\rho_{{{exo[m.exo_names.index(a)]},{exo[m.exo_names.index(b)]}}} $")
                else:
                    out.append(f"$ \\rho^{{ME}}_{{{endo[m.endo_names.index(a)]},{endo[m.endo_names.index(b)]}}} $")
            elif name.startswith("skew "):
                out.append(f"$ skew({{{exo[m.exo_names.index(name[5:])]}}}) $")
            else:
                out.append(f"$ {par[m.param_names.index(name)]} $")
        return out

    def st_write_latex_prior_table(self, st):
        """``write_latex_prior_table``: ``<name>/latex/<name>_priors_table.tex``, the prior mean, mode, standard deviation,
        bounds and 90 % interval of every estimated parameter."""
        from .samplers import prior_mode
        m = self.model
        if not m.estimated_entries():
            print("\nwrite_latex_prior_table:: No prior distributions detected. Skipping table creation.")
            return
        est = self._prior_estimation("write_latex_prior_table")
        pr = est.prior
        if not pr.is_bayesian:
            print("\nwrite_latex_prior_table:: No prior distributions detected. Skipping table creation.")
            return
        has_me = any(n.startswith("stderr ") and n[7:].strip() not in m.exo_names for n in est.names) or \
            any(n.startswith("corr ") and n[5:].split(",")[0].strip() not in m.exo_names for n in est.names)
        if has_me and not list(m.varobs):
            print("\nwrite_latex_prior_table:: varobs should be declared before. Skipping table creation.")
            return
        trunc = float(self.opt("prior_trunc", 1e-10))
        interval = float(self.opt("prior_interval", 0.9))
        lb, ub = pr.bounds(trunc)
        plb, pub = pr.bounds((1 - interval) / 2)
        names = ["Beta", "Gamma", "Gaussian", "Inv. Gamma", "Uniform", "Inv. Gamma -- 2", "", "Weibull"]
        mode = np.asarray(prior_mode(pr), float)
        tex = self._tex_names_of_estimated(est)
        f = self.tex_open(f"{self.name}/latex/{self.name}_priors_table.tex")
        f.fprintf(r'%% TeX-table generated by Dynare write_latex_prior_table.m.\n')
        f.fprintf(r'%% Prior Information\n')
        f.fprintf('%% ' + datestr_now())
        f.fprintf(r' \n')
        f.fprintf(r' \n')
        f.fprintf(r'\\begin{center}\n')
        f.fprintf(r'\\begin{longtable}{lcccccccc} \n')
        f.fprintf(r'\\caption{Prior information (parameters)}\\\\\n ')
        f.fprintf(r'\\label{Table:Prior}\\\\\n')

        def head(first):
            f.fprintf(r'\\toprule%%\n')
            star = "" if trunc == 0 else "*"
            f.fprintf(r'  &  &  &  &  & \\multicolumn{2}{c}{Bounds' + star + r'} & \\multicolumn{2}{c}{90\\%% HPDI} \\\\ \n')
            f.fprintf(r'  \\cmidrule(r{.75em}){6-7} \\cmidrule(r{.75em}){8-9}\n')
            f.fprintf(r'  & Distribution & Mean & Mode & Std.dev. & Lower & Upper & Lower & Upper  \\\\ \n')
        head(True)
        f.fprintf(r'\\midrule\n')
        f.fprintf(r'\\endfirsthead\n')
        f.fprintf(r'\\caption{(continued)}\\\\\n ')
        head(False)
        f.fprintf(r'\\midrule\n')
        f.fprintf(r'\\endhead\n')
        if trunc != 0:
            f.fprintf(r'\\midrule\n')
            f.write(_sprintf(_sprintf(r'\\\\caption*{*Displayed bounds are after applying a prior truncation of options_.trunc=%4.3f}\\\\\\\\\n', [trunc]), []))
        f.fprintf(r'\\midrule\n')
        f.fprintf(r'\\multicolumn{9}{r}{(Continued on next page)} \\\\ \n')
        f.fprintf(r'\\bottomrule\n')
        f.fprintf(r'\\endfoot\n')
        if trunc != 0:
            f.fprintf(r'\\midrule\n')
            f.write(_sprintf(_sprintf(r'\\\\caption*{\\\\emph{Note:} Displayed bounds are after applying a prior truncation of options\\\\_.prior\\\\_trunc=%3.2e}\\\\\\\\\n', [trunc]), []))
        f.fprintf(r'\\bottomrule\n')
        f.fprintf(r'\\endlastfoot\n')
        inf = np.inf
        for i in range(len(pr)):
            sh = int(pr.shape[i])
            p3, p4 = float(pr.p3[i]), float(pr.p4[i])
            if sh in (1, 5):
                lo, hi = p3, p4
                if not np.isinf(lb[i]):
                    lo = max(lo, lb[i])
                if not np.isinf(ub[i]):
                    hi = min(hi, ub[i])
            elif sh in (2, 4, 6, 8):
                lo = p3
                if not np.isinf(lb[i]):
                    lo = max(lo, lb[i])
                hi = ub[i] if not np.isinf(ub[i]) else r'$\infty$'
            elif sh == 3:
                if np.isinf(p3) and np.isinf(lb[i]):
                    lo = r'$-\infty$'
                else:
                    lo = p3
                    if not np.isinf(lb[i]):
                        lo = max(lo, lb[i])
                if np.isinf(p4) and np.isinf(ub[i]):
                    hi = r'$\infty$'
                else:
                    hi = p4
                    if not np.isinf(ub[i]):
                        hi = min(hi, ub[i])
            else:
                raise RuntimeError("write_latex_prior_table:: Dynare bug!")
            fmt = '%s & %s & %6.4f &'
            fmt += ' %s &' if np.isnan(mode[i]) else ' %6.4f &'
            fmt += ' %6.4f &'                                  # the standard deviation is always numeric
            fmt += ' %s &' if isinstance(lo, str) else ' %6.4f &'
            fmt += ' %s &' if isinstance(hi, str) else ' %6.4f &'
            fmt += r' %6.4f & %6.4f \\\\ \n'
            f.fprintf(fmt, tex[i], names[sh - 1], float(pr.p1[i]), float(mode[i]), float(pr.p2[i]), lo, hi,
                      float(plb[i]), float(pub[i]))
        f.fprintf(r'\\end{longtable}\n ')
        f.fprintf(r'\\end{center}\n')
        f.fprintf(r'%% End of TeX file.\n')
        f.close()

    def st_write_latex_definitions(self, st):
        """``write_latex_definitions``: ``<name>/latex/<name>_latex_definitions.tex``."""
        M = self.M_
        det = bool(np.any(farr(M["exo_det_nbr"])))
        tables = [("Endogenous", "endo"), ("Exogenous", "exo")] + ([("Exogenous Deterministic", "exo_det")] if det else []) + \
                 [("Parameters", "param")]
        f = self.tex_open(f"{self.name}/latex/{self.name}_latex_definitions.tex")
        for title, root in tables:
            f.fprintf(r'\\begin{center}\n')
            f.fprintf(r'\\begin{longtable}{ccc}\n')
            f.fprintf(r'\\caption{' + title + r'}\\\\%%\n')
            f.fprintf(r'\\hline%%\n')
            f.fprintf(r'\\multicolumn{1}{c}{\\textbf{Variable}} &\n')
            f.fprintf(r'\\multicolumn{1}{c}{\\textbf{\\LaTeX}} &\n')
            f.fprintf(r'\\multicolumn{1}{c}{\\textbf{Description}}\\\\%%\n')
            f.fprintf(r'\\hline\\hline%%\n')
            f.fprintf(r'\\endfirsthead\n')
            f.fprintf(r'\\multicolumn{3}{c}{{\\tablename} \\thetable{} -- Continued}\\\\%%\n')
            f.fprintf(r'\\hline%%\n')
            f.fprintf(r'\\multicolumn{1}{c}{\\textbf{Variable}} &\n')
            f.fprintf(r'\\multicolumn{1}{c}{\\textbf{\\LaTeX}} &\n')
            f.fprintf(r'\\multicolumn{1}{c}{\\textbf{Description}}\\\\%%\n')
            f.fprintf(r'\\hline\\hline%%\n')
            f.fprintf(r'\\endhead\n')
            names, tex, long = (self._tex_cells(f"{root}_names{s}") for s in ("", "_tex", "_long"))
            for j in range(len(names)):
                f.fprintf(r'\\texttt{%s} & $%s$ & %s\\\\\n', names[j].replace("_", r"\_"), tex[j], long[j].replace("_", r"\_"))
            f.fprintf(r'\\hline%%\n')
            f.fprintf(r'\\end{longtable}\n')
            f.fprintf(r'\\end{center}\n')
        f.close()

    # ------------------------------------------------------------------ collect_latex_files.m
    def collect_latex_files(self):
        """``collect_latex_files``: ``<name>_TeX_binder.tex`` including the .tex files below the .mod folder (those that exist:
        Dynare lists the folders, sorted by name; ``dir`` of Octave)."""
        base = self.gfx.root
        name = self.name
        binder = f"{name}_TeX_binder.tex"
        f = self.tex_open(binder)
        for ln in (r'\documentclass[12pt]{article}', r'\usepackage[margin=2cm]{geometry}', r'\usepackage{psfrag}',
                   r'\usepackage{graphicx}', r'\usepackage{epstopdf}', r'\usepackage{longtable,booktabs}',
                   r'\usepackage{amsmath,amsfonts,amssymb}', r'\usepackage{breqn}', r'\usepackage{float,morefloats,caption}',
                   r'\begin{document}'):
            f.write(ln + " \n")

        def listing(sub, pattern, skip_standalone=False, prefix=None):
            d = Path(base) / name / sub if sub else Path(base) / name
            if not d.is_dir():
                return
            files = sorted(p.name for p in d.iterdir() if p.is_file() and p.suffix == ".tex" and
                           (prefix is None or p.name.startswith(prefix)))
            for fn in files:
                stem = fn[:-4]
                if skip_standalone and stem in PREPROCESSOR_FILES:
                    continue
                if fn == binder:
                    continue
                f.write("\\include{" + name + "/" + (sub + "/" if sub else "") + stem + "} \n")
        listing("latex", None, skip_standalone=True)
        listing("Output", None, prefix=name)
        listing("graphs", None, prefix=name)
        listing("identification", None, prefix=name)
        listing("identification/Output", None, prefix=name)
        listing("gsa", None, prefix=name)
        listing("gsa/Output", None, prefix=name)
        gsa = Path(base) / name / "gsa"
        if gsa.is_dir():
            for p1 in sorted(q for q in gsa.iterdir() if q.is_dir() and q.name.startswith("redform")):
                for p2 in sorted(q for q in p1.iterdir() if q.is_dir()):
                    listing(f"gsa/{p1.name}/{p2.name}", None, prefix=name)
                    listing(f"gsa/{p1.name}/{p2.name}/Output", None, prefix=name)
        f.write("\\end{document} \n")
        f.close()

    # ------------------------------------------------------------------ the preprocessor's files
    def install_preprocessor_latex(self):
        """Put the ``<name>/latex/*.tex`` files the preprocessor wrote for ``write_latex_*_model`` (kept by
        ``run_preprocessor``) below the .mod folder, with the ledger's rule."""
        src = Path(self.model.json_dir) / "pydyn_latex"
        if not src.is_dir():
            return
        for p in sorted(src.glob("*.tex")):
            self.gfx.write_text(f"{self.name}/latex/{p.name}", p.read_text())

    # ------------------------------------------------------------------ eps-loaders of the estimation figures
    def _tex_loader(self, file, routine, figures, end=None, centering=r'\\centering \n', blank=r' \n'):
        """``<name>/latex/<name>_<file>.tex``: one ``\\includegraphics`` for each ``(relative width, graph, caption, label)``."""
        if not (self.fig_on() and self._tex_on() and self._tex_graph_eps()):
            return
        tw = float(self.opt("figures.textwidth", 0.8))
        f = self.tex_open(f"{self.name}/latex/{self.name}_{file}.tex")
        f.fprintf(r'%% TeX eps-loader file generated by ' + routine + r'.m (Dynare).\n')
        f.fprintf('%% ' + datestr_now() + r'\n')
        f.fprintf(r' \n')
        for width, graph, caption, label in figures:
            f.fprintf(r'\\begin{figure}[H]\n')
            f.fprintf(centering)
            if width is None:
                f.fprintf(r'\\includegraphics[width=0.8\\textwidth]{%s_%s}\n', f"{self.name}/graphs/{self.name}", graph)
            else:
                f.fprintf(r'\\includegraphics[width=%2.2f\\textwidth]{%s_%s}\n', tw * min(width, 1), f"{self.name}/graphs/{self.name}", graph)
            f.fprintf(caption)
            f.fprintf(r'\\label{Fig:%s}\n', label)
            f.fprintf(r'\\end{figure}\n')
            f.fprintf(blank)
        if end:
            f.fprintf(end)
        f.close()

    def tex_check_plots(self, n, minimum=False):
        """``<name>_CheckPlots.tex`` (mode_check.m)."""
        from .figures import pltorg
        nbplt, _, nc, _, _, nstar = pltorg(n)
        self._tex_loader("CheckPlots", "mode_check", [
            (min(nstar, n - (p - 1) * nstar) / nc, f"CheckPlots{p}", r'\\caption{Check plots.}', f"CheckPlots:{p}") for p in range(1, nbplt + 1)])

    def tex_priors_posteriors(self, n):
        """``<name>_PriorsAndPosteriors.tex`` (PlotPosteriorDistributions.m)."""
        last = (n + 8) // 9
        self._tex_loader("PriorsAndPosteriors", "PlotPosteriorDistributions", [
            (min(9, n - 9 * (p - 1)) / 3, f"PriorsAndPosteriors{p}", r'\\caption{Priors and posteriors.}', f"PriorsAndPosteriors:{p}")
            for p in range(1, last + 1)], end=r'%% End of TeX file.\n', centering=r'\\centering\n')

    def tex_brooks_gelman(self, n, per_page, multivariate):
        """``<name>_UnivariateDiagnostics.tex`` and ``<name>_MultivariateDiagnostics.tex`` (mcmc_diagnostics.m)."""
        head = r'\\caption{Univariate convergence diagnostics for the Metropolis-Hastings.\n'
        text = (r'The first, second and third %s are respectively the criteria based on\n'
                r'the eighty percent interval, the second and third moments.}')
        pages, rest = divmod(n, per_page)
        figs = [(1.0, f"udiag{i}", head + text % "columns", f"UnivariateDiagnostics:{i}") for i in range(1, pages + 1)]
        if rest:                                       # (three or more parameters on the last page: Dynare writes no caption)
            caption = {1: head + text % "rows", 2: head + text % "columns"}.get(rest, "")
            figs.append((1.0, f"udiag{pages + 1}", caption, f"UnivariateDiagnostics:{pages + 1}"))
        end = r'%% End Of TeX file.'
        self._tex_loader("UnivariateDiagnostics", "mcmc_diagnostics", figs, end=end if rest else None, blank=r'\n')
        if multivariate:
            self._tex_loader("MultivariateDiagnostics", "mcmc_diagnostics", [
                (None, "mdiag", r'\\caption{Multivariate convergence diagnostics for the Metropolis-Hastings.\n' + (text % "rows")[:-1]
                 + r' The different \nparameters are aggregated using the posterior kernel.}', "MultivariateDiagnostics")], end=end, blank=r'\n')

    # ------------------------------------------------------------------ tables of the Markov chains
    def tex_inefficiency_factors(self, est, ifac):
        """``<name>_MCMC_inefficiency_factors.tex`` (mcmc_diagnostics.m); ``ifac``: chains x parameters."""
        if not self._tex_on():
            return
        ifac = np.atleast_2d(np.asarray(ifac, float))
        from .results_post import _dynare_parameter_name
        width = cellofchararraymaxlength([_dynare_parameter_name(est, n) for n in est.names]) + 2
        self.dyn_latex_table("MCMC Inefficiency factors per block", "MCMC_inefficiency_factors",
                             ["Parameter"] + [f"Block~{j}" for j in range(1, len(ifac) + 1)], self._tex_names_of_estimated(est), ifac.T, width, 12, 3,
                             caller="mcmc_diagnostics")

    def tex_geweke(self, est, table, ndraws, interval, tapers, drop, chain):
        """``<name>_geweke_block_<chain>.tex``: ``table`` has the mean, the standard deviation and the p-values by parameter."""
        if not self._tex_on():
            return
        a = max(1, math.ceil(drop * ndraws))
        half = lambda x: math.floor(x + 0.5)                                                             # round.m; noqa: E731
        b, c = a + half(interval[0] * ndraws * (1 - drop)), a + half(interval[1] * ndraws * (1 - drop))
        nt = len(tapers)
        headers = ["Parameter", "Mean", "Std", r"No\ Taper"] + [_sprintf("%g", [float(t)]) + r"\%%\ Taper" for t in tapers]
        extra = [rf" & \multicolumn{{2}}{{c}}{{Posterior}} & \multicolumn{{{1 + nt}}}{{c}}{{p-values}} \\",
                 rf"\cmidrule(r{{.75em}}){{2-3}} \cmidrule(r{{.75em}}){{4-{4 + nt}}}"]
        labels = [t.replace("$", "") for t in self._tex_names_of_estimated(est)]
        title = (f"Geweke (1992) Convergence Tests, based on means of draws {a} to {b} vs {c} to {ndraws} for chain {chain}. "
                 r"p-values are for $\\chi^2$-test for equality of means.")
        self.dyn_latex_table(title, f"geweke_block_{chain}", headers, labels, table, cellofchararraymaxlength(labels) + 2, 12, 4, extra,
                             caller="mcmc_diagnostics")

    def tex_raftery_lewis(self, est, result, qrs, chain):
        """``<name>_raftery_lewis_<chain>.tex``."""
        if not self._tex_on():
            return
        t = np.column_stack([np.ravel(result[k]) for k in ("M_burn", "N_prec", "N_total", "k_thin")]).astype(float)
        t = np.vstack([t, np.nanmax(t, axis=0)])
        labels = [x.replace("$", "") for x in self._tex_names_of_estimated(est)] + ["Maximum"]
        title = (f"Raftery/Lewis (1992) Convergence Diagnostics, based on quantile q={qrs[0]:4.3f} with precision r={qrs[1]:4.3f} with probability "
                 f"s={qrs[2]:4.3f} for chain {chain}.")
        self.dyn_latex_table(title, f"raftery_lewis_{chain}", ["Variables", "M (burn-in)", "N (req. draws)", "N+M (total draws)", "k (thinning)"],
                             labels, t, cellofchararraymaxlength(labels) + 2, 10, 0, caller="mcmc_diagnostics")

    def tex_posterior_mean(self, est):
        """``<name>_Posterior_Mean_<k>.tex`` (GetPosteriorParametersStatistics.m), from the posterior fields of ``oo_``."""
        if not self._tex_on():
            return
        exo, endo, par = (self._tex_names(k) for k in ("exo", "endo", "param"))
        tex = lambda names, v: names[1][names[0].index(v)]                                               # noqa: E731
        g, rows, ip = est._groups, {}, 0
        for key, num in (("vx", 2), ("vn", 3), ("cx", 4), ("cn", 5), ("sx", 6), ("p", 1)):
            for _, _, name in g[key]:
                if key == "p":
                    t = tex(par, name)
                elif key == "sx":
                    t = tex(exo, name[len("skew "):])
                elif key in ("vx", "vn"):
                    t = tex(exo if key == "vx" else endo, name[len("stderr "):])
                else:
                    t = "(" + ",".join(tex(exo if key == "cx" else endo, x.strip()) for x in name[len("corr "):].split(",")) + ")"
                rows.setdefault(num, []).append((t, name, ip))
                ip += 1
        for name in est.names[ip:]:                    # estimated initial states
            rows.setdefault(7, []).append((tex(endo, name[len("init "):]), name, ip))
            ip += 1
        titles = {1: "parameters", 2: "standard deviation of structural shocks", 3: "standard deviation of measurement errors",
                  4: "correlation of structural shocks", 5: "correlation of measurement errors",
                  6: "skewness of structural shocks", 7: "initial state variables"}
        get = lambda field, name: float(np.ravel(farr(self._get_param(self.oo_[field], name)))[0])        # noqa: E731
        pr = est.prior
        head = (r'  & \\multicolumn{3}{c}{Prior}  &  \\multicolumn{4}{c}{Posterior} \\\\\n',
                r'  \\cmidrule(r{.75em}){2-4} \\cmidrule(r{.75em}){5-8}\n',
                r'  & Dist. & Mean  & Stdev. & Mean & Stdev. & HPD inf & HPD sup\\\\\n')
        for num in sorted(rows):
            f = self.tex_open(f"{self.name}/latex/{self.name}_Posterior_Mean_{num}.tex")
            for ln in (r'%% TeX-table generated by Dynare.\n', r'%% RESULTS FROM METROPOLIS HASTINGS (' + titles[num] + r')\n',
                       '%% ' + datestr_now(), r' \n', r' \n', r'\\begin{center}\n', r'\\begin{longtable}{llcccccc} \n',
                       r'\\caption{Results from Metropolis-Hastings (' + titles[num] + r')}\n ',
                       r'\\label{Table:MHPosterior:' + str(num) + r'}\\\\\n', r'\\toprule \n', *head, r'\\midrule \\endfirsthead \n',
                       r'\\caption{(continued)}\\\\', r'\\toprule \n', *head, r'\\midrule \\endhead \n',
                       r'\\bottomrule \\multicolumn{8}{r}{(Continued on next page)} \\endfoot \n', r'\\bottomrule \\endlastfoot \n'):
                f.fprintf(ln)
            for t, name, i in rows[num]:
                f.fprintf(r'$%s$ & %s & %7.3f & %6.4f & %7.3f& %6.4f & %7.4f & %7.4f \\\\ \n', t, self._PNAMES[int(pr.shape[i])],
                          float(pr.p1[i]), float(pr.p2[i]), get("posterior_mean", name), math.sqrt(get("posterior_variance", name)),
                          get("posterior_hpdinf", name), get("posterior_hpdsup", name))
            f.fprintf(r'\\end{longtable}\n ')
            f.fprintf(r'\\end{center}\n')
            f.fprintf(r'%% End of TeX file.\n')
            f.close()

    # ------------------------------------------------------------------ display_estimation_results_table.m
    _PNAMES = ["", "beta", "gamm", "norm", "invg", "unif", "invg2", "", "weibl"]

    def tex_estimation_results(self, est, mode):
        """The TeX tables of ``display_estimation_results_table.m`` after ``estimation`` (:meth:`tex_estimation_table`)."""
        if not self._tex_on() or self.opt_flag("mh_posterior_mode_estimation"):
            return
        if self.opt("posterior_sampler_options.posterior_sampling_method", None) in ("hssmc", "dsmh"):
            return
        inv = mode.inv_hessian
        if inv is not None:
            with np.errstate(all="ignore"):
                stdh = np.sqrt(np.diag(np.asarray(inv)).astype(complex)).real
        else:
            stdh = np.full(len(est.names), np.nan)
        self.tex_estimation_table(est, mode.x, stdh, "Maximum Likelihood")

    def tex_estimation_table(self, est, x, stdh, table_title):
        """The TeX tables of ``display_estimation_results_table.m`` (``<name>_Posterior_Mode_<k>.tex``, or without priors
        ``<name>_<title>_Mode_<k>.tex``): parameters, standard deviations and correlations of the shocks and of the
        measurement errors, skewness of the shocks."""
        if not self._tex_on():
            return
        x = np.asarray(x, float)
        shape = np.asarray(est.prior.shape, int)
        bayes = bool(np.any(shape > 0))
        if not bayes and not np.all(shape == 0):
            return
        endo, endo_tex = self._tex_names("endo")
        exo, exo_tex = self._tex_names("exo")
        par, par_tex = self._tex_names("param")
        g = est._groups

        rows = {1: [], 2: [], 3: [], 4: [], 5: [], 6: []}
        ip = 0
        for _, _, name in g["vx"]:
            rows[2].append((exo_tex[exo.index(name[len("stderr "):])], ip))
            ip += 1
        for _, _, name in g["vn"]:
            rows[3].append((endo_tex[endo.index(name[len("stderr "):])], ip))
            ip += 1
        for _, _, name in g["cx"]:
            a, b = [t.strip() for t in name[len("corr "):].split(",")]
            rows[4].append((exo_tex[exo.index(a)] + "," + exo_tex[exo.index(b)], ip))
            ip += 1
        for _, _, name in g["cn"]:
            a, b = [t.strip() for t in name[len("corr "):].split(",")]
            rows[5].append((endo_tex[endo.index(a)] + "," + endo_tex[endo.index(b)], ip))
            ip += 1
        for _, _, name in g["sx"]:
            rows[6].append((exo_tex[exo.index(name[len("skew "):])], ip))
            ip += 1
        for _, _, name in g["p"]:
            rows[1].append((par_tex[par.index(name)], ip))
            ip += 1
        titles = {1: "parameters", 2: "standard deviation of structural shocks", 3: "standard deviation of measurement errors",
                  4: "correlation of structural shocks", 5: "correlation of measurement errors",
                  6: ("skeweness" if bayes else "skewness") + " of structural shocks"}         # (Dynare's spelling)
        p1, p2 = np.asarray(est.prior.p1, float), np.asarray(est.prior.p2, float)
        tstath = np.abs(x) / stdh
        for fnum in (1, 2, 3, 4, 5, 6):
            if not rows[fnum]:
                continue
            f = self.tex_open(f"{self.name}/latex/{self.name}_" + (f"Posterior_Mode_{fnum}.tex" if bayes else
                                                                    f"{table_title.replace(' ', '_')}_Mode_{fnum}.tex"))
            title = titles[fnum]
            if bayes:
                f.fprintf(r'%% TeX-table generated by dynare_estimation (Dynare).\n')
                f.fprintf(r'%% RESULTS FROM POSTERIOR MAXIMIZATION (' + title + r')\n')
                f.fprintf("%% " + datestr_now())
                f.fprintf(r' \n')
                f.fprintf(r' \n')
                f.fprintf(r'\\begin{center}\n')
                f.fprintf(r'\\begin{longtable}{llcccc} \n')
                f.fprintf(r'\\caption{Results from posterior maximization (' + title + r')}\\\\\n ')
                f.fprintf(r'\\label{Table:Posterior:' + str(fnum) + r'}\\\\\n')
                f.fprintf(r'\\toprule \n')
                f.fprintf(r'  & \\multicolumn{3}{c}{Prior}  &  \\multicolumn{2}{c}{Posterior} \\\\\n')
                f.fprintf(r'  \\cmidrule(r{.75em}){2-4} \\cmidrule(r{.75em}){5-6}\n')
                f.fprintf(r'  & Dist. & Mean  & Stdev & Mode & Stdev \\\\ \n')
                f.fprintf(r'\\midrule \\endfirsthead \n')
                f.fprintf(r'\\caption{(continued)}\\\\\n ')
                f.fprintf(r'\\bottomrule \n')
                f.fprintf(r'  & \\multicolumn{3}{c}{Prior}  &  \\multicolumn{2}{c}{Posterior} \\\\\n')
                f.fprintf(r'  \\cmidrule(r{.75em}){2-4} \\cmidrule(r{.75em}){5-6}\n')
                f.fprintf(r'  & Dist. & Mean  & Stdev & Mode & Stdev \\\\ \n')
                f.fprintf(r'\\midrule \\endhead \n')
                f.fprintf(r'\\bottomrule \\multicolumn{6}{r}{(Continued on next page)}\\endfoot \n')
                f.fprintf(r'\\bottomrule\\endlastfoot \n')
                fmt = r'$%s$ & %s & %7.3f & %6.4f & %8.4f & %7.4f \\\\ \n' if fnum in (1, 4, 5) else \
                    r'$%s$ & %4s & %7.3f & %6.4f & %8.4f & %7.4f \\\\ \n'
                for tex_name, k in rows[fnum]:
                    f.fprintf(fmt, tex_name, self._PNAMES[shape[k]], p1[k], p2[k], x[k], stdh[k])
            else:
                ltitle = table_title.replace(" ", "_")
                f.fprintf(r'%% TeX-table generated by dynare_estimation (Dynare).\n')
                f.fprintf(r'%% RESULTS FROM ' + table_title + r' MAXIMIZATION (' + title + r')\n')
                f.fprintf("%% " + datestr_now())
                f.fprintf(r' \n')
                f.fprintf(r' \n')
                f.fprintf(r'\\begin{center}\n')
                f.fprintf(r'\\begin{longtable}{llcc} \n')
                f.fprintf(r'\\caption{Results from ' + table_title + r' maximization (' + title + r')}\\\\\n ')
                f.fprintf(r'\\label{Table:' + ltitle + ":" + str(fnum) + r'}\\\\\n')
                f.fprintf(r'\\toprule \n')
                f.fprintf(r'  & Mode & s.d. & t-stat\\\\ \n')
                f.fprintf(r'\\midrule \\endfirsthead \n')
                f.fprintf(r'\\caption{(continued)}\\\\\n ')
                f.fprintf(r'\\toprule \n')
                f.fprintf(r'  & Mode & s.d. & t-stat\\\\ \n')
                f.fprintf(r'\\midrule \\endhead \n')
                f.fprintf(r'\\bottomrule  \\multicolumn{4}{r}{(Continued on next page)} \\endfoot \n')
                f.fprintf(r'\\bottomrule \\endlastfoot \n')
                fmt = {1: r'$%s$ & %8.4f & %7.4f & %7.4f\\\\ \n', 2: r'$%s$ & %8.4f & %7.4f & %7.4f\\\\ \n',
                       3: r'$%s$ & %8.4f & %7.4f & %7.4f \\\\ \n', 4: r'$%s$  & %8.4f & %7.4f & %7.4f \\\\ \n',
                       5: r'$%s$  & %8.4f & %7.4f & %7.4f \\\\ \n'}[fnum]
                for tex_name, k in rows[fnum]:
                    f.fprintf(fmt, tex_name, x[k], stdh[k], tstath[k])
            f.fprintf(r'\\end{longtable}\n ')
            f.fprintf(r'\\end{center}\n')
            f.fprintf(r'%% End of TeX file.\n')
            f.close()

    # ------------------------------------------------------------------ +identification/bruteforce.m
    def tex_bruteforce(self, ident, pars, cosnJ):
        """The collinearity tables ``<name>/identification/<name>_collin_patterns_<title>_<k>.tex`` of
        ``identification.bruteforce`` (one per group size ``k``)."""
        name_tex = ident.tex_names()
        tittxt = ident.tittxt
        tittxt1 = tittxt.replace(" ", "_").replace(".", "")
        tot, max_dim = np.asarray(cosnJ).shape
        for ll in range(1, max_dim + 1):
            f = self.tex_open(f"{self.name}/identification/{self.name}_collin_patterns_{tittxt1}_{ll}.tex")
            f.fprintf(r'%% TeX-table generated by ident_bruteforce (Dynare).\n')
            f.fprintf("%% Collinearity patterns with " + str(ll) + " parameter(s): " + tittxt + r'\n')
            f.fprintf("%% " + datestr_now())
            f.fprintf(r' \n')
            f.fprintf(r' \n')
            f.fprintf(r'{\\tiny \n')
            f.fprintf(r'\\begin{longtable}{llc} \n')
            f.fprintf(r'\\caption{Collinearity patterns with ' + str(ll) + " parameter(s): " + tittxt + r'}\n ')
            f.fprintf(r'\\label{Table:CollinearityPatterns:' + tittxt1 + ":" + str(ll) + r'}\\\\\n')
            f.fprintf(r'\\toprule \n')
            f.fprintf(r'  Parameter & Explanatory & cosn \\\\ \n')
            f.fprintf(r'            & parameter(s)   &  \\\\ \n')
            f.fprintf(r'\\midrule \\endfirsthead \n')
            f.fprintf(r'\\caption{(continued)}\\\\\n ')
            f.fprintf(r'\\bottomrule \n')
            f.fprintf(r'  Parameter & Explanatory & cosn \\\\ \n')
            f.fprintf(r'            & parameter(s)   &  \\\\ \n')
            f.fprintf(r'\\midrule \\endhead \n')
            f.fprintf(r'\\bottomrule \\multicolumn{3}{r}{(Continued on next page)}\\endfoot \n')
            f.fprintf(r'\\bottomrule\\endlastfoot \n')
            for i in range(tot):
                plist = ""
                p = np.ravel(pars[i, ll - 1])
                for ii in range(ll):
                    if not np.isnan(p[ii]):
                        plist += " " + name_tex[int(p[ii]) - 1] + r'\;\;  '
                    else:
                        plist += " ---- "
                f.fprintf(r'%s & [%s] & %7.3f \\\\ \n', name_tex[i], plist, cosnJ[i, ll - 1])
            f.fprintf(r'\\bottomrule \n')
            f.fprintf(r'\\end{longtable}\n')
            f.fprintf(r'} \n')
            f.fprintf(r'%% End of TeX file.\n')
            f.close()

    # ------------------------------------------------------------------ statements
    def st_collect_latex_files(self, st):
        self.collect_latex_files()

    def _tex_written_by_pydyn(self, rel):
        p = Path(self.gfx.root) / rel
        led = self.gfx.ledger
        return p.is_file() and not p.is_symlink() and led._load().get(led.key(p)) == led._sha(p)


# ---------------------------------------------------------------------- system('pdflatex ...')
#: the options of a pdflatex call that pydyn accepts (Dynare's tests and manual use ``-halt-on-error`` and ``-interaction=...``)
_PDFLATEX_OPTIONS = ("-halt-on-error", "-file-line-error", "-interaction=nonstopmode", "-interaction=batchmode",
                     "-interaction=scrollmode", "-interaction=errorstopmode")
_PDFLATEX_SUFFIXES = (".pdf", ".log", ".aux", ".out", ".toc", ".lof", ".lot")
PDFLATEX = "/usr/bin/pdflatex"


def parse_pdflatex(cmd):
    """``(options, file name)`` of ``pdflatex [options] file.tex`` with Dynare's usual options, else None."""
    import re
    parts = cmd.split()
    if len(parts) < 2 or parts[0] != "pdflatex" or not cmd.isprintable():
        return None
    opts, name = parts[1:-1], parts[-1]
    if any(o not in _PDFLATEX_OPTIONS for o in opts):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*\.tex", name):
        return None
    return opts, name


def system_call(core, args, nargout):
    """``[status, output] = system(command)``: refused except for exactly ``pdflatex [-halt-on-error]
    [-interaction=<mode>] [-file-line-error] <file>.tex`` on a .tex file that pydyn wrote in the .mod folder (checked against the
    SHA-256 record).  pydyn runs ``/usr/bin/pdflatex -no-shell-escape <options> -interaction=nonstopmode <file>`` with the .mod
    folder as the working directory; the files it writes (.pdf, .log, .aux ...) are recorded in the ledger and refused over files
    pydyn did not write.  Returns the exit status and the standard output."""
    import subprocess
    from .matlab import Unsupported
    if not args or not isinstance(args[0], str) or len(args) > 1:
        raise Unsupported("system: pydyn.dynare() runs no external programs except pdflatex on a .tex file it wrote", "function")
    cmd = args[0]
    parsed = parse_pdflatex(cmd)
    if parsed is None:
        raise Unsupported(f"system({cmd!r}): pydyn.dynare() runs no external programs except pdflatex [-halt-on-error] "
                          "[-interaction=<mode>] [-file-line-error] <file>.tex on a .tex file it wrote in the .mod folder", "function")
    opts, name = parsed
    if not core._tex_written_by_pydyn(name):
        raise Unsupported(f"system({cmd!r}): {name} is not a file that pydyn.dynare() wrote in the .mod folder (SHA-256 record); "
                          "pdflatex is not run on it", "function")
    base = Path(core.gfx.root)
    stem = name[:-4]
    # the files pdflatex writes: refuse to overwrite one that pydyn did not write
    outs = [base / (stem + s) for s in _PDFLATEX_SUFFIXES]
    for ln in (base / name).read_text(errors="replace").splitlines():
        if ln.startswith("\\include{") and ln.rstrip().endswith("}"):
            inc = ln[len("\\include{"):ln.rindex("}")]
            if ".." in inc or inc.startswith("/"):
                raise Unsupported(f"system: {name} includes {inc!r}, outside the .mod folder", "function")
            outs.append(base / (inc + ".aux"))
    for o in outs:
        if o.exists() and not core._tex_written_by_pydyn(str(o.relative_to(base))):
            msg = f"{o.relative_to(base)} exists and was not written by pydyn.dynare(); pdflatex is not run"
            warnings.warn(msg, stacklevel=2)
            return _system_result(nargout, 1, msg + "\n")
    _write_eps_pdfs(core, base, name)
    before = {p: p.stat().st_mtime_ns for p in outs if p.exists()}
    try:
        res = subprocess.run([PDFLATEX, "-no-shell-escape", *opts, "-interaction=nonstopmode", name], cwd=str(base),
                             capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
        status, out = res.returncode, res.stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        status, out = 1, f"pdflatex: {exc}\n"
    for o in outs:
        if o.exists() and (o not in before or o.stat().st_mtime_ns != before[o]):
            core.gfx.ledger.record(o)
    return _system_result(nargout, status, out)


def _write_eps_pdfs(core, base, name):
    """pdflatex without shell escape cannot run epstopdf, so for each ``\\includegraphics`` of an eps figure that pydyn wrote
    (in the binder or the files it ``\\include``s or ``\\input``s, inside the .mod folder) the ``<name>-eps-converted-to.pdf``
    that the epstopdf package then finds is written by pydyn from the recorded figure."""
    import re
    seen, stems, todo = set(), [], [name]
    while todo:
        f = todo.pop()
        if f in seen or ".." in f or f.startswith("/"):
            continue
        seen.add(f)
        p = base / f
        if not p.is_file():
            continue
        txt = p.read_text(errors="replace")
        for m in re.finditer(r"^[^%\n]*?\\(?:include|input)\{([^}]+)\}", txt, re.M):
            todo.append(m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex")
        for m in re.finditer(r"^[^%\n]*?\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", txt, re.M):
            g = m.group(1)
            if ".." in g or g.startswith("/"):
                continue
            stems.append(g[:-4] if g.endswith(".eps") else g)
    core.gfx.write_eps_converted(stems)


def _system_result(nargout, status, out):
    return [float(status), out][:max(nargout, 1)]
