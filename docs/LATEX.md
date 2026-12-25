# LaTeX output

`pydyn.dynare()` writes the .tex files Dynare 7.2 writes, in the same places and with the same text (the date line and
rounding apart), and can run `pdflatex` on them.  Everything goes through the sandbox: files are written only inside the .mod
folder's `<name>/` directory (and `<name>_TeX_binder.tex` next to the .mod file, as Dynare does), a file that exists and that
pydyn did not write is never overwritten (SHA-256 record `<name>/pydyn_written_files.json`).

## What is written

| Dynare source | file | how it is made here |
|---|---|---|
| `write_latex_original_model`, `_dynamic_model`, `_static_model`, `_steady_state_model` | `<name>/latex/original.tex`, `dynamic.tex`, `static.tex`, `steady_state.tex` and `*_content.tex` | by the Dynare preprocessor itself, as in Dynare: `pydyn.preprocessor` runs it a second time (language=matlab, in a scratch folder under the .mod folder, on the macro-expanded source) and keeps the `.tex` files; they are copied to `<name>/latex/` when the statement is run |
| `write_latex_parameter_table`, `write_latex_definitions` | `<name>/latex/<name>_latex_parameters.tex`, `_latex_definitions.tex` | `pydyn.latex` (port of `write_latex_parameter_table.m`, `write_latex_definitions.m`) |
| `write_latex_prior_table;` (function call) | `<name>/latex/<name>_priors_table.tex` | `pydyn.latex` (port of `write_latex_prior_table.m`: mean, mode, standard deviation, bounds and 90% interval) |
| `collect_latex_files` | `<name>_TeX_binder.tex` | `pydyn.latex` (port of `collect_latex_files.m`): includes the .tex files that exist in `latex/`, `Output/`, `graphs/`, `identification/`, ... in Dynare's order |
| option `TeX` of `stoch_simul` | `<name>/latex/<name>_covar_ex_shocks.tex`, `_coskew_ex_shocks.tex`, `_th_moments.tex`, `_th_var_decomp_uncond.tex`, `_th_corr_matrix.tex`, `_th_autocorr_matrix.tex`, `_sim_*.tex` (pruned moments, simulated moments), with measurement errors `_ME` variants | `pydyn.latex.dyn_latex_table` (port of `dyn_latex_table.m`) |
| IRFs with `TeX` | `<name>/graphs/<name>_IRF.tex` (header and footer also under `nograph`; the `\begin{figure}` entries only when the figures are made) | `tex_irf_*` |
| `estimation` with `TeX` | `<name>/latex/<name>_Posterior_Mode_<k>.tex` / `_Maximum_Likelihood_Mode_<k>.tex` | `tex_estimation_results` |
| the posterior analysis with `TeX` (`estimation`, `method_of_moments`) | `<name>/latex/<name>_Posterior_Mean_<k>.tex`, `_MCMC_inefficiency_factors.tex`, `_geweke_block_<chain>.tex`, `_raftery_lewis_<chain>.tex`; loaders `_CheckPlots.tex`, `_PriorsAndPosteriors.tex`, `_UnivariateDiagnostics.tex`, `_MultivariateDiagnostics.tex` | `tex_posterior_mean`, `tex_inefficiency_factors`, `tex_geweke`, `tex_raftery_lewis`, `_tex_loader` |
| `method_of_moments` with `TeX` | `_comparison_moments_<method>.tex`, `_<title>_Mode_<k>.tex`, `_irf_matching_plot.tex` | `results_mom.py` |
| `identification` with `TeX` | `<name>/identification/<name>_collin_patterns_<title>_<k>.tex` | `tex_bruteforce` (`Identification.tex_sink`) |
| figures of `identification` with `TeX` | `<name>/identification/<name>_{ident_strength,sensitivity,ident_collinearity,ident_pattern}_<title>.tex`, `_MC_sensitivity.tex`, `_MC_ident_pattern_<k>.tex` | `pydyn.identification_plots` (port of `+identification/plot.m`), only with the figures |
| `estimation` with `TeX` and `moments_varendo` | `<name>/latex/<name>_dsge_{post,prior}_mean_var_decomp_*.tex` (unconditional and conditional, with and without measurement errors) | `pydyn.latex_posterior.display_moment_tables`, which also prints the tables |
| `estimation` with `TeX`: posterior figures | `<name>/Output/<name>_BayesianIRF.tex`, `<name>/graphs/<name>_<smoothed, filtered, forecast field>.tex`, trace plots | `pydyn.latex_posterior` (`tex_bayesian_irf`, `tex_pm3`) and `pydyn.figures` |
| `forecast` with `TeX` (figures) | `<name>/graphs/<name>_forcst.tex`, `_forcst_ME.tex` | `pydyn.figures.fig_forecast` (`+forecasts/graph.m`) |
| `occbin_graph` with `TeX` | `<name>/graphs/<name>_occbin.tex` | `fig_occbin` (`+occbin/graph.m`) |

The TeX names of the parameters in the tables follow `get_the_name.m` (`$ \sigma_{e} $`, `$ \rho_{a,b} $`, `$ \sigma^{ME}_{y} $`, ...).

Not written: the loaders of the OccBin figures that pydyn does not draw (impulse responses, regimes, smoothed shocks,
predictive densities; docs/GAPS.md).  The sensitivity toolbox writes its own tables and loaders
(docs/GSA.md).  A figure loader refers to
an eps/pdf figure; pydyn writes the loader only where it writes the figure.

## `system('pdflatex ...')`

`system` stays refused in a .mod file, with one exception: a command that is exactly

    pdflatex [-halt-on-error] [-interaction=<mode>] [-file-line-error] <file>.tex

(the options Dynare's own tests use) on a `.tex` file that pydyn wrote in the .mod folder (checked against the SHA-256 record).
pydyn then runs `/usr/bin/pdflatex -no-shell-escape <options> -interaction=nonstopmode <file>.tex` with the .mod folder as working
directory, so `\write18` and the other shell escapes are off whatever the document says.  The `.pdf`, `.log`, `.aux` files it
writes are recorded in the ledger; if one of them exists and pydyn did not write it, pdflatex is not run (a warning is given and
`status` is 1).  `[status, out] = system(...)` returns the exit status and the standard output.  Any other command, any other
option, a `.tex` pydyn did not write and a path outside the .mod folder raise a refusal naming the command.  Dynare's binder
`\include`s files such as `<name>/graphs/<name>_IRF.tex` that `\includegraphics` eps figures.  With shell escape off, TeX Live's
epstopdf package (`epstopdf-base.sty`) cannot convert them, and it looks for `<name>-eps-converted-to.pdf` next to `<name>.eps`.
So, just before pdflatex is run, pydyn writes that PDF (matplotlib, from the same recorded figure) for every eps figure that the
binder (and the files it `\include`s or `\input`s inside the .mod folder) includes and that pydyn wrote and nobody changed since;
the PDFs are recorded in the SHA-256 ledger and never written over a file pydyn did not write (a warning is given).  A figure pydyn
did not write stays missing: pdflatex reports it and, with `-halt-on-error`, a non-zero status, as Dynare does.  Figures need
`nograph=False`.

## Acceptance

`tools/accept_tex.py` compares the .tex files of a run with the ones Dynare wrote (`tools/accept_octave.py` with
`PYDYN_ACCEPT_TEX_DIR` keeps every new or changed .tex file of the Octave run; `tools/accept_pydyn.py` keeps pydyn's).  The date line
is ignored; numbers are equal if they are equal as printed, within 1e-8 relative, or one unit of the last printed digit; in
files that depend on an optimiser end point (`mode`) or a chain (`mcmc`) 1e-3.  A file Dynare wrote that pydyn did not is a
`not-produced` row (verdict at most `partial`); a file pydyn wrote that Dynare did not is `wrong`.  The references are in
`/home/claude/accept_ref_tex` (json, mat, log and `_tex/<test>/...`); they supplement `/home/claude/accept_ref`, which is unchanged.
