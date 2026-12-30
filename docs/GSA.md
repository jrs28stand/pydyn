# Global sensitivity analysis (`sensitivity`, `irf_calibration`, `moment_calibration`)

A port of Dynare 7.2's toolbox `matlab/+gsa` and of `endogenous_prior_restrictions.m`, function by function.

| Part | What runs | pydyn |
|---|---|---|
| Samples | Sobol points (scrambled with `ilptau=2` or more than 30 parameters), Latin hypercube (`ilptau=0`), Morris trajectories; uniform on the prior range or drawn from the priors; around a mode (`pprior=0`, `mode_file`), in a neighbourhood (`neighborhood_width`), or an MCMC sample (`ppost=1`) | `pydyn/gsa.py`, `gsa_stability.py` |
| Stability mapping | `stab`, `load_stab`, `pvalue_ks`, `pvalue_corr`, `alpha2_stab` | `gsa_stability.py` |
| Reduced-form mapping | `redform` with `threshold_redform`, `ksstat_redform`, `alpha2_redform`; Morris screening with `morris=1` | `gsa_mapping.py` |
| Identification | `identification=1` with `morris=1` (screening) or `morris=2` (local identification at the draws, order 1) | `gsa_mapping.py`, `identification.py` |
| Fit of the observed series | `rmse`, `lik_only`, `load_rmse`, `var_rmse`, `pfilt_rmse`, `istart_rmse`, `alpha_rmse`, `alpha2_rmse`, and all data and filter options | `gsa_rmse.py` |
| Calibration blocks | `irf_calibration`, `moment_calibration`: in the sensitivity analysis, in the likelihood (info 49) and in the `prior` command | `endogenous_restrictions.py` |
| GLUE file | `options_gsa.glue = 1`, only from MATLAB lines | `gsa_rmse.py` |

## Use

The commands of a .mod file run as they stand:

```python
import pydyn
res = pydyn.dynare("model.mod")          # results: files and figures in model/gsa (model/gsa/screen with morris=1)
```

`gsa.run(M_, oo_, options_, bayestopt_, estim_params_, options_gsa)` and `gsa.smirnov_test(x, y, alpha, tail)` work in MATLAB lines.
As in Dynare the toolbox changes nothing in `oo_`, `M_` and `options_`; its results are the `.mat` files, the printed tables, the TeX files
(`options_.TeX`) and the figures, all with Dynare's names.  The numbers behind the statistics can be used directly:

```python
from pydyn.gsa import smirnov_test, morris_measures
h, p, d = smirnov_test(good, bad, 0.1)
```

The plain API (`pydyn.Model`) reads the calibration blocks, so `Estimation` applies them; it warns that `sensitivity` is not run there.

## Accuracy and speed

In Octave mode every file under `gsa/` and every figure equals Dynare's under Octave 8.4 bit for bit on Dynare's test files (`gsa/ls2003`,
`ls2003a`, `ls2003ide`, `ls2003scr`, `cod_ML_morris`, `morris/nk_est`) and on the cases of `tests/test_gsa.py`.  Known exceptions, all rounding
(1e-11 or less): the smoothed series with `diffuse_filter`, `heteroskedastic_filter` or `smoother_redux`, whose smoothers do not run with
Octave's operators.  The files of `identification/` agree to about 1e-14 relative.

The default mode uses exact quantile functions for the prior draws.  Octave's stop at a tolerance of about 1e-8, so draws differ by that much.

Seconds of the whole file, Octave 8.4 and pydyn (Octave mode), same machine: ls2003 880 and 26; ls2003a 918 and 25; ls2003ide 282 and 42;
nk_est 203 and 16; cod_ML_morris 42 and 2.3; ls2003scr 15 and 0.6.

## Differences from Dynare

- Where Dynare gives `save` a name without extension (`<fname>_<type>_restrictions`, `..._threshold`), Octave writes no extension and MATLAB adds
  `.mat`.  pydyn does as Octave.  Legends and the text boxes under scatter plots are also those of Octave.
- `nograph` (of the command or of the run) is obeyed everywhere: nothing is drawn, no file or `.tex` loader is written.  Dynare draws the
  screening and identification figures of the toolbox, and those of `threshold_redform`, in spite of it.
- The impulse responses at the draws that Dynare writes to `gsa/<type>/<fname>_IRF_DSGEs*.mat` and `_irf_dsge*.mat` when an estimation has left
  `bayesian_irf` on are not computed (a warning says so): no command reads these files.
- The smoother's draws in `metropolis/` are written by an estimation only if the .mod file has a `sensitivity` command.

## Refused, or without effect

| Option | What happens | Why |
|---|---|---|
| `redform=1` without `threshold_redform` | stops | the mapping needs the SS-ANOVA-R toolbox, which Dynare does not ship; Dynare stops too |
| `skewed_kalman.*` | refused | the skewed Kalman filter is not ported |
| estimated initial states (`estimated_params` with `init`) | refused | |
| calibration blocks in an estimation with OccBin constraints | refused | |
| calibration blocks with `dsge_var` or at order 2 and above | warning | Dynare applies them only in `dsge_likelihood.m` and `dsge_conditional_likelihood_1.m` |
| `updated_covariance`, `forecasts.conf_sig`, `mh_conf_sig`, `analytic_derivation`, `analytic_derivation_mode` | warning | no code of the toolbox reads them |
| `options_gsa.namendo_tex`, `namexo_tex`, `namlagendo_tex` | refused | the TeX names come from the model |
| options the run does not read or resets (`pfilt_rmse` without `rmse=1`, `namendo` without `redform=1`, `ar` without `identification=1`, `rmse=1` with `identification=1`, the likelihood options without `rmse=1`, ...) | warning | Dynare 7.2 is silent about them |
| `mode_file` that does not exist, in a run that initialises the estimation | stops | as Dynare (`check_mode_file.m`), also where no mode is used |

## Places where Dynare 7.2 looks wrong

These are registered bugs (ruled on 24 December 2026): pydyn corrects them by default and reproduces Dynare with
`replicate_dynare_bugs=True`. Each warns once per run, and has a section in `docs/DYNARE_BUGS.md`.

| Id | Dynare 7.2 |
|---|---|
| [`gsa-reduced-form-needs-tex`](DYNARE_BUGS.md#dynare-bug-gsa-reduced-form-needs-tex) | the reduced-form analyses stop unless `options_.TeX=1` |
| [`gsa-likelihood-only-stops`](DYNARE_BUGS.md#dynare-bug-gsa-likelihood-only-stops) | `rmse=1, lik_only=1` stops: `'r2_MC' undefined` |
| [`gsa-screening-prior-file`](DYNARE_BUGS.md#dynare-bug-gsa-screening-prior-file) | `morris=1` with `neighborhood_width` stops: the screening reads `_prior.mat`, the sample is in `_mc.mat` |
| [`gsa-screening-tex-names`](DYNARE_BUGS.md#dynare-bug-gsa-screening-tex-names) | TeX names of the screening figures belong to other parameters |
| [`gsa-fit-at-mode-mixes-series`](DYNARE_BUGS.md#dynare-bug-gsa-fit-at-mode-mixes-series) | `rmse_mode`, `rmse_pmean` and the R2 there are wrong with two or more series (a missing transpose) |
| [`gsa-single-series-first-parameter`](DYNARE_BUGS.md#dynare-bug-gsa-single-series-first-parameter) | with one series the trade-off figure shows the first parameter, not the significant ones |
| [`gsa-loglinear-r2-levels`](DYNARE_BUGS.md#dynare-bug-gsa-loglinear-r2-levels) | R2 with `loglinear` is too high: the logged series are centred with the steady state in levels |
| [`gsa-first-likelihood-data`](DYNARE_BUGS.md#dynare-bug-gsa-first-likelihood-data) | the posterior kernel at the draws uses the first data set of the run, also after a command with other data |
