# Markov-switching SBVARs (`ms_estimation`, `ms_irf`, ... and `sbvar`)

An optional part of pydyn: the folder `pydyn/ms_sbvar/`, imported only when a `.mod` file or your code uses it.  It ports Dynare 7.2's
`matlab/ms-sbvar` and the functions of `contrib/ms-sbvar/TZcode/MatlabFiles` it calls.  The `ms_*` commands run Dynare's own C programs
(Daniel Waggoner and Tao Zha), which pydyn does not rewrite: they have to be built once.

## Build

```
msbvar/build.sh /path/to/dynare-7.2
```

It needs gcc and g++ (C++20), BLAS and LAPACK, and the headers of Boost (Debian, Ubuntu: `libboost-dev`, `libblas-dev`, `liblapack-dev`).
The GSL is not needed: Dynare 7.2 no longer uses it here.  The build takes 20 seconds and writes two programs into `msbvar/`.  pydyn looks for
them there, or in the folder named by `PYDYN_MSBVAR_DIR`.  Without them the `ms_*` commands stop with a message that says this; everything else
works, `sbvar` and `svar_global_identification_check` included.

The sources are compiled as they are, with Dynare's flags, except for one line: the vector of the filtered probabilities is one element
too short, which stops Octave with a segmentation fault for every other sample length.  Memory is set to zero when it is allocated.

Licence: all C files are GPL-3.0-or-later (Copyright 1996-2011 Daniel Waggoner and Tao Zha; `dw_csminwel.c` 1996 Christopher Sims, 2003
Karibzhanov, Waggoner and Zha), as are the MATLAB files (Copyright 1996-2012 Tao Zha, some with Christopher Sims or Daniel Waggoner), by their
headers and Dynare's `license.txt`.  pydyn's repository holds none of the C sources.

## Use

```
var Y Pie R;
varobs Y Pie R;                               // the same variables in the same order, see below
svar_identification; lower_cholesky; end;
markov_switching(chain=1, number_of_regimes=2, duration=2.5);
svar(variances, chain=1);
set_dynare_seed(5);                           // needed for results that can be repeated
ms_estimation(datafile=msdata, freq=4, initial_year=1959, final_year=2005, nlags=4);
ms_simulation(mh_replic=1000);
ms_compute_mdd;
ms_compute_probabilities;
ms_irf(parameter_uncertainty);
ms_forecast;
ms_variance_decomposition(no_error_bands);
```

From Python, with the options of the manual by name:

```python
res = pydyn.dynare("model.mod")
res.ms_command("ms_irf", horizon=20, regimes=True, error_band_percentiles=[0.1, 0.5, 0.9])
res.oo_["ms"]["Q"]
out = res.sbvar(datafile="msdata", freq=4, initial_year=1959, nlags=4)      # constant parameters
out["vlogY"]                                                                # the log marginal data density

from pydyn.ms_sbvar.commands import load_flat_file
load_flat_file("model")["A0"]                                               # from est_flat_model.out, one page per regime
```

In MATLAB lines `[options_, oo_] = ms_irf(varlist, M_, options_, oo_)`, the other commands in the same way, `initialize_ms_sbvar_options`,
`sbvar(M_, options_)`, `svar_global_identification_check(options_)` and `load_flat_file(tag)` work.

Results are where Dynare puts them: `oo_.ms.{A0,Aplus,Zeta,Q}`, `oo_.ms.{mueller,bridged}_log_mdd`; the files `init_`, `est_*_`, `simulation_`,
`mdd_t<k>_`, `smoothed_<tag>.out` ... and `<tag>.mat` next to the `.mod` file; `<tag>/IRF`, `<tag>/Forecast`, `<tag>/Variance_Decomposition`
with a `.mat` file each; figures and `.tex` files under `<tag>/Output`.  `sbvar` writes `outm.mat`, `outdata_a0dp_const.mat`, `outyrqm.prn` and
`outactqmygdata.prn`; its figures are drawn and not saved, as in Dynare.

Each program runs as a process of its own in a scratch folder, and its files are moved to their places when it has ended well.  An error or a
crash becomes an error of pydyn and changes no file.  Files that pydyn did not write are never overwritten.

## Accuracy and speed

On Dynare's 11 test files, and on cases that use every option of every command, all files and figures are the same as Dynare's under Octave
8.4, bit for bit, in both modes.  The set-up and the `sbvar` command use Octave's arithmetic in the default mode too: it costs nothing here.
Exceptions: clock times, and the line "Number degenerate draws of regimes" in `simulation_info_<tag>.out`, which Dynare computes with a number
it never sets.  Another compiler or BLAS changes last digits, which a long simulation can amplify.  Where the reference LAPACK is not
installed, `sbvar` uses numpy: the mode agrees to the optimiser's tolerance, the density to 1e-6.

The random numbers of the programs are the C++ library's (`std::mt19937`), seeded for every command with `options_.DynareRandomStreams.seed`.
`sbvar` and the starting value of `ms_estimation` use Octave's `rand` and `randn`, as Dynare does.

Seconds for the whole file, Octave and pydyn: `test_ms_variances` 41 and 19, `test_ms_variances_repeated_runs` 69 and 51 (the same C code
in both), `test_lower_cholesky` 8 and 0.3, `BVAR_contemp_reduced_form` 62 and 4.  The Gibbs sampler of `sbvar` is compiled
(`pydyn/_ckernels/ms_gibbs.c`).

## Options

Every option of the grammar is acted on, except these.

| Option | What happens |
|---|---|
| `free_parameters` (`ms_irf`, `ms_forecast`, `ms_variance_decomposition`) | refused: no code of Dynare 7.2 reads it |
| `cross_restrictions` | refused: Dynare stops with an error for every model |
| `sbvar`: `cms`, `ncsk`, `dummy_obs`, `real_pseudo_forecast` other than 0, `indxestima = 0` | refused: Dynare stops with an error |
| `no_bayesian_prior` | refused as in Dynare: `ms_estimation` stops at `H0multi`, `sbvar` at `H0invtld` |
| `sbvar`: `aband`, `alpha`, `apband`, `beta`, `cnum`, `data`, `flat_prior`, `foreband`, `gsig2_lmdm`, `indxap`, `indxfore`, `indximf`, `indxovr`, `indxparr`, `indxscalesstates`, `ninv`, `nstates`, `nstd`, `q_diag`, `vlist`, `vlistper` | accepted with a warning: no code of Dynare reads them |
| `sbvar`: `eq_ms`, `eq_cms`, `ncms`, `tlindx`, `tlnumber`, `indxgdls` | accepted with a warning: they belong to conditional forecasts, whose number of conditions `msstart2.m` sets to 0 |
| `restriction_fname` with a function of your own | refused; `upper_cholesky`, `lower_cholesky` and `exclusions` work |
| `duration = [vector]` | the preprocessor of Dynare 7.2 crashes on it; use one number and MATLAB lines: `options_.ms.ms_chain(1).regime(2).duration = 4;` |

Differences: `nograph` is obeyed (Dynare draws the figures in spite of it).  A tag with a space or a slash is refused.  The leftovers of the
optimiser (`H.dat`, `g1`, `g2`, `g3`) are not written.  `sbvar` prints the same quantities in another layout.

## MS-DSGE

Dynare 7.2 has no estimation of Markov-switching DSGE models.  Its preprocessor reads `markov_switching(parameters=, number_of_lags=)` and writes
nothing; it stores statements such as `alpha.prior(shape=gamma, ...)`, `std(e).options(init=1)` in `estimation_info`, which no command reads.
pydyn accepts them with a warning and does not fill `estimation_info`.  Dynare's test file `ms-dsge/test_ms_dsge` gives the same `oo_`, `M_` and
`options_`.

## Places where Dynare 7.2 looks wrong

No ruling has been given on these.  **Both modes do as Dynare.**  All were reproduced under Octave 8.4.  The keys are in `AS_DYNARE` in
`pydyn/ms_sbvar/bugs.py`; a key taken out of that set gives the corrected behaviour when `replicate_dynare_bugs` is off
(`tests/test_ms_sbvar.py` runs every corrected path).

| No. | Key | Dynare 7.2 | Evidence | Proposal |
|---|---|---|---|---|
| 1 | `restrictions_in_var_order` | the exclusions and restrictions of `svar_identification` count the variables in the order of the `var` statement, the data are in the order of `varobs`: with different orders the wrong coefficients are set to zero | Dynare's own `test_exclusions.mod` (`var R Pie Y; varobs Y Pie R;`), "equation 1, Pie, Y": the estimate leaves out Pie and R and keeps Y | correct (pydyn warns meanwhile) |
| 2 | `labels_in_var_order` | the same in all figures of `ms_irf`, `ms_forecast`, `ms_variance_decomposition` | the same numbers are "R shock from R" with `var R Pie Y` and "Y shock from Y" with `var Y Pie R` | correct (pydyn warns meanwhile) |
| 3 | `transition_restrictions` | `markov_switching(restrictions=)` never reaches the programs; with three regimes or more they always get "only to a neighbouring regime, up and down equally likely", which nothing documents | the file `<tag>_markov_file.dat` is the same with and without the option | hand over the restrictions, a free matrix otherwise (the C programs can fix probabilities at 0 or 1 only) |
| 4 | `mdd_negative` | `ms_compute_mdd` reads its result with a pattern that knows no minus sign: `oo_.ms.mueller_log_mdd = -1` | data times 100: the file says -7.16e+02, `oo_` says -1 | correct |
| 5 | `oo_ms_replaced` | every command replaces `oo_.ms` by the four matrices, so the log densities are gone after the next command (and `maxparams` always) | the reference results of `test_ms_variances` have no density although it runs `ms_compute_mdd` | keep them |
| 6 | `mean_center_ignored` | `ms_compute_mdd(use_mean_center)` passes `-use_mean`; the program knows `-mean` | same result with and without | correct |
| 7 | `mdd_output_tag` | `ms_compute_mdd(output_file_tag=)`: the program writes under the simulation tag, overwriting that run's file, and `oo_` gets nothing | `mdd_t3_<file_tag>.out` instead of `mdd_t3_<output_file_tag>.out` | correct |
| 8 | `simulation_tag_ignored` | `ms_irf`, `ms_forecast`, `ms_variance_decomposition` with `simulation_file_tag=` read the draws of `file_tag` | same responses for two different files of draws | correct |
| 9 | `forecast_data_rows` | `ms_forecast(data_obs_nbr=)`: the program writes the data rows too, the m-file cuts the percentiles without them: `forecast.mat` and the figure mix them | horizon 3, 2 data rows: row 1 of "percentile 2" is row 4 of percentile 1 | correct |
| 10 | `seed_zero` | without `set_dynare_seed` the seed is 0, and 0 means "seed at random" in the C programs: no two runs agree, unlike everything else in Dynare | two runs of the same file: `est_free` 1920.203 and 1920.204, other draws | pass a fixed seed (5489, the generator's own default); pydyn warns meanwhile |
| 11 | `irf_varlist` | `ms_irf ... Y;` stops: `'var_list' undefined` | the message | show the variables named |
| 12 | `check_with_cholesky` | `svar_global_identification_check` stops after `upper_cholesky` or `lower_cholesky` | `matrix cannot be indexed with {` | say that it is identified |
| 13 | `variance_colours` | `ms_variance_decomposition(no_error_bands)` has eight colours and stops with nine variables | `colors(9,_): out of bound 8` | repeat the colours |
| 14 | `regime_figures_overwritten` | with `regimes`, the forecast and variance figures of all regimes have one file name; only the last stays | six saves of `MS-forecast-1.eps` | add the regime to the name |
| 15 | `forecast_figure_switch` | `sbvar(indxgforehat=0)` (documented as `indxgforhat`, which is a syntax error) is stored as `ms.indxgforehat`; the m-files read `ms.indxgforhat` | the figure is drawn | correct |
| 16 | `tex_begin_figure` | the `.tex` files have `\end{figure}` without `\begin{figure}` | the files | correct |

Outside the switches: the crash of `ms_compute_probabilities(filtered_probabilities)` (mended in the build), the crash of the preprocessor on
`duration = [vector]`, its invalid JSON for `restrictions` (repaired when read), and `load_flat_file`, which rounds to five digits in Dynare
and does not here.
