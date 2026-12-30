# Bayesian VARs a la Sims (`bvar_density`, `bvar_forecast`, `bvar_irf`)

A port of Dynare 7.2's toolbox `matlab/+bvar`, function by function: `pydyn/bvar.py` (numbers), `pydyn/results_bvar.py` (commands, files, figures).

## Use

```
varobs dx dy;
bvar_density(datafile = bvar_sample, first_obs = 20, bvar_prior_train = 10) 8;   // log densities with 1 to 8 lags
bvar_forecast(forecast = 10, bvar_replic = 2000, nobs = 200) 8;                  // 8 lags
bvar_irf(8, 'Cholesky');                                                         // or 'SquareRoot'
```

No model block is needed.  In MATLAB lines `bvar.density(8)`, `bvar.forecast(8)`, `bvar.irf(8, 'Cholesky')` and
`[ny, nx, posterior, prior, forecast_data] = bvar.toolbox(8)` work, and from Python:

```python
res = pydyn.dynare("model.mod")
res.bvar_forecast(4, forecast=12, bvar_replic=5000)      # nlags, then the options of the command
res.oo_["bvar"]["forecast"]["with_shocks"]["Mean"]["dx"]
```

Every option of the grammar counts: `datafile`, `xls_sheet`, `xls_range`, `first_obs`, `nobs`, `presample`, `prefilter`, `constant`,
`noconstant`, `bvar_prior_tau`, `_decay`, `_lambda`, `_mu`, `_omega`, `_flat`, `_train`, and for the forecast `forecast`, `bvar_replic`,
`conf_sig`.  `bvar_irf` reads `options_.irf`, `options_.bvar_replic` and `options_.bvar.conf_sig`.  `options_.loglinear` takes logs of the data.

Results: `oo_.bvar.log_marginal_data_density`, `.posterior{nlags}`, `.prior{nlags}`, `.forecast.{with_shocks,no_shock}.{Mean,Median,Var,HPDsup,HPDinf}`,
`.forecast.rmse`, `.irf.{Mean,Median,Var,Upper_bound,Lower_bound}.<variable>.<shock>`; all draws in `<fname>/bvar_forecast/simulations.mat` and
`<fname>/bvar_irf/simulations.mat`; the forecast figure in `<fname>/graphs`.  The impulse response figures are drawn and not saved, as in Dynare
(they are in `res.gfx.figures`).

## Accuracy and speed

In Octave mode everything in `oo_.bvar` and in the files is bit-identical with Dynare under Octave 8.4 on both test files and on the cases of
`tests/test_bvar.py`.  The default mode uses the same random numbers in the same order and computes all draws at once; results agree to 1e-8 or better.
Seconds for the whole file, Octave and pydyn (default mode): `bvar_standalone` 6.1 and 0.4; `bvar_and_dsge` 102 and 2.4.

## Differences and refusals

- `nograph` is obeyed; Dynare draws the figures of the toolbox in spite of it.
- With `loglinear` and negative data pydyn stops; Octave goes on with complex numbers.
- A BVAR command without `nobs` sets `options_.nobs` to the number of observations it finds, and the value stays for the commands that
  follow (as in Dynare): a later command with a longer data file, or an `estimation`, uses that many unless it gives its own `nobs`.
- `nobs` or `first_obs` as a vector is refused: a BVAR has one sample.
- `bvar.graph_init` is not offered to MATLAB lines.

## Places where Dynare 7.2 looks wrong

These are registered bugs (ruled on 24 December 2026): pydyn corrects them by default and reproduces Dynare with
`replicate_dynare_bugs=True`. Each warns once per run, and has a section in `docs/DYNARE_BUGS.md`.

| Id | Dynare 7.2 |
|---|---|
| [`bvar-irf-impact-not-transposed`](DYNARE_BUGS.md#dynare-bug-bvar-irf-impact-not-transposed) | `bvar_irf` starts the recursion from the lower Cholesky factor, whose columns are the shocks, while the recursion carries on rows. The responses after impact are not those of the identified shocks |
| [`bvar-irf-fields-swapped`](DYNARE_BUGS.md#dynare-bug-bvar-irf-fields-swapped) | `oo_.bvar.irf.<stat>.<variable>.<shock>` holds the response of the variable `<shock>` to the shock in equation `<variable>`; the figures have it right |
| [`bvar-one-draw-too-many`](DYNARE_BUGS.md#dynare-bug-bvar-one-draw-too-many) | `bvar_forecast` makes `bvar_replic + 1` draws and picks the bounds as if there were `bvar_replic` |
| [`bvar-explosive-share-percent`](DYNARE_BUGS.md#dynare-bug-bvar-explosive-share-percent) | the message of `bvar_forecast` prints a share (0.125) and calls it percent |
| [`bvar-one-period-forecast`](DYNARE_BUGS.md#dynare-bug-bvar-one-period-forecast) | with `forecast = 1`, `Mean` and `Median` (with shocks) and `Var` hold one number per draw |
| [`bvar-prefilter-realized-values`](DYNARE_BUGS.md#dynare-bug-bvar-prefilter-realized-values) | with `prefilter` the RMSE compares forecasts of demeaned series with series in levels |
| [`bvar-first-obs-needed`](DYNARE_BUGS.md#dynare-bug-bvar-first-obs-needed) | without `first_obs` every command stops (`dataset(nan,_)`), because its default is NaN |
| [`bvar-one-dummy-block`](DYNARE_BUGS.md#dynare-bug-bvar-one-dummy-block) | one variable, one lag and `bvar_prior_omega = 0` stop in `varprior` |
