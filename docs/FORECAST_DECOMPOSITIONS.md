# Decompositions that go on into a forecast

`shock_decomposition` stops at the last observation. There are two ways to go on: a setting of pydyn's own, and Dynare's `forecast_type`.
Where both apply they give the same numbers (to about 1e-15).

## One setting

```matlab
options_.shock_decomp.forecast_periods = 8;      // pydyn only; before the command
shock_decomposition(datafile=q, parameter_set=calibration) y p r;
initial_condition_decomposition y;               // follows the setting too
```
```python
smoother.shock_decomposition(model, data, forecast_periods=8)      # also initial_condition_decomposition
```

The data file stays as it is; no dummy shock or dummy observation is needed. `oo_.shock_decomposition` (and `oo_.initval_decomposition`) then cover
the sample and 8 more periods, for every variable. In these periods nothing is observed and the shocks are zero, so what is shown
is the forecast from the last smoothed state, and each component is the effect that past shocks and initial values still have.

- The periods follow the **last row used**: `first_obs` and `nobs` count.
- The smoother runs on the sample as before. The part of the sample, `oo_.SmoothedVariables`, the estimation and the
  mean that `prefilter` takes out do not change. As in every decomposition, trends of the observed variables are not part of it.
- The figures mark the start of the forecast with a red vertical line, also those of `plot_shock_decomposition` with `type` or plot dates. With `type=aoa` the
  forecast starts with the first year whose fourth quarter lies after the sample. The Excel files of `write_xls` get a last column
  `Forecast` with 1 in the forecast's rows.
- It works with every `parameter_set`, `init_state`, `with_epilogue`, `heteroskedastic_shocks`, `smoother_redux`, the diffuse filter and skewed shocks.
- Refused, with a message: a value that is not a non-negative integer; `forecast_type` in the same command; models with `occbin_constraints`
  (the regimes after the sample would have to be worked out: in Python, append rows of NaN to the data and use
  `OccbinEstimation.occbin_smoother` and `occbin_shock_decomposition`).
- `realtime_shock_decomposition` has its own option, `forecast=8`. It does not follow the setting, and a warning says so.
- `options_.shock_decomp.forecast_periods = 0;` switches it off for the commands that follow.

Rows without data at the end of the file give the same numbers, but the setting is safer: Excel sheets lose such rows ([below](#rows-without-numbers-in-excel-and-csv-files)).

## Dynare's `forecast_type`

```matlab
calib_smoother(datafile=q) y p r a;
smoother2histval;                                // without it the forecast starts from the steady state
forecast(periods=8) y p r a;
shock_decomposition(datafile=q, parameter_set=calibration, forecast_type=unconditional) y p r a;
```

The result is `oo_.forecast_shock_decomposition.unconditional`. One trap is left:

**The start.** Without `smoother2histval;` the forecast starts from the steady state (or from `histval`), not from the end of
the sample. The decomposition puts the gap into "Initial values". pydyn warns (`ForecastDecompositionWarning`).

Where Dynare 7.2 goes wrong and pydyn does not (each with a `DynareBugWarning`; `replicate_dynare_bugs=True` gives Dynare's numbers):

| | Dynare 7.2 | pydyn |
|---|---|---|
| [variables that are not in the list](DYNARE_BUGS.md#dynare-bug-forecast-decomposition-list) | forecast of zero, "Initial values" minus the sum of the shocks | every variable has its own forecast, also if the `forecast` command left it out |
| [`loglinear`](DYNARE_BUGS.md#dynare-bug-forecast-decomposition-loglinear) | "Initial values" off by log(steady state) - steady state | right |
| [`observation_trends` with `smoother2histval`](DYNARE_BUGS.md#dynare-bug-smoother2histval-observation-trends) | the forecast starts from the series with its trend | the trend is taken out |
| [`prefilter` with `smoother2histval`](DYNARE_BUGS.md#dynare-bug-smoother2histval-prefilter) | the observed variables start with the mean of the data | they start around the steady state |
| [`observation_trends` or `prefilter`, after `estimation(forecast=N)` or `conditional_forecast` with estimated parameters](DYNARE_BUGS.md#dynare-bug-forecast-decomposition-trend) | trend and mean of the data in "Initial values" | taken out |
| [`forecast_type=conditional` with some shocks controlled](DYNARE_BUGS.md#dynare-bug-conditional-decomposition-all-shocks) | stops | the other shocks are zero |
| [the red line](DYNARE_BUGS.md#dynare-bug-forecast-decomposition-line) | one period late (unconditional), outside the figure with dates | between the sample and the forecast |

In Dynare, name every variable that you want to use later, and every shock in `controlled_varexo`.

**Units.** A decomposition is in deviations: means and trends are taken out, in the sample and in the forecast. After `estimation(forecast=8)` the forecasts themselves (`oo_.forecast`, `oo_.MeanForecast`) are at
the level of the data, with the trends and, with `prefilter`, the mean of the data. After `smoother2histval;` the forecasts are in the units of the model, without either.

## A future that is partly known

For a nowcast or a given policy path, put the known values in the data file and leave the other cells of these rows empty (or NaN).
The smoother finds the most likely shocks behind the known values. `forecast_periods` adds periods after these rows, and the red line stands after the last row of the file.

To attribute a path to chosen shocks, switch the others off in these rows. Example: `r` is given for periods 41 to 44 and only `ep` moves it.

```matlab
varobs y p r;                                    // r may be NaN in the sample
heteroskedastic_shocks;
var ea; periods 41:44; values 0;
var ey; periods 41:44; values 0;
end;
options_.heteroskedastic_filter = true;
options_.shock_decomp.forecast_periods = 4;
shock_decomposition(datafile=q, parameter_set=calibration) y p r;
```

This is not quite a conditional forecast: the known future is information, so the smoother also revises what was not observed in the past.

## Conditional forecasts

```matlab
calib_smoother(datafile=q) y p r a;
smoother2histval;                                // as above: without it the start is the steady state
conditional_forecast_paths;
var r; periods 1:4; values 0.03;
var y; periods 1:4; values 0.01;
var a; periods 1:4; values 0.005;
end;
conditional_forecast(parameter_set=calibration, controlled_varexo=(ep, ey, ea), periods=8);
shock_decomposition(datafile=q, parameter_set=calibration, forecast_type=conditional) y p r a;
```

The start matters here too, and pydyn warns. With fewer controlled shocks (each needs one constrained variable) the others are zero in the decomposition. A small remainder is then
left in "Initial values", because the conditional forecast is an average over random draws of these shocks: raise `replic` to make it smaller, or use the way of the last
section. Dynare 7.2 stops unless `controlled_varexo` names all shocks (`structure has no member 'ea'`).

## Figures of plot_shock_decomposition

What the figures of a `.mod` file (`nograph=False`) show, with or without a forecast, and in any combination:

```matlab
shock_groups(name=main);
supply = e_a, e_p;
demand = e_g, e_c;
end;
plot_shock_decomposition(use_shock_groups=main) y pi;                        // one bar per group, "Others + Initial Values" for the rest
plot_shock_decomposition(use_shock_groups=main, type=yoy, write_xls) y;      // the Excel file lists the shocks of every group
plot_shock_decomposition(detail_plot, max_nrows=4) y;                        // a panel per shock: its bars and those of all the others
```

- `use_shock_groups` without a name takes the block without a name. A shock listed in two groups counts in the first. When every shock is in a
  group, or those left out do nothing, the last band is called `Initial values`. `M_.shock_groups` holds the blocks, as in Dynare.
- The option also acts on the figures of `shock_decomposition` itself, with `realtime`, `forecast_type`, `diff`, `flip`, plot dates, `q2a` and after a squeeze.
- `detail_plot`: three panels per row and at most `max_nrows` rows per figure, all with the same limits; files `..._detail` or `..._detail_1`, `_2`, ...
- `interactive` adds menus to MATLAB's figure window. Without a window there is nothing to add: pydyn says so and draws the figures, as Dynare
  under Octave does. `pydyn.plotting.plot_shock_decomposition(..., expand="supply")` shows the shocks of one group.
- `init2shocks` is still refused here (`pydyn.plotting` has it).
- The files carry the `type`, as Dynare's do (`<name>_shock_decomposition_y_yoy_...`). Before 30 December 2026 they did not, and the figures of several
  types overwrote each other.

Compared call by call with Dynare 7.2 under Octave: names, files, bars, lines, labels, limits, ticks and Excel files (`reference/fig/fig_sg1` to `fig_sg3`), and on the 63
figures of Dynare's own test file `ls2003_plot.mod` (without its `init2shocks` statements).

Where pydyn follows Dynare although it looks odd: with `detail_plot` the red line of a forecast is in the last panel only, and with more than 18
components and `max_nrows` below 6 only the first panels are drawn (pydyn warns). Where Dynare stops, with `detail_plot` and a sample that holds only
one January or first quarter (or none), pydyn puts the tick there and draws.

## Rows without numbers in Excel and .csv files

Rows at the end of an Excel sheet that have a date but no numbers are not read, in Dynare as in pydyn. pydyn says so once per run and file
(`DroppedRowsWarning`). For empty rows without dates there is no message, because they cannot be told from the end of the sheet. What helps if the rows are meant as missing
observations:

| | pydyn | Dynare 7.2 |
|---|---|---|
| leave the file, `options_.shock_decomp.forecast_periods = N;` | yes | no such setting |
| save the sheet as `.csv` | yes | write `NaN` in the empty cells: under Octave it reads empty cells as **zeros** ([more](DYNARE_BUGS.md#dynare-bug-csv-empty-cells-octave)) |
| add a column of numbers that is filled in every row (`row`: 1, 2, 3, ...) | yes | yes |
| the text `NaN` in the cells, or `xls_range` | no | no |

Checked with Dynare 7.2's file readers under Octave 8.4.
