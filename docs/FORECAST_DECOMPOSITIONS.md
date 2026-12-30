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

The result is `oo_.forecast_shock_decomposition.unconditional`. Two traps, in Dynare as in pydyn:

1. **The start.** Without `smoother2histval;` the forecast starts from the steady state (or from `histval`), not from the end of
   the sample. The decomposition puts the gap into "Initial values". pydyn warns (`ForecastDecompositionWarning`).
   With `observation_trends` even `smoother2histval;` does not help, because it takes the trends into the starting values: use the setting.
2. **The list.** In the forecast periods the total of a variable that is not in the command's list is zero, and its "Initial values" are minus
   the sum of its shocks. Name every variable that you want to use later.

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

Both traps apply here too, and pydyn warns about the first. `controlled_varexo` must name **all** shocks of the
model: otherwise the decomposition stops with an error (Dynare 7.2: `structure has no member 'ea'`). With fewer controlled shocks use the way of the last section.

## Rows without numbers in Excel and .csv files

Rows at the end of an Excel sheet that have a date but no numbers are not read, in Dynare as in pydyn. pydyn says so once per run and file
(`DroppedRowsWarning`). For empty rows without dates there is no message, because they cannot be told from the end of the sheet. What helps if the rows are meant as missing
observations:

| | pydyn | Dynare 7.2 |
|---|---|---|
| leave the file, `options_.shock_decomp.forecast_periods = N;` | yes | no such setting |
| save the sheet as `.csv` | yes | under Octave write `NaN` in the empty cells: it reads empty cells as **zeros** |
| add a column of numbers that is filled in every row (`row`: 1, 2, 3, ...) | yes | yes |
| the text `NaN` in the cells, or `xls_range` | no | no |

Checked with Dynare 7.2's file readers under Octave 8.4.
