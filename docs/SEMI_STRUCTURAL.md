# Semi-structural tools

An optional part of pydyn: the folder `pydyn/semistructural/`.  It is imported only when a `.mod` file or your code calls one of
its functions; `import pydyn` and an ordinary run do not load it.  Ports Dynare 7.2's `matlab/ols`, `olsgibbs.m`, `surgibbs.m`,
`cherrypick.m`, `aggregate.m`, `plot_contributions.m` and `matlab/+equation`.  numpy and scipy do the regressions; there is no
new dependency.  Dynare's manual does not document these functions; the headers of its m-files do.

| Function | What it does |
|---|---|
| `dyn_ols` | OLS, one equation at a time |
| `sur` | seemingly unrelated regressions, iterated or not |
| `pooled_ols`, `pooled_fgls` | panel estimation with common parameters |
| `olsgibbs`, `surgibbs` | Gibbs samplers for one equation, for a system |
| `cherrypick`, `aggregate` | write selected equations to `.inc` files, build a `.mod` file from them |
| `equation.evaluate` | right-hand sides of equations on a dseries |
| `plot_contributions` | decomposition of an equation into the contributions of its variables |

## Use in a .mod file

Run the model with the `json=compute` option.  The calls and their arguments are Dynare's, in MATLAB lines:

```
verbatim;
  ds = dyn_ols(ds, {}, {'eq1', 'eq2'});
  sur(ds, {'a'; 'b'}, {'eq1'; 'eq2'}, 'mymodel');
  plot_contributions eq1 ds1 ds0 ;
end;
```

Results are where Dynare puts them: `oo_.ols`, `oo_.sur`, `oo_.pooled_ols`, `oo_.pooled_fgls`, `oo_.olsgibbs`, `oo_.surgibbs`,
`M_.params`, `M_.Sigma_e`, and the `<fname>/model/<tool>/*.inc` files.  `dseries('data.csv')` reads a CSV file.

## Use from Python

Each function takes the result of `pydyn.dynare` first, then Dynare's arguments, by position or name.  It changes `M_` and `oo_`
of that result.

```python
import pydyn
from pydyn import semistructural as ss

ws = pydyn.dynare("model.mod")                       # a file run with json=compute
ds = ss.dseries(array, "1995Q1", names, workspace=ws)
out = ss.dyn_ols(ws, ds, eqtags=["eq1"])             # out: the data with the fitted values
ws.oo_["ols"]["eq1"]["beta"]
ss.sur(ws, ds, eqtags=["eq1", "eq2"], model_name="m")
ds2, _ = ss.evaluate(ws, ds, ["eq1"], "2000Q1", "2010Q4")
contribution, names = ss.plot_contributions(ws, "eq1", ds1, ds0)     # also draws the figure
ss.cherrypick(ws, "model", "part", ["eq1"]); ss.aggregate(ws, "new.mod", None, "", "part")
```

## Accuracy and speed

`octave_exact=True` follows Dynare's operations in its order.  With `replicate_dynare_bugs=True`, on `tests/test_semistructural.py` it gives the same bits as
Dynare 7.2 under Octave 8.4: the estimators, the samplers and their kernel densities, `equation.evaluate`,
`simul_backward_model`, and the text of the files of `cherrypick` / `aggregate`.  Three things this needs:

- the densities use Octave's `linspace`, the C library's `exp`, sequential sums and FFTW (through `ctypes`, the system's
  `libfftw3`); without FFTW they fall back to numpy and agree to rounding;
- `aggregate` reads numbers as Octave's `textscan` does, which is not correct rounding (`0.7` reads as `0.7000000000000001`);
- sparse products are accumulated column by column.

The default mode uses other factorisations, avoids the large Kronecker products, and agrees to rounding.

Dynare's `olsgibbs` draws with `randg`, which Dynare does not seed.  Two runs of Dynare differ.  pydyn gives the same draws when
Octave's `randg` numbers are replayed (`PYDYN_REPLAY_FILE`, see `pydyn/replay.py`); `surgibbs` uses `randn` only.

Seconds for the whole file (Octave; pydyn default; pydyn Octave mode): `estimation/univariate/bayesian` (300,000 draws) 117, 2.6,
42; `ecb/SURGibbs/fulton_fish` 10, 2.1, 5.7.

On Dynare's 31 test files of this area: 30 match (the two `bayesian` files with Octave's `randg` numbers recorded and
replayed, `docs/REPLAY.md`); `pooled_fgls/panel_var_diff_NB_simulation_test` fails under Octave on its own tolerance, so
there is nothing to compare.

## Differences and refusals

- `create_sur_report` makes the report, where Dynare 7.2's stops (`column_names is not a recognized option`): see
  [`report-sur-column-names`](DYNARE_BUGS.md#dynare-bug-report-sur-column-names).
- `surgibbs` draws no histogram figure.
- `cherrypick` deletes its output folder first, as Dynare does; pydyn refuses if that folder is the model's folder or contains it.
- `equation.evaluate` refuses results that would be complex numbers.
- `plot_contributions` requires the two dseries to cover the same periods.
- `json` returned to MATLAB lines holds cell arrays where Octave may hold struct arrays.

## Bugs of Dynare 7.2

pydyn corrects these by default, `pydyn.dynare(..., replicate_dynare_bugs=True)` reproduces Dynare, and a run that reaches one says so
(`DynareBugWarning`, once per run; calls from Python on the workspace of a run belong to that run).  Each has a section in `docs/DYNARE_BUGS.md`.
All were reproduced under Octave 8.4; `tests/test_semistructural_fixes.py` runs both behaviours of each against values that do not
come from pydyn.

| Bug | Dynare 7.2 |
|---|---|
| [`surgibbs-wishart-scale`](DYNARE_BUGS.md#dynare-bug-surgibbs-wishart-scale) | `surgibbs`: scale of the inverse Wishart draw |
| [`sur-standard-errors`](DYNARE_BUGS.md#dynare-bug-sur-standard-errors) | Standard errors of `sur` |
| [`sur-durbin-watson`](DYNARE_BUGS.md#dynare-bug-sur-durbin-watson) | Durbin-Watson statistic of `sur` |
| [`ols-term-sign-dropped`](DYNARE_BUGS.md#dynare-bug-ols-term-sign-dropped) | A subtracted term without a parameter |
| [`contributions-parameter-names`](DYNARE_BUGS.md#dynare-bug-contributions-parameter-names) | `plot_contributions`: parameters called `b`, `e`, `i`, `j` |
| [`surgibbs-tags-ignored`](DYNARE_BUGS.md#dynare-bug-surgibbs-tags-ignored) | `surgibbs` with a model name ignores the equation tags |
| [`surgibbs-sigma-not-stored`](DYNARE_BUGS.md#dynare-bug-surgibbs-sigma-not-stored) | `surgibbs` does not store `M_.Sigma_e` |
| [`dyn-ols-update-params`](DYNARE_BUGS.md#dynare-bug-dyn-ols-update-params) | `dyn_ols` with `update_params = false` |
| [`ols-parameter-named-i`](DYNARE_BUGS.md#dynare-bug-ols-parameter-named-i) | A parameter called `i`, `j` or `Inf` is read as a number |
| [`gibbs-density-unsorted`](DYNARE_BUGS.md#dynare-bug-gibbs-density-unsorted) | Bandwidth of the posterior densities of the Gibbs samplers |
| [`kernel-density-grid-shift`](DYNARE_BUGS.md#dynare-bug-kernel-density-grid-shift) | The posterior densities of the Gibbs samplers are shifted by up to one grid step |
| [`evaluate-lags-cut`](DYNARE_BUGS.md#dynare-bug-evaluate-lags-cut) | `equation.evaluate` cuts lags and leads at the ends of the range |
| [`residual-removed-as-text`](DYNARE_BUGS.md#dynare-bug-residual-removed-as-text) | Removal of a residual by its text |
| [`aggregate-loses-tags`](DYNARE_BUGS.md#dynare-bug-aggregate-loses-tags) | `aggregate` loses equation tags |
| [`ols-param-names-unchecked`](DYNARE_BUGS.md#dynare-bug-ols-param-names-unchecked) | Unknown parameter names in `param_names` |
| [`surgibbs-five-arguments`](DYNARE_BUGS.md#dynare-bug-surgibbs-five-arguments) | `surgibbs` with five arguments |
| [`pooled-ols-no-common`](DYNARE_BUGS.md#dynare-bug-pooled-ols-no-common) | `pooled_ols` without common parameters |
| [`contributions-lead-message`](DYNARE_BUGS.md#dynare-bug-contributions-lead-message) | `plot_contributions` on an equation with a lead |

## `equation.evaluate` and differences on the left-hand side

`equation.evaluate` adds up `diff(x)` over the range, from the one value of `x` before it, but **not** `diff(log(x))`: that one, like
`diff(diff(x))` and `diff(diff(log(x)))`, starts each period from the data (one period ahead).  On data that satisfy the equation the
two agree; on inconsistent data `diff(log(aa))` gives 9.72, 3.13, 2.27 where adding up would give 9.72, 20.4, 43.7.  The manual is
silent and a commented-out branch of `evaluate.m` suggests a choice, so pydyn does as Dynare in both modes.

## Followed in both modes

Parameters are looked up by substring in equations (pydyn stops if that is ambiguous); `pooled_ols` matches its parameter patterns
unanchored and its `varcovar.eqN` is an nobs by nobs outer product; `sur` adds the stacked fitted values to the dseries as one long
series; only leading and trailing missing values are dropped, not interior ones; the `M_.Sigma_e` of `surgibbs` averages the residuals
of the draw before each kept one.
