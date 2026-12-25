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

`octave_exact=True` follows Dynare's operations in its order.  On `tests/test_semistructural.py` it gives the same bits as
Dynare 7.2 under Octave 8.4 for the estimators, the samplers and `equation.evaluate`, with these exceptions:

- kernel densities of the samplers go through an FFT, and differ at rounding level;
- the files of `cherrypick` / `aggregate` are the same text, but some PAC parameters differ in the last digit or two (they come from
  `pydyn/pac.py`), and Octave reads `0.7` back one bit high in `aggregate`;
- data simulated with `simul_backward_model` already differ by about 4e-16 before any of these functions.

The default mode uses other factorisations, avoids the large Kronecker products, and agrees to rounding.

Dynare's `olsgibbs` draws with `randg`, which Dynare does not seed.  Two runs of Dynare differ.  pydyn gives the same draws when
Octave's `randg` numbers are replayed (`PYDYN_REPLAY_FILE`, see `pydyn/replay.py`); `surgibbs` uses `randn` only.

Seconds for the whole file (Octave; pydyn default; pydyn Octave mode): `estimation/univariate/bayesian` (300,000 draws) 117, 2.6,
42; `ecb/SURGibbs/fulton_fish` 10, 2.1, 5.7.

On Dynare's 31 test files of this area: 28 match; the two `bayesian` files differ only in the unseeded `olsgibbs` draws;
`pooled_fgls/panel_var_diff_NB_simulation_test` fails under Octave on its own tolerance, so there is nothing to compare.

## Differences and refusals

- `create_sur_report` is refused: it needs Dynare's reporting toolbox.  The numbers are in `oo_.sur`.
- `surgibbs` draws no histogram figure.
- `cherrypick` deletes its output folder first, as Dynare does; pydyn refuses if that folder is the model's folder or contains it.
- `equation.evaluate` refuses results that would be complex numbers.
- `plot_contributions` requires the two dseries to cover the same periods.
- `json` returned to MATLAB lines holds cell arrays where Octave may hold struct arrays.

## Places where Dynare 7.2 looks wrong

No ruling has been given on these.  **Both modes do as Dynare.**  Each was reproduced under Octave 8.4, except as noted.

The keys below are in `AS_DYNARE` in `pydyn/semistructural/context.py`.  A key taken out of that set gives the corrected
behaviour when `replicate_dynare_bugs` is off.  The corrected paths are not tested against anything yet.

| Key | Dynare 7.2 | Evidence | Proposal |
|---|---|---|---|
| `contribution_params_clobbered` | `plot_contributions`: a parameter named `b`, `e`, `i` or `j` is overwritten by the function's own variables, so the figure is wrong with no error | `b*unrate(-2)`, b = -0.3: the contribution of `unrate` is 13.8 instead of -0.26 (b holds a character position) | correct (pydyn warns meanwhile) |
| `surgibbs_wishart_scale` | the inverse-Wishart scale is `inv(resid'*resid/nobs)` where `inv(resid'*resid)` is needed | posterior standard deviations 9.8 to 10.0 times smaller than GLS standard errors at nobs = 100 (sqrt(nobs) = 10) | correct |
| `term_sign_dropped` | a subtracted term without parameter such as `- diff(z)` moves to the left-hand side without its sign | `v = g*x - diff(z)`, true g = 2: estimate 2.028, correct regression 1.9999 | correct |
| `sur_stderr_ols` | `sur` standard errors are `s2*inv(X'X)` of the unweighted system | stderr .0397 .0307 .0306; GLS .0117 .0232 .0200 | correct |
| `sur_dw_first_equation` | Durbin-Watson takes differences of the first equation's residuals only, over the sum of all | 1.71; per equation 2.98 and 3.06 | correct |
| `surgibbs_eqtags_ignored` | with a model name, the equation tags are ignored | a tag that does not exist runs without error | correct |
| `surgibbs_sigma_not_set` | `M_.Sigma_e` is computed and not stored | `M_.Sigma_e` unchanged by the call | correct |
| `surgibbs_five_arguments` | the call with five arguments stops: `'thin' undefined` | the message | correct |
| `update_params_ignored` | `dyn_ols(..., false)` still updates `M_.params` | parameter 0.5 becomes 1.197 | correct |
| `pooled_ols_without_common` | `pooled_ols` with no common parameter stops inside `dyn_ols` | `The second argument must be a cellstr` | correct |
| `nested_param_names_unchecked` | with one list of names per equation, an unknown name passes if another name of the list is found | `{{'c','nope'}}` runs | correct |
| `gibbs_density_unsorted` | the bandwidth correction for repeated draws is applied to unsorted draws | bandwidth .444 unsorted, .305 sorted, same draws | correct |

Also followed, with no switch:

| Dynare 7.2 | Evidence | Proposal |
|---|---|---|
| `equation.evaluate` takes lags inside the requested range, so the first periods are NaN although the data has them | `g*x - diff(z)` from 2000Q3: first value NaN | correct |
| `equation.evaluate` cumulates `diff(x)` over the range, but `diff(log(x))` and second differences restart from the data each period | `diff(log(aa))`: 9.72, 3.13, 2.27; cumulated: 9.72, 20.4, 43.7 | ask which is meant; make all cumulate |
| `cherrypick` and `equation.evaluate` remove an estimation-only residual by plain text, also inside longer names, and only with a `+` before it | removing `ex` from `b*ex1+u+ex` leaves `b*1+u+` | correct |
| `plot_contributions` on an equation with a lead stops with `'lineno' undefined` | from the source | give a proper message |
| `aggregate` replaces the whole tag line by the name tag when the old name has `:` or another non-word character, losing other tags | from the source | keep the other tags |

Smaller points, also followed: parameters are looked up by substring in equations (pydyn stops if that is ambiguous); `pooled_ols`
matches its parameter patterns unanchored and its `varcovar.eqN` is an nobs by nobs outer product; `sur` adds the stacked fitted
values to the dseries as one long series; only leading and trailing missing values are dropped, not interior ones.
