# Partial information (`stoch_simul(partial_information)`)

The solution of a linear model when agents observe only some variables (Pearlman, Currie and Levine 1986). A port of Dynare 7.2's folder
`matlab/partial_information`, function by function: `pydyn/partial_info.py` (numbers), `pydyn/results_pinfo.py` (command, files, figures).

## Use

```
varobs c n r;                                    // what agents observe, today's values included
stoch_simul(order=1, partial_information, irf=30, contemporaneous_correlation) pi y r;
```

Without `varobs` every endogenous variable is observed. From Python:

```python
res = pydyn.dynare("model.mod")
res.stoch_simul(["pi", "y"], partial_information=True, irf=20)      # again, with other options
res.oo_["irfs"]["pi_eps_a"]
```

`[dr, info] = PCL_resol(M_, options_, oo_)` works in MATLAB lines. `osr(partial_information)` optimises under full information and reports
the optimum under partial information; `estimation(partial_information)` is an estimation under full information without the classical
smoother. Both are what Dynare does, and pydyn says so in a warning. After `ramsey_model` the command works as for any model.

Results: `oo_.dr.PI_*` (`PI_ghx`, `PI_ghu`, `PI_TT1`, `PI_TT2`, `PI_nmat`, `PI_CC`, `PI_gev`, `PI_eu`, `PI_FL_RANK`), `oo_.dr.ghx`, `ghu`,
`eigval`, `rank`, `ys`; `oo_.irfs`; `oo_.autocorr`; `oo_.contemporaneous_correlation`. Dynare stores no `oo_.mean` and `oo_.var` here: the
covariance matrix of all variables is in `<fname>/Output/<fname>_PCL_moments` (`COV_YR0`, `COR_Y`, `AutoCOR_YRk`). The responses of all
variables and of the state are in `<fname>_PCL_PtInfoIRFs_<k>_<shock>` next to the .mod file. Both are MAT-files without extension.

`oo_.dr` has no `order_var` and is not written in Dynare's usual state, so commands that read it (`forecast`, `evaluate_planner_objective`,
hence `ramsey_policy`) stop afterwards, in Dynare and in pydyn.

## Options

| Option | |
|---|---|
| `irf`, `irf_shocks`, `relative_irf`, `ar`, `contemporaneous_correlation`, `nomoments`, `loglinear`, `TeX`, `nograph`, `irf_plot_threshold`, `graph_format`, `options_.lyapunov_*` | honoured |
| `order` | the solution is of order 1; a higher order gives Dynare's warning |
| `periods`, `simul_replic`, `hp_filter`, `one_sided_hp_filter`, `bandpass_filter`, `conditional_variance_decomposition`, `pruning`, `k_order_solver`, `dr` | Dynare accepts them and does nothing with them here; pydyn too, with a warning |
| `aim_solver`, `EXPECTATION(0)` | Dynare's error |
| `spectral_density`, `varexo_det`, `discretionary_policy` | refused; Dynare stops with an error of the interpreter |

## Measurement error

Agents see the variables in `varobs` exactly, unless the model declares measurement errors (`var y; stderr ..;` in `shocks`) or you set

```
options_.partial_information_measurement_error = 1e-6;            // variance; a line before stoch_simul (pydyn's own option, default 0)
```

(from Python: `res.stoch_simul([...], partial_information=True, partial_information_measurement_error=1e-6)`). A scalar, or one number for each name of `varobs`;
it goes to the observed variables that declare no error of their own. Negative or non-finite values are errors. Dynare always adds 1e-6 when the model has no measurement
error; pydyn adds nothing and warns once ([why](DYNARE_BUGS.md#dynare-bug-pinfo-added-measurement-error)).

## How the default filter works

Variances are measured in units of the largest variance of a shock. The covariance `S` of the innovations of the observed variables may be singular: it is inverted on its
informative part only (a row whose innovation is below 1e-10 of the size of the terms it is made of is left out, then eigenvalues of the correlation matrix below 1e-13;
rounding errors give about 1e-15, so two observed variables that differ by less than about 3e-7 of their size count as one). The Riccati equation is iterated, in Joseph's form,
until it moves by rounding errors only (at most 150 iterations on the test cases). Where it does not converge (a unit root that the observed variables do not reveal, say)
the run stops. Where every observed variable has a measurement error, and the innovation covariance is well enough conditioned, the doubling algorithm is used instead
(an error of 1e-6 then gives Dynare's numbers); otherwise error variances (and covariances) below 1e-10 of the largest shock variance count as zero, and a warning names the variable (once per run). With `replicate_dynare_bugs=True` Dynare's doubling algorithm is used.

## Accuracy

In Octave mode with `replicate_dynare_bugs=True` everything in `oo_` and in the two MAT-files is bit-identical with Dynare under Octave 8.4, on Dynare's four test files and on
the cases of `tests/test_partial_info.py`; in the default arithmetic, with the bugs reproduced, responses and moments agree to about 1e-8 relative to the size of the largest
response. The matrices `PI_ghx`, `PI_TT1`, `PI_nmat` are written in a basis of singular vectors, which is not unique: they agree with Dynare's where the reference LAPACK is
installed and may be entirely different elsewhere. `PI_gev` has arbitrary signs or phases, and only the ratio of its columns means something.

By default a model solved by hand with the scalar Kalman filter agrees to 1e-13, also with shocks of 0.1%, and models with everything observed equal the ordinary solution to
rounding. The moments equal those computed from 1500 responses.

`options_.debug = true` in a MATLAB line stops Dynare here (it saves a variable that no longer exists); pydyn ignores the option with its usual warning.

## Places where Dynare 7.2 looks wrong

Corrected by default, with a warning once per run; `replicate_dynare_bugs=True` does as Dynare. Each has a section in `docs/DYNARE_BUGS.md`.

| Id | |
|---|---|
| [`pinfo-added-measurement-error`](DYNARE_BUGS.md#dynare-bug-pinfo-added-measurement-error) | 1e-6 added to every variable |
| [`pinfo-singular-block`](DYNARE_BUGS.md#dynare-bug-pinfo-singular-block) | division by a singular matrix |
| [`pinfo-responses-correlated-shocks`](DYNARE_BUGS.md#dynare-bug-pinfo-responses-correlated-shocks) | impulse with correlated shocks |
| [`pinfo-loglinear`](DYNARE_BUGS.md#dynare-bug-pinfo-loglinear) | `loglinear` leaves levels |
| [`pinfo-measurement-error-rows`](DYNARE_BUGS.md#dynare-bug-pinfo-measurement-error-rows) | measurement errors in the wrong places |
| [`pinfo-responses-no-measurement-error`](DYNARE_BUGS.md#dynare-bug-pinfo-responses-no-measurement-error) | responses ignore them |
| [`pinfo-unit-root-moments`](DYNARE_BUGS.md#dynare-bug-pinfo-unit-root-moments) | finite variances of unit roots |
| [`pinfo-explosive-info`](DYNARE_BUGS.md#dynare-bug-pinfo-explosive-info) | info 4 for info 3 |
| [`pinfo-steady-state-parameters`](DYNARE_BUGS.md#dynare-bug-pinfo-steady-state-parameters) | `M_.params` not updated |
| [`pinfo-varobs-row`](DYNARE_BUGS.md#dynare-bug-pinfo-varobs-row) | only the first observed name |
| [`pinfo-near-singular`](DYNARE_BUGS.md#dynare-bug-pinfo-near-singular) | Dynare stops: badly conditioned matrix |
| [`pinfo-noprint`](DYNARE_BUGS.md#dynare-bug-pinfo-noprint) | Dynare stops: `noprint` |
| [`pinfo-nocorr`](DYNARE_BUGS.md#dynare-bug-pinfo-nocorr) | Dynare stops: `nocorr` |
