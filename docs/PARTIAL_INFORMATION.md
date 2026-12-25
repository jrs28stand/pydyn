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

## Accuracy

In Octave mode everything in `oo_` and in the two MAT-files is bit-identical with Dynare under Octave 8.4, on Dynare's four test files and on
the cases of `tests/test_partial_info.py`. In the default mode responses and moments agree to about 1e-8 relative to the size
of the largest response. The matrices `PI_ghx`, `PI_TT1`, `PI_nmat` are written in a basis of singular vectors, which is not unique: they agree
with Dynare's where the reference LAPACK is installed and may be entirely different elsewhere. `PI_gev` has arbitrary signs or phases, and only the
ratio of its columns means something.

The algorithm is right where it can be checked. Once the added measurement error below is out of the way, a model solved by hand with the scalar
Kalman filter agrees to 1e-10, and models with everything observed equal the ordinary solution to rounding. With Dynare's added error the
differences are about 1e-6 for shocks of size 1 and grow as shocks get smaller. The moments equal those computed from 1500 responses.

`options_.debug = true` in a MATLAB line stops Dynare here (it saves a variable that no longer exists); pydyn ignores the option with its usual
warning.

## Places where Dynare 7.2 looks wrong

No ruling has been given on these, so **both modes do as Dynare**. They are listed in `AS_DYNARE` in `pydyn/results_pinfo.py`; a key taken out
of that set gives the default mode the corrected behaviour, `replicate_dynare_bugs=True` keeps Dynare's.

| Key | Dynare 7.2 | Corrected |
|---|---|---|
| `added_measurement_error` | without measurement errors, one of variance 1e-6 is added to every variable, whatever the size of the shocks. With shocks of 0.1% (standard deviation 0.001) the responses of the hand-solved model are 20 to 40% wrong; in Dynare's own test `Partial_steady_state_model` (0.01) the output gap is 11% off. Scaling all shocks changes the shape of the responses | variances in units of the model's own, added error 1e-10 of each variable's variance |
| `measurement_error_size` | `M_.H` (one row per observed variable) is added to a matrix with one row per endogenous variable: `nonconformant arguments` unless all are observed; with one observed variable its variance goes to every element | placed in the rows of the observed variables |
| `responses_without_measurement_error` | the moments use `M_.H`, the responses do not | both do |
| `responses_correlated_shocks` | with correlated shocks the impulse is the diagonal of `Sigma_e^0.5` and the other shocks stay at zero, which is neither the Cholesky impulse of `stoch_simul` nor one standard deviation | Cholesky column |
| `loglinear_not_applied` | `loglinear` logs `oo_.steady_state` and leaves the responses and moments in levels | log deviations |
| `unit_roots_finite_moments` | variables with a unit root get finite variances and correlations | NaN, as in `stoch_simul` |
| `explosive_called_indeterminacy` | too many unstable roots are reported as indeterminacy (info 4) | info 3, no stable equilibrium |
| `steady_state_params_lost` | parameters that the steady-state file sets are used in the solution but do not reach `M_.params` | they do |
| `singular_A22_goes_on` | the filter divides by the block `A22` of the reduced form. In some ordinary models it is singular (an equation gives the expectation of a forward-looking variable without any forward-looking variable of today, or many leads: `AIM/fs2000x10L9_L`). Dynare then returns rounding errors, of any size, with at most the warning `matrix singular to machine precision`, or stops with `nonconformant arguments` | an error; the ordinary solution if everything is observed. pydyn warns already |
| `near_singular_loops` | a badly conditioned matrix (`rcond` below 1e-8) that `rank` calls regular is reduced 100 times without change, then `'UAVinv' undefined`, though the model has a solution | it is inverted |
| `row_of_names_first_only` | after a MATLAB line `options_.varobs = {'s','w'}` (a row) only the first name counts as observed; the table printed lists both | all names count |
| `noprint_stops` | `noprint` stops: `'PCL_varobs' undefined` | goes on |
| `nocorr_stops` | `nocorr` stops unless `ar = 0`: `'DELTA' undefined` | goes on |
