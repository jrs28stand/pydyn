# Heterogeneous agents (`heterogeneity_dimension`, `heterogeneity_solve`, ...)

An optional part of pydyn: the folder `pydyn/heterogeneity/`, imported only when a `.mod` file or your code uses it.  It ports Dynare 7.2's
`matlab/+heterogeneity` and the seven Fortran programs behind it (`mex/sources/heterogeneity`).  Nothing has to be built: the C parts are in
`pydyn/_ckernels/hank.c`, and a numpy version runs where no C compiler is found.

The method is that of Auclert, Bardóczy, Rognlie and Straub (2021), "Using the Sequence-Space Jacobian to Solve and Estimate
Heterogeneous-Agent Models": the steady state with its policies and its distribution on grids, then the linear response of the economy to
news about the aggregates, over a finite horizon.

## Use

```
heterogeneity_dimension households;
var(heterogeneity=households) c a;
varexo(heterogeneity=households) e;
var Y r w K;
varexo Z;
parameters L alpha beta delta eis Z_ss;

model(heterogeneity=households);
    c^(-1/eis) - beta*(1+r(+1))*c(+1)^(-1/eis) = 0 ⟂ a >= 0;
    (1+r)*a(-1) + w*e - c - a;
end;

model;
    (Z_ss+Z)*K(-1)^alpha*L^(1-alpha) - Y;
    alpha*(Z_ss+Z)*(K(-1)/L)^(alpha-1) - delta - r;
    (1-alpha)*(Z_ss+Z)*(K(-1)/L)^alpha - w;
    K - SUM(a);
end;

shocks; var Z; stderr 0.01; end;

heterogeneity_compute_steady_state(filename=guess);      // or heterogeneity_load_steady_state(filename=ss)
heterogeneity_solve(truncation_horizon=300);
heterogeneity_simulate(irf=40, periods=200) Y K r;
```

`guess.mat` holds the structure `steady_state` of the manual: grids, starting policies, the process of the individual shocks, aggregates,
parameters, and in `free_parameters` those to be calibrated.  MATLAB lines can build it (`rouwenhorst`, `logspace` and `kron` are there) and
hand it over with `variable=`.  In Python nested dicts of arrays do:

```python
import numpy as np, pydyn
from pydyn.heterogeneity import rouwenhorst

r = pydyn.dynare("ks.mod")                       # the model above with parameter values, without the commands
y, p, P = rouwenhorst(0.966, 0.5, 7, 1e-12, 100000)
grid = np.geomspace(0.25, 200.25, 500) - 0.25
cash = 1.01 * grid + 0.89 * y[:, None]           # one row per value of the shock, one column per grid point
ss = {"pol": {"grids": {"a": grid}, "values": {"a": 0.9 * cash, "c": 0.1 * cash}, "order": ["e", "a"]},
      "shocks": {"grids": {"e": y}, "Pi": {"e": P}},
      "agg": {"Y": 1.0, "r": 0.01, "w": 0.89, "K": 3.142857142857143},
      "free_parameters": {"beta": {"initial_guess": 0.98, "lower_bound": 0.97, "upper_bound": 0.99}}}
r.heterogeneity_compute_steady_state(ss, calibration_tolf=1e-4, time_iteration_verbosity=0)
r.heterogeneity_solve(truncation_horizon=300)
r.heterogeneity_simulate("Y", "K", irf=60)
r.oo_["irfs"]["K_Z"]
```

The keyword arguments are the options of the manual.  The results are where Dynare puts them: `oo_.heterogeneity.steady_state`,
`.dr.G.<variable>.<shock>` (the response at date t to news about date s), `.dr.J`, `.dr.J_ha`, `.dr.F`, `.dr.curlyYs`, `.dr.curlyDs`, `.mat`,
`.indices`, `.sizes`; `oo_.irfs`, `oo_.endo_simul`, `oo_.exo_simul`; `M_.heterogeneity`.  With `periods` and `values` in the `shocks` block,
`heterogeneity_simulate` computes the path after a known sequence of shocks.

In MATLAB lines `heterogeneity.load_steady_state`, `.compute_steady_state`, `.solve`, `.simulate`, `.simulate_irfs`,
`.simulate_stochastic_shocks`, `.simulate_news_shocks`, `.check_steady_state_input`, `.plot_irfs`, `.plot_simulation`, `rouwenhorst` and
`find_bracket_linear_weight` work with Dynare's arguments.

## Accuracy

Octave mode with Dynare's bugs reproduced (`octave_exact=True, replicate_dynare_bugs=True`) gives Dynare's results under Octave 8.4 bit for bit:
every field of `oo_`, `M_` and `options_.heterogeneity`, and the printed text.  This was checked on Dynare's tests `ks`, `ks_commands`,
`ks_steady_state`, `ks_steady_state_dense`, `ks_two_shocks`, `hank_1a`, `hank_1a_steady_state`, `analytical_rbc`, `analytical_rbc_2capital`, on
four of its six examples, on the two-asset model `hank_2a` with a horizon of 40, and on 28 small cases with every option that changes numbers.
Two exceptions: `rouwenhorst` with more than 30 points (the last digits; the first operation that differs is gfortran's library routine for
the product of two matrices, which fuses multiplications and additions), and what Dynare prints from memory it never set (No. 2 below).

The default mode differs by rounding: relative differences up to 1e-12 for the responses.  The numpy version agrees to 1e-6 for responses and to the
tolerance of the time iteration for policies.

Dynare could not check three files.  `hank_2a` with its horizon of 300 and the example with two assets run out of memory in Octave with 8 GB, and
their steady-state files do not finish in 15 minutes.  pydyn runs them; the steady states pass the checks in Dynare's files.

Independent checks: the responses of the Krusell-Smith model agree with those of the Python toolbox of Auclert and co-authors, which Dynare stores in
`ks.mat`, to 1e-4 of the largest response; the simulation of the one-asset HANK model agrees with the path stored in `hank_1a.mat` to 1e-5.

## Speed and memory

Seconds for the whole file on one core, Octave and pydyn's default mode:

| File | Octave | pydyn |
|---|---|---|
| `ks_commands` (3500 points, horizon 400) | 26 | 0.4 |
| `hank_1a` (3500 points, horizon 300) | 23 | 0.6 |
| `ks_steady_state` | 58 | 0.2 |
| `ks_two_shocks` | 77 | 0.3 |
| `hank_1a_steady_state` (two calibrated parameters) | 79 | 0.3 |
| `hank_2a` (two assets, 10,500 points, horizon 300) | out of memory | 3.9, 0.9 GB |
| `hank_2a_steady_state` | more than 900 | 4.5, 0.7 GB |

Octave mode repeats Dynare's dense solution of the stacked system: `hank_2a` then takes about two minutes and at least 2 GB.

## What stops, and what differs

| Feature | What happens |
|---|---|
| estimation, moments, identification, `stoch_simul`, `perfect_foresight_solver`, `steady`, optimal policy in such a model | Dynare's preprocessor stops; so does pydyn |
| more than one dimension of heterogeneity | the preprocessor stops |
| `parameters(heterogeneity=)`, external functions in the agents' equations | pydyn stops with a message; Dynare has no use for them yet |
| `shock_paths`, shocks dated with dates, `histval`, `endval`, `initval_series` with `heterogeneity_simulate` | stops |
| the fourth argument of `heterogeneity.solve` (responses given by the caller, for Dynare's own tests) | stops |
| `drop` of `heterogeneity_simulate` | accepted with a warning: no code of Dynare reads it; the path starts after `truncation_horizon - 1` earlier shocks |
| `shocks(heterogeneity=...)` | stored in `M_.heterogeneity.Sigma_e`; no command reads it, as in Dynare: the process of the shocks is in the steady-state structure |

The class `pydyn.Model` reads such a file, but the four commands belong to `pydyn.dynare`.

A model with a lag of an aggregate variable in the agents' equations only stops in Dynare (No. 1).  Define an auxiliary variable:
`rl = r(-1);` in the aggregate model and `rl` in the agents' equations.

## Places where Dynare 7.2 looks wrong

No ruling has been given on these.  **Both modes do as Dynare.**  All were reproduced under Octave 8.4.  The keys are in `AS_DYNARE` in
`pydyn/heterogeneity/bugs.py`; a key taken out of that set gives the corrected behaviour when `replicate_dynare_bugs` is off
(`tests/test_heterogeneity.py` runs every corrected path).

| No. | Key | Dynare 7.2 | Evidence | Proposal |
|---|---|---|---|---|
| 1 | `het_lagged_input_stops` | an aggregate variable with a lag in the agents' equations only stops `heterogeneity_solve` | `r(-1)` in the budget constraint: "index (0,_): subscripts must be ..."; with an auxiliary variable it runs | correct (same responses as with the auxiliary variable, 1e-11) |
| 2 | `het_time_iteration_unconverged` | policies that have not converged are accepted in silence; the report prints memory that was never set | `time_iteration_max_iter=5`: "Converged: false, Iterations: 32765, Residual norm (sup): 6.9e-310", and the results are used | stop |
| 3 | `het_nan_residuals_pass` | residuals that are NaN pass the check against `tolf` | a parameter without a value; Dynare's own test `ks_commands` never sets its parameters, and all its responses are NaN | stop |
| 4 | `het_irf_correlated_shocks` | responses use only the diagonal of the Cholesky factor of the covariance matrix: shocks correlated with the impulse stay at zero, unlike in `stoch_simul` | `corr Z, D = 0.5`: the response to Z is 0.01 times the column of Z | as `stoch_simul` |
| 5 | `het_news_last_shock_lost` | in a model with a lead, a known sequence of shocks loses its last period | Dynare's test `hank_1a` gives 50 periods and gets 49; one shock in period 1 stops with "Invalid simulation horizon" | correct |
| 6 | `het_irf_shocks_in_simulation` | `irf_shocks` also removes the other shocks from the random path | same seed, other path | correct |
| 7 | `het_dr_j_overwritten` | `oo_.heterogeneity.dr.J` keeps one date where a variable appears with several, and files the auxiliary equations under the last equation of the model | `0.3*Y(+1)+0.5*Y+0.2*Y(-1)`: only the lead is there.  Nothing reads the field | correct |
| 8 | `het_steady_state_operator` | `STEADY_STATE()` in the aggregate equations stops the load | "steady_state(1): out of bound 0" | correct |
| 9 | `het_d_grid_row` | grids given as rows stop the run when `d.grids` exists without that state | "operator *: nonconformant arguments" | correct |
| 10 | `het_top_of_grid_derivative` | with two states or more, the derivative with respect to a state whose choice is at the last grid point is lost (`compute_expected_dx`, `compute_curlyDs`); with one state, and in the time iteration, it is there | policy 2a on the grid {0, 1} x {0, 1}: slope 2 at a = 0.999 and 0 at a = 1.  It changes nothing in Dynare's examples, where no choice reaches the end | correct |

Errors of the manual and of messages, which pydyn repeats or leaves alone: the manual's example `heterogeneity_simulate(periods=40)` after known shocks
is refused by the code; `forward_tol` bounds the largest change, not the sum of the changes; the message about an unknown name in
`free_parameters` can name the wrong parameter.
