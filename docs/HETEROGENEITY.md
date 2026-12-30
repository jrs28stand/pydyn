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

Apart from the bugs below, the default mode differs by rounding: relative differences up to 1e-12 for the responses.  The numpy version agrees to 1e-6 for responses and to the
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

The time iteration of the steady state uses all cores for grids of 4,000 points and more (`PYDYN_PARALLEL=0`: one core); every grid point is
independent of the others, so the results are the same bits.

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

A model with a lag of an aggregate variable in the agents' equations only stops in Dynare (No. 1); pydyn solves it.  To run the file in Dynare
too, define an auxiliary variable: `rl = r(-1);` in the aggregate model and `rl` in the agents' equations.

**Correlated shocks.** The response to a shock is that of `stoch_simul`: the column of the Cholesky factor, so it depends on the order of
declaration.  `options_.irf_shock_alone = true;` (Python: `heterogeneity_simulate(irf_shock_alone=True)`; pydyn's own, off by default) gives
each shock alone at its full standard deviation instead, whatever the order.

## Dynare's bugs

pydyn corrects these and warns when a run reaches one; `replicate_dynare_bugs=True` gives Dynare's result. All were reproduced
under Octave 8.4.

| No. | bug | Dynare 7.2 | pydyn |
|---|---|---|---|
| 1 | [`het-lagged-input-stops`](DYNARE_BUGS.md#dynare-bug-het-lagged-input-stops) | an aggregate variable with a lag in the agents' equations only stops `heterogeneity_solve` | solved (as with an auxiliary variable) |
| 2 | [`het-time-iteration-unconverged`](DYNARE_BUGS.md#dynare-bug-het-time-iteration-unconverged) | policies that have not converged are accepted | stops |
| 3 | [`het-nan-residuals-pass`](DYNARE_BUGS.md#dynare-bug-het-nan-residuals-pass) | NaN residuals pass the check against `tolf` | stops |
| 4 | [`het-irf-correlated-shocks`](DYNARE_BUGS.md#dynare-bug-het-irf-correlated-shocks) | correlated shocks stay at zero in the responses | as `stoch_simul`; `irf_shock_alone` for each shock alone |
| 5 | [`het-news-last-shock-lost`](DYNARE_BUGS.md#dynare-bug-het-news-last-shock-lost) | a known sequence of shocks in a model with a lead loses its last period | all periods |
| 6 | [`het-irf-shocks-in-simulation`](DYNARE_BUGS.md#dynare-bug-het-irf-shocks-in-simulation) | `irf_shocks` also removes the other shocks from the random path | all shocks |
| 7 | [`het-dr-j-overwritten`](DYNARE_BUGS.md#dynare-bug-het-dr-j-overwritten) | `dr.J` keeps one date for each variable | every date |
| 8 | [`het-steady-state-operator`](DYNARE_BUGS.md#dynare-bug-het-steady-state-operator) | `STEADY_STATE()` stops the load | runs |
| 9 | [`het-d-grid-row`](DYNARE_BUGS.md#dynare-bug-het-d-grid-row) | grids given as rows can stop the run | runs |
| 10 | [`het-top-of-grid-derivative`](DYNARE_BUGS.md#dynare-bug-het-top-of-grid-derivative) | two states or more: no derivative where a choice is at the last grid point | the derivative |

Errors of the manual and of messages, which pydyn repeats or leaves alone: the manual's example `heterogeneity_simulate(periods=40)` after known shocks
is refused by the code; `forward_tol` bounds the largest change, not the sum of the changes; the message about an unknown name in
`free_parameters` can name the wrong parameter.
