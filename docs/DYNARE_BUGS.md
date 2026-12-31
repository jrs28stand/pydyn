# Dynare bugs pydyn corrects

Where Dynare 7.2 has a known bug, pydyn gives the corrected result by default; `pydyn.dynare(..., replicate_dynare_bugs=True)`
(or the function-level argument named in the subsection, e.g. `pydyn.smoother.smooth(..., replicate_dynare_bugs=True)`) reproduces
Dynare's output instead. The acceptance runner uses the flag. Each bug has a subsection below with a stable anchor
(`#dynare-bug-<id>`); the module `pydyn/dynare_bugs.py` holds the registry.

**The warning.** Whenever a run reaches one of these bugs (the buggy and the corrected paths differ for the input at hand, not merely
because the function was called), pydyn emits a `pydyn.DynareBugWarning` (a `UserWarning`) that names the bug, links to its subsection,
and says which behaviour the run uses (the corrected default, or Dynare's with `replicate_dynare_bugs=True`) and how to get the other.
It is emitted at most once per bug per `pydyn.dynare()` run (or per top-level call of a function such as `pydyn.smoother.smooth`). To silence
it:

```python
import warnings, pydyn
warnings.filterwarnings("ignore", category=pydyn.DynareBugWarning)
```

<a id="dynare-bug-smoother-multivariate-diffuse"></a>
## Multivariate diffuse smoother (`smoother-multivariate-diffuse`)

`kalman_algo=3`, when a period in the diffuse phase has no observation or a zero `F_inf`: Dynare drops terms of the backward recursion
(it leaves `aK` at zero for an unobserved period, takes `Lstar = 0` and `atilde = 0` for a skipped period, has `- Lstar' * r0` and `T'` twice in
the `N_2` recursion), so its output breaks the transition equation and differs from its own univariate smoother. pydyn uses the textbook
recursion (equal to Dynare's `kalman_algo=4`). Reproduce Dynare with `replicate_dynare_bugs=True` (or `pydyn.smoother.smooth(..., replicate_dynare_bugs=True)`).

<a id="dynare-bug-smoother-univariate-uncertainty"></a>
## Univariate diffuse smoother, state uncertainty (`smoother-univariate-uncertainty`)

With `smoothed_state_uncertainty`, in the diffuse phase of the univariate smoother (`kalman_algo=2`/`4`), an observation with `F_inf = 0` and
`F_star > 0` updates `N_0` but Dynare keeps `N_1` fixed, so the smoothed variance of the diffuse-phase states is wrong. pydyn updates
`N_1 = N_1 L`; `replicate_dynare_bugs=True` keeps Dynare's value. **To be confirmed:** Dynare's source
(`missing_DiffuseKalmanSmootherH3_Z.m`) comments this step as "propagate N_0 and keep N_1 and N_2 fixed", i.e. it is deliberate there;
pydyn's update keeps `N_1` consistent with the `r_0` recursion of the same step. Whether Dynare's choice is a bug or a valid
reading of Koopman–Durbin (2000) has not yet been checked against the paper.

<a id="dynare-bug-filter-initial-state"></a>
## `filter_initial_state` (`filter-initial-state`)

Dynare centres the smoothed period-0 state on `T a` instead of the prescribed `a` (later periods unaffected); the same holds in the diffuse
phase, where Dynare applies `T` once more to the prescribed state. pydyn centres on `a`; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-forecast-hpd-bands-trend"></a>
## Forecast bands without the trend (`forecast-hpd-bands-trend`)

After estimation, `forecasts.run(..., 'smoother', ...)` adds the `observation_trends` trend (moved to the forecast periods) and, with
`prefilter`, the data mean to `oo_.forecast.Mean` of the observed variables, but not to `HPDinf`/`HPDsup` (or their `_ME` versions), so
the bands sit around the untrended forecast and need not contain the mean. pydyn shifts the bands by the same amount; with
`replicate_dynare_bugs=True` (in `pydyn.dynare` or `pydyn.forecast.forecast_at`) it leaves them where Dynare does. The warning fires only
when a trend or prefilter mean is added. JDyn found the same and treats it the same way (3 Dec).

<a id="dynare-bug-backward-initial-guess-redraw"></a>
## Redrawing a guess that cannot be evaluated (`backward-initial-guess-redraw`)

With `solve_randomize_initial_guess` (on by default), when the residuals or the Jacobian at the starting guess are NaN, Inf or complex,
`dynare_solve.m` redraws part of the guess at random. Both its comments (lines 53 and 82) say the entries "with default initial guess
values" (0) are redrawn, and the all-zero branch redraws everything; the code takes `idx = find(x)`, the non-zero entries (NaN included).
It therefore throws away the user's starting values and keeps the zeros, which usually cause the failure (`log(0)`, division by 0);
almost certainly `find(x)` written for `find(~x)`. pydyn redraws the zero entries and any non-finite ones (a NaN entry could not be
repaired otherwise), or every entry when there are neither; `replicate_dynare_bugs=True` reproduces `find(x)`. This reaches every
`dynare_solve` call: steady states, backward models, block and perfect-foresight solves, the Ramsey steady state. The warning fires only
when the two rules pick different entries. Found by JDyn (3 Dec), same id.

<a id="dynare-bug-slice-init-state-missing-ys0"></a>
## Slice sampler with estimated initial states: `ys0` missing in one call (`slice-init-state-missing-ys0`)

With `estimate_initial_states_endogenous_prior`, `slice_sampler.m` calls `set_init_state(theta0, ys0, ...)` after every trial point, except
in the branch that sets the left end of the interval after more than 30 evaluations (`set_init_state(theta0, varargin{3:end})`): the
arguments are shifted by one, so Octave stops with an error. pydyn passes `ys0` there; `replicate_dynare_bugs=True` stops as Dynare does.
Found in the port of the option (8 Dec; not reached by `estimation/slice/fs2000_estimate_initial_states`).

<a id="dynare-bug-slice-prior-draws-rejection-theta"></a>
## Slice sampler, `use_prior_draws` with `fast_likelihood_evaluation_for_rejection` (`slice-prior-draws-rejection-theta`)

`slice_sampler.m` (line 146, the `use_prior_draws` loop) evaluates `rejection_objective_function(objective_function, theta, Z1-rejection_penalty, ...)`
with the current point `theta`, where the branch without the fast rejection evaluates the prior draw `candidate`; the draw is then kept
(`best_candidate = candidate`) on the strength of the current point's posterior. pydyn evaluates the candidate; `replicate_dynare_bugs=True`
evaluates the current point as Dynare does. Found in the port of the estimated initial states (16 Dec; JDyn, same id). With estimated initial
states `use_prior_draws` is refused (Dynare never finishes there), so this applies to models without them.

<a id="dynare-bug-draw-init-state-loglinear-rw-center"></a>
## `draw_init_state_from_smoother` under `loglinear` (`draw-init-state-loglinear-rw-center`)

After an accepted draw, `draw_init_state_from_smoother.m` (line 314) sets the random-walk centre `alphahat0 = store_endo_initial_state.values -
dr.ys` with no `loglinear` branch, while lines 216-220 (and `update_parameters_filter_initial_state`) treat `alphahat0` as a log deviation
under `loglinear`: the next proposals are centred on `exp(level deviation)` times the steady state. pydyn's corrected draw
([`init-state-draw-no-proposal-density`](#dynare-bug-init-state-draw-no-proposal-density)) has no such centre and works in log deviations;
`replicate_dynare_bugs=True` uses Dynare's level deviation. Found in the port of the option (16 Dec; JDyn, same id).

<a id="dynare-bug-init-state-draw-no-proposal-density"></a>
## Drawing the initial states from the smoother (`init-state-draw-no-proposal-density`)

With `estimate_initial_states_endogenous_prior`, `draw_init_state_from_smoother.m` (the default way) proposes initial states from the smoother's normal
distribution `N(m, V)`, independently of the current ones, and accepts them with the ratio of the posteriors alone. The ratio of the proposal densities is missing, and
the function stops after five acceptances instead of a fixed number of proposals. In a linear model `N(m, V)` already is the right distribution; Dynare's draws
have about 0.76 of its standard deviation. The manual promises "exactly the same" results as the usual approach there.

**pydyn's draw** (`InitStates._draw_exact`) leaves the posterior of the initial states given the other parameters invariant. It makes a fixed number of
Metropolis-Hastings steps: six where Dynare asks for five acceptances (`slice_sampler.m`, after each iteration), two where it asks for one (after a slice step
that `set_init_state` had to project, also in `rotated_slice_sampler.m`). They alternate between a random walk and an independence proposal from `N(m, V)`,
and the last one is independent. Branch by branch:

- *Independence steps* are accepted with `p(x') q(x) / (p(x) q(x'))`. In a linear model this is 1: every one is accepted and the draw is an independent draw from the exact
  distribution.
- *Switch to a random walk.* Dynare switches once it has found a state better than the smoother's mean, so the kind of proposal depends on the chain's own past. Here the random-walk
  steps have fixed places; their covariance is the smoother's or the prior's, each at three sizes, drawn at random. They are symmetric, so the posterior ratio is right.
- *Shrinking the variance* after 20 rejections depends on those rejections and cannot be corrected cheaply: removed. The small random-walk steps do its work.
- *Bounds.* An independence proposal is redrawn up to 10 times until it is inside the bounds. That multiplies its density by a number that does not depend on
  the current states, so the ratio stands. A random-walk proposal outside counts as rejected. Nothing is moved to the bounds.
- *States tied by exact relations* (singular covariance): proposals and densities are in the coordinates of the unconditional covariance's
  eigenvectors above `set_init_state`'s tolerances. Every proposal then satisfies the relations and `set_init_state` has nothing to project.
  A combination that the data nearly reveal keeps a small positive proposal variance.
- *`loglinear`*: everything is in log deviations, the variable of the prior and the smoother. `draw-init-state-loglinear-rw-center` no longer arises.
- *OccBin*: the smoother's distribution is an approximation, and the draw is exact all the same, since the proposal does not depend on the current states. Dynare
  chooses between the OccBin and the linear smoother by comparing with the posterior at the current states; pydyn uses the
  OccBin smoother whenever the likelihood without the estimated initial states exists and the smoother works.
- *`fast_likelihood_evaluation_for_rejection`*: the threshold includes the density ratio. This is the one inexact branch: the filter's bound of the
  likelihood is not a strict one while a constraint binds. Dynare's margin of 10 log points makes a wrong rejection very unlikely.
- The first point of a chain (`init = true`) is a single draw without acceptance, as in Dynare. `+occbin/+ppf/mcmc_draws.m` does not use this function.

**Checks** (`tests/test_init_state_draw.py`): linear, singular and `loglinear` models against the exact distribution; a
lower-bound model against a grid (standard deviations within 1%; the rotated slice within 2%; Dynare 0.78 to 0.80). Outside the tests, 6000 draws of all parameters
of the three models agreed with the usual estimation followed by draws from the smoother.
Likelihood evaluations per draw: 6 (OccBin 7); Dynare 8.5 (9.8) in the same examples. `replicate_dynare_bugs=True` gives Dynare's draws. Ruling of 29 December.

<a id="dynare-bug-smoother-redux-zero-variances"></a>
## Variances with `smoother_redux` (`smoother-redux-zero-variances`)

With `smoother_redux`, `DsgeSmoother.m` smooths the states and the observed variables only and rebuilds the others from them, but leaves some of
their variances and covariances at zero: with OccBin all of them (`oo_.Smoother.Variance`, the variances several steps ahead, `State_uncertainty`, `Init_State_uncertainty`),
without OccBin those of variables that depend on lagged states the current ones do not determine. The smoothed, updated and filtered values are right. pydyn gives the variances of the smoother over all variables, cross-covariances
included. They equal Dynare's without `smoother_redux` to rounding (Octave 8.4: one and two constraints, missing data, measurement errors), and the one-step variances equal those computed from the
states with the rules of each period's regime (`tests/test_smoother_redux_variances.py`). `replicate_dynare_bugs=True` keeps the zeros. Ruling of 29 December.

<a id="dynare-bug-redux-heteroskedastic"></a>
## `smoother_redux` with `heteroskedastic_filter` (`redux-heteroskedastic`)

Without OccBin, the rebuilt variables take the shock variances of the first period in every period: their updated values (multivariate smoother) and their
smoothed uncertainty, also that of the initial state. Their variances several steps ahead stay at zero. pydyn gives the results of the smoother over all variables,
which uses the variances of period t+1 for every step ahead from period t (as Dynare; not a bug, ruling of 29 December). `Init_State` of the rebuilt
variables is their steady state, as Dynare's with `smoother_redux` in general. `replicate_dynare_bugs=True` gives Dynare's numbers (Octave 8.4, `tests/data/redux_heteroskedastic`), and stops
where Dynare does (correlated measurement errors in the univariate smoother); after a diffuse phase they are not ported and pydyn says so. When the first period's variances are not the usual ones, the smoothed values
and the one-step variances of period 1 also differ: the smoother over all variables starts from the unconditional covariance with the usual variances.

<a id="dynare-bug-redux-updated-after-missing-period"></a>
## Updated values after a period without data, `smoother_redux` (`redux-updated-after-missing-period`)

With `smoother_redux`, the updated value of a variable that depends on lagged states only needs the state of period t-1 given the data up to t. For a
period t-1 without any observation, `missing_DiffuseKalmanSmootherH1_Z.m` takes `L(:,:,t)` in that step where its own comment (and the branch below it) ask for the matrix of
period t-1, `L(:,:,st)`. The updated values of these variables in period t are wrong; Dynare's smoother without `smoother_redux` gives the right ones. The univariate and the OccBin
smoothers are not affected. pydyn gives the right values; `replicate_dynare_bugs=True` gives Dynare's (Octave 8.4, `tests/test_smoother_redux_variances.py`). Ruling of 29 December.

<a id="dynare-bug-slice-initial-states-fixed-values"></a>
## Slice samplers with initial states tied by exact relations (`slice-initial-states-fixed-values`)

With `estimate_initial_states_endogenous_prior`, `slice_sampler.m` and `rotated_slice_sampler.m` hold the *values* of the initial states fixed while a parameter moves.
That is right when the states can vary freely. When some are exact functions of others (`s = y - x + k`, `w = c*y`; the states' unconditional covariance is singular), the relation can move with the
parameter. `set_init_state.m` is meant to restore it, but it measures the states against the steady state of the old parameters: if only the constant `k` moves,
it sees nothing, and points are evaluated whose states contradict the model. Where it does act, it moves some states as a function of the parameter without the
Jacobian of that change of variables. In `s = y - x + k` the posterior mean of `k` was 0.972 (standard deviation 0.134), where the usual estimation gives 0.943 (0.144; simulation
error 0.002). The rotated slice can also look for ever for an acceptable point.

**pydyn's step.** The initial states in deviations from the steady state (in logs under `loglinear`) are written `a = P^(1/2) c`, with `P` their unconditional covariance at the
parameters and `c` standard normal a priori. `c` is held fixed while the parameter moves.

- *No Jacobian.* `(parameters, c)` is a parametrisation in which the prior of `c` does not depend on the parameters. The target of the step is the likelihood times the prior of
  the parameters, that is, the log posterior minus the log prior density of the states.
- *The relations hold at every trial point*, also when the space of possible states, or its dimension, moves with the parameters. If only the steady state moves, this
  is the same as holding the deviations fixed.
- The components of `c` that do not enter `a` are drawn from their normal distribution at the start of each step.
- *Bounds.* A trial point with an initial state outside its bounds has density zero.
- The draw of the states after a projected step is no longer needed; the one at the end of the iteration stays.

**Models without such relations keep their draws.** Holding values fixed is then a shift of the deviations (of their logs under `loglinear`), with Jacobian one, so
Dynare's step is exact. If the covariance becomes singular only in part of the parameter space, the new step is used from the first time the chain is there at the start of a step.

**Checks** (`tests/test_slice_tied_states.py`): both samplers against the exact posterior on a grid, for a relation with an estimated constant, one with an estimated coefficient, and the latter
under `loglinear`. Outside the tests, all parameters together against the usual estimation. `replicate_dynare_bugs=True` gives Dynare's steps. Ruling of 29 December.

<a id="dynare-bug-slice-loglinear-initial-states-in-levels"></a>
## `draw_init_state_with_rotated_slice` under `loglinear` (`slice-loglinear-initial-states-in-levels`)

`slice_sampler.m` draws the initial states with the rotated slice along the eigenvectors of their unconditional covariance. Under `loglinear` that covariance, and the
states' density in the posterior, are those of the logs, but the estimated initial states are levels and `rotated_slice_sampler.m` moves the levels. The
density then lacks a Jacobian: the posterior means of the logs are too high by about one variance (0.510 and -0.105 for 0.502 and -0.115 in a small model). Steps and bounds are in the
wrong units, and states tied by exact relations leave them. pydyn moves the logs along the same eigenvectors, with the same steps and bounds: no Jacobian, and the relations hold,
as in the parameter steps of [`slice-initial-states-fixed-values`](#dynare-bug-slice-initial-states-fixed-values). The same holds with several modes. The default draw
(`draw_init_state_from_smoother`) is not affected. Checked against the exact distribution, free and tied states (`tests/test_slice_loglinear_states.py`).
`replicate_dynare_bugs=True` moves the levels. Ruling of 29 December.

<a id="dynare-bug-hssmc-final-resampling-log-posterior"></a>
## Last resampling of `hssmc` (`hssmc-final-resampling-log-posterior`)

If the last stage of `hssmc.m` did not resample, the particles are resampled once more at the end (lines 108 to 111), but their log posteriors and log likelihoods are not, unlike in the
resampling within the stages (lines 83 to 86). They then belong to other particles. Affected: the posterior mode after the sampler and in `hssmc_mode.mat`
(`compute_posterior_covariance_matrix.m` takes the particle at the position of the highest value) and the log posteriors of subdraws (`get_posterior_subsample.m`). Not affected: the particles, their mean and
covariance, and the marginal data density. The last file also holds the weights from before the resampling, next to particles already resampled with them; nothing in Dynare reads them. pydyn resamples all
three and sets the weights to 1/N. `replicate_dynare_bugs=True` leaves them as Dynare does. `tests/test_hssmc_final_resampling.py`. Ruling of 29 December.

<a id="dynare-bug-mode-hessian-init-states"></a>
## Hessian at the mode with estimated initial states (`mode-hessian-init-states`)

`dynare_estimation_1.m` (line 288) reshapes the numerical Hessian at the mode with `nx = nvx+nvn+ncx+ncn+nsx+np` (line 153), which does not count
the estimated initial states (`estim_params_.nendoinit`): with `estimate_initial_states_endogenous_prior` every `mode_compute > 0` with a Hessian
stops with "reshape: can't reshape 1xN^2 array to nx x nx array". pydyn computes the Hessian over all the estimated parameters, initial states
included; `replicate_dynare_bugs=True` stops with Dynare's message. Found in the port of the option (16 Dec; JDyn, same id).

<a id="dynare-bug-initval-file-nobs-caller"></a>
## `initval_file(nobs=...)` (`initval-file-nobs-caller`, noted only)

The driver calls `histvalf_initvalf('INITVALF', M_, options_initvalf)`; the branches of `histvalf_initvalf.m` that use `nobs` assert that the caller is `'INITVAL'`, so Dynare
stops with "assert (strcmp (caller, 'INITVAL')) failed" whatever the file holds. pydyn reads `nobs` observations from `first_obs` (or up to `last_obs`), in both modes.

<a id="dynare-bug-occbin-inversion-smoother-ml"></a>
## Smoother of OccBin's inversion filter with parameters without a prior (`occbin-inversion-smoother-ml`, noted only)

With `smoother_inversion_filter` and an `estimated_params` block without priors, `calib_smoother` stops with "prior_bounds: unknown distribution shape (index 1, type 0)":
`evaluate_smoother.m` (line 106) passes `prior_bounds(bayestopt_, options_.prior_trunc)` whether or not there are priors. pydyn runs the smoother in both modes.
<a id="dynare-bug-k-order-zero-exogenous"></a>
## k-order solver: derivatives at zero exogenous variables (`k-order-zero-exogenous`)

The MEX files `k_order_perturbation` and `k_order_welfare` (order 3 and above, `k_order_solver`) take the derivatives of the dynamic model at zero exogenous
variables, `dyn_first_order_solver.m` and `dyn_second_order_solver.m` at their steady state. With `y = x*exp(a)*k(-1)^alpha` and `x` at 1.2 the order-2 rules of the
two solvers differ, and Dynare's order-3 rules have a zero response to `k(-1)`. pydyn takes the steady state: its rules are those Dynare gives for the same model
written with `1.2 + xx`, `xx` a shock of mean 0 (`tests/data/review/solution/b_zx1`, `b_zx2`). `replicate_dynare_bugs=True` takes zero. The warning fires only
where the derivatives depend on the exogenous values.

<a id="dynare-bug-forecast-exo-det-order2-rows"></a>
## `forecast` with `varexo_det` at order 2 (`forecast-exo-det-order2-rows`)

`simult_varexo_det.m` selects the variables of the list (`y_ = y_(ivar,:)`) at order 1 only; at order 2 it returns all of them, and `forecasts.run` reads the rows
1, 2, ... as the variables of the list. `forecast c k;` stores the paths of the first two declared variables in `oo_.forecast.Mean.c` and `.k`; the bands are right.
pydyn stores the right paths; `replicate_dynare_bugs=True` reproduces Dynare's.

<a id="dynare-bug-simulated-moments-me-columns"></a>
## Simulated variance decomposition with measurement error (`simulated-moments-me-columns`)

`disp_moments.m` tests `if ~all(M_.H==0)`; `M_.H` is a matrix, so the test holds only if every observed variable has a measurement error. With a measurement error on
some of them `oo_.variance_decomposition_ME` is missing (and its random numbers are not drawn). `disp_th_moments.m` tests `diag(M_.H)`. pydyn computes it;
`replicate_dynare_bugs=True` leaves it out.

<a id="dynare-bug-loglinear-korder-aux-nan"></a>
## `loglinear` with `k_order_solver` (`loglinear-korder-aux-nan`)

`k_order_pert.m` divides the rows of `ghx` and `ghu` by the steady state of every variable, the auxiliary variables of exogenous leads and lags included, which stay in
levels (`stoch_simul.m`, `dr1.m`): NaN or Inf in the rules and all moments where that steady state is zero. pydyn leaves these variables in levels, as the default solver
does; `replicate_dynare_bugs=True` reproduces Dynare's rules.

<a id="dynare-bug-loglinear-flag-not-cleared"></a>
## `stoch_simul` after `stoch_simul(loglinear)` (`loglinear-flag-not-cleared`)

`stoch_simul.m` restores its options at the end from a copy that keeps `options_.logged_steady_state = 1`, and `steady.m` does not reset the flag, although both put
levels in `oo_.steady_state`. The next `stoch_simul` "undoes" the logs of levels: `oo_.steady_state` becomes `exp(28.3)` for a capital stock of 28.3, which is also the
starting point of the next steady state. pydyn clears the flag; `replicate_dynare_bugs=True` reproduces Dynare.

The undoing itself takes `exp` of every variable, although the auxiliary variables of exogenous leads and lags are never logged: after two `loglinear` commands the one
of a lagged `z` with steady state 1 is 2.718. pydyn takes `exp` of the logged variables only; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-stale-sigma-e-diagonal"></a>
## Conditional variance decomposition after a change of `M_.Sigma_e` (`stale-sigma-e-diagonal`)

`conditional_variance_decomposition.m` goes by `M_.sigma_e_is_diagonal`, which only `shocks` blocks and `estimation` set. After `M_.Sigma_e(1,2) = ...;` the covariance is
ignored. pydyn looks at the matrix; `replicate_dynare_bugs=True` goes by the flag.

<a id="dynare-bug-planner-welfare-filtered"></a>
## Planner objective after a filtered `stoch_simul` (`planner-welfare-filtered`)

`evaluate_planner_objective.m` computes the unconditional welfare from the variances `disp_th_moments` returns, which are those of the filtered variables if
`hp_filter` or `bandpass_filter` was given to an earlier `stoch_simul` (for a nonlinear model at order 2 it stops: "Theoretical filtered moments not implemented above 1st
order"). pydyn uses the unfiltered variances; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-logarithmic-reduction-unchecked"></a>
## `dr=logarithmic_reduction` without a solution (`logarithmic-reduction-unchecked`)

`dyn_first_order_solver.m` calls the `logarithmic_reduction` MEX file without its residual check. Where the iteration stops at a matrix that does not solve the matrix
equation (a singular matrix of current coefficients is enough, although the model has a solution), Dynare returns wrong decision rules without an error. pydyn checks the
residual and stops (info 413); use the default solver. `replicate_dynare_bugs=True` returns what Dynare returns.

<a id="dynare-bug-observation-trends-not-reset"></a>
## Two `observation_trends` blocks (`observation-trends-not-reset`)

The driver line for a block empties `options_.trend_coeff`, not `options_.trend_coeffs` (a typo in `ComputingTasks.cc`), so a second block adds to the first: a variable
that only the earlier block lists keeps its trend. In pydyn the last block counts; `replicate_dynare_bugs=True` adds the blocks up as Dynare does.

<a id="dynare-bug-raftery-lewis-last-file"></a>
## Raftery-Lewis diagnostic of a chain in several files (`raftery-lewis-last-file`)

`mcmc_diagnostics.m` passes to `raftery_lewis` the draws it loaded last: with a chain in several files (`options_.MaxNumberOfBytes`), those of the last file only. pydyn
uses the whole chain; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-cvd-unsorted-periods"></a>
## Conditional variance decomposition with unsorted periods (`cvd-unsorted-periods`)

`conditional_variance_decomposition.m` waits for the periods in the order given, so from the first one that is not larger than the one before it nothing is filled:
`[8,1,4]` gives period 8 and NaN for 1 and 4, `[4,4,8]` gives 4 once. With a measurement error the unfilled entries are 0 for the shocks and 1 for the error. The
posterior and prior moments use the same function. pydyn computes every period, in the order asked; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-homotopy-mode-persists"></a>
## A plain `steady` after `steady(homotopy_mode=...)` (`homotopy-mode-persists`)

`steady` never resets `options_.homotopy_mode`, so every later `steady;` walks the homotopy again and overwrites a parameter or exogenous value set in between with the
final value of `homotopy_setup`. In pydyn a plain `steady;` uses the present values; `replicate_dynare_bugs=True` repeats the homotopy as Dynare does.

<a id="dynare-bug-change-type-parameter-value"></a>
## A parameter's value given before `change_type` (`change-type-parameter-value`)

In `parameters r t q; t=0.4; change_type(var) t;` the driver writes `M_.params(k) = 0.4` with `k` the number of `t` among its new type, here the second endogenous
variable: the second parameter is overwritten, silently. pydyn only defines the workspace variable `t`; `replicate_dynare_bugs=True` overwrites the parameter too.
No warning where the parameter is set again before anything reads it.
Where the variable's new number exceeds the number of parameters, Dynare lengthens `M_.params`; pydyn does not.

<a id="dynare-bug-ivf-shock-mapping-names"></a>
## Smoothed shocks of OccBin's inversion filter with a permuted mapping (`ivf-shock-mapping-names`)

The filtered shocks are in the order of `IVF_shock_observable_mapping`; `IVF_posterior.m` stores them in declaration order, so with `[3 2]` shocks 2 and 3 appear under
each other's names in `oo_.SmoothedShocks`. pydyn gives each shock its own series; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-added-measurement-error"></a>
## The added measurement error under partial information (`pinfo-added-measurement-error`)

When a model declares no measurement error, Dynare adds one of variance 1e-6 to every variable, whatever the size of the shocks. With shocks of 0.1% the responses
of a model solved by hand are 20 to 40% off; in Dynare's own test `Partial_steady_state_model` the output gap is 11% off. pydyn adds **none** and says so once
per run. Observed variables that carry no information of their own (copies, combinations, constants, what is already known) are left out of the inversion.

To add one, give its **variance** (default 0): `partial_information_measurement_error` is pydyn's own option, a scalar or one number for each name of `varobs`,
added to the observed variables that declare no measurement error.

```
options_.partial_information_measurement_error = 1e-6;            // in the .mod file, a line before stoch_simul
```
```python
res.stoch_simul(["pi"], partial_information=True, partial_information_measurement_error=1e-6)
```

Like any field of `options_` it keeps its value for later commands. `replicate_dynare_bugs=True` adds Dynare's 1e-6 to every variable where the model has no measurement
error; a value you set is used in both modes.

<a id="dynare-bug-pinfo-singular-block"></a>
## A singular block in the partial information filter (`pinfo-singular-block`)

The filter divides by the block `A22` of the reduced form (how expectations of the forward-looking variables depend on those variables today). It is singular in some ordinary
models, and Dynare then returns rounding errors of any size (responses of 1e21 where the true ones are 1). pydyn stops with a clear error, or gives the ordinary solution
where every variable is observed without error. `replicate_dynare_bugs=True` divides.

<a id="dynare-bug-pinfo-responses-correlated-shocks"></a>
## Correlated shocks under partial information (`pinfo-responses-correlated-shocks`)

The impulse is the diagonal of `Sigma_e^0.5` with the other shocks at zero: neither one standard deviation nor the Cholesky impulse of `stoch_simul` (0.989 for 1 in a test).
pydyn takes the column of the Cholesky factor; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-loglinear"></a>
## `loglinear` under partial information (`pinfo-loglinear`)

Dynare logs `oo_.steady_state` and leaves responses and moments in levels (the response of capital in a test is off by a factor of 28). pydyn gives log deviations;
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-measurement-error-rows"></a>
## Measurement errors in the wrong places (`pinfo-measurement-error-rows`)

`M_.H` has one row for each observed variable and is added to a matrix with one row for each endogenous variable: `nonconformant arguments` unless every variable is observed,
and with one observed variable its variance goes to every element. pydyn puts it in the observed variables' rows; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-responses-no-measurement-error"></a>
## Responses without the measurement errors (`pinfo-responses-no-measurement-error`)

The moments use the measurement errors, the responses do not. pydyn uses them in both; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-unit-root-moments"></a>
## Moments of unit root variables under partial information (`pinfo-unit-root-moments`)

Variables with a unit root get finite variances and correlations. pydyn gives NaN, as `stoch_simul` does; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-explosive-info"></a>
## No stable solution reported as indeterminacy (`pinfo-explosive-info`)

Every failure of the Blanchard-Kahn conditions is reported as indeterminacy (info 4). With too many unstable roots pydyn reports info 3, no stable equilibrium;
`replicate_dynare_bugs=True` reports 4.

<a id="dynare-bug-pinfo-steady-state-parameters"></a>
## Parameters of the steady state file under partial information (`pinfo-steady-state-parameters`)

Parameters that the steady state file sets are used in the solution but not stored in `M_.params`. pydyn stores them; `replicate_dynare_bugs=True` does not.

<a id="dynare-bug-pinfo-varobs-row"></a>
## `options_.varobs` set as a row (`pinfo-varobs-row`)

After a MATLAB line `options_.varobs = {'s','w'};` only `s` counts as observed, although the printed table lists both. pydyn uses every name; `replicate_dynare_bugs=True` uses the first.

<a id="dynare-bug-pinfo-near-singular"></a>
## A badly conditioned but regular matrix (`pinfo-near-singular`)

A matrix with `rcond` below 1e-8 that has full rank is "reduced" 100 times without change, and Dynare stops (`'UAVinv' undefined`) on a model that has a solution. pydyn inverts it;
`replicate_dynare_bugs=True` stops.

<a id="dynare-bug-pinfo-noprint"></a>
## `noprint` under partial information (`pinfo-noprint`)

Dynare stops (`'PCL_varobs' undefined`). pydyn runs; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-pinfo-nocorr"></a>
## `nocorr` under partial information (`pinfo-nocorr`)

Dynare stops unless `ar = 0` (`'DELTA' undefined`). pydyn runs; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-skew-missing-data"></a>
## Skewed shocks and missing observations (`skew-missing-data`)

With missing observations and `kalman_algo=5` Dynare computes the likelihood with the ordinary filter, which ignores the skewness, without a word; its skewed
smoother returns NaN. **pydyn differs from Dynare here on purpose**, and says so once in each run: its filter and smoother take account of skewness and missing data together. Each
period uses the variables observed in it (a closed skew normal vector without some of its elements is still closed skew normal, so this adds no approximation), and a
period without observations is a prediction only. In Ireland's (2004) model with a fifth of the data missing the log likelihood is 945.22 against Dynare's 939.13. Checked against
numerical integration, against the likelihood of complete data integrated over the missing value and, with normal shocks, against the ordinary filter and smoother.
`replicate_dynare_bugs=True` gives Dynare's likelihood and NaN. See [docs/SKEWED_SHOCKS.md](SKEWED_SHOCKS.md).

<a id="dynare-bug-skew-filter-initial-state"></a>
## `filter_initial_state` with the skewed filter (`skew-filter-initial-state`)

The likelihood puts the initial values at the positions of the restricted state vector, but this filter uses the full one, so other variables get them. With normal shocks
the two filters must agree: ordinary filter 479.13, skewed filter -189.4, corrected 479.13. `replicate_dynare_bugs=True` reproduces Dynare.
Estimated initial states (`estimate_initial_states_endogenous_prior`) go the same way, and their endogenous prior then takes the covariance of those other
variables: log posterior -1188131.0 in a small fs2000 case where `kalman_algo=1` and the corrected filter give -2279.3.

<a id="dynare-bug-skew-lik-init-double-prediction"></a>
## `lik_init` 2, 4 and 5 with the skewed filter (`skew-lik-init-double-prediction`)

For these options the initial covariance matrix belongs to the prediction for period 1. The skewed filter and smoother begin with a prediction, so Dynare makes it
twice, and without any skewness the likelihood is not the ordinary filter's (`lik_init=2`: 183.16 and 187.18; `lik_init=4`: 151.90 and 186.69). pydyn predicts once, and the two agree. With
`lik_init=4`, and with `lik_init=2` and `options_.Harvey_scale_factor=0`, the shocks of period 1 keep their skewness; with a large initial variance (`lik_init=2`, and `lik_init=5` in a
model with a unit root) the first state is normal with the covariance matrix of the option. `lik_init=5` without a unit root is not affected. `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-skew-filter-singular-inverse"></a>
## The skewed filter inverts a singular matrix (`skew-filter-singular-inverse`)

`kalman_filter_pruned_skewed.m` and `kalman_smoother_pruned_skewed.m` invert the covariance matrix of all endogenous variables with `pinv` in every period. With more variables
than states and shocks the matrix is singular, and rounding errors grow over the sample. Smets and Wouters, 40 variables, 230 quarters, three skewed shocks: the log likelihood
is off by 0.04 and moves by 0.03 when the parameters move by one unit in the last place; against a calculation in 60 digits the error is about 1e-5 per period from period 13 on.
pydyn works with the joint covariance matrix of the variables and the skewness dimensions, from which the inverse drops out (same likelihood, same approximation, same pruning):
within about 1e-9 per period of the 60 digits. In a model with fewer variables the difference is small, but the warning appears whenever the matrix is singular.
`skewed_kalman_rank_deficiency_transform` and `skewed_kalman_mvnlogcdf='mvncdf'` keep Dynare's formulas. `replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on
30 December 2026.

<a id="dynare-bug-skew-smoother-rounding"></a>
## Rounding in the skewed smoother (`skew-smoother-rounding`)

The smoother inverts singular matrices with a tolerance at rounding level, and so inverts rounding errors: the smoothed shocks depend on the computer, by up to 0.02 in 10 of
93 periods of Ireland's model. pydyn takes singular values and variances below 1e-10 of their scale as zero; two ways of computing then agree to 2e-13, and the smoother is faster.
`replicate_dynare_bugs=True` reproduces Dynare (in Octave mode bit for bit).

<a id="dynare-bug-skew-calib-smoother-stale"></a>
## `calib_smoother` with skewed shocks (`skew-calib-smoother-stale`)

`calib_smoother(kalman_algo=5)` does not compute `M_.csn`, the distribution of the shocks: it uses the one of an earlier command, or stops if there was none. pydyn uses the
current calibration; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-skew-overwrite-keeps-skewness"></a>
## `shocks(overwrite)` keeps the skewness (`skew-overwrite-keeps-skewness`)

`shocks(overwrite)` resets the variances, correlations and deterministic shocks, but not the skewness coefficients (`M_.Skew_e`). pydyn resets them too;
`replicate_dynare_bugs=True` keeps them.

<a id="dynare-bug-skew-mvncdf-columns"></a>
## `skewed_kalman_mvnlogcdf='mvncdf'` (`skew-mvncdf-columns`)

The filter passes column vectors, which `mvncdf` of Octave's package takes for a sample of univariate points: it stops with two or more skewness dimensions, and every draw is
rejected. In pydyn the option works; `replicate_dynare_bugs=True` rejects the draws.

<a id="dynare-bug-skew-mvncdf-scaling"></a>
## `mvncdf` with three and more dimensions (`skew-mvncdf-scaling`)

A bug of Octave's package statistics 1.6.3, not of Dynare: `mvncdf` divides the covariance matrix by its trace instead of the products of standard deviations. Four independent
standard normal variables below 1 have the probability 0.501; the package says 0.912. This concerns the `csn_*` functions and the skewed filter with `'mvncdf'`.
`replicate_dynare_bugs=True` reproduces it.

<a id="dynare-bug-nanmean-row-vector"></a>
## `nanmean` of a row vector (`nanmean-row-vector`)

Under Octave Dynare's `nanmean` without a dimension always averages down the columns, so a row vector comes back unchanged (`nanmean([1 NaN 3])` gives `[1 NaN 3]`;
`demean` of a row gives zeros). pydyn averages along a row vector (2); `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-get-irf-without-list"></a>
## `get_irf` without a list of variables (`get-irf-without-list`)

`get_irf('eps_b')` cuts the variables' names from the first fields of `oo_.irfs`, which belong to the first shock: for another shock it stops, or takes the wrong
variables. pydyn returns the variables that have a response to the shock asked for; `replicate_dynare_bugs=True` does as Dynare.

<a id="dynare-bug-ep-lmmcp-equation-order"></a>
## Stochastic extended path with LMMCP and the full tree (`ep-lmmcp-equation-order`)

With `options_.ep.solve_algo=10` each `mcp` condition belongs to one equation, and the equations have to be put in the order of the variables. `ep_problem_1.m` (sparse
tree) does this, `ep_problem_0.m` (full tree, `options_.ep.stochastic.algo=0`, the default) does not: LMMCP bounds the wrong equations, and the path is wrong where a
bound binds. pydyn reorders them; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-lin-solve-zero-step"></a>
## A tight `dynatol.f` in perfect foresight (`lin-solve-zero-step`)

`lin_solve.m` takes zero as the Newton step once the norm of the residual is below `sqrt(eps)` = 1.5e-8. With `options_.dynatol.f` below that the solver can then stand
still until `maxit` and report a failure (homotopy follows). pydyn goes on with Newton's method, whatever the `stack_solve_algo`; `replicate_dynare_bugs=True`
reproduces Dynare.
With `linear_approximation` or `model(linear)` there is one solve only: for a tiny shock (1e-9, say) Dynare reports success and returns the path unchanged, whatever
`dynatol.f`. pydyn solves it.

<a id="dynare-bug-xls-options-ignored"></a>
## `xls_sheet` and `xls_range` of the `data` command (`xls-options-ignored`)

The preprocessor writes them to `options_.dataset`, and `load_data.m` reads `options_.xls_sheet` and `options_.xls_range`, which only the estimation options set: the
first sheet is read, whole. pydyn honours them (and stops if the estimation command gives different ones); `replicate_dynare_bugs=True` ignores them as Dynare does.

<a id="dynare-bug-analytic-derivation-lik-init-4"></a>
## `analytic_derivation` with `lik_init=4` (`analytic-derivation-lik-init-4`) - noted, not supported

The initial covariance solves a Riccati equation and depends on the parameters, but Dynare's score takes it as constant. On a three-parameter model with
measurement errors Dynare's score for a shock standard deviation is 107.5 where its own likelihood has the slope 116.7 (with `lik_init=1` the two agree). pydyn refuses the combination in both modes:
use `lik_init=1`, or leave `analytic_derivation` out.

<a id="dynare-bug-allow-nonfinite-after-failed-step"></a>
## A failed step with `allow_nonfinite_values` (`allow-nonfinite-after-failed-step`) - noted, not corrected

When a simulation with `allow_nonfinite_values` fails, `sim1.m` passes `display_critical_variables.m` a matrix of periods by variables where it expects variables by
periods: period numbers are read as variable numbers. Dynare stops (more periods than variables), or prints wrong names (no more periods than variables). pydyn reports
the failed simulation and goes on, in both modes.

<a id="dynare-bug-tune-jscale-student"></a>
## `mh_tune_jscale` with a Student proposal (`tune-jscale-student`) - noted, not supported

`calibrate_mh_scale_parameter.m` compares the name of the proposal with `==`, which stops for two names of different length. It reads
`options_.posterior_sampler_options.rwmh.proposal_distribution`: with that set to `'rand_multivariate_student'` by a MATLAB line, Dynare stops, and pydyn refuses in
both modes. With `posterior_sampler_options=('proposal_distribution','rand_multivariate_student')` Dynare runs: it tunes the scale with the Gaussian proposal and
samples with the Student one. pydyn does the same, and warns.

<a id="dynare-bug-check-after-order3"></a>
## `check` after an order-3 `stoch_simul` (`check-after-order3`) - noted, not corrected

`oo_.dr` of the k-order solver has no `eigval`: `check` after `stoch_simul(order=3)`, `k_order_solver` or `discretionary_policy` stops while it displays its results. pydyn goes on, in both modes.

<a id="dynare-bug-steady-after-loglinear"></a>
## `steady` after `stoch_simul(loglinear)` (`steady-after-loglinear`) - noted, not corrected

`steady` and `check` start from the logged `oo_.steady_state` and can stop ("The steady state has NaNs or Inf."). pydyn starts from the levels, in both modes.

<a id="dynare-bug-forecast-missing-state-var"></a>
## `forecast` without `oo_.dr.state_var` (`forecast-missing-state-var`) - noted, not corrected

The rules of AIM, of the k-order solver and of `discretionary_policy` have no `state_var`, which `stochastic_classical.m` reads: `forecast` stops. pydyn goes on, in both modes.

<a id="dynare-bug-forecast-linear-order2"></a>
## `forecast` of a linear model after order 2 (`forecast-linear-order2`) - noted, not corrected

`stoch_simul(order=2)` of a linear model computes order-1 rules and leaves `options_.order` at 2: `forecast` stops (`ghs2`). pydyn forecasts at order 1, in both modes.

<a id="dynare-bug-cvd-nonstationary-only"></a>
## Conditional variance decomposition of nonstationary variables (`cvd-nonstationary-only`) - noted, not corrected

`disp_th_moments.m` defines `ME_present` only if a variable of the list is stationary, and stops otherwise. pydyn goes on, in both modes.

<a id="dynare-bug-osr-analytic-no-hessian"></a>
## `osr(analytic_derivation)` alone (`osr-analytic-no-hessian`) - noted, not corrected

For a nonlinear model at order 1 the preprocessor does not write the second derivatives that the analytic gradient needs, and `osr` stops. pydyn goes on, in both modes.

<a id="dynare-bug-discretionary-varexo-det"></a>
## `discretionary_policy` with `varexo_det` (`discretionary-varexo-det`) - noted, not corrected

`discretionary_policy_1.m` stops with a dimension error. pydyn computes the rules of the stochastic part, in both modes; `forecast` is then refused (no rule for the deterministic variables).

<a id="dynare-bug-shock-decomposition-first-order2"></a>
## `shock_decomposition` as the first command (`shock-decomposition-first-order2`) - noted, not corrected

`options_.order` still has its default 2 when no earlier command has set it: for a nonlinear purely backward or forward model the smoother stops ("2nd and 3rd order approximation not implemented ..."). pydyn smooths at order 1, in both modes.

<a id="dynare-bug-korder-thread-pool-pointer-order"></a>
## k-order solver: thread pool ordered by pointer (`korder-thread-pool-pointer-order`) - noted, not corrected

Dynare's `libkorder` thread pool (`mex/sources/libkorder/utils/thread_pool.cc`, near line 44) keeps its jobs in a `std::map` ordered by pointer, so
the order of summation, and the last bits of `g_k` (up to about 3e-15), depend on the allocator. `korder/build.sh` compiles the same code with the jobs
run in the order they were made, so pydyn gives the same bits in every run with one thread (the default; `tests/test_korder_repeatable.py`). With
`threads=2` or more the jobs finish in any order and the last bits still vary. There is no `replicate_dynare_bugs` switch and no warning. Bit-identity
with Octave of the higher-order decision rules holds to about 3e-15 only, because Dynare's own results vary.

<a id="dynare-bug-korder-fortran-memory-leak"></a>
## Fortran MEX files that never free their memory (`korder-fortran-memory-leak`) - noted, results not affected

`k_order_simul`, `k_order_mean`, `folded_to_unfolded_dr`, `local_state_space_iteration_3` and `local_state_space_iteration_k` keep the memory of
their working arrays after every call. The results are right, but a long run at order 3 or above grows until the machine has no memory left.
Measured with a model of 14 equations, 8 states and 5 shocks (`FV2011`, 100 periods of data): 7 MB per likelihood at order 3 with the `sis` or
`nlkf` filter, 70 MB with `gmf`, 670 MB at order 4. In the sources the arrays belong to pointers that are never deallocated
(`type(tensor)%m`, `td3%ghx`, ...). pydyn compiles the same files with the missing `deallocate` statements (`korder/build.sh`): memory stays
level and every bit of the results is the same. There is no `replicate_dynare_bugs` switch and no warning. A library built before 24 December
2026 has to be rebuilt; `tests/test_korder_memory.py` shows whether it was.

<a id="dynare-bug-pac-mce-parameters-equations"></a>
## `pac.mce.parameters` stops on a parameter-weighted exogenous variable (`pac-mce-parameters-equations`) - noted, Dynare stops

With `pac.bgp.set(<model>, <equation>, x, true)` for an exogenous variable `x` that is multiplied by a parameter inside the optimising part of
a PAC equation under model consistent expectations, `+pac/+mce/parameters.m` (line 84) reads `equations.(eqtag)`, a variable that does not
exist there, and stops with `'equations' undefined` (Octave 8.4). The sibling loops of the same file, and `pac.update.parameters`, use
`pacmodel.<part>.scaling_factor`. pydyn does the same here, in both modes: there is no Dynare result to reproduce, so there is no
`replicate_dynare_bugs` switch and no warning. The growth neutrality correction is then the one without the flag, less `k*weight` for `x`.
Found by the second review; same id as in JDyn.

<a id="dynare-bug-pac-evaluate-growth-sign"></a>
## PAC evaluator: sign of growth terms (`pac-evaluate-growth-sign`) - noted, not applicable

`pac.print` also generates `+<model>/+pac_expectations/+<name>/evaluate.m`, which evaluates the expectation on a dseries. In its growth neutrality
terms, `print_expectations.m` prints a negative coefficient with its sign and then subtracts it (`0.5*gg(-1)-0.3*x1(-1)` becomes `...--0.3*...`),
and a first coefficient of -1 loses its sign. The `.inc` files and the solution of the model are right. pydyn does not write `evaluate.m`, so
nothing is corrected or reproduced and no run warns. Found by JDyn (22 Dec), same id.

<a id="dynare-bug-pac-evaluate-growth-lag"></a>
## PAC evaluator: lag of growth terms (`pac-evaluate-growth-lag`) - noted, not applicable

In the same generated file, a lagged growth variable that has an auxiliary variable is shifted one period too far: `x1(-1)` is written
`x1.lag(2)`, because `rewrite_aux_variable.m` assumes that the auxiliary variable itself is used with a lag. Not applicable to pydyn for the same
reason. Found by JDyn (22 Dec), same id.

<a id="dynare-bug-prior-order-not-restored"></a>
## `prior moments` leaves `order` at 1 (`prior-order-not-restored`)

`cli/prior.m` sets `options_.order = 1` for the command and restores it at the end, but `prior moments` returns early when the model
cannot be solved at the prior mode ("Cannot solve the model on the prior mode"), so the `.mod` file's later statements see order 1.
pydyn leaves `order` unchanged; `replicate_dynare_bugs=True` sets it to 1 there, as Dynare does. Found by JDyn (8 Dec), same id.

<a id="dynare-bug-prior-moments-failed-draws"></a>
## Prior moments stop at a draw that does not solve (`prior-moments-failed-draws`)

`compute_moments_varendo('prior')` reads `dr = pdraws{j,2}` for every prior draw (`dsge_simulated_theoretical_covariance.m`); the rule of
a draw that did not solve (indeterminacy, no steady state) is empty and `th_autocovariances` stops ("matrix cannot be indexed with
."). pydyn computes the moments over the draws that solve; `replicate_dynare_bugs=True` stops as Dynare does. Found by JDyn, same id.

<a id="dynare-bug-prior-moments-no-saved-dr"></a>
## Prior moments stop without saved decision rules (`prior-moments-no-saved-dr`)

`prior_analysis.m` saves the decision rules of the draws only when `size_of_the_reduced_form_model * prior_mc <=
MaximumNumberOfMegaBytes` (111 by default); otherwise `pdraws` is numeric and `pdraws{j,1}` stops ("matrix cannot be indexed with {"),
whether or not any draw failed. pydyn re-solves each draw; `replicate_dynare_bugs=True` stops as Dynare does. Found by JDyn, same id.

<a id="dynare-bug-mh-init-previous-mcmc-multichain-seeds"></a>
## `mh_initialize_from_previous_mcmc` with several chains (`mh-init-previous-mcmc-multichain-seeds`)

In `estimation/posterior_sampler_initialization.m` (lines 314-320), a run that starts from an earlier MCMC copies the earlier run's
`record.LastSeeds` (a 1 x `Nblck` struct array, one element per chain) and then assigns `record.InitialSeeds.algo` and
`.global_stream` without an index, reading `record0.InitialSeeds.algo` from a struct array. With one chain this works; with
`mh_nblocks > 1` Octave 8.4 stops with "invalid dot name structure assignment because the structure array is empty". The `else`
branch just below indexes `record.InitialSeeds(j)` per chain, so the intent is clear. pydyn runs every chain from the earlier run's
last parameters and its own generator states; `replicate_dynare_bugs=True` stops as Dynare does. Found by JDyn (same id).

<a id="dynare-bug-cvd-me-nodecomposition"></a>
## Conditional decomposition with measurement error under `nodecomposition` (`cvd-me-nodecomposition`)

In `moments/compute_moments_varendo.m`, `observable_name_requested_vars` (the listed observed variables) is defined at line 168, inside
`if ~NoDecomposition` (the unconditional decomposition), but the conditional variance decomposition with measurement error uses it at
line 260. With `nodecomposition`, `conditional_variance_decomposition` and a non-zero measurement error on a listed observed variable,
Dynare 7.2 stops with "'observable_name_requested_vars' undefined" after the posterior or prior draws. pydyn computes the decomposition
with measurement error as the other branches define it; `replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-mcmc-estimated-params-bounds"></a>
## MCMC proposals rejected outside the `estimated_params` bounds (`mcmc-estimated-params-bounds`)

The manual says the lower and upper bounds of `estimated_params` are "only effective while maximizing the posterior kernel" and have
"no consequences for the MCMC", and `estimation/dynare_estimation_1.m` (lines 433-435) resets the bounds to the prior's support
(`set_mcmc_prior_bounds`) before the MCMC with the comment "lb and ub must only be operational during mode-finding". But
`check_posterior_sampler_options` stored the bounds at initialisation (`dynare_estimation_init.m` lines 277-279 and 576: the prior
support intersected with the `estimated_params` bounds) and does not refresh them, so `posterior_sampler_iteration.m` (RWMH, TaRB,
independent MH, the slice sampler's interval) still rejects proposals outside the `estimated_params` bounds. pydyn's samplers use the
prior's support; `replicate_dynare_bugs=True` reproduces the intersected bounds. The warning fires only when the `estimated_params`
bounds are narrower than the prior's support. Found in JDyn's review (8 Dec); Jacob: a bug in both ports.

<a id="dynare-bug-gf-weight-floor"></a>
## Gaussian filter weight floor (`gf-weight-floor`)

`nonlinear-filters/gaussian_filter.m` (line 118) adds `1e-6` to every weight before `lik(t) = log(sum(SampleWeights))`, so the reported
log-likelihood is `log(sum(w) + n*1e-6)` (n nodes or particles): a systematic shift that dominates where the predictive density of the
observations is small, making the likelihood stop depending on the data. Dynare's other zero-weight guards (`probability.m`,
`probability3.m`, `auxiliary_particle_filter.m`) use `1e-99`, which is numerically invisible. pydyn uses `1e-99`;
`replicate_dynare_bugs=True` reproduces `1e-6`. Found in JDyn's review (8 Dec); Jacob: a bug in both ports.

<a id="dynare-bug-cycle-reduction-check"></a>
## `dr=cycle_reduction` residual check (`cycle-reduction-check`)

Dynare's `cycle_reduction.mex` reads its fifth argument twice, as the iteration limit and as the object `ch` whose presence switches the
residual check on, so `dyn_first_order_solver.m`'s call (which passes no `ch`) always checks `norm(A0 + A1 X + A2 X^2, 1) <= dr_cycle_reduction_tol`
and fails with error 403 ("converged to a solution that does not solve the matrix equation") on a badly scaled model although the iteration
converged; an exhausted iteration limit (401) is also reported as 403. pydyn does not check the residual (the m-file's behaviour, which the
documentation describes); with `replicate_dynare_bugs=True` it does, with the mex's flow. The warning fires only when the residual exceeds the tolerance.

<a id="dynare-bug-dseries-plot-xticks"></a>
## `plot` of a `dseries` (`dseries-plot-xticks`)

`@dseries/plot.m` labels the integer x ticks with the first k dates whatever their positions (ticks at 4, 8, 12 read 2000Q1, 2000Q2, 2000Q3).
pydyn labels tick v with observation v; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires when the two labellings differ.

<a id="dynare-bug-ep-first-order-guess-empty-qz-criterium"></a>
## `extended_path` with `use_first_order_solution`, `options_.qz_criterium` empty (`ep-first-order-guess-empty-qz-criterium`)

`extended_path_initialization.m` calls `resol` on a model whose `options_.qz_criterium` is still `[]` unless `stoch_simul` or `check` ran before
(they fill it with `1+1e-6`). When the Blanchard-Kahn counts fail, `dyn_first_order_solver.m` builds `info(2) = temp'*temp` from
`temp - options_.qz_criterium`, an empty array, and Octave stops with `=: nonconformant arguments (op1 is 1x1, op2 is 0x0)` instead of
reporting `Blanchard & Kahn conditions are not satisfied: indeterminacy.` (or `no stable equilibrium.`). pydyn gives the Blanchard-Kahn message;
`replicate_dynare_bugs=True` reproduces the Octave error. The warning fires when the failure occurs with the option empty.

<a id="dynare-bug-ep-first-order-guess-noprint"></a>
## `extended_path` with `use_first_order_solution` and `noprint` (`ep-first-order-guess-noprint`)

`print_info(info, options_.noprint, options_)` is silent under `noprint` (it is meant for `stoch_simul`, which then returns), but
`extended_path_initialization.m` does not look at `info` again: the run continues with the incomplete `oo_.dr`, and `simult_.m` stops at
`y_(order_var,:) = dr.ghu*...` with `=: nonconformant arguments (op1 is 1x1, op2 is 0x0)`. pydyn reports the Blanchard-Kahn message;
`replicate_dynare_bugs=True` reproduces the Octave error. The warning fires when the failure occurs under `noprint`.

<a id="dynare-bug-tarb-gmhmaxlik-full-prior-vector"></a>
## `mode_compute=6` as the TaRB block optimiser (`tarb-gmhmaxlik-full-prior-vector`)

`posterior_sampler_iteration.m` calls `dynare_minimize_objective` for a block with the full `bayestopt_` structure, so `gmhmaxlik` receives `bayestopt_.p2`
of ALL the parameters and builds its initial covariance (`identity`, the default, or `prior`) with that length: for a block of fewer parameters than the
model the first product with the block's start vector stops with `operator *: nonconformant arguments (op1 is 9x9, op2 is 2x1)`. pydyn gives it the
prior standard deviations of the block's own parameters; `replicate_dynare_bugs=True` reproduces Dynare's error. (`newrat` reads only the first `n_block`
entries of the same vector, which does not fail, and pydyn keeps that as Dynare does. `InitialCovarianceMatrix='previous'` still fails as in Dynare: a
TaRB block has no previous Hessian, the message is Dynare's own.) The warning fires when a block is smaller than the parameter vector.

<a id="dynare-bug-numgrad5-unrestored-x"></a>
## `NumgradAlgorithm` 15 does not restore `x(i)` (`numgrad5-unrestored-x`)

`optimization/numgrad5_.m` (the five-point gradient of `csminwel` with `NumgradAlgorithm=15`) never executes `x(i) = xiold` at the end of each
coordinate, which `numgrad5.m` (line 57) does: after coordinate `i` the point is left at `x_i - 2h`, so every later coordinate is differentiated at a
point shifted by `-2h` in all the earlier ones (and the gradient is wrong by O(h) times the cross-curvature). pydyn restores `x(i)`;
`replicate_dynare_bugs=True` (or `pydyn.estimation.csminwel(..., replicate_dynare_bugs=True)`) reproduces Dynare. The warning fires when `NumgradAlgorithm=15` is used.

<a id="dynare-bug-lik-init-5-pstar-nunit"></a>
## `lik_init=5`: size of the initial covariance (`lik-init-5-pstar-nunit`)

`dsge_likelihood.m` case 5 builds `Pstar = Harvey_scale_factor*eye(nunit)`, `nunit` being the number of unit roots, and then assigns
`Pstar(stable,stable)` by a growing indexed assignment, so the size of `Pstar` and the Harvey diagonal depend on the unit-root count (and where the result
is not np x np Dynare stops with a nonconformant-arguments error). `DsgeSmoother.m` (about line 248) uses `Harvey_scale_factor*eye(np)`. pydyn uses the
smoother's `eye(np)` in the likelihood too, and in the asymptotic Hessian of `identification`; `replicate_dynare_bugs=True` reproduces Dynare's matrix and error. The warning fires when the two matrices differ.

<a id="dynare-bug-diffuse-corr-me-double-h"></a>
## Diffuse filter with correlated measurement errors (`diffuse-corr-me-double-h`)

With `diffuse_filter` and `kalman_algo` 0 or 3, `dsge_likelihood.m` runs the diffuse periods observation by observation when `F_inf` is singular (more observed
variables than unit roots). With correlated measurement errors that stage works on a state vector augmented with the errors (Durbin and Koopman 2012, section 6.4.3):
`Z = [Z, I]`, `Q = blkdiag(Q, H)`, no measurement error left. The multivariate filter for the remaining periods then gets the augmented `T`, `R`, `Q`, `Z` and, again,
`H`: `F = Z*P*Z' + H` holds the covariance of the errors twice. `kalman_algo=4`, which stays with the univariate filter, is right. pydyn continues with the state vector
without the errors, so `H` enters once, and `kalman_algo` 0, 3 and 4 give the same likelihood (`tests/test_diffuse_corr_me.py`); `replicate_dynare_bugs=True`
reproduces Dynare. The warning fires when periods remain after such a diffuse stage.

<a id="dynare-bug-inv-gamma2-shifted"></a>
## `inv_gamma2_pdf` with a lower bound (`inv-gamma2-shifted`)

`inverse_gamma_specification.m` computes the hyper-parameters of `lb + X`, `X` inverse gamma of type 2, from the mean `mu` and the standard deviation `sigma` of the
prior: `nu = 2*(2+(mu-lb)^2/sigma^2)` and `s = 2*mu*(1+(mu-lb)^2/sigma^2)`. The mean of `X` is `s/(nu-2)` and must be `mu-lb`, so `s = 2*(mu-lb)*(...)`; with Dynare's `s`
the prior has mean `lb + mu` and a standard deviation too large by the factor `mu/(mu-lb)`. Type 1 is right. pydyn uses `mu-lb`; `replicate_dynare_bugs=True` (or
`pydyn.priors.Prior(..., replicate_dynare_bugs=True)`) reproduces Dynare. The warning fires for a type 2 prior with a third parameter other than 0.

<a id="dynare-bug-reloaded-moments-old-drop"></a>
## Posterior moments of a reloaded chain (`reloaded-moments-old-drop`)

`moments_varendo` works on sub-draws stored in `<fname>_posterior_draws<k>.mat`. `check_posterior_analysis_data.m` decides from the dates of the files whether they are up to
date: after `estimation(load_mh_file, mh_replic=0, mh_drop=...)` the chain files have not changed, so Dynare returns the moments of the earlier run, whose sub-draws come from
the draws kept with the earlier `mh_drop` (and with the earlier `sub_draws`), while every other posterior statistic uses the new one. pydyn takes new sub-draws from the
draws now kept; with the same `mh_drop` and `sub_draws` it uses the stored ones, as Dynare. `replicate_dynare_bugs=True` always uses the stored ones. The warning fires when stored
sub-draws are found that do not belong to the draws kept.

<a id="dynare-bug-solvopt-one-parameter"></a>
## `solvopt` with one parameter (`solvopt-one-parameter`)

`mode_compute=101`: `solvopt.m` requires `max(size(x)) > 1` and otherwise prints `Argument X has to be a row or column vector of dimension > 1.` and
returns with `exitflag=-2` before it assigns its output `f`, so `dynare_minimize_objective` stops with `'f' undefined near line 1, column 13`. This is
reached by a TaRB block of one parameter (any block of a random partition can be one) and by an `estimation` of a single parameter. The rest of the
algorithm has no dependence on n > 1 (a one-parameter quadratic converges in 7 iterations to the minimum); pydyn removes the guard and runs it;
`replicate_dynare_bugs=True` reproduces Dynare's error. The warning fires when the problem has one parameter.

<a id="dynare-bug-simpsa-contraction"></a>
## `simpsa` multiple contraction (`simpsa-contraction`)

`mode_compute=10`: after a multiple contraction (all vertices `P(2:end,:)` moved) Dynare recomputes the costs of the first NDIM vertices only
(`for k = 2:NDIM`, a loop one short), so the last vertex keeps the cost of the point it had before it moved and the next acceptance tests use a
value that does not belong to it. pydyn recomputes all of them; `replicate_dynare_bugs=True` (or `pydyn.simpsa.simpsa(..., replicate_dynare_bugs=True)`)
keeps Dynare's loop (the run then agrees with Dynare's to the last bit on a test function: 842 evaluations, the same end point).

## `analytic_derivation` (estimation)

Details in `docs/ANALYTIC_DERIVATION_NOTES.md`. pydyn corrects, and `replicate_dynare_bugs=True` reproduces, six mistakes, each with its own registered
bug and warning, listed here. They concern the derivative inputs and filters, so they apply to the score and to the full analytic Hessian alike
(`analytic_Hessian='full'`, computed at the mode with `analytic_derivation`: the second derivatives of the calibrated covariances, of the initial covariance
and the presample periods of the steady-state filters are corrected in the same way).

<a id="dynare-bug-csminwel-analytic-gradient"></a>
## `csminwel` with an analytic gradient (`csminwel-analytic-gradient`)

`csminwel1.m` re-evaluates the gradient at `x1` instead of the point it just tried (`x2`, `x3`, `xh`). pydyn evaluates it at the tried point;
`replicate_dynare_bugs=True` (or `pydyn.estimation.csminwel(..., replicate_dynare_bugs=True)`) reproduces Dynare.

<a id="dynare-bug-ad-presample-score"></a>
## Presample score in the steady-state filters (`ad-presample-score`)

The steady-state part of the derivative Kalman filters accumulates the score of the presample periods. pydyn skips them (as the non-derivative likelihood does).

<a id="dynare-bug-ad-initial-covariance"></a>
## `lik_init=2` with `Harvey_scale_factor=0` (`ad-initial-covariance`)

Dynare drops the derivative of the initial covariance (`DP`). pydyn includes it (`DP = DOm`).

<a id="dynare-bug-ad-measurement-error-score"></a>
## Score of a measurement-error standard deviation (`ad-measurement-error-score`)

When the covariance of the measurement errors is calibrated (not estimated), the derivative with respect to a measurement-error standard
deviation counts a covariance that does not move, so the score is wrong. pydyn keeps calibrated covariances constant.

<a id="dynare-bug-ad-calibrated-shock-covariance"></a>
## Shock standard deviations with calibrated covariances (`ad-calibrated-shock-covariance`)

With estimated correlations, `set_all_parameters` keeps calibrated shock covariances constant while `get_perturbation_params_derivs`
differentiates the covariance matrix at constant correlations, so the derivative with respect to a shock standard deviation counts a covariance
that does not move. pydyn removes that term.

<a id="dynare-bug-ad-univariate-correlation"></a>
## Univariate filter, measurement-error correlation at 0 (`ad-univariate-correlation`)

Dynare takes the diagonal-`H` branch whenever the covariance matrix is diagonal at the evaluation point, which drops the derivative with respect to an
estimated correlation of the errors that happens to be exactly 0 (its score is then 0 instead of the true value). pydyn uses the augmented state.

One deviation in this area is not a Dynare bug: pydyn does not produce the complex `Variance`/`std` values Dynare reports when the Hessian is not positive
definite beyond its `inv_hessian_complex` branch.

<a id="dynare-bug-mh-posterior-mean-variance"></a>
## `GetPosteriorMeanVariance.m` (`mh-posterior-mean-variance`)

`oo_.posterior.metropolis.mean` and `.Variance`: a Metropolis file whose kept part is a single draw (the last file of a run with
`mh_replic = k * MAX_nruns + 1`, e.g. after `mh_recover`) makes `sum(x2)'` the sum over the parameters, a scalar added to every element of the
mean (and the variance recursion then uses that mean). pydyn gives the mean of the kept draws; `replicate_dynare_bugs=True` reproduces Dynare's value.

<a id="dynare-bug-mh-posterior-variance-parts"></a>
## Posterior variance with several chains (`mh-posterior-variance-parts`)

`oo_.posterior.metropolis.Variance`: `GetPosteriorMeanVariance.m` adds up the chains, and the files of each chain, one after another. Each part is
demeaned with the mean of the draws so far, and the change of that mean is not allowed for, so the variance is too small whenever the parts have
different means: with two or more chains, or a chain in several files. The difference is small for chains that have mixed well. pydyn takes the
variance around the mean of all kept draws; `replicate_dynare_bugs=True` reproduces Dynare's value. The mean is not affected.

<a id="dynare-bug-mh-recover-function-evals"></a>
## `mh_recover` function evaluations (`mh-recover-function-evals`)

Dynare stores `record.FunctionEvalPerIteration` of a recovered chain as the acceptance ratio instead of the number of function evaluations per
iteration. pydyn writes the latter; `replicate_dynare_bugs=True` the former.

<a id="dynare-bug-mh-recover-several-saved-files"></a>
## `mh_recover` after two or more saved files (`mh-recover-several-saved-files`)

`posterior_sampler_initialization.m` moves on to the next file to write only if the number of files a crashed chain had saved *equals* that
file's number. If the crashed run had saved two or more files, the recovered chain therefore overwrites the first of them and the last files are
never written; the estimation then stops because files are missing, and running `mh_recover` again does not help. pydyn goes on after the last
file saved, which gives the draws of the uninterrupted run; `replicate_dynare_bugs=True` reproduces Dynare's files and the stop. Found by JDyn
(22 Dec), same id.

<a id="dynare-bug-mh-posterior-draws-index"></a>
## `select_posterior_draws` index (`mh-posterior-draws-index`)

The `_posterior_draws<k>.mat` files: with more than one file Dynare writes `pdraws(i,1)` (the draw's number in the whole sample) where it means
`pdraws(linee,1)`, which grows the cell array of the second file and leaves the draws of the first rows empty. With the decision rules saved Dynare
then stops (`xparam1(1): out of bound 0`). pydyn writes each draw in its row; `replicate_dynare_bugs=True` reproduces the layout and, with the decision rules, the stop.
See also `docs/MH_FILES.md`.

<a id="dynare-bug-prior-irfs-auxiliary-variables"></a>
## `prior irfs(distribution)` with auxiliary variables (`prior-irfs-auxiliary-variables`)

Dynare 7.2 stores the responses of all the endogenous variables, auxiliary ones included, in arrays of the original ones and stops with
`=: nonconformant arguments`. pydyn computes the responses; `replicate_dynare_bugs=True` raises Dynare's error. (Dynare also crashes in
`mh_initialize_from_previous_mcmc` when the previous run had two or more chains; pydyn does the sensible thing and has no switch for that one,
see `docs/REFUSALS.md`, rf5.)

<a id="dynare-bug-korder-varexo-det"></a>
## `k_order_perturbation` with `varexo_det` (`korder-varexo-det`)

Order 3 and above, or `k_order_solver`: the MEX file evaluates the dynamic model with the `exo_nbr` stochastic exogenous values only, so the M-file stops
at the first deterministic exogenous variable ("x(2): out of bound 1"), which `k_order_pert.m` turns into info 9: `stoch_simul` then computes nothing
(silently with `noprint`). pydyn solves the model with the deterministic exogenous variables at their steady state (the decision rule of the stochastic
part; Dynare's simulations at these orders ignore `varexo_det` anyway); `replicate_dynare_bugs=True` stops with the error. See `docs/HIGHER_ORDER.md`.

<a id="dynare-bug-particle-iterate-law-of-motion"></a>
## Particle filters above order 3 (`particle-iterate-law-of-motion`)

`iterate_law_of_motion.m` (order > 3, `use_k_order_solver`) calls `local_state_space_iteration_k(yhat, zeros(exo_nbr, 1), ...)`: the MEX file stops
("epsilon and yhat don't have the same number of columns") as soon as there is more than one particle, and with one particle ignores the shocks. Particle
filters above order 3 therefore never run in Dynare 7.2. pydyn passes the shocks; `replicate_dynare_bugs=True` reproduces Dynare's call.

<a id="dynare-bug-particle-auxiliary-pruning"></a>
## `auxiliary_particle_filter.m` at order 3 with pruning (`particle-auxiliary-pruning`)

`mf0_(mask2) = mf0_(mask2)+size(ghx,1)` with no variable `ghx` in the function: Octave stops ("'ghx' undefined"). pydyn uses the rows of `ReducedForm.ghx`, as
`sequential_importance_particle_filter.m` does; `replicate_dynare_bugs=True` stops with Dynare's error.

<a id="dynare-bug-korder-welfare-index-order"></a>
## `k_order_welfare` derivative index (`korder-welfare-index-order`)

`objective_m.cc` asserts that the index of every planner-objective derivative, mapped to the decision-rule order, is sorted: with several variables in
the objective whose decision-rule order differs from their declaration order, Octave aborts. pydyn sorts the (symmetric) index; `replicate_dynare_bugs=True`
(or `pydyn.korder.k_order_welfare(..., replicate_bugs=True)`) reproduces the abort. The warning fires only for such a model.

<a id="dynare-bug-epilogue-six-decimal-rounding"></a>
## Epilogue block rounding (`epilogue-six-decimal-rounding`)

`epilogue_dynamic.m` is a dseries `from ... to ... do` loop that writes every assigned series back through `sprintf('%f')`: every epilogue variable is
rounded to 6 decimals and the rounded values feed the later definitions. In the vector case (the assigned variable is not on the right-hand side) the
loop also reads a lead as `t-lead`. pydyn keeps full precision and reads leads forward; `replicate_dynare_bugs=True` (or
`pydyn.epilogue.Epilogue.dynamic(..., dynare_rounding=True)`, an explicit override that never warns) reproduces both. The warning fires when the rounding
or the lead changes a value.

<a id="dynare-bug-occbin-write-regimes-rows"></a>
## `occbin_write_regimes(periods=...)` rows (`occbin-write-regimes-rows`)

`write_regimes_to_xls.m` labels the rows with the requested periods but indexes `regime_history(tp)` with the row number, so the rows hold the first
regimes, not those of the labelled periods. pydyn writes the regimes of the labelled periods (`pydyn.occbin_filter.regime_table`);
`replicate_dynare_bugs=True` (or `dynare_indexing=True`, an explicit override that never warns) reproduces Dynare's rows. The warning fires only when a
requested period's regime differs from the row-number regime.

<a id="dynare-bug-occbin-inversion-filter-rng"></a>
## OccBin inversion filter: `csolve`'s random search (`occbin-inversion-filter-rng`)

When Newton makes no progress, `csolve.m` (called by the inversion filter) searches along `norm(x)./randn(size(x))`, drawing from the global random stream. Whether a
likelihood evaluation succeeds then depends on how far the stream has advanced: the same parameter vector can give a likelihood on one call and code 304 on the
next, so the posterior is not a function of the parameters. pydyn draws from a fresh generator in each period, so the likelihood is a function of the parameters;
`replicate_dynare_bugs=True` draws from the run's Octave stream (as Dynare does, so the draws continue where the optimiser's calls left the stream). The warning
fires only when the random search is reached.

<a id="dynare-bug-occbin-check-ahead-periods"></a>
## OccBin `check_ahead_periods` above its maximum (`occbin-check-ahead-periods`)

`+occbin/solver.m` (lines 77-80) re-sets `simul.check_ahead_periods` to `simul.max_check_ahead_periods` when it exceeds it, but the message it prints
concatenates the undefined variable `simul`, so Dynare stops with an error. pydyn lowers the value to the maximum, as the message says;
`replicate_dynare_bugs=True` stops. The warning fires only when the value exceeds the maximum.

<a id="dynare-bug-occbin-zero-exogenous"></a>
## OccBin with an exogenous variable whose steady state is not zero (`occbin-zero-exogenous`)

`+occbin/get_deriv.m` evaluates `dynamic_resid` and `dynamic_g1` at the steady state of the endogenous variables but with `x = zeros(M_.exo_nbr)` for the exogenous
ones, while the reference rules (`resol`) are computed at `oo_.exo_steady_state`. With `initval; g=0.2; end;` the matrices of every regime and the constant of the
binding ones are those of another point, and the path is wrong from the first binding period on. pydyn uses `oo_.exo_steady_state` (checked against Dynare on the same model
with the steady state of the exogenous variable written as a parameter, where Dynare is right); `replicate_dynare_bugs=True` reproduces Dynare. The warning
fires only when the derivatives or residuals at zero differ from those at the steady state.

<a id="dynare-bug-occbin-persistent-steady-state"></a>
## `occbin_solver` after a change of the steady state only (`occbin-persistent-steady-state`)

`+occbin/solver.m` keeps `sto_dr` and `sto_M` in persistent variables and calls `resol` again only if `M_.params` has changed. When only the steady state has moved (a new
`initval` value of an exogenous variable, then `steady`), the second `occbin_solver` returns the rules, the steady state (`oo_.occbin.simul.ys`, `oo_.dr`) and the paths of the
first. pydyn solves the model again; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires only when the new rules or steady state differ from
the kept ones.

<a id="dynare-bug-forecast-prefilter-var-list"></a>
## Forecast with `prefilter` and a `var_list` (`forecast-prefilter-var-list`)

With `prefilter`, `+forecasts/run.m` (lines 196-203) replaces the steady state by the data mean in the mean forecast of the observed variables, subtracting
`oo_.dr.ys(i_var_obs)`; `i_var_obs` is the observed variable's position in `var_list`, not in the declaration order that `oo_.dr.ys` has. The subtraction is
wrong unless `var_list` lists the observed variables in declaration order (it uses another variable's steady state), and it fails (nonconformant
arguments) when an observed variable is missing from `var_list`. pydyn subtracts the observed variable's own steady state and does not need the observed variables in
`var_list`; `replicate_dynare_bugs=True` reproduces both. The warning fires only when the steady state at the position differs from the variable's own, or a variable is missing.

<a id="dynare-bug-posterior-smoother-auxiliary-loglinear"></a>
## Posterior smoother statistics under `loglinear` (`posterior-smoother-auxiliary-loglinear`)

`prior_posterior_statistics_core.m` adds `log(SteadyState)` to the smoothed, updated and filtered series of every variable under `loglinear`, but the
auxiliary variables of lagged and led exogenous variables stay in levels in the smoother (as `store_smoother_results.m` writes them) and have steady state 0, so
their posterior draws are `-Inf` (and the statistics of the draws `-Inf` or `NaN`). pydyn keeps the smoother's levels for those variables (the smoothed
shock, as the frequentist smoother gives); `replicate_dynare_bugs=True` adds `log(SteadyState)` and reproduces the `-Inf`. The warning fires only for a model
with such a variable.

<a id="dynare-bug-backward-lagged-exogenous-history"></a>
## `backward_model.initialize` history of a lagged exogenous variable (`backward-lagged-exogenous-history`)

With empty initial conditions, `+backward_model/initialize.m` builds the history of the auxiliary variable of a lagged exogenous variable (type 3) from
`M_.exo_histval(M_.orig_endo_nbr+i)`, a linear index that has nothing to do with the exogenous variable (it is another variable's value, or out of bound). pydyn uses
the exogenous variable's own `histval` value; `replicate_dynare_bugs=True` reproduces the read (and its out-of-bound stop). The warning fires only when
the two values differ.

<a id="dynare-bug-pm3-filtered-variables-step"></a>
## Posterior `FilteredVariables` with `filter_step_ahead` (`pm3-filtered-variables-step`)

`prior_posterior_statistics.m` asks `pm3.m` for the "one step ahead forecast (filtered variables)", and `pm3.m` (line 108, `stock = squeeze(stock(1,:,1+1:1+n2,:))`) takes
the first listed element of `filter_step_ahead`, whatever it is, shifted by one period. `oo_.FilteredVariables` is therefore the one-step-ahead forecast only when
`filter_step_ahead(1)` is 1. pydyn builds it from the one-step-ahead forecast (computed on the side when 1 is not listed); `replicate_dynare_bugs=True` reproduces the
first-element read. The warning fires when the first listed element is not 1.

<a id="dynare-bug-pm3-k-step-ahead-variances"></a>
## Posterior `FilteredVariablesKStepAheadVariances` (`pm3-k-step-ahead-variances`)

`pm3.m` (line 324) fills `oo_.FilteredVariablesKStepAheadVariances` from `Mean_filter_step_ahead`, so it holds the means; `Var_filter_step_ahead`, computed a few lines earlier, is
unused. pydyn stores the variances over the draws; `replicate_dynare_bugs=True` stores the means. The warning fires whenever the k-step-ahead statistics are requested.

<a id="dynare-bug-check-calibrated-covariances-no-correlation"></a>
## Calibrated shock covariances when no correlation is estimated (`check-calibrated-covariances-no-correlation`)

`check_for_calibrated_covariances.m` looks for the calibrated off-diagonal entries of `M_.Sigma_e` inside `if estim_params_.ncx` (the block that removes the estimated
correlations), whereas the measurement-error entries are looked for after the matching `if estim_params_.ncn` block, whatever `ncn` is. With only standard deviations
estimated, `set_all_parameters.m` therefore rebuilds `Sigma_e` from the standard deviations and `M_.Correlation_matrix` (which only `corr` statements set) and drops
the covariances that were calibrated another way (`var e, u = 0.06;`). pydyn keeps their value; `replicate_dynare_bugs=True` drops them. The warning fires only when such a
covariance exists.

<a id="dynare-bug-mcmc-jumping-covariance-file"></a>
## `mcmc_jumping_covariance` file (`mcmc-jumping-covariance-file`)

The manual says that `mcmc_jumping_covariance = FILENAME` loads "an arbitrary user-specified covariance matrix" saved as `jumping_covariance`. `set_mcmc_jumping_covariance.m` stores
it in a variable called `hess` and returns `inv(hess./(hsd*hsd'))./(hsd*hsd')`, the inverse, as the covariance of the proposal. pydyn uses the matrix as the covariance (as the manual
says); `replicate_dynare_bugs=True` (or `pydyn.posterior.jumping_covariance(..., replicate_dynare_bugs=True)`; `as_dynare=True` is an explicit override that never warns)
inverts it. The warning fires when the inversion changes the matrix.

<a id="dynare-bug-dsge-var-sample-size"></a>
## DSGE-VAR sample size (`dsge-var-sample-size`)

`dsge_var_likelihood.m` takes `NumberOfObservations = dataset_.nobs`, but `makedataset` has added the `dsge_varlag` initial conditions to the dataset it hands over, while
`var_sample_moments.m` fits the VAR on the observations after them (`FirstObservation = dataset_.dates(1)+nlag`, so `Y` has `nobs - nlag` rows of that dataset). The prior sample size
`dsge_prior_weight*T`, the degrees of freedom and the divisor of `SIGMA_u_tilde` therefore count `nlag` observations the sums of cross products do not contain. pydyn uses the
number of observations the VAR is fitted on; `replicate_dynare_bugs=True` adds the `dsge_varlag` initial observations.

<a id="dynare-bug-posterior-measurement-error-cholesky"></a>
## Posterior forecast measurement errors (`posterior-measurement-error-cholesky`)

`prior_posterior_statistics_core.m` (lines 475-477) draws the measurement errors of the posterior forecast as `chol(M_.H)*randn(nxs,horizon)`; `chol` is the upper factor
`U` with `U'U = H`, so the draws have covariance `U*U'`, which is not `H` when the measurement errors are correlated (its structural-shock twin at line 714 uses
`chol_S'`, and `+forecasts/stochastic_classical.m` draws `randn'*chol(H)`, both right). pydyn uses `U'`; `replicate_dynare_bugs=True` reproduces Dynare's draw. The warning
fires only when the measurement errors are correlated.

<a id="dynare-bug-particle-resampling-threshold"></a>
## Particle filters: `resampling_threshold` (`particle-resampling-threshold`)

The manual says that, with `resampling=generic`, resampling is triggered when the effective number of particles is less than `resampling_threshold` times the total number of
particles. `sequential_importance_particle_filter.m` (line 113), `auxiliary_particle_filter.m`, `conditional_particle_filter.m` (`T`) and `gaussian_filter.m` compare it with
`resampling_threshold*sample_size`, the number of periods of the sample. pydyn uses the number of particles; `replicate_dynare_bugs=True` reproduces Dynare. The warning
fires when the two thresholds give a different decision.

<a id="dynare-bug-particle-sis-generic-no-resampling"></a>
## `sis` with `resampling=generic` (`particle-sis-generic-no-resampling`)

`sequential_importance_particle_filter.m` moves the particles to `tmp(mf0,:)` only in the branch `elseif ParticleOptions.resampling.status.none`: with `resampling=generic`
and no resampling in a period (the effective number of particles above the threshold) the state vectors stay those of the previous period, so the next period's prediction
starts from the old states. pydyn moves them; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires in a period without resampling.

<a id="dynare-bug-particle-stratified-resampling"></a>
## `resampling_method=stratified` (`particle-stratified-resampling`)

`resample.m` calls `traditional_resampling(particles, weights, rand(size(weights)))` with `weights` a column, and `traditional_resampling.m` computes
`fliplr(cumprod(noise.^(1./(number_of_particles:-1:1))))`: a column to the power of a row is an N x N matrix, so the sorted uniforms are the cumulative products of the uniforms
and nearly all particles receive index 1. pydyn takes the power element by element (the order statistics of N uniforms); `replicate_dynare_bugs=True` reproduces Dynare. The
warning fires at every use of the stratified method.

<a id="dynare-bug-particle-apf-student-weights"></a>
## `apf` first-stage weights (`particle-apf-student-weights`)

`auxiliary_particle_filter.m` computes `z = sum(PredictionError.*(H\PredictionError),1)`, a squared Mahalanobis distance, and then uses `(z.^2)./ddl` in a Student-t density: the
distance enters to the fourth power. The density is that of one variable although there are several, and its scale is the measurement-error covariance `H` alone, although the prediction errors at zero
innovations also contain the effect of the shocks. The first stage then gives all the weight to a few particles. This does not bias the estimator of the likelihood, but raises its variance (its logarithm is then
far too low). pydyn uses the multivariate Student density with 3 degrees of freedom and scale `ghu*Q*ghu' + H`, in logarithms; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-nlkf-predictive-density"></a>
## `nlkf`: density of the observations (`nlkf-predictive-density`)

`nonlinear_kalman_filter.m` updates the state with the predictive variance of the observations but takes as density of period t the weighted sum over the sigma points of `N(y; y_i, H)`, with the measurement-error
covariance only. The likelihood is wrong for every model, a linear one included: -997 log points on a model with 2 states, 2 shocks, 2 observables, 120 periods and measurement errors of 10% of the standard
deviation of the series (-5 with 50%). pydyn uses the predictive density `N(y; E[y], V[y])` of the update, and equals the Kalman filter on linear models; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-gf-measurement-timing"></a>
## `gf`: timing of the measurement density (`gf-measurement-timing`)

`gaussian_filter.m` draws particles (or sigma points) for the state of period t and evaluates the density of `y(t)` with `measurement_equations.m`, which iterates them one period ahead without shocks: that is
`E[y(t+1)|s(t)]`, whereas in Dynare's reduced form `y(t)` is a function of `s(t-1)` and of the shocks of t. The likelihood and the filtered moments are wrong (-361 log points on the linear model above). It also
takes the square root of `H` element by element (complex numbers with correlated measurement errors) and stops when a covariance has reduced rank. pydyn builds the Gaussian proposal, and evaluates the importance
weights, on `(s(t-1), e(t))`, and equals the Kalman filter on linear models; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-gmf-measurement-timing"></a>
## `gmf`: timing and random components (`gmf-measurement-timing`)

`gaussian_mixture_filter.m` has the timing error of `gaussian_filter.m`, and keeps, for the next period, components selected by a random permutation of a resampling index (the likelihood of a filter
without draws then depends on random numbers). -375 log points on the linear model above. pydyn runs a Gaussian sum filter: each component is updated with the corrected Gaussian filter and its weight is multiplied by
its density of `y(t)`. `distribution_approximation=montecarlo`, an error in Dynare 7.2, then works too. `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-gmf-component-covariances"></a>
## `gmf`: initial mixture (`gmf-component-covariances`)

The initial components have the initial covariance divided by their number (`temp/sqrt(G)`) and means only a tenth of a standard deviation apart, so the mixture has about a fifth of the initial variance with the default 5
components. pydyn's initial mixture has the mean and the covariance of the initial distribution; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-gmf-shock-mixture-variance"></a>
## `gmf`: variance of the shocks (`gmf-shock-mixture-variance`)

With `mixture_structural_shocks=1`, the default, the shocks are a mixture whose means are the sigma points of `N(0,Q)` and whose components all have the covariance `Q`: the mixture has covariance `2Q`; with values above 1 the
components have covariance `Q/w_i`, which is larger still. pydyn uses `N(0,Q)` and refuses values above 1; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-cpf-proposal-state-space"></a>
## `cpf`: proposal (`cpf-proposal-state-space`)

`conditional_particle_filter.m` draws the state of period t from a Gaussian approximation of its distribution given `s(t-1)` and `y(t)`. With fewer shocks than states (most models) this distribution is singular: the Cholesky
factorisation fails (`LIK = -Inf`) or succeeds by rounding. In a nonlinear model the drawn states do not satisfy the law of motion. pydyn builds the proposal for the shocks and moves the particles with the law of motion;
`replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-cpf-murrayjonesparslow-timing"></a>
## `cpf_weights=murrayjonesparslow` (`cpf-murrayjonesparslow-timing`)

The weights use the density of `y(t)` at `E[y(t+1)|s(t)]` (see `gf-measurement-timing`), and with `proposal_approximation=cubature` or `montecarlo` the predicted state variance is a (points x points) matrix. pydyn uses the exact importance
weights (an unbiased estimator of the likelihood) with all three approximations; `replicate_dynare_bugs=True` reproduces Dynare (and refuses the last two). Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-particle-smooth-resampling"></a>
## `resampling_method=smooth` with several states (`particle-smooth-resampling`)

`multivariate_smooth_resampling.m` orthogonalises the particles with uncentred, unweighted moments, resamples every component separately with a sorted output and pairs the components by rank, so all the new particles lie
on one monotone curve. pydyn whitens them with their weighted mean and covariance, fixes the signs of the eigenvectors and pairs the components at random; `replicate_dynare_bugs=True` reproduces Dynare. The corrected
method keeps the mean and the covariance but not nonlinear dependence between the states: prefer `kitagawa` when the model is strongly nonlinear. The warning fires with two or more states. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-particle-pruned-initial-state"></a>
## Particle filters with pruning: initial state (`particle-pruned-initial-state`)

`sequential_importance_particle_filter.m` and `auxiliary_particle_filter.m` set the pruned components of the initial particles to the whole state (`StateVectors_ = StateVectors`, or `repmat(StateVectors,3,1)` at order 3). At order 3
the MEX file adds the three components, so the filter starts at three times the deviation from the steady state; at order 2 the first-order component, whose mean is zero, contains the constant `ghs2/2`. In pydyn the
components add up to the initial state: first order = the Gaussian deviation, second order = the constant, third order = 0; `replicate_dynare_bugs=True` reproduces Dynare. Merge request !2672 instead draws from the ergodic
moments of the pruned system (`docs/NONLINEAR_FILTERS.md` says why pydyn does not).

<a id="dynare-bug-nonlinear-singular-initial-covariance"></a>
## Singular covariance of the initial states (`nonlinear-singular-initial-covariance`)

`non_linear_dsge_likelihood.m` rejects the parameters (info 201) when `chol` fails on the covariance of the initial states. It is legitimately singular when some states are exact functions of the others (lagged variables, growth
rates), and whether `chol` notices depends on rounding. pydyn accepts a positive semi-definite matrix; `replicate_dynare_bugs=True` rejects it. The warning fires when `chol` fails on a semi-definite matrix. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-particle-initialization-2-finite-check"></a>
## `nonlinear_filter_initialization=2`: exploding simulations (`particle-initialization-2-finite-check`)

The test `any(any(isnan(y_))) || any(any(isinf(y_))) && ~options_.pruning` binds `&&` first, so that with pruning an infinite simulated state is accepted. pydyn rejects every non-finite value (info 202);
`replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-dynare-solve-block-columns"></a>
## `dynare_solve` blocks of a structurally singular system (`dynare-solve-block-columns`)

With `solve_algo=2` or `4` (the default), `dynare_solve.m` decomposes the Jacobian with `[j1,j2,r,s] = dmperm(fjac)` and solves the blocks from the last to the first; for block `i` it computes
`blockcolumns = s(i+1)-s(i)` but then passes `j1(j)` and `j2(j)` with `j = r(i):r(i+1)-1`: the columns of the block are `j2(s(i):s(i+1)-1)`. The two agree when every block is square. When
the static Jacobian is structurally singular (a continuum of steady states, e.g. a unit root whose static equation is `0 = 0`) the leading block has more columns than rows, so Dynare's solver runs on its
first columns only and the blocks after it get columns shifted by the difference (the steady state then stays at the initial value of some variables, or Dynare fails). pydyn selects each block's own columns;
`replicate_dynare_bugs=True` reproduces Dynare. The warning fires when a non-square block is solved.

<a id="dynare-bug-kernel-density-repeated-draws-tolerance"></a>
## Bandwidth correction for repeated draws (`kernel-density-repeated-draws-tolerance`)

The kernel densities of the posterior (`oo_.posterior_density`, the `density` fields of `oo_.SmoothedVariables`, `UpdatedVariables`,
`FilteredVariables`, the forecasts, `oo_.PosteriorTheoreticalMoments` ...) use `mh_optimal_bandwidth.m`, which multiplies the bandwidth by
the Skold-Roberts correction for the repeated draws of a Metropolis-Hastings chain (`correction^(1/5)` for `bandwidth=0`, inside the
plug-in for `-1`). Dynare's `correction_for_repeated_draws` counts the repeats on the sorted values of each series: a value counts as a
repeat of the ones before it when `data(j)-data(i) < 2*eps`, an absolute tolerance. Two consequences:

- *Scale dependence.* Distinct values closer than `4.4e-16` count as repeats, so a variable of magnitude `1e-3` gets near-ties that the
  same variable times 100 does not: the bandwidth of `100*x` is not 100 times the bandwidth of `x`.
- *Platform dependence.* A value derived from the parameters (a smoothed variable, a theoretical moment) is the same for two identical
  parameter draws only if both evaluations give the same bits, and two different draws can give values a few ulps apart; whether a pair falls
  on either side of `2*eps` is last-bit noise, which differs between Octave and MATLAB, between BLAS libraries, and between Dynare and pydyn
  (on `dennis_1_estim`, 1,592 densities, Octave sees 28,391 exact ties and 17,579 near-ties, and pydyn's count of exact ties differs from
  Octave's in 1,026 of the series). Where the values at a draw also depend on a tolerance or on the previous solution (the discretionary policy
  solver starts from the previous draw's solution), identical draws give values that differ by more than `2*eps` and Dynare's count finds
  almost none of the chain's repeats.

The repeats Skold and Roberts correct for are those of the chain: the rejected proposals, where the sampler stays on the same parameter
vector (and, for the sub-draws, the draws picked more than once). pydyn counts them on the parameter draws behind the values: the correction is
`sum_g k_g^2 / n` over the groups of `k_g` identical parameter vectors among the `n` draws (sub-draws for the smoother, forecast and moment
densities), the value Dynare's sum gives for exact repeats (a run of `k` equal values adds `k^2`). It does not depend on the order, the
scale or the rounding of the values, and one value serves every density computed from the same draws. The point forecasts
(`PointForecast`, `PointForecastME`) add a path of shocks drawn for each sub-draw: the draws behind those values are the (parameter draw,
shock path) pairs, all distinct, so their correction is 1. The prior densities (`prior_posterior_statistics('prior', ...)`, the prior
moments) count on the prior draws, which have no repeats (correction 1).

Size. Where the values are exact functions of the parameters (a first-order model solved afresh at each draw) the two counts agree: on an
AR(1) estimation with `smoother`, `forecast` and `moments_varendo` none of the 115 densities changes. They differ where two distinct draws
give values within `2*eps` (rare), and where identical draws do not give identical values: on `dennis_1_estim` (discretionary policy) the
correction of 1,590 of the 1,592 densities goes from Dynare's 1.0 to 1.34 (median 1.15) to pydyn's 4.5 or 5.7 (the two sets of 1,000
sub-draws of a chain with many rejections), so those bandwidths widen by 27% to 42% (`correction^(1/5)`, median 31%); the two parameter
densities do not change. Only the `density` fields change: means, medians, variances, HPD intervals and
deciles do not use the bandwidth. `replicate_dynare_bugs=True` (or `pydyn.posterior.RepeatedDraws(theta, replicate=True)` for
`pydyn.posterior.posterior_moments`) reproduces Dynare's rule. The warning fires when the two corrections differ for a density computed. The
MATLAB-callable `mh_optimal_bandwidth` (a `.mod` file calling it directly) keeps Dynare's rule: it receives the values only, not the draws
behind them.

`bandwidth=-2` (local bandwidths) is refused: in Dynare 7.2 that branch of `mh_optimal_bandwidth.m` refers to the undefined variable `n`
and stops with an error.

<a id="dynare-bug-planner-objective-order2-wyu-kron"></a>
## Cross term of the order-2 planner objective (`planner-objective-order2-wyu-kron`)

At order 2, `evaluate_planner_objective.m` writes the conditional welfare as `Wbar + Wy*yhat + Wu*u + Wyu*kron(yhat,u) + ...`
and builds `Wyu = Uyy*kron(gu,gy) + Uy*gyu + beta*(Wyy*kron(Gu,Gy) + Wy*Gyu)`. `gyu` and `Gyu` (`ghxu`) have the layout
`kron(y,u)` (y slow), the two Kronecker products have `kron(u,y)` (u slow), so with several shocks and several predetermined
variables the cross terms of the conditional welfare are mixed up (with one shock or one predetermined variable the two layouts
coincide; the unconditional welfare does not use `Wyu`; found by JDyn). pydyn uses `kron(gy,gu)` and `kron(Gy,Gu)` (`Uyy` and `Wyy` are
symmetric); the corrected conditional welfare equals the discounted second-order pruned expectation of the utility from the
given initial state to round-off (`tests/test_wyu_kron.py`). `replicate_dynare_bugs=True` keeps Dynare's products. The warning
fires when the model has several shocks and several predetermined variables.

<a id="dynare-bug-planner-objective-det-shocks-empty-exo-simul"></a>
## Initial shock of the planner objective with deterministic shocks (`planner-objective-det-shocks-empty-exo-simul`)

When the model has deterministic shocks (`shocks; var e; periods 1; values ...;`), `evaluate_planner_objective.m`'s
`get_initial_state` first tests `all(oo_.exo_simul(1,:)==0)` (to warn that simulated values are ignored) and only then builds the
first-period shock from `M_.det_shocks`. `oo_.exo_simul` is empty until some `stoch_simul` has run (afterwards it is a zero array), so
`osr` with a `planner_objective`, whose objective calls `evaluate_planner_objective` at every evaluation, stops in Octave with
"oo_(1,_): out of bound 0 (dimensions are 0x0)" when no `stoch_simul` precedes it (checked with Octave 8.4). pydyn goes on with
the deterministic shocks of period 1, which is exactly what the rest of `get_initial_state` computes (the exogenous steady state with
the shocks of period 1 written over it; other periods ignored with Dynare's message), and what Dynare gives when `oo_.exo_simul` is
non-empty. `replicate_dynare_bugs=True` stops at the `osr` statement with Dynare's message. A later `evaluate_planner_objective`
statement is not affected (the `stoch_simul` that `osr` ends with has filled `oo_.exo_simul`).

<a id="dynare-bug-osr-initial-check-vector-info"></a>
## OSR's check of the initial values (`osr-initial-check-vector-info`)

`osr/run.m` evaluates the objective at the initial values of `osr_params` and calls `print_info` when `info~=0`. But
`osr.objective` returns `info` as a vector whose third element is 0 (it sets `info(4)`), and an `if` on a vector holds only when
every element is non-zero. So the branch never runs: when the model cannot be solved at the initial values, Dynare prints "OSR:
Initial value of the objective function: 1e+08", minimises the penalised objective (`osr.objective` keeps `exit_flag = 1`, so
csminwel goes on from `1e8 + info(4)`), and stops only in the final `stoch_simul` (checked with Octave 8.4; found by JDyn). pydyn
stops at the initial evaluation with `print_info`'s message, unless `noprint`. `replicate_dynare_bugs=True` runs as Octave does.

<a id="dynare-bug-aim-code-to-info"></a>
## AIM failure codes (`aim-code-to-info`)

When AIM cannot solve the model (`aimcode` 2 to 5: too many or too few large roots, singular `q(:,right)`),
`AIM_first_order_solver.m` prints "Error in AIM: aimcode=..." and converts the code with `convertAimCodeToInfo(aimCode)`, but its
variable is `aimcode`: Octave stops with "'aimCode' undefined" (checked with Octave 8.4, in `stoch_simul` and at the first failed
evaluation of an estimation). pydyn returns the info code the function was written to return (102 to 105, `info(2) = 1e8`), so
`stoch_simul` stops with `get_error_message`'s text ("Aim: too few explosive roots: indeterminacy" ...) and an estimation penalises
the point, as Dynare does with the variable name corrected (checked against Octave with that one change, bit for bit).
`replicate_dynare_bugs=True` stops with Octave's error. Codes 35, 45 and 61 to 64 stop with "Error in AIM: aimcode=..." in both.

<a id="dynare-bug-posterior-draw-qz-retry"></a>
## Retry of a posterior draw with a looser `qz_criterium` (`posterior-draw-qz-retry`)

`prior_posterior_statistics_core.m` (the posterior smoother, filter and forecasts over the MCMC draws) computes the decision rules at each
draw; when they fail the Blanchard-Kahn conditions (info 3 or 4) it loosens its local `qz_criterium` to `1 + (qz_criterium - 1) * 10` (kept
for the later draws; the comment speaks of big models whose conditions were checked on the restricted state space) and computes them
again, but that call is `compute_decision_rules(M_, opts_local, oo_)`: `oo_` in place of the decision rules and no steady state, so
Octave stops with "'endo_steady_state' undefined" at the first such draw (checked with Octave 8.4). pydyn does the retry: the draw is
smoothed with the looser criterium (and so are the later draws); if it fails again, Dynare's lines "One of the draws failed with the
error: ..." and `DsgeSmoother`'s message stop the run. Both outcomes match Octave 8.4 with line 233 given the steady state
(`oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state`), to the last bit in Octave mode. The library's
`posterior_smoother_statistics` and `posterior_forecast` do the same retry. With the default `lik_init=1` the criterium is `1-1e-6`
(`select_qz_criterium_value.m`), so the retry uses `1-1e-5`. `replicate_dynare_bugs=True` stops with Octave's error.

<a id="dynare-bug-estimation-init-logged-steady-state"></a>
## Logged steady state at `calib_smoother`, `prior` and `dynare_estimation_init` (`estimation-init-logged-steady-state`)

`stoch_simul(loglinear)` stores the logs of the steady state in `oo_.steady_state` and sets `options_.logged_steady_state = 1`; the next
`stoch_simul` and `estimation` (`dynare_estimation.m`) undo it. `calib_smoother` (`evaluate_smoother.m`), `prior` (`cli/prior.m`) and a direct
call of `dynare_estimation_init` reach `dynare_estimation_init.m` without that step, so its `evaluate_steady_state` starts the steady-state
search from the logged values, and the flag stays set. A variable whose steady state is 1 starts from 0, where a model with `log(a)` cannot be
evaluated: Dynare then stops with "The steady state has NaNs or Inf." (after "dynare_estimation_init:: The steady state at the initial
parameters cannot be computed."); otherwise the search may still converge, to the steady state or within the solver's tolerance of it from
another starting point. pydyn undoes the logged steady state first, as `estimation` does. `replicate_dynare_bugs=True` keeps the logged values
as the starting point and the flag, as Dynare (checked against Octave 8.4: the same error, or the same steady state to the last bit).

<a id="dynare-bug-slice-modes-rotated-initial-states"></a>
## Slice sampler with several modes and `draw_init_state_with_rotated_slice` (`slice-modes-rotated-initial-states`, noted only)

With several modes (`mode_files`) the rotated slice sampler moves along the lines between them. `slice_sampler.m` then draws the estimated
initial states along directions of their own (`sampler_options.V1`) with the same function, but the modes are still set and
`rotated_slice_sampler.m` prefers them to `V1`. With more lines between modes than directions of the states, Octave stops there
("rthetaprior(3,_): out of bound 2"). Otherwise it moves the other parameters' modes' lines with the states' widths and bounds, and stops
at the next statement (`slice-init-state-missing-ys0`: "structure has no member 'nvx'"), so Dynare 7.2 returns no draws in either case
(2, 3 and 7 modes run with Octave 8.4). pydyn leaves the modes out of the two draws of the initial states and keeps them for the steps
before and after. There is no switch; with `replicate_dynare_bugs=True` the run stops through `slice-init-state-missing-ys0` (with more
lines than directions, where Dynare's message is the index one). Found by the audit of 29 December.

<a id="dynare-bug-smoother-uncertainty-corr-me"></a>
## Smoothed state uncertainty with correlated measurement errors (`smoother-uncertainty-corr-me`, noted only)

With correlated measurement errors and the univariate smoother (`kalman_algo` 2 or 4, or after a singular forecast-error covariance) `DsgeSmoother.m` adds the errors to the state
vector and cuts them out of its results, except `state_uncertainty0` and `alphahat0`: with `smoothed_state_uncertainty`, `store_smoother_results.m` stops with
"=: nonconformant arguments (op1 is 3x3, op2 is 5x5)" (checked with Octave 8.4). pydyn returns the uncertainty of the model's variables, in both modes. This covers `kalman_algo=4`, the
diffuse filter, as well as `kalman_algo=2`: pydyn's numbers there equal those of the multivariate smoother (`kalman_algo=3`) to about 1e-13.

Other Dynare behaviour that pydyn reproduces on purpose, without a switch (so without a warning), is listed with the module that does it (e.g.
`pydyn/posterior_moments.py`). One more: the pruned theoretical moments of `stoch_simul` assign into `oo_.gamma_y` cell by cell
(`disp_th_moments_pruned_state_space.m`), so cells a previous `stoch_simul` left beyond the ones they set survive (`pydyn/results_oo.py`).

<a id="dynare-bug-gsa-fit-at-mode-mixes-series"></a>
## The fit of the observed series at the mode (`gsa-fit-at-mode-mixes-series`)

`sensitivity(rmse=1)` also computes the fit (RMSE and R2) at the posterior mode and mean. The forecasts come as a matrix (series, time) that is reshaped to
(time, series) without being transposed, so with two or more series the forecasts are attributed to the wrong series and dates. pydyn transposes;
`replicate_dynare_bugs=True` gives Dynare's numbers.

<a id="dynare-bug-gsa-first-likelihood-data"></a>
## A second sensitivity command with other data (`gsa-first-likelihood-data`)

`evaluate_likelihood.m` keeps the first data set it reads (`persistent dataset_`), so the posterior kernel at the draws of a later command is that of the
first data. pydyn uses the data of the command; `replicate_dynare_bugs=True` keeps the first.

<a id="dynare-bug-gsa-loglinear-r2-levels"></a>
## R2 with `loglinear` in the sensitivity analysis (`gsa-loglinear-r2-levels`)

The series are in logs and the steady state they are centred with is in levels, so the R2 is too high. pydyn centres with the logged steady state; `replicate_dynare_bugs=True` does as Dynare.

<a id="dynare-bug-gsa-screening-tex-names"></a>
## TeX names in the screening charts (`gsa-screening-tex-names`)

`reduced_form_screening.m` looks up the TeX name of an estimated parameter by its number in `M_.params`, not by its position among the estimated ones: the bars
of the Morris charts carry other parameters' names. pydyn labels each bar with its own parameter; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-gsa-single-series-first-parameter"></a>
## Trade-off figure with one observed series (`gsa-single-series-first-parameter`)

With one series `squeeze` returns a column, and the figure always shows the first parameter instead of the ones that matter for the fit. pydyn shows the
significant parameters; `replicate_dynare_bugs=True` shows Dynare's.

<a id="dynare-bug-gsa-reduced-form-needs-tex"></a>
## Reduced-form analyses without `options_.TeX` (`gsa-reduced-form-needs-tex`)

Reduced-form mapping with `threshold_redform` and screening of reduced-form coefficients read TeX names that are only filled with `options_.TeX=1`, and stop
without it. pydyn runs them with plain names; `replicate_dynare_bugs=True` stops as Dynare.

<a id="dynare-bug-gsa-likelihood-only-stops"></a>
## `rmse=1, lik_only=1` (`gsa-likelihood-only-stops`)

Dynare always stops: it plots an R2 that it has not computed (`'r2_MC' undefined`). pydyn runs, without that plot; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-gsa-screening-prior-file"></a>
## `morris=1` with `neighborhood_width` (`gsa-screening-prior-file`)

The screening reads `<fname>_prior.mat`, and the sample of this run is in `<fname>_mc.mat`: Dynare stops (or reads the file of an earlier run). pydyn reads
the sample of the run; `replicate_dynare_bugs=True` reads `_prior.mat`.

<a id="dynare-bug-mom-j-test-includes-penalty"></a>
## J test with a penalised estimator (`mom-j-test-includes-penalty`)

When the last weighting matrix is not the optimal one, `Jtest.m` evaluates the objective again with the optimal matrix and takes the value that was minimised,
which with `penalized_estimator` includes the distance of the parameters from their priors. pydyn takes the distance of the moments only; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-mom-gmm-calibrated-measurement-error"></a>
## GMM leaves out calibrated measurement errors (`mom-gmm-calibrated-measurement-error`)

`shocks; var y; stderr 0.3; end;` with `y` observed says that the data hold `y` plus noise. `method_of_moments(mom_method=SMM)` adds
that noise to its simulation; with `mom_method=GMM` Dynare 7.2 computes the model's moments without it, and without a message, while
it refuses *estimated* measurement errors with GMM. The estimates then make the structural shocks carry the noise. In a model with
`var y; stderr 0.3;`, Octave gives the same `E[y*y]` (0.0270157) with and without the line, the error variance being 0.09.

pydyn adds the variances and covariances of the calibrated errors (`M_.H`) to the contemporaneous second moments of the observed
variables, centred or not, at orders 1, 2 and 3. Means and products of different periods do not contain them, and they do not depend on
the estimated parameters, so the analytic derivatives are unchanged; the weighting matrix, the J test and the standard errors follow
from the corrected moments. Estimated measurement errors stay refused with GMM, as in Dynare. `replicate_dynare_bugs=True` reproduces
Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-mom-smm-variance-factor"></a>
## SMM's correction for simulation noise (`mom-smm-variance-factor`)

SMM compares data moments with moments of a simulation that is `tau = simulation_multiple` times as long as the data. Theory (Duffie and Singleton 1993;
Ruge-Murcia 2012, *Journal of Economic Dynamics and Control* 36): with `g_T = m_T - (1/(tau T)) sum m(theta)` the difference of the data and the simulated
moments, the two averages are independent, each with long-run covariance `S` per observation, so

<!-- derivation: the standard errors and the J statistic of SMM -->
    T Var(g_T) -> S + S/tau = (1 + 1/tau) S
    sqrt(T) (theta_hat - theta) -> N(0, (1 + 1/tau) (D'WD)^-1 D'W S W D (D'WD)^-1)
    W = S^-1:  J = T/(1 + 1/tau) g_T' S^-1 g_T -> chi2(moments - parameters)

(the minimisation removes `k = parameters` directions of `g_T`, whose covariance is `(1 + 1/tau) S / T`, so the quadratic form in `S^-1` has to be divided
by `1 + 1/tau`). So the variances carry the factor `1 + 1/tau` and the J statistic is divided by it. Dynare 7.2 stores the factor in
`options_mom_.mom.variance_correction_factor` and `standard_errors.m` looks for it in `options_mom_`: the standard errors are too small by
`sqrt(1 + 1/tau)`; had it been found, the line `T = T*factor` would have shrunk them further. `Jtest.m` multiplies by the factor, so the statistic is too
large by `(1 + 1/tau)^2`. A Monte Carlo of 500 data sets (two observed
series, two estimated parameters, five moments, so 3 degrees of freedom; `tau = 1`, `T = 8000`) gives the corrected statistic the mean 3.05 (standard error
0.11) and a rejection share of 0.050 at the 5% level. The estimates of the two parameters have the standard deviations 0.0136 and 0.0067; the mean standard
errors are 0.0136 and 0.0070 with the factor, 0.0096 and 0.0049 without it. In shorter samples (`T = 1000`) the mean of the statistic is below 3 (2.6 to 2.8).
pydyn applies the theory; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-mom-bounded-support-measurement-errors"></a>
## `bounded_shock_support` and measurement errors (`mom-bounded-support-measurement-errors`)

`run.m` writes the lower cut twice for the measurement errors, so values above 2 stay. pydyn cuts both sides; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-mom-duplicate-irf-periods"></a>
## A period given twice in `matched_irfs` (`mom-duplicate-irf-periods`)

`matched_irfs_blocks.m` means to check all the periods of a variable and shock, and checks the last entry only: `periods 1:2, 2:3` is accepted, and the later
value of period 2 silently replaces the earlier one. pydyn stops with Dynare's message; `replicate_dynare_bugs=True` accepts it.

<a id="dynare-bug-mom-irf-new-shocks-each-evaluation"></a>
## IRF matching above order 1 (`mom-irf-new-shocks-each-evaluation`)

`irf.m` draws new shocks at every call, so the objective differs between two evaluations at the same parameters (order 2: 0.02337 and 0.02351), and the
optimiser and the sampler work on a noisy function. pydyn draws the shocks once, from a generator seeded with `options_.mom.seed` (as SMM does its own), and
uses them in every evaluation, for the final responses too. The estimates then differ from Dynare's, and no longer depend on rounding.
`replicate_dynare_bugs=True` draws anew as Dynare does.

<a id="dynare-bug-mom-irf-table-row-names"></a>
## Row names of the table of matched responses (`mom-irf-table-row-names`)

The rows are named in the order of the `matched_irfs` entries, the numbers come by shock, observed variable and period. pydyn names each number;
`replicate_dynare_bugs=True` prints Dynare's table and warns. `oo_.mom` and `Results.matched_irfs_table()` are right in both.

<a id="dynare-bug-mom-jacobian-numerical-switch"></a>
## `analytic_jacobian` when the steady state file changes estimated parameters (`mom-jacobian-numerical-switch`)

The analytic derivatives are then wrong, and `run.m` switches to numerical ones (`analytic_derivation_mode=-2`) only with `analytic_standard_errors`.
pydyn switches for `analytic_jacobian` too; `replicate_dynare_bugs=True` does not.

<a id="dynare-bug-mom-prior-restriction-warning"></a>
## Warning about endogenous prior restrictions (`mom-prior-restriction-warning`)

The warning that they are ignored is meant for either kind and needs both (`&&`). pydyn warns for either; no numbers change.

<a id="dynare-bug-mom-order-3-stops"></a>
## `method_of_moments` at order 3 (`mom-order-3-stops`)

`order=3` or `k_order_solver` always stops in Dynare (`options_mom_` has no field `verbosity`). pydyn runs; `replicate_dynare_bugs=True` stops with Dynare's message.

<a id="dynare-bug-mom-analytic-standard-errors-stop"></a>
## `analytic_standard_errors` with a steady state file that changes parameters (`mom-analytic-standard-errors-stop`)

Dynare stops (`options_mom_` has no field `dynatol`). pydyn runs with numerical derivatives of the solution; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-mom-analytic-se-steady-state-parameters"></a>
## Analytic derivatives in `method_of_moments` when the steady state sets other parameters (`mom-analytic-se-steady-state-parameters`)

A `steady_state_model` block or steady-state file often computes a parameter from the estimated ones (the weight of leisure from a target for hours). The analytic
derivatives hold it fixed. `dynare_estimation_init.m` and `identification` compare all parameters and switch to numerical derivatives of the model
(`analytic_derivation_mode=-2`); `mom/run.m` looks at the estimated parameters only and says nothing. In a small RBC model Dynare's
`analytic_standard_errors` give 2.45 for a parameter whose standard error is 174.6 (computed with 50 digits; the numerical ones agree), and with `analytic_jacobian`
`mode_compute=4` stops at a distance of 4688, where the numerical gradient reaches 269. pydyn switches as the other two do, for GMM with either option (`analytic_jacobian`:
with an optimiser that takes a gradient), and only when such a parameter moves with the estimated ones; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-mom-irf-file-other-folder"></a>
## `irf_matching_file` in another folder (`mom-irf-file-other-folder`)

Dynare stops after the estimation, at `rmpath`. pydyn runs to the end; `replicate_dynare_bugs=True` stops there.

<a id="dynare-bug-mom-prior-restrictions-file"></a>
## `<fname>_prior_restrictions.m` (`mom-prior-restrictions-file`)

The file is registered and never called, and under Octave its presence breaks the saving of the results. pydyn warns that it is not used and saves;
`replicate_dynare_bugs=True` stops at the save.

<a id="dynare-bug-mom-simplex-penalized"></a>
## `mode_compute=13` with a penalised estimator (`mom-simplex-penalized`)

`mode_compute=13` is `lsqnonlin`, a least-squares method and not a simplex one, whatever the name of the bug says. It wants the same number of residuals at every point, and where the model cannot be solved `objective_function.m` returns those of the moments without
those of the penalty: Dynare stops ("nonconformant arguments"). pydyn returns all of them at the penalty value; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-mom-linear-higher-order-stops"></a>
## A linear model above order 1 (`mom-linear-higher-order-stops`)

`method_of_moments` with `order=2` or 3 on a model whose Hessian is zero: the decision rules are those of order 1, but GMM and SMM go on to read the second-order
ones (`structure has no member 'ghxx'`, `'ghs2'`). pydyn runs GMM, SMM and IRF matching at order 1 and says so; `replicate_dynare_bugs=True` stops GMM and SMM as Dynare does
and runs IRF matching. At `order=3` Dynare stops earlier, for every method (`mom-order-3-stops`).

<a id="dynare-bug-ident-autocovariance-derivative-lag"></a>
## Derivatives of autocovariances at order 3 (`ident-autocovariance-derivative-lag`)

`pruned_state_space_system.m` updates the covariance of the extended state before it differentiates the update, so its derivative is multiplied with the
covariance of the next lag (up to 54% off in `as2007`). Identification and the analytic derivatives of GMM. pydyn agrees with numerical derivatives;
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-ghuss-derivative-permutation"></a>
## Derivative of `ghuss` (`ident-ghuss-derivative-permutation`)

`get_perturbation_params_derivs.m` turns three indices of one term round instead of swapping two. pydyn agrees with numerical derivatives; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-fourth-moments-last-shock"></a>
## Fourth moments and the last shock parameter (`ident-fourth-moments-last-shock`)

At order 3 the derivative of the fourth moments of the shocks is taken for all shock parameters but the last (`<` for `<=`). `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-spectrum-shock-parameters"></a>
## Spectrum and the shock parameters at order 3 (`ident-spectrum-shock-parameters`)

With `analytic_derivation_mode` 0 and -2 the spectrum criterion lets the standard deviations and correlations move the covariance of the innovations only; at
order 3 the decision rules move as well. `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-dynamic-rank-third-derivatives"></a>
## Rank test on the dynamic model at order 3 (`ident-dynamic-rank-third-derivatives`)

`get_jacobians.m` puts the derivatives of the second derivatives where those of the third belong. `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-spectrum-rank-rounding"></a>
## Rank of the spectrum criterion (`ident-spectrum-rank-rounding`)

The criterion is the sum over the frequencies of `dOmega'*dOmega`, and its rank is taken with a tolerance that ignores the rounding of that sum: rounding error
counts as identified parameters (a model that identifies 1 parameter gives 3 with `grid_nbr=5000`, 1 with 100). All orders. pydyn takes the rank from the
derivatives at all the frequencies stacked (`K'K` is the same matrix, and the rounding in `K` is that of the derivatives), with the tolerance Dynare uses for a
Jacobian (`max(size)*eps(norm)`, or `tol_rank` if set). Only where the two ranks differ does anything change, and `dSPECTRUM` itself is Dynare's. With
numerical derivatives (`analytic_derivation_mode` -1, -2) Dynare's test stands, since their rounding error is far above the tolerance of a stacked matrix.
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-prior-mc-one-observable"></a>
## `prior_mc` with one observed variable (`ident-prior-mc-one-observable`)

Dynare stops ("MOMENTS(4): out of bound 3"). pydyn runs; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-ident-one-endogenous"></a>
## Analytic derivatives with one endogenous variable (`ident-one-endogenous`)

`legacy_dynamic_g1.m` puts `find(M_.lead_lag_incidence')'` next to the columns of the shocks. With one endogenous variable it is a column and Dynare stops
("horizontal dimensions mismatch"): `identification`, `estimation(analytic_derivation)`, `method_of_moments(analytic_standard_errors)` and the other users of the
analytic derivatives. pydyn runs; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-ident-prior-mc-one-row-stop"></a>
## `prior_mc` with one derivative (`ident-prior-mc-one-row-stop`)

Where one row of derivatives is non-zero and there is one parameter to differentiate, `vnorm` of the 1x1 block stops ("idx(1): out of bound 0"). pydyn runs;
`replicate_dynare_bugs=True` stops.

<a id="dynare-bug-ident-prior-mc-one-row-norm"></a>
## `prior_mc` with one non-zero row of derivatives (`ident-prior-mc-one-row-norm`)

With one row and several parameters, `vnorm` runs along the row: `si_dDYNAMICnorm`, `si_dREDUCEDFORMnorm` (and `si_dMOMENTSnorm`) give each parameter the norm over
all of them. pydyn takes the norm of each column, as `analysis.m` does at a single point; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-lik-init5-initial-covariance-derivative"></a>
## Initial covariance under `lik_init=5` in identification (`ident-lik-init5-initial-covariance-derivative`)

`compute_analytic_derivation_info` (`dsge_likelihood.m`) differentiates the initial covariance for `lik_init=1` only. With `lik_init=5` its stationary block is
the Lyapunov solution of the stationary states, which moves with the parameters, so the asymptotic Hessian of the identification strength is wrong: a model
without unit root, where the covariance is that of `lik_init=1`, gives other strengths (up to 0.3% in the case tested). pydyn differentiates the stationary
block; the block of the unit roots (`Harvey_scale_factor`) is constant. `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-leftover-filter-options"></a>
## Options left over from an estimation (`ident-leftover-filter-options`) - noted

`identification` reads `options_` as the estimation before it left it: with `diffuse_filter` it prints a warning and stops ("analytic derivation is incompatible
with diffuse filter"), with `fast_kalman_filter` or `heteroskedastic_filter` it stops too. pydyn ignores such a setting, whether an estimation or an `options_`
line made it, says so once, and goes on (both modes). Written in the `identification` statement, the option does what it does in Dynare.

<a id="dynare-bug-ident-prior-mc-unnormalised"></a>
## `prior_mc` with `normalize_jacobians=0` (`ident-prior-mc-unnormalised`) - noted

`analysis.m` sets the non-zero rows of the spectrum and minimal-system Jacobians of a Monte Carlo draw only where it normalises them, and stops without.
pydyn takes the rows of the draw, as at a single point (both modes).

<a id="dynare-bug-ident-prior-range-unbounded-prior"></a>
## `prior_range=1` with an unbounded prior (`ident-prior-range-unbounded-prior`) - noted

`dprior` draws uniformly on (p3, p4) and draws again until inside the truncated prior: for gamma, inverse gamma, Weibull and normal priors p3 or p4 is infinite
unless given, and the loop does not end. pydyn stops before drawing and names the parameters. Dropping `prior_range` cures it, and so do finite p3 and p4 in `estimated_params` (both Dynare and
pydyn then run): for gamma and inverse gamma p3 is the lower shift and p4 does not enter the density; for a normal prior they truncate it.

<a id="dynare-bug-bvar-irf-impact-not-transposed"></a>
## BVAR impulse responses with Cholesky identification (`bvar-irf-impact-not-transposed`)

`irf.m` carries the rows of its first response forward, so a row must be the response of all the variables to one shock: a column of the lower Cholesky factor.
It starts from the factor itself, and all responses after the first period are wrong. pydyn starts from the transpose, so that the responses are the powers of the
companion matrix applied to the impact matrix. `SquareRoot` is symmetric and not affected. The figures and `sampled_irfs` are then indexed (shock, variable,
period). `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-bvar-irf-fields-swapped"></a>
## Names of the BVAR impulse responses (`bvar-irf-fields-swapped`)

`oo_.bvar.irf.<stat>.<variable>.<shock>` holds the response of the second name to the first. pydyn stores the response of `<variable>` to `<shock>`;
`replicate_dynare_bugs=True` reproduces Dynare. (At the impact period Dynare's two mistakes cancel, so correct this one together with the previous one.)

<a id="dynare-bug-bvar-prefilter-realized-values"></a>
## `bvar_forecast` with `prefilter` (`bvar-prefilter-realized-values`)

The forecasts are of demeaned series and the data after the sample are left in levels, so the RMSE is wrong. pydyn takes the same mean off both (also in
`forecast_data.realized_val` of `bvar.toolbox`); `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-bvar-one-draw-too-many"></a>
## Number of draws of `bvar_forecast` (`bvar-one-draw-too-many`)

It makes `bvar_replic + 1` draws and picks the bounds as if there were `bvar_replic`. pydyn makes `bvar_replic`; `replicate_dynare_bugs=True` one more.

<a id="dynare-bug-bvar-explosive-share-percent"></a>
## Share of explosive draws (`bvar-explosive-share-percent`)

A fraction is printed and called percent. pydyn prints the percentage; `replicate_dynare_bugs=True` the fraction.

<a id="dynare-bug-bvar-one-period-forecast"></a>
## `bvar_forecast` with `forecast=1` (`bvar-one-period-forecast`)

Mean, median and variance are not taken over the draws: every draw is returned. pydyn takes them; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-bvar-first-obs-needed"></a>
## BVAR without `first_obs` (`bvar-first-obs-needed`)

Every command stops, since the default of `options_.first_obs` is NaN. pydyn starts at the first observation; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-bvar-one-dummy-block"></a>
## One variable, one lag, `bvar_prior_omega=0` (`bvar-one-dummy-block`)

`varprior` stops on the size of its single block of dummy observations. pydyn runs; `replicate_dynare_bugs=True` stops.

## Semi-structural tools

These warn once per run of the `.mod` file; calls made afterwards from Python on the same workspace belong to that run. Details of the tools: [docs/SEMI_STRUCTURAL.md](SEMI_STRUCTURAL.md).

<a id="dynare-bug-surgibbs-wishart-scale"></a>
## `surgibbs`: scale of the inverse Wishart draw (`surgibbs-wishart-scale`)

`surgibbs.m` draws `Sigma` with the scale `inv(resid'*resid/nobs)` where `inv(resid'*resid)` is needed, so the posterior standard deviations are too small, by up to
`sqrt(nobs)` times (5.6 to 10 times with 100 observations). pydyn divides once; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-sur-standard-errors"></a>
## Standard errors of `sur` (`sur-standard-errors`)

Dynare uses `s2*inv(X'X)` with one pooled `s2`, the formula of an unweighted regression (.040, .031, .031 where GLS gives .012, .023, .020). pydyn returns
`sqrt(diag(inv(X'(vcv^-1 (x) I)X)))` at the covariance of the last iteration, and the t statistics with it; `replicate_dynare_bugs=True` reproduces Dynare. With one equation the two
formulas are the same and nothing is said.

<a id="dynare-bug-sur-durbin-watson"></a>
## Durbin-Watson statistic of `sur` (`sur-durbin-watson`)

Dynare takes the differences of the first equation's residuals only, over the sum of squares of all equations (1.71 where the equations have 2.98 and 3.06). pydyn takes
the differences within every equation; `replicate_dynare_bugs=True` reproduces Dynare. With one equation the two are the same.

<a id="dynare-bug-ols-term-sign-dropped"></a>
## A subtracted term without a parameter (`ols-term-sign-dropped`)

In `- diff(z)`, `- log(z)` or `- z/2` on the right-hand side the term is moved to the left-hand side without its minus sign (with `g*x - diff(z)` and a true `g` of 2
the estimate is 2.028). All the estimators. pydyn keeps the sign; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-contributions-parameter-names"></a>
## `plot_contributions`: parameters called `b`, `e`, `i`, `j` (`contributions-parameter-names`)

The function uses these names itself and overwrites the parameters: the figure is wrong, with no error (a contribution of 13.8 instead of -0.26). pydyn uses the
parameters; `replicate_dynare_bugs=True` reproduces Dynare, and also warns with the names concerned.

<a id="dynare-bug-surgibbs-tags-ignored"></a>
## `surgibbs` with a model name ignores the equation tags (`surgibbs-tags-ignored`)

All equations of the model are estimated, and a tag that does not exist passes. pydyn estimates the equations asked for; `replicate_dynare_bugs=True` reproduces Dynare.
Nothing is said when the tags list all the equations in their order.

<a id="dynare-bug-surgibbs-sigma-not-stored"></a>
## `surgibbs` does not store `M_.Sigma_e` (`surgibbs-sigma-not-stored`)

The covariance of the residuals is computed and dropped. pydyn stores it; `replicate_dynare_bugs=True` leaves `M_.Sigma_e` unchanged. An equation without a
residual has no place in `Sigma_e`: the matrix is then left as it is in both modes.

<a id="dynare-bug-dyn-ols-update-params"></a>
## `dyn_ols` with `update_params = false` (`dyn-ols-update-params`)

The parameters of the model change all the same. pydyn leaves them (the estimates are in `oo_.ols`); `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ols-parameter-named-i"></a>
## A parameter called `i`, `j` or `Inf` (`ols-parameter-named-i`)

`parse_ols_style_equation.m` tells numbers from names with `str2double`, which also reads `i`, `j` and, in any capitals, `Inf`, `Infi` and `Infj`. (The preprocessor refuses a parameter called `Inf` itself.) A parameter of one of
these names that multiplies a regressor is taken as that number. In `dyn_ols`, `sur`, `olsgibbs`, `surgibbs`, `pooled_ols` and `pooled_fgls`. With `y = i*x + b2*z + e1`,
Dynare returns complex estimates (`b2 = 0.3168 - 0.0316i` in a small case where 0.29485 is right) without an error; with `y = i*x + e1` it stops (`operator *:
nonconformant arguments`). pydyn treats the name as a parameter like any other. `replicate_dynare_bugs=True` does not reproduce Dynare here (its series would have to be
complex or infinite): the run stops and says so.

<a id="dynare-bug-gibbs-density-unsorted"></a>
## Bandwidth of the posterior densities of the Gibbs samplers (`gibbs-density-unsorted`)

The correction for repeated draws of `mh_optimal_bandwidth.m` expects sorted draws and gets them as sampled (0.444 where the sorted draws give 0.305). `olsgibbs`,
`surgibbs`. pydyn sorts them; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires when the two bandwidths differ.

<a id="dynare-bug-evaluate-lags-cut"></a>
## `equation.evaluate` cuts lags and leads at the ends of the range (`evaluate-lags-cut`)

The first periods of the requested range are NaN although the data hold the lags (the last ones with leads). pydyn takes them from the data;
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-residual-removed-as-text"></a>
## Removal of a residual by its text (`residual-removed-as-text`)

`cherrypick` and `equation.evaluate` take an estimation-only residual out of an equation as a piece of text, also inside longer names: removing `ex` turns
`b*ex1+u+ex` into `b*1+u+`. pydyn removes the whole name only (and writes 0 where it is a factor or an argument); `replicate_dynare_bugs=True` reproduces Dynare. The warning fires when
the two results differ.

<a id="dynare-bug-aggregate-loses-tags"></a>
## `aggregate` loses equation tags (`aggregate-loses-tags`)

When the equation's name holds a `:` or another non-word character, or there is no name, the whole tag line is replaced: `[name='eq:x', foo='bar']` becomes
`[name='x']`. pydyn replaces the name only; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ols-param-names-unchecked"></a>
## Unknown parameter names in `param_names` (`ols-param-names-unchecked`)

With one list of names per equation (`{{'c','nope'}}`), Dynare accepts an unknown name as soon as another name of the list is found. pydyn stops with Dynare's
message ("parameters specified in param_names (...) were not found"); `replicate_dynare_bugs=True` goes on.

<a id="dynare-bug-surgibbs-five-arguments"></a>
## `surgibbs` with five arguments (`surgibbs-five-arguments`)

The documented call stops with `'thin' undefined`. pydyn runs it with `thin = 1`; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-pooled-ols-no-common"></a>
## `pooled_ols` without common parameters (`pooled-ols-no-common`)

It announces OLS and stops in its call of `dyn_ols`. pydyn estimates equation by equation; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-contributions-lead-message"></a>
## `plot_contributions` on an equation with a lead (`contributions-lead-message`)

Dynare means to say that leads are not allowed, and the message itself stops with `'lineno' undefined`. pydyn stops with the intended message in both modes; with
`replicate_dynare_bugs=True` it adds what Dynare shows.

<a id="dynare-bug-kernel-density-grid-shift"></a>
## Posterior densities shifted on their grid (`kernel-density-grid-shift`)

`kernel_density_estimate.m` labels its `n` grid points (512) with `abscissa = linspace(lower_bound,upper_bound,n)`, so neighbouring points are
`(upper_bound-lower_bound)/(n-1)` apart, but bins the draws with `xa = (data-lower_bound)/(upper_bound-lower_bound)*number_of_grid_points`,
as if the step were `(upper_bound-lower_bound)/n`. A draw at `x` is put at `x + (x-lower_bound)/(n-1)`: the density is shifted upwards (and
stretched by `n/(n-1)`) by nothing at the lower end of the grid, about half a grid step in the middle and one step at the upper end. The grid
is 5/3 of the range of the draws, so with 512 points a step is 0.33% of that range: the mean of the estimated density is above the mean
of the draws by about 0.16% of their range.

pydyn bins the draws with `n-1` steps. This changes the `density` values (`oo_.posterior_density`, the `density` fields of the smoothed,
filtered, forecast and moment posteriors, the posterior plots, the densities of `olsgibbs` and `surgibbs`, and `kernel_density_estimate` called
from a `.mod` file); the abscissae, means, medians, variances, HPD intervals, deciles and bandwidths do not change.
`replicate_dynare_bugs=True` (or `pydyn.posterior.kernel_density_estimate(..., replicate_dynare_bugs=True)`) reproduces Dynare.

<a id="dynare-bug-occbin-initial-state-moved-twice"></a>
## `filter_initial_state` with an OccBin model (`occbin-initial-state-moved-twice`)

The block gives the state of period 0. With `lik_init = 1`, `dsge_likelihood.m` (line 258) hands the filter the prediction for period 1, `T a`. That is right for the ordinary Kalman filter.
The piecewise Kalman filter with `first_period_occbin_update = 1` (the default) takes what it gets for the state of period 0 and predicts period 1 itself, so the state moves
one period too far. `lik_init` 4 and 5 are alike. With `lik_init = 2` (line 284), with a later `first_period_occbin_update` and in the smoother Dynare is right. Found by JDyn; ruled by the owner on
30 December 2026.

Example: `x = 0.9 x(-1) + e`, `y = x + u`, `x(0) = 3`, ten observations, a constraint that is never reached. Exact log likelihood -12.6176; Dynare -12.8406, the exact value for a start
at 2.7 (`tests/test_occbin_initial_state.py`; the numbers of Dynare's estimation and smoother under Octave are reproduced there).

pydyn gives the filter the state of period 0; `replicate_dynare_bugs=True` gives Dynare's number. Dynare's OccBin particle filter (`ppf`) starts from the same state and is corrected with it.

The other filters: Dynare's inversion filter starts at the steady state and ignores the block, without a message ([`initial-state-block-ignored`](#dynare-bug-initial-state-block-ignored)).
pydyn starts it at the state of the block (in the example without measurement error -20.35 against -48.27); with `replicate_dynare_bugs=True` it does as Dynare. pydyn's own ensemble and particle filters take the block for the mean of the
states of period 0, with the unconditional covariance around it; at order 2 too the mean is exactly the stated value: it belongs to the first-order part, and the second-order part of a named state starts around 0. `obc_enkf_burnin` and `obc_pf_burnin` cannot be combined with the block.
Before 30 December 2026 all of pydyn's OccBin filters and the OccBin smoother ignored the block: repeat such estimates.

<a id="dynare-bug-occbin-lik-init-4-predicted-twice"></a>
## `lik_init = 4` with an OccBin model (`occbin-lik-init-4-predicted-twice`)

With `lik_init = 4` the covariance matrix at the start is the solution of the filter's Riccati equation: that of the prediction for a period given all data before it. The ordinary
Kalman filter starts period 1 with it. The piecewise Kalman filter with `first_period_occbin_update = 1` (the default) takes what it gets for the state of period 0 and predicts period 1
itself, so Dynare predicts twice (`dsge_likelihood.m`, case 4; `DsgeSmoother.m` likewise).

pydyn starts from the matrix after the update with the data of period 0, `P - P Z' (Z P Z' + H)^-1 Z P`. The filter's prediction for period 1 is then `P` again, in the
regime of period 1: a constraint that binds there has its own. Where no constraint binds, the likelihood is the ordinary filter's and the smoother the linear one.

Example (`tests/data/occbin_lik_init`, 25 observations, a constraint that is never reached): ordinary filter -46.9868, pydyn -46.9868, Dynare -46.0483. Found by JDyn: linear filter -305.8875,
Dynare's OccBin -305.9441. With a constraint that binds the start can also change the regime of the first period (-45.7774 and -39.5027 in the same model).

With a later `first_period_occbin_update` the likelihood starts from `P` itself, and Dynare is right; its smoother always predicts. Where the Riccati equation has no solution, the
likelihood goes on with `lik_init = 1` and its message, and the smoother stops, as in Dynare. `replicate_dynare_bugs=True` reproduces Dynare's numbers (Octave, 1e-14 for the smoother). Dynare's
OccBin particle filter starts from the same state and is corrected with it. `lik_init = 5` works too: its matrix belongs to period 0, and there is nothing to correct. Before
30 December 2026 pydyn refused both with OccBin; its own ensemble and particle filters still do. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-smoothed-initial-state-lik-init-4"></a>
## The smoothed initial state with `lik_init = 4` (`smoothed-initial-state-lik-init-4`)

With `lik_init = 4` the smoother starts from the solution of the Riccati equation, `P`: the covariance matrix of the prediction for period 1. To smooth the state of period 0
(`alphahat0 = a0 + P0*r0` at the end of `missing_DiffuseKalmanSmootherH1_Z.m` and `H3_Z.m`) Dynare takes `P` for that state's own matrix too. Right is the matrix after the update with the data
of period 0, `P - P Z' (Z P Z' + H)^-1 Z P`. Example (`tests/data/occbin_lik_init`, constraint never reached): `x(0)` is 0.271, the mean given all the data, and Dynare has 0.890. The smoothed
states no longer follow from the initial state and the first shocks.

It concerns `oo_.Smoother.Init_State`, `Init_State_Vector` and `Init_State_uncertainty` (also after Metropolis-Hastings), and the same fields of `oo_.occbin.linear_smoother`. With `smoother_redux` Dynare also rebuilds
variables from the initial state: those that depend on lagged states only through it have wrong smoothed and updated values in period 1 (`tests/data/smoothed_initial_state`: off by 0.8), and with
them the shock decomposition of that period. Everything else is right in Dynare.

pydyn uses the right matrix in every smoother (multivariate, univariate, missing data, correlated measurement errors, changing variances, reduced): initial state and uncertainty agree with the joint normal
distribution of states and data to 1e-14. `replicate_dynare_bugs=True` gives Dynare's numbers (Octave). The OccBin smoother itself is corrected with
[`occbin-lik-init-4-predicted-twice`](#dynare-bug-occbin-lik-init-4-predicted-twice), the skewed one with [`skew-lik-init-double-prediction`](#dynare-bug-skew-lik-init-double-prediction). Ruled by Jacob on 30 December 2026.

**`lik_init = 2`, and `lik_init = 5` with a unit root, are left as Dynare has them.** The large variance of these options is given for the first prediction there too, and the smoothed
state of period 0, the shocks of period 1 and the state of period 1 do not fit together exactly. But that variance is arbitrary, and a covariance matrix of period 0
whose prediction is this matrix need not exist, so there is no single right value. `lik_init = 1`, `3` and `4` have none of this.

<a id="dynare-bug-pkf-cycle-two-states"></a>
## The piecewise Kalman filter after a regime search that cycles (`pkf-cycle-two-states`) - noted, not corrected

**What Dynare does** (`+occbin/kalman_update_algo_1.m`; `kalman_update_algo_3.m`, lines 258-271, for the smoother). In each period the filter searches
for a regime that agrees with the data and the state. Where the search returns to a regime it has left (a periodic solution) and
`filter.periodic_solution = true` (the default), it takes the regime of the cycle with the best likelihood, runs the solver once more with the shocks and
the state of the update *before* (lines 291-293), repeats the update (line 305: new shocks, a new state), and keeps as filtered state that of the solver
run (line 330). The next period predicts from this old state (line 374) and smooths from the new one (line 448).

**Why it is wrong.** The filtered state belongs to one round of the search, its covariance and likelihood to the next. Without data nothing brings the two
together: they change places every period, the expected spell at the bound jumps (for example 6, 7, 3, 5, 1, 3, 0, 1 instead of falling by one), and later
periods can lose many log points.

**Why the other choice is not the default.** pydyn does as Dynare in both modes. `filter.periodic_solution_state = 'last_update'` (pydyn's option;
default `'dynare'`) takes state, covariance and likelihood from the last update. No theory covers a search that cycles, and no regime there agrees with the
data, so this is not a proven correction. Measured against a particle filter on data simulated from Dynare's NKM test model, it is clearly nearer only when
just the policy rate is observed for many periods (nearer in 32 of 38 samples); with complete data it is nearer in 9 of 20; errors of up to 44 log points
remain. The evidence is narrow: one model, simulated data.

**What to do.** Best is to have no periodic solution: look at the parameters, the data in the named periods and the sample. `filter.periodic_solution =
false` rejects such parameter vectors, which is the way of the paper behind the filter (Giovannini, Pfeiffer and Ratto 2021). Compare with
`obc_filter='particle'`.

**What pydyn says** (default mode, not with `replicate_dynare_bugs=True`; `pydyn.PeriodicSolutionWarning`):

- once per run and model, when the likelihood, filter or smoother first accepts a period whose search cycled, naming the periods;
- after the mode search and after the chains (`OccbinEstimation.mode`, `.sample`, and `pydyn.dynare()`), how many of the evaluated parameter vectors had a
  cycle, and whether the mode has one and where (also in `est.periodic_report`);
- with Dynare's OccBin particle filter, a warning of its own, naming the periods in which its piecewise Kalman filter pass or any particle's update
  cycled;
- where the parameter vector is the given one (`calib_smoother`, `smooth()`, and `pydyn.dynare()` with `mode_compute=0` and no chains), that this result
  has such periods, instead of "the first case";
- `PKFResult.periodic_periods` and `OccbinSmootherResult.periodic_periods` hold the periods (from 1). `oo_` is as Dynare's.

**The option.** From Python `OccbinEstimation(model, occbin={"filter.periodic_solution_state": "last_update"})`; in a `.mod` file
`options_.occbin.filter.periodic_solution_state = 'last_update';` (`occbin_setup` has no such option). It is refused with `replicate_dynare_bugs=True`. It acts on
the piecewise Kalman filter and smoother, compiled and numpy code, and on the updates inside Dynare's OccBin particle filter. There it gains little: on
44 such samples (1,000 particles, against pydyn's particle filter) it is nearer in 25, further in 5 and within 0.5 in 14, but the median error is 11
log points without it and 12 with it (the piecewise Kalman filter: 18 and 2.5). It does not concern the inversion filter or `obc_filter='enkf'`/`'particle'`. Without a cycle it changes no bit.

<a id="dynare-bug-pruned-order3-autocovariances"></a>
## Autocovariances of the pruned solution at order 3 (`pruned-order3-autocovariances`)

**What Dynare does.** `+pruned_SS/pruned_state_space_system.m`, lines 1094 to 1105, builds `Var_yi` (the covariance of `y` at `t`
and `t-i`). The state space at order 3 has innovations of the form `xf(-1)*u*u` (`xf`: the first-order states, `u`: the shocks). Their mean
given the past is `xf(-1)*Sigma_e`, which is not zero. So the term of a later period is correlated with today's shocks. The m-file takes
that covariance as zero. The variance `Var_y` is right. The autocovariances are not.

**Example.** `x = 0.9*x(-1) + e`, `y = exp(x)`, standard deviation of `e` 0.2, a forward variable so that order 3 runs,
`stoch_simul(order=3, pruning)`. The third-order solution is `y = 1 + x + x^2/2 + x^3/6`, whose autocorrelations are known exactly.

| lag | exact, and pydyn | Dynare |
|---|---|---|
| 1 | 0.891953 | 0.888901 |
| 2 | 0.796316 | 0.791345 |
| 3 | 0.711523 | 0.705427 |

In larger models the error can be much larger. In Dynare's test file `stochastic_simulations/pruning/AnSchorfheide_pruned_state_space.mod`
the first autocorrelation of `y` at order 3 is 0.049 in Dynare and 0.212 in pydyn; a simulation of 24 million draws gives 0.212. There
the autocorrelations move by up to 0.17 (the same in `AS_pruned_state_space_red_shock.mod`), in `fs2000_pruning.mod` by up to 0.0001.

**What pydyn does.** It adds the missing terms. `E[inov(t+k) inov(t)']` is `kron(hx^(k-1)*E[xf(t) inov(t)'], vec(Sigma_e))` in the
rows of `xf*u*u`. This reaches every use of the order-3 autocovariances: theoretical moments of `stoch_simul`, posterior moments and
their autocorrelations, GMM's lagged moments, identification, and the parameter derivatives of all of them. Variances and means do not
change. `replicate_dynare_bugs=True` gives Dynare's numbers. The warning fires only when a requested lag changes.

The finite-sample variances of the endogenous prior (a pydyn feature) already used the complete autocovariances.


<a id="dynare-bug-pruned-order3-spectrum"></a>
## The identification spectrum at order 3 (`pruned-order3-spectrum`)

**What Dynare does.** The spectrum criterion of `identification(order=3)` (`+identification/get_jacobians.m`, `numerical_objective.m`) computes the spectral density of the
pruned state space as for white innovations. At order 3 they are not: they contain `xf(-1)*u*u`, whose mean given the past is `xf(-1)*Sigma_e` (the cause of
`pruned-order3-autocovariances` too). `pruned_state_space_system.m` allows for it in the variance and says so in a comment. The integral of the spectrum therefore misses the variance.

| Order 3, Dynare's own functions under Octave | `Var_y` | Integral of the spectrum |
|---|---|---|
| `y = exp(x)`, `x` an AR(1) | 0.280896 (exact) | 0.259821 |
| `as2007`, y | 120.2 | 188.2 |
| `as2007`, p | 0.775 | 1.074 |

At order 2 the two agree. The verdict rarely changes. In `y = x(-1) + m*x(-1)*e^2 + w` at `m = 0` Dynare's spectrum says that `m` is not identified, while its moments criterion in the
same run says that everything is; the corrected spectrum agrees with the moments.

**What pydyn does.** The conditional mean goes into the matrices of the state space, after which the innovations are white and the usual formula holds, with the same sizes. The integral
is the variance and the Fourier coefficients are the autocovariances. `replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-smc-estimated-params-bounds"></a>
## `estimated_params` bounds in `hssmc`, `dsmh` and `dime` (`smc-estimated-params-bounds`)

**What Dynare does.** The manual says the lower and upper bounds of the `estimated_params` block act only during mode finding.
`estimation/dynare_estimation_1.m` resets them to the support of the priors (line 435) only `if ~issmc(options_)` (line 433).
So `hssmc.m`, `dsmh.m` and `dime.m` receive the bounds cut by `estimated_params` (`mh_bounds`), and the posterior is truncated there.
`dime.m` also builds its change of variables from them. It is the fault of `mcmc-estimated-params-bounds` in the other samplers.

**Example.** `y = rho*y(-1) + e` with uniform priors on `rho` over (0, 0.999) and on the standard deviation of `e` over (0.001, 0.1),
and bounds (0.45, 0.65) and (0.019, 0.022) in `estimated_params`. Log marginal data density:

| sampler | Dynare | pydyn (the bounds play no part) |
|---|---|---|
| `hssmc` | 145.75 | 141.96 |
| `dsmh` | 145.74 | 142.02 |

**What pydyn does.** The posterior of these samplers is truncated at the priors' support only (`prior_trunc` applies), so bounds
given in `estimated_params` change nothing. `replicate_dynare_bugs=True` truncates as Dynare does. The warning fires when a
parameter vector falls between the two bounds (`dime`: when the two differ). The online filter is not affected.

<a id="dynare-bug-occbin-mean-retry-without-steady-state"></a>
## OccBin draws: the retry from the smoothed mean (`occbin-mean-retry-without-steady-state`)

**What Dynare does** (`estimation/prior_posterior_statistics_core.m`, OccBin smoother with `smoothed_state_uncertainty`). Each
posterior or prior draw takes the initial states from their smoothed distribution and passes `draw + SteadyState` to the smoother. When
the first such smoother fails, it tries the smoothed mean, to see whether that works. That call passes `alphahat1` alone: the steady
state is not added.

**Example.** A state `w` with steady state 4 and a smoothed deviation of 0.0034: the draws start near `w = 4.00`, the retry from the
mean starts at `w = 0.0034`.

**What pydyn does.** The retry gets the mean plus the steady state. This can change whether it succeeds, and so whether Dynare draws
again or falls back on the plain smoother. `replicate_dynare_bugs=True` leaves the steady state out. The warning fires only when a
draw fails and a state has a steady state other than 0.

<a id="dynare-bug-occbin-smoother-binding-indicator"></a>
## OccBin smoother and `init_binding_indicator` (`occbin-smoother-binding-indicator`)

**What Dynare does** (`+occbin/missing_DiffuseKalmanSmootherH3_Z.m`, lines 204 to 208). Without
`options_.occbin.smoother.init_regime_history`, the line `opts_regime.binding_indicator=zeros(smpl+2,...)` replaces whatever the user
gave in `options_.occbin.smoother.init_binding_indicator`. The likelihood (`missing_observations_kalman_filter.m`) uses it.

**Example.** An indicator that binds in periods 2 to 8 with `first_period_occbin_update = 5`: Dynare's smoother reports the
real-time regimes of a run without any indicator.

**What pydyn does.** The smoother starts from the indicator, as the likelihood does. It is the same start as the matching
`init_regime_history`. `replicate_dynare_bugs=True` drops it. The warning fires only when the indicator has a binding period. In
Dynare's test model the smoothed values are the same either way, and only `realtime_regime_history` moves.

<a id="dynare-bug-extended-path-mc-initial-column"></a>
## `extended_path_mc`: one column of initial conditions per replication (`extended-path-mc-initial-column`)

**What Dynare does** (`+ep/extended_path_mc.m`). The first argument may have one column per replication. Every replication `i` starts
from `initialconditions(:,1)`.

**Example.** `init = [0 1 2; 0 0.5 1]` with 3 replications: all three paths start at the first column, `y = 0`, `x = 0`.

**What pydyn does.** Replication `i` starts from column `i`. `replicate_dynare_bugs=True` starts all from the first. The warning
fires only when the columns differ. The steady state and the settings of the run are still taken from the first column.

<a id="dynare-bug-loglinear-varexo-det-levels"></a>
## `loglinear` with `varexo_det` (`loglinear-varexo-det-levels`)

**What Dynare does.** Under `loglinear`, `stoch_simul/stochastic_solvers.m` puts `ghx` and `ghu` in log deviations (the block
`if options_.loglinear` after line 345). The effects of the deterministic exogenous variables, `ghud` (computed at line 259 ff.),
stay in levels. This reaches `oo_.dr.ghud`, `forecast` after `stoch_simul`, and `estimation(forecast=)`. After estimation there is a
second half: `simult_varexo_det.m` takes `oo_.dr.ys`, which `estimation` does not log, while the smoothed state it starts from is in logs.

**Example.** `log(y) = 0.2*log(2) + 0.8*log(y(-1)) + e + 0.1*(z-1)` with `varexo_det z` at 1.1 in periods 1 and 2. In logs `z`
moves `y` by 0.1 per unit; Dynare's `ghud` says 0.2, which is in levels (times the steady state 2). After estimation, Dynare's
forecast of `log(y)`, about 0.69, is 0.97 in period 1, then 1.20, 1.36, 1.48, 1.59, 1.67.

**What pydyn does.** `ghud` is divided by the steady state of the logged variables, and the forecast after estimation goes around the
logged steady state. The results are those of the same model written in logs by hand. `replicate_dynare_bugs=True` gives Dynare's
numbers. The warning fires only when a logged variable that a deterministic shock moves has a steady state other than 1.

<a id="dynare-bug-occbin-k-step-variance-regimes"></a>
## OccBin smoother, k-step-ahead variances (`occbin-k-step-variance-regimes`)

**What Dynare does** (`+occbin/kalman_update_algo_3.m`, the loop after `QQ = R(:,:,2)*QQQ(:,:,3)*transpose(R(:,:,2))`). The
variance `k` periods ahead uses the transition matrix `T` of each period, but adds the shocks with the impact matrix `R` of the
next period's regime at every step.

**Example.** Zero lower bound, `filter_step_ahead=[1 2 8]`, `filter_covariance`: two steps ahead the standard deviation of `y` in
one period is 0.0209 in Dynare and 0.0092 with each period's own rules; eight steps ahead that of `pi` is 0.032 against 0.011.
The error goes either way.

**What pydyn does.** Each step takes `T` and `R` of its own period. `replicate_dynare_bugs=True` gives Dynare's numbers. This
reaches `oo_.FilteredVariablesKStepAheadVariances` (also the posterior bands). One step ahead, the means and the likelihood do not
change. The warning fires only when `filter_covariance` is on and a later period's regime gives another shock term. The shock
covariance stays that of the next period, as in Dynare.

<a id="dynare-bug-occbin-posterior-periodic-regimes"></a>
## OccBin posterior bands when the regimes cycle (`occbin-posterior-periodic-regimes`)

**What Dynare does.** The OccBin smoother alternates between a guess of the regimes, the smoothed shocks under it and the regimes those
shocks give. When this cycles (`warning_flag` 321) the last pass has the shocks and variables of guess A while its simulation has just
given guess B, and `+occbin/DSGE_smoother.m` (lines 577 to 584) steps back from B to A. That step stands inside `if nargin==12`.
`estimation/prior_posterior_statistics_core.m` calls the function with 10 arguments, so for posterior draws B is stored.

**Effect.** Only `oo_.Smoother.Occbin_Regime` (the bands of the binding regimes) and their figure: they contradict the smoothed
variables shown beside them. Smoothed variables, shocks and forecasts are not touched. In small models with a lower bound where most
draws cycle, the share of draws at the bound is wrong by up to 0.5 to 0.85 in single quarters (300 draws).

**What pydyn does.** The bands take regimes A, as Dynare does outside the posterior loop. This does not make a cycling draw right (no
regime path is consistent with its shocks). `replicate_dynare_bugs=True` stores B. The warning fires only when the two differ in some
draw. Found by the audit of 29 December.

<a id="dynare-bug-occbin-posterior-duration2"></a>
## OccBin posterior bands, `duration2` (`occbin-posterior-duration2`)

**What Dynare does** (`estimation/pm3.m`). With two constraints, the third column of the regime bands is filled by the branch for a
start (`j==1` picks the duration, every other column the start), so `oo_.Smoother.Occbin_Regime.*.duration2` and its figure show
when the second constraint first binds, less one. `Occbin_Realtime_Regime` is the same.

**Example.** A second constraint that binds from period 1 in every draw: Dynare's `duration2` is zero throughout; the duration is up
to 8.2 quarters (posterior mean).

**What pydyn does.** `duration2` is the duration, as `duration1` is, in the results and the figures. `replicate_dynare_bugs=True`
gives the start. The warning fires only when the two differ in some draw and period.

<a id="dynare-bug-ppf-updated-state-is-a-mean"></a>
## OccBin particle filter: a particle keeps the mean of its state, not a draw (`ppf-updated-state-is-a-mean`)

After the update with a period's data each particle holds the mean of the state given its state of the period before and the data. What
the data leave open about the period's shocks is dropped, and if the particles are kept for several periods their variance goes to zero:
with no bound in play, 40 periods and the particles always kept, the log likelihood is 34.82 where the Kalman filter has 34.15. With
Dynare's default options the effect is 0.14 (bound binding 3% of the time) and 0.27 (18%) log points in root mean square, at most 0.58.
pydyn draws the state from its normal distribution given the data (the symmetric square root of the covariance matrix, so that the
draws do not depend on the signs of singular vectors). The draw uses random numbers of its own, so every value of the filter differs
from Dynare's by Monte Carlo noise as well.

Whether a period keeps the piecewise Kalman filter's distribution is decided, as in Dynare, on the means of the particles; states are drawn only
if it does not. (Until 29 December 2026 pydyn decided on the draws, which fail the test by chance in about 40 % of the periods: more noise.)

<a id="dynare-bug-ppf-harmonic-mean-jacobian"></a>
## OccBin particle filter: the harmonic mean after the slice sampler (`ppf-harmonic-mean-jacobian`)

When the slice sampler draws the state, `state_importance_sampling.m` samples in the units of standard normal draws and takes the
modified harmonic mean of these draws without the change of variables: the period's -2 log likelihood is too low by the log determinant of
the state's covariance matrix (-27.0 instead of -8.3 in the model of `tests/data/occbin_ppf/m1.mod`). pydyn adds it.

<a id="dynare-bug-ppf-redraw-keeps-weights"></a>
## OccBin particle filter: a particle drawn again keeps the old weight terms (`ppf-redraw-keeps-weights`)

A particle whose update fails is drawn again, but its prior and proposal densities stay those of the first draw. pydyn takes those of the
new draw. It happens only when an update fails.

<a id="dynare-bug-ppf-setup-not-copied"></a>
## `occbin_setup` does not copy the particle filter's options (`ppf-setup-not-copied`)

`occbin.setup` copies neither the options of the particle filter nor those of the posterior importance sampling into `options_.occbin`, so
`occbin_setup(particle_filtering, ...)` does nothing and the piecewise Kalman filter is used (checked with Octave 8.4: `status` 0 and 127
particles after the statement). pydyn copies them: the likelihood is then the particle filter's. With `replicate_dynare_bugs=True` the
statement is ignored with a message that names the MATLAB line to write instead.

<a id="dynare-bug-ppf-diagnostics-never-stop"></a>
## OccBin particle filter: diagnostics keep the particles on (`ppf-diagnostics-never-stop`)

The particles are switched off once the data determine the state, but not with `diagnostics.status` or `empirical_data_density.status`,
which are only meant to show or compute something more. With the state known exactly the next period then asks for quasi-random numbers of
dimension 0 and Dynare stops. pydyn switches the particles off as without diagnostics. With `replicate_dynare_bugs=True` they stay on as
long as Dynare runs and are switched off where Dynare would stop.

<a id="dynare-bug-ppf-two-constraints-stop"></a>
## OccBin particle filter with two constraints (`ppf-two-constraints-stop`, noted only)

With `state_importance_sampling.pkf_init=true` (the default) `state_importance_sampling.m` sorts the particles by regime with misplaced
arguments of `find` and `ismember` and stops ("operator +: nonconformant arguments"). pydyn sorts them by the two constraints, in both
modes. The result agrees with that of `pkf_init=false`, which runs in Dynare, within 0.3 log points (model m5, 200 particles).

<a id="dynare-bug-ppf-no-state-uncertainty-stops"></a>
## OccBin particle filter with a state known exactly (`ppf-no-state-uncertainty-stops`, noted only)

`qmc_scrambled` is called with dimension 0: "qmc_sequence:: First input (dimension) has to be a positive integer". pydyn goes on with all
particles at that state, in both modes.

<a id="dynare-bug-ppf-first-period-update"></a>
## OccBin particle filter with a late start (`ppf-first-period-update`, noted only)

With `likelihood.first_period_occbin_update` above 1 Dynare stops: "'StateVector' undefined". This is a slip and not a limit of the method.
The engine starts its particles from the mean and variance it is given whenever `StateVector` is empty;
`missing_observations_kalman_filter.m` passes `[]` only in period 1. A copy of Dynare 7.2 with the one line `StateVector=[];` before the
loop runs under Octave 8.4, and where the bound is never reached it gives the Kalman filter's value from every start (periods 1, 2, 5, 12).
pydyn starts the particles in that period, in both modes; with the particle filter's other bugs reproduced it gives the values of that
copy of Dynare to all ten digits printed (`tests/test_occbin_ppf.py`).

<a id="dynare-bug-smc-smoother-overwritten"></a>
## The smoother after `hssmc` and `dsmh` overwrites the posterior averages (`smc-smoother-overwritten`)

`dynare_estimation_1.m` runs the classical smoother when `mh_replic` is 0, and the SMC samplers leave it at 0. With `smoother` the
posterior smoother fills `oo_` with means and bands over the particles, and the smoother at the single vector then replaces
`oo_.SmoothedShocks`, `SmoothedVariables`, `FilteredVariables` and the like with plain series (and computes a forecast at that
vector). pydyn keeps the posterior results, as after Metropolis-Hastings: `oo_.SmoothedShocks.Mean.<name>` and the other bands, and
`oo_.MeanForecast` with `forecast`. A script that reads `oo_.SmoothedShocks.<name>` as a series needs `.Mean` in front of the name, or
`replicate_dynare_bugs=True`.

<a id="dynare-bug-dsmh-no-subsample"></a>
## Posterior analyses after `dsmh` (`dsmh-no-subsample`, noted only)

`get_posterior_subsample.m` draws parameter vectors for `hssmc`, DIME and Metropolis-Hastings, but has no branch for `dsmh`: Dynare
stops with "'pdraws' undefined" (with smoother or forecast unless `sub_draws` equals the number of particles), and
`posterior_analysis.m` stops before that for `moments_varendo` ("case should not happen"). pydyn draws from the
final particles with replacement, as for `hssmc`, in both modes (the particles of both samplers are equally weighted).

<a id="dynare-bug-hssmc-posterior-function-stops"></a>
## `posterior_function` after `hssmc` and `dsmh` (`hssmc-posterior-function-stops`, noted only)

`execute_prior_posterior_function.m` calls `CutSample` for every sampler but DIME, and the SMC samplers write no Metropolis-Hastings
files: Dynare stops ("I cannot find any mh-history file"). pydyn draws `sampling_draws` vectors from the final particles with
replacement, in both modes.

<a id="dynare-bug-bgp-params-12-decimals"></a>
## `bgp.write`: parameters rounded to 12 decimals (`bgp-params-12-decimals`)

`+bgp/write.m` prints the parameters into `bgpfun.m` with `%16.12f`: a parameter loses its digits after the twelfth decimal, and one
below 5e-13 becomes 0, so `oo_.bgp` is computed at other parameters than the model's. In `tests/data/bgp/bp` (`theta = 1e-13`, equation
`y = theta*x/1e-13`) the residual at `y = x = 1.02` is 1.02 instead of 0. pydyn writes `%.17g`; `replicate_dynare_bugs=True` reproduces
Dynare. The warning fires when a parameter loses digits (with no such parameter the file is Dynare's). `pydyn.bgp.bgpfun` (the Python
function) always used the parameters in full.

<a id="dynare-bug-dime-posterior-mean-divisor"></a>
## DIME: posterior mean and variance divided by the number of parameters (`dime-posterior-mean-divisor`)

`GetPosteriorMeanVariance.m` transposes the draws to parameters x draws and then divides by `size(chains,1)`, the number of parameters:
`oo_.posterior.metropolis.mean` and `.Variance` are multiplied by draws/parameters (by 248/3 in `tests/data/dime/d1`). Nothing in Dynare reads
these two fields again: `oo_.posterior_mean`, the table, and the smoother and forecast at the posterior mean come from
`GetPosteriorParametersStatistics.m` and are right. pydyn divides by the number of draws; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-dime-initial-log-posterior"></a>
## DIME: the chains start with the log likelihood as log posterior (`dime-initial-log-posterior`)

`dime.m` takes the third output of `smc_samplers_initialization.m`, the log likelihood, as the log posterior of the starting ensemble:
the log prior is missing until a chain first moves, which changes the accept/reject decisions against that value and the adaptive proposal.
pydyn adds the log prior; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires when the log prior is not zero.

<a id="dynare-bug-dime-logpost-index"></a>
## DIME: log posterior of another draw with subsampled draws (`dime-logpost-index`)

`get_posterior_subsample.m` numbers the draws among the kept iterations and reads `posterior.lprobs(DrawNumbers)`, an index into all
iterations: when the analyses use a subsample of the draws, each draw is stored with the log posterior of another one, from the discarded
iterations. pydyn takes the draw's own; `replicate_dynare_bugs=True` reproduces Dynare. The parameter draws are the same in both.

<a id="dynare-bug-dime-tune-one-more"></a>
## DIME: `tune+1` iterations kept (`dime-tune-one-more`)

`GetAllPosteriorDraws.m` and the other readers take `chains(end-tune:end,:,:)`: `tune+1` iterations, and an index error with
`tune = niter`. pydyn keeps exactly the last `tune` iterations (`tune = niter` keeps all; `tune` below 1 is refused);
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-online-pruning-states-stuck"></a>
## Online sampler with pruning: the pruned states never move (`online-pruning-states-stuck`)

`online_auxiliary_filter.m` computes the pruned states of the next period (`tmp_`) and never assigns them to `StateVectors_`: every
period starts its second-order terms from the pruned states drawn before the first observation (resampled, never moved). pydyn moves
them with their particle; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires at order 2 with pruning. In a linear model
the second-order terms vanish and the two are the same.

<a id="dynare-bug-online-student-weights"></a>
## Online sampler: first-stage Student weights (`online-student-weights`)

`online_auxiliary_filter.m` sets `z = sum(PredictionError.*(H\PredictionError),1)`, already a squared distance, and uses `(z^2)/3` in a
Student density with 3 degrees of freedom: at a distance of 2 standard deviations the density is `(1+16/3)^-2` instead of
`(1+4/3)^-2`. It also takes the density of one variable for several, with the measurement errors alone as scale. pydyn uses the
corrected auxiliary particle filter's weights (`particle-apf-student-weights`): Student density in as many dimensions as observables,
scale `ghu*Q*ghu' + H`, in logarithms. `replicate_dynare_bugs=True` reproduces Dynare.

In an independent Liu and West filter of an AR(1) observed with noise (100 periods, exact posterior on a grid), the root mean square
error of the two posterior means over 20 runs of 5000 particles was 0.71 and 0.76 posterior standard deviations with Dynare's weights,
0.22 and 0.30 with the corrected ones.

<a id="dynare-bug-online-percentile-index"></a>
## Online sampler with `second_resampling`: particles not a multiple of 40 (`online-percentile-index`)

The bounds are `temp(0.025*N)`, `temp(0.5*N)`, `temp(0.975*N)` of the sorted particles: Dynare stops unless `N` is a multiple of 40.
pydyn takes the first order statistic at or above `p*N`; `replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-online-subplot-grid"></a>
## Online sampler: trajectory figure for 3, 7, 8, 13, ... parameters (`online-subplot-grid`)

The figure's grid is `ceil(sqrt(n))` by `floor(sqrt(n))`, too small for some `n`: `subplot` stops after the whole filter has run, also
with `nograph`. pydyn adds columns; `replicate_dynare_bugs=True` stops as Dynare does.
<a id="dynare-bug-ms-restrictions-variable-order"></a>
## `svar_identification`: restrictions numbered in another order than the data (`ms-restrictions-variable-order`)

The exclusions and restrictions count the variables in the order of the `var` statement, the data are in the order of `varobs`: with different
orders the wrong coefficients are restricted (Dynare's `test_exclusions.mod`, `var R Pie Y; varobs Y Pie R;`: "equation 1, Pie, Y" leaves out
Pie and R and keeps Y). pydyn puts the columns of `Qi`, `Ri` in the order of the data; `replicate_dynare_bugs=True` reproduces Dynare. The
warning fires when this changes a restriction.

<a id="dynare-bug-ms-labels-variable-order"></a>
## MS-SBVAR figures: series named in another order (`ms-labels-variable-order`)

The series of `ms_irf`, `ms_forecast` and `ms_variance_decomposition` are in the order of `varobs`, their names are taken in the order of the
`var` statement. pydyn names them in the order of the data; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-mdd-negative"></a>
## `ms_compute_mdd`: negative log density read as -1 (`ms-mdd-negative`)

The regular expression of `ms_compute_mdd.m` knows no minus sign: `oo_.ms.mueller_log_mdd = -1` where the file says -7.16e+02. pydyn reads
the number; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-oo-replaced"></a>
## MS-SBVAR commands replace `oo_.ms` (`ms-oo-replaced`)

Every command that reads the estimation results replaces `oo_.ms` by `A0`, `Aplus`, `Zeta`, `Q`: the log densities of
`ms_compute_mdd` are gone after the next command, and `maxparams`, which Dynare's own code builds, never arrives. pydyn keeps both;
`replicate_dynare_bugs=True` reproduces Dynare. The warning comes only when a stored log density would be lost. Keeping `maxparams`
gives no warning, although Dynare's `oo_.ms` has no such field. A new `ms_estimation` drops the log densities in both modes, without a
warning: they belong to the earlier estimation (ruled by Jacob on 30 December 2026).

<a id="dynare-bug-ms-mean-center-ignored"></a>
## `ms_compute_mdd(use_mean_center)` ignored (`ms-mean-center-ignored`)

The option is passed as `-use_mean`; the program knows `-mean`. pydyn passes `-mean` too; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-simulation-tag-ignored"></a>
## `simulation_file_tag` ignored (`ms-simulation-tag-ignored`)

`ms_irf`, `ms_forecast`, `ms_variance_decomposition` with `parameter_uncertainty` check the file of `simulation_file_tag` and read the draws
of `file_tag`. pydyn reads the draws asked for; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-mdd-output-tag"></a>
## `ms_compute_mdd(output_file_tag)` (`ms-mdd-output-tag`)

The program writes under the simulation tag, over that run's file, and `oo_` gets nothing. pydyn writes under the output tag;
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-forecast-data-rows"></a>
## `ms_forecast(data_obs_nbr)`: percentiles cut at the wrong rows (`ms-forecast-data-rows`)

The program writes the data rows as well as the forecast, the m-file cuts the percentiles without counting them: `forecast.mat` and the figure
mix percentiles (horizon 3, 2 data rows: row 1 of the second percentile is row 4 of the first). pydyn cuts after data and horizon;
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-seed-zero"></a>
## MS-SBVAR without `set_dynare_seed`: a random seed (`ms-seed-zero`)

Dynare's seed 0 makes the C programs seed themselves at random: two runs of one file give other draws. pydyn passes 5489 (the default of
`std::mt19937`); `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-regime-figures-overwritten"></a>
## MS-SBVAR figures of all regimes have one name (`ms-regime-figures-overwritten`)

With `regimes`, the forecast and variance decomposition figures of the regimes overwrite each other. pydyn adds `-regime-<k>` to the file
name; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-forecast-figure-switch"></a>
## `sbvar(indxgforehat)` not read (`ms-forecast-figure-switch`)

The option (documented as `indxgforhat`, which is a syntax error) is stored as `ms.indxgforehat`; the m-files read `ms.indxgforhat`. pydyn
follows the option; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-tex-begin-figure"></a>
## MS-SBVAR `.tex` files without `\begin{figure}` (`ms-tex-begin-figure`)

The files have `\end{figure}` only, and LaTeX stops on them. pydyn writes both; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ms-irf-variable-list"></a>
## `ms_irf` with a list of variables stops (`ms-irf-variable-list`)

`plot_ms_irf.m` uses `var_list`, which does not exist. pydyn shows the variables named; `replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-ms-check-with-cholesky"></a>
## `svar_global_identification_check` after a Cholesky identification (`ms-check-with-cholesky`)

With `upper_cholesky` or `lower_cholesky` it stops (`matrix cannot be indexed with {`). pydyn says that the model is identified;
`replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-ms-transition-restrictions"></a>
## `markov_switching(restrictions=)` never reaches the programs (`ms-transition-restrictions`)

Without restrictions a regime can only be followed by itself or by a neighbouring regime, up and down with equal probabilities. This is
deliberate (Sims, Waggoner and Zha, FRB Atlanta Working Paper 2006-22, equation 2), although Dynare's manual does not say it: it is the matrix in
both modes, with a note once per run for three regimes or more.

The bug is that `restrictions=[[from,to,probability],...]` is ignored. pydyn uses them; the transitions not named are free (no longer tied to
the neighbour rule), and the Dirichlet prior of staying is set for the number of moves left, so that the declared duration stays the prior mean.
The C programs can fix a probability at 0 or 1 only: other values are refused. (The preprocessor of Dynare 7.2 accepts only values below 1, so in
a `.mod` statement an absorbing regime is written with zeros: `[[3,1,0],[3,2,0]]`.) For a free matrix without any restriction, a line of pydyn's
own after `markov_switching`: `options_.ms.ms_chain(1).restrictions = {};`. `replicate_dynare_bugs=True` ignores all of this, as Dynare does.

<a id="dynare-bug-ms-variance-colours"></a>
## `ms_variance_decomposition(no_error_bands)` with more than eight variables (`ms-variance-colours`)

`plot_ms_variance_decomposition.m` has eight colours and stops with nine variables. pydyn keeps the eight and adds distinct ones for any number
of variables (`pydyn.palettes`, after Dynare's `distinguishable_colors.m`); `replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-report-vspace-ends-section"></a>
## `addVspace` ends a section of several columns (`report-vspace-ends-section`)

`@section/write.m`: a vertical space that does not fall in the last column closes the table and returns, so every element added after it is left out, without a message. pydyn goes on with a new row. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-report-compile-errors-ignored"></a>
## A failed LaTeX run reported as a success (`report-compile-errors-ignored`)

`@report/compile.m` under Octave with `showOutput` (the default) does not see the status of the compiler and prints "Your compiled report is located here" when no PDF was made. pydyn stops with Dynare's compile error. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-report-fan-chart-renames-series"></a>
## A fan chart renames the series it draws (`report-fan-chart-renames-series`)

`writeGraphFile.m` calls `set_names` on the series of a fan chart, which changes the object itself: the caller's `dseries` is afterwards called `1`, `2`, ..., and so are the comments and `writeCSV` columns of the graph. pydyn renames a copy. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-report-data-table-title-dropped"></a>
## A table filled with `addData` has no title (`report-data-table-title-dropped`)

`writeTableFile.m` writes the `title` of a table of series but not that of a table of data. pydyn writes it. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-report-writecsv-file-name"></a>
## `writeCSV` writes into the current folder (`report-writecsv-file-name`)

The manual says `<graphDirName or tableDirName>/<name>.csv`. Dynare saves the name option without `.tex` in the current folder, `dynare_series.csv` when it is empty, so that graphs and tables overwrite each other's files. pydyn writes what the manual says, under the report's `directory`. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-report-sur-column-names"></a>
## `create_sur_report` always stops (`report-sur-column-names`)

It passes `column_names` to `addTable`, which has no such option. pydyn passes them to `addData` only and makes the report. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-report-graph-without-options"></a>
## A graph without options cannot be written (`report-graph-without-options`)

`addGraph()` with no option leaves the title a character array, which `writeGraphFile.m` indexes with `{}` (`'{' undefined for arguments of type 'char'`). pydyn writes the graph. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-report-latex-page-path"></a>
## A `latex` page does not compile outside `.` (`report-latex-page-path`)

`@page/write.m` writes `\input` of the file with `directory` in front, but LaTeX is run inside `directory`. pydyn gives the path relative to it. (With `directory` `.` nothing differs.) `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-realtime-decomp-forecast-params"></a>
## `forecast_params` of the realtime decomposition (`realtime-decomp-forecast-params`)

With `options_.shock_decomp.forecast_params` (a value for every parameter) and a forecast,
`realtime_shock_decomposition.m` takes the sixth output of `dynare_resolve`, the parameters, for the decision rules and
stops (`matrix cannot be indexed with .`). pydyn uses the decision rules at those parameters in the forecast periods; the
data periods are unchanged. `replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-realtime-decomp-backward-model"></a>
## `forecast_params` in a backward model (`realtime-decomp-backward-model`)

The same call stops earlier in a model without forward-looking variables when `options_.qz_criterium` is empty (`check` and
`stoch_simul` do not leave it set): `stochastic_solvers.m` compares the eigenvalues with an empty number
(`nonconformant arguments`). pydyn runs it. `replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-het-irf-correlated-shocks"></a>
## Responses with correlated shocks (`het-irf-correlated-shocks`)

`simulate_irfs.m` gives the shock the size `cs(i,i)` of the diagonal of the Cholesky factor `cs` of the covariance matrix and leaves all other shocks at zero: the first shock does not carry over to the others, and later ones are too small (13 % with a correlation of 0.5). pydyn does as `stoch_simul`: the whole column `cs(:,i)`, and with `relative_irf` that column over `cs(i,i)`, times 100. A setting of pydyn's own gives each shock alone at its full standard deviation, whatever the order of declaration: `options_.irf_shock_alone = true;` in a .mod file, `heterogeneity_simulate(irf_shock_alone=True)` in Python (off by default). `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-news-last-shock-lost"></a>
## The last period of known shocks (`het-news-last-shock-lost`)

In a model with a lead, `simulate_news_shocks.m` has no rows for the leads after the last shock: the path is one period short, and a single shock in period 1 stops with `Invalid simulation horizon`. pydyn adds the rows. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-irf-shocks-in-simulation"></a>
## `irf_shocks` and the random simulation (`het-irf-shocks-in-simulation`)

`irf_shocks` chooses the responses to compute; `simulate.m` also passes the list to the stochastic simulation, which then leaves out the other shocks. pydyn simulates with all shocks. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-top-of-grid-derivative"></a>
## Derivatives at the last grid point (`het-top-of-grid-derivative`)

`compute_expected_dx` and `compute_curlyDs` give zero for the slope with respect to a state whose choice is exactly at the last point of its grid, when there are two states or more; with one state, and in the time iteration, the slope is there. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-dr-j-overwritten"></a>
## `oo_.heterogeneity.dr.J` (`het-dr-j-overwritten`)

`solve.m` overwrites the entry of a variable that appears in an equation with several dates, and files the auxiliary equations under the last equation of the model. Neither Dynare nor pydyn reads the field, and the stored table is complete now. The warning therefore comes only when the MATLAB lines of the `.mod` file read `dr.J` (reading `oo_.heterogeneity.dr.J` from Python gives no warning). `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-time-iteration-unconverged"></a>
## Time iteration that has not converged (`het-time-iteration-unconverged`)

`compute_steady_state.m` uses the policies when the time iteration reaches its iteration limit (the report shows memory that was never set). pydyn stops and says so. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-nan-residuals-pass"></a>
## NaN residuals (`het-nan-residuals-pass`)

The comparison of the residuals with `tolf` is false for NaN. Dynare's own test `ks_commands` never sets its parameters and all its responses are NaN. pydyn stops and names the equations. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-lagged-input-stops"></a>
## A lag in the agents' equations only (`het-lagged-input-stops`)

`solve.m` stops with an index error when an aggregate variable appears with a lag in the agents' equations and in no aggregate equation. pydyn solves the model: the responses are those with an auxiliary variable. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-steady-state-operator"></a>
## `STEADY_STATE()` (`het-steady-state-operator`)

`load_steady_state.m` evaluates the equations with an empty steady state and stops. pydyn runs. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-het-d-grid-row"></a>
## Grids given as rows (`het-d-grid-row`)

A grid taken from `pol.grids` for the distribution stays a row and a later product stops with `nonconformant arguments`. pydyn takes it as a column. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-q2a-without-name-stops"></a>
## `q2a` without `name` (`q2a-without-name-stops`)

`annualized_shock_decomposition.m` defines the label of the growth rate only when `name` is given (with `type = 0`, `gname` and `tex_gname`). pydyn labels the rows as Dynare's naming would: `<variable>_A`, and `G` (`PHI` for type 2) before it. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-q2a-aux-without-realtime-stops"></a>
## `q2a.aux` without a realtime decomposition (`q2a-aux-without-realtime-stops`)

`plot_shock_decomposition.m` asks for the decomposition of the auxiliary variable without `get_decomp_only` and receives the whole `oo_`. pydyn takes the quarterly decomposition of the variable, as the realtime branch does. Dynare gives no number to compare with here. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-q2a-entry-without-aux-stops"></a>
## A `q2a` entry without `aux` (`q2a-entry-without-aux-stops`)

`squeeze_shock_decomposition.m` reads the field of every entry. pydyn takes a missing field as no auxiliary variable. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-plot-dates-outside-sample-stop"></a>
## Plot dates outside the sample (`plot-dates-outside-sample-stop`)

The warning formats a `dates` object with `sprintf` and fails. pydyn warns: a `plot_init_date` before the sample starts at the first period and a `plot_end_date` after it ends at the last; a date that leaves nothing to plot draws no figure. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-q2a-type-4-complex"></a>
## `q2a` type 4 of a series that changes sign (`q2a-type-4-complex`)

The fourth root of a negative product is a complex number, and Dynare goes on with it. pydyn stops with a message. `replicate_dynare_bugs=True` computes with the complex numbers and draws their real parts.

<a id="dynare-bug-aoa-decomposition-first-year-dropped"></a>
## The first year of the annual decompositions (`aoa-decomposition-first-year-dropped`)

Without `plot_init_date`, `plot_shock_decomposition.m` (line 475) starts the figures of `type=aoa` in the year of `initial_date + t0`. `t0` is the position of the last
quarter of the first full year, counted from 1, so the sum is the quarter after it: the figure starts a year late. For growth rates (`q2a.plot=1`, the default of `q2a`)
that is right, because the growth of the first full year needs the year before it. Annual levels (`q2a.plot=2`) and variables that are annual in the model (no `q2a`) lose a
year that has a value. In Octave, with a sample from 2000Q1 all these figures start in 2001; from 2000Q2, 2000Q3 or 2000Q4 in 2002.

pydyn starts each figure and spreadsheet in the first year with a value:

| Sample starts in | growth | levels (sums over the quarters) | annual in the model |
|---|---|---|---|
| 2000Q1 | 2001 | 2000 | 2000 |
| 2000Q2 to 2000Q4 | 2002 | 2001 | 2000 |

A variable that is annual in the model shows its value in the last quarter of each year (manual), and the first of these is in 2000 in both cases. With `q2a.plot` other than 1 and 2,
which gives a figure of the level and one of the growth rate, each starts in its own first year. A `plot_init_date` counts as before; realtime decompositions start in their
first year in Dynare too. `replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-decomposition-spreadsheet-names"></a>
## File names of the decomposition spreadsheets (`decomposition-spreadsheet-names`)

The manual names the file of `write_xls` `FILENAME_shock_decomposition_TYPE_FIG_NAME`. `WriteShockDecomp2Excel.m` takes the type from a field `fig_mode` that nothing sets, so
it is missing. In Octave, `type=aoa`, `qoq`, `yoy` and no type write to the same file, where a variable's sheet is replaced: only the last remains. pydyn puts the type
where the names of the figure files have it: `m_shock_decomposition_aoa.xlsx`, `m_shock_decomposition_yoy_myname.xlsx`. Without `type` the names are Dynare's.
`replicate_dynare_bugs=True` keeps Dynare's names. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-detail-plot-short-range-stops"></a>
## `detail_plot` over a short range (`detail-plot-short-range-stops`)

`graph_decomp_detail.m` (lines 95 to 107) marks whole years on the axis and works out their distance from the first quarters (Januaries) among the plotted periods. With one or none, such
as the four quarters 2024Q3 to 2025Q2, it stops with "index out of bound". pydyn draws, with one mark at the first quarter, or at the first period if there is none; this does not depend
on `replicate_dynare_bugs`. Agreed by Jacob on 30 December 2026.

<a id="dynare-bug-plot-decomposition-forgets-dates"></a>
## The decomposition figures forget the dates of the data (`plot-decomposition-forgets-dates`)

`shock_decomposition.m` (line 117) puts the date of the first observation into its own copy of `options_`, which it does not return. Its own figures show the calendar; those of
`plot_shock_decomposition` and `initial_condition_decomposition` afterwards count from year 1 (from 1Q1 with a `type`), unless `options_.initial_date` was set. With `type=aoa`
this changes the numbers: with data from 1990Q3 a "year" is the third quarter to the second of the next. pydyn takes the date of the data (with `first_obs` and `set_time`).
`options_.initial_date` counts first when it is set. pydyn numbers the periods as Dynare does for data without dates, for weekly and daily data (Dynare has no axis for them, and
`shock_decomposition` stops), for a `type` with data that are not quarterly, and where `plot_init_date` and `plot_end_date` are written in these numbers.
`replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-forecast-decomposition-list"></a>
## Variables that are not in the list of `shock_decomposition(forecast_type=...)` (`forecast-decomposition-list`)

`shock_decomposition.m` (lines 158 to 166) fills the forecast periods for the variables of the command's list only. For the others the total is 0 and "Initial values" is minus
the sum of the shocks: in the model of `tests/data/q2a/r0.mod`, `... forecast_type=unconditional) r;` gives `y` 0 in the first forecast period instead of -0.0192 (Octave). The
auxiliary variables are never in a list. pydyn gives every variable its own forecast: the one in `oo_`, or, for a variable that the forecast command left out,
the path of the same run from the same starting state. A variable that is in this list but not in that of the forecast command is computed too (Dynare stops). If the forecast in `oo_` does not
come from this run, or was changed, such variables are NaN and a `ForecastDecompositionWarning` says so. `replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-forecast-decomposition-loglinear"></a>
## `forecast_type` with `loglinear` (`forecast-decomposition-loglinear`)

The forecast is in logs, but `shock_decomposition.m` (lines 160 and 165) subtracts `dr.ys` in levels, so the total is off by log(ys) - ys, and "Initial values" with it. Checked in
Octave with a log-linear model and the same model written in logs: smoothed variables, forecast and contributions of the shocks agree, and the initial values of `y` (steady state 4) are
-2.6137 = log(4) - 4 instead of 0.0000, for `unconditional` and `conditional`, and after `estimation(loglinear, forecast=8)`. pydyn subtracts the log of the steady state.
`replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-forecast-decomposition-trend"></a>
## Trends and data means in the forecasts of an estimation (`forecast-decomposition-trend`)

After `estimation(forecast=N)`, `oo_.forecast` (after a Metropolis `oo_.MeanForecast`) gives the observed variables at the level of the data: with their `observation_trends` and, with
`prefilter`, with the mean of the data. `conditional_forecast` with estimated parameters adds the trends too. The smoothed variables of a decomposition are deviations without either, but
`shock_decomposition.m` subtracts only the steady state from the forecast, so "Initial values" jumps where the forecast starts. Octave, first forecast period of `y`: 0.0410 with a trend of 0.001
and 40 observations (0.0000 in the period before), the same for the conditional forecast; -0.0042, the mean of the data, with `prefilter`; 0.0134 with both and `first_obs=5`. pydyn takes trend and mean out,
so that the sample and the forecast are both deviations; the result is that of `forecast_periods`. With `prefilter` the trend that is taken out is the one without its mean over the sample.
A forecast in `oo_` that is not the one of this run, or was changed, is used as it is. `replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-conditional-decomposition-all-shocks"></a>
## `forecast_type=conditional` with some of the shocks controlled (`conditional-decomposition-all-shocks`)

`conditional_forecast` stores the paths of the controlled shocks only, and `shock_decomposition.m` (line 168) reads those of all shocks: it stops (`structure has no member 'ea'` in
Octave). pydyn runs, with the other shocks at zero. The conditional forecast is an average over random draws of these shocks; their average is not exactly zero, and
what is left (it falls with the square root of `replic`) is in "Initial values". `replicate_dynare_bugs=True` stops as Dynare does. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-forecast-decomposition-line"></a>
## The red line where the forecast starts (`forecast-decomposition-line`)

`graph_decomp.m` (line 200) and `graph_decomp_detail.m` (line 246) draw it at `gend - forecast_length + 1.5`, a number of periods. `forecast_length` counts the initial period for a conditional
forecast but not for an unconditional one. With 40 observations and 8 forecast periods (Octave): conditional, length 9, line at 40.5, between the sample and the forecast; unconditional, length 8,
line at 41.5, after the first forecast period. On an axis of dates (1990 to 2002) a line at 41.5 is outside the figure. pydyn draws it between the last period of the
sample and the first of the forecast, for both types and on the calendar, also with `type=qoq`, `yoy` and `aoa`. `replicate_dynare_bugs=True` keeps Dynare's place. Ruled by Jacob on
30 December 2026.

<a id="dynare-bug-smoother2histval-observation-trends"></a>
## `smoother2histval` with `observation_trends` (`smoother2histval-observation-trends`)

`oo_.SmoothedVariables` holds the observed variables with their trends, and `smoother2histval.m` copies them into the starting values of the model's variables, which have no trend. The trend
reached at the end of the sample becomes a deviation from the steady state that dies out. In a test (Octave; trends of 0.04 and 0.08 at the last observation) the first forecast of
`y` and `p` is -0.0333 and -0.0167 instead of -0.0533 and -0.0707. After an estimation, Dynare's own forecast takes the trend out first ("subtract trend, which is not subtracted by
simult_", `+forecasts/run.m`, line 130), and so does `conditional_forecast` with estimated parameters. pydyn takes it out here too, also with `outfile`; the forecast is then that of the model's
variables, without the trend. The manual says only that the smoothed values are used, so `replicate_dynare_bugs=True` is there for those who want the values as they are stored. Ruled by Jacob
on 30 December 2026.

<a id="dynare-bug-smoother2histval-prefilter"></a>
## `smoother2histval` with `prefilter` (`smoother2histval-prefilter`)

With `prefilter` the smoother works on data without their mean, and `oo_.SmoothedVariables` gets the mean back for the observed variables only. `smoother2histval.m` copies these values into the starting
values of the model, where the observed variables have their steady state (zero) and the other variables are around theirs. In a test (Octave) `y` starts at -0.0216, of which -0.0042 is the mean
of the data. Dynare's own forecast after an estimation takes the mean out and puts the steady state in ("takes care of prefiltering", `+forecasts/run.m`, lines 119 to 127). pydyn does the same here, also with
`outfile` and in logs under `loglinear`. **Forecasts from these starting values are in the units of the model, without the mean of the data; `estimation(forecast=...)` gives them
at the level of the data.** `replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-csv-empty-cells-octave"></a>
## Empty cells of a .csv file under Octave (`csv-empty-cells-octave`)

`load_csv_file_data.m` reads the numbers with `csvread` under Octave, which gives 0 for an empty cell, without a message: missing observations become observations of zero. A file whose last four
rows are empty gives a smoothed `y` of 0 there instead of -0.0192, -0.0163, -0.0135 and -0.0110. Under MATLAB the function takes another way (`importdata`), so this fault is not there; what `importdata` makes of empty cells is not in its
documentation and has not been tested here. pydyn reads empty cells as missing in every mode, so there is nothing to switch and no warning. For Dynare, write `NaN` in the empty
cells. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-initval-decomposition-label"></a>
## The last band of the initial-condition decomposition (`initval-decomposition-label`)

It is the smoothed value minus the contributions of the initial values, that is the contribution of all shocks. Dynare's legend and Excel file call it `Initial values`; pydyn calls it `All shocks`. With `init2shocks` (pydyn's Python figures) the band also holds the initial values of the variables listed there, and the label names them. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-initval-decomposition-file-names"></a>
## File names of the initial-condition decomposition (`initval-decomposition-file-names`)

The figure files are `..._initval_decomposition_...`, but the Excel file is `..._shock_decomposition...` and the `.tex` file `..._shock_decomp...`: they overwrite those of the shock decomposition. pydyn names the Excel file like the figures (it writes no `.tex` file for these figures). `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-dseries-backcast-first-variable"></a>
## `backcast` of several variables (`dseries-backcast-first-variable`)

`backcast_.m` writes `o.data(1)`, so every variable is backcast from the first value of the first variable. pydyn starts each variable from its own first value. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-dseries-horzcat-tags"></a>
## Tags of `[a, b]` (`dseries-horzcat-tags`)

For a tag that both series have, `horzcat.m` concatenates the values of `a` with those of `a`. pydyn gives the variables of `b` their own values. `replicate_dynare_bugs=True` does as Dynare does (the tag then has twice as many entries as `a` has variables).

<a id="dynare-bug-dseries-merge-tags"></a>
## Tags after `merge` (`dseries-merge-tags`)

`merge.m` (also `ds.x = series`) picks the tag of each series by the position of the name in the sorted union of the names. So a tag gets another tag's values unless both series created their tags in the same, alphabetical order, and Dynare stops if the position does not exist. pydyn takes each tag by its name. `replicate_dynare_bugs=True` does as Dynare does.

<a id="dynare-bug-heteroskedastic-first-period"></a>
## Changed shock variances in the first period (`heteroskedastic-first-period`)

`heteroskedastic_shocks` may list period 1, and the smoothed shocks of period 1 are computed with the changed variances
(`missing_DiffuseKalmanSmootherH1_Z.m`, line 367). But the covariance of the first prediction, which holds those shocks, is made from the
ordinary ones (`dsge_likelihood.m`, line 255; `DsgeSmoother.m`, line 204). So the likelihood ignores the setting, and the smoothed shock is
far too large or too small. pydyn adds `R (Q1 - Q) R'` to that covariance; the state before the sample keeps the unconditional one.

Example: `x = 0.9 x(-1) + e`, `y = x + u`, standard deviations 1 and 0.5, ten observations that start 6, 5, 5.2, that of `e` times 25 in
period 1 (`scales 25`). The exact smoothed `e` is 5.910; Dynare's is 679.2 (`tests/test_het_first_period.py`, which compares with the joint normal density).

The correction is in the likelihood and in the smoother, for the multivariate and the univariate filters and every `lik_init`:

* `lik_init=2`, `4`, `5`: the initial covariance (`Harvey_scale_factor`, the Riccati solution) stands for the first prediction with ordinary
  variances, so the same term is added. With `Harvey_scale_factor=0` (a known initial state, also an estimated one) Dynare's smoother uses the
  variances of period 1 already and only its likelihood does not.
* `lik_init=2`, `5`, a trap of the formula: `Harvey_scale_factor` (10 by default) can be smaller than the variance the ordinary shocks add, `R Q R'`. Much smaller variances in period 1 then
  leave a matrix with negative eigenvalues: the likelihood is NaN, the multivariate smoother stops, the univariate one gives numbers without meaning (smoothed variances of -1300 in the test). Only when that
  matrix has a negative eigenvalue (beyond rounding), pydyn replaces the part of period 0, `P - R Q R'`, by the nearest positive semi-definite matrix and adds `R Q1 R'`. All other results are
  untouched, bit for bit. Found by JDyn, which does the same. Better: a larger `Harvey_scale_factor`. Likelihood and smoothers agree; the variables that are neither states nor observed follow from
  those that are.
* `lik_init=3`: Dynare's smoother is right while there is a diffuse phase; the likelihood is corrected.
* `filter_initial_state` gives the mean of the state before the sample, so the shocks of period 1 come on top, as without it.
* OccBin: the piecewise filter adds the shocks of period 1 itself and is right. The linear smoother that comes first, the likelihood with
  `likelihood_first_period_occbin_update` above 1, and the bound of the likelihood that stops an evaluation early are corrected.
* The nonlinear filters, the ensemble filter and the online sampler (pydyn's extension of `heteroskedastic_filter`) draw the state before the
  sample and then the shocks of period 1 with their own variances: nothing to correct. The skewed filter refuses the option.
* pydyn's ensemble and particle filters for the bound draw and weight the shocks of every period with its own variances, period 1 included.
  `conditional_likelihood` and OccBin's inversion filter: [`heteroskedastic-filter-ignored`](#dynare-bug-heteroskedastic-filter-ignored).

`replicate_dynare_bugs=True` reproduces Dynare. The warning fires when the variances of period 1 change the first prediction. Ruled by Jacob on
30 December 2026.

<a id="dynare-bug-heteroskedastic-filter-ignored"></a>
## Likelihoods that ignore `heteroskedastic_filter` (`heteroskedastic-filter-ignored`)

With `conditional_likelihood` (`dsge_conditional_likelihood_1.m`) and with OccBin's inversion filter (`+occbin/IVF_posterior.m`) Dynare solves
for the shocks of each period and evaluates their density with `M_.Sigma_e`, whatever `heteroskedastic_shocks` says, and gives no message.
pydyn takes each period's variances. The shocks themselves, and so the inversion filter's smoothed values, do not depend on them.

Both likelihoods need one shock with a variance for each observed series. pydyn stops with a message where `heteroskedastic_shocks` switches
such a shock off in a period whose data need it (from the end of the `presample` on). It also stops if a shock without a variance in the
`shocks` block gets one in some periods, because the inversion filter would not use it. `replicate_dynare_bugs=True` reproduces Dynare. The
warning fires when a period after the `presample` has other variances. Ruled by Jacob on 30 December 2026.

`dsge_var` ignores the option as well (`dsge_var_likelihood.m`, from the source): its moments are the unconditional ones of the model, which do not exist with variances
that change by date. pydyn refuses the combination; `replicate_dynare_bugs=True` ignores the option as Dynare does.

<a id="dynare-bug-initial-state-block-ignored"></a>
## Likelihoods that ignore `filter_initial_state` (`initial-state-block-ignored`)

The block gives the state of period 0 (`E_0(x_0)` in the manual). Only `set_Kalman_starting_values.m` and `DsgeSmoother.m` read it. `non_linear_dsge_likelihood.m`,
`solve_model_for_online_filter.m`, `dsge_conditional_likelihood_1.m`, `dsge_var_likelihood.m` and `+occbin/IVF_core.m` do not, and there is no message.

Evidence (Octave 8.4). A quadratic model with two states, 20 observations, `x(0) = 4`, `w(0) = 1`: log posterior with and without the block -38.5594 (`sis`), -38.4332 (`apf`),
-38.1802 (`cpf`), -51.2018 (`gf`), -56.932 (`gmf`), -51.1359 (`nlkf`), -38.5594 (`sis`, order 3), the same numbers each time; the linear likelihood of the same file moves
from -38.8523 to -35.7081. The online sampler ends with the same particles, bit for bit, at orders 1 and 2. The inversion filter: see `occbin-initial-state-moved-twice`.
`conditional_likelihood` and `dsge_var`: from the source.

pydyn takes the block for the mean of the states of period 0; the covariance matrix around it stays what it is without the block, as with the Kalman filter and `lik_init = 1`.
`conditional_likelihood` and the inversion filter start exactly from the state of the block. `dsge_var` has no initial state: pydyn refuses the block there.
On a linear model `gf` and `nlkf` then give the Kalman filter's likelihood to 1e-14 (`tests/test_nonlinear_initial_state.py`). See [NONLINEAR_FILTERS.md](NONLINEAR_FILTERS.md).

`replicate_dynare_bugs=True` ignores the block. The warning fires when the block moves the start. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-redux-occbin-updated-first-period"></a>
## Updated values of period 1, `smoother_redux` with OccBin (`redux-occbin-updated-first-period`)

With `smoother_redux`, Dynare rebuilds the variables that are neither states nor observed. In the OccBin branch of `DsgeSmoother.m` the updated value of one that depends on
lagged states only is set for `k > d+1`, so not in period 1: it stays at the steady state, without the shock and the constant of the regime. The branch without OccBin
has the line for that period (`aalphahat0`).

Example (`tests/data/occbin_redux_static/lagged.mod`, a bound that is never reached): `w = 0.7 s(-1) + 0.2 e` in period 1 is 0.1203, also in Dynare without `smoother_redux`;
with it Dynare has 0. pydyn gives 0.1203; `replicate_dynare_bugs=True` gives 0. The warning fires when the value is not the steady state. After a diffuse phase pydyn has
zeros in these periods, as Dynare does with and without OccBin. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-redux-filter-initial-state"></a>
## `smoother_redux` forgets the initial state (`redux-filter-initial-state`)

With `smoother_redux`, Dynare rebuilds the variables that are neither states nor observed. For one that depends on lagged states, period 1 needs
the state before the sample. The updated values take `P T' r` for it, without the value set by `filter_initial_state`
(`missing_DiffuseKalmanSmootherH1_Z.m`, line 326; `missing_DiffuseKalmanSmootherH3_Z.m`, line 527), and the smoothed ones start from `T a`
instead of `a` (lines 98 and 384; 661 in the univariate smoother). With a known initial state (`lik_init=2`, `Harvey_scale_factor=0`) the
updated values also take the covariance of the first prediction for that of the initial state, which is zero.

Example: `q = e`, `x = 0.9 x(-1) + e + 0.5 q(-1)`, `z = q(-1) + 0.2 x(-1)`, `y = x + u`, `q(0) = 3`: `z` in period 1 is 4.409 smoothed and
4.376 updated; Dynare has 1.709 and 1.376. pydyn gives the numbers of the ordinary smoother; `replicate_dynare_bugs=True` reproduces Dynare. The
warning fires when period 1 of such a variable differs. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-dseries-insert-at-end-stops"></a>
## `insert` after the last variable (`dseries-insert-at-end-stops`) - noted, no switch

Dynare stops when the variable put at the end has no operation history or an unset tag, and runs otherwise. pydyn keeps no operation history, so it cannot tell which: it inserts in both modes, without a warning.

<a id="dynare-bug-dseries-onesided-hp-parameter-stops"></a>
## `onesidedhptrend` with `'hpfilter'` (`dseries-onesided-hp-parameter-stops`)

`onesidedhptrend(y, lambda, 'hpfilter')` passes the option to a function that does not take it and stops. Only the option stops: a smoothing parameter alone works in Dynare. pydyn starts the filter from the two-sided HP trend, so that trend and cycle add up to the series. `replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-dseries-onesided-hp-start"></a>
## The start of the one-sided HP filter with `'hpfilter'` (`dseries-onesided-hp-start`)

The state of the filter is (trend(t|t-1), trend(t-1)), so with the two-sided trend h the start is (h1, 2 h1 - h2); Dynare's (h1, h2) is in reverse time order (effect of about 1e-5, the initial variance being large). pydyn uses the right start in `onesidedhpcycle` and `onesidedhptrend`; `replicate_dynare_bugs=True` gives Dynare's `onesidedhpcycle`.

<a id="dynare-bug-dime-missing-jacobian"></a>
## DIME: the Jacobian of the transformation is left out (`dime-missing-jacobian`)

`dime.m` moves the chains in `x`, with `theta = lb + (ub-lb)/(1+exp(-x))` between two bounds and `theta = lb + exp(x)` above one, and
accepts and rejects with the posterior of `theta` alone. The density of `x` is that posterior times `|d theta / d x|`; without the factor
the draws of `theta` follow the posterior divided by `(theta-lb)(ub-theta)` (by `theta-lb`), for each such parameter: they are pulled to
the bounds, however long the chains. pydyn adds the log Jacobian to the acceptance ratio (differential and independence proposals) and
to the weight of the ensemble in the adaptive proposal. `oo_.lprob`, the mode and the stored `lprobs` stay the log posterior of `theta`.
`replicate_dynare_bugs=True` reproduces Dynare. Evidence in [DIME.md](DIME.md).

<a id="dynare-bug-online-resampling-threshold"></a>
## Online sampler: the kernel's variance is frozen (`online-resampling-threshold`)

`online_auxiliary_filter.m` stops recomputing the variance of the Liu and West kernel once the effective number of particles is below
`options_.particle.resampling.threshold` times the number of periods. Liu and West (2001) recompute it every period: with a frozen
variance the cloud of parameters settles at that variance instead of the posterior's. pydyn never freezes it;
`replicate_dynare_bugs=True` reproduces Dynare. The warning fires when Dynare would freeze before the last period.

<a id="dynare-bug-occbin-conditional-likelihood-drops-bound"></a>
## `conditional_likelihood` with OccBin (`occbin-conditional-likelihood-drops-bound`)

For a model with `occbin_constraints`, `estimation(..., conditional_likelihood)` makes `dynare_estimation_1.m` take
`dsge_conditional_likelihood_1`, the likelihood of the model **without the constraint**, and nothing says so: the estimates are those
of the file with the constraint deleted (Octave, a consumption function capped at a bound: mode (0.6000, 0.6135) with and without the
block; (0.6508, 0.5846) with OccBin's piecewise Kalman filter). With OccBin's inversion filter it is the other way round: the inversion
filter is taken and `conditional_likelihood` is ignored.

The two settings cannot both be honoured, so pydyn stops and says what to remove, with every likelihood for the constraint, the
inversion filter and pydyn's `obc_filter='enkf'` and `'particle'` included. `replicate_dynare_bugs=True` reproduces Dynare (the smoother
stays OccBin's, as there); the two pydyn filters have no Dynare run to reproduce and stop in both modes. With
`options_.occbin.likelihood.status = false` the file asks for the likelihood without the constraint itself, and it runs. Ruled by Jacob
on 30 December 2026.

<a id="dynare-bug-occbin-dsge-var-drops-bound"></a>
## `dsge_var` with OccBin (`occbin-dsge-var-drops-bound`)

`estimation(..., dsge_var=...)` of a model with `occbin_constraints` takes `dsge_var_likelihood`, whatever OccBin filter is set (the
inversion filter too): the DSGE-VAR likelihood has no constraint, and nothing says so. pydyn stops and says what to remove;
`replicate_dynare_bugs=True` reproduces Dynare. As above for `obc_filter='enkf'` and `'particle'` and for
`options_.occbin.likelihood.status = false`. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-occbin-decomposition-forecast-stops"></a>
## `occbin.shock_decomposition` with periods after the sample (`occbin-decomposition-forecast-stops`)

`+occbin/shock_decomposition.m` has an option for periods after the sample, `options_.occbin.shock_decomp.nfrcst`. It adds that many
periods without shocks to the smoothed shocks, takes their number as the end of the sample (`gend=size(etahat,2)`), and then reads
`oo_.occbin.linear_smoother.alphahat(:,tinit:gend)`, which ends with the sample. So it always stops: `oo_(_,43): out of bound 40`.

pydyn computes the added periods: no shocks, the linear path from the last smoothed state of the linear smoother, and OccBin's
solution from the last smoothed state of the piecewise smoother, with its regimes (`check_ahead_periods` and `maxit` of
`options_.occbin.shock_decomp`, which Dynare sets and does not use). The decomposition then goes on with the rules of these
regimes. `oo_.occbin.*.decomp`, `.wdecomp` and `.init_decomp` have `nfrcst` more periods; the periods of the sample do not change.
With `replicate_dynare_bugs=True` pydyn stops as Dynare. Ruled by Jacob on 30 December 2026; `tests/test_review_bounds.py`.

<a id="dynare-bug-occbin-forecast-row-cell"></a>
## `occbin.forecast`: shocks in a row cell (`occbin-forecast-row-cell`)

`+occbin/forecast.m` takes the number of shocks as `size(SHOCKS0,1)`. With one shock per row, `{{'er',[..]};{'ey',[..]}}`, that is right.
With the shocks in one row, `{{'er',[..]},{'ey',[..]}}`, it is 1, and all shocks but the first are left out without a message.

pydyn uses all of them; `replicate_dynare_bugs=True` uses the first, as Dynare. Ruled by Jacob on 30 December 2026;
`tests/test_review_bounds.py`, with Dynare's numbers under Octave.

<a id="dynare-bug-occbin-forecast-zero-variance-path"></a>
## `occbin.forecast`: the given path of a shock without variance (`occbin-forecast-zero-variance-path`)

With replications (`options_.occbin.forecast.replic > 0`) `+occbin/forecast.m` selects the shocks with a positive variance
(`ishock = find(sqrt(diag(M_.Sigma_e)))`) and simulates `shocks_base(:,ishock)` plus the drawn shocks. If `SHOCKS0` gives a path for a
shock whose variance is zero, for instance an announcement variable that is never drawn, the path is dropped without a message. Without replications it
is used.

pydyn keeps the path; `replicate_dynare_bugs=True` drops it. Ruled by Jacob on 30 December 2026; `tests/test_review_bounds.py`, with Dynare's
numbers under Octave.

<a id="dynare-bug-particle-zero-variance-shock"></a>
## Nonlinear filters and a shock with the standard deviation 0 (`particle-zero-variance-shock`, noted only)

At order > 1, with a shock whose standard deviation is 0 in the `shocks` block, all filters of Dynare 7.2 stop: `chol: input matrix must be
positive definite` (`sis`, `apf`, `nlkf`, `cpf`), or a size mismatch (`gf`, `gmf`). pydyn runs: the shock stays at zero, and
the likelihood is the limit for a small standard deviation. `sis` runs with `replicate_dynare_bugs=True` too; the other filters then stop as in Dynare.
Found by JDyn, which treats it the same way.

<a id="dynare-bug-resampling-systematic-ignored"></a>
## `estimation(resampling=...)` after another estimation (`resampling-systematic-ignored`)

`options_.particle.resampling.status` has three flags: `systematic` (on by default), `none` and `generic`. For `resampling=none` and
`resampling=generic` the preprocessor (`DynareBison.yy`, `o_resampling`) writes `systematic = false` and its own flag, and not the other one;
for `resampling=systematic` it writes nothing at all. So in a file with several `estimation` commands of order > 1

- `resampling=systematic` after `none` or `generic` is ignored;
- `generic` after `none`, or `none` after `generic`, leaves both on: the filters then resample below the threshold, and `sis` moves the
  particles in the other periods.

By default the `resampling` option of a command sets its own flag and switches the others off; without the option the last setting stays, as in
Dynare, and `options_` lines act as written. `replicate_dynare_bugs=True` keeps the flags as Dynare has them. The JSON output of the
preprocessor does not show `resampling=systematic`, so pydyn reads it from the text of the `.mod` file. Ruled by Jacob on 30 December 2026;
`tests/test_review_bounds.py`, with Dynare's likelihoods under Octave.

<a id="dynare-bug-order-1-after-order-2"></a>
## An estimation at order 1 after one at a higher order (`order-1-after-order-2`, noted only)

For `estimation(order=2, ...)` the preprocessor writes `options_.particle.status = true;`, and nothing switches it off again. A later
`estimation(order=1, ...)` then goes to the nonlinear likelihood and stops. pydyn uses the Kalman filter for it and says so once. A line
`options_.particle.status = true;` of the user before an estimation at order 1 is still refused. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-probability2-one-variable"></a>
## Nonlinear filters with one observed variable or one state (`probability2-one-variable`)

`probability2.m` computes the densities of the columns of `X` with `sum(foo.*foo)`, without a dimension. For a variable of one dimension `foo`
is a row, and Octave and MATLAB then add up over the particles: the squares of all particles go into one number, and every particle has the
same density. This concerns the density of the observations in `gf`, `gmf` and `nlkf` with one observed variable, and the densities of the
states in `gf` with one state variable. (`gmf` takes the densities of the states from `probability.m`, which names the dimension.) With
`distribution_approximation=montecarlo`, one state and one observed variable, `gaussian_filter.m` stops with a size mismatch.

By default pydyn has the density of each particle. `replicate_dynare_bugs=True` reproduces Dynare. Examples (10 observations, minus the log
posterior kernel at the initial values, Dynare and pydyn's default): `gf` 6.573 and 3.239, `gmf` 11.217 and 3.239, `nlkf` 88.466 and 3.157; the
particle filters give about 3.2. Ruled by Jacob on 30 December 2026; `tests/test_review_bounds.py`, with Dynare's numbers under Octave.

<a id="dynare-bug-occbin-curb-retrench-rounding"></a>
## OccBin's `curb_retrench` (`occbin-curb-retrench-rounding`)

With `simul_curb_retrench`, `likelihood_curb_retrench` or `smoother_curb_retrench` the search gives up only one binding period at a time, the
last one in which the relax condition holds. `+occbin/solve_one_constraint.m` (lines 224 to 233) and `solve_two_constraints.m` do so only `if
find(relax,1,'last')>=find(binding,1,'last')`: the relax condition must also hold in, or after, the last period that is assumed to bind. Far
after the binding spell the model is back in the reference regime, and there many relax conditions are an equality with rounding errors (for
instance `relax r-rn<0`, where `r=rn` in the reference regime). So rounding decides whether a period is given up. If it is not, the guess
does not change, and the solver stops: `Simulation terminated with periodic solution (no convergence)`.

pydyn always gives up the last binding period in which the relax condition holds. In 300 random simulations with `relax rn-r>1e-14` Dynare's rule
finds no solution in 6, pydyn's in none; where both have one it is the same, and it is that of the search without `curb_retrench`.
`replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026; `tests/test_review_bounds.py`.

<a id="dynare-bug-date-unary-shift-changes-operand"></a>
## `+d` and `-d` of a date (`date-unary-shift-changes-operand`)

`+d` gives the dates after `d`, `-d` those before. `@dates/uplus.m` and `uminus.m` add 1 to, or subtract 1 from, the object itself and return it,
without a copy, and `dates` is a handle class. So after `x = +d` the variable `d` has moved too, and with it everything that holds the
same object: `e` after `e = d`, a field, a cell. `d + 1` and `d - 1` make a new object. The dates of a series are such an object, and Dynare's
copies of a series (`copy(a)`, `a.log`, `a + 1`, `a{'u'}`) hold that of the original: `+a.dates` moves the start of `a` and of all of them.

By default pydyn gives the shifted dates and leaves `d` as it is. `replicate_dynare_bugs=True` moves the object as Dynare does. The warning comes
only where something of the user's still holds the object (not for `d = +d` or `+dates('2000Q1')`). Octave 8.4 / Dynare 7.2:
`d = dates('2000Q1'); x = +(+d);` gives `d` = 2000Q3. Ruled by Jacob on 31 December 2026; `tests/test_rulings_31dec.py`, about 100 cases with
Octave's results.

<a id="dynare-bug-dseries-assignment-renames-source"></a>
## A series put into another one gets the name there (`dseries-assignment-renames-source`)

`ds{'v'} = c` and `ds.v = c` put the series `c` into `ds` under the name `v`. `@dseries/subsasgn.m` does so by writing `B.name` and `B.tex` of the
right-hand side, and `dseries` is a handle class: the series `c` of the user is called `v` from then on, and `c.c` stops with "Unknown public method,
public member or variable!". In a loop that puts `c` into `ds` under several names, `c` ends with the last one.

By default pydyn leaves `c` alone. `replicate_dynare_bugs=True` renames it. The warning comes only where the names differ and the user still has
the series (not for `ds.v = c.log()`). Ruled by Jacob on 31 December 2026; `tests/test_rulings_31dec.py`, with Octave's results.

<a id="dynare-bug-occbin-decomposition-reloads-datafile"></a>
## `occbin.shock_decomposition` reads the data file again (`occbin-decomposition-reloads-datafile`, noted only)

`+occbin/shock_decomposition.m` (line 105) runs `load(options_.datafile, 'T')` to date the periods with a variable `T`. The estimation and
`calib_smoother` read `datafile=bdat` from `bdat.m`, `bdat.csv` or an Excel file; `load` finds only a `.mat` file under that name, and stops:
"load: unable to find file bdat". The decomposition itself does not need the file. pydyn takes `T` where it can read it; otherwise the sample
starts in 0Q1, as in Dynare without a `T`, and pydyn prints a line. Ruled by Jacob on 31 December 2026.

<a id="dynare-bug-occbin-posterior-forecast-horizon"></a>
## Forecasts of an OccBin model from the draws of a chain (`occbin-posterior-forecast-horizon`)

With `forecast=N` and a chain, `prior_posterior_statistics_core.m` (lines 421 to 470) calls `occbin.forecast` for each draw of a model with
`occbin_constraints`. Three things go wrong there (Jacob's ruling of 31 December 2026 covers all three):

- the horizon is written as 8. With another one the next line adds matrices of different size: "operator +: nonconformant arguments (op1 is
  9x3, op2 is 5x3)", after the mode search and the chains;
- the smoothed variables of the last period go in as deviations from the steady state, and `occbin.forecast` subtracts the steady state from them: the
  forecast starts at the wrong point, off by the steady state;
- `occbin.forecast` returns levels, and the steady state is added to them once more.

The last two do not show in a model whose steady state is zero. By default pydyn takes the horizon that is asked for, starts from the smoothed
state, and adds the steady state once. A draw for which the bound has no solution is left out, with a warning that counts them.
`replicate_dynare_bugs=True` gives Dynare's numbers with `forecast=8`, and stops for another horizon, before the search. Example (interest rate with a
steady state of 0.03 and a floor of 0.02, `tests/data/review/bounds/pfss`): the mean forecast of the first period is 0.05 in Dynare and 0.02,
the floor, in pydyn. `loglinear` and, where the observed variables have a mean, `prefilter` are refused with OccBin, as in Dynare; observation trends and
measurement errors are added as Dynare adds them. Ruled by Jacob on 31 December 2026; `tests/test_rulings_31dec.py`, with Octave's numbers.

<a id="dynare-bug-occbin-conditional-forecast-estimated-parameters"></a>
## `conditional_forecast` after the estimation of an OccBin model (`occbin-conditional-forecast-estimated-parameters`, noted only)

`conditional_forecast` with `parameter_set=posterior_mode` (or another estimated one) starts from the smoothed state at the end of the sample.
`+conditional_forecasts/run.m` calls `DsgeSmoother.m` for it. For a model with `occbin_constraints` that function expects the regimes that
`occbin.DSGE_smoother` hands it, and stops: "occbin_(7): out of bound 6". pydyn takes the state from OccBin's smoother. The
forecast itself is linear, as at the calibration: it uses the rules of the reference regime and leaves the bound out, which pydyn says once. It is
the forecast that Dynare gives with `parameter_set=calibration` at the same parameters, after `smoother2histval`. Ruled by Jacob on 31 December
2026; `tests/test_rulings_31dec.py`.

<a id="dynare-bug-occbin-forecast-partial-shocks"></a>
## `occbin.forecast` after surprise shocks of some shocks (`occbin-forecast-partial-shocks`, noted only)

`occbin_setup` keeps in `options_.occbin.simul.exo_pos` which shocks the `shocks(surprise)` block names. Without replications `+occbin/forecast.m`
gives `occbin.solver` the paths of all shocks and leaves `exo_pos` as it is. If the block names only some of the model's shocks, Dynare stops:
"=: nonconformant arguments (op1 is 1x1, op2 is 1x3)", whatever `SHOCKS0` holds. pydyn uses the paths of `SHOCKS0`, and zeros for the other shocks. The
result is Dynare's after `options_.occbin.simul.exo_pos = 1:M_.exo_nbr;`. Ruled by Jacob on 31 December 2026; `tests/test_rulings_31dec.py`.

<a id="dynare-bug-occbin-window-cuts-guess"></a>
## A guess of the regimes longer than the window (`occbin-window-cuts-guess`)

`occbin.solver` checks the bound over `check_ahead_periods` periods and lengthens this window when the bound still binds at its end. With a guess
of the regimes (`init_regime`), `+occbin/solve_one_constraint.m` and `solve_two_constraints.m` write the guess into the window first. If the guess
leaves the bound after the window, the window grows only to the period before that. The guess then seems to bind for ever; if it is the solution, nothing
changes, and the solver stops with error 312 ("Increase nperiods"). Without the guess it finds the same solution with any window.

`smoother_check_ahead_periods=3` meets this in `calib_smoother`, because the smoother hands the solver the regimes of its first pass.
`+occbin/DSGE_smoother.m` (line 238) then takes the eigenvalues of matrices that the failed simulation has left NaN, for a variable that nothing
reads, and Dynare stops: "EIG: matrix contains Inf or NaN values". On a model with spells of up to 9 periods windows of 1, 3, 5 and 8 stop, 12 and 200 run.

By default pydyn lengthens the window to the exit of the guess. With `replicate_dynare_bugs=True` the solver gives error 312 as in Dynare; the smoother goes
on with the regimes of its first pass (`warning_flag` 322), which is what Dynare would do without the line that stops. Ruled by Jacob on 31 December
2026; `tests/test_rulings_31dec.py`.

A short window has another effect, which is not a bug: a bound that binds again after it is not seen, and the numbers change without a message.
pydyn compares once with 200 periods and says so, for `simul_`, `smoother_` and `likelihood_check_ahead_periods` (the likelihood at the initial values and at the mode). No
number changes. With `max_check_ahead_periods` the reference regime after that many periods is what was asked for, and nothing is said.

<a id="dynare-bug-occbin-squeeze-needs-q2a"></a>
## `occbin.squeeze_shock_decomposition` needs a setting that nothing sets (`occbin-squeeze-needs-q2a`, noted only)

`+occbin/squeeze_shock_decomposition.m` (line 3) reads `options_.plot_shock_decomp.q2a`. No default and no command sets it, so Dynare always stops:
"structure has no member 'q2a'". The ordinary `squeeze_shock_decomposition.m` tests for the field first. With `q2a` as a struct the function stops for a cell list of
names ("ismember: cells not supported with "rows" flag"). pydyn runs in all these cases. Ruled by Jacob on 31 December 2026; `tests/test_rulings_31dec.py`.

<a id="dynare-bug-osr-discount-factor-blocks-order-3"></a>
## A file with `osr` stops the order-3 solver (`osr-discount-factor-blocks-order-3`)

For a file with `osr` anywhere the preprocessor adds the parameter `optimal_policy_discount_factor`, which stays NaN until `osr` runs.
`k_order_perturbation` refuses any NaN parameter, so every `stoch_simul(order=3)` before it (and every command with
`k_order_solver`) fails: "M_.params contains NaN or Inf", and nothing at all under `noprint`. The parameter is in no equation of the
model. Octave 8.4 / Dynare 7.2 on a three-equation model with `stoch_simul(order=3,pruning,noprint,irf=5)` followed by `osr;`:
no `oo_.irfs`. `options_.k_order_solver` then stays 1, so the next `stoch_simul(order=1,periods=200)` fails in the same way and
leaves no `oo_.endo_simul`. pydyn solves; only this parameter is exempt, any other NaN parameter still stops.
`replicate_dynare_bugs=True` reproduces Dynare, the later order-1 command included. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-var-expectation-parameter-index"></a>
## `var_expectation` with a parameter in the expression (`var-expectation-parameter-index`)

`+var_expectation/update_parameters.m` sets `alpha(...) = expr.params(...)`: the index of the parameter in `M_.params` becomes the weight,
and `expr.constants` (the number that multiplies the parameter, with its sign) is dropped. Octave 8.4 / Dynare 7.2, `w = 0.25` the fifth
parameter, a VAR with `a=.7 b=.1; c=.2 d=.5`, `beta=.95`: `expression = w*x + 2*y`, horizon 1, gives the weights 3.705, 1.425 (right:
0.54625, 0.97375); `x - w*y`, horizon 2:4, gives 3.8193, 2.5939 (right: 0.88239, 0.16400). A variable with two terms (`w*y - y`) keeps
one of them for the same reason. pydyn takes `expr.constants .* M_.params(expr.params)` and adds the terms of a variable;
`replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-gsa-negative-unstable-roots"></a>
## Stability mapping with negative unstable roots (`gsa-negative-unstable-roots`)

`+gsa/stability_mapping.m` (lines 295 and 316) takes `egg(:,j) = sort(dr_.eigval)` and calls a draw without a solution indeterminate
if `abs(egg(nspred+1,j)) <= qz_criterium`. MATLAB and Octave sort a real vector by value, so negative explosive roots come before the
stable ones. Octave 8.4 / Dynare 7.2 on `x = rho*x(-1)+e` with `rho` uniform on (0.1, 1.9), `y(+1) = -3*y+a+x`,
`z(+1) = -4*z+b`: every draw with `rho > 1` is explosive, and Dynare counts all of them as indeterminacy. pydyn sorts by modulus
(infinite roots of either sign last); the columns of `egg` in `<fname>_prior.mat` / `_mc.mat` are in that order too.
`replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.

<a id="dynare-bug-ols-constant-rounded"></a>
## Constants in an equation to be estimated are rounded (`ols-constant-rounded`)

`parse_ols_style_equation.m` moves a term such as `0.123456789*x` to the left hand side with `str2double(num2str(value))`, and
`num2str` keeps five significant digits (0.12346). `dyn_ols`, `sur`, `surgibbs`, `olsgibbs`, `pooled_ols` and `pooled_fgls` all read
their equations with it. The syntax tree of the preprocessor's JSON output already holds every number to six significant digits,
so a constant term such as `3.14159265` is 3.14159 there. Octave 8.4 / Dynare 7.2, `y = 0.123456789*x + c*u` with `y` built as
`0.123456789*x + 2*u` and `x` of the order of 1e4: `c` = 1.9575666 (right: 2). pydyn uses the numbers as written; `replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on
30 December 2026.

<a id="dynare-bug-ident-one-parameter-first-row"></a>
## `identification` with one parameter keeps one row of the reduced form (`ident-one-parameter-first-row`)

In `+identification/analysis.m` `diag_chh = sum(si_dREDUCEDFORM(:,ind1)'.*temp1)'` is meant to sum down the columns. With one
parameter the product is a row vector and `sum` adds its elements: `diag_chh` is one number, `find(diag_chh)` is 1, and
`ind_dREDUCEDFORM`, `si_dREDUCEDFORM` (and with it `norm_dREDUCEDFORM` and the normalised sensitivities) keep the first row of the
reduced form only. pydyn keeps every row; `replicate_dynare_bugs=True` reproduces Dynare. Ruled by Jacob on 30 December 2026.
