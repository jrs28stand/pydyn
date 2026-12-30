# Method of moments (`method_of_moments`): GMM, SMM and IRF matching

A port of Dynare 7.2's toolbox `matlab/+mom`, function by function. The .mod files of Dynare run as they stand, and so do the calls from Python.

| Part | What runs | pydyn |
|---|---|---|
| Command and options | `method_of_moments` with every option of the manual, `matched_moments`, `matched_irfs`, `matched_irfs_weights`; several commands in one file; `[oo_, options_mom_, M_] = mom.run(...)`, `mom.matched_irfs_blocks` and `mom.matched_moments_block` in MATLAB lines | `pydyn/results_mom.py` |
| GMM | theoretical moments at orders 1 to 3 (pruned state space), numerical or analytic standard errors (`analytic_standard_errors`), analytic Jacobian for `mode_compute` 1, 3, 4, 13 and 101 | `mom.py`, `pruned_octave.py`, `perturbation_params_derivs.py` |
| SMM | any order, `simulation_multiple`, `burnin`, `seed`, `bounded_shock_support`, measurement errors, missing data, HP, one-sided HP and band-pass filter | `mom.py` |
| IRF matching | frequentist and Bayesian; order 1, or simulated responses at higher order; `irf_matching_file`; `relative_irf` | `mom.py` |
| Weighting | `identity_matrix`, `diagonal`, `optimal`, a .mat file; several stages; `weighting_matrix_scaling_factor`; `penalized_estimator` | `mom.py` |
| Optimisers | every `mode_compute` that pydyn has, `13` (`lsqnonlin` of Octave's optim package), lists with `additional_optimizer_steps`, `mode_file`, `mode_check` | `lsqnonlin.py` and the shared ports |
| Bayesian IRF matching | random walk, independent, tailored (TaRB) and slice samplers, `mh_posterior_mode_estimation`, `load_mh_file`, `mh_recover`, diagnostics | the samplers of `estimation` |
| Output | `oo_.mom`, `<fname>_mom_results.mat`, mode files, figures, TeX tables, all under Dynare's names | |

Options of another estimator (for example `burnin` with GMM, `first_obs` with IRF matching), sampler options without sampling,
and the blocks `filter_initial_state`, `histval`, `heteroskedastic_shocks` and shocks with `periods` change nothing, as in
Dynare: a warning names them. `observation_trends` stops the command, as in Dynare.
The same holds for `options_.x = ...` lines that name an option of `method_of_moments`: the command takes its settings from
its own options, not from `options_`.

Calibrated measurement errors (`shocks; var y; stderr 0.3; end;` with `y` observed) are part of GMM's model moments, as of
SMM's simulation; Dynare 7.2 leaves them out of GMM's
([DYNARE_BUGS.md](DYNARE_BUGS.md#dynare-bug-mom-gmm-calibrated-measurement-error)).

## Matching impulse responses

`examples/irf_matching/nk_term_premium.mod` is a complete example: a small New Keynesian model, the responses of output, inflation, the policy rate
and the ten-year yield to a policy rate shock and to a term premium shock, first the frequentist and then the Bayesian estimate. Its "empirical"
responses are simulated (`make_irfs.py`), not estimated from actual data.

The steps:

1. **Declare the variables in the units of the data** (percent, annualised points) and list them in `varobs`.
2. **Say what is matched**, one line per variable and shock. Values and weights may be numbers or expressions of the workspace in parentheses:

   ```
   matched_irfs;
   var y;      varexo eps_i;  periods 2:16; values (dat(2,1)); weights (wgt(2,1));
   var rl_ann; varexo eps_tp; periods 1:16; values (dat(1,8)); weights (wgt(1,8));
   end;
   ```

   `periods 1` is the quarter of the shock. Leave out quarters that the identification of the data restricts but the model does not.
   The usual weight is one over the variance of the empirical response. Without `weights` every response counts the same, whatever its unit.
   `matched_irfs_weights` adds covariances between responses.
3. **Scale the shocks.** The model's response is to one standard deviation. Set the standard deviation of the shock in `shocks` to the size of the
   shock in the data, or put it into `estimated_params` (`stderr eps_i, ...`). With `relative_irf` the responses are divided by the standard
   deviation and multiplied by 100.
4. **Estimate.** Without priors `method_of_moments(mom_method = irf_matching, mode_compute = 4)` minimises the weighted distance. With priors for all
   parameters the same command is Bayesian: the distance is the log likelihood of the responses (Christiano, Trabandt and Walentin, 2010), and
   `mh_replic > 0` runs the chains.

From Python:

```python
import pydyn
r = pydyn.dynare("nk_term_premium.mod")
print(r.mom_report)                                     # everything Dynare prints
r.oo_["mom"]["posterior_mean"]["parameters"]["omega"]
r.matched_irfs_table()                                  # list of dicts: endogenous, shock, period, data, model
r.method_of_moments("irf_matching", mode_compute=4, mh_replic=0)      # the command again, with other options
```

**Responses that the model does not give directly** (cumulated responses, sums of variables, another timing) come from an `irf_matching_file`, a
MATLAB function `[irfs, error] = name(irfs, M_, options_mom_, ys_)`. In Python a function does the same and is faster, because it is not interpreted:

```python
def cumulate(irfs, model):                              # irfs: horizon x endogenous variables x shocks
    y = irfs.copy()
    k = model.endo_names.index("dy")
    y[:, k, :] = y[:, k, :].cumsum(axis=0)
    return y                                            # or (y, True) when the parameters are not acceptable
r = pydyn.dynare("model.mod", functions={"cumulate": cumulate})       # irf_matching_file = cumulate in the .mod file
```

`model` has `endo_names`, `exo_names`, `param_names`, `param(name)`, `Sigma_e` and the steady state `ys`.

Things to watch:

- **The printed comparison table has wrong row names in Dynare 7.2** as soon as there are two shocks or the variables are not in alphabetical order:
  the names are sorted, the numbers are by shock, observed variable and period. pydyn prints Dynare's table, warns, and gives the right one with
  `matched_irfs_table()`. The figures are right.
- At `order > 1` the model's responses are simulated averages with new shocks at every evaluation. The distance is then noisy and gradient
  methods stop early; use `mode_compute = 8` or `9` and a large `replic`.
- `<fname>_prior_restrictions.m` is not used by this command (Dynare registers the file and never calls it; pydyn warns).
- Flat directions show up as `NaN` standard errors or a warning about the Hessian. `mode_check` draws the objective around the optimum.

## GMM and SMM

```
matched_moments; c; n; c*c; c*n; c*c(-1); end;
method_of_moments(mom_method = GMM, datafile = 'data.mat', order = 2, weighting_matrix = ['DIAGONAL','OPTIMAL'],
                  mode_compute = 13, analytic_standard_errors);
```

First moments are matched on the raw data, second moments on the filtered or demeaned data. `oo_.mom.J_test` is Hansen's test. With priors GMM and SMM add a
penalty (prior mean and standard deviation, a normal approximation).

## Accuracy and speed

In Octave mode (`octave_exact=True, replicate_dynare_bugs=True`) `oo_.mom` equals Dynare's under Octave 8.4 **bit for bit** on Dynare's test files, with these
exceptions, all traced:

| Files | Difference | Cause |
|---|---|---|
| `cet_imh`, `cet_tarb` | 1e-12, 3e-15 relative in the kernel densities | FFT |
| `dennis_1_estim_MoM` | 2e-15 relative in `oo_.var` | `stoch_simul` before the estimation, not the estimation |
| analytic derivatives at order 3 | rounding | the same formulas summed in another order (at orders 1 and 2 they are Octave's to the last bit) |
| `rbc_irf_matching` | only without the recording of Octave's unseeded `randg` | the chains start from draws of the beta priors (`docs/REPLAY.md`) |

At order 3 the solution comes from the k-order library, whose last bits differ between builds and, with several threads, between two runs of Dynare itself (`docs/HIGHER_ORDER.md`, "Rounding").
The 32 runs of `RBC_MoM_optimizer` (eleven optimisers) end at the same bits.

The default mode uses numpy and compiled code. On the same files it ends at the same optimum to about 1e-7, except where the optimiser stops early on a flat
objective: there the last digits decide where it stops (`cet_mle`: distance 630.14 against Dynare's 630.54; `RBC_MoM_SMM_ME`: 0.0012 against 0.0025).
Numerical standard errors are only as good as their step: the AFVRR files set `se_tolx = 1e-10`, and with it the derivatives are mostly rounding error. The
standard error of `RRA` in `AFVRR_MFB` is then 231 in Octave and between 27 and 411 in the default mode, depending on the processor; the true value is
447.1, which both give with the default step 1e-5. Leave `se_tolx` at its default.

In the default mode pydyn checks this. `options_.mom_standard_errors_method`, set before the statement (pydyn's own; GMM and SMM; Octave mode ignores it), is

- `'check'` (the default): Dynare's numbers, and a warning with names and sizes when rounding error moves a standard error by more than 5 per cent. It costs 8
  evaluations of the moments and changes nothing else. It does not see a step that is too large.
- `'off'`: no check.
- `'adaptive'`: steps relative to each parameter, chosen from the numbers (8 evaluations per parameter), without forming `D'WD`.
  `se_tolx` and `analytic_standard_errors` are then not used. It warns when the result still moves with the error of the derivatives.

The derivatives of the decision rules (`pydyn.perturbation_params_derivs.solution_derivatives`, orders 1 to 3) agree with Dynare's symbolic truth for the
Brock-Mirman model (`BrockMirman_PertParamsDerivs.mod`) to 1e-14 relative.

Seconds for whole files, first run, same machine:

| File | Octave 8.4 | pydyn, Octave mode | pydyn, default |
|---|---|---|---|
| `cet_imh`, `cet_tarb`, `cet_rwmh`, `cet_slice` | 101, 287, 79, 473 | 26, 98, 39, 150 | |
| `cet_mle`, `cet_interface`, `cet_mh_posterior_mode` | 35, 39, 26 | 13, 14, 7 | 9 to 12, 9.5, 4.3 |
| `rbc_irf_matching` | 22.5 | 8 | 3.8 |
| `AnScho_SMM_estimParams0-2` | 88 to 119 | 16 to 20 | 2.5 (first) |
| `AnScho_GMM_estimParams0`, `2` | 15 to 17 | 5.5, 8.7 | 3.7, 2.6 |
| `RBC_MoM_SMM_ME`, `_filter`, `prefilter` | 181, 201, 180 | 29, 10, 15 | 9.7, 5.4, 7.5 |
| `RBC_MoM_GMM_gradient_optim`, `Andreasen` | 113 to 132, 18 | 17, 6 | 7 to 12, 4.4 to 5.4 |
| `RBC_MoM_optimizer` (32 optimisations) | 256 | 119 | |

One evaluation of the objective in the default mode takes about 0.2 to 0.3 ms in the example (order 1, no `irf_matching_file`), 2 ms for GMM at order 2
(`RBC_MoM_Andreasen`) and 5 ms in `cet_mle`: there half is LAPACK's QZ decomposition and a quarter the user's MATLAB file. A Python function in its place
(`functions=`) saves that quarter. In the example 2 x 5000 draws take about 3 seconds; most of the rest is drawing figures.

## Differences from Dynare

pydyn corrects these mistakes of Dynare 7.2 by default and reproduces them with `replicate_dynare_bugs=True`; each warns once per run and has a section
in `docs/DYNARE_BUGS.md`:

| Id | Dynare 7.2 |
|---|---|
| [`mom-j-test-includes-penalty`](DYNARE_BUGS.md#dynare-bug-mom-j-test-includes-penalty) | the J test of method_of_moments includes the prior penalty (penalized_estimator with a last weighting matrix that is not the optimal one) |
| [`mom-smm-variance-factor`](DYNARE_BUGS.md#dynare-bug-mom-smm-variance-factor) | SMM's correction for simulation noise (1+1/tau) is missing from the standard errors, and the J test multiplies by it where the theory divides |
| [`mom-bounded-support-measurement-errors`](DYNARE_BUGS.md#dynare-bug-mom-bounded-support-measurement-errors) | bounded_shock_support does not limit the measurement errors of SMM from above |
| [`mom-duplicate-irf-periods`](DYNARE_BUGS.md#dynare-bug-mom-duplicate-irf-periods) | matched_irfs accepts a period that two entries of one variable and shock give, and the later value silently replaces the earlier |
| [`mom-irf-new-shocks-each-evaluation`](DYNARE_BUGS.md#dynare-bug-mom-irf-new-shocks-each-evaluation) | IRF matching above order 1 draws new shocks at every evaluation, so the objective moves by itself |
| [`mom-irf-table-row-names`](DYNARE_BUGS.md#dynare-bug-mom-irf-table-row-names) | the table that compares data and model impulse responses has the row names in another order than the numbers |
| [`mom-jacobian-numerical-switch`](DYNARE_BUGS.md#dynare-bug-mom-jacobian-numerical-switch) | analytic_jacobian alone does not switch to numerical derivatives when the steady state file changes estimated parameters |
| [`mom-prior-restriction-warning`](DYNARE_BUGS.md#dynare-bug-mom-prior-restriction-warning) | the warning that endogenous prior restrictions are ignored needs both kinds of restriction (&& for //) |
| [`mom-order-3-stops`](DYNARE_BUGS.md#dynare-bug-mom-order-3-stops) | method_of_moments with order=3 or k_order_solver stops: options_mom_ has no field verbosity |
| [`mom-analytic-standard-errors-stop`](DYNARE_BUGS.md#dynare-bug-mom-analytic-standard-errors-stop) | analytic_standard_errors stops when the steady state file changes estimated parameters: options_mom_ has no field dynatol |
| [`mom-analytic-se-steady-state-parameters`](DYNARE_BUGS.md#dynare-bug-mom-analytic-se-steady-state-parameters) | analytic_standard_errors and analytic_jacobian hold parameters fixed that the steady state computes from the estimated ones: wrong standard errors without a message |
| [`mom-irf-file-other-folder`](DYNARE_BUGS.md#dynare-bug-mom-irf-file-other-folder) | IRF matching with an irf_matching_file in another folder stops after the estimation |
| [`mom-prior-restrictions-file`](DYNARE_BUGS.md#dynare-bug-mom-prior-restrictions-file) | <fname>_prior_restrictions.m is not used by method_of_moments, and under Octave its presence breaks the saving of the results |
| [`mom-linear-higher-order-stops`](DYNARE_BUGS.md#dynare-bug-mom-linear-higher-order-stops) | method_of_moments at order 2 or 3 on a linear model (its Hessian is equal to zero): order 1 is used; Dynare 7.2 stops there for GMM and SMM |
| [`mom-simplex-penalized`](DYNARE_BUGS.md#dynare-bug-mom-simplex-penalized) | mode_compute=13 (lsqnonlin) with penalized_estimator stops at a parameter vector where the model cannot be solved: the vector of residuals has another length |

Also:

- A linear model at `order = 2` or 3: the Hessian is zero and the rules are those of order 1.  pydyn runs GMM, SMM and IRF matching at order 1 and
  warns once; under `replicate_dynare_bugs` GMM and SMM stop as Dynare does (`ghxx`, `ghs2` missing) and IRF matching runs
  (`mom-linear-higher-order-stops`).  At `order = 3` Dynare stops for every method before that (`mom-order-3-stops`).
- The analytic derivatives at order 3 (`analytic_standard_errors`, `analytic_jacobian`, `identification(order=3)`) have mistakes in Dynare 7.2
  (registered bugs `ident-*` in `docs/DYNARE_BUGS.md`). pydyn's corrected derivatives agree with the numerical ones.
- `oo_.mom.verbose.*.optimization_info` has the message and the number of evaluations, not the run time.

## Refused

| Option | Why |
|---|---|
| `mode_compute = 11` | the online filter needs a likelihood (Dynare's own error) |
| `mode_compute = 12`, `102` | need MATLAB's Global Optimization Toolbox; not available in Octave either |
| `mode_compute = 13` for IRF matching, filters with GMM, `loglinear`, trends, recursive estimation | Dynare's own errors |
| analytic derivatives of models with `abs`, `max`, `min`, `sign`, `erf`, `normcdf` or external functions | no complex-step derivative; use the numerical ones (the default) |
| `optim = ('Hessian', 0)` or `2` with `mode_compute = 5` | the objective has no contributions by period |
