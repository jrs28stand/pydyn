# Dynare's Metropolis files: what pydyn writes, what it reads

`pydyn.dynare()` writes the files of Dynare 7.2's `posterior_sampler.m` / `posterior_sampler_core.m` under `<fname>/metropolis/`
(next to the .mod file), reads them for `load_mh_file` and `mh_recover`, and writes the `_posterior_draws` files of
`posterior_analysis.m`.  Every file is compared with Dynare 7.2 under Octave 8.4 in `tests/test_mh_files.py` (data in
`tests/data/mh_files/octave`, written by the same `mhf.mod` run in Octave): the variables, their order, their shapes and the
values (draws to 1e-9, log posteriors to 1e-8, generator states exactly).  Code: `pydyn/mh_files.py`; the sampler hooks are in
`pydyn/samplers.py` (`states`, `resume`, `snapshots`), the calls in `pydyn/results_est.py` and `pydyn/results_post.py`.

## What is written

| File | Variables | Written when |
|---|---|---|
| `<fname>_mh<k>_blck<b>.mat` | `x2` (draws x parameters), `logpo2`, `LastSeeds` (struct `file<k>` with `Unifor`, `Normal`, `global_stream` per file of the session, accumulated), `accepted_draws_this_chain`, `accepted_draws_this_file`, `feval_this_chain`, `feval_this_file` | every MCMC run, in files of `MAX_nruns = ceil(MaxNumberOfBytes / (npar + 2) / 8)` draws (default `MaxNumberOfBytes = 1e8`) |
| `<fname>_mh_history_<n>.mat` | `record` (`Sampler`, `Nblck`, `MhDraws`, `MAX_nruns`, `AcceptanceRatio`, `FunctionEvalPerIteration`, `InitialSeeds`, `InitialParameters`, `InitialLogPost`, `LastParameters`, `LastLogPost`, `LastFileNumber`, `LastLineNumber`, `MCMCConcludedSuccessfully`, `ProposalScaleVec`, `ProposalCovariance`, `LastSeeds`, later `KeepedDraws`, `InefficiencyFactorsPerBlock`), `version = 2` | one file per session (a fresh run, each `load_mh_file` run, a recovery that writes a new one) |
| `metropolis.log` | the text log | with the history file |
| `<fname>_posterior_draws<k>.mat` | `pdraws` (column 1: the draw; column 2: its `dr`, when the decision rules of all the draws fit in `MaximumNumberOfMegaBytes`), `estim_params_` | `moments_varendo` (the draws `compute_moments_varendo` takes), in files of 100 MB |

The generator states are those of Octave's `rand('state')` / `randn('state')` (625 numbers each), so the draws of a run continued from
the files are those Dynare's own continuation gives.

## What is read

* `load_mh_file`: the last history file and the chain files of an earlier run, pydyn's own or Dynare's.  The chains continue from
  `record.LastParameters`, `LastLogPost`, the proposal (`ProposalCovariance`, `ProposalScaleVec`) and `LastSeeds`; the continuation
  fills the last file of a chain (`LastLineNumber < MAX_nruns`) before it starts a new one, adds a row to `MhDraws`, writes a new
  history file with `InitialSeeds = LastSeeds` and appends to `metropolis.log`.  The posterior statistics are those of all the
  draws.  `load_results_after_load_mh` is implemented (`pydyn/results_est.py`, `_load_results_after_load_mh`; it loads the posterior draws from the files and runs the posterior analyses).
* `mh_recover`: `posterior_sampler_initialization.m`'s recovery: finds the chains that stopped, restores the generator states
  (`LastSeeds` of the last file that exists) and writes what is missing.
* The `_posterior_draws` file and the interpreter function `set_parameters_locally(M_, xparam1)` (returns a copy of `M_` with the
  estimated parameters, shock standard deviations, correlations and skewness replaced; initial endogenous states and calibrated
  covariances of the shocks are refused) which the test files use on its `pdraws{i,1}`.

## When a chain's process dies

Chains that run in several processes (`parallel_workers`, automatic with two or more chains and cores) can lose one of them: the operating system kills it, usually because
memory ran out. The run then stops with a message that says so (it used to wait for ever), and the draws of all chains up to that moment are kept.

* `pydyn.dynare()` writes them to `<fname>/metropolis/<fname>_stopped_chains.mat` (pydyn's own file, not one of Dynare's). Run the same file with `mh_recover`
  in the `estimation` command: every chain goes on after its last draw, and the files at the end are, draw for draw, those of a run without the stop. The file is then deleted. A new run
  without `mh_recover` deletes it too. Without that file `mh_recover` works as Dynare's, from the files of complete blocks of draws.
* `Estimation.sample()` raises `pydyn.stopped_chains.ChainsStopped`. The draws are in `est.stopped_chains` (`draws`, `log_posterior`, `accepted`, `done`: one entry per
  chain) and in a file whose name is in the message: `<save>.stopped.npz` with `save=...`, else `pydyn_stopped_chains_<time>.npz` in the present folder. The same call with
  `recover=est.stopped_chains` (or the file's name) gives the result of a run without the stop.

To use less memory, run the chains one after the other: `parallel_workers=1`, or the environment variable `PYDYN_PARALLEL=0`. The samplers that evaluate many points at a time (`hssmc`,
`dsmh`, `dime_mcmc`, `online`) go on in one process, with a warning.

Chains also run one after the other, with the numbers of a serial run, where a chain depends on the ones before it: discretionary policy,
`lyapunov=fixed_point`, a `.m` steady state file with persistent variables or random numbers, and, without `rng='octave'`,
`nonlinear_filter_initialization=2` (and the inversion filter under `replicate_dynare_bugs`). Earlier versions ran these in processes: see below. Warnings
raised in the processes of the chains are issued again by the call itself.

Code of your own that pydyn cannot look into (a Python `steady_state_fn`, external functions, a prior restrictions file) does not stop the chains from
running side by side. If it keeps something from one call to the next, use `parallel_workers=1`.

Numbers from earlier versions with two or more chains in processes (by default: chains times draws of 2000 or more), against a serial run (measured
on small test models):
`nonlinear_filter_initialization=2` without `rng='octave'` (not `.mod` runs): the second and later chains differ (60 draws: log posteriors by up to 1.7,
parameters by up to 1.4 posterior standard deviations);
discretionary policy: log posteriors differ by up to about 1e-5 with the random-walk sampler (same draws in 1000); the tailored sampler's chains differ
(12 draws: log posteriors by up to 0.8), because its block optimiser magnifies the solver's tolerance;
`lyapunov=fixed_point`: log posteriors differ by up to 5e-9, same draws;
Ramsey model without `lyapunov=fixed_point`: no difference found.

## The slice sampler called from Python

`est.sample(method='slice', ...)`:

* **Start.** `mode=` starts there: one chain at the mode, several drawn around it with `cov=` (else what `jumping_covariance` selects, by default the inverse
  Hessian of the mode object), as with `slice_initialize_with_mode`. Several chains with no covariance stop with a message. Without `mode=` and `x0=` the
  chains start as Dynare's (prior mode; several chains from prior draws) and a warning gives the log posterior there. Dynare's start is also kept with
  `rng='octave'`, in the exact mode, where the sampler options say `slice_initialize_with_mode` 0, and in runs of `.mod` files; a direct call that passes
  `mode=` is told so.
* **Rotated slice.** Directions and widths come from `rotation=`, else `cov=`, else the inverse Hessian of the mode object (runs of `.mod` files: only as
  Dynare).
* **`prior_trunc=0`** is replaced by 1e-10 for the call, with a message (as `dynare_estimation_init.m`); the object's options stay.
* **Arguments without effect** (`jscale`, `jumping_covariance`, `init_scale_factor`, `cov`, `rotation`, `optimizer`, ...) are named in a warning.
* **Several chains** run in forked processes when the run is long enough (about 2000 evaluations of the posterior in all) or `parallel_workers` asks for
  them; the numbers are those of a serial run, and `recover=` / `mh_recover` work as above. They run one after the other where a chain depends on the one
  before: a likelihood with state (discretion, Ramsey with `lyapunov_fp`, user code pydyn cannot see), recorded random numbers, and `use_prior_draws` with
  `rng='octave'` or the exact mode and gamma, beta, inverse gamma or Weibull priors (one generator for all chains). With numpy random numbers every chain
  has its own generator for those priors, so runs that draw from them (`use_prior_draws`, a stuck chain) differ from earlier pydyn versions.

## Sandbox

Files are written only inside the .mod folder and recorded in pydyn's SHA-256 record (`<fname>/pydyn_written_files.json`).  A file
that pydyn did not write (Dynare's own, or one copied from another run) is never overwritten or deleted: a fresh run that finds
Dynare's `mh1_blck1.mat` refuses (`not written by pydyn.dynare()`), and `load_mh_file` / `mh_recover` over Dynare's files can read them but
cannot continue a *partly filled* last file of Dynare (it would have to be rewritten); a full last file, or files pydyn wrote, work.
The Octave-written MH files that the test suite's .mod files `copyfile` are not read from the neighbouring Octave run: the
acceptance runs start without them.

## Differences from Dynare

Dynare bugs, corrected by default and reproduced with `replicate_dynare_bugs=True` (docs/DYNARE_BUGS.md):

* `record.FunctionEvalPerIteration` of the chains `mh_recover` completes or finds complete: Dynare stores the acceptance ratio.
* `mh_recover` when the crashed run had saved two or more files of a chain: Dynare overwrites the first of them and never writes the last
  ones (`mh-recover-several-saved-files`).  pydyn goes on after the last file saved.
* `oo_.posterior.metropolis.mean` and `.Variance` (`GetPosteriorMeanVariance.m`) when a file's kept part is one draw (`sum(x2)'` of a
  row vector is a scalar added to every element).
* The `_posterior_draws` files with more than one file: `pdraws(i,1)` for `pdraws(linee,1)`.  With the decision rules saved
  Dynare stops there (`xparam1(1): out of bound 0`); `replicate_dynare_bugs=True` stops as well.

Other differences:

* `FunctionEvalPerIteration` of TaRB is 1 (`neval = 1` per iteration in Dynare; the block optimisations' evaluations are not counted).
* A `save -append` of Octave writes `record` twice into a history file (the one of `update_last_mh_history_file`); pydyn writes it once.
* `mh_recover` of chains whose temporary files (`<fname>_mh_tmp_blck<b>.mat`, `save_tmp_file`) exist, `mh_recover` with
  `use_mh_covariance_matrix`, and complete chains that follow a stopped one (Dynare itself fails there) are refused.
* The `_Posterior2ndOrderMoments*.mat`, `_PosteriorCorrelations*.mat`, `_PosteriorVarianceDecomposition*.mat` ... files of
  `moments_varendo` are not written (pydyn computes the moments in memory).
* `compute_moments_varendo('prior', ...)` is run as `prior_analysis` does: pydyn draws from the prior (`prior_sampler`, files in
  `<fname>/prior/draws/`, `<fname>/prior/definition.mat`) and fills `oo_.PriorTheoreticalMoments` (`docs/REPLAY.md` for the
  random numbers of the gamma, beta, inverse gamma and Weibull priors).  Order 1 only.
* `mh_initialize_from_previous_mcmc` is supported: pydyn reads the earlier run's record (`LastParameters`, `LastSeeds`) and its
  `prior/definition.mat`, matches parameters by name, draws the new ones around the mode and starts the chain from there.
  Test: `tests/test_prior_rf5.py::test_mh_initialize_from_previous_mcmc` (log, `x2`, `logpo2` against Dynare 7.2).  Dynare itself
  crashes when the previous run has two or more chains; pydyn does not reproduce that crash.

## Acceptance

Where the files are compared with Dynare's, the MCMC output of `estimation/MH_recover/*` is the output of a chain started from the mode
that csminwel (the default `mode_compute`) ends at, and pydyn's end point differs from Octave's by about 1e-3 in one parameter; the
verdicts and the evidence are in `docs/ACCEPTANCE.md` and `tools/accept_known.json`.  With Octave's mode file the
four files agree with Octave on every field the comparison reads (`oo_.convergence` is a struct array the acceptance writer does
not store), except TaRB, whose block optimisations are not reproduced step for step (README, GAPS).
