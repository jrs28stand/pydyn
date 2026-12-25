# The DIME sampler (`posterior_sampling_method='dime_mcmc'`)

DIME is the Differential-Independence Mixture Ensemble sampler of G. Boehl (2022). It is a port of Dynare 7.2's
`matlab/estimation/smc/dime.m` (`pydyn/dime.py`).

An ensemble of `nchain` chains moves together. Each chain takes a step made of the difference between two chains of the
other half of the ensemble. With probability `aimh_prob` it instead tries a draw from a Student distribution fitted to
the ensemble's history. No mode search and no Hessian are needed, so it can be used on posteriors with several modes.
It needs many likelihood evaluations: `nchain × niter`.

## Use

```
estimation(..., posterior_sampling_method='dime_mcmc',
           posterior_sampler_options=('niter', 400, 'tune', 200));
```

| Option | Default | Meaning |
|---|---|---|
| `nchain` | 5 per estimated parameter | chains; at least 7 (see below) |
| `niter` | 1500 | iterations |
| `tune` | `ceil(50000/nchain)` | iterations kept from the end as the posterior sample |
| `aimh_prob` | 0.1 | probability of the independent proposal |
| `sigma` | 1e-5 | size of the noise added to the difference step |
| `gamma` | `2.38/sqrt(2 npar)` | length of the difference step |
| `df_proposal_dist` | 10 | degrees of freedom of the independent proposal |
| `rho` | 0.999 | weight the past ensembles keep |

As in Dynare: `prior_truncation` is reset to 0, there is no mode search, `mh_replic` is set to 0 (so the classical
smoother and forecast at the posterior mean run too), and no marginal data density is computed. `oo_.posterior_mode` is
the best point of all iterations. `oo_.lprob` holds the log posteriors of the kept iterations (not with `nodiagnostic`).
The files are `<dname>/dime/chains.mat`, `<dname>/dime/particles-1-<niter>.mat` and `<dname>/Output/<fname>_mh_mode.mat`.
The posterior analyses (parameter statistics, `bayesian_irf`, `moments_varendo`, `smoother`, `filtered_vars`, `forecast`)
run on the kept draws.

From Python: `Estimation(model).sample(method='dime_mcmc')` returns a `pydyn.dime.DIMEResult` (`chains`, `lprobs`,
`kept()`).

## Closeness to Dynare

Under `octave_exact=True` the chains, the log posteriors and the starting ensemble have Dynare's bits under Octave 8.4
(`tests/test_dime.py`, `tests/data/dime`). Dynare's own test `estimation/dime_mcmc/fs2000.mod` runs; Octave did not finish it within 900 s, so it has no reference. The starting ensemble draws from the priors. Octave does not seed its gamma
generator, so with beta, gamma or inverse gamma priors two Dynare runs differ from each other; the test replays a
recording (`docs/REPLAY.md`).

## Behaviour of Dynare that looks wrong (not yet ruled on)

pydyn does as Dynare in both modes. Removing a key from `pydyn.dime.AS_DYNARE` gives the default mode the corrected
result.

| Key | What Dynare 7.2 does |
|---|---|
| `dime_initial_lprob` | The chains start with their log **likelihood** as the log posterior: the log prior is missing until the chain first moves |
| `dime_tune_off_by_one` | `tune+1` iterations are kept; with `tune = niter` the run stops with an index error |
| `dime_posterior_mean_divisor` | `oo_.posterior.metropolis.mean` and `.Variance` are divided by the number of parameters, not of draws |
| `dime_logpost_index` | The log posterior attached to a subsampled draw is read at an index that counts only the kept iterations, in the array of all iterations |

With `nchain = 6`, which Dynare's own check allows, the run stops in `randi` ("require IMIN <= IMAX"). pydyn stops too.
