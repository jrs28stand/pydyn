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

## Dynare bugs corrected

Sections of [DYNARE_BUGS.md](DYNARE_BUGS.md); `replicate_dynare_bugs=True` gives Dynare's results.

| Bug | What Dynare 7.2 does |
|---|---|
| [`dime-initial-log-posterior`](DYNARE_BUGS.md#dynare-bug-dime-initial-log-posterior) | The chains start with their log **likelihood** as the log posterior |
| [`dime-tune-one-more`](DYNARE_BUGS.md#dynare-bug-dime-tune-one-more) | `tune+1` iterations are kept; with `tune = niter` the run stops |
| [`dime-posterior-mean-divisor`](DYNARE_BUGS.md#dynare-bug-dime-posterior-mean-divisor) | `oo_.posterior.metropolis.mean` and `.Variance` are divided by the number of parameters |
| [`dime-logpost-index`](DYNARE_BUGS.md#dynare-bug-dime-logpost-index) | A subsampled draw is given the log posterior of another draw |
| [`dime-missing-jacobian`](DYNARE_BUGS.md#dynare-bug-dime-missing-jacobian) | The Jacobian of the transformation is left out |

## The Jacobian of the transformation

The chains move in transformed coordinates, and Dynare leaves the Jacobian of the transformation out
([`dime-missing-jacobian`](DYNARE_BUGS.md#dynare-bug-dime-missing-jacobian)), so that its draws do not follow the posterior. pydyn
includes it. The check of 29 December 2026, posterior means and standard deviations:

- A small linear model with four parameters and uniform priors: grid integration gives means of two standard deviations of 0.755 and
  0.389; pydyn's DIME (40000 draws, three seeds) is within 0.03 posterior standard deviations of the grid for all four parameters;
  Dynare's gives 0.838 and 0.256.
- The fs2000 model of Dynare's test, nine parameters with beta, normal, uniform, gamma and inverse gamma priors, against random-walk
  Metropolis-Hastings (1.2 million draws): pydyn (135000 draws, two seeds) is within 0.02 posterior standard deviations in every mean and
  within 2% in every standard deviation. Dynare's formula is off by up to 0.54 standard deviations in a mean (`del`) and gives that
  parameter's standard deviation 15% too small.

The bounds of the transformation are the prior's support, widened by 0.01 where the density does not vanish at the bound (as `dime.m`
does); a draw outside the support has density zero.

With `nchain = 6`, which Dynare's own check allows, the run stops in `randi` ("require IMIN <= IMAX"). pydyn stops too.
