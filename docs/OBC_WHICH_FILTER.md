# Which filter should I use to estimate a model with a bound?

Short advice from a study with simulated data: three models, up to 20 datasets each, 1,909 estimations (`docs/OBC_RECOVERY2.md`). Nothing here changes a default:
without `obc_filter`, pydyn uses Dynare's piecewise Kalman filter.

| Your case | Filter | Settings |
|---|---|---|
| Everyday work, model solved at second order | Ensemble filter | `obc_filter='enkf'`, `obc_method='news'`, `obc_order=2` |
| Checking key results; or the ensemble filter gives no likelihood | Particle filter | `obc_filter='particle'`, `obc_method='news'`, `obc_order=2` |
| Series that begin late or have gaps | Particle filter for the check | `obc_pf_look_ahead` stays on (the default) |
| Model close to linear, bound binds now and then | Piecewise filter | the default |

## Four rules

1. **Estimate the measurement error** (`stderr` of the observed variables in `estimated_params`) rather than fix it. Fixed at a fifth of its true size, it put typical estimates
   15 to 27% off on two of the models. Estimated, it usually cost little.
2. **Compare the impulse responses to every shock, not only to the policy rate.** On the medium-sized model at the bound, the piecewise filter's estimates gave a response to the policy rate shock
   that was 17% off, and responses to technology and investment shocks that were 70 to 81% off.
3. **Check that the model still has a solution at the estimates, with the bound.** On that model it had none at 8 of 20 estimates of the piecewise filter, and at 10 of 20 if the bound was ignored. It always had
   one at the estimates of the two second-order filters.
4. **Do not compare likelihoods between filters.** The ensemble filter's was 5 to 44 log points below the particle filter's at the same parameters.

## What to expect

| | Piecewise | Ensemble, order 2 | Particle, order 2 |
|---|---|---|---|
| One estimation, model with 7 / 15 / 23 parameters | 4 s / 20 s / 40 s | 25 s / 3 min / 14 min | 8 min / 72 min / not run |
| 95% intervals that hold the truth | 69 / 82 / 91% | 94 / 86 / 89% | 97 / 84% / not run |
| Weak point | Overconfident on strongly nonlinear models; its likelihood has jumps, so try several starting points | No likelihood on 4 of 20 and 2 of 8 datasets of the two larger models | Slow; needs measurement error on every series; one constraint |

- **The piecewise filter's intervals:** wider ("robust") standard errors were tried and did not repair them. Much of the problem is that the estimates are off-centre.
- **Posterior sampling:** tune the proposal on draws from the same filter. With the ensemble filter's covariance the piecewise filter accepted 2 to 7% of the draws.
- **Missing data:** the look-ahead usually changes nothing. In one of ten cases with missing data it kept the particle filter from losing the state (spread of the log likelihood across seeds 62 without, 2 with).
- **The ensemble filter needs no look-ahead** with its default density: it moves every member towards the data. On a linear model with 12 series, 8 of them starting in quarter 21, its log likelihood was exact to 0.1.
  With `obc_enkf_density='importance'` it was 14 points too low there with 400 members and 5 with 2,000, all in the quarter in which the series start. Do not use that setting with series that begin late or have long gaps.

## Which sampler?

Advice from a comparison of all eight of Dynare's samplers on the same three models with the filter held fixed (30 December 2026, pydyn branch `wip/obc-joint`, `soak/README_PILOTS_30DEC.md`).
The default is Dynare's random walk; nothing here changes it.

- **For a model with a bound, use DIME:** `posterior_sampling_method='dime_mcmc'`. It needs no mode search and no tuning, and its many chains can find several modes. For the parameter that mixes worst it gave
  3 to 20 times as many effective draws per likelihood as a tuned random walk on the models with 16 and 24 parameters; on the one with 7, usually about as many or up to 3 times as many.
- **DIME needs a proper prior on every parameter** (its starting points are drawn from the priors), and many likelihoods: number of chains times `niter`. Compare two seeds.
- **The random walk and the rotated slice sampler** gave the same posteriors, more slowly.
- **Avoid with the piecewise filter:** independent Metropolis-Hastings (it stayed at a local peak once) and tailored blocks. That filter's likelihood has jumps.
- **Sequential Monte Carlo (`hssmc`):** keep Dynare's 20,000 particles or more. With 4,000 its means were up to 2 posterior standard deviations off on the model with 24 parameters.
- **`online`** cannot treat a bound.
- **A better sampler does not repair a filter.** The piecewise filter's intervals were as overconfident with DIME as with the random walk.

## How far this goes

The data came from the second-order solution, which the ensemble and the particle filter also assume. That favours them on the two nonlinear models. On the model that is linear apart from the bound, the piecewise and the ensemble filter
were equally good. Three models cannot stand for all: if a result matters, simulate data from your own model and see which filter finds the parameters again.

More: `docs/OBC_ENKF.md`, `docs/OBC_PARTICLE.md`, `docs/OCCBIN_PPF.md` (Dynare's own particle filter).
