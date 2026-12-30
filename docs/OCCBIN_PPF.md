# Dynare's particle filter for OccBin models

Dynare 7.2 has a piecewise-linear particle filter for models with occasionally binding constraints ("ppf"). pydyn has it since
25 December 2026 (`pydyn/occbin_ppf.py`). It is there to reproduce Dynare and to compare. pydyn also has a particle filter of its own,
`obc_filter='particle'` (`docs/OBC_PARTICLE.md`). The two do not estimate the same number: see "Comparison".

## How to use it

In a .mod file, before `estimation`:

```
options_.occbin.filter.particle.status = true;
options_.occbin.filter.particle.number_of_particles = 127;
```

From Python: `OccbinEstimation(model, data, occbin={"filter.particle.status": True, "filter.particle.number_of_particles": 127})`.
After an evaluation, `est.last_result.particles` lists for every period both likelihood terms (`pkf`, `ppf`, as minus the log
density), the effective sample, the number of rounds and the regimes of the particles. `use_pkf` says where the piecewise Kalman
filter's distribution was kept.

**`occbin_setup(particle_filtering, ...)` works** in pydyn. In Dynare it does nothing, because `occbin.setup` does not copy these options
([`ppf-setup-not-copied`](DYNARE_BUGS.md#dynare-bug-ppf-setup-not-copied)); with `replicate_dynare_bugs=True` pydyn ignores it too and
names the line to write instead.

`cli.evaluate.posterior_kernel(x)` gives the posterior kernel with the options as they stand.

| Option (`options_.occbin.filter.particle.`) | Default | What it does |
|---|---|---|
| `status` | false | The filter for the whole sample. It switches itself off once the data determine the state. |
| `../init_periods_using_particles` | false | Particles only until the Kalman filter's distribution is accepted. |
| `number_of_particles` | 127 | |
| `state_importance_sampling.pkf_init` | true | Draw the state of the period before with the Kalman filter's smoothed distribution as proposal. false: move the particles forward as they are. |
| `state_importance_sampling.logpost_crit_threshold` | 5 | Try again in other ways if the period's -2 log likelihood is further than this from the Kalman filter's. |
| `state_importance_sampling.slice_override_iteration`, `slice_burnin` | 100, 10 | After so many rounds a slice sampler draws the state. |
| `draw_states_from_empirical_density` | true | false: draw the particles again from a normal distribution with their moments. |
| `use_pkf_updated_state_threshold` | 1 | Share of particles in the Kalman filter's regime needed to go back to its distribution. |
| `diagnostics.status`, `.nograph`, `.graph_periods` | false, true, [] | QQ plots in `<name>/occbin_ppf_graphs`. |
| `empirical_data_density.status`, `tobit` | false | Dynare computes densities and throws them away. Only the extra random numbers matter. |

Accepted with a message, because Dynare reads them nowhere: `initial_state_ergodic_simul`, `number_of_shocks_per_particle`,
`state_draws`, `empirical_data_density.kernel_density`. Refused: `ensemble_kalman_filter=true`, where Dynare stops; pydyn's own is
`obc_filter='enkf'`.

**Figures.** pydyn draws the two QQ plots that Dynare draws under Octave. Under MATLAB Dynare draws six more (`tiledlayout`). They could
not be checked here and are not drawn.

## Weighting an earlier chain again

```
options_.occbin.posterior_importance_sampling.filter = 'ppf';        // or 'pkf'
options_.occbin.posterior_importance_sampling.orig_dname = 'mymodel';  // the run with the chain
options_.occbin.posterior_importance_sampling.orig_fname = 'mymodel';
options_.occbin.posterior_importance_sampling.sub_draws = 600;
oo_ = occbin.posterior_importance_sampling(M_, estim_params_, oo_, options_, bayestopt_);
```

It takes draws of an earlier chain, evaluates the new posterior kernel at each, and draws again with these weights. The results are in
`oo_.occbin.posterior_*`, `oo_.occbin.ESS`, `<name>/metropolis/<name>_occbin_importance_sampling.mat` and `<name>/Output/<name>_mhocc_mode.mat`.

## How the filter works

The piecewise Kalman filter runs as always; the particles never enter it. In each period:

1. Draw the state of the period before.
2. For each particle find the regime that fits the data. Its likelihood is the normal density of the data in that regime.
3. Weight the particles, draw again, repeat until half of them count.
4. If all particles are in the Kalman filter's regime, go back to the Kalman filter's distribution. Otherwise keep the particles.

Dynare sets the random numbers to the same start at every evaluation, so the likelihood is a fixed function of the parameters. It is
not smooth.

## Agreement with Octave

| Case | Largest difference in the log posterior |
|---|---|
| 8 small cases, 54 settings (redraws, slice sampler, missing data, two constraints); in 6 Dynare stops, and so does pydyn | 1e-12 |
| Smets-Wouters, 210 periods, 64 particles | 9e-13 in Octave mode, 6e-12 by default |
| Importance sampling, 25 and 60 draws | 1e-13 relative |

**One condition.** The draws depend on the signs of singular vectors. If a state variable has no variance, rounding decides the sign. The numbers
above use the signs of the Octave run. With its own signs pydyn is as far from Octave as two seeds are from each other: on
Smets-Wouters 0.16 to 0.33 log points with 64 particles. Expect the same between two computers that both run Dynare.

One evaluation on Smets-Wouters takes 0.5 s here and 171 s in Octave. `swpkfppf.mod` runs in 10 s once
`filter_covariance` is taken out (the OccBin smoother refuses it). `bf_ppf.mod` stops here and in Octave: it continues a chain written by
MATLAB, whose random numbers cannot be continued.

## Comparison with `obc_filter='particle'`

Small New Keynesian model with a lower bound, three observed series, measurement error, 90 periods. Script and numbers: 25 December 2026.
"True" in the text means an independent calculation by importance sampling.

| | Dynare's ppf | pydyn's own |
|---|---|---|
| What it estimates | An approximation, also with infinitely many particles | The model's likelihood, without bias |
| Density of the data given a particle | The whole normal density of one regime | Both sides of the bound, each cut off at the bound |
| Bound far away | The Kalman filter exactly, without noise | The Kalman filter plus simulation noise |
| Constraints | One; two only with `pkf_init=false` | One |
| Measurement error | Not needed | Needed on every observed series |
| Several solutions | Takes the one found from the Kalman filter's regime; if that start fails, adds up the likelihoods of those its search finds | One solution, chosen by `obc_selection` |
| Order | 1 | 1 or 2 |
| Smoother | The Kalman filter's | None |

**Noise and time** (standard deviation over seeds, data set with 6 periods at the bound):

| Particles | ppf: log likelihood (sd) | s | own: log likelihood (sd) | s |
|---|---|---|---|---|
| 127 / 200 | 23.44 (0.04) | 0.11 | 23.49 (0.32) | 0.15 |
| 511 / 1,000 | 23.45 (0.01) | 0.25 | 23.65 (0.16) | 0.46 |
| 2,047 / 5,000 | 23.44 (0.004) | 0.51 | 23.68 (0.10) | 2.1 |
| 20,000 | | | 23.71 (0.03) | 10 |

ppf has much less noise. More particles do not bring it to the likelihood.

**Bound not reached.** Data without a period near the bound: Kalman filter 25.389, ppf 25.389 at every number of particles, own 25.42 (sd
0.04). Bound removed altogether: Kalman 20.721, ppf 20.721, own 20.718 (sd 0.03).

**Bound binding.** Distance to the own filter (4,000 particles, five seeds; standard error 0.02 to 0.07), 8 data sets at two parameter
vectors each, 1,023 ppf particles, root mean square in log points:

| | Bound binds 3% of the time | 18% |
|---|---|---|
| Piecewise Kalman filter | 1.28 | 1.66 |
| ppf as Dynare | 1.10 | 1.54 |
| ppf with the state drawn (corrected, below) | 1.08 | 1.54 |
| *Error in the difference between the two parameter vectors* | | |
| Piecewise Kalman filter | 1.86 | 0.77 |
| ppf as Dynare | 1.12 | 0.51 |
| ppf with the state drawn | 1.06 | 0.27 |

So ppf is only a little closer to the likelihood than the piecewise Kalman filter in levels, and clearly closer in differences, which are what
estimation uses.

**Where the distance comes from.** Mostly from the density in step 2. In one period ppf gives a log density of -3.8, the Kalman filter -1.8, the own filter -7.9. The
true value is -8.2. Particle by particle Dynare has -1.8 where the truth is about -7: the regime with the bound binding fits the data, but only
a small part of the shocks leads there, and the density is not cut accordingly. The piecewise Kalman filter makes the same approximation. It is
part of the method, not a slip in the code.

**The particles lose their uncertainty in Dynare** (`ppf-updated-state-is-a-mean`). After the update a particle holds the *mean* of the state given the
data. What the data leave open about the period's shocks is dropped. If the particles are kept for many periods their variance goes to zero, and the likelihood
does not reach the Kalman filter's even in a linear model: 34.82 against 34.15 in Octave, 40 periods. With the default options the effect
is small, because the filter goes back to the Kalman filter's distribution as soon as the particles agree:

| Effect on the log likelihood | Bound binds 3% | 18% |
|---|---|---|
| Root mean square | 0.14 | 0.27 |
| Largest | 0.29 | 0.58 |

It is zero while the bound is not in play. Drawing the state instead leaves the distance to the true likelihood in levels
as it was, and halves the error in differences where the bound binds often. The effect would grow with longer spells at the bound and with
`use_pkf_updated_state_threshold` above 1.

**Which to use.** To estimate a model with one constraint and measurement error: pydyn's own. To reproduce Dynare (`replicate_dynare_bugs=True`), or without measurement
error: ppf. One model was studied; sizes will differ in others.

**The start.** With the default `pkf_init=true` Dynare's filter does not start blind: with 12 observed series and the bound out of the way it equals the
Kalman filter, also if 8 of the series begin 20 periods late. With `pkf_init=false` (in Dynare the only setting that runs with two constraints) it does: in the same model the first
period is too low by 37, 26 and 15 log points with 127, 511 and 2,047 particles.

## Dynare's bugs

The table above ("Noise and time", "Bound binding") was made with Dynare's behaviour (`replicate_dynare_bugs=True`) unless it says "corrected".
By default pydyn corrects the following; the sections are in [DYNARE_BUGS.md](DYNARE_BUGS.md).

| Id | Dynare | pydyn by default | With `replicate_dynare_bugs=True` |
|---|---|---|---|
| `ppf-updated-state-is-a-mean` | see above | Draws the state from its distribution given the data | Dynare's |
| `ppf-harmonic-mean-jacobian` | After the slice sampler the period's -2 log likelihood is too low by the log determinant of the state's covariance matrix | Adds it | Dynare's |
| `ppf-redraw-keeps-weights` | A particle drawn again after a failed update keeps the weight terms of the first draw | Uses its own | Dynare's |
| `ppf-setup-not-copied` | `occbin_setup(particle_filtering, ...)` has no effect | Copies the options | Dynare's |
| `ppf-diagnostics-never-stop` | With diagnostics the particles stay on, and the run stops once the state is known | Switches them off as without diagnostics | Dynare's until it would stop, then off |
| `ppf-two-constraints-stop` | Stops with two constraints unless `pkf_init=false` | Runs | Runs |
| `ppf-no-state-uncertainty-stops` | Stops when the state is known exactly | Runs | Runs |
| `ppf-first-period-update` | Stops with `first_period_occbin_update` above 1 | Runs | Runs |
