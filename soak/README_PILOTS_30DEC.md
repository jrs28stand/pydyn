# Two pilots, 30 December 2026: joint sampling, and the choice of sampler

Research code, not part of pydyn. `soak/joint` and `soak/samplers`; branch `wip/obc-joint`.

## Joint sampling of parameters and shocks (no filter)
Given parameters, start and shocks the model is deterministic, so the joint density needs no filter. Order 2 (pruned), with or without one bound (news method).
The path equals pydyn's own transition to 1e-14; the gradient equals finite differences to 1e-4 or better.

- `kernel.py` path and adjoint, `rules.py` the density (`Guided`: the coordinates that made it work), `nuts.py` the sampler, `chain2.py` one chain.
- **Coordinates matter most.** With the shocks as plain unknowns, parameters and shocks lie on a thin curved ridge because the measurement error is small, and the joint peak is useless
  (one standard deviation runs to zero). `Guided` draws each shock from its law given the state and all later data in the model linearised around a fitted path (a backward
  Kalman-type pass). The change of variables is exact, so a poor linearisation costs speed, not correctness.
- The gradient is exact for the shocks and by differences for the parameters (this takes most of the time: one model solution per parameter).

| | Joint: effective draws (min / median over parameters) | s, sampling + warm-up | Particle filter chain: effective draws | s |
|---|---|---|---|---|
| borrow 1 (bound) | 260 / 532 of 1,000 | 2,356 + 945 | 140 / 269 of 8,000 | about 9,600 |
| borrow 2 | 83 / 187 of 700 | 1,642 + 1,181 | 242 / 302 | about 9,600 |
| borrow 3 | 80 / 183 of 700 | 3,206 + 1,182 | 232 / 302 | about 9,600 |
| An-Schorfheide, no bound, 13 parameters | 36 / 385 of 700 | 1,258 + 976 | 11 / 34 of 2,700 | 1,552 |

The particle seconds on borrow are 8,000 draws at about 1.2 s (the study's timing), without its burn-in. The An-Schorfheide particle chain had its proposal from the joint run and one
filter of 1,000 particles; its acceptance was 8%, so its means are rough (11 to 62 effective draws).
borrow: all 21 posterior means within 1.4 standard errors of the particle filter's, standard deviations 0.92 to 1.12 times its; 95% ranges hold the truth 21 of 21 (particle filter 20).

Not tested: medium and large models, very small measurement error, several bounds, other data sets of the smooth model. No unique solution at the bound would make the density jump.

## Samplers with the filter held fixed (borrow, 1% measurement error)
Piecewise filter, datasets 1 to 3; "flat" = the study's flat priors, otherwise the priors of borrow.mod. Table: `samplers/data/summary.txt`.

- DIME, random walk and (dataset 1) slice agree with each other and with the study. 95% ranges with flat priors, truth inside of 21: DIME 13, random walk 12, slice 13 (study: 12).
- Dataset 3, flat priors: DIME and the random walk both put RHOM near zero (true 0.7), as the study did. It is the filter's likelihood, not the sampler. With the model's priors it goes away (0.59 to 0.63).
- DIME gave the most effective draws per likelihood in 4 of 5 runs, and needs no mode search or tuning. In the fifth (dataset 3, flat) its worst parameter mixed worse than the tuned random walk's.
- Slice needs about 60 likelihoods per draw and had not converged on datasets 2 and 3. Tailored blocks: 440,000 to 520,000 likelihoods for 4 to 11 effective draws, wrong ranges. Its mode
  searches fit a likelihood with jumps badly.
- Sequential Monte Carlo (2,000 particles, Dynare's default is 20,000; dataset 2 not run) agrees with DIME; wider for GAMMAC on dataset 3.
- Ensemble filter, flat priors, DIME, datasets 1 and 3: as the study.

## The full set of Dynare 7.2's samplers (same day, `samplers/run2.py`, `samplers/online.py`)
All eight methods, through pydyn's `Estimation.sample`, priors of the model files, 1% measurement error. Full table: `samplers/data/summary2.txt`. Smallest effective number of draws over
the parameters per 1,000 likelihoods (tuning not counted: 31,000 likelihoods or fewer for every sampler but DIME, slice and the SMC methods, which need none):

| Filter, model, dataset | DIME | random walk | random walk, Student | independent | rotated slice | slice | tailored blocks |
|---|---|---|---|---|---|---|---|
| Piecewise, borrow 1 | 13.2 / 12.2 | 8.8 / 14.2 | 12.8 | 0.15 | 6.3 | - | - |
| Piecewise, borrow 2 | 6.5 | 1.9 | 3.7 | 0.08 | 1.3 | 0.27 | 0.03 |
| Piecewise, borrow 3 | 6.9 / 2.3 | 2.4 / 3.6 | 1.1 | 0.8, wrong mode | 1.9 | - | - |
| Piecewise, nkbase 1 | 13.2 / 13.0 | 4.0 | - | 0.11 | 1.2 | - | - |
| Piecewise, nkbase 2 | 8.2 | 0.4 | - | - | - | - | - |
| Piecewise, sw 1 | 13.9 | 4.6 | - | 0.7 | 2.3 | - | - |
| Ensemble, borrow 1 | 30.9 | 21.3 | - | 40.7 | 9.7 | - | - |
| Ensemble, nkbase 1 | 18.5 | - | - | - | - | - | - |
| Particle (fixed random numbers), borrow 1 | 38.1 | - | - | - | - | - | - |

(two numbers: two seeds)

- **Samplers that converge agree.** DIME, random walk and rotated slice: posterior means within 0.24 posterior standard deviations of each other for every parameter, on all three models.
- **Independent Metropolis-Hastings** fails with the piecewise filter (a normal around the mode is a poor picture of that posterior); on borrow 3 it stayed in a local peak about 5 log points
  lower. It is the best of all with the ensemble filter on borrow.
- **Sequential Monte Carlo (hssmc, 4,000 particles, Dynare's default 20,000)** is right on borrow, not on the larger models: means up to 0.85 (nkbase) and 2.2 (sw, crhob) standard deviations off.
- **DSMH (N = 60, default 200)**: borrow only; means within 0.31 standard deviations, ranges 0 to 30% too narrow.
- **Tailored blocks**: 4 to 11 effective draws from 131,000 or more likelihoods.
- **Online** (An-Schorfheide without a bound, 5,000 particles, 1% measurement error): all particles collapse to one point by period 25; the same when repeated. It cannot treat a bound.
- **Particle filter with DIME, borrow 1**: means within 0.3 standard deviations of the study's particle chain.
- **Coverage** with these priors, piecewise filter, DIME: borrow 16 of 21, nkbase 26 of 32, sw 22 of 24. Two priors differences from the study: proper priors, centred on or near the truth for nkbase and sw,
  and all parameters estimated. So this says little about the piecewise filter; the flat-prior figures above do.
- Not done: ensemble filter on sw, particle filter on nkbase and sw, SMC at Dynare's default sizes, tailored blocks and DSMH on the larger models.
