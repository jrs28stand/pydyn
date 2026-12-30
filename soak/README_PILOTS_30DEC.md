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
- Not done: the particle filter with other samplers, the medium and large models, DSMH, second seeds.
