# Optimiser end points: verification that the remaining differences are numerical noise

> **Round 6 (docs/WRONGS_NOTES.md, "Round 6: proofs and end points") supersedes the conclusions below for the estimation
> likelihood.**  The premise of this note, that pydyn's and Octave's objectives agree only to rounding because "the
> BLAS/LAPACK operation order differs", is removed in Octave mode (`pydyn.reflapack`, on by default when the reference
> BLAS/LAPACK is present): the first-order solution, `R*Q*R'`, lyapunov_symm, the Kalman filters, the prior densities and the
> data transformations now give Octave's bits, and so do newrat, mr_hessian, csminit, fminunc's `norm(.., "columns")`, TaRB
> and the chain starts.  Measured: optimizers/fs2000_9 (CMA-ES) and optimizers/fs2000_2 (simulated annealing) now
> **match** (they were "proven noise"); optimal_policy/OSR/osr_obj_corr_algo_3 now matches; the newrat runs of
> estimation/MH_recover/* and of reference/post_nk make Octave's calls to the last bit.  The noise demonstrations below
> remain valid descriptions of the numpy/OpenBLAS path (`PYDYN_OCTAVE_EXACT=0`), not of the default.

Files: `optimizers/fs2000_9` (CMA-ES, `mode_compute=9`), `optimizers/fs2000_2` (simulated annealing, `mode_compute=2`),
`optimal_policy/OSR/osr_obj_corr_algo_3` (`osr`, `opt_algo=3`, Octave's `fminunc`).  Reference: Dynare 7.2 under Octave 8.4.
Scripts: `tools/verify_optimisers/` (this file explains how to run them).  Output of every run is kept outside the
repository (`<out>/<name>/`, default `/home/claude/chk_out`).

## Method

For each file the same four questions, answered with measurements and not by argument.

1. **Same random numbers.**  The Octave run is instrumented (copies of `dsge_likelihood.m`, and for the OSR file of
   `osr.objective` and `fminunc.m`, put in front of the Dynare sources in a scratch folder; `/home/claude/dl/src72` is not
   edited).  At the start of the optimiser it writes the `rand` / `randn` state vector, then every objective call
   (x, f) in call order, then the end point.  pydyn's `OctaveRandom` state is compared with the 625-vector, and the next
   5000 uniforms and normals are compared bitwise.
2. **Replay.**  pydyn's optimiser (`pydyn/cmaes.py`, `pydyn/simulated_annealing.py`, `pydyn/fminunc.py`) is run with
   the objective replaced by a table lookup: call number *i* returns the value Octave recorded for call *i*.  Every
   x that pydyn's optimiser asks for is compared bit for bit with Octave's x of that call.  If the optimiser logic is the
   same, the whole path and the end point are bit identical.
3. **Objective at identical points.**  pydyn's own objective is evaluated at every x Octave visited; the differences are
   given in relative terms and in ulps of Octave's value.  Near the optimum (|f - f*| < 0.01) is reported apart from the
   rest, since far away the likelihood is evaluated at ill-conditioned parameter points (see below).
4. **Sensitivity.**  Octave's own optimiser is re-run on Octave's own objective multiplied by (1 + a u), u uniform in
   [-1, 1] with u a hash of (seed, bytes of x), a = 1.2e-14 (the measured rms relative difference of step 3 is 6.8e-15, which
   is the rms of that noise).  The same noise is put on top of pydyn's objective.  If noise of this size moves Octave's own end
   point as far as pydyn's end point is from Octave's, the remaining difference is not evidence of a different algorithm.

Run (`$O` = output folder):

```
python3 tools/verify_optimisers/octave_record.py optimizers/fs2000_9 $O/fs2000_9                  # Octave log, state, end point
python3 tools/verify_optimisers/octave_record.py optimizers/fs2000_9 $O/fs2000_9_oct_noise_1 --noise 1.2e-14 --seed 1
python3 tools/verify_optimisers/pydyn_drive.py   optimizers/fs2000_9 --mode record|replay|eval|noisy [--noise 1.2e-14 --seed 1]
python3 tools/verify_optimisers/analyse.py       fs2000_9                                          # prints the numbers below
python3 tools/verify_optimisers/osr_drive.py     optimal_policy/OSR/osr_obj_corr_algo_3 --mode record|replay|eval|noisy [--noise 5e-15 --seed 1]
```

`CHK_FMINUNC_TRACE=1` makes the Octave side shadow `fminunc.m` so that the trust-region radius, gradient norm, Cholesky
factor and step of each iteration are logged; `osr_drive.py` logs the same from pydyn (`trace=` argument of
`pydyn.fminunc.fminunc`), and the two traces were compared entry by entry.

## Why the objectives differ: conditioning

Both likelihoods are computed with the same formulas, but the BLAS/LAPACK operation order differs (pydyn: QZ and
Kalman filter through numpy / OpenBLAS where `refblas.py` / `lapack_ref.py` do not apply; Octave: reference BLAS 3.12).
Near the optimum that gives a relative difference of about 1e-14 (a few tens of ulps).  At the corners that the global
optimisers visit (alp about 0.75 to 0.85, `ghx` of norm 1e3 to 1e4) a 1e-15 perturbation of the model matrices changes
the log likelihood by O(1) to O(50); Octave itself shows the same spread under such a perturbation (checked with the
`probe` mode: perturbations of 1e-15 of the parameters, in both programs).  These points are never close to the optimum,
and they decide the optimiser's path only through accept/reject comparisons far from the end point.

## optimizers/fs2000_9 (CMA-ES)

| step | result |
|---|---|
| 1 random numbers | `randn` and `rand` state vectors equal, next 5000 normals and uniforms bitwise equal |
| 2 replay | 1820 objective calls: x of every call bitwise equal to Octave's; end point bitwise equal to Octave's |
| 3 objective, 1752 finite points common to both (1864 visited) | finite status identical at all points; 32 bitwise equal; near the optimum (737 points) rms rel 6.8e-15, max 2.1e-14, median 24 ulp, 90th percentile 58 ulp; all finite points median rel 3.8e-15, max 5.4e-12; no point with rel > 1e-9 |
| natural pydyn run | first call whose x differs from Octave's: 1738 of 1820; end point vs Octave: max component rel 7.2e-7, norm rel 5.8e-8 |
| 4 sensitivity (a = 1.2e-14) | Octave's own end point moves by max-component rel 2.0e-7, 2.9e-6, 0, 1.0e-6, 6.5e-7, 4.6e-7 (six seeds; norm rel 1.4e-8 to 8.1e-8).  The same noise on pydyn's objective (30 seeds): median 4.3e-7 (1.1e-7 to 3.9e-6) |

Conclusion: the optimiser is the same algorithm with the same random stream (bit identical path given Octave's values).
The pydyn-vs-Dynare end-point difference (7.2e-7 max component) is inside the spread that objective noise of the measured
size produces in Octave itself.  Pure numerical noise.

## optimizers/fs2000_2 (simulated annealing)

| step | result |
|---|---|
| 1 random numbers | state vectors equal, next 5000 uniforms and normals bitwise equal |
| 2 replay | 13201 objective calls: x bitwise equal in every call; end point bitwise equal |
| 3 objective, 13046 finite points common to both (13245 visited) | 198 bitwise equal; near the optimum (8472 points) rms rel 6.7e-15, max 2.6e-14, median 29 ulp, 90th percentile 53 ulp.  Finite status differs at 31 points (Octave 13065 finite, pydyn 13058): all at the ill-conditioned points described above, where the likelihood is itself rounding noise (rel differences up to 1e41 for points with |f - f*| > 0.01); 238 points have rel > 1e-9, every one with |f - f*| > 0.01 |
| natural pydyn run | first call whose x differs from Octave's: 8172 of 13201; end point vs Octave: max component rel 5.3e-7, norm rel 9.3e-8 |
| 4 sensitivity (a = 1.2e-14) | Octave's own end point moves by max-component rel 1.3e-6, 3.5e-6, 4.5e-7 (norm rel 1.3e-7, 1.4e-7, 6.6e-8).  pydyn with the same noise (20 seeds): median 1.05e-6 (7.6e-8 to 2.2e-6), norm median 9.8e-8 |

Conclusion: same as fs2000_9.  The 31 finite-status differences are not an optimiser difference: the replay (which feeds
Octave's values, finite or not) is bit exact, and the points concerned are the unstable ones where either program's
objective is dominated by rounding.  Pure numerical noise; nothing to fix in `simulated_annealing.py`.

## optimal_policy/OSR/osr_obj_corr_algo_3 (fminunc)

This one did find real (small) differences in pydyn, now fixed.

* The first replay was not bit exact: x differed from Octave's from call 10.  Causes found by comparing the iteration
  traces: (a) `fminunc.py` used numpy for dot products, triangular solves and norms, whose summation order differs from
  Octave's reference BLAS (now `refblas.py` `ddot`, `gemv`, `nrm2` and dtrsv/dtrsm-order triangular solves);
  (b) `cholupdate` downdate computed `rho = sqrt((1-rho)(1+rho))`, qrupdate's `dch1dn` computes `sqrt(1 - rho*rho)`
  (read from the disassembly of `libqrupdate.so.1`), and applied the rotations row-wise where the library applies them
  column-wise.  After the fix `cholupdate` (both signs) equals `libqrupdate` (`dch1up`, `dch1dn`) bit for bit on 300
  random 4x4 cases per sign (`tests/test_optimisers.py::test_cholupdate_matches_qrupdate_arithmetic`).
* Replay after the fix: the four optimiser runs of the file (240, 126, 6, 5 calls) follow Octave's x bit for bit; the end
  point of the `fminunc` run is bitwise equal to Octave's (1.3553295464773178, 1.3966404454429766, 16.666699539778552,
  9.1319901097354563).  The iteration trace (radius, gradient norm, Cholesky factor, step) equals Octave's at every
  iteration.
* Objective at Octave's 240 points: 5 bitwise equal, max relative difference 5.6e-15, max 38 ulp.  The forward
  finite-difference gradient amplifies that by about 1e8 (step sqrt(eps)): an objective difference of 1e-15 is a gradient
  difference of 1e-7.
* Natural pydyn run: first x differing from Octave's at call 5; end point differs from Octave's by up to 6.3e-7 in the
  four parameters at the fminunc stage; after the last stage the recorded `dr.ghx` differs by 3.3e-8 (the acceptance row).
* Sensitivity (`osr_drive.py --mode noisy --noise 5e-15`, pydyn's fminunc, which is now bit-faithful, six seeds):
  gamma_x0 of the final point spans 1.35532942 to 1.35532961 (about 2e-7), against 1.35532951 (pydyn) and 1.35532955
  (Octave).  Noise of the measured size moves the end point by several times the pydyn-vs-Dynare difference of 3.3e-8 in
  `ghx`.  (Some seeds end on a rounded 1.35533, i.e. a different stop of the same flat valley.)

Conclusion: after the fix, fminunc is faithful; the remaining 3.3e-8 comes only from the 5.6e-15 relative objective noise
(a few tens of ulps) amplified by the finite differences.  It cannot be closed without making pydyn's first-order
solution and OSR loss bit identical to Octave's LAPACK/BLAS path.  It stays "wrong" in the acceptance table with class
"Dynare quirk (optimiser end point)", with this evidence.

## Not shown

* Octave's `fminunc` run with noise was not repeated (the sensitivity of the OSR case was measured with pydyn's, which
  replays Octave's iterations exactly).
* The 1.2e-14 noise amplitude is a model (uniform, independent between points); real rounding differences are
  deterministic functions of x.  The distribution of the end points under it is what is compared, not a bound.
