# estimate_initial_states_endogenous_prior: ported (8 Dec 2026)

Target: `estimation/slice/fs2000_estimate_initial_states` (was `refused`). Now `partial`: 1111 fields match, 15 are skipped as
"replayed-chain-inherited" (explained, not verified), 1 is ignored (`dr.sdim`). Base commit 8e74c5a; the port is in `pydyn/init_states.py`
plus gated hooks in `estimation.py`, `samplers.py`, `smoother.py`, `results_est.py`, `results_post.py`, `reflapack.py`.

## Scope (claims no broader than the evidence)

Supported: `estimate_initial_states_endogenous_prior` with `posterior_sampling_method='slice'` (the only sampler Dynare allows it with here),
one new chain, level (not loglinear) models, the multivariate filter, complete data, `kalman_algo` 0 or 1.
Refused with an explicit error: other samplers, several chains, `mh_initial_state`/x0, load/resume, loglinear, `conditional_likelihood`,
`dsge_var`, heteroskedastic filter, other `kalman_algo`, `filter_initial_state` blocks. The `_log` variant has no Dynare reference
(Dynare times out), so nothing is claimed for it.

## Steps, each compared with Octave 8.4 / Dynare 7.2 before the next

1. Parameter layout (`xparam1`: stderr, ME, corr, skew, init states in `dr.state_var` order m,k,y,P, then structural params), `lik_init=2`,
   `Harvey_scale_factor=0`: equal to Octave dumps.
2. Objective with the endogenous prior (`init_state_endogenous_prior`, SVD in `reflapack.svd_full`): bit-equal in Octave mode.
3. Smoother started from the estimated initial state: equal to 1e-12.
4. `set_init_state` (400/400 bit-equal), `draw_init_state_from_smoother` (65/65 bit-equal), slice sampler hooks (8-draw chain bit-equal to Dynare's
   when fed Dynare's prior bounds).
5. Result tables: `oo_.posterior_*.init_state.<var>`, `INIT_<var>` names; `bayestopt_.name` keeps "init m".

Tests: `tests/test_initial_states.py` with fixtures in `tests/data/init_states/` (Octave dumps, `.mod`, the gate).

## Gate: existing estimation unchanged

Everything is gated on the option. `tests/data/init_states/gate.py` was run on the base commit (8e74c5a) to make `gate_baseline_8e74c5a.npz`; the test in
`tests/test_initial_states.py` reruns it on the new code (Octave-exact and numpy paths) and requires bit-identical results.

## Why the acceptance verdict is partial (traced first divergence)

With Dynare's own prior bounds the chain is bit-identical. pydyn computes the bounds with scipy inverse CDFs; Octave's differ by up to
1.3e-8 relative (measured: `del` lb 5.9e-9, ub 1.3e-8; `rho` ub 9.7e-9; `gam` lb 8.2e-10; shock stds and init bounds equal or 1e-15). That changes the slice widths,
hence the replayed chain, and the posterior mean differs by 1.3e-8 relative. The 15 skipped fields are those computed at the posterior mean.
This is the same cause as the existing partial `estimation/slice/fs2000_slice_use_prior`. Not fixed here (prior inverse-CDF is shared code).

## Dynare behaviour found (reproduced)

- `draw_init_state_from_smoother` always runs `DsgeSmoother` (lik_init=1), even for the initialisation draw; the Pstar branch is only for OccBin.
- In the sampler context `qz_criterium = 1+1e-6` (`select_qz_criterium_value`, since lik_init != 1).
- The initialisation draw (one chain) uses Dynare's global stream, not the chain seed.
- Dynare bug `slice-init-state-missing-ys0` (registered in `pydyn/dynare_bugs.py`, README section): one `set_init_state` call in `slice_sampler.m` omits `ys0`; reproduced in testing mode, corrected otherwise. Not reached by the target.
- In numpy mode the smoother's last-bit differences are amplified about 1e2 per draw through `set_init_state`; the Octave-exact path (reflapack) is used in Octave mode.

## Acceptance reruns (Octave mode, vs `/home/claude/sweep_wb/_verdicts.json`, none worse)

| file | before | now |
|---|---|---|
| `estimation/slice/fs2000_estimate_initial_states` | refused | partial |
| `estimation/slice/bf` | match | match |
| `estimation/slice/fs2000_slice_use_prior` | partial | partial (same 207 rows) |
| `estimation/fs2000_initialize_from_calib` | match | match |
| `estimation/slice/fs2000_slice`, `_log` | dynare-failed (timeout) | not run, no reference |
