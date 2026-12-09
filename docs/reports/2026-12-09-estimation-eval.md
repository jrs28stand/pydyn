# Cost of one likelihood evaluation in estimation (2026-12-09)

Base: analytic-hessian e8d17d37 plus the compiled-MATLAB commits (1df8b2a). Commits on top: b703812, 3e553c9, and the
microbenchmark `bench/estimation_eval.py`.

## Microbenchmark
`OMP_NUM_THREADS=1 python3 bench/estimation_eval.py CASE [--octave]` runs the case's .mod file once (to reach its mode), then
times `Estimation._minus_loglik` warm at the first, middle and last recorded points, every call at a slightly different theta
(relative noise 1e-6) so that no estimation cache hits, split by stage (inclusive times; glue = the rest). Cases: fs2000,
dsge_base (the hssmc model), gali (Gali 2015, diffuse filter, the largest estimated model of Dynare's tests that pydyn runs;
Smets-Wouters 2007 under estimation/pct does not run: its unused parameters stay NaN). Microseconds per evaluation at the
mode, fastest of 6 interleaved blocks, base and new alternated on a shared machine, best of 2 rounds:

| case, mode | steady | first order | Lyapunov / init | filter | glue | total |
|---|---|---|---|---|---|---|
| fs2000 default | 148 -> 142 | 252 -> 268 | 222 -> 84 | 311 -> 297 | 147 -> 125 | 1190 -> 1032 |
| dsge_base default | 128 -> 113 | 216 -> 207 | 200 -> 69 | 176 -> 164 | 114 -> 94 | 920 -> 731 |
| gali default | 102 -> 95 | 275 -> 263 | 611 -> 241 | 173 -> 167 | 148 -> 113 | 1382 -> 946 |
| fs2000 Octave | 193 -> 152 | 936 -> 746 | 162 -> 119 | 379 -> 292 | 226 -> 157 | 2040 -> 1588 |
| dsge_base Octave | 122 -> 119 | 592 -> 584 | 111 -> 112 | 157 -> 152 | 124 -> 112 | 1195 -> 1164 |
| gali Octave | 105 -> 98 | 732 -> 696 | 846 -> 607 | 190 -> 188 | 169 -> 130 | 2116 -> 1787 |

(The machine is noisy: single stage figures move by about 10%; first-order and steady-state changes of that size are noise.)
Default path: 13-30% per evaluation. Octave mode: 2-16%; its first-order solution (about 600-900 us, ctypes calls into the
reference LAPACK, about 110 pointer conversions per evaluation) is now the largest cost and was not reduced.

## What changed (all bit for bit, tests in tests/test_ckernels.py)
* `pydyn_lyap_backsub_np` (C, `_ckernels/kalman.c`): `kalman._lyap_backsub` with numpy's own matmul dispatch and OpenBLAS dgesv, for any Schur-factor layout (compared on 600 random cases of 4 layouts). Default path Lyapunov 220 -> 80 us.
* `pydyn_log_vec`: `reflapack.log` (the C library's log per element) in a loop; `pydyn_np_solve`: `numpy.linalg.solve` through numpy's dgesv without numpy's per-call overhead (used in `_solve_reduced`); `pydyn_mt_init_by_array`: Octave's MT19937 seeding (0.6 ms -> microseconds; hssmc seeds 2000 times).
* `kalman._schur_sorted`: the dgees call of `scipy.linalg.schur` with scipy's workspace size cached per n (scipy asks LAPACK on every call).
* Diffuse initialisation: no `scipy.linalg.block_diag`, `setdiff1d` or `isin` (masks instead): Gali 610 -> 240 us.
* `np.all/np.any(np.isfinite(...))` and similar wrappers replaced by array methods on the evaluation path; `_ss_context` without sorted np.asarray conversions.

No shortcut departing from Dynare's algorithm was introduced, so no new option. All new kernels fall back to the previous Python code
without the compiled library (`PYDYN_CKERNEL=0`).

## Identity
In every A/B run the likelihoods of 20 thetas at each of the three points (bit patterns) and the recorded estimation path
(thetas) are equal between base and new, default and Octave mode, all three cases. Octave-mode kernels were not touched except
`reflapack.log`, `init_by_array` and `block_diag` (exact replacements). Acceptance rows show no difference (below).

## Whole-file warm times (default path, one thread, seconds; all warm runs of rounds 3-4, base alternated with new)
| file | base | new | min base -> min new |
|---|---|---|---|
| optimizers/fs2000_2 | 19.1-22.9 | 15.7-19.1 | 17.3 -> 15.7 |
| estimation/hssmc/dsge_base_hssmc | 25.6-30.3 | 20.5-29.0 | 24.8 -> 20.5 |
| estimation/fs2000_with_weibull_prior | 13.4-14.3 | 10.2-12.8 | 11.4 -> 10.2 |
| gsa/ls2003prior | 21.7-23.6 | 19.9-24.6 | 19.1 -> 19.9 (no gain; its time is in other code) |
| estimation/fs2000 | 29.1-31.0 | 25.2-30.4 | 25.5 -> 25.1 |
Another job shared the machine, so only the minima are meaningful: roughly 10-17% on fs2000_2, hssmc and weibull, nothing visible on
gsa and fs2000 (MCMC and posterior statistics dominate there).

## Not done
Python `univariate_kalman_filter` (8% of fs2000_2), `options.accumulated` caching (cannot be keyed safely: options are plain mutable dicts),
the Octave-mode first-order solver (needs a C port of dyn_first_order_solver), `_solve_reduced`'s scipy LAPACK calls (a port would
change bits on the default path).

## Checks
Full suite (PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1, preprocessor exported): 4638 passed, 8 skipped. Acceptance (Octave mode,
--jobs 1, --force; estimation, optimizers, kalman, kalman_filter_smoother, particle, observation_trends_and_prefiltering,
analytic_derivatives, identification, gsa, fs2000) against /home/claude/sweep_wb over the 368 tests that ran: all verdicts
identical (198 match, 70 excluded, 60 dynare-failed, 28 xfail, 12 no-comparison), no row differs. The run used the earlier
verdict file categories; the later 'accepted'/'identical' labels were not available to it.
