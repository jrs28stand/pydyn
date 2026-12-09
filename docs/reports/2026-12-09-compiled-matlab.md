# Compiling straight-line MATLAB once (2026-12-09)

Base: main 8ee70836 (local base commit 12c94b4). Code: `pydyn/matlab_compile.py`, hooks in `Interpreter.call_user`
(`compile_straight`, off by default) and in `blocks.py` (`BlockModel.__init__`, `solve_static_blocks`).

## What it does
Straight-line function bodies (assignments, `if nargout ...`, arithmetic, `^`, a fixed set of scalar builtins, `NaN/zeros/ones`
constructors, constant-index reads and writes, `sparse(...)` as an opaque call) are translated to a Python function, once per
(function, argument signature = type/dtype/shape, nargout), and cached. The translator specialises on the concrete signature
(abstract kinds scalar / array(shape) / unknown). Anything outside the subset makes the function ineligible, decided at the
first call; the interpreter is used for that function, nothing is guessed.

## Why the result is bit-identical
* Builtins are looked up at call time in the interpreter's own `BUILTINS`; `^` uses the interpreter's `_pw` (libm pow, same complex-result error).
* Arguments the function writes are copied at entry (MATLAB value semantics); results are the same ndarray/np.float64 kinds as the interpreter's.
* Any exception, shape or type mismatch, or a signature that does not match, returns "not handled" and the interpreter re-runs the call from scratch, so errors (type, message) are the interpreter's own.
* NaN guard: numpy scalar operators and ufuncs pick different NaN operands/signs (`a+b` vs `np.add(a,b)` differ), and the interpreter's choice cannot be reproduced cheaply (ufuncs are about 15x slower). When a written result contains NaN, the call is re-run in the interpreter. Without NaN the two give the same IEEE bits.
* Both modes (default and Octave mode, `reflapack.octave_exact`) are covered by `tests/test_matlab_compile.py`.

## Tests
`tests/test_matlab_compile.py` (6 tests): every block function of lola, lola_mfs1..3, ireland, solve_algo_12_14 purely_* and
simul_backward_12, kalman/block/fs2000, rbc_det5, ep/rbcii, decision_rules/first_order/walsh compared interpreted vs compiled
(normal, negative and NaN inputs, both modes): same error type and message, bytewise-equal outputs; share of compiled functions
above 0.95; subset, error, aliasing and signature-change tests. Full suite with PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1: 4623 passed, 8 skipped.

## Steady-state files: finding
The premise needs correcting. Steady-state work is already compiled: `steady_state_model` blocks go through `steady.py`
`_compiled_block`/`_octave_block`, and `<fname>_steadystate.m` files already have a translator to Python (matlab.py, mode
"compiled"). Profiles of fs2000_2, hssmc and the weibull case show that time as glue (`_dynare_steady_state_file`, `_nan_max`,
`static_residuals`, about 54 us self per call), not interpretation. The new compiler therefore touches only block functions;
the steady-state .m files in Dynare's tests (loops, `eval`) are mostly outside its subset and are served by the existing translator,
so no steady-state-file comparison was added for the new compiler. Trimming that glue is a possible follow-up, not done.

## Timings (warm, default path, single thread; seconds, two warm runs each)
| case | before | after |
|---|---|---|
| block_bytecode/lola_solve_one_boundary | 23.4, 23.7 | 4.1, 4.2 |
| lola_solve_one_boundary_mfs1..3 (sequential, after the lola run) | about 41 each | about 4.7 each |
| estimation/hssmc/dsge_base_hssmc | 23.5, 23.3 | 24.4, 23.8 (no change, as expected) |
| optimizers/fs2000_2 | 18.1, 17.3 | 16.6, 17.6 (no change) |
| estimation/fs2000_with_weibull_prior | 8.1, 8.0 | 10.9, 12.5; re-timed alternately on a loaded machine: base 12.3/12.4/11.6/12.3, new 11.6/13.1/12.4/12.2 (noise, no change) |

mfs1..3 cannot be timed alone (they load the predecessor's results .mat), hence the sequential timing.

## Acceptance (Octave mode, `--jobs 1`, `--force`, one `--only` per folder)
Folders: block_bytecode, steady_state, estimation, optimizers, kalman, particle, observation_trends_and_prefiltering, ep,
deterministic_simulations. Compared with /home/claude/sweep_wb/_verdicts.json over the 412 tests actually run: 246 match, 65
excluded, 60 dynare-failed, 28 xfail, 12 no-comparison, all identical to the baseline verdicts; the one change is
preprocessor_checks/ramst_model_edit match -> refused, the known subset-run artefact (it needs
deterministic_simulations/ramst/Output/ramst_results.mat, written by a predecessor outside the `--only` filter). Nothing worse.
