# Bytecode follow-ups (8 Dec 2026)

Base: main 7ade5db (pydyn #56). Reference: Dynare 7.2 under Octave 8.4 (`DYNARE_BUILD_DIR=/home/claude/dl/src72/build-octave`). "Equal"
means bit for bit in Octave mode (`PYDYN_OCTAVE_EXACT=1`). Every claim below has a test with an Octave fixture in `tests/data`
(`tests/test_lbj_block.py`, `tests/test_bytecode.py`).

## 1. `stack_solve_algo` 1 and 6, `solve_block_decomposed_problem`

- `pydyn/lbj.py`: `sim1_lbj.m` (with controlled paths), statement for statement. `pydyn/block_decomposed.py`:
  `solve_block_decomposed_problem.m` with `solve_one_boundary`, the two-boundary LBJ and stacked solvers. `block` with the bytecode option
  runs the same code on the MEX file's `evaluate` of each block (`bytecode_wrapper`), as Dynare does for `stack_solve_algo` 1 and 6; for
  the other algorithms the MEX file's own `block_decomposed` solver runs. The checks of `perfect_foresight_solver_core.m` (block with
  `linear_approximation`, `endogenous_terminal_period`, controlled paths; `linear_approximation` needing algo 0 or 7) are ported.
- Equal to Octave: rbc (algo 1, 6), controlled paths (algo 1), ls2003 for block in {0,1} x bytecode in {0,1} x algo {1,6}, ls2003 non-bytecode
  block with algo 0 and 4, rbc_det5 block+bytecode algo 6 and non-block bytecode algo 1.
- Not done, stated: non-bytecode `block` with algo 2, 3, 7, 8, 9, 10 keeps the old stacked Newton path (with the "one solver" warning);
  `oo_.deterministic_simulation.block` is not set; `_lu_solve` (stacked Newton, algo 0 non-block) is unchanged.

### First divergences found and what removed them

1. ls2003, first Jacobian: 1 ulp in `y^(1-alpha)`. numpy `np.power` against libm `pow`. Fix: `matlab._libm_pow` (3000 input pairs with Octave
   results as fixture).
2. 1e-17 later: 2x2 sparse solves. Octave's sparse `\` sends banded and tridiagonal matrices to LAPACK, triangular ones to substitution.
   Fix: `reflapack.sparse_type` and `sparse_mldivide` (161 matrices with Octave's solutions as fixture).
3. 3.6e-15 for algo 0 and 4: three 80x80 UMFPACK solves. Fix: libumfpack through ctypes with the Control Octave sets (found by grid search,
   `IRSTEP=1` decisive), `reflapack.umfpack_solve`.
4. Not removed: lola models. The initial steady state differs from Octave's at about 1e-12 and the block iterates then diverge from the first
   evaluation (lola0: max path difference 1.3e-3, error 2e-7 against Octave's 4e-6). Octave also passes through complex values inside blocks,
   which pydyn's interpreter cannot follow; pydyn sets the period to NaN (the MEX file's `cmplxToReal` behaviour) and falls back with a warning
   for one-boundary blocks. I did not trace why the steady state differs; I make no claim about its cause.

Limits of the sparse solves: CHOLMOD (Octave's path for hermitian full matrices) is not reproduced; the banded-against-full choice near
the density threshold (`SPARSE_BANDDEN = 0.5`) rests on the 161 fixture matrices.

## 2. `markowitz`, `minimal_solving_periods`, `steady_markowitz`

- ls2003 with the bytecode option, block 0 and 1, `stack_solve_algo` 0: `markowitz` 0.0001, 3, 20 and `minimal_solving_periods` 1, 5, 18 give
  Octave paths identical to the default, to the last bit. rbc_det5 likewise (0.01, 5, 200, 4). These options belong to the MEX file's own
  solvers, which these models do not stress. pydyn is equal to Octave in all eight ls2003 runs (test). The values reach the MEX file
  (spy test, earlier).
- `markowitz` of the static solver does matter. rbc_det5 from an initval 1.2 times the steady state, `steady(solve_algo=5, markowitz=50)`:
  Octave's steady state differs from the default by 1.2e-13 (non-block; block and `solve_algo=6` unchanged). pydyn did not follow: the option
  was classed as harmless in `option_policy.py` and dropped. Found by this comparison. Fixed: `markowitz` is honoured for `steady` and `check`,
  as an option and as `options_.markowitz = ...;`; equal to Octave in all three forms (test).
- `steady_markowitz`: rbc_det5 with an endval 1.15 times the steady state, `steady_solve_algo=5`, 50 and 0.0001: no change in Octave, pydyn equal
  (test, block 0 and 1). No model I found shows an effect; the claim is only that pydyn reproduces these runs.

## 3. `solve_algo` 12, 13, 14 (and 1, 2, 4, 9) with bytecode

rbc_det5 from a far initval (Capital 30, ...), `steady(solve_algo=a)`, with and without `block`. First run: 4 and 9 equal, the other five
differed by 7e-14 to 1.8e-13 (also without the bytecode option, and by 3e-8 for algo 1 there). Traced with logs of every residual evaluation
on both sides (a copy of `solve1.m` / `evaluate_steady_state.m` with logging on the Octave side): residual and Jacobian equal at the start;
first divergence at the first Newton step (1.5e-13). Causes: `_solve1`/`_lnsrch1` used numpy `solve`, `@`, `cond`; the Fortran block trust
region (`trust_region.f08`) used numpy norms and scipy LU. Fix, in Octave mode only: Octave's `ddot`, `dgemv`, `rcond`, `\` in solve1; gfortran's
`norm2` (the running-scale algorithm; matches a compiled `norm2` on 1999 of 2000 random vectors, one 1-ulp miss not explained), reference
`dgemv` and `dgesv` in the trust region. Result: algos 1, 2, 4, 9, 12, 13, 14 equal to Octave, block 0 and 1 (14 tests). `solve_algo` 5, 6 run
in the MEX file (equal where run, see section 2).

## 4. Other open items

Dynare 7.2's source decides these. `model_diagnostics.m` does call the MEX file under `options_.bytecode`, but it only prints and pydyn skips
it for every model (it is in the print-only set), so there is nothing to compare. `discretionary_policy` has no `bytecode` call in
`matlab/optimal_policy/` (only `dyn_ramsey_static.m`, already routed). `simul` of backward models: `model_inversion.m` sets
`options_.bytecode = false`. The earlier report listed these three as "not through the MEX file" as if pydyn were missing something;
Dynare does not do it either. Nothing was changed.

## Evidence and docs

README (bytecode section) and `docs/CAPABILITIES_EVIDENCE.md` updated to the above; NOTICE.md lists the two new ports.

## Test change and acceptance rerun

- `tests/test_blocks.py::test_block_option_is_refused_with_dynares_message` expected an error for `model(block)` with `solve_algo = 12` in a
  perfect foresight run. Octave 8.4 does not raise it (it runs `solve_block_decomposed_problem`); after this work pydyn does not either. The test
  now compares the path with the Octave run, bit for bit.
- Acceptance, 41 files matching `rbc_det`, `bytecode`, `lbj`, `block`, `lola`, `ramst_block`, `initval_endval_blocks`: Octave mode, every verdict
  and every row identical to the 8 Dec sweep (38 match, 1 xfail, 1 refused `kalman_skewed/skew_in_shocks_block`, 1 no-comparison). Numpy mode:
  same verdicts except `kalman/block/fs2000` and `fs2000_missing_data`, partial, which main (04b05a7d) gives in numpy mode too.
- Full suite once at the end: 4456 passed, 8 skipped.
