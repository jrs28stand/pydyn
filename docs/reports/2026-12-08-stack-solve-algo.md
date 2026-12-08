# stack_solve_algo of the perfect-foresight solver without bytecode

Work in `/home/claude/agent_ssa` (git archive of `bytecode-followups`, base 0c402ed; local commits only). Standard: Octave mode
(`PYDYN_OCTAVE_EXACT=1`, reference BLAS/LAPACK, Dynare's bugs replicated) as `tools/accept_pydyn.py` runs.

## Before

`pydyn/perfect_foresight.py` solved every `stack_solve_algo` other than 0, 1, 6 (and 7 with `lmmcp`) by Newton plus a sparse LU of the
stacked Jacobian and gave a warning. That was not honouring the option.

## Now (`perfect_foresight_solver_core.m` value by value)

| value | without bytecode | with bytecode |
|---|---|---|
| 0 | `sim1.m` / `sim1_linear.m`; in Octave mode the Newton step is `A\b` of Octave bit for bit (`block_decomposed._spsolve`: UMFPACK as Octave calls it, band routines) | MEX file (unchanged) |
| 1, 6 | `sim1_lbj.m` / block (unchanged) | unchanged |
| 2, 3 | `sim1.m` with `lin_solve.m` (`pydyn/iter_solve.py`): scipy `gmres` / `bicgstab`, `first_iter_lu`, `block_diagonal_lu` (nlu, nperiods, maxlu, relu), `incomplete_lu` (`ilu` stand-in), `get_iter_tol`, `iter_maxit`, `gmres_restart`, `iter_solver_error_flag` errors; warning once per run (`_opt.warn_once`) | refused (reason below) |
| 7 | `pydyn/stacked_solve.py`: `solve_stacked_problem.m` and `solve_stacked_linear_problem.m` on `dynare_solve` (`solve_algo` 0, 1, 2, 3, 4, 9, 12, 13, 14; `lmmcp` as before), controlled paths, `linear`, `linear_approximation`, Dynare's errors for the unsupported combinations | MEX file stops as in Dynare |
| 8, 9, 10 | `NotImplementedError` naming ParU / PARDISO and "rerun with stack_solve_algo=0" | Dynare's "bytecode is not compatible" |
| 4, 5 | `Invalid value of stack_solve_algo option!` | MEX file |

Also: the old warning path is removed; the block branch (non-bytecode `block`) accepts 2, 3 and 7 and gives the scipy notice for 2 and 3;
`linear_approximation` (0 or 7), `endogenous_terminal_period` (0), controlled paths (0, 1, 2, 3, 6, 7, 8, 9, 10) and
`check_jacobian_singularity` (0, 2, 3, 8, 9, 10: the `sim1.m` check and the `perfect_foresight_solver_core.m` warnings) follow Dynare per
value; `pydyn/option_policy.py` now lists `iter_tol`, `iter_maxit`, `gmres_restart`, `preconditioner`, `block_diagonal_lu_*` and
`check_jacobian_singularity` as honoured. New ports the work needed: `pydyn/fsolve.py` (Octave's `fsolve.m`, `solve_algo` 0), `csolve`
with a sparse gradient (`solve_algo` 3), sparse-aware `solve1` / `trust_region` / `dynare_solve` (`pydyn/steady.py`).

With bytecode, 2 and 3 stay refused: the MEX file calls MATLAB's `ilu`, `gmres` and `bicgstab` through `mexCallMATLAB`; `korder/mex_capi.cc`
implements `svd` only. Serving the three would need a C++ callback bridge (a scipy call from inside the interpreter, with the mxArray
sparse conversions) and a rebuilt `libpydyn_korder.so`; the resulting iterations would be scipy's inside Dynare's interpreter, with no
Octave reference to test against. Judged not feasible in this pass; the refusal's message says so.

## Evidence

Octave runs (Octave 8.4, Dynare 7.2 sources) with shadow `perfect_foresight_problem.m` / `linear_perfect_foresight_problem.m` and a copy of
the MEX file under another name logged every call (x, residual, Jacobian triplets); fixtures in `tests/data/stack_solve_algo/fixtures.npz`
(models `rbc`, `ramst` controlled paths, `swsmall` linear; `tolf=1e-5` explicit, pydyn's default is 1e-9).

* Replaying Octave's own evaluations into pydyn's solver (tests solver arithmetic apart from the model evaluation): the sequence of calls and
  the result are bit-equal for `stack_solve_algo=7` with `solve_algo` 0, 1, 2, 3, 4, 9, 12, 13, 14, for `stack_solve_algo=0`, for controlled
  paths with 7, and for the linear version (the `swsmall` linear real run: 12000 unknowns, 7329 calls, bit-identical).
* Without replay, iterates agree with Octave's to about 1e-14 relative. First divergence traced: pydyn's model Jacobian differs from
  Dynare's MEX output by 1 ulp in some entries (400 of 4595 in rbc), i.e. the evaluation layer, not the solvers.
* 2 and 3 against 0: same solution to `iter_tol` for the three preconditioners (`tests/test_stack_solve_algo.py`). scipy's gmres checks the
  true residual at restarts, Octave's checks the Arnoldi estimate; pydyn scales scipy's `rtol` and applies Octave's criterion afterwards, which
  fixed a case (`ls2003` block) where scipy reported non-convergence and Octave converges. This is why the warning is kept.
* `tests/test_stack_solve_algo.py` (31 tests), `tests/test_lbj_block.py`, `tests/test_options.py`, `tests/test_perfect_foresight.py`,
  `tests/test_bytecode.py`, `tests/test_option_policy.py` pass.

## Defect found on the way

`deterministic_simulations/homotopy_histval` aborted its worker (`double free or corruption`) once Newton steps went through
`reflapack.sparse_mldivide`: it pruned zeros (`eliminate_zeros`) in the caller's CSC arrays in place, and a later SuperLU call on that matrix
corrupted the heap. Fixed (the function works on a copy); `_lu_solve` and `_backslash` also return NaN for non-finite input instead of
handing it to SuperLU. Commit 34e184a.

## Acceptance (Octave mode, against `/home/claude/sweep_wb/_verdicts.json`, read only)

`tools/accept_pydyn.py --jobs 1` then `tools/accept_compare.py` (verdicts in `/tmp/ssa/acc7_verdicts.json`), one process at a time:
`deterministic_simulations/` (77 files, includes the ssa=7 files `rbc_det_stack_solve_algo_7` and `_exo_lag` / `_exo_lead`,
`ramst_pf_controlled_paths_ssa7`, `_check`, `linear_approximation/sw`, `lbj/rbc`, `homotopy_histval`), `optimal_policy/RamseyConstraints/test1`,
`ep/` (including `rbc_bytecode`, `rbc_mc`), `block_bytecode/` (ireland and the lola files), `equation_tags/`, `histval_initval_file/`,
`steady_state_operator/`, `examples/perfect_foresight/`: 104 files, all `match`; none worse than `_verdicts.json`. (The first read of
`_verdicts.json` showed `homotopy_linearization_condpaths`, `homotopy_marglinearization_condpaths` and
`pfwee_homotopy_linearization_condpaths` as `wrong`; the file now says `match` for them, so it was updated meanwhile; they match in this run.)
`path/lcp/mod1` and `mod1a` (`stack_solve_algo=7`, `lmmcp`) are not in the Dynare reference set and were not compared; their pydyn runs
are unchanged code paths (`lmmcp` route).

## Limits

* 2 and 3 are not bit for bit (scipy's solvers; documented, warned once per run).
* `dynatol.f` default stays pydyn's 1e-9 (Dynare 1e-5); an `ssa=7` run that sets no `tolf` stops on a tighter residual than Dynare's.
* Bytecode with 2 and 3, and 8 to 10 in any mode, are refused.
* `oo_.deterministic_simulation.block` is still not set for non-bytecode `block`.
