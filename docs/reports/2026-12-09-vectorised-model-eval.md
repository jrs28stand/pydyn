# Vectorised model evaluation across periods (2026-12-09)

## What was done

* `Model.values_batch(fn, Y, X, params, ss)` and `dynamic_resid_batch`, `dynamic_jac_values_batch`, `dynamic_jac_batch`
  (pydyn/model.py) evaluate the dynamic model for many periods at once. `Y` is (B, 3n), `X` (B, n_exo); the result has the
  period on the leading axis.
* No new code is generated and the compiled-code cache is unchanged: the same code objects that give the scalar functions are
  executed in a third namespace (`expr.VNAMESPACE`) in which `y[i]` is a vector over the periods. The arrays are `VArr`
  (an ndarray subclass) whose `**` is the C library's `pow`, and `exp`, `log`, `sqrt`, `tanh`, `erf` ... are mapped element by
  element over `math` functions. `+ - * /` are IEEE operations on both sides. numpy's own vectorised `exp`, `log`, `pow`, `tanh`,
  `erf` differ from libm in the last bit for 0.1 to 30 percent of arguments (measured), which is why they are not used.
* Anything the scalar (Python float) evaluation would raise on (division by zero, log of a negative number, overflow, a
  negative base with a fractional exponent) raises in the batch evaluation too (numpy errstate is set to raise) and the periods
  are then evaluated one at a time with the scalar path, with exactly the old results (including numpy fallback for nan/inf).
  Models with external functions are evaluated period by period. A model whose batches keep failing stops trying.
* Used in:
  * `extended_path_stoch.py`: both tree problems (`Tree.problem`, `Tree1.problem`). The requests of the integrated periods
    are collected and evaluated at once (`_head_requests`, `_batch_head`); the perfect-foresight tail of every world is
    fully vectorised (`_tail`, `_batch_sparse`), including the sparse-entry extraction. `PYDYN_EP_BATCH=0` restores the
    period-by-period code.
  * `perfect_foresight._Stacked._values` fallback loop and `_controlled_substitute` (conditional paths).
  * The stacked PF Newton already evaluated all periods with numpy arrays (`_vector_functions`, numpy transcendentals). That
    path was left alone (default and Octave mode unchanged); it is not bit-equal to the scalar path and is what both modes did
    before.
* Per-call overhead in the backward-model period solves (shock_decomp_backward): `steady._la()` cached per mode, `_norm2`
  (numpy's own `sqrt(v.dot(v))` without dispatch), `_finite`, `_sub` without `np.ix_`, an unused `np.ix_` removed,
  one `np.errstate` per period solve instead of one per evaluation. Arithmetic unchanged.

## Identity

Compared with the base commit, all numeric arrays of `oo_`, `M_`, `options_` and the workspace (562 to 593 arrays), bit for
bit (`uint64` view): ep/zeroshocks/rstrue and shock_decomposition/shock_decomp_backward, default path and Octave mode
(PYDYN_OCTAVE_EXACT / octave_exact=True with replicate_dynare_bugs): identical, max difference 0. tests/test_vector_eval.py
checks batch against scalar for the model functions (default and Octave), the elementwise functions, and the tree problems
(ep_sep2, ep_sep3: full and sparse tree, hybrid) with batching on and off. An instrumented run of ep/burnside (3038 problem
calls, algo 0 and 1, orders 0 to 2) compared residual and sparse Jacobian of every call: 0 differences.

## Timings (warm, default path, single thread, two warm calls each, seconds; machine shared with other work)

| case | before | after |
|---|---|---|
| ep/zeroshocks/rstrue | 60.3, 58.4 | 28.2, 28.8 |
| ep/hybrid/rs | 136.1, 138.1 | 66.9, 65.3 |
| deterministic_simulations/linear_approximation/sw | 4.06, 4.73 | 4.23, 4.39 |
| deterministic_simulations/pfwee_homotopy_linearization | 3.87, 3.49 | 4.17, 3.67 |
| shock_decomposition/shock_decomp_backward | 18.2, 17.2 | 13.2, 13.5 |

## Findings

* sw (linear approximation) and pfwee_homotopy_linearization are not model-evaluation bound. sw: the Jacobian is
  constant (`solve_stacked_linear_problem`), the time is in sparse conversions and the block trust region. pfwee: about 70
  percent of the call is `scipy.io.savemat` writing the results (160,000 small elements). No change is expected there;
  differences in the table are noise.
* rstrue after: SuperLU factorisation is now the largest item (about a quarter), then the elementwise libm maps. A C loop over
  libm (`pow`/`exp`/`log`, falling back to the Python map when any value is non-finite) in `_ckernels` would save perhaps another
  10 to 15 percent; not done.
* shock_decomp_backward: 70,000 small trust-region solves; `scipy.linalg.solve` on tiny matrices is about 20 percent of what
  is left.

## Validation

* Full suite (PYDYN_CKERNEL=1, PYDYN_REQUIRE_KORDER=1, the 7.2 preprocessor): 4617 passed, 8 skipped.
* Acceptance rerun (Octave mode, --jobs 1, --only for deterministic_simulations, ep, solve_algo_12_14, lmmcp, block_bytecode,
  stochastic-backward-models, shock_decomposition, model-inversion, occbin; "ep" also matched the preprocessor_checks folder):
  163 files, 160 match, 2 excluded, 1 refused; baseline for the same files: 161 match, 2 excluded. The one change,
  preprocessor_checks/ramst_model_edit, is refused because it loads deterministic_simulations/ramst/Output/ramst_results.mat,
  written by a predecessor file that a subset run does not create (the same refusal occurs on the unchanged committed tree
  when run alone); it is a subset-run artefact, not a result difference.
