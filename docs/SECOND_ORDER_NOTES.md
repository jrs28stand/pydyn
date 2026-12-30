# Second-order solver: Dynare's default algorithm in pydyn

Dynare 7.2 (`stochastic_solvers.m`) solves order 2 in two ways:

| | Dynare | pydyn |
|---|---|---|
| `options_.k_order_solver` true (the option, or order >= 3) | `k_order_pert.m`, C++ k-order library | `pydyn.korder.k_order` (same library, `korder/`; the default mode solves the same equations in `pydyn/third_order.py`) |
| default at order 2 | `dyn_first_order_solver.m` (QZ, or cycle/logarithmic reduction), then `dyn_second_order_solver.m` (mex: `gensylv`, `A_times_B_kronecker_C`, `sparse_hessian_times_B_kronecker_C`); stores `oo_.dr.fuu` | `pydyn.second_order.second_order` (new) |

pydyn used the library for every order >= 2. It now offers both, chosen by `pydyn.dynare(..., order2_solver='dynare' | 'korder')`
(`pydyn/second_order.py`). Rules of selection, as Dynare's:

- `.mod` file sets `k_order_solver` (or order >= 3): the library, whatever `order2_solver` says;
- `dr=cycle_reduction` / `dr=logarithmic_reduction` at order 2: always the Dynare path (the library cannot start from a reduction-based
  first-order solution); no longer refused. With `k_order_solver` they are an error, as in Dynare;
- otherwise `order2_solver` (default of `pydyn.dynare()`: `'dynare'`, see "Recommendation"; the Python-API default is
  `pydyn.second_order.DEFAULT_ORDER2_SOLVER = 'korder'`). `model.order2_solver` carries the setting for the Python API
  (`order2_rules`, `pydyn.moments.solve`, forecasts, optimal policy, the order-2 nonlinear estimation); OccBin/OBC call the library directly and
  are untouched.

**Matrix products for larger models (30 December 2026).** In the default mode `second_order` (so `stoch_simul(order=2)`, method of moments and identification) solves the same equations from the
same first-order solution by the matrix products of `pydyn/third_order.py` when the model has 12 states or more (`FROM_STATES`). Octave mode, smaller models and models with `varexo_det` keep
Dynare's steps. So does `pydyn.dynare(..., order2_solver='dynare')` when it is given; `second_order(model, route='dynare' | 'products')` chooses for one call, and the
result's `route` says which it was. `fuu` is stored either way. Relative differences 1e-14 and less on 22 models. Milliseconds, Dynare's steps against products: 7 states 0.8 / 0.9,
12 states 1.6 / 0.75, 16 states 7.1 / 1.6, 56 states 264 / 32, 191 states 13,100 / 1,430.

## What was ported, what is Dynare's own code

`dyn_second_order_solver.m` is ported line by line (`pydyn/second_order.py: dyn_second_order_solver`); the order-2 part of `stochastic_solvers.m`
around it is `second_order` (error checks of the m-file: purely forward/backward models, loglinear, `info` 10/11/12/8 for Inf/NaN derivatives;
first-order part from `pydyn.perturbation.first_order`, including the reductions). The varexo_det part of `stochastic_solvers.m`
(`ghud`, `ghxud`, `ghuud`, `ghudud`) was already ported in `pydyn/varexo_det.py`; it now also fills `oo_.dr` (`exo_det_length` and the
cell arrays, laid out as Dynare stores them, `ghuud` a row) when the model has `varexo_det` variables with deterministic shocks, at order 1 and 2
without `k_order_solver`.

| m-file element | pydyn |
|---|---|
| `gensylv(2,A,B,C,rhs)` | `pydyn_gensylv` in `korder/korder_capi.cc`: `GeneralSylvester` of libkorder, called as `mex/sources/gensylv/gensylv.cc` does (copy D into X, solve in place). Same library code as the k-order path |
| `sparse_hessian_times_B_kronecker_C` | Dynare's own `mex/sources/kronecker/sparse_hessian_times_B_kronecker_C.cc`, compiled into the library by `build.sh` (five more stubs in `korder/stub/mex.h`; its `mexFunction` is never called). Not a copy: the summation order is Dynare's by construction (for each output element the columns of the Hessian in increasing order, the thread count does not enter) |
| `A_times_B_kronecker_C` | the mex is Fortran (needs Dynare's `matlab_mex` module): re-written in C++ with the same loop structure and the same `DGEMM` calls (`alpha = B(i,j)`, `beta = 1`, the same slices of A and of D, the same leading dimensions) on the same system BLAS, so the BLAS sees the same calls and the bits are the same (checked against the mex on random inputs) |
| `g2(:,kk2(kk1,kk1))`, `g2(:,kk2(ilead,ilead))` | built as a CSC matrix (`_hessian_csc`): column `a + K*b` holds `H(:,kk1(a),kk1(b))`; zeros dropped as Octave's `sparse()` does |
| `*` on full matrices | `pydyn_oct_mtimes`: liboctave's `xgemm` dispatch (DDOT, DGEMV, DGEMM) |
| `sparse * full` | `pydyn_oct_sparse_mtimes`: liboctave's `SPARSE_FULL_MUL` loop |
| `A\B` | `pydyn_oct_solve`: Octave's matrix-type probe, then `dtrtrs` (triangular), `dpotrf('L')`/`dpotrs` (symmetric positive definite) or `dgetrf`/`dgecon`/`dgetrs`; "matrix singular to machine precision" falls back to least squares (`dgelsd`) with Octave's warning |

The last three are needed for the bits only: numpy would link its own OpenBLAS where Octave uses the system's reference BLAS/LAPACK
(`libblas.so.3`, `liblapack.so.3`, which `build.sh` links too).

`replicate_dynare_bugs`: no outright bug of Dynare 7.2 was found in `dyn_second_order_solver.m` or the order-2 part of `stochastic_solvers.m`
(the two Dynare paths agree to the first-order noise, and `burnside_1`'s analytical solution is reproduced), so nothing is reproduced under it.
(In the varexo_det part Dynare assigns `dr.ghuud{1}` after pre-allocating `dr.ghudud`; pydyn's `varexo_det.py` already follows it.)

## Fidelity: bits

Tests (`tests/test_second_order.py`, references from Dynare 7.2 under Octave 8.4 made by `tools/second_order_refs.py`):

- the three kernels and Octave's `*`, `\` (all matrix types) equal Dynare's/Octave's results bit for bit (`kernels.mat`);
- the model derivatives (`g1`, `g2`) pydyn evaluates are bit for bit Dynare's (compiled kernels, `PYDYN_CKERNEL=1`) on all five models;
- given Dynare's own `g1`, `g2`, `ghx`, `ghu`, `dyn_second_order_solver` returns `ghxx`, `ghxu`, `ghuu`, `ghs2`, `fuu` **bit for bit**
  (burnside, collard, ds1, fs2000, AFVRR: 67 variables; and, in `bench/order2_bench.py`, two multi-country RBC models with 101 and 251 variables);
- end to end (`pydyn.dynare`), with QZ, cycle reduction and logarithmic reduction at order 2, the rules agree with Dynare's to 1e-7 of the
  largest element. What separates them from Dynare's bits is the first-order solution: pydyn's `first_order` is a reduced-QZ port that runs on
  numpy/scipy (OpenBLAS), Dynare's runs `mjdgges` (LAPACK `dgges`) and Octave's `qr` on the system LAPACK. Getting the first-order bits
  would need the same wrapping of `mjdgges`, `qr`, `linsolve` in the C library (not done: the task starts from the existing first-order solver).

## Measurements

`bench/order2_bench.py` (one core, best of 5, the solver call including the first-order solution; the library's result cache cleared).
Distances: `max|x - ref| / eps(max|ref|)` over `ghxx, ghxu, ghuu, ghs2` ("ulps of the largest element"), and the share of the elements
that are bit-identical, at Dynare's steady state and parameters (so that pydyn's steady-state solver does not enter). "ref qz" is
Dynare's default path; "ref ko" Dynare's `k_order_solver`.

| model | n | states | t k-order | t Dynare path | ratio | first order vs ref qz | k-order vs ref qz | Dynare path vs ref qz | Dynare path, Dynare's first-order rules, vs ref qz | ref ko vs ref qz | k-order vs ref ko |
|---|---|---|---|---|---|---|---|---|---|---|---|
| burnside | 2 | 1 | 2.2 ms | 1.3 ms | 0.60 | 0 ulp, 75% | 4 ulp, 25% | 7 ulp, 62% | 0 ulp, 100% | 4 ulp, 25% | 0 ulp, 100% |
| ds1 | 9 | 2 | 3.3 ms | 1.7 ms | 0.53 | 4 ulp, 7% | 3 ulp, 51% | 6 ulp, 46% | 0 ulp, 100% | 3 ulp, 51% | 0 ulp, 99% |
| collard | 6 | 3 | 3.3 ms | 1.8 ms | 0.55 | 76 ulp, 10% | 622 ulp, 2% | 719 ulp, 3% | 0 ulp, 100% | 645 ulp, 1% | 35 ulp, 6% |
| fs2000 | 15 | 4 | 3.7 ms | 1.5 ms | 0.41 | 22 ulp, 17% | 928 ulp, 12% | 407 ulp, 34% | 0 ulp, 100% | 929 ulp, 12% | 3 ulp, 73% |
| AFVRR | 67 | 9 | 58 ms | 11 ms | 0.19 | 8932 ulp, 28% | 33252 ulp, 34% | 59927 ulp, 47% | 0 ulp, 100% | 33252 ulp, 34% | 32 ulp, 78% |
| multi-country RBC | 101 | 40 | 0.45 s | 0.38 s | 0.85 | 6560 ulp, 4% | 429449 ulp, 26% | 324527 ulp, 26% | 0 ulp, 100% | 429477 ulp, 26% | 193 ulp, 41% |
| multi-country RBC | 251 | 100 | 16.3 s | 17.4 s | 1.07 | 6514 ulp, 4% | 242778 ulp, 25% | 435580 ulp, 25% | 0 ulp, 100% | 242851 ulp, 25% | 335 ulp, 40% |

(The multi-country RBC models are generated, not part of the repository: `rbc20.mod`/`rbc50.mod` with 20 and 50 countries, `var c k a y i` per country
plus a rate, adjustment costs, one common shock; references in `/home/claude/so2_refs/big`.)

Reading:

- Speed. The Dynare path is 1.7-5x faster up to 67 variables (the library pays a fixed set-up per call: tensor index tables, thread pool),
  1.2x faster at 101 variables and 7% slower at 251 (there the time is the Sylvester solver and the Kronecker products, which the two
  paths share in part).
- Closeness to Dynare's default path. Neither algorithm is systematically closer: both stay within the noise of the first-order solution (they
  differ from each other and from Dynare's `k_order_solver` by the same amount that Dynare's two paths differ from each other: "ref ko vs ref qz").
  The library is bit-reproducible only up to its alignment-dependent BLAS calls (`pydyn/korder.py` caches results for that reason; "k-order vs ref ko"
  varies by tens of ulps from run to run), the Dynare path is deterministic. The structural difference: given the same first-order rules the
  Dynare path *is* Dynare's second-order step (last column: 0 ulp, 100%), the library is a different algorithm.
- Acceptance sweep (Dynare's test suite, 379 files with `order = 2` by default or explicitly, run by `tools/accept_pydyn.py`): identical
  verdicts and identical rows with `'korder'` (the unchanged behaviour) and with `'dynare'`, except `stochastic_simulations/example2long`
  (refused -> match: the file compares two stoch_simul runs with `error('error in ghxx')`, which the deterministic path passes), plus four
  `forecast/*varexo_det*` files (partial -> match: `oo_.dr.ghud...` now filled). No file is worse.

## Recommendation

`pydyn.dynare()` should default to `order2_solver='dynare'`: it is Dynare's default algorithm (so `oo_.dr.fuu` and the reductions at order 2 exist
and the m-file's own restrictions apply), deterministic, faster on every model up to ~100 variables and no worse on the acceptance suite. The
cost: models that Dynare's default path refuses (purely forward or purely backward at order 2) now stop with Dynare's message (the C++ k-order solver stops on them as well), and the largest models (250+ variables) are ~7% slower. This is implemented as
`pydyn.second_order.DYNARE_DEFAULT_ORDER2_SOLVER = 'dynare'` (one constant to flip); the Python API (`moments.solve`, forecasts, ...) on a model
not set up by `pydyn.dynare()` keeps the library (`DEFAULT_ORDER2_SOLVER = 'korder'`). The acceptance runner uses `pydyn.dynare()`'s default
(environment variable `PYDYN_ACCEPT_ORDER2_SOLVER` overrides). **The user should confirm this default.**

## Open points

- First-order bits: wrap `mjdgges`, Octave's `qr`/`linsolve`/`rcond` calls of `dyn_first_order_solver.m` on the system LAPACK to make the whole
  default path bit-identical to Dynare (the second-order step already is).
- `forecast` with varexo_det: Dynare's `oo_.dr` after `forecast` holds `exo_det_length`, `ghud`, ... of the forecast horizon; pydyn's forecast does not
  write them (three files of `forecast/` stay `partial`).
- With `order2_solver='dynare'` the folded tensors `g_0`..`g_2` and the pruning tensors of the library are absent (Dynare's solver has none);
  OccBin/OBC and pruned-state-space callers that need them call the library directly and are unaffected.
- `PYDYN_FIRST_ORDER=full` (original full-pencil solver) is not offered for reductions; unchanged.
