# Five behaviours of Dynare 7.2 under Octave 8.4, checked against pydyn

Work in `/home/claude/agent_chk` (git archive of main d3c6c0df, base 7400c5d; local commits only). Octave mode, Dynare's bugs replicated;
Octave runs with `/tmp/oct.sh` (Dynare 7.2 sources `/home/claude/dl/src72`).

| # | behaviour | verdict | evidence | test |
|---|---|---|---|---|
| 1 | smoother after MCMC (`dynare_estimation_1.m`) | already right | three Octave runs of fs2000 from a mode file (`tests/data/smoother_branch`): MCMC without `smoother`: the classical smoother runs at the posterior mean, `oo_.dr` solved there; MCMC with `smoother`: Bayesian smoother only, `oo_.dr` without `ys`; `mode_compute=0` without a mode file: returns after the smoother at the initial values, no MCMC, no `posterior_mean`. pydyn's field presence, `oo_.steady_state` and `M_.params` are bit-equal; the smoothed `gy_obs` agrees to 2e-16 (not traced further, no noise claim) | `tests/test_smoother_branch.py` |
| 2 | `inv` on non-finite and singular input | **fixed** | 204 Octave cases (`tests/data/octave_inv`: all-NaN, all-Inf, mixed, triangular, hermitian, full, near-singular): `reflapack.inv` returned an all-NaN matrix for any non-finite entry and no warning; Octave's `Matrix::inverse` gives an all-Inf matrix where rcond is 0 (Inf, -Inf and some mixed matrices), `dtrtri`/`dgetri` results with NaN or Inf entries elsewhere (triangular matrices never get the Inf fill), the scalar rules (`inv(0)=Inf`, `inv(Inf)=0`), and the warning `matrix singular to machine precision` (`, rcond = nan` for NaN rcond). pydyn now follows `Matrix::inverse` through the reference LAPACK, results and `lastwarn` equal in all 204. The .mod-file `inv` builtin, which refused non-finite and singular input, uses it in Octave mode. `invhess` of the estimation code (`inv(hh./(hsd*hsd'))./(hsd*hsd')`) goes through the same function, so a non-finite Hessian now gives Octave's matrix, not all-NaN | `tests/test_octave_inv.py` |
| 3 | `disp_moments.m`: `y.^3`, `y.^4`, `y'*y` | already right | the code uses `y.*y.*y` for `.^3` and libm `pow` for `.^4` and `.^1.5` (liboctave `elem_xpow`), `dsyrk` for `y'*y`, and was bit-equal on one series; 11 more series (1 to 12 columns, 37 to 2000 rows, scales 1e-8 to 1e6, a constant column, skewed draws) run in Octave (`shapes_ref.m`): mean, std, variance, skewness, kurtosis, variance matrix, correlation, five autocorrelations all bit-equal | `tests/test_sim_moments_octave.py` (new test) |
| 4 | `options_.varlist` after `estimation` | **fixed** (emptiness) | six Octave variants (`tests/data/varlist`): with a list, repeated names dropped, `consider_all_endogenous`, `consider_only_observed`, with MCMC: n x 1 cell, which pydyn already had. With no list, no `consider_*` option and none of `bayesian_irf`, `moments_varendo`, `smoother`, `filter_step_ahead`, `forecast`, `check_list_of_variables.m` asks for nothing and the list stays a 0 x 1 cell; pydyn put all original endogenous variables there (n x 1) | `tests/test_estimation_varlist.py` |
| 5 | filter decomposition from `max(d,1)` | already right | `missing_DiffuseKalmanSmootherH1_Z.m` and `H3_Z` loop `t = max(d,1):smpl`; pydyn's two loops are `range(max(d, 1) - 1, smpl)` (0-based); the sweep's `observation_trends_and_prefiltering/ML/Trend_no_prefilter_selected_var` (diffuse filter, `filter_decomposition`) compares `FilteredVariablesShockDecomposition` as `match`. The decomposition's `inv(Z*QQ*Z')` now uses Octave's `inv` in Octave mode (it used numpy's) | covered by the sweep file |

No Dynare bug was found: items 2 and 4 are pydyn deviations from Dynare, not Dynare defects, so nothing is registered in `pydyn/dynare_bugs.py`.

## Rerun of affected sweep folders

`tools/accept_pydyn.py --jobs 1` (Octave mode) then `tools/accept_compare.py --scope tools/accept_scope_pydyn.json --verdicts /tmp/chk/acc_v.json`
(own path), compared with `/home/claude/sweep_wb/_verdicts.json` (read only): `optimal_policy/`, `observation_trends_and_prefiltering/`, `kalman/`,
`kalman_filter_smoother/`, `measurement_errors/`, `filter_step_ahead/`, `forecast/`, `estimation/` (the folders that call `reflapack.inv`,
the estimation `varlist` code or the filter decomposition): 176 files, verdicts identical to the baseline for every one (140 match, 32 excluded,
3 partial and 1 wrong as before); none worse.
