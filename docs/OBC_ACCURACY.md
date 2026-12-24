# OBC accuracy options: approximation point and order 3 (design, checks, state)

## Task 1: `obc_linearisation = 'rss' | 'mean'` (`pydyn/obc_rss.py`)
**What DynareOBC does** (verified in its source and numerically): from the order-2/3 solution at the deterministic steady
state `ys` it forms the point `p` (`rss`: `x = (I - ghx_s)^-1 ghs2_s/2`, `p = ys + ghx x + ghs2/2`; `mean`: adds
`(ghuu vec S + ghxx vec V)/2`, the pruned mean), takes `ghx, ghu` (over order 3: plus `ghxx (x (x) I) + ghxss/2`,
`ghxu (x (x) I) + ghuss/2`, `x` the state part of p), sets its order to 1, and computes M from the model Jacobian **at p** (with the state
transition of the rule). The simulation is first order around p and starts at p.

**Here:** `DeflectedOccbin` is an `Occbin` whose `ys`, `P`, `Q` and `regime_matrices` are those at p; the LCP, regime and
cubature code run unchanged on it. The constant of a switched equation in the alternative regime is its expected residual
at p to second order (equal to its value at p when linear; this reproduces DynareOBC's auxiliary variable for the `max`
argument). The bind/relax functions still get `ys` for `steady_state()`. Error `status='approximation_point'` when p
violates the bound, or the first-order solution is not stationary.

**Combination with `obc_order`:** it names the order of the solution p comes from (2 or 3; 1 is refused). The simulation
is first order. Estimation refuses it.

**Checks** (`tests/test_obc_rss.py`; nk model, 300 periods, against real DynareOBC): point, M, path 3e-16 for both modes
and both formulations; one-region cubature with DynareOBC's root and points 4e-16 (own root and points: 9e-7 rss, 6e-6 mean;
cubature effect 6e-5 / 3e-5); nonlinear floor 3e-16; zero shock variance equals order 1 exactly; regime = LCP with full
cubature 6e-10; reference equations' expected residual at p 1e-16; NKM runs (rss, mean), every period passes OccBin's test.

**Found on the way:** at order 2 around the steady state pydyn differs from DynareOBC when a switched equation is
nonlinear (4e-5 with the floor `exp(0.2 a)`): see docs/OBC_DYNAREOBC_DIFFERENCES.md section 3.

## Task 2: `obc_order = 3`, `obc_pruning` (`pydyn/obc_ho3.py`)
**Pruning.** Lan–Meyer-Gohde (DynareOBC) and Dynare 7.2 (Andreasen et al.) are the same recursion at orders 2 and 3:
LMG keeps the risk adjustment as a constant, which is Dynare's second-order component started at `s2/2`. They differ only
in where a simulation starts: `stoch_simul` at zero, DynareOBC at the ergodic mean of each component (third: zero).
`obc_pruning = 'dynare'` (default) or `'lan_meyer_gohde'`; with `obc_order` >= 2, not with `obc_linearisation`.

**Construction.** Base: Dynare's pruned order-3 simulation ignoring the bound (components y1, y2, y3); the bound
offset is first order and added to the highest one. Expected path: first moments `s1, s2, s3`, the covariance of x1,
`E[x2 x1']` and `E[x1 (x) x1 (x) x1]`. For speed each gap functional is propagated backwards once per parameter set, giving
a linear map of `(y1+y2+y3, x1, sym x1x1, vec x2x1, sym x1x1x1, o_pre)`; `expected_path3` is the direct forward
recursion the maps are tested against. Same M, solvers, cubature (first-order conditional covariance).

**Checks** (`tests/test_obc_order3.py`; values from the development runs): DynareOBC (nk; `nks` = nk with interest-rate
smoothing) 2e-16 in both formulations, M 3e-16; cubature one region 4e-16 (on `nks` only with DynareOBC's relevance
tolerance, else 6e-6); fast = direct 2e-18; expected path = exact quadrature 4e-18; = Monte Carlo (400,000 paths,
horizons 1-10; development run only, not in the tests) within 2.5 standard errors; never binding = `simulate(order=3, pruning=True)` 2e-15; y3 switched off
gives order 2 to 1e-16; regime = LCP 2e-16; NKM runs, every period passes OccBin's test.

**Cost** per period (150 periods), order 2 -> 3: nk 0.046 -> 0.077 ms; NKM (7 states, 3 shocks) 0.081 -> 0.134 ms; with
cubature about 4.5 -> 4.5 and 4.9 -> 5.0 ms. Map set-up (excluding the k-order solve): nk 4-8 -> 17-32 ms. It grows as
states^4 per functional and period: synthetic arrays, 3 functionals, 80 periods: 0.02 s at 10 states, 0.07 s at 20,
0.23 s at 30, 0.75 s at 40; per period 0.07, 0.16, 0.46, 1.2 ms.

**Fixed on the way.** With two constraints the LCP formulation's second-order gap constant was permuted twice (wrong
results at `obc_order=2`, LCP, two constraints; one constraint and the regime formulation unaffected). The order-3 slope
correction of the risky point had a wrong factor on `ghxx`, `ghxu` (never released: found before any order-3 use).

**Not established.** `lan_meyer_gohde` with a given initial state (it starts that run at the risky point) was not compared
with DynareOBC. No order-3 estimation. No DynareOBC comparison for two constraints or constraints only the regime
formulation accepts. No order-3 comparison with several cubature regions. The bound expression's own higher-order terms
are not carried (docs/OBC_DYNAREOBC_DIFFERENCES.md section 3).

## Averaged IRFs at order 3 and with `obc_linearisation`
`obc_irf = 'fast' | 'mean' | 'median'` now takes `obc_order = 3` (`pydyn/obc_irf.py`); formulas and checks against
DynareOBC in docs/OBC_IRFS_MOMENTS.md (4e-16). With `obc_linearisation` no code change was needed beyond the merge.

## State / next step
Both tasks and the IRFs done. For JDyn: port `obc_rss.py`, `obc_ho3.py` and the `obc_pruning` start values (JDyn already starts every
component at zero). Its order-2 gap constant was read, not run: it is filled once in row order, so it lacks the bug above.
