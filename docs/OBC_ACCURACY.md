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

## Task 2: order 3
Not started.

## State / next step
Task 1 done. Next: settle Dynare 7.2 against Lan–Meyer-Gohde pruning at order 3, then build `pydyn/obc_ho3.py`.
