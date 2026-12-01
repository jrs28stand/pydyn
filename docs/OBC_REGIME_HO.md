# Order 2 and cubature for the regime formulation (pydyn, branch `obc-regime-ho`)

Goal: `HigherOrderNews` (pydyn/obc_ho.py) runs on `NewsOBC` (the LCP) and refuses constraints that are not one complementary pair. The regime formulation
(`RegimeOBC`, pydyn/obc.py) handles approx-class and multi-equation / tied-wedge models (NKM, bf, `obc_sw_zlb`), so this adds order 2 and cubature for it.
This is new design: there is no external reference for the non-LCP classes; the validation is internal consistency (docs below, tests/test_obc_regime_ho.py).

## 1. Design (written before the code; deviations are listed at the end of the section)

**What `HigherOrderNews` does.** State per period: `y1` (first-order pruned), `y2` (second-order pruned incl. risk term), `o` (bound offset, first-order effect
of the applied wedges). Per period: base step (y1, y2 from the pruned decision rules and the shock), `o_pre = P o`; the *expected path* `E_t[y_{t+k}]`, k = 0..N,
of the model without the constraint, with future shocks at their distribution: affine in `z = (y1+y2, distinct entries of x1 x1', o_pre)`, so the gap path is
`q = q0 + Gz z` (+ `aC.prev_total + aJ.u` in period 0), precomputed per parameter set in adjoint form; solve `q + M y >= 0 ⟂ y >= 0` (same first-order `M`);
`o = o_pre + V0 y`. Cubature: `q + R xi_j`, `R R'` = covariance of the first-order gap-path effect of the shocks of the next `pou` periods (cosine taper,
eigenvalue pruning); points with `q + R xi` violating the bound ("relevant") are solved, the rest contribute 0; average of the wedges over all points.

**What `RegimeOBC` does.** One wedge per switched equation (`cols`, `nb` blocks, `T` periods each). Given the regime guess `z` (N x n_c): wedges from the linear system
`R[S,S] w_S = -a[S]` (`a` = alternative residuals on the no-wedge path, `R` = their first-order response to wedges); the path of the variables read by the
bind/relax conditions is `Ycv + Wcv w`; OccBin's test (`bind` false where `z=0`, `relax` false where `z=1`, evaluated in LEVELS on that path) accepts or flips the
violating periods (guess-and-verify from the reference regime); on cycling: the tied-wedge LCP (`_find_tie`, `g = q + M y + G z`, with an LP infeasibility proof) and then a
big-M MILP; horizon_too_short when the iteration wants a regime change beyond `T`. Everything the search needs from the state is the pair `(a, Ycv)` (the state enters
only through them) and `V0` (next-state response to wedges).

**Construction at order 2 (confirmed).** Higher order changes only the unconstrained expected path; the response to wedges stays first order (`R`, `Wcv`, `V0`, `FE`, `G` unchanged,
as in DynareOBC where M is first order). Hence per period, with `E` = order-2 expected path of the model without the constraint (from `y1, y2, o_pre`):
1. `a_b(t) = a0_b + aC_b E(t-1) + aB_b E(t) + aA_b E(t+1) (+ aC_b prev_total + aJ_b u at t = 0)`, t = 0..T-1, per switched equation b (linear functional of the expected path,
   the same functional as at order 1; the alternative equation is used linearised, as the LCP uses the linear gap);
2. `Ycv(t) = E(t)[cv]`, t = 0..N-1 (E contains the offset path `P^k o_pre`);
3. both are AFFINE in `z`: `[a; Ycv] = c0 + Gz z` precomputed per parameter set by the adjoint recursion of `_build_gap_maps` generalised to an arbitrary list of
   functionals (one block per switched equation over the horizon, one per condition variable). The slow reference (direct `expected_path`, then the functionals) is kept for the test.
4. The regime search is `RegimeOBC`'s own `_iterate / tie / _milp / spells` on `(a, Ycv)`: unchanged code, so selection rules and infeasibility proofs carry over.
   **What enters OccBin's test at order 2:** the LEVELS `ys + E_t[y_{t+k}]^{order 2, no constraint} + (first-order response to the wedges)` of the condition variables, k = 0..N-1; the conditions
   are evaluated on this mean path (not as expectations of the conditions: the test is the certainty-equivalent one on the expected path, consistent with how the LCP gap uses it).
   Not included: second-order terms of the *alternative* equations and second-order effects of the wedges (they would also be absent in DynareOBC's treatment of the bound).
5. `o = o_pre + V0 w`, with `V0` having one column block per switched equation (so one wedge per switched equation is carried forward, as the LCP carries `y`).
6. Output: levels `ys + y1 + y2 + o`, wedges `w` (nb*T), regime indicators `z`.

**Cubature.** Perturbed paths `p_j = (a, Ycv) + Rall xi_j`. *Relevant point* := the reference regime everywhere (`z = 0`, `w = 0`) fails OccBin's bind test somewhere
on the perturbed path (this is exactly "the unconstrained path would violate the bound", i.e. `not all(p >= 0)` of the LCP when bind/gap are mirror images, and the right
notion when acceptance is by the bind condition and not by the sign of a gap). Non-relevant points contribute zero wedges. Which quantities are perturbed: ALL quantities that enter
the acceptance (`a`, `Ycv`), but along the SAME directions as the LCP version: the root is built from the covariance of the gap-like path of each constraint (the
primary alternative-equation residual, sign-normalised, over N periods; for an LCP-class model identically `NewsOBC`'s gap), pruned as in `conditional_root`; the other quantities
move with the retained principal components through their covariance with the gap path (`R_other = Cov(other, gap) U_k S_k^-1`). Reasons: (i) for exact-class models this reproduces
the LCP cubature points exactly (the equality check); (ii) a joint root over `a`, `Ycv` would change the pruning for every model. Failure handling and the tolerance mode as in
`HigherOrderNews`: a point fails when `RegimeOBC`'s search raises; status mapping: `no_solution` with a proof (LP infeasible, or MILP infeasible on the first `T` rows) = class (a);
`horizon_too_short` (iteration needs a change beyond `T`, or a solution exists only on the first T rows) = class (b); MILP time limit / no convergence = class (c).
Region options (`regions=1` / k) average over region mean points as now.

**Open questions (left open, not decided silently).**
1. Cubature root: gap-path directions (above) vs a joint root over all acceptance quantities. 2. The expected-path (certainty-equivalent) test on levels vs a test on the
expectation of the conditions. 3. Second-order terms of the alternative equations (nonlinear alt equation, e.g. `R = Rlb` is linear, but `lb = 0` type are too; a nonlinear alt equation would
need the second-order response). 4. Selection other than `occbin` for several constraints is refused as at order 1.

(Departures from the outline are recorded under "Results" below.)

## 2. Construction as implemented (pydyn/obc_regime_ho.py, `HigherOrderRegime`)

Entry point: `HigherOrderNews(model, ..., obc_formulation='auto'|'lcp'|'regime')` returns a `HigherOrderRegime` when the regime formulation applies (`auto`: any approx-class or
non-complementarity constraint; `regime`: always; `lcp`: ValueError unless every constraint is a complementary pair; `hybrid` is not offered at higher order). Exact-class models: `auto` is the
unchanged LCP class (same class and code path; two builds of the same model differ by ~1e-20 in `ghxx` (`k_order` nondeterminism that predates this work), so equality is tested to 1e-15: `test_exact_class_auto_is_bit_identical_to_lcp`; the stored baselines `tests/data/obc_ho_*baseline.npz` and the DynareOBC references pass).
`HigherOrderRegime` reuses `RegimeOBC` unchanged for everything that follows the state-dependent inputs. To make that possible `RegimeOBC._step` was split (`_search`,
`lcp_from`, `_solve_lcp_core`; order-1 behaviour bit-identical: the 267 existing OBC/OccBin tests pass).

*Per period*: the pruned base step (as `HigherOrderNews`); `inputs_from_state` -> `(a, Ycv, A)` by one matrix-vector product with the precomputed `Gall`
(rows: alternative residual of each switched equation over N periods, the condition variables over N periods, the gap-like functional of each constraint); `RegimeOBC._search` (guess-and-verify,
tied-wedge LCP with its LP proof, MILP, `spells` for `obc_selection`); `o = o_pre + V0 w`. The affine maps are the adjoint recursion of `HigherOrderNews._build_gap_maps` generalised to any list of
functionals (`_affine_maps`); the slow reference (`inputs_direct`) goes through `expected_path`.

*Cubature* (`news_wedges`): root `R` of the gap-like path covariance, built from the same rows in the same order as `HigherOrderNews.conditional_root` (for an LCP-class model `R` is
bit-identical to the LCP's: `np.abs(a.R - b.R).max() == 0.0` on nk); the other acceptance quantities move along the retained directions via `Ro = Cov(other, gap) pinv(R')`, recomputed when
`R` is replaced (so DynareOBC's own root can be used); relevance = reference regime fails OccBin's bind test on the perturbed path (vectorised over points: one evaluation of the compiled condition on
P*N rows); `_guess_verify_many` runs OccBin's iteration on all relevant points at once (points sharing a regime guess share one linear solve with many right-hand sides; the first iteration is the
relevance test itself); points it cannot settle (cycling, regime change beyond T, singular block) go through the complete search one at a time; failure classes: horizon_too_short -> (b),
not_converged (MILP time limit, or the MILP's regime sequence fails the levels test) -> (c), no_solution (LP-infeasibility proof or MILP infeasible) -> (a); `cubature_failure_tolerance`,
`CubatureFailure`, `regions='all'|1|k` (the LCP's region split on the gap-like paths, one full search per region mean point).

Departures from the outline: (1) the cubature perturbation directions are the gap-like path's (open question 1 of section 1 resolved this way, because it is what makes the exact-class equality
possible); (2) `m_diagnostic` has no counterpart (M's S-matrix theory applies to the LCP only), `m_diag` is None; (3) the point-wise tied-LCP shortcut of `RegimeOBC` is used only through `_search`.

## 3. Checks (all in tests/test_obc_regime_ho.py, 50 tests; numbers from `soak/hoapprox/ho_study.py`, results in `soak/hoapprox/results/`)

| check | models | result |
|---|---|---|
| (a) order 1 = `RegimeOBC.simulate` | nkm, zlb, zlb2, nk, bf, sw (150 periods) | max abs diff 3.9e-14, 2.7e-15, 2.9e-15, 2.2e-16, 7.5e-16, 9.5e-13 (sw: values of size 1e2-1e3) |
| (b) order 2 regime = order 2 LCP | zlb, zlb2 (2 constraints), nk, borrcon, nkm (approx, no knife edge here) | max diff 0, 0, 1.1e-16, 2.8e-16, 1.8e-15; wedges equal; and the DynareOBC reference `ref_o2.mat` (nk, 83 binding periods of 300): 3.3e-16 |
| (c) never binding | nkm, zlb2, bf, sw | `with_bound` = `without_bound` exactly = the pruned simulation (1e-11) |
| (d) affine maps = direct recursion | nkm, zlb2, bf, sw, orders 1 and 2 | 1e-12 relative |
| (e) approx class, order 2, regime vs LCP (300 periods, shock scale 1 and 1.6 sd) | nkm; zlbm d=0, 1e-3, 1e-2, 5e-2; zlb2m; nkocc (3 sizes) | nkm 0 periods differ (>1e-8); nkocc 0; zlbm d=0/1e-3: 0, d=1e-2: 2 periods (max 4e-6), d=5e-2: 1 period (1.5e-4); zlb2m d=1e-3, 1e-2: 14-40 periods at 2e-7 / 2e-5 (the mismatch term the LCP ignores); regime fails with no_solution / not_converged where OccBin itself would (zlbm 5e-2 at 1.6 sd: period 43; zlb2m 1e-2 at 1.6 sd: period 290; zlb2m 5e-2 at 1.0 sd: period 10). Order-2 minus order-1 regime path: 0.045 (nkm, 1 sd) to 0.34 (borrcon). Second-order terms set to zero reproduce order 1 to 1e-11 (test) |
| (f) levels test | nkm, zlb2, bf, sw, borrcon, every period | accepted `z` passes OccBin's compiled bind/relax functions on the independently recomputed level path (order-2 expected path + `Yw w`) |
| linear models | bf, sw | order 2 = order 1 exactly (their solutions have no second-order terms), so these two do not test the order-2 maps; the maps are tested on nkm, zlb2 (nonlinear) |

Cubature (step 3):
| check | result |
|---|---|
| exact class equals the LCP cubature: nk, zlb all points (level 7), one region (level 9), 4 regions; zlb2 1 and 4 regions | `R` equal to 1e-13, same relevant counts, `with_bound` to 1e-12 (observed 2e-15) |
| nk against DynareOBC (`ref_o2cub.mat`, its root and points, one region) | 3.3e-16; `R R'` vs DynareOBC's 4.8e-19; 4 regions: 294 of 300 periods < 1e-12 (as for the LCP; max 6e-3 in the 6 tie periods) |
| nk, level 11, all 4,095 points, 100 periods | max diff vs LCP 1.9e-10 in 2 periods: one of the 4,095 points has wedges differing by 6.3e-7 (size 1.2): the LCP's 1e-8 complementarity tolerance against OccBin's strict test at a knife edge |
| zlb2 failures and tolerance mode | same period (1), same class (b), same dropped points as the LCP; paths equal to 1e-12 |
| variance -> 0 | cubature = no cubature to 1e-9 (nkm, bf, zlb) |
| NKM, cubature effect (level 9, 100 periods, max over periods of |cub - no cub|) | regime 0.0783, LCP 0.0783; regime vs LCP with cubature: 2.4e-5 |
| other approx models, level 9 | nkocc_5e-3: effect 0.068 / 0.068, regime-LCP 5e-5; zlbm_1e-2: 9.7e-4 / 9.8e-4, 6e-6; zlb2m_1e-3: 3.6e-3 / 3.6e-3, 3.5e-6 |

Failures of perturbed points (level 9, tolerance 0.9 to count them; defaults raise at the first):
| model | relevant points | failed | classes | default (tolerance 0) |
|---|---|---|---|---|
| nkm | 18,445 | 8 (0.04%) | all (c): the MILP's regime sequence fails OccBin's levels test, or the 1 s limit | raises at period 4 of 60 (level 11) |
| nkocc_5e-3, zlbm_1e-2, zlb2m_1e-3 | 47,810 / 6,115 / 23,619 | 16 / 3 / 3 (0.03-0.05%, 0.01%) | (c) | raises within a few periods |
| nk (exact) | 66,749 | 0 | | runs |
| zlb2 (exact; the LCP drops the same) | 84,086 | 276 (0.33%) | (b) | raises at period 1 (LCP too) |
| bf | 37,857 | 145 (0.4%) | (c) | raises at period 1 |
| sw (obc_sw_zlb) | 39,109 | 22,525 (58%) | (a) 20,094, (b) 2,159, (c) 272 | raises at period 1 with class (a): no equilibrium at reachable perturbed states |
An LCP-class model never fails at these points on NKM (the LCP's path need not pass OccBin's test); for a regime-formulation user the failures on approx-class models are points where OccBin's own iteration does not settle (as in
the estimation study): 0.01-0.05% of relevant points, enough to make the default (raise) unusable for NKM-type models at level 11 -- see the open questions. The MILP rescued none of them on nkm and about 1% on bf (batch failures 237,
dropped 235).

## 4. Cost (seconds per period, one core, `soak/hoapprox/results/COST*.jsonl`; 40 periods, `cubature_failure_tolerance=0.9`)
| model | o1 regime / LCP | o2 regime / LCP | cub 9 regime / LCP | cub 11 regime / LCP | cub 11 regime, MILP limit 0.02 s |
|---|---|---|---|---|---|
| nkm (n_c=1, approx) | 4e-5 / 2e-5 | 5e-5 / 3e-5 | 6.1e-3 / 1.1e-3 | 65e-3 / 2.8e-3 | 16.6e-3 |
| zlb2m_1e-3 (2 constraints) | 5e-5 / 2e-5 | 6e-5 / 3e-5 | 59e-3 / 3.6e-3 | 131e-3 / 12.5e-3 | 33e-3 |
| nk (exact) | 5e-5 / 2e-5 | 5e-5 / 3e-5 | 12e-3 / 5.0e-3 | 36e-3 / 15e-3 | |
| bf (multi_equation) | | 1e-4 (O2 table) / refused | 1.6 (MILP 1 s) / refused | | 0.095 (cub 9), 0.37 (cub 11) |
| sw | 5e-5 / refused | 5e-5 / refused | 1.1 (58% points fail) | 4.6 | |
Without cubature the regime formulation costs 1.5-2.5x the LCP per period (order 1 and 2 alike; both are 20-70 microseconds). With cubature the cost of the failing points dominates: every point the
batched iteration cannot settle goes through the complete search, and the integer programme runs up to `cubature_milp_time_limit` on it (1 s at the time of this table; default now 0.1 s, see section 8). On nkm 7 of 18,445 points cost 4/5 of the time at level 11.
Optimisations taken (all bit-identical in results): the first iteration of the batched guess-and-verify is the relevance test (reused), the condition evaluation reuses one steady-state-filled buffer
(`np.tile` was a third of the time), regime guesses are grouped so that each distinct sequence is one solve with many right-hand sides. Before/after on nkm level 11: 22.7 ms -> 14.1 ms per period
(MILP limit 0.01 s). Not taken: batching the LP/MILP of failing points; evaluating the conditions through their affine form (they may be nonlinear in levels, the levels test is the point).
Structural for the Julia port: (i) the affine maps `Gall` (one adjoint recursion for all functionals), (ii) relevance = bind test at z=0, vectorised over points, and reused as iteration 0, (iii) grouping of points by guess,
(iv) a small MILP limit for cubature points, (v) the shared condition buffer.

## 5. Open questions
1. RESOLVED (25 Nov): the strict default made regime cubature on NKM unusable at level 11. Now: class (a) proven no solution raises; (b) and (c) are tolerated up to `cubature_undecided_tolerance` (see section 8 and docs/OBC_CUBATURE_FAILURES.md).
2. The cubature perturbation of `Ycv` and `a` is confined to the retained gap-path directions (pruned gap covariance). A joint root over all acceptance quantities would add directions the gap path does not span.
3. The levels test is on the expected path (certainty equivalent); the alternative equations are used linearised. A nonlinear alternative equation would need its second-order response.
4. bf and sw are linear in levels (log-linear) as written, so order 2 changes nothing for them; the order-2 maps are validated on the nonlinear models only.
5. `obc_selection != 'occbin'` is available through `RegimeOBC.spells` for one constraint (as at order 1) but untested at order 2.

## 6. Not established
No external reference for the non-LCP classes (nkm, bf, sw regime results at order 2 and with cubature are validated only by internal consistency: order 1, exact-class equality, levels test, maps vs recursion, limits).
Whether the 0.01-0.05% failing points on approx models have an OccBin solution at all (the MILP time limit hides it for some). sw at order 2 only tested without binding stress beyond 0.25 sd (it has states with no solution at larger shocks, and cubature raises).

## 7. Checklist for the Julia port
Port `HigherOrderRegime` after the order-1 regime solver: generalised `_affine_maps` (functional list in, `Gall`/`c0` out); the split of the regime step into `search(Ycv, a, tie_fn, base_fn)`; `lcp_from(a, base)` and `solve_lcp_core`; root on the gap-like rows in the LCP's row order (permutation `news_order`) plus `Ro = Cov(other, gap) pinv(R')`;
relevance = bind test at z=0; batched guess-and-verify grouped by regime sequence; failure classes via the statuses; the equality tests against the LCP cubature and DynareOBC's `ref_o2*.mat`; tolerance semantics: see section 9.

## 8. Failure rule, time limit and evidence (25 Nov; user page: docs/OBC_CUBATURE_FAILURES.md)
*Superseded on 1 Dec by sections 9 and 10: the 0.5%-per-period rule below became a whole-run limit of 0.5% plus a per-period limit of 2%, and the 0.1 s integer-search limit became 0 (skip) in the regime formulation. The evidence below remains the record of the first rule.*
Failure classes per perturbed point: (a) PROVEN no solution, (b) horizon too short, (c) undecided (MILP time limit, or no regime sequence that passes the levels test). In the regime formulation class (a) requires an LP-infeasibility proof
(`OBCError.proof=True`, set in `_solve_lcp_core` where the LP relaxation is infeasible). A MILP-infeasible result is NOT a proof (big-M and linearised conditions; on approx-class models the LCP was feasible), so it counts as (c).
Rule, per period with `nrel` relevant points, `n_a`, `n_b`, `n_c` failed points: a_lim = `cubature_failure_tolerance`*nrel; u = max(`cubature_undecided_tolerance`*nrel, `cubature_undecided_min_points`) if the tolerance is > 0 else 0;
total_lim = max(a_lim, u). The period is acceptable iff n_a <= a_lim AND n_a+n_b+n_c <= total_lim. Otherwise `CubatureFailure` (with `lower_bound` true if the search stopped early). Defaults 0.0, 0.005, 3.
`cubature_undecided_tolerance=0` gives the former strict rule (tested equal, allclose 1e-14). Dropped points are removed and the average is sum over solved points / (P - F).
Time limit: classification (a/b/c counts) is identical from 0.05 s on nkm, zlb2m, borrcon (`MILPLIM2.jsonl`; at 0.02 s bf has 76 vs 74 class-c); bf batch failures 76 / 75 / 75 / 75 / 75 at 0.02 / 0.05 / 0.1 / 0.5 / 1.0 s, one point solved by the full search at >= 0.05 s.
Default lowered 1.0 -> 0.1 s (2x margin over 0.05 s). Cost per period at level 9, 1.0 s -> 0.1 s: nkm 5.85 -> 5.94 ms, zlb2m 60.2 -> 13.0 ms, bf 1736 -> 281 ms, borrcon 179 -> 188 ms.
0.5% rule (per-period distribution, `SHARE*.jsonl`): fine for nkm and the constructed approx model at levels 9, 11, 13 apart from small-count periods, which is why the floor of 3 points exists (nkm at level 11: 2 of 279 failing is 0.7%);
too tight for bf-type tied-wedge models (per-period maximum 0.96%, 4 to 6 of 15 periods rejected at 0.5%): 1 to 2% would be needed there. Not changed.
Bias (`BIAS.jsonl`, level 11): nkm 26 of 70,412 points dropped (20 of 100 periods): effect of dropping vs zero-fill 1.9e-5; default vs 5 s limit 1.8e-15; default vs LCP 2.1e-4; cubature effect 0.098; sign-pattern std 2.2e-3 (range 7.3e-3).
nkocc (mismatch 0.5%): 47 of 87,161 dropped: 2.2e-5; 0; 2.6e-4; 0.030; 4.3e-4. Strict raises at period 4 (nkm) and 2 (nkocc).

## 9. Port to Julia: exact semantics (updated 1 Dec: split rule; see section 10 for the evidence)
1. Per perturbed point classify failures: a = LP-infeasibility proof only (regime formulation; for the LCP formulation also a finished integer search without solution); b = horizon_too_short; c = everything else (integer search not run, MILP time limit, MILP infeasible in the regime formulation, no sequence passing the levels test).
2. Relevant points: those whose reference path violates the bound (bind test at z=0). Non-relevant points contribute zero and are never counted.
3. Options (JDyn names with the `obc_` prefix): `failure_tolerance` 0.0 (class a, and any class if > 0); `undecided_tolerance` 0.005 (WHOLE RUN); `undecided_period_tolerance` default nothing = max(0.02, 4 x undecided_tolerance), capped below 1, and 0 when `undecided_tolerance` = 0; `undecided_min_points` 3; `undecided_run_start` 20000 (relevant points); `milp_time_limit` (cubature) 0 s for the regime formulation = integer search skipped, 0.1 s for the LCP formulation.
4. Per period with `nrel` relevant points, `n_a`, `n_b`, `n_c`: a_lim = failure_tolerance*nrel; u = max(period_tolerance*nrel, min_points) if period_tolerance > 0 (and undecided_tolerance > 0) else 0; total_lim = max(a_lim, u). Acceptable iff n_a <= a_lim and n_a+n_b+n_c <= total_lim. Otherwise `CubatureFailure` with `scope = "period"`. Stop searching as soon as the outcome is decided (counts are then lower bounds, flag `lower_bound`).
5. Acceptable periods: drop the failed points, average = sum of wedges over solved points / (P - F).
6. Whole run, after each period t (1-based) of S, with cum_rel = relevant points of periods 1..t and n_bc = dropped (b)+(c) points of periods 1..t: run_lim = max(failure_tolerance*cum_rel, max(undecided_tolerance*cum_rel, min_points)) if undecided_tolerance > 0, else failure_tolerance*cum_rel. Test only if cum_rel >= undecided_run_start OR t = S. If n_bc > run_lim raise `CubatureFailure` with `scope = "run"`, `period = t`, cumulative counts. (A class-(a) point never enters n_bc.) A run can therefore fail on the whole-run rule (i) after the first period at which the running share is above the limit once cum_rel >= 20000, and (ii) at the end, for a run that never reached 20000 relevant points; never in the first periods.
7. Work is not lost: before raising (either scope) attach `partial` = the results dict of the completed periods (for scope "period": periods 1..t-1; for scope "run": 1..t, the period that breached is complete) to the exception.
8. Record per period (relevant, dropped_a, dropped_b, dropped_c, dropped) and the running totals (run_relevant = cumsum relevant, run_dropped_bc = cumsum (b)+(c), run_share = ratio); issue ONE warning per simulation: totals by class, whole-run share against its limit, largest per-period share against its limit and the floor, advice per class, pointer to the user page.
9. Either undecided tolerance = 0 gives the strict rule (any failed point is an error in its period); both 0 reproduces the former strict behaviour exactly.
Tests: tests/test_obc_cubature_rule.py (resolution of the per-period default; run limit raising late with partial results equal to the uninterrupted run's first rows, for both formulations; no early trip; floor; per-period and strictness; results and warning), test_obc_ho.py (`test_milp_time_limit_zero_skips_the_integer_search`), test_obc_regime_ho.py (`test_failure_rule_arithmetic`, `test_undecided_tolerance_zero_is_the_strict_rule`, `test_interaction_with_failure_tolerance`, `test_default_nkm_cubature_completes_with_warning_and_counts`).

## 10. Split rule and integer-search default: evidence (1 Dec; scripts in soak/cubrule/, results in soak/cubrule/results/)
**Cost of undecided points.** Profile of regime cubature on NKM at level 11 (30 periods): of 23 ms per period, 60% is the vectorised relevance test and the batched guess-and-verify (evaluation of the compiled OccBin conditions on 4,095 x N rows); the integer search is the rest (a failing point
previously used the whole limit of 0.1 s). Options compared on the same points (`MILP_*.jsonl`, `SKIP.jsonl`; level 11): (a) skip the integer search inside cubature for points the active-set search and the LP checks leave open, i.e. classify them (c) at once (`cubature_milp_time_limit=0`); (b) limit 0.01 to 0.02 s; (c) nothing structural beyond (a) found
(batching the LPs is not done; the relevance test could skip the relax-condition evaluation, which is half of its cost: not done).
| model (formulation; periods) | failing points: a/b/c at limit 0 | at 0.1 s | ms per period: 0 / 0.02 / 0.1 s |
|---|---|---|---|
| NKM (regime; 60) | 0/0/8 | 0/0/8 | 20.5 / 24.2 / 38.1 |
| zlb2m 1e-3 (regime; 60) | 0/0/5 | 0/0/5 | 40.5 / 44.2 / 50.1 |
| zlb2m 1e-2 (regime; 60) | 0/0/49 | 0/0/49 | 44.1 / - / 137.8 |
| zlbm 1e-2, nkocc 5e-3 (regime; 60) | 0/0/10; 0/0/47 | same | 11.1 / - / 15.1; 49.2 / - / 66.2 |
| bf (regime; 12) | 0/0/139 | 0/0/138 (one of 139 solved by the full search; limit 0.02 s: same as 0) | 94 / 481 / 1,419 |
| zlb2 exact (LCP and regime; 30) | 0/204/0 | same | 126 / 123-128 / 126-134 |
| nk exact (LCP; 40) | 0/0/0 | same | 16 / 16 / 21 |
| borrcon (LCP; 20) | 0/4,456/2 | 0/4,458/0 (at 0.02 s: 1/4,456/1: a short limit produced a class-(a) point) | 1,345 / 1,403 / 1,374 |
| sw (regime, level 9; 4 periods) | 1,304/144/28 | 1,305/144/21 | 1,609 / - / 1,961 |
Newly dropped by skipping: at most one point (bf: 1 of 40,928 relevant; its effect on the 12-period path is 1.2e-5, against a cubature effect of 0.040 and an integration noise of order 1e-3 on NKM-type models); none on the others. Recommendation and implementation: **skip the integer search by default in the regime formulation** (`cubature_milp_time_limit` default `None` = 0 for the regime formulation, 0.1 s for the LCP
formulation; 0 skips, > 0 is the old behaviour). The LCP formulation keeps 0.1 s because its integer search is complete (a finished search without a solution proves class (a)), it is reached rarely (zlb2, nk: no change in time), and skipping would turn those proofs into (c). Before/after, ms per period at level 11: NKM 38 -> 20.5, zlb2m 1e-3 50 -> 40.5, zlb2m 1e-2 138 -> 44, bf 1,419 -> 94 (15x). A short positive limit is not a substitute (borrcon: a spurious class (a)). Exact-class results and the DynareOBC reference tests are unchanged (the LCP default is unchanged; test suite below).

**Long runs** (`LONG_*.jsonl`, `LONG_SUMMARY.jsonl`, `analyze_long.py`; level 11, regime except zlb2 = LCP, chunks of 100 to 500 periods continued from the last level; shocks at the estimated/calibrated size and twice that):
| model; periods; shock | whole-run (a/b/c) | per-period median / p95 / p99 / max | periods above 0.5/1/2/3% (floor 3) | running share |
|---|---|---|---|---|
| NKM; 5,000; 1x | 0/0/0.041% | 0 / 0.52% / 1.2% / 5.6% | 1/0/0/0 | at 50/250/1000/5000 periods: 0.029/0.050/0.042/0.041%; max 0.061% after 3,000 relevant points |
| NKM; 5,000; 2x | 0/0/0.025% | 0 / 0.25% / 1.4% / 6.3% | 1/0/0/0 | max 0.073% after 1,000 relevant points |
| zlb2m 1e-3; 3,000; 1x | 0/0/0.004% | 0 / 0 / 0.13% / 0.31% | 0 | max 0.011% |
| zlb2m 1e-3; 3,000; 2x | 0/0/0.006% | 0 / 0 / 0.18% / 0.43% | 0 | max 0.007% |
| zlb2 (LCP); 4,000; 1x | 0/0.21%/0 | 0.20% / 0.34% / 0.49% / 1.2% | 37/1/0/0 | 0.17% to 0.22% |
| zlb2 (LCP); 4,000; 2x | 0/0.33%/0 | 0.20% / 0.78% / 1.7% / 6.8% | 418/113/34/8 | 0.19% to 0.38% |
| bf; 1,500; 1x | 0/0/0.504% | 0.44% / 0.76% / 1.1% / 63% | 560/20/7/2 | 0.37% (50 periods), 0.86% (250, after a period with 2,565 of 4,095 points failing), 0.55% (1000); max 1.4% |
| bf; 1,000; 2x | 0/0/0.571% | 0.37% / 0.72% / 1.2% / 78% | 269/13/7/6 | 0.29% (50), 0.50% (500), 0.57% (1000) |
Settling: within +-0.1 percentage point of the final share from the first period for NKM, zlb2m, zlb2 1x (their shares are small), after 30 periods (about 100,000 relevant points) for zlb2 2x, after 609 (1.4 million relevant points) for bf 1x and 887 for bf 2x (a few periods in which many points fail move it by tenths of a point). 20,000 relevant points are accumulated after 61 / 46 periods (NKM 1x / 2x), 6 to 11 (zlb2m, zlb2, bf). Failures are not independent across periods (bf: 2,565 of 4,095 in one period; zlb2 2x: 8 periods above 3%), so a binomial standard error would be too small; hence the start threshold is not derived from one.
Per-period rule, consequences: 0.5% per period would have stopped zlb2 (37 periods) although its total is 0.2%; 2% passes NKM, zlb2m, zlb2 1x entirely and stops bf 1x at its 107th period (the search stops at 82 of 4,095 failing points, already above 2%; in all 2,565 fail, 63%), which is intended: a period in which most points fail is not an average to rely on; 3% would still stop it.

**Bias at the proposed limits** (`BIAS2.jsonl`; level 11, 100 periods): see docs/OBC_CUBATURE_FAILURES.md (table); zero-fill vs renormalising differs by 1.9e-5 (NKM 1x: 0.019% of the cubature effect 0.098, 0.9% of the sign-pattern noise sd 0.0022), 2.0e-4 (NKM 2x: 0.064% of 0.313, 9.8% of 0.0020), 6.3e-7 (zlb2m 1x: 0.017% of 0.0036, 2.4% of 2.6e-5), 1.7e-6 (zlb2m 2x: 0.027% of 0.0063, 6.5%). At the measured shares 0.027% to 0.037% (NKM), 0.005% to 0.007% (zlb2m). Extrapolated linearly to the whole-run limit 0.5% (inferred, not measured): 0.26% / 1.2% / 1.2% / 2.7% of the cubature effect and 0.12 / 1.8 / 1.6 / 6.6 noise standard deviations. This is the reason not to default above 0.5%.

**Final defaults.** Whole run 0.5%, per period 2% (or 4x the whole-run limit), floor 3 points, run start 20,000 relevant points. They are the provisional values; the measurements did not give a reason to move them: NKM, zlb2m and zlb2 (at the estimated shocks) pass with a margin of 2.4 (zlb2) to 125 (zlb2m) on the whole-run limit (0.21% for zlb2) and with no per-period stop; bf, which sits at 0.5% to 0.6%, needs relaxing, which is a conscious choice (`cubature_undecided_tolerance=0.01`, and a per-period limit that does not stop at 63% is not recommended).
Not established: whether bf's 0.5% failing points are solvable by OccBin at all; the bias at 0.5% by direct experiment (only the linear extrapolation above); behaviour of the whole-run test with several simulate calls on one object (each call is a run); chunk boundaries in the long runs lose the lagged news wedges (the run is an approximation of one continuous run).


## State / next step
- 1 Dec: split rule (whole run + per period), integer search off by default in the regime formulation, partial results on failure, running totals: done and tested (tests/test_obc_cubature_rule.py 7 tests; `pytest tests -k "obc or occbin"`). Branch obc-cubrule, pushed to wip/obc-cubrule.
- Next: the coordinator merges wip/obc-cubrule into wip/obc; the user confirms the defaults 0.5% / 2% / 3 / 20,000; port section 9 to JDyn (option names with `obc_` prefix). Optional: skip the relax-condition evaluation in the relevance test (about 30% of NKM's remaining 20 ms); batch the LPs of failing points; decide whether bf should get documented relaxed settings.
