# Failed cubature points: what they are, what the package does, what you can change

This page is for someone who uses the higher-order, cubature option of the occasionally-binding-constraint (OBC) solver (`HigherOrderNews`, `obc_method='news'` with `cubature=True`)
and sees a warning or an error about "failed points". You do not need to know how the solver works inside.

## What cubature does, in one paragraph
With a constraint such as a lower bound on the interest rate, today's behaviour depends on the chance that the bound binds later. The first-order and second-order solutions treat the future as if the
shocks of the coming periods were at their average (zero). **Cubature** corrects this: each period the solver draws a few thousand possible *paths* for the coming periods (random combinations of future
shocks, spread the way the model says they are spread), works out for each path what the bound would do to the economy, and **averages** the answers. Only paths on which the bound would bind
("relevant" paths) need any work; on all others the bound has no effect and contributes zero. The average is what agents are assumed to expect, so it changes today's allocation even in periods in which the bound is
far away. The default is the full average over 4,095 paths (`qmc_level=11`).

## What a "failed point" is
A *point* is one such path. It **fails** when the solver cannot find a consistent answer for it: a way for the constraint to bind and relax over the coming periods that satisfies all the equations of the model.
There are three different reasons, and they mean different things.

| kind | name in the output | what it means | economic reading |
|---|---|---|---|
| (a) | `a`, *proven no solution* | A proof shows that no solution exists at all for this path, whatever regimes you try within the horizon. For the regime formulation only a linear-programme proof counts. For the fast (LCP) method an integer search that finishes without finding a solution also counts, because for that class the search is complete. | The model has states, which agents give weight to through the shocks they expect, from which **no equilibrium exists**. This is a property of the model or its calibration (typically an expectations trap: no way to meet the constraint and the equations together). |
| (b) | `b`, *horizon too short* | The bound would still be binding when the news horizon (`horizon`, default 40 periods) ends, so the problem has not been solved for long enough. | A numerical limit: a longer horizon may fix it (this is not guaranteed). |
| (c) | `c`, *undecided* | The solver did not find a solution and could not prove there is none: the integer search was not run (the default for the regime formulation, `cubature_milp_time_limit=0`: it settled almost no point in the measurements, and it dominated the run time), or ran out of its time limit, or found a pattern of binding periods that fails the model's own binding test. | Typically a knife-edge path in the far tail, where the answer depends on rounding-sized differences. Not evidence of anything about the model. |

Only (a) is *established*. (b) and (c) mean "the solver gave up", not "there is no solution".

**When (b) will not go away: the bound binds in the long run.** The horizon helps only when the spell is long but ends. If the bound binds at the model's *reference point itself*, no horizon contains it. At order 1 that point is the deterministic steady state: a parameter vector for which the notional rate at the steady state is below the bound (for NKM, `inomnot` at the steady state below `inomlb`) fails with (b) at every horizon tried (40, 80, 160, 320), at order 1 as well as order 2, and plain OccBin fails too. At order 2 the expected path ends at the *risky mean*, which differs from the steady state by the second-order constant (about -3 basis points on the NKM notional rate), so a bound that has slack of less than that at the steady state does not bind at order 1 but binds in the long run at order 2, and fails with (b) at any horizon. When the unperturbed expected path still binds at its end and the steady state or risky mean binds as well, the error message now says so and gives the gap at the end of the path, at the risky mean and at the steady state (`err.long_run` holds the numbers: one entry per constraint, each value `(binds, gap)`, negative when binding). This is a property of the model and parameters, not of the solver: check the steady state and the parameters against the bound (the reference regime must hold in the steady state), or the risky steady state if the bound is close; do not raise the horizon. A (b) point with a comfortable positive gap at the steady state and risky mean is the other kind (large shocks, perturbed paths; raising the horizon moves such points to `not_converged` rather than curing them). See the section "Horizon-too-short at order 2 on NKM (December 2026)" of docs/OBC_SOAK.md.

### Why can a point be "undecided"? (Why isn't it decided?)
For each relevant path the solver tries, from cheap to expensive:

1. **Guess and verify** (fast, like OccBin's own iteration): guess which periods bind, solve, check. This settles nearly every point. If it fails (it cycles between guesses or runs out of iterations), that says nothing either way.
2. **A relaxed problem** (a linear programme): keep the model's equations and the bound, but drop the requirement that the bound's wedge is non-zero only in binding periods. If even this looser problem has no solution, the real one cannot have one either: kind (a). If it fails only because of the periods beyond the horizon: kind (b). If it does have a solution, the question stays open, because the relaxation is a necessary condition, not a sufficient one.
3. **An exhaustive search over patterns of binding periods** (an integer programme), with a time limit. With a 40-period horizon there are far too many patterns to try one by one, so this can be slow. For the fast (LCP) method the search is complete, so finishing without a solution is a proof. For the regime formulation it works with linearised conditions while OccBin's test is in levels, so on approximately complementary models it can return a pattern that fails OccBin's test, and its "no solution" is not a proof. In tests it settled almost no point and dominated the run time, so inside cubature it is skipped for the regime formulation (`cubature_milp_time_limit=0`); set a positive limit to run it.

A point is **undecided** when none of these settles it. Deciding whether a solution exists is a combinatorial problem, and the only cheap proof is the relaxation failing. In practice the undecided points look like knife-edge paths in the tail, where the fast answer misses OccBin's test by a rounding-sized margin and no other pattern passes: a 5-second search settled none of them on NKM. The best reading is "probably no solution of the kind OccBin would accept, but not proven", which is why they are dropped within limits and not treated as proof of a problem with the model.

### Why (c) appears for some models and not for others
For a constraint that the package classifies as *exactly complementary* (for example a plain lower bound on a rate that replaces the rule), the fast method (the "LCP", Holden's formulation) is used. It always returns an answer
when one exists, and (c) hardly arises. For an *approximate* constraint (the two versions of the equation differ by a term that the bound condition does not contain, as in the NKM model of the Dynare test suite), or one that switches
several equations (multi-equation, e.g. the Smets-Wouters model with a lower bound), `obc_formulation='auto'` uses the **regime formulation**. It insists on OccBin's own test: the bound is binding exactly when OccBin's binding condition
says so, evaluated on the path in levels. That is the same solution OccBin would report, but there are a few knife-edge paths on which no regime sequence passes the test, and the solver reports these as (c). The fast method would have returned a
number for them, one that OccBin would not accept. (The differences between the two formulations on approximate-class models are discussed in docs/OBC_ESTIMATION.md.)

## What happens by default
Two limits apply to the points of kind (b) and (c), a **whole-run** limit that is tight and a **per-period** limit that is looser:

| situation | default | why |
|---|---|---|
| a point of kind (a) in a period | **error** (`CubatureFailure`), at once | A proven absence of equilibrium is information about the model. Averaging over the remaining paths would hide it and give a number that looks like an answer. |
| points of kind (b) or (c) in one period | **dropped**, if there are at most 2% of that period's relevant points, and in any case up to 3 points; **error** above that (`scope="period"`) | They are not proven to have no solution; they are numerical tail points. One bad period (a spike in the tail) should not stop a long simulation, but a period in which a large part of the points fail is not a usable average. |
| points of kind (b) or (c) in the whole simulation | the share of all relevant points of the run that were dropped must stay **at most 0.5%** (and in any case up to 3 points); **error** above that (`scope="run"`) | The total is what biases averages and moments of a simulation. The error is raised after the period in which the share first exceeds the limit, but only once the run has 20,000 relevant points (a few periods for most models, 45 to 60 for NKM), so that the first periods, with few points, cannot trip it; and in any case at the end of every simulation. |
| the dropped points | the average is taken over the remaining points (the sum of the answers divided by all points minus the dropped ones) | |
| after the simulation | **one warning** with the totals | So that you notice. |
| an error in the middle of a run | the periods completed so far are **not lost**: `error.partial` holds the results (the same dictionary `simulate` returns) of the periods before the failing period (for an error of the whole-run limit: up to and including the period in which it was exceeded) | A long run that fails in period 900 still gives its first 899 periods. |

Either tolerance set to 0 makes the rule strict again (any failed point is an error at once); the per-period limit follows the whole-run limit by default (2%, or four times the whole-run limit if that is larger), so relaxing the whole-run limit relaxes both.

The floor of 3 points exists because a period can have only a few hundred relevant points (NKM has a median of about 180): 2% of 40 is 0.8, so one failure in such a period (2.5%) would otherwise stop a run although the failures are rare overall.
Measured on the NKM model, 5,000 periods at the estimated shock size (level 11): 0.041% of 3.2 million relevant points fail, in 1,032 periods, never more than 3 in a period when the period has more than 40 relevant points; no period exceeds the per-period limit and the whole-run share never exceeds 0.061% from the first 3,000 relevant points on.

Measured over long runs (level 11, 4,095 points, order 2; shocks at the estimated or calibrated size and at twice that; (b)+(c) points as a share of relevant points; "periods above" = periods that would have exceeded a per-period limit of 0.5% / 1% / 2% / 3% with the floor of 3 points):

| model (formulation) | periods; shocks | whole-run share (a / b / c) | per-period share: median / 95th / 99th pct / max | periods above 0.5% / 1% / 2% / 3% | running whole-run share |
|---|---|---|---|---|---|
| NKM (regime) | 5,000; 1x | 0 / 0 / 0.041% | 0 / 0.52% / 1.2% / 5.6% | 1 / 0 / 0 / 0 | 0.03% to 0.05% after 50 periods, never above 0.061% once 3,000 relevant points are in |
| NKM | 5,000; 2x | 0 / 0 / 0.025% | 0 / 0.25% / 1.4% / 6.3% | 1 / 0 / 0 / 0 | never above 0.073% once 1,000 relevant points are in |
| constructed two-constraint approximate model `zlb2m` (regime) | 3,000; 1x | 0 / 0 / 0.004% | 0 / 0 / 0.13% / 0.31% | 0 / 0 / 0 / 0 | 0.004% to 0.011% after 20,000 relevant points |
| the same | 3,000; 2x | 0 / 0 / 0.006% | 0 / 0 / 0.18% / 0.43% | 0 / 0 / 0 / 0 | 0.000% to 0.007% after 20,000 relevant points |
| exact two-constraint `obc_zlb2` (fast method) | 4,000; 1x | 0 / 0.21% / 0 | 0.20% / 0.34% / 0.49% / 1.2% | 37 / 1 / 0 / 0 | 0.17% to 0.22% |
| the same | 4,000; 2x | 0 / 0.33% / 0 | 0.20% / 0.78% / 1.7% / 6.8% | 418 / 113 / 34 / 8 | 0.19% to 0.38%; within 0.1 points of its final value after 30 periods |
| `bf` (regime, multi-equation) | 1,500; 1x | 0 / 0 / 0.50% | 0.44% / 0.76% / 1.1% / 63% | 560 / 20 / 7 / 2 | 0.32% to 1.4% after 20,000 relevant points (one period in which 63% of the points fail raises the running share to 1.4%) |
| the same | 1,000; 2x | 0 / 0 / 0.57% | 0.37% / 0.72% / 1.2% / 78% | 269 / 13 / 7 / 6 | 0.27% to 0.60% after 20,000 relevant points |

Reading: ordinary approximate-class models (NKM and the constructed models) use 1% to 10% of the 0.5% whole-run limit and never trip the per-period limit. A per-period limit of 0.5% would have stopped `obc_zlb2` (37 of 4,000 periods) although
its total is 0.2%; with 2% it does not. `bf` is the one model of these that does not run through at the defaults: it fails in one period in which most points fail (that is a failing period, not a spike), and its total of
0.5% to 0.6% sits at the limit.

## Reading the warning and the results
Example (NKM, default settings, 300 periods, level 11):

    cubature: 71 of 142985 relevant perturbed points (0.050%) were dropped in 57 of 300 periods (by class: a=0 proven no solution,
    b=0 horizon too short, c=71 undecided). Whole run: (b)+(c) share 0.050% against the limit 0.5%; largest share in one period 2.44% against
    the limit 2% of the period's relevant points (never fewer than 3 points). Classes (b) and (c) are tail points that the solver could not
    settle: they are NOT proven to have no solution. The remaining points are reweighted by 1/(points - dropped), which biases the average
    slightly towards benign states. To reduce them: a longer `horizon` for (b); a positive `cubature_milp_time_limit` for (c).
    `cubature_undecided_tolerance=0` makes any failed point an error. See docs/OBC_CUBATURE_FAILURES.md.

"largest share in one period 2.44%" is one point out of 41 relevant points in a period with few relevant points: allowed by the floor of 3. Read the whole-run share: below about 0.1% is the normal level for approximate-class models (NKM 0.04%, a two-constraint approximate model 0.004%);
the exact two-constraint test model `zlb2` has 0.2% to 0.3% (all kind (b), a few points in every period); the `bf` test model sits at 0.5% to 0.6% (see the table below) and, at the default limits, will stop a long run: relax the tolerances consciously or inspect the model.

`simulate` returns, per period: `relevant` (number of relevant points), `dropped` (total dropped), and `dropped_a`, `dropped_b`, `dropped_c` (by kind), and the running totals `run_relevant` (relevant points so far), `run_dropped_bc` ((b)+(c) points dropped so far) and `run_share` (their ratio, the quantity the whole-run limit tests); the solver object keeps totals in
`stats["relevant_points"]`, `stats["dropped_points"]`, `stats["dropped_periods"]`, `stats["class_a"]`, `stats["class_b"]`, `stats["class_c"]`.

## The consequences of dropping points
Dropped points are tail points: paths with large shocks in which the bound would have bound hard. Removing them and renormalising gives slightly *too little* weight to bad states, so the average is biased a little towards benign
states (the wedge you get is slightly too small). How large is the effect? Measured (regime formulation, simulation of 100 / 60 periods, level 11, all in the units of the model's variables, maximum over periods and variables):

| model (shock size) | dropped points | effect of the cubature itself | noise from the choice of points (sign patterns of the quasi-random points; standard deviation / range) | difference if dropped points counted as zero instead of renormalising (as share of the cubature effect / of the noise standard deviation) | difference to the fast LCP method | difference with the former 0.1 s integer-search limit |
|---|---|---|---|---|---|---|
| NKM (estimated) | 26 of 70,412 (0.037%) | 0.098 | 0.0022 / 0.0073 | 1.9e-5 (0.019% / 0.9%) | 2.1e-4 | 1.8e-15 (no point is settled) |
| NKM (twice the shocks) | 45 of 164,605 (0.027%) | 0.313 | 0.0020 / 0.0068 | 2.0e-4 (0.064% / 9.8%) | 1.5e-4 | 3.6e-15 |
| constructed two-constraint approximate model (`zlb2m`, mismatch 0.1%; estimated) | 7 of 94,938 (0.007%) | 0.0036 | 2.6e-5 / 8.0e-5 | 6.3e-7 (0.017% / 2.4%) | 1.5e-6 | 0 |
| the same, twice the shocks | 7 of 142,129 (0.005%) | 0.0063 | 2.6e-5 / 8.1e-5 | 1.7e-6 (0.027% / 6.5%) | 1.3e-6 | 0 |
| constructed approximate model (`nkocc`, mismatch 0.5%; earlier measurement, 5 s limit) | 47 of 87,161 (0.05%) | 0.030 | 0.00043 / 0.0013 | 2.2e-5 | 2.6e-4 | 0 |

At the shares measured (at most 0.04%) the effect of dropping is 0.02% to 0.06% of the cubature effect and 1% to 10% of the integration noise. The effect is proportional to the share dropped (assumed; the linear scaling was not tested by
forcing more failures). At the whole-run limit of 0.5% it would then be about 0.3% to 3% of the cubature effect and about 0.1 to 7 times the noise standard deviation in these four cases. That is why 0.5% is the tight end of what a default
should allow: above it the bias is no longer small against the integration noise.

**Raising instead.** With `cubature_undecided_tolerance=0` the simulation stops at the first period with a failed point (on NKM at level 11, period 4). Nothing is biased, but long simulations of approximate-class models are not possible
(on NKM 20 of 100 periods have at least one failing point). Use it to find out where the failures are, not for production runs.

## Changing the settings
| setting | default | effect | when you would change it |
|---|---|---|---|
| `cubature_undecided_tolerance` | 0.005 | **Whole run**: share of all relevant points of the simulation of kind (b) or (c) that may be dropped (never fewer than `cubature_undecided_min_points`=3 points). Tested after every period once the run has `cubature_undecided_run_start` relevant points, and at the end of every simulation. 0 = any failed point is an error. | 0 for a strict check or to find the failing periods; 0.01 for a model that sits at 0.5% to 1% (the `bf` test model: 0.50% to 0.57% over 1,000 to 1,500 periods) once you have looked at where the points fail. |
| `cubature_undecided_period_tolerance` | 0.02 (None: the larger of 0.02 and four times the whole-run tolerance) | **Per period**: share of one period's relevant points of kind (b) or (c) that may be dropped (floor `cubature_undecided_min_points`=3). 0 = any failed point is an error. | When a single period (not the total) stops the run: a few periods of a long run have 2% to 5% failing (`zlb2` at twice the estimated shocks: 34 of 4,000 periods above 2%). A period in which most points fail (`bf`: 63% in one period of 1,500; 78% at twice the shocks) should not be waved through. |
| `cubature_undecided_run_start` | 20000 | Relevant points the run must have accumulated before the running share is tested; shorter runs are tested once, at the end. | Rarely; raise it if you want the test to wait for more evidence. |
| `cubature_undecided_min_points` | 3 | Floor on the number of dropped points, per period and for the whole run. | Rarely. |
| `cubature_failure_tolerance` | 0.0 | Share of relevant points of **any** kind that may be dropped, including kind (a). With a positive value a period is acceptable if the (a) points are at most this share *and* all failed points are at most the larger of this share and the per-period undecided allowance; the whole-run limit is likewise at least this share. | Only to drop proven-no-solution points *knowingly*, for example to see how widespread they are. Risky: the answer you get is an average over the part of the state space in which an equilibrium exists. |
| `horizon` (and `check_ahead`) | 40 | Longer horizon removes kind (b) points; costs time. | When the warning shows b > 0 (the `borrcon` test model shows only kind (b): 1654 of 30,689 relevant points at horizon 40, level 9, whatever the time limit). |
| `cubature_milp_time_limit` | 0 (regime formulation: the integer search is skipped; a point that the active-set search and the linear-programme checks leave open is kind (c) at once); 0.1 s per point for the fast (LCP) method | Time the integer search may spend on one point; 0 = skip. A longer limit can only move points from (c) to *solved*, (a) or (b); it never makes a point worse. | Measured at level 11 on NKM, several constructed approximate models, `bf`, the exact models `nk`, `zlb2` and `borrcon`: the classification at 0 is the same as at 0.1 s everywhere except `bf`, where one point of 40,928 relevant (139 failing) is solved at 0.1 s (changing the path by 1.2e-5), and `borrcon` (fast method) where 2 of 4,458 move from (b) to (c). Skipping makes NKM 1.9 times faster (38 to 20 ms per period), `bf` 15 times (1,419 to 94 ms) and the two-constraint approximate model with mismatch 1% three times (138 to 44 ms). A short positive limit (0.02 s) is not a substitute: on `borrcon` it turned one point into class (a), which raises. Set 0.1 (or more) if you want the integer search to be tried. |
| `qmc_level` | 11 | Number of points, 2^(level+1) - 1. Fewer points: faster, noisier. | Level 9 for exploration. |

**Where to set them.** Three routes with the same names (JDyn and the pydyn simulate keywords and mod lines have the prefix `obc_`; the classes do not). The class `HigherOrderNews(model, order=2, cubature=True, cubature_undecided_tolerance=...)` uses the names of the table. `Occbin.simulate(shocks, obc_method='news', obc_order=2, obc_cubature=True, obc_cubature_undecided_tolerance=...)` and the native mod-file lines `options_.occbin.obc_method = 'news'; options_.occbin.obc_order = 2; options_.occbin.obc_cubature = true; options_.occbin.obc_cubature_undecided_tolerance = 0.01;` (followed by `occbin_solver`) use the prefixed names and simulate through `HigherOrderNews` (or `HigherOrderRegime`); `piecewise` is the path with the bound, `linear` the pruned path without it, and `res.news` holds the per-period counts (`relevant`, `dropped`, `dropped_a/b/c`) and the run totals. The mapping: `order`, `cubature`, `periods_of_uncertainty`, `qmc_level`, `regions` (`'all'` or k), `cubature_milp_time_limit`, `cubature_failure_tolerance`, `cubature_undecided_tolerance`, `cubature_undecided_period_tolerance`, `cubature_undecided_min_points`, `cubature_undecided_run_start`, `m_diagnostic` (`'s'`, `'full'`, `false`), `horizon`, `check_ahead` (`obc_horizon`, `obc_check_ahead`; default 40 unless `check_ahead_periods` is given). An empty value (`[]`) means "default" for the time limit and the per-period tolerance. Refused with an error: order 3, any of these with `obc_method = 'occbin'`, `obc_selection` other than `occbin`, `obc_formulation = 'hybrid'`, `cubature_failure_tolerance > 0` without cubature, OccBin's regime options (`init_regime`, `curb_retrench`, ...), invalid values. Estimation (`OccbinEstimation`) reads `obc_method`, `obc_horizon`, `obc_selection`, `obc_formulation` and `obc_horizon_max` from the native lines and refuses `obc_order = 2` and `obc_cubature = true` (the inversion filter is the order-1 solver); the other lines are simulation options and are ignored there.

## Worked example 1: NKM (Dynare's `occest_nkm.mod`), approximate class
Run the default: you get the warning above and the run completes. Run with `cubature_undecided_tolerance=0`:

    CubatureFailure: cubature: 1 of 406 relevant perturbed points (4095 in total) have no usable solution: a=0 b=0 c=1; strict (an undecided tolerance is 0).
    (c) undecided: the active-set search and the linear-programme checks left the point open and the integer search is off (`cubature_milp_time_limit=0`, the default of the regime formulation), or no regime sequence passes OccBin's test; ...

Interpretation: one path out of 406 relevant ones in that period (period 4) could not be settled. They are not proven to have no solution; with a longer time limit the answer for them does not change (5 s: still undecided), so they
are knife-edge paths that OccBin's own iteration does not settle either. Dropping them changes the simulated path by about 2e-5, far below the integration noise.

## Worked example 2: Smets-Wouters model with a lower bound (the repository's `sw` test model), multi-equation
Run `HigherOrderNews(model, order=2, cubature=True, qmc_level=9)` and simulate: the first period raises

    CubatureFailure: cubature: at least 1 of 623 relevant perturbed points (1023 in total) have no usable solution: a=1 b=0 c=0 ... (a) PROVEN no solution: the model has states that agents give weight to ... from which no equilibrium exists. ...

Interpretation: this is kind (a). In an earlier test with the failure tolerance set to 0.9 (to count rather than stop), about 58% of the relevant points failed. Many of the paths that agents would
consider (large combinations of future shocks) lead to a state in which the bound cannot be reconciled with the model's equations (the linear programme proves that the equations plus the bound have no solution there). This is not a numerical problem: a longer horizon or time limit would not remove it. Averaging over only those paths that have a solution would give a number that no longer represents
agents' expectations. The package therefore stops. What to do: check the calibration (is the shock variance realistic? is the model's behaviour at the bound sensible?), use smaller shocks, or use the first or second order
solution without cubature, which does not look at these tail states.

## How this differs from DynareOBC

In short: a proven failure stops the run, as in DynareOBC. The other two kinds are handled differently, because DynareOBC's defaults rarely meet them.

| | DynareOBC | Here |
|---|---|---|
| Proven no solution | Error | Error (same) |
| Horizon too short | Warning inside cubature; the run continues | Dropped within the limits, counted, warned; error above the limits |
| Undecided | Rare with its defaults: it solves only at one average path per period (one region) and its integer search has no time limit. If it happens: error | Dropped within the limits, counted, warned; error above the limits |
| Escape hatch | `IgnoreBoundFailures`: the whole period's answer is replaced by the previous period's | Raise the limits. Only the failed points are dropped; the rest of the period's answer is kept |

We meet undecided points because cubature here averages over every relevant path by default, including tail paths, where DynareOBC's default of one region solves only at their average (and so prices almost no risk of the bound). The limits (December 2026) are a tight limit over the whole run (0.5% of relevant points) and a looser one per period (2%, never fewer than 3 points), so that a single tail spike does not stop a long simulation while the total that drives bias stays small. The integer search is off by default in the regime formulation. The reasoning, and every other difference from DynareOBC, is in docs/OBC_DYNAREOBC_DIFFERENCES.md.

## The existence diagnostic works one way
The package can show that no solution exists (kind (a)). It cannot show that one *does* exist: a point of kind (c) or a path the solver happens to solve is not evidence that the model has an equilibrium at the neighbouring states.
The same holds for the up-front matrix diagnostic (`m_diagnostic`): it can warn that some paths may have no solution, but passing it does not guarantee that none fail.

## Related
How and why this package differs from the original DynareOBC: docs/OBC_DYNAREOBC_DIFFERENCES.md. The rule is implemented in `HigherOrderNews` (fast method) and `HigherOrderRegime` (regime formulation) identically; technical description in docs/OBC_REGIME_HO.md and docs/OBC_HO_PERF.md; the choice between the two formulations in docs/OBC_ESTIMATION.md.
