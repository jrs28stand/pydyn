# How the OBC methods here differ from the original DynareOBC

This page is for users who know Tom Holden's DynareOBC (MATLAB, Dynare 4.5) and want to know what is the same here, what is different, and why. It applies to both ports: pydyn (Python) and JDyn (Julia). Where option names differ between the ports, JDyn's name is the pydyn name with an `obc_` prefix (for example `cubature_undecided_tolerance` in pydyn is `obc_cubature_undecided_tolerance` in JDyn).

Date: December 2026. DynareOBC defaults quoted below are from its `Core/SetDefaultOptions.m` at the commit recorded in `reference/dynareobc_octave/dynareobc_commit.txt`.

## What is the same

The core algorithm is Holden's. A constraint is enforced by news shocks over a finite horizon; the path of the constrained variable solves a linear complementarity problem (LCP) whose matrix M is the response to those news shocks; properties of M tell you whether solutions exist and are unique. At higher order the unconstrained path is the pruned higher-order expected path and the response to the news shocks stays first order. Cubature integrates over future shocks with the same tapered conditional covariance, the same pruning of its directions and the same quasi-random (Sobol) points, and several regions are formed by the same splitting rule.

Where the two can be compared directly, they agree to rounding. DynareOBC was run under Octave (recipe in `reference/dynareobc_octave/`) on a small New Keynesian model with a lower bound on the interest rate, 300 periods:

| Quantity | Largest difference from DynareOBC |
|---|---|
| M matrix | 9e-16 |
| Simulation, first and second order | 2e-16 |
| Conditional covariance used by cubature | 5e-19 |
| Second order with cubature, one region, same points | 3e-16 |
| Four regions | identical in 294 of 300 periods; up to 0.006 in six (a near-tie in the splitting rule) |

This comparison covers only constraints that DynareOBC itself can express (a `max` or `min` in one equation). The extra constraint classes described below have no DynareOBC counterpart and are checked against OccBin and by internal consistency instead.

## What is different, and why

| Topic | DynareOBC | Here | Why |
|---|---|---|---|
| How the constraint is written | `max(...)` or `min(...)` inside a model equation | Dynare's `occbin_constraints` block with `bind` and `relax` equation tags, unchanged from OccBin | One model file for every method: the same file runs under OccBin, and switching method is one option. |
| How the method is chosen | A separate wrapper around Dynare 4.5 | `obc_method` on the OccBin commands: `occbin` (default), `news` (Holden's method), `minnorm` | Integrates with Dynare 7.2 and keeps OccBin as the default. |
| Which constraints are accepted | Complementarity only (one `max`/`min` per constraint) | Also constraints that are only approximately complementary, and constraints that switch several equations, through a second formulation (`obc_formulation`, below) | OccBin's specification is more general than a `max`/`min`. |
| Formulation for non-exact constraints | — | The **regime formulation**: one wedge per switched equation, and a solution is accepted only if it passes OccBin's own bind/relax test, evaluated in levels. `obc_formulation='auto'` (default) uses the LCP only when every constraint is exactly complementary | On approximately complementary models (for example Dynare's NKM estimation example) the LCP disagrees with OccBin at knife-edge states, by up to 1.5 in log posterior on NKM and more on other models; the regime formulation agrees with OccBin to rounding in every case tested (13 models). |
| Solver | An integer programme (via YALMIP; commercial solvers first in its list) every period, with no time limit | A fast active-set solve first; a linear programme that can prove no solution exists; an integer programme (HiGHS) only as a fallback, with a time limit. Inside cubature under the regime formulation the integer search is skipped: it settled almost no point in tests and dominated run time | Speed (tens of microseconds a period rather than milliseconds) and free solvers only. |
| Several equilibria | `Omega`, a weight in the integer programme's objective, picks one | `obc_selection`: `occbin` (default: the one OccBin's iteration finds), `shortest`, `longest`, `min_wedge` | Results consistent with OccBin unless the user asks otherwise. |
| Horizon | `TimeToEscapeBounds` = 32 | `obc_horizon` = 40, plus check-ahead periods; optional `obc_horizon_max` retries a failed period with a doubled horizon | A slightly longer default; the regime formulation sometimes needs more (160 at one extreme NKM vector). |
| Order | Taken from `stoch_simul` (DynareOBC default 2) | `obc_order` = 1 unless set | Keeps results comparable with OccBin unless higher order is asked for. |
| Cubature by default | Off (`NoCubature`) | Off | Same. |
| Cubature when switched on | One region; 65,535 points (`QuasiMonteCarloLevel` = 15) | **Full average over every relevant point** (one solve per point); 4,095 points (level 11). One region and several regions remain options | With one region agents price almost no risk of the bound: the mean of the paths on which the bound binds is usually a path on which it does not. On the NKM example the full average lowered the mean shadow rate by 0.16 standard deviations and one region by almost nothing. 4,095 points was enough for the result to settle there. |
| Cubature points that cannot be solved | The period fails with an error. `IgnoreBoundFailures` instead discards the whole period's answer and reuses the previous period's, shifted forward. Horizon problems inside cubature only produce a warning | Split by what is known about the point. See the next section | DynareOBC rarely meets unsolved points with its defaults, because one region solves only at an average path. The full average solves at tail paths, where a few cannot be settled. |
| Existence diagnostics | A quick P-matrix check by default; fuller tests on request | S- and P-matrix tests on M; with cubature, an up-front warning if M is not an S-matrix (fast method only; there is no counterpart for the regime formulation) | Same idea. Both are one-way: they can show that some paths have no solution, never that all have one. |
| Estimation | Its own cubature Kalman filter (experimental) | Dynare's OccBin inversion filter with the news or regime solver inside it; gives OccBin's likelihood, roughly 15 times faster on NKM in JDyn | Matches what Dynare users already estimate with. DynareOBC's filter is not ported. |
| `Global` | Experimental | Not ported | Labelled experimental by its author. |
| Not yet available here | Order 3; Carathéodory–Tchakaloff cubature nodes; second-order conditional covariance; linearisation around the risky steady state | — | Planned, not built. |
| Sobol points | Dynare's generator | JDyn: Dynare's generator (identical points). pydyn: SciPy's (different beyond two dimensions; results agree to within integration noise) | — |

## Cubature points that cannot be solved: decision and rationale

With the full average, the solver is asked for an answer on every relevant future path, including paths far in the tail. A few of these fail, for one of three reasons:

- **(a) Proven no solution.** A proof shows that no path of binding and slack periods satisfies the model on this future path. For the regime formulation only a linear-programme proof counts. For the fast (LCP) method an integer search that finishes without finding a solution also counts, because for that class the search is complete.
- **(b) Horizon too short.** The bound would still bind when the horizon ends.
- **(c) Undecided.** The solver neither found a solution nor proved there is none.

**Decision (Jacob, November–December 2026).**

1. **Proven failures (a) raise an error by default.** A proven absence of equilibrium at states agents give weight to is information about the model. Averaging over the remaining paths would hide it and produce a number that looks like an answer. This matches DynareOBC's default, which also stops.
2. **Horizon and undecided failures (b, c) are dropped within limits, with a warning and counts.** They are tail paths the solver could not settle, not evidence about the model. The remaining points are re-weighted (the sum of the solved answers divided by all points minus the dropped ones), which biases the average slightly towards benign states.
3. **The limits are split**, following the principle "tight default, easy to relax" (final values, December 2026, after runs of 1,000–5,000 periods on four models):
   - a tight **whole-run** limit: at most 0.5% of all relevant points in the simulation may be dropped (`cubature_undecided_tolerance`), because the total is what drives bias in averages and moments. It is checked only once 20,000 relevant points have accumulated (about 50–60 periods on NKM), and at the end of every run, so that early periods with few points cannot trip it;
   - a looser **per-period** limit: 2% of a period's relevant points, never fewer than 3 (by default the larger of 2% and four times the whole-run limit), so that one tail spike does not stop a long run.

   If either limit is exceeded, the error carries the results of the periods already completed, so the work is not lost. Setting either limit to zero makes it strict; setting both to zero turns every failed point into an error.

**Why this level.** The bias from dropping is proportional to the share dropped. In the long runs, the shares actually dropped were small: 0.03–0.04% of relevant points on NKM and about 0.005% on a two-constraint model. There, counting the dropped points as zero instead of re-weighting changed the path by 0.02–0.06% of the cubature effect, and by 1–10% of the integration noise. Scaled up linearly to the 0.5% limit (an extrapolation, not a measurement), the bias would be about 0.3–3% of the cubature effect, but on models with little integration noise it could exceed that noise several times over. That is why the default is not set higher. A share near the limit usually means the model is close to having no solution, or the horizon is too short, and the user should decide. Of the test models, only `bf` reaches it (0.5–0.6% overall, with some periods in which most points fail); it does not run at the defaults, and relaxing the limits for it is a conscious choice.

**How this differs from DynareOBC.**

| | DynareOBC | Here |
|---|---|---|
| Proven no solution | Error | Error (same) |
| Horizon too short | Warning inside cubature; the run continues | Dropped within the limits, counted, warned; error above the limits |
| Undecided | Rare with its defaults: one region solves only at an average path, and its integer search has no time limit. If it happens: error | Dropped within the limits, counted, warned; error above the limits |
| Escape hatch | `IgnoreBoundFailures`: the whole period's answer is replaced by the previous period's | Raise the limits. Only the failed points are dropped; the rest of the period's answer is kept |

So for proven failures the behaviour is DynareOBC's. For the other two kinds the rule here is stricter than DynareOBC's escape hatch and much less crude, and more forgiving than its default only for tail paths that DynareOBC's default would never have visited.

## Known issue in DynareOBC itself

Under Octave, DynareOBC's pruning of the cubature directions dropped the *largest* direction instead of the smallest, because Octave's Schur decomposition does not order eigenvalues. Our Octave reference runs use a patched copy (`reference/dynareobc_octave/dynareobc_octave.patch`). Whether MATLAB orders them has not been checked.

## Further reading

- `docs/OBC_CUBATURE_FAILURES.md`: the user page on failed cubature points.
- `docs/OBC_ESTIMATION.md`: the approximate-class study behind the regime formulation default.
- `docs/OBC_REGIME_HO.md`: the regime formulation at higher order.
- `reference/dynareobc_octave/README.md`: how DynareOBC was run for the comparison.
