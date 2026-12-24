# How the OBC methods here differ from the original DynareOBC

This page is for users who know Tom Holden's DynareOBC (MATLAB, Dynare 4.5) and need to know exactly what is the same here, what is computed differently, which defaults have changed, and which features are missing, with the reason in each case. It applies to both ports: pydyn (Python) and JDyn (Julia). Where option names differ between the ports, JDyn's name is the pydyn name with an `obc_` prefix (for example `cubature_undecided_tolerance` in pydyn is `obc_cubature_undecided_tolerance` in JDyn). The few places where the two ports differ from each other are listed at the end. The DynareOBC IRFs, moments and `obc_milp_time_limit` described here are in pydyn only; in JDyn they are still missing (`docs/OBC_IRFS_MOMENTS.md`, porting checklist).

Sources for DynareOBC's behaviour: its README and `Core/SetDefaultOptions.m`, `Core/InnerProblem/SolveBoundsProblem.m`, `Core/OBCSimulation/SimulateModel.m` and `PerformCubature.m`, at the commit recorded in `reference/dynareobc_octave/dynareobc_commit.txt`. Date: December 2026.

Contents:
1. What is the same
2. Summary of the differences
3. Differences in implementation
4. Changed defaults
5. Every DynareOBC option: what happens to it here
6. Missing features
7. Features here that DynareOBC does not have
8. Cubature points that cannot be solved: decision and rationale
9. Validation against DynareOBC, and a known issue in DynareOBC
10. Differences between the two ports

## 1. What is the same

The core algorithm is Holden's:
- A constraint is enforced by news shocks over a finite horizon. The path of the constrained quantity solves a linear complementarity problem whose matrix M is the response to those news shocks. Properties of M tell you whether solutions exist and are unique.
- At second order the unconstrained path is the pruned second-order expected path, and the response to the news shocks stays first order (the same construction as DynareOBC).
- Starting point at second order: DynareOBC starts a simulation at the mean of the pruned second-order solution; pydyn (and JDyn) starts at the deterministic steady state, so the first periods of an order-2 path differ unless the initial state is given.
- Cubature integrates over future shocks with the same tapered conditional covariance (`PeriodsOfUncertainty`, cosine window), the same pruning of its directions (`CubaturePruningCutOff`, `MaxCubatureDimension`), the same unscrambled Sobol points (JDyn uses Dynare's generator and reproduces DynareOBC's points exactly) and, when several regions are requested, the same splitting rule (`CubatureClusteringEffort=0`).

Where the two can be compared directly, they agree to rounding (section 9).

## 2. Summary of the differences

The most important ones, each explained below:

1. **The model is written as an OccBin model** (`occbin_constraints` block), not with `max`/`min` in the equations, and the method is an option on Dynare's OccBin commands. At most two constraints (Dynare 7.2's limit), where DynareOBC has no limit.
2. **More kinds of constraint are accepted.** Constraints that OccBin can express but DynareOBC cannot (approximately complementary, or switching several equations) are solved by a second formulation that accepts a solution only if it passes OccBin's own test. That is the default for those constraints.
3. **When there are several equilibria, the default choice is OccBin's**, not DynareOBC's (the earliest last binding period, then the smallest news shocks).
4. **The solver is different**: a fast active-set method first, the integer programme only as a fallback, free solvers only, and a tighter acceptance tolerance.
5. **Default order is 1**, not the `stoch_simul` order. At order 2 or 3 the default pruned simulation **starts differently** from DynareOBC's (at zero, as Dynare 7.2's `stoch_simul` does, not at the ergodic mean): on a model with endogenous states the first periods differ. `obc_pruning='lan_meyer_gohde'` gives DynareOBC's numbers (pydyn).
6. **Cubature, when switched on, averages over every relevant future path (4,095 points)**, not one region at 65,535 points, because one region prices almost no risk.
7. **Cubature points that cannot be solved are handled by a split rule** (proven failures stop the run as in DynareOBC; others are dropped within tight limits), not by an error or by `IgnoreBoundFailures`.
8. **Estimation uses Dynare's own estimation command and OccBin's inversion filter**, not DynareOBC's experimental filter.
9. **IRFs default to OccBin's definition.** DynareOBC's fast, mean and median IRFs and its simulated moments are available as options (`obc_irf`, `obc_moments`; pydyn only so far), and agree with DynareOBC to rounding (section 9).
10. **Missing**: more than two constraints, the accuracy option of a second-order conditional covariance, Carathéodory–Tchakaloff cubature and higher-order Sobol points, k-means regions, `Global`, model-local-variable simulation, switching steady states (`OtherMODFile`), some matrix tests, alternative equilibrium selection with two constraints or above order 1, and DynareOBC's estimation (including estimation above order 1 or with cubature). Order 3 and the two `FirstOrderAround...` options exist in pydyn only, not yet in JDyn. The piecewise Kalman filter and smoothing under `news` are not available either, but DynareOBC never had them (section 6).

## 3. Differences in implementation

| Topic | DynareOBC | Here | Why |
|---|---|---|---|
| How the constraint is written | `max(...)`, `min(...)` or `abs(...)` inside model equations | Dynare's `occbin_constraints` block with `bind` and `relax` equation tags, unchanged from OccBin | One model file for every method: the same file runs under OccBin, and switching method is one option. |
| How it is run | A separate wrapper (`dynareOBC file.mod OPTIONS`) that rewrites the mod file and drives Dynare 4.5; options on the command line | Dynare 7.2's own commands (`occbin_setup`, `occbin_solver`, `estimation`), with `obc_method` (`occbin` default, `news`, `minnorm`) and the other options as keywords or native `options_.occbin.obc_*` lines in the mod file | Integrates with current Dynare and keeps OccBin as the default. DynareOBC does not run on Dynare 4.6 or later. |
| Number of constraints | Any number | At most two | Dynare 7.2's preprocessor allows at most two constraints in an `occbin_constraints` block. The method itself has no such limit. |
| Which constraints are accepted | A `max`/`min` (exact complementarity) | Also constraints that are only approximately complementary, constraints that switch several equations, and constraints whose conditions do not form a complementarity pair; the last three through the regime formulation (next row) | OccBin's specification is more general than a `max`/`min`. |
| Formulation | One: the linear complementarity problem (LCP) | Two. `obc_formulation='auto'` (default) uses the LCP when every constraint is exactly complementary and the **regime formulation** otherwise: one wedge per switched equation, and a solution is accepted only if it passes OccBin's own bind/relax test, evaluated in levels. `lcp` and `regime` force one | On approximately complementary models (for example Dynare's NKM estimation example) the LCP disagrees with OccBin at knife-edge states, by up to 1.5 in log posterior on NKM. The regime formulation agreed with OccBin to rounding in all of about 5,900 likelihood evaluations over 13 models. |
| Where the constraint is approximated | In levels of the `max`/`min` expression (its README recommends writing the bound in levels) | OccBin's bind/relax conditions are evaluated in levels; the switched equations are linearised as in OccBin | Same idea; follows OccBin. |
| Solver | An integer programme (via YALMIP; commercial solvers first in its list), solved at increasing horizons until a solution is found, with no time limit. Pre-computed solutions for short spells (`MaxParametricSolutionDimension`) | A fast active-set (guess-and-verify) solve first; then a linear programme that can prove no solution exists; an integer programme of DynareOBC's form (HiGHS, `Omega`=1000) only as a fallback, with a time limit. Solutions are cached by binding pattern. Inside cubature under the regime formulation the integer programme is skipped (it settled almost no point in tests and dominated run time) | Speed: tens of microseconds a period rather than milliseconds, which is what makes estimation and the full cubature average affordable. Free solvers only. |
| Acceptance tolerance | `Tolerance` = eps^(1/4), about 1.2e-4 (on scaled quantities) | 1e-8; every accepted solution is checked against the complementarity conditions | Tighter, so that results match OccBin's to rounding. |
| Several equilibria | Searches horizons from short to long and returns the first solution found, i.e. the one whose **last binding period is earliest**; among those, `Omega` favours small news shocks. `ReverseSearch`, `FullHorizon` and `SkipFirstSolutions` change the search | `obc_selection`: `occbin` (default) = the solution OccBin's own iteration reaches from the no-binding guess; `shortest` (fewest binding periods), `longest`, `min_wedge` (smallest wedges) | Results consistent with OccBin unless the user asks otherwise. Where the solution is unique, all choices coincide. With several equilibria the two packages can return different ones by default. Non-default selections consider single binding spells only, and one constraint only. |
| Horizon | `TimeToEscapeBounds` = 32 periods in which the constraint may bind; `TimeToReturnToSteadyState` = 64 periods checked in total | `horizon` = 40 periods in which wedges may be non-zero, plus `check_ahead` = 40 further periods checked. Optional `obc_horizon_max` (estimation) retries a failed period with the horizon doubled | A slightly longer default horizon. The regime formulation sometimes needs more (160 at one extreme NKM parameter vector). |
| Order | Taken from `stoch_simul` (`order=`), overridable with `OrderOverride` | `obc_order` = 1 unless set; 2 and 3 available (3 in pydyn only; the model must be preprocessed with third derivatives) | Keeps results comparable with OccBin unless higher order is asked for; independent of other commands. |
| Approximating around the risky steady state or ergodic mean (`FirstOrderAroundRSS`, `FirstOrderAroundMean`) | The point comes from the order-2 or order-3 solution; the method then runs at first order around it (M from the equations linearised at the point, decision rule from the deterministic steady state plus, over order 3, the slope corrections). If the point violates the bound it looks for another steady state with the constraint flipped | `obc_linearisation = 'rss'` or `'mean'` (default `'steady_state'`), same construction (section 9). Requires `obc_order` ≥ 2 to be set explicitly (DynareOBC takes the order from `stoch_simul`). A point that violates the bound is an error; no other steady state is looked for. `steady_state()` inside model equations keeps its deterministic value (DynareOBC passes the approximation point to its model file; from reading the source, not tested). Estimation refuses the option | The flip search changes the model's reference regime, which OccBin's specification fixes. |
| Pruning at order 2 or 3: the recursion | Lan and Meyer-Gohde's (`nlma`), risk adjustment kept in the constants | Dynare 7.2's (Andreasen, Fernández-Villaverde and Rubio-Ramírez) | **The same algebra** at orders 2 and 3: with a common start the simulated paths agree to 2e-16. Only the start differs (next row). |
| Pruning at order 2 or 3: where a simulation starts | Every pruned component at its ergodic mean | Default (`obc_pruning='dynare'`): every component at zero, as Dynare 7.2's `stoch_simul(pruning)`. `obc_pruning='lan_meyer_gohde'` (pydyn): DynareOBC's start | So that a run in which the bound never binds equals pydyn's own simulation. On a test model with interest-rate smoothing the two starts differ by 9e-5 in the first period, 2e-6 after 5 and 5e-12 after 20, at order 2 and at order 3. A model with no endogenous state shows no difference. |
| Which cubature points count as relevant | The bound is violated by more than `Tolerance` = eps^(1/4), about 1.2e-4, relative to the largest entry of the path | By more than 1e-8 (relative to the larger of 1 and the largest entry) | The same tighter tolerance as for solutions (below). On the model with an endogenous state, one region, the paths differ by 8e-6 (order 2) and 6e-6 (order 3), against a cubature effect of 1.5e-3; with DynareOBC's rule put in they agree to 4e-16. |
| Second-order (and higher) terms of the bound itself, at order 2 or 3 | The argument of `max` is a variable of the model, so its path carries the second-order terms of the expression | The switched equations are linearised at the steady state: the pruned path is second or third order, the bound's own expression is not. **Identical when the switched equations are linear** (the usual case, e.g. `R = 1` against `R = Rn`); with a floor of `exp(0.2 a)` on the test model the paths differ by 4e-5 (measured at order 2; not measured at order 3). Not an issue for `obc_linearisation` `'rss'` / `'mean'`, where the constant is the expected residual to second order (matches DynareOBC to 2e-16 with that floor) | OccBin specifies the two regimes as equations that are linearised. A difference of accuracy, not yet removed. |
| Risky steady state that violates the bound, at order 2 without that option | Detected: the run switches to another steady state or stops | Not checked | — |
| Cubature by default | Off | Off | Same. |
| Cubature when switched on | One region; 65,535 points (`QuasiMonteCarloLevel`=15) | **Full average over every relevant point** (one solve per point); 4,095 points (level 11). One region and several regions remain options | With one region agents price almost no risk of the bound: today's answer is unchanged whenever the bound binds today, and otherwise the mean of the paths on which the bound binds is usually a path on which it does not. On Dynare's NKM example the full average lowered the mean shadow rate by 0.16 standard deviations and one region by almost nothing. 4,095 points was enough for the result to settle there. |
| Cubature points that cannot be solved | The period fails with an error; with `IgnoreBoundFailures` the whole period's answer is replaced by the previous period's | Split rule by what is known about the point (section 8) | DynareOBC's default rarely meets such points; the full average does. |
| Existence and uniqueness diagnostics | A quick check for non-positive principal minors by default; optional P-matrix tests (`PTest`, `AltPTest`), P0 and semi-monotone tests (`FullTest`), a feasibility test on a grid (`FeasibilityTestGridSize`) | An S-matrix test (linear programme) and a P-matrix test (exact up to 16 rows, sufficient conditions above) on M, reported as diagnostics; with cubature an up-front warning if M is not an S-matrix (LCP formulation only) | Same purpose. Both are one-way: they can show that some paths have no solution, never that all have one. The P0 and semi-monotone tests and the grid feasibility test are not implemented. |
| Estimation | Its own experimental filter (cubature with an extended skew-t approximation), data from a spreadsheet, maximum likelihood or a user prior function, its own optimisers | Dynare's `estimation` command and priors, OccBin's inversion filter with the news or regime solver inside it; mode finding and MCMC as in Dynare | Matches what Dynare users already estimate with. The likelihood equals OccBin's (to 1e-11 on Dynare's NKM and `bf` examples), about 15 times faster on NKM in JDyn. Dynare's OccBin also offers a piecewise Kalman filter and smoother (DynareOBC has neither); these are refused under `news` for now. |
| Impulse responses | By default ("fast") one expected path per shock with the bounds solved once (by cubature if on); `SlowIRFs`: Monte Carlo mean; `MedianIRFs`; `IRFsAroundZero`, `ShockScale` (default 1 - eps). Positive shocks only | Default `obc_irf='occbin'`: OccBin's definition (`irf_occbin`). `'fast'`, `'mean'`, `'median'`: DynareOBC's definitions, with `obc_method='news'`, shock scale default 1, both signs unless asked otherwise; `periods` rows | The OccBin command keeps its meaning unless the user asks. Same numbers as DynareOBC given the same draws (section 9). DynareOBC's draws cannot be reproduced from a seed (MATLAB's generator): pydyn has its own (`obc_irf_seed`), or takes the draws as an array. |
| Simulated moments | Printed after a simulation (mean, standard deviation, variance, skewness, excess kurtosis, correlations, 5 autocorrelations) after `drop` (100) periods; `NoMoments`, `NoCorr`; **not stored** (`DispMoments` discards its `oo_`) | Off by default; `obc_moments` computes the same statistics, stores them (`res.moments`, `oo_.occbin.moments`) and adds the share of periods each constraint binds. Nothing is printed | OccBin runs are usually a few chosen shocks followed by a perfect-foresight path, for which moments mean nothing; they are refused there. |
| Shocks and initial state for simulation | `ShockSequenceFile`, `InitialStateFile`; otherwise random shocks, starting from the **mean** of the pruned state (`Mean_z`) | Passed directly to the simulation function, or through OccBin's shocks block; the default initial state is the **deterministic steady state**. The `mean` / `median` IRFs start from DynareOBC's mean | As OccBin. At order 2 the two starts give different first periods (up to 9e-5 on the test model); after 100 periods the paths agree to rounding. |
| `stoch_simul(loglinear)` | Supported | Not supported | The piecewise rules are in levels, as in OccBin; Dynare 7.2's OccBin mixes levels and logs under `loglinear`. |
| Sobol points | Dynare's generator | JDyn: Dynare's generator (identical points). pydyn: SciPy's (different beyond two dimensions; results agree to within integration noise) | — |
| Platform and licences | MATLAB (some features need toolboxes and MATLAB Coder), YALMIP, commercial MILP solvers recommended | Python or Julia, the Dynare 7.2 preprocessor, HiGHS | No MATLAB or commercial solver needed. |

## 4. Changed defaults

| Setting | DynareOBC default | Here | Why |
|---|---|---|---|
| Method | DynareOBC's | `obc_method='occbin'` (plain OccBin); `news` for Holden's method | The OccBin commands keep their meaning unless the user switches. |
| Order | `stoch_simul`'s `order` | `obc_order=1` | As above. |
| Start of the pruned components (order 2, 3) | Ergodic mean | Zero (`obc_pruning='dynare'`) | As `stoch_simul(pruning)`; section 3. |
| Horizon | 32 (`TimeToEscapeBounds`) | 40 (`horizon`) | Slightly more room; costs little with the fast solver. |
| Periods checked | 64 in total (`TimeToReturnToSteadyState`) | 40 beyond the horizon (80 in total) | — |
| Equilibrium selection | Earliest last binding period, then small news shocks | OccBin's choice | Consistency with OccBin. |
| Formulation | LCP only | `auto`: LCP for exactly complementary constraints, regime formulation otherwise | Agreement with OccBin on approximately complementary models (section 3). |
| Acceptance tolerance | about 1.2e-4 | 1e-8 | Agreement with OccBin to rounding. |
| Integer-programme time limit | none | regime formulation outside cubature: 30 s (`obc_milp_time_limit`; 0 = no integer search, inf = none), and a search that is cut short says so and proves nothing; LCP formulation: none unless set; inside cubature: regime formulation not run, LCP 0.1 s per point; estimation filter: not run | Cost; section 8.  No lower default: successful searches took up to 23 s (`docs/OBC_IRFS_MOMENTS.md`). |
| Cubature regions | 1 | all points (full average) | One region prices almost no risk. |
| Cubature points | 65,535 (level 15) | 4,095 (level 11) | Converged on NKM at 4,095; each point is solved, so the count drives cost. |
| Failed cubature points | error (or `IgnoreBoundFailures`) | proven failures: error; others: dropped within 0.5% of relevant points over the run and 2% per period (never fewer than 3) | Section 8. |

Unchanged: cubature off by default; `PeriodsOfUncertainty`=16; `CubaturePruningCutOff`=0.01; `MaxCubatureDimension`=128; first-order conditional covariance; `Omega`=1000 in the fallback integer programme.

## 5. Every DynareOBC option: what happens to it here

"Same" means the same option exists with the same meaning (under the name given). "Equivalent" means the capability exists in another form. "Not needed" means it concerns DynareOBC's MATLAB machinery and has no counterpart. "Missing" means the feature is not available.

**Inner solution procedure**

| DynareOBC option | Here | Note |
|---|---|---|
| `TimeToEscapeBounds` | Same: `horizon` (default 40) | |
| `TimeToReturnToSteadyState` | Same idea: `check_ahead` (default 40, counted beyond the horizon) | |
| `MaxParametricSolutionDimension`, `MinParametricSolutionParallelisationDimension` | Not needed | Replaced by the active-set solver and caching by binding pattern. |
| `MILPSolver`, `LPSolver`, `MultiThreadBoundsProblem`, `RetryOnOptimizerError` | Not needed | HiGHS is used; no licence server. |
| `ReverseSearch`, `FullHorizon`, `SkipFirstSolutions` | Equivalent in part: `obc_selection` (`shortest`, `longest`, `min_wedge`) | Not the same rules; section 3. |
| `Omega` | Fixed at 1000 in the fallback integer programme | Not exposed, because the default selection is OccBin's. |
| `IgnoreBoundFailures` | Different: failure rule for cubature points (section 8). Outside cubature a period with no solution is an error; in estimation the likelihood is minus infinity, as in Dynare | Replacing a whole period's answer was judged too crude. |
| `OtherMODFile`, `OtherMODFileSwitchToProbability`, `OtherMODFileSwitchFromProbability` | Missing | Switching to a second steady state when the bound problem fails. |

**Cubature**

| DynareOBC option | Here | Note |
|---|---|---|
| `Cubature` | Same: `obc_cubature` | |
| `CubatureRegions` | Same: `obc_cubature_regions`, but default all points | Section 4. |
| `CubatureClusteringEffort` | Only 0 (the hierarchical rule) | k-means (1, 2) missing. |
| `CubatureCATCHDegree`, `CubatureRelWeightCutOff` | Missing | Carathéodory–Tchakaloff nodes inside regions; the weight cut-off only applies to them. |
| `PeriodsOfUncertainty` | Same: `obc_periods_of_uncertainty` (16) | |
| `QuasiMonteCarloLevel` | Same: `obc_qmc_level`, default 11 instead of 15 | Section 4. |
| `HigherOrderSobolDegree` | Missing | |
| `CubaturePruningCutOff`, `MaxCubatureDimension` | Same (0.01, 128) | |
| `MultiThreadCubatureRuleCreation`, `MaxCubatureSerialLoop`, `RetrieveConditionalCovariancesParallelizationCutOff` | Not needed | No parallel pool. |
| `FastCubature`, `ImportanceSampling`, `NoCubature` | Not needed | Deprecated or ignored in DynareOBC itself. |

**Accuracy**

| DynareOBC option | Here | Note |
|---|---|---|
| `FirstOrderAroundRSS`, `FirstOrderAroundMean` | Same: `obc_linearisation = 'rss'` / `'mean'` (with `obc_order` ≥ 2) | Section 3. |
| `SecondOrderConditionalCovariance` | Missing | First-order conditional covariance only (DynareOBC's default). |
| `MLVSimulationMode`, `MLVSimulationAccuracy`, `MLVSimulationSubSample` | Missing | Model-local variables can be computed from the returned paths. |
| `Sparse` | Not needed | |

**Diagnostics**

| DynareOBC option | Here | Note |
|---|---|---|
| Quick P check (`SkipQuickPCheck`), `PTest`, `AltPTest` | Equivalent: P-matrix test in the diagnostics (exact up to 16 rows) | |
| `FullTest` | Missing | P0 and semi-monotone tests. |
| `FeasibilityTestGridSize` | Missing | Grid test of a sufficient condition for feasibility with an infinite horizon. |
| `UseVPA` | Not needed | |

**IRFs, simulation and output**

| DynareOBC option | Here | Note |
|---|---|---|
| `SlowIRFs`, `MedianIRFs`, `IRFsAroundZero` | Same: `obc_irf='mean'`, `'median'` (`'fast'` is DynareOBC's default), `obc_irf_around_zero` | pydyn only so far. Default is OccBin's definition. |
| `ShockScale` | Same: `obc_irf_shock_scale` (default 1, DynareOBC 1 - eps); with OccBin's IRFs, `shocksize` | |
| `IRFPeriods`; `stoch_simul` `irf=`, `periods=`, `drop=`, `replic=`, `irf_shocks` | Equivalent, under other names: `periods` / `obc_irf_periods` (40), `obc_moments_periods`, `obc_irf_drop` and `obc_moments_drop` (100), `obc_irf_replications` (50), `exo_names` | The `stoch_simul` options of the file are NOT read by these features. In a mod file `obc_irf` computes all shocks (`irf_shocks` has no mod-file counterpart). |
| `ShockSequenceFile`, `InitialStateFile` | Equivalent: arguments to the simulation function, or OccBin's shocks block | |
| `SimulateOnGridPoints` | Missing | |
| `NoMoments`, `NoCorr`, `CalculateTheoreticalVariance` | `NoMoments` / `NoCorr`: moments are off unless `obc_moments`, and correlations come with them; theoretical variance: missing | `stoch_simul` reports the unconstrained theoretical moments. |
| `stoch_simul` `loglinear` | Not supported | Section 3. |
| `OrderOverride`, `Order` | Equivalent: `obc_order` (1, 2, 3). DynareOBC's pruning start: `obc_pruning='lan_meyer_gohde'` | Section 3. |
| `Bypass` | Equivalent: run the model without the constraint | |
| `SkipAllSimulation`, `NoGraph`, `NoDisplay`, `CompileSimulationCode`, `NoCleanUp`, `NoPoolClose`, `NoRestorePath`, `SaveMacro`, `Debug`, `DisplayBoundsSolutionProgress` | Not needed | |

**Experimental features in DynareOBC**

| DynareOBC option | Here | Note |
|---|---|---|
| `Global`, `Resume` | Missing | Labelled experimental by its author. |
| `Estimation` and its options (`DataFile`, `Prior`, `MaximisationFunctions`, `FixedParameters`, `FilterCubatureDegree`, `StdDevThreshold`, `NoSkewLikelihood`, `NoTLikelihood`, `DynamicNu`, `StationaryDist*`, `SkipStandardErrors`) | Different: Dynare's `estimation` with the OccBin inversion filter (section 3) | DynareOBC's filter is not ported. |
| `Smoothing` | Not in the original either: disabled in DynareOBC's current release. OccBin's smoother is available with `obc_method='occbin'` | |

## 6. Missing features

| Feature | Status | Why |
|---|---|---|
| More than two constraints | Not possible | Dynare 7.2's `occbin_constraints` block allows two. |
| `max`/`min`/`abs` written inside equations | Not supported | The model is written as an OccBin model. |
| Second-order conditional covariance in cubature | Not built | Planned. |
| Carathéodory–Tchakaloff cubature, higher-order Sobol points, k-means regions | Not built | The full average over every point makes them less useful. |
| Model-local-variable simulation, and IRFs / moments of model-local variables | Not built | Can be computed from the paths. |
| Theoretical variance beside the simulated moments, HP filtering of them | Not built | DynareOBC does not forward `hp_filter` from `stoch_simul` either. |
| Averaged IRFs with OccBin's solver (`obc_method='occbin'`) or a non-default `obc_selection` | Refused | DynareOBC's IRFs are defined on its own (news-shock) solver. |
| Switching to another steady state (`OtherMODFile`) | Not built | |
| P0, semi-monotone and grid feasibility tests | Not built | S- and P-matrix tests are available. |
| `Global` | Not ported | Experimental in DynareOBC. |
| DynareOBC's estimation | Not ported | Replaced by Dynare's estimation with OccBin's inversion filter. |
| Estimation with cubature or above order 1 | Not built | DynareOBC's experimental estimation does this (its filter simulates the model at order 1 or 2, with cubature if switched on). Here the one-period solution would no longer be piecewise linear in the shock, which the inversion filter relies on; research-grade. |
| Alternative equilibrium selection with two constraints, or above order 1 | Refused in both ports | DynareOBC's search options (`ReverseSearch`, `FullHorizon`, `SkipFirstSolutions`, `Omega`) apply with any number of constraints and at any order. Here only OccBin's choice is supported in those cases. |

**Not available here, but not in DynareOBC either** (listed so the scope is clear):

| Feature | Status | Note |
|---|---|---|
| Piecewise Kalman filter and smoother with `obc_method='news'` | Refused | These come from Dynare's OccBin, not from DynareOBC. They work with `obc_method='occbin'`; a `news` version is planned. |
| Smoothing with the constraint | Not ported | DynareOBC lists `Smoothing` but it is disabled in its current release. OccBin's smoother works with `obc_method='occbin'`. |

## 7. Features here that DynareOBC does not have

- OccBin as the default and the same model file for every method; results stored where OccBin stores them.
- The regime formulation for approximately complementary and multi-equation constraints, at order 1, order 2 (and, in pydyn, order 3) and with cubature.
- Estimation with Dynare's priors and samplers through OccBin's inversion filter, with the likelihood equal to OccBin's.
- Recorded causes for failures in the filter (horizon too short, no solution, undecided), and an optional retry with a longer horizon.
- For cubature: classification of failed points, counts per period and over the run, and the results of completed periods kept when a run stops.

## 8. Cubature points that cannot be solved: decision and rationale

With the full average, the solver is asked for an answer on every relevant future path, including paths far in the tail. A few of these fail, for one of three reasons:

- **(a) Proven no solution.** A proof shows that no pattern of binding and slack periods satisfies the model on this future path. For the regime formulation only a linear-programme proof counts. For the fast (LCP) method an integer search that finishes without finding a solution also counts, because for that class the search is complete.
- **(b) Horizon too short.** The bound would still bind when the horizon ends.
- **(c) Undecided.** The solver neither found a solution nor proved there is none. See the user page, "Why can a point be undecided?".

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

## 9. Validation against DynareOBC, and a known issue in DynareOBC

DynareOBC was run under Octave (recipe in `reference/dynareobc_octave/`) on a small New Keynesian model with a lower bound on the interest rate, 300 periods:

| Quantity | Largest difference from DynareOBC |
|---|---|
| M matrix | 9e-16 |
| Simulation, first and second order | 2e-16 |
| Conditional covariance used by cubature | 5e-19 |
| Second order with cubature, one region, same points | 3e-16 |
| First order around the risky steady state / ergodic mean (from order 2): M, constant, simulation | 3e-16 |
| The same with cubature, one region, same points | 4e-16 |
| The same two with a nonlinear floor `exp(0.2 a)` | 3e-16 |
| Order 3, lower-bound model (both prunings, both formulations): M, simulation | 2e-16 |
| Order 3 with cubature, one region, same points | 4e-16 |
| Model with interest-rate smoothing (an endogenous state), orders 2 and 3, `obc_pruning='lan_meyer_gohde'` | 2e-16 |
| The same with cubature, one region, same points | 8e-6; 4e-16 with DynareOBC's relevance rule (section 3) |
| First order around the risky steady state / ergodic mean from order 3, both models: M, simulation | 5e-16 |
| Four regions | identical in 294 of 300 periods; up to 0.006 in six (a near-tie in the splitting rule) |
| Fast IRFs, orders 1 and 2, with and without one-region cubature | 2e-16 |
| Mean and median IRFs, same draws (orders 1 and 2; mean also with cubature) | 3e-16 |
| Simulation with two constraints, endogenous states, orders 1 and 2, with and without one-region cubature | 4e-16 |
| Moments of that simulation (mean; covariance; autocorrelations) | 2e-15; 1e-19; 1e-14 |

The first comparison model's only state is an autoregressive shock, so it cannot distinguish pruning schemes or starting values: the rows with interest-rate smoothing do that. Four regions were compared only on the first model at order 2.

The fast, mean and median IRFs were also compared at order 3 and with both `FirstOrderAround...` options (largest difference 4e-16; docs/OBC_IRFS_MOMENTS.md).

The last four rows of the table use a second model with two constraints and correlated shocks (`reference/dynareobc_octave/irf/`). The comparison covers only what DynareOBC itself can express (exact complementarity) on a model where the solution is unique, so the different default selection does not arise. The extra constraint classes have no DynareOBC counterpart and are checked against OccBin (order 1 and estimation) and by internal consistency and agreement between the two ports (order 2 and cubature).

**A defect in this port found by that comparison (fixed, December 2026).** With **two** constraints in the LCP formulation at **order 2** (with or without cubature), the constant second-order term of the constrained variables was misordered between the two constraints (`HigherOrderNews._build_gap_maps`); simulated paths were off by about 1e-4 on the test model. One constraint, order 1 and the regime formulation were not affected.

**Under Octave DynareOBC also** returned a complex cubature root on the two-constraint model (patched with `eig`), and stopped with "Impossible problem encountered" with `CubatureRegions=4` there; not investigated, and not checked under MATLAB. (A second such stop, with `SlowIRFs Cubature replic=8`, was caused by the missing compiled LCP solver below: with the replacement the run completes and agrees to 1e-16.)

**The LCP solver under Octave.** DynareOBC's compiled Lemke solver is not available here, so its integer programme (GLPK) did all the work, and it failed on period 2 of the ergodic-mean run although a solution exists. The reference was made with a small Lemke solver in `reference/dynareobc_octave/shims/lcp.m` (DynareOBC still verifies every solution).

**Known issue in DynareOBC itself.** Under Octave, DynareOBC's pruning of the cubature directions dropped the *largest* direction instead of the smallest, because Octave's Schur decomposition does not order eigenvalues. It can also return complex vectors for a covariance matrix, which stopped the order-3 cubature run (one more line in the patch). Our Octave reference runs use a patched copy (`reference/dynareobc_octave/dynareobc_octave.patch`). Whether MATLAB orders them has not been checked.

## 10. Differences between the two ports

| Topic | pydyn | JDyn |
|---|---|---|
| `obc_formulation='hybrid'` | Available, not recommended | Refused |
| `obc_linearisation` | Available | Not yet ported |
| `obc_order = 3`, `obc_pruning` | Available | Not yet ported |
| `minnorm` | Alias for `news` with `min_wedge` selection | Alias in estimation; its own minimum-norm method in simulation |
| Sobol points | SciPy's generator | Dynare's generator (identical to DynareOBC) |
| Results containers | Python dictionaries | Julia named tuples |
| OccBin-only options (`init_regime`, `curb_retrench`, ...) with `obc_order = 2` or cubature | Refused, as at order 1 | Warned and ignored |
| `obc_order`, `obc_cubature`, `obc_linearisation`, `obc_pruning` native lines with the inversion or piecewise linear filter | Refused | Refused |
| Cubature settings, `obc_check_ahead`, `obc_milp_time_limit` native lines when the estimation filter does not use them | Warning (the same file may also simulate) | Refused |
| Native `obc_enkf_*` / `obc_pf_*` lines when another filter is selected | Refused | Refused |
| Cubature settings with `obc_filter = enkf` | Passed to the solver | Passed to the solver |
| `smoother` on the `estimation` line with `filter_algorithm = enkf` | Warning, no smoother output: use `NonlinearEstimation.smoother(theta)` | Refused: use `enkf_smoother_result(est, theta)` |

## Further reading

- `docs/OBC_CUBATURE_FAILURES.md`: the user page on failed cubature points, including what "undecided" means.
- `docs/OBC_ESTIMATION.md`: the approximate-class study behind the regime formulation default.
- `docs/OBC_REGIME_HO.md`: the regime formulation at higher order.
- `reference/dynareobc_octave/README.md`: how DynareOBC was run for the comparison.
