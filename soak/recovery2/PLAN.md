# Recovery study 2: do the filters recover known parameters on three models with an occasionally binding bound?

## State / next step (24 December 2026, 21:15)

**The full run is going**: started about 19:50 with two workers (logs `/home/claude/obc/work/full1.log`, `full2.log`).  Do not
start more than two.

- Check: `pgrep -af "queue.sh|fit2.py|mcmc.py"`.  After a reboot, in this folder: `setsid nohup bash queue.sh jobs_full.txt
  > /home/claude/obc/work/full1.log 2>&1 &`, and the same with `full2.log`.  Finished jobs are skipped.
- Every 45 minutes or so: `bash /home/claude/obc/work/snap.sh` (impulse responses for new fits, `report2.py`, commit, push).
  Outside this machine: run `python irf2.py`, then `python report2.py`, and commit `data/`.
- `jobs_full.py` differs from the table below: the main case (me1-1) runs first for all datasets, nkbase has 20 datasets in
  it, and method d also starts from the default start and the truth (borrow 1-5, nkbase 1-2).  The hours below leave out
  those extra fits.
- **Deferred (21:55):** `nkbase 1` and `nkbase 2`, `d me1-1 truth-polish`.  These start-point checks use `polish`'s default
  (100 evaluations per parameter, up to 5 rounds: 1,500 to 7,500 evaluations at about 9 s, so 4 to 19 hours each),
  against 40 and one round for the main d fits.  The first was stopped (587 evaluations kept in `cache/`); the second is
  held by `flock cache/lock_nkbase_2_d_me1-1_truth-polish sleep 180000`.  The queue's second pass takes both up.  After a
  reboot hold both locks the same way before starting `queue.sh`, or they run first again.
- The machine rebooted about 23:35 (24th); workers restarted 03:27 (25th) on the same pydyn (main not merged); both locks
  taken again.  If pass 1 ends while the sleeps still run, run the two deferred jobs afterwards.
- Two particle collapses so far (borrow, method c, datasets 2 and 3; about 66 log points below the ensemble value): recorded
  in `data/collapses.jsonl` and kept from the optimiser.
- Report when the main case is complete for datasets 1-10 on all models, and at the end.
- Write-up in progress: `docs/OBC_RECOVERY2.md`.
- Set-up: `. /home/claude/obc/env.sh; export PYTHONPATH=$PYTHONPATH:$PWD/soak/recovery2 PYDYN_CKERNEL=1`.

## Proposed full run (hours of one core; 2 workers)

Measurement error (ME) cases for methods a, b, e: data 0% (told none; e told 0.1%), data 1% (told 1%, told none or 0.1%,
estimated), data 5% (told 5%, told 1%, told none or 0.1%, estimated).
Methods: a Kalman ignoring the bound; b piecewise Kalman (three starts: default, truth, from the e estimate); c particle
order 1; d particle order 2; e ensemble order 2.  c and d start from the e estimate, then one Nelder-Mead round.
"me5-1" means data with 5%, filter told 1%.

| part | what | datasets | core-hours | what it buys |
|---|---|---|---|---|
| 1 | a, b, e, all 8 ME cases, three models | borrow 20, nkbase 16, sw 8 | 39 (3 + 17 + 19) | bias and spread of each cheap method, and the cost of a wrong or unknown ME size |
| 2 | borrow: d at me1-1, me5-5, me5-1; c at me1-1 | 20 | 8 | whether the particle filter beats b and e where the bound binds 56% of the time |
| 3 | nkbase: d at me1-1 | 20 | 34 | the same for a nonlinear model, where the collapses occur |
| 4 | MCMC on borrow (b, e, d), 10,000 draws each | 3 | 12 | whether posterior means and intervals, not only modes, differ between filters |
| | **total** | | **93, about 47 hours on 2 workers** | |

Not in the total, in order of value: sw d at me1-1, 3 datasets (14); nkbase c, 5 datasets (6); MCMC to 20,000 draws (12);
nkbase d at me5-5, 20 datasets (34); sw d on 20 datasets would be 92 and is not affordable.

These times come from **one dataset per model** (an assumption for the other datasets); part 1's ME cases use the me1-1
time except for estimated ME (measured on borrow and nkbase, extrapolated for sw), c is extrapolated from d by the ratio
of seconds per likelihood, and a failed or slower fit would lengthen the run.  The queue is ordered so that a part run is
usable.

Measured per fit, pydyn main, one core (dataset 1, me1-1):

| | a | b (one start) | e | d from e + one Nelder-Mead round |
|---|---|---|---|---|
| borrow | 1 s | 3 s, 1,530 evaluations | 23 s, 131 | 400 s, 334 (one filter) |
| nkbase | 6 s | 20 s, 3,884 | 246 s, 644 | 6,121 s, 669 (four filters) |
| sw | 8 s | 10 s, 3,110 | 690 s, 623 | gradient stage 1,691 s, 104; round about 920 more: 4.6 h in all (inferred) |

Estimating ME sizes: e takes 157 s on borrow (967 evaluations) and 800 s on nkbase (1,593).

### Making d affordable
- Start from the e estimate: measured.  On dataset 1 the d optimum is within 0.3 (borrow) and 0.2 (nkbase, four filters) of
  an e standard error of where the gradient stage leaves it.
- The gradient search alone is **not** a d estimate: it stops with "no better point" (rough surface), hence the Nelder-Mead
  round (40 evaluations a parameter), which costs most of the time and gains 0.4 to 1.0 log points.
- Cheaper choice if time is short: the round on 10 datasets instead of 20 for nkbase (saves 17 core-hours).
- Not measured: fewer particles far from the optimum (little to save when starting at e).

### Particle estimates can chase their own draws (nkbase, `overfit.py`, `data/overfit.jsonl`)
| estimate | on the fitted draws, minus truth | on 4 fresh sets of four filters, minus e estimate (mean) |
|---|---|---|
| d with one filter | 23.7 in its own fit (10.4 when scored by four filters) | about -0.5 |
| d with four filters | 12.2 | about +0.3 |
| e | 10.9 | 0 |

So single-filter maximisation on nkbase finds noise; with four filters d and e are close on dataset 1.

## Models and recommended parameter sets (identify.py; T = 150, 1% measurement error)
Relative standard errors with all other parameters free, from the ensemble filter at the truth (borrow 12 datasets, nkbase 8, sw 5;
finite-difference step 1e-7).

| model | estimate | hold at the truth | weakest of those estimated |
|---|---|---|---|
| borrow | all 7 | none | GAMMAC 17% (seen only through the regime switch), sv 15% (35% with measurement error estimated) |
| nkbase | 15 of 16 | sigma_mu (95%; linear 217%) | gammma 32%, sigma_d 25%, gammmay 24%, sigma_phi 20%, kappa 17% |
| sw | 23 of 24 | csigl (92%; correlation 0.94 with cprobw) | cindw 45%, csadjcost 35%, czcap 34%, cry 26% |

Measurement error sizes cannot be estimated on several series (nkbase Ro about 770%; sw dc, dinve, dw, pinfobs above 80%).

## Ports
pydyn main (compiled kernels; merged here) is now as fast or faster than JDyn afd3bcf everywhere except the ensemble and
order-1 particle filters on sw.  Warm seconds per likelihood, one thread, idle machine (`data/port_timing*.jsonl`):

| | b piecewise | e ensemble (400) | c particle o1 (1,000) | d particle o2 (1,000) |
|---|---|---|---|---|
| borrow: pydyn b0d228b / **pydyn main** / JDyn afd3bcf | 0.23 / 0.002 / 0.055 | 0.49 / 0.17 / 0.18 | 6.1 / 0.78 / 1.3 | 6.0 / 1.14 / 1.6 |
| nkbase | 0.26 / 0.006 / 0.13 | 1.14 / 0.40 / 0.51 | 15.0 / 1.37 / 3.3 | 18.0 / 2.30 / 4.3 |
| sw | 0.21 / 0.003 / 0.066 | 10.2 / 1.38 / 0.78 | 20.3 / 3.08 / 2.7 | 25.7 / 3.87 / 6.1 |

- pydyn main gives the recorded values: 17 likelihoods (b, c, d, e and pilot estimates) within 9e-11, 51 ensemble
  likelihoods within 2e-12, the same nine failures (`agree.py`, `data/agree.jsonl`).
- JDyn per process before the first result: 30 to 55 s including compilation.  Against pydyn main it gets ahead only on the
  sw ensemble filter, after roughly 50 to 90 likelihoods.  (sw c: JDyn 0.4 s faster a likelihood, ahead after about 100.)
- afd3bcf against c514406 on nkbase: piecewise unchanged, ensemble 1.3x, particle 1.7x (o1) and 2.2x (o2) faster.
- Same draws: JDyn equals pydyn b0d228b to 1e-7 or better except the order-1 particle filter (next section).  JDyn's own
  draws differ from pydyn's for the same seed.  JDyn tests `test_obc_pf.jl`, `test_obc_enkf.jl`: 267 of 267.
- Memory over 200 likelihoods: pydyn b0d228b flat (113-146 MB); JDyn 1.3 to 2.15 GB, the particle filter still rising
  slowly at the end (leak or lazy collection: not established).
- JDyn cross-check proposed (about 1 core-hour): b and e refitted on dataset 1 of each model with `fit.jl`, and the three
  filters evaluated at pydyn's estimates.  `fit.jl` has neither the four-filter average nor the collapse rule.

## Order-1 particle filter: why the ports differed (0.28 on nkbase, 0.027 on borrow)
- The covariance of the start states is singular (one state is a combination of the others).  Its zero eigenvalue comes out as
  round-off of either sign; the square root turns +1e-17 into 3e-9 and -1e-17 into 0.  That offset lies in a direction the
  decision rule loads heavily (hundreds), so start values differ by 2e-6 (nkbase), 7e-7 (borrow) (`data/start_values.txt`).
  At order 2 the start is followed by 200 burn-in periods, which remove it (1e-8, 4e-14).
- A difference that small can move one particle across a resampling or mixture-component boundary; the filter is then on
  different draws from there on.  Both values are valid Monte Carlo estimates.
- nkbase, **proven**: zeroing round-off eigenvalues in JDyn's square root (scratch patch) gives pydyn's value to 2e-9
  (`data/nullroot.txt`).
- borrow, **not fully established**: the patch changes pydyn by 4e-9 and JDyn not at all, so the start is not what tips it.
  The ports agree to 1e-14 up to period 141 and draw different ancestors at 142 with guides equal to 1e-15: a tie in
  resampling, its exact trigger not traced.
- Suggested change (both ports, not made): in the square root, set eigenvalues below about 1e-13 of the largest to zero.

## Order-2 particle filter: collapses, noise and failures
**Collapses on nkbase** (measured by the coordinating session in pydyn, dataset 1, truth): 6 of 120 seeds at 1,000
particles, 0 of 30 at 4,000.  Shocks are as many as observables and ME is tiny, so given a particle's state the data all
but fix the shocks; in the spell at periods 33-41 the few lineages with a good state are lost by chance (log density 5 to 6
below normal at period 35; mu_I about 4 s.d. off, inferred), and the second-order terms then make the state error grow.
Path degeneracy, not a coding fault.  It was first seen here as JDyn seeds 1005 and 1017 giving -81,720 and -1,065,024
against about -485, with no warning (median effective sample size healthy, `unguided` 0).  More search iterations or a
wider proposal do not cure it.

**Remedy, used for c and d on nkbase and sw:** the log of the mean likelihood of 4 filters of 1,000 particles (fixed
seeds; a failed filter counts as likelihood zero; period t is the change in the log mean cumulative likelihood).  At equal
cost, seed s.d. 1.58 with no collapse, against 2.23 for one filter of 4,000 and 3.56 for one of 1,000 without its collapsed
runs (coordinating session).  borrow keeps one filter (s.d. 0.2-0.4).

**Backstop:** a particle log likelihood more than 50 below the ensemble filter's at the same parameters and order is
recorded in `data/collapses.jsonl` and not given to the optimiser; each fit records `collapses` and `unchecked` (ensemble
has no value there).  None in the pilot.  On borrow the ensemble value is itself 37 to 44 points *below* the particle
filter's (its Gaussian approximation at the bound), so there the rule only catches very large collapses.

**sw and the 5% rule** (measured, truth, dataset 1, `sw5.py`): 3 of 32 single filters fail (51 to 53 particles without a
solution in the worst period; limit 50); none of 8 groups of four loses all.  Group s.d. 1.76 against 3.97 for single
filters.  One filter failing still moves the group by up to log(4/3) = 0.29, a jump in the surface.

**Ordinary noise** is not explained by unpinned level states in the tests made (observing levels leaves it unchanged; the
levels variants still have roots of 0.975-0.98, so slow roots are not ruled out); it falls about as 1/sqrt(N) on sw.

## Failures at the truth (measured, default settings; `failures.py`, `data/failures.jsonl`)
Ensemble filter, 400 members.  All datasets are kept in the study; the failure rate is a result.

| | 1% ME | 5% ME |
|---|---|---|
| borrow | 0 of 12 | 0 of 12 |
| nkbase | 4 of 12: datasets 4, 5, 8, 9 | 3 of 12: datasets 4, 5, 9 |
| sw | 1 of 6: dataset 2 | 1 of 6: dataset 2 |

- nkbase: the message is "integer programme not attempted (milp_time_limit = 0)"; in the worst period 26 to 337 of 400
  members have no solution (limit 20).  sw dataset 2: no solution exists (period 8, 52 members).
  `obc_milp_time_limit = 1` rescues none of the nine cases.

## Pilot fits (dataset 1; `data/fits.jsonl`, `python summary.py`)
Columns: log likelihood above the truth; median and largest |estimate/truth - 1| (ME sizes left out).  One dataset: these
show that the drivers work, **not** how good the methods are.

| me1-1 | a | b | e | d |
|---|---|---|---|---|
| borrow | 4.0; 3%, 10% | 18.4 from truth, 15.4 from e, **-5.6 from the default start**; 7-8%, 20-37% | 6.6; 7%, 16% | 4.6; 7%, 21% |
| nkbase | 47.5; 9%, 57% | 37.0-37.9 from three starts; 3-8%, 57-65% | 12.9; 8%, 62% | 12.2; see above |
| sw | 14.3; 7%, 31% | 14.5-15.0; 6-8%, 31% | 16.3; 8%, 33% | gradient stage only: 16.3 |

(Log likelihoods are comparable within a method, not between methods.)
- b has several maxima and small jumps: it needs several starts, which are cheap.
- b told no ME on borrow (me0-0) has a log likelihood at the truth 5e8 below its estimate: the piecewise filter breaks
  down at the truth in some period.
- borrow told 1% when the data have 5% (me5-1): median error 27-31%, largest 128-141% (sv), for a, b and e alike.
  Estimating the ME sizes (me1-est): median 8-14%.
- Impulse responses, whole-path error relative to the truth's, median over states, sizes and variables
  (`data/pilot_irf.csv`, `irfsum.py`): large for some shocks whatever the method (sw eg about 90%, em 13-43%, eu 7-12%;
  nkbase demand, preference and monetary shocks 13-110%).
- MCMC driver (`mcmc.py`) tried on borrow: acceptance 0.23 (e, 1,000 draws) and 0.14 (d, 200 draws; with e's proposal d
  accepted 0.01, so d uses its own).  Flat priors within the bounds.  0.17 and 1.27 s a draw.

## Faults and limits to pass on
- Particle filter: silent collapse (above).  Ensemble filter: no likelihood at the truth on 4 of 12 nkbase datasets.
- Both ports: square root of the singular start covariance turns round-off into start offsets (order 1).
- Ensemble likelihood has small jumps at finite-difference steps of 1e-5 and above; use about 1e-7 and the smaller
  one-sided difference.  Piecewise likelihood: jumps and several maxima.
- Not established: how the methods compare (one dataset each); run times on other datasets; the cause of borrow's order-1
  port gap; whether JDyn's memory growth is a leak.

## Files
`models.py` (truth, datasets `data/{model}_{k}.csv`, ME, parameter sets), `identify.py`, `optim2.py`, `fit2.py`, `queue.sh`,
`jobs_full.py`, `mcmc.py`, `irf2.py`, `irfsum.py`, `summary.py`, `failures.py`, `overfit.py`, `sw5.py`, `agree.py`; ports
`port_py.py`, `port.jl`, `portlib.jl`, `fit.jl`; diagnostics `pf*.jl`, `pf*.py`, `invert.py`, `start_o1.*`, `nullroot.*`.

## Told "no measurement error" on nkbase (25 December, 23:15)

The filters without particles have no usable likelihood on nkbase when they are told that the data have no measurement error, in datasets
1 to 3 even at the true parameters: method a -1e22 (told 1e-6 of the variance: -5e5; 1e-4: -8e3; 0.1%: -1.2e3; the true 1%: -583),
method b none.  With as many shocks as observables, nothing else can take up what the model misses.  A log likelihood below -1e12 is
recorded as "no likelihood".  On sw and borrow the same cases have usable optima.

## The corrected particle filter (26 December, 02:00)

pydyn main 53557ef corrects two faults of the particle filter (the start did not look at the first data; one uniform number for ancestor
and component).  Old against new at the truth, order 2, 1,000 particles, 1% ME, standard deviation of the log likelihood across seeds:

| model, dataset | seeds | old | new | log of the mean likelihood, old / new |
|---|---|---|---|---|
| borrow 1 | 20 | 0.31 | 0.28 | -954.25 / -954.19 |
| borrow 2 | 20 | 0.33 | 0.34 | -941.11 / -941.21 |
| nkbase 1 | 40 | 4.33 (one collapse left out) | 1.06 | -482.29 / -482.40 |
| nkbase 2 | 40 | 2.57 | 1.01 | -506.16 / -508.08 |
| sw 1 | 12 | 3.39 | 1.41 | -989.75 / -991.90 |

Methods a, b, e give the same numbers with it: 8 stored fits per model re-evaluated (b: to 1e-9; a: equal when run through the stored
library, up to 7e6 in one exploded nkbase likelihood told no measurement error otherwise; e: equal).  Methods c and d use it from here on
(queue.sh), with 2 filters averaged instead of 4 on nkbase; all c and d fits are made again.

Ruling of 26 December (`pkf-cycle-two-states`): Dynare's behaviour stays the default of the piecewise filter when a regime search cycles, so
the method b results stand.  For the write-up: count how often a search cycles in borrow (it needs `likelihood.periodic_solution`), since
Jacob's view is that such solutions are best avoided.

Correction to the collapse check (26 December, 19:20): it compared the particle likelihood with the ensemble filter's and rejected every
point on borrow datasets 7 and 8 at order 1, where the particle likelihood is right (dataset 7 at the truth: -1059.9 with 1,000 particles,
-1059.6 with 20,000) and the ensemble's (-973.0) is 87 points too high.  Now two other seeds decide.  The c fits of datasets 2, 3, 7
and 8 with such rejections are made again.

The sampling chains (mcmc.py, transformed parameters `x` and log posterior `lp`) are in `data/mcmc_chains.npz`; the .jsonl files they come
from are not committed.
