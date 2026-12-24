# Recovery study 2: do the filters recover known parameters on three models with an occasionally binding bound?

## State / next step (24 December 2026, afternoon)

Set-up and pilot only; the **full run has NOT started**.

- Done: datasets and drivers in both ports; identification; port pilot (pydyn b0d228b against JDyn afd3bcf); particle noise
  and the order-1 port gap explained; ensemble failures at the truth listed; one pilot fit per model.
- Now: does Nelder-Mead improve method d on nkbase (`polishd.jl`)?  Then merge pydyn main 5022b1f (compiled filters), check
  recorded likelihoods, time pydyn again, redo the sw ensemble information at step 1e-7.
- Next: decide the port for c and d; write the run table and the locked queue; report.
- Resume: `. /home/claude/obc/env.sh` (Julia: `jenv.sh`); `export PYTHONPATH=$PYTHONPATH:$PWD/soak/recovery2`. Drivers skip
  what is already in `data/*.jsonl`; likelihoods of fits are cached in `cache/` (not committed).

## Models and recommended parameter sets (identify.py; T = 150, 1% measurement error)
Relative standard errors with all other parameters free, from the ensemble filter at the truth (borrow 12 datasets, nkbase 8)
or the linear model without the bound (sw, whose ensemble columns are contaminated by jumps; to be redone).

| model | estimate | hold at the truth | weakest of those estimated |
|---|---|---|---|
| borrow | all 7 | none | GAMMAC 17% (seen only through the regime switch), sv 15% (35% with measurement error estimated) |
| nkbase | 15 of 16 | sigma_mu (95%; linear 217%) | gammma 32%, sigma_d 25%, gammmay 24%, sigma_phi 20%, kappa 17% |
| sw | 23 of 24 | csigl (85-95%; correlation 0.93 with cprobw) | cindw 41%, czcap 34%, csadjcost 33%, cry 26% |

Measurement error sizes cannot be estimated on several series (nkbase Ro about 770%; sw dc, dinve, dw, pinfobs above 80%).

## Ports (dataset 1, truth, 1% ME, one thread, idle machine; JDyn afd3bcf, not yet in JDyn's main)
Warm seconds per likelihood, pydyn b0d228b / JDyn:

| | piecewise | ensemble (400) | particle o1 (1,000) | particle o2 (1,000) |
|---|---|---|---|---|
| borrow | 0.23 / 0.055 | 0.49 / 0.18 | 6.1 / 1.3 | 6.0 / 1.6 |
| nkbase | 0.26 / 0.13 | 1.14 / 0.51 | 15.0 / 3.3 | 18.0 / 4.3 |
| sw | 0.21 / 0.066 | 10.2 / 0.78 | 20.3 / 2.7 | 25.7 / 6.1 |

- Each JDyn process first spends 4-7 s on `using`, 12-19 s on set-up and 10-30 s on the first likelihood.
- afd3bcf against c514406 on nkbase: piecewise unchanged, ensemble 1.3x, particle o1 1.7x, o2 2.2x faster; same values.
- Same random draws: equal to 1e-7 or better except the order-1 particle filter (below).  JDyn's own draws differ from
  pydyn's for the same seed.  Tests `test_obc_pf.jl`, `test_obc_enkf.jl` on afd3bcf: 267 of 267.
- Memory over 200 likelihoods: pydyn flat (113-146 MB).  JDyn: piecewise flat at 1.3 GB; ensemble (nkbase) 1.33 to 1.51 GB and
  particle o2 (borrow) 1.45 to 2.15 GB, still rising slowly at the end (`data/port_memory.jsonl`; leak or lazy collection:
  not established).  Two such processes fit in 8 GB.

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

## Order-2 particle filter: why it is noisy (1,000 particles; seed s.d. 0.3 borrow, about 2 nkbase, 2.5 sw)
- **nkbase has occasional silent collapses**: JDyn seeds 1005 and 1017 of 1000-1019 give -81,720 and -1,065,024 against about
  -485 (20,000 particles: -482.8, -481.4, -482.7).  Starts in a binding spell (periods 33-40); an unobserved state then drifts
  (mu_I -64 s.d. by period 129).  No warning fires (median effective sample size healthy, `unguided` 0).  Reproduce:
  `julia pfdiag.jl nkbase 1 2 1000`.  With the levels observed instead of growth rates: 0 of 16 (too few to be sure).
- Not the cause: more search iterations (identical), a missed mode (brute force at six periods: one mode, difference under
  0.07), too narrow a proposal (a wider one is much worse).
- The ordinary spread is **not explained by unpinned level states** in the tests made: observing levels leaves it unchanged
  (sw 2.47 against 2.49; nkbase 2.30 against 1.99 without the collapsed runs).  The levels variants still have roots of
  0.975-0.98, so this rules out the exact unit roots, not slow roots as such.  It is spread over all periods, unchanged
  by removing the bound, and falls to 1.41 with 4,000 particles (sw), about 1/sqrt(N): ordinary Monte Carlo variance
  (inferred).  Larger measurement error (5%) reduces it (nkbase 0.9, sw 2.0).
- Draws without a solution reach 4.3% of particles in one sw period (limit 5%), so about 2 seeds in 16 fail by chance.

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
- Particle filter, order 2, over 16-20 seeds on dataset 1: fails for 2 seeds on nkbase and 2 on sw.

## Pilot fits (dataset 1, 1% ME, all parameters free; `data/pilot_fits*.jsonl`, `python summary.py`)
