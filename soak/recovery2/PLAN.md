# Recovery study 2: do the filters recover known parameters on three models with an occasionally binding bound?

## State / next step (24 December 2026, 11:30)

Set-up and pilot only; the full run has NOT started.

- Done: datasets and drivers; linear and ensemble-filter information at the truth; port pilot on JDyn afd3bcf
  (not yet in JDyn's main) against pydyn b0d228b: injected draws, warm timings, seed spread.
- Running: JDyn c514406 compiling in `/home/claude/obc/jdyn-main` (to time the gain on one model and to see whether the
  order-1 particle difference below is new in afd3bcf); on the other core `/home/claude/obc/work/queue1.sh`
  (borrow pilot fits, then the ensemble information again for nkbase and sw with a smaller step).
- Next: memory over 200 likelihoods; pilot fits for nkbase and sw; cost of method d; the run table.
- Resume: `. /home/claude/obc/env.sh; export PYTHONPATH=$PYTHONPATH:$PWD/soak/recovery2`. Every driver skips what is in
  `data/*.jsonl`; likelihoods of fits are cached in `cache/` (not committed).

## Files
`models.py` (truth, datasets `data/{model}_{k}.csv`, measurement error), `identify.py`, `optim2.py`, `fit2.py`,
`irf2.py`, `port_py.py`, `port.jl`.

## Identification so far (T = 150; `data/identify_report.txt`)
- borrow (7): all identified. Linear and ensemble agree. Relative s.e. at 1% ME, all free: RHO 2%, M 5%, su 6%,
  RHOM 10%, sm 13%, sv 15%, GAMMAC 17% (GAMMAC only through the regime switch: the linear model says nothing about it).
  With ME sizes estimated too, sv goes to 35%.
- **nkbase and sw: the ensemble columns of `identify_report.txt` are WRONG (too optimistic)** and are being redone.
  The likelihood has small jumps at a relative step of 1e-3 (nkbase sigma_mu: per-period changes 0.18 in total against
  0.002 at 1e-4), which inflate the outer product of scores. The linear (no bound) columns are unaffected. Linear, 1% ME,
  worst: nkbase sigma_mu 217%, gammma 78%, sigma_d 55%, sigma_phi 47%, gammmay 29%; sw csigl 85%, cindw 41%,
  czcap 34%, csadjcost 33%, cry 26%.

## Failures at the truth (measured)
- Ensemble filter (default: no integer programme, at most 5% of members without a solution) has no likelihood at the
  truth on nkbase for 4 of 12 datasets at 1% ME (5 of 12 at 5%) and on sw for datasets 2 and 3 of the first 4.
- Particle filter, 1,000 particles, JDyn, over filter seeds on dataset 1: order 2 fails for 2/20 seeds (nkbase) and
  2/16 (sw); order 1 for 2/16 (sw).
- Simulation: draws without a solution borrow 0/20,100, nkbase 30/20,130, sw 106/20,206.

## Port pilot (dataset 1, truth, 1% ME)
- Same draws: JDyn equals pydyn to 1e-7 or better everywhere except the order-1 particle filter on borrow
  (0.027 log points) and nkbase (0.28). Cause not yet known (`data/port_injected.txt`).
- Tests `test_obc_pf.jl` and `test_obc_enkf.jl` on afd3bcf: 267 of 267 pass.
- Warm seconds per likelihood, one thread, idle machine, pydyn / JDyn (`data/port_timing.jsonl`):

| | piecewise | ensemble (400) | particle o1 (1,000) | particle o2 (1,000) |
|---|---|---|---|---|
| borrow | 0.23 / 0.055 | 0.49 / 0.18 | 6.1 / 1.3 | 6.0 / 1.6 |
| nkbase | 0.26 / 0.13 | 1.14 / 0.51 | 15.0 / 3.3 | 18.0 / 4.3 |
| sw | 0.21 / 0.066 | 10.2 / 0.78 | 20.3 / 2.7 | 25.7 / 6.1 |

- JDyn per process before the first result: `using` 4-7 s, model and estimation set-up 12-19 s, first likelihood
  10-30 s (compilation included).
- Particle log likelihood over seeds (`data/port_seeds.jsonl`): the ports agree within Monte Carlo error. But at 1,000
  particles the order-2 seed s.d. is 0.3 (borrow), 4 to 6 (nkbase, long lower tail) and 2.5 to 5 (sw): **method d as it
  stands is too noisy to maximise on nkbase and sw**.
