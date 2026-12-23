# Filters for models with a bound: tests on simulated data

Two studies, both on data simulated by pydyn itself, so the truth is known.

1. Should `obc_enkf_density='importance'` be the ensemble filter's default near a bound?
2. Does maximum likelihood with each filter find the parameters, and what goes wrong when the bound or the second-order
   terms are ignored?

Drivers and result files: `soak/recovery/`.

## Study 1: should `obc_enkf_density='importance'` be the default?

**Answer: no. Settled (23 December): `gaussian` stays the default**; the decision and its reasons are recorded in
`docs/OBC_ENKF.md`. `importance` helps in most cells with a binding bound, but not in all, and it costs 3 to 8
times as much.

### Design

Both densities against an arbiter, on data simulated by the model, at the truth and six parameter vectors near it
(nk_occ: single parameters moved; NKM and bf: all estimated parameters times `exp(0.04 N(0,1))`). Measurement error (ME)
1% or 5% of each series' variance, the filters told the right value. Three datasets per cell. 400 members.

| Model | Arbiter | Datasets |
|---|---|---|
| nk_occ, orders 1 and 2 | exact likelihood on a grid | bound binds 23-33% of 150 periods |
| NKM (`lcp`), orders 1 and 2 | particle filter, 4,000 particles, seeds 71 and 72 | chosen by binding share: "rare" 3-5%, "frequent" 17-30% of 120 periods |
| bf, orders 1 and 2 | particle filter, 4,000 particles (2,000 in the later cells) | 7-20% of 100 periods |

"Level" is the error of the log likelihood at the truth. "Differences" are log likelihood minus that at the truth for the
six other vectors; rms (and largest) error of these. Seed sd is of the level over 2 to 5 filter seeds. The arbiter's own
noise in a difference is about 0.03 to 0.15. Seconds are processor time per likelihood, measured with two or three
processes on two cores. ESS is the effective sample size of the importance weights as a share of the members (median
period / worst period); the Gaussian density has no weights.

### Results (means over 3 datasets; G = gaussian, I = importance)

| Model, order, binding, ME | Level G | Level I | rms (max) G | rms (max) I | s G / I | ESS I |
|---|---|---|---|---|---|---|
| nk o1, 23-33%, 1% | -53 | -3.3 | 2.19 (5.5) | 0.73 (2.3) | 0.3 / 1.5 | 0.80 / 0.25 |
| nk o1, 23-33%, 5% | -36 | -3.7 | 1.76 (6.0) | 0.54 (1.7) | 0.3 / 1.7 | 0.79 / 0.23 |
| nk o2, 23-33%, 1% | -53 | -3.4 | 2.17 (5.2) | 0.72 (2.3) | 0.4 / 1.8 | 0.80 / 0.26 |
| nk o2, 23-33%, 5% | -36 | -3.7 | 1.73 (5.9) | 0.54 (1.6) | 0.4 / 1.8 | 0.80 / 0.24 |
| NKM o1, rare, 1% | 0.01 | -0.21 | 0.56 (1.2) | 0.15 (0.8) | 0.2 / 1.6 | 0.66 / 0.02 |
| NKM o1, rare, 5% | 0.19 | 0.02 | 0.36 (0.8) | 0.11 (0.3) | 0.3 / 1.9 | 0.62 / 0.05 |
| NKM o1, frequent, 1% | -4.7 | -0.9 | 1.91 (4.8) | 0.79 (3.6) | 0.4 / 3.5 | 0.61 / 0.03 |
| NKM o1, frequent, 5% | -4.3 | -0.6 | 1.69 (3.3) | 0.27 (0.7) | 0.5 / 3.5 | 0.61 / 0.05 |
| NKM o2, rare, 1% | -0.5 | -0.4 | 0.57 (1.2) | 0.14 (0.7) | 0.5 / 2.5 | 0.66 / 0.02 |
| NKM o2, rare, 5% | -0.1 | -0.1 | 0.37 (0.7) | 0.12 (0.4) | 0.4 / 2.5 | 0.62 / 0.05 |
| NKM o2, frequent, 1% | -15 | -1.7 | 3.09 (8.0) | 1.15 (2.6) | 0.8 / 5.2 | 0.60 / 0.11 |
| NKM o2, frequent, 5% | -12 | -1.8 | 3.26 (9.7) | 0.99 (3.0) | 0.7 / 5.6 | 0.62 / 0.11 |
| bf o1, 7-20%, 1% | -17 | -4.3 | 9.4 (28) | 5.1 (16) | 3 / 23 | 0.70 / 0.04 |
| bf o1, 7-20%, 5% | -5.6 | -1.5 | 2.5 (7) | 2.1 (6) | 3 / 17 | 0.70 / 0.12 |
| bf o2, 7-20%, 1% | -17 | -4.4 | 9.3 (28) | 5.2 (16) | 3 / 19 | 0.70 / 0.04 |
| bf o2, 7-20%, 5% | -5.6 | -1.5 | 2.5 (7) | 2.1 (6) | 3 / 18 | 0.70 / 0.11 |

`regime` formulation (NKM order 2, frequent, one dataset): level -2.9 / -1.3, rms 2.4 / 0.7, 1.2 / 15.5 s.

**Members** (NKM order 2, frequent, dataset 1):

| Members | Level G / I | rms G / I | Seed sd of level G / I | s G / I |
|---|---|---|---|---|
| 200 | -3.3 / -1.5 | 2.31 / 0.72 | 0.49 / 1.00 | 0.4 / 2.9 |
| 400 | -2.8 / -1.2 | 2.42 / 0.72 | 0.23 / 0.32 | 0.7 / 4.9 |
| 1,000 | -2.9 / -1.2 | 2.35 / 0.72 | 0.25 / 0.07 | 1.3 / 10.8 |

More members do not remove the error: it is bias.

**Bound never binds, and linear models** (400 members):

| Case | Level G / I | rms G / I | Seed sd of level G / I |
|---|---|---|---|
| Linear model (`enkf.LinearTransition`), Kalman filter exact | 0.00 / within 0.11 | 0.00 / 0.04-0.05 | 0.00 / 0.32 |
| NKM order 1, never binding, Kalman exact | within 0.04 / within 0.17 | 0.01 / 0.04 | 0.02 / 0.26 |
| NKM order 2, never binding | -0.03 / -0.18 | 0.05 / 0.05 | 0.02 / 0.32 |
| nk_occ, `sig` 0.001 (binds 0-2%) | -0.8 / -0.03 | 1.7 (6.8) / 0.06 | 0.06 / 0.25 |

**Zero measurement error on a series.** `importance` stops with `needs measurement error on every observed series`;
`gaussian` returns a value. A default of `importance` would therefore have to fall back to `gaussian` in that case (and an
estimated ME standard deviation going to zero would change the method under the optimiser), or refuse a run that works now.

**Failures.** Only one kind: at one of the six other vectors in two NKM order 2 frequent datasets, both densities reject
the point (more than 5% of members without a solution; the integer programme reached its time limit).

### Reasons for the answer

- On nk_occ and NKM `importance` is at least as good in differences in all 36 cells, often three times better, and much
  better in level wherever the bound binds often.
- **bf is the exception**: on one of its three datasets (20% binding) `importance` is about twice as bad in differences as
  `gaussian` (8.2 against 3.8 with 1% ME, 3.5 against 2.0 with 5%), with arbiter seeds agreeing. The Gaussian error there
  is large but nearly the same at every vector, so it cancels; the `importance` error is not. Cause not established.
- It is 3 to 8 times slower everywhere, adds noise where the bound never binds (and breaks exactness on linear models), and
  is refused without measurement error.
- It remains wrong by 1 to 5 log points where the bound matters: the ensemble's update is still linear. For accuracy use
  `obc_filter='particle'`.

A default must hold on every model, and this one does not. `importance` stays a documented option.

## Finding: the particle filter's guide can give up silently

Found while building study 1: in the cell NKM, order 1, frequent binding, dataset 0, measurement error 1%, parameter
vector 4 (all nine parameters within 6% of the truth), four reference runs of 4,000 particles gave 1533.19, 1530.05,
1538.45 and 1537.63. At the other six vectors the seeds agree within 0.5.

**Cause (measured).** One period carries the spread (19, deep in a binding spell, output growth -6.5%). There the effective
sample size is 1 or 2 particles out of 4,000, because **no particle has a guide**: the search of `obc_pf._sides` starts
from the shocks that would explain the data *if the bound did not exist*, about 17 standard deviations on one direction,
and the news solver has no solution at that point (0 of 1,000 particles; at half that distance 976 of 1,000 solve). A
start without a solution is dropped for both sides of the bound, the proposal falls back to the shock distribution, and
the data lie 8 to 39 measurement-error standard deviations from the typical draw. So the filter turns into a bootstrap
filter in that period. It is not a tie between regimes, a missed mode or too little measurement error, and nothing is
reported: hardly any draw fails.

The estimate stays unbiased in the likelihood, but its variance is useless: the log likelihood is several points low on
average.

**The default and the usual remedies** (same parameter vector; `guide_theta4.py`):

| Setting | Particles x seeds | Mean | sd | Range | Smallest effective share |
|---|---|---|---|---|---|
| default | 1,000 x 10 | 1531.51 | 3.16 | 8.88 | 0.001 |
| default | 4,000 x 4 | 1532.08 | 2.77 | 6.69 | 0.0003 |
| `blind` 0.3 | 1,000 x 5 | 1531.33 | 4.03 | 9.55 | 0.001 |
| `defensive` 0.5 | 1,000 x 5 | 1530.95 | 2.76 | 6.95 | 0.001 |
| `iterations` 40 | 1,000 x 5 | 1531.29 | 2.77 | 6.53 | 0.001 |
| `dof` 3, `scale` 2 | 1,000 x 5 | 1532.26 | 4.64 | 10.35 | 0.001 |
| **start pulled back** | 1,000 x 10 | 1536.48 | 0.37 | 1.24 | 0.78 |
| **start pulled back** | 4,000 x 3 | 1536.42 | 0.15 | 0.28 | 0.80 |

**Fixed in pydyn** (commit 2a5e637, merged into this branch on 23 December): for the particles whose starting point has
no solution the search tries 0.5, 0.25 and 0 times `z0`; `ParticleResult.unguided` reports the weight of the particles
without a guide and the filter warns above one half; and (commit 6263814) the search under `lcp` no longer calls the
integer programme, which gave the same values 6 to 16 times faster where it was slow. The figures in the table above and
the scan below were measured **before** that change. The same search is likely to be in any port of this filter (inferred, not checked).

**Where else it happens** (`guide_scan.py`: 200 particles at every parameter vector of the NKM and bf cells): only at
vector 4 of the NKM cells with frequent binding, in all three datasets and at both orders, in 1 to 8 periods. Not in the
rare-binding cells and not in bf. Reference seeds more than 1 apart, so far: vector 4 of NKM frequent dataset 0, order 1
(range 8.4), order 2 (7.4) and with the `regime` formulation (2.1).

**What was redone.** The reference runs at the affected parameter vectors were discarded and recomputed with the
corrected filter, so study 1's tables use good references only. As a safeguard a parameter vector whose reference seeds
still differ by more than 1 log point is not scored (the tables give the number left out). All particle-filter fits of
study 2 made before the change (methods c and d) were discarded and run again; each fit now records the largest weight
without a guide over every point the optimiser tried.

## How to rerun

```
export PYTHONPATH=<repository>:<repository>/soak/recovery OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
soak/recovery/queue.sh            # everything; start one copy per free core; every driver skips what is already done
python soak/recovery/report.py    # tables and CSV files
```

`RECOVERY_SCRATCH` is where model files are preprocessed, `DYNARE_SRC` holds `bf.mod`. Raw results are JSON lines beside
the drivers (not tracked); `report.py` writes `study1.csv`, `study1_cells.csv` and `fits.csv`.

## State / next step

Running (23 Dec 2026): two copies of `queue.sh` (it locks each item, so they never do the same work), in this order:
recovery datasets 1-5, study 1, datasets 6-10, datasets 11-20 without the particle filters, gaps variant, starts from the
truth, second seeds, MCMC, datasets 11-20 with the particle filters. After a restart, start `queue.sh` again, once per core.

Timings: from dataset 4 of the low design onwards the two copies run side by side on a two-core machine, so seconds per
fit and per likelihood measured then may be somewhat higher than on an idle core.

Dataset k uses the same random numbers in the low and the high design (only the size of the risk-premium shock differs),
so the two designs are **not independent evidence**.
