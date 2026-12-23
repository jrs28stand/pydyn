# Filters for models with a bound: tests on simulated data

Two studies, both on data simulated by pydyn itself, so the truth is known.

1. Should `obc_enkf_density='importance'` be the ensemble filter's default near a bound?
2. Does maximum likelihood with each filter find the parameters, and what goes wrong when the bound or the second-order
   terms are ignored?

Drivers and result files: `soak/recovery/`.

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

**Proposed change (not made).** In `pydyn/obc_pf.py`, `_sides`, straight after `E0 = ev(np.arange(R), z0)`: for the
particles whose starting point has no solution, try 0.5, 0.25 and 0 times `z0` (the code is in `soak/recovery/guide.py`,
which applies it to a copy of the module). Particles whose start solves are untouched, so results elsewhere do not change.
Also worth adding: `ParticleResult` should report the share of particles without a guide, and `run` should warn when it is
large. The same search is likely to be in any port of this filter (inferred, not checked).

**Where else it happens** (`guide_scan.py`: 200 particles at every parameter vector of the NKM and bf cells): only at
vector 4 of the NKM cells with frequent binding, in all three datasets and at both orders, in 1 to 8 periods. Not in the
rare-binding cells and not in bf. Reference seeds more than 1 apart, so far: vector 4 of NKM frequent dataset 0, order 1
(range 8.4), order 2 (7.4) and with the `regime` formulation (2.1).

**How study 1's tables treat it.** A parameter vector whose reference seeds differ by more than 1 log point is **not
scored**: the arbiter there is no arbiter, and a median of paired differences would hide that. The tables say how many
vectors are left out and also give the figures with all seven (mean of the seeds) and with the remedied filter as
reference at those vectors (`guide_ref.py`).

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
