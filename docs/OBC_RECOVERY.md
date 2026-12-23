# Filters for models with a bound: tests on simulated data

Two studies, both on data simulated by pydyn itself, so the truth is known.

1. Should `obc_enkf_density='importance'` be the ensemble filter's default near a bound?
2. Does maximum likelihood with each filter find the parameters, and what goes wrong when the bound or the second-order
   terms are ignored?

Drivers and result files: `soak/recovery/`.

## How to rerun

```
export PYTHONPATH=<repository>:<repository>/soak/recovery OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
soak/recovery/queue.sh            # everything, one process; every driver skips what is already done
python soak/recovery/report.py    # tables and CSV files
```

`RECOVERY_SCRATCH` is where model files are preprocessed, `DYNARE_SRC` holds `bf.mod`. Raw results are JSON lines beside
the drivers (not tracked); `report.py` writes `study1.csv`, `study1_cells.csv` and `fits.csv`.

## State / next step

Running (23 Dec 2026): `queue.sh`, in this order: recovery datasets 1-5, study 1, datasets 6-10, gaps variant, starts from
the truth and second seeds, datasets 11-20, MCMC. After a restart, start `queue.sh` again.
