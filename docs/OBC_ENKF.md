# Ensemble Kalman filter (OBC and second-order models)

Work in progress.

## State / next step
- Done: core filter/smoother/particle filter (`pydyn/enkf.py`), glue (`pydyn/enkf_estimation.py`), `OccbinEstimation(obc_filter='enkf')`.
- Checks 1 (linear) and 2 (econsieve) pass (scripts to be turned into tests/test_enkf.py).
- Next: NonlinearEstimation glue, checks 3-6, docs.
