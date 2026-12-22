# Particle filter with a regime-by-regime proposal (one constraint, news method, orders 1 and 2)

Code: `pydyn/obc_pf.py`. Trial status: see "State / next step".

## Diagnosis of the guided filter (`nk_occ.mod`, order 2 with the bound)

The state of this model is one number, so its likelihood is computed exactly by quadrature. Errors of the guided filter
(3,000 particles, up to -63 log points) sit in one or two periods, almost always where the bound STARTS to bind. There, two
Gauss-Newton steps from zero shocks leave the proposal of 11-50% of the particles more than 3 standard deviations from the
true mode; ten steps leave none. Several modes, degenerate ancestors and far-tail data are not the cause on this model.

## State / next step

- Filter written; `nk` errors about 0.15 at 1,000 particles against the exact value. Next: NKM, all checks, go / no-go.
