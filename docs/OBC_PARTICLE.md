# Particle filter with a regime-by-regime proposal (one constraint, news method, orders 1 and 2)

Code: `pydyn/obc_pf.py`. Trial status: see "State / next step".

## Diagnosis of the guided filter (`nk_occ.mod`, order 2 with the bound)

The state of this model is one number, so its likelihood is computed exactly by quadrature. Errors of the guided filter
(3,000 particles, up to -63 log points) sit in one or two periods, almost always where the bound STARTS to bind. There, two
Gauss-Newton steps from zero shocks leave the proposal of 11-50% of the particles more than 3 standard deviations from the
true mode; ten steps leave none. Several modes, degenerate ancestors and far-tail data are not the cause on this model.

## State / next step

Written 22 Dec 2026, 22:10. **Provisional GO.** Filter, estimation option `obc_filter='particle'` and tests
(`tests/test_obc_pf.py`, 10 pass) are in. Measured at order 2 with the bound, 20 seeds, 1,000 particles:

- `nk`, against the exact likelihood, 4 datasets (15-38% binding), ME 1%, 5%, 25%: seed sd 0.11-0.20, mean error at most
  0.10, smallest effective sample size 75% of the particles.
- NKM (`lcp`), 2 datasets that bind 4% and 7% of periods, ME 1% and 5%: seed sd 0.15-0.22, means within 0.06 of 8,000
  particles, which agree with 15,000 particles of the old guided filter to 0.2.
- No bias found: mean likelihood ratio to the exact value 1.007 (se 0.009) over 500 seeds.

Open before the decision is final: NKM with frequent binding, likelihood differences, the `regime` formulation, a third
model (`bf`), an observed policy rate, very small ME, MCMC smoke run, correcting `OBC_ENKF.md`, the full test selection.
Scripts and logs: `/home/claude/obc/pf_work/w` (queue `chain.sh`), not in the repository.
