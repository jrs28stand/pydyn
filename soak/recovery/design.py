"""Design of study 2 (parameter recovery, NKM at order 2 with the bound, lcp formulation)."""
import json

import numpy as np

from common import HERE, en, nkm_est, nkm_problem, nkm_truth, simulate

NAMES9 = ("varphip", "phipi", "phiy", "h", "rhos", "rhoi", "sigz", "sigs", "sigi")
FREE = ("phipi", "rhos", "sigs", "sigi")
#: multiple of the risk premium shock's standard deviation: the bound binds in about 5% / 25% of periods
SIGS_FACTOR = {"low": 1.0, "high": 2.2}
T = 120
ME_SHARE = 0.01


def truth(design):
    th = nkm_truth()
    th[7] *= SIGS_FACTOR[design]
    return th


def me_cov(design):
    """Measurement-error covariance: 1% of the variance of each observable in a simulation of 20,000 periods at the
    truth (kept in design.json, the same for every dataset and method)."""
    f = HERE / "design.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    if design not in d:
        e = nkm_est(obc_filter="enkf", obc_method="news", obc_order=2, obc_formulation="lcp")
        tr, Q, rows, ys = nkm_problem(e, truth(design))
        Y, B, _ = simulate(tr, rows, Q, 999, 20000)
        d[design] = dict(R=(ME_SHARE * Y.var(axis=1)).tolist(), binding=float(B.mean()), sd=Y.std(axis=1).tolist(),
                         sigs=float(truth(design)[7]))
        f.write_text(json.dumps(d, indent=1))
    return np.diag(d[design]["R"])
