"""OccBin piecewise Kalman filter with heteroskedastic_filter: the linear periods before first_period_occbin_update take the next
period's shock covariance, the bound of likelihood_base_value takes each period's (missing_observations_kalman_filter.m), and the
loss-function regime guess (findmin.m) takes this period's shocks.  Numbers: Dynare 7.2 under Octave 8.4 (evaluate_likelihood at
stderr e_u = 0.01, plain and with options_.likelihood_base_value = 1e8)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.occbin_estimation import OccbinEstimation

DATA = Path(__file__).resolve().parent / "data" / "jfix2_het"
pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.mark.parametrize("name, full, bound", [
    ("h1", -5816.753188789177, 1066.372695459579),      # first_period_occbin_update = 30 (pydyn gave -5816.014)
    ("h3", -10767.589105507, 1109.8058040973328),       # a shock switched off for some periods, loss-function guesses
])
def test_likelihood_and_early_stop(tmp_path, name, full, bound):
    for f in ("simdata.mat", f"{name}.mod"):
        shutil.copy(DATA / f, tmp_path)
    est = OccbinEstimation(pydyn.Model(pydyn.run_preprocessor(tmp_path / f"{name}.mod")))
    np.testing.assert_allclose(est.log_likelihood([0.01]), full, rtol=1e-9)
    # rejection_log_posterior stops early, with Dynare's upper bound
    np.testing.assert_allclose(est.rejection_log_posterior([0.01], 1e8), bound, rtol=1e-9)
    np.testing.assert_allclose(est.rejection_log_posterior([0.01], full - 1.0), full, rtol=1e-9)
