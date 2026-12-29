"""estimation(loglinear, forecast=) with varexo_det: simult_varexo_det.m forecasts around the steady state in levels
while the smoothed state is in logs (suspected Dynare bug: pydyn gives Dynare's numbers and says so)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
import pydyn.forecast

DATA = Path(__file__).parent / "data" / "jfix2_fcdet"
KEY = "forecast_exo_det_loglinear_levels"
# oo_.forecast.Mean of Octave (Dynare 7.2)
OCTAVE_Y = [0.96891414, 1.19513131, 1.35610505, 1.48488404, 1.58790723, 1.67032579]
OCTAVE_X = [2.05698653, 2.25812256, 2.39903138, 2.5192251, 2.61538008, 2.69230407]


def run(tmp_path, replicate):
    for f in ("m1.mod", "d.m"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(tmp_path / "m1.mod"), replicate_dynare_bugs=replicate)
    return r, [x for x in w if "simult_varexo_det.m" in str(x.message)]


@pytest.mark.parametrize("replicate", [True, False])
def test_dynare_numbers_with_a_warning(tmp_path, replicate):
    r, w = run(tmp_path, replicate)
    mean = r.oo_["forecast"]["Mean"]
    np.testing.assert_allclose(mean["y"].ravel(), OCTAVE_Y, atol=1e-7)
    np.testing.assert_allclose(mean["x"].ravel(), OCTAVE_X, atol=1e-7)
    assert len(w) == 1


def test_key_removed_gives_the_forecast_in_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(pydyn.forecast, "AS_DYNARE", pydyn.forecast.AS_DYNARE - {KEY})
    r, w = run(tmp_path, False)
    y = r.oo_["forecast"]["Mean"]["y"].ravel()
    # log y(t) - log 2 = 0.8 (log y(t-1) - log 2) + 0.1 (z(t) - 1), z = 1.1 in the first two periods
    dev, want = r.oo_["SmoothedVariables"]["y"].ravel()[-1] - np.log(2), []
    for t in range(6):
        dev = 0.8 * dev + (0.01 if t < 2 else 0.0)
        want.append(np.log(2) + dev)
    np.testing.assert_allclose(y, want, rtol=1e-10)
    assert not w
