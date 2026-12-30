"""loglinear-varexo-det-levels: with loglinear and varexo_det, Dynare 7.2 leaves ghud in levels and, after estimation, forecasts around the
steady state in levels while the smoothed state is in logs.  The corrected numbers are those of the same model written in logs by hand
(its first-order rules are the loglinear ones, exactly); the reproduced ones are Octave's."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).parent / "data" / "jfix2_fcdet"
ID = "loglinear-varexo-det-levels"
# oo_.forecast.Mean of Octave (Dynare 7.2)
OCTAVE_Y = [0.96891414, 1.19513131, 1.35610505, 1.48488404, 1.58790723, 1.67032579]
OCTAVE_X = [2.05698653, 2.25812256, 2.39903138, 2.5192251, 2.61538008, 2.69230407]
# m1.mod with ly = log(y), lx = log(x) as the variables
BY_HAND = """var ly lx; varexo e; varexo_det z; parameters rho ybar; rho=0.8; ybar=2;
model;
ly = (1-rho)*log(ybar) + rho*ly(-1) + e + 0.1*(z-1);
lx = log(exp(ly) + exp(ly(+1))*0.5);
end;
initval; ly=log(2); lx=log(3); z=1; end;
steady;
shocks; var e; stderr 0.02; var z; periods 1:2; values 1.1; end;
"""


def run(folder, text, replicate=False):
    folder.mkdir(exist_ok=True)
    shutil.copy(DATA / "d.m", folder)
    d = (DATA / "d.m").read_text()
    values = np.log(np.array(d[d.index("[") + 1:d.index("]")].split(), float))          # loglinear takes the logs of the data
    (folder / "dl.m").write_text("ly=[" + " ".join(repr(float(v)) for v in values) + "];\n")
    (folder / "m.mod").write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(folder / "m.mod"), replicate_dynare_bugs=replicate)
    return r, [x for x in w if issubclass(x.category, pydyn.DynareBugWarning) and ID in str(x.message)]


def test_reproduced_is_dynare(tmp_path):
    r, w = run(tmp_path / "a", (DATA / "m1.mod").read_text(), True)
    np.testing.assert_allclose(r.oo_["forecast"]["Mean"]["y"].ravel(), OCTAVE_Y, atol=1e-7)
    np.testing.assert_allclose(r.oo_["forecast"]["Mean"]["x"].ravel(), OCTAVE_X, atol=1e-7)
    assert len(w) == 1


def test_forecast_after_estimation_is_that_of_the_model_in_logs(tmp_path):
    r, w = run(tmp_path / "a", (DATA / "m1.mod").read_text())
    hand = (BY_HAND + "estimated_params; stderr e, 0.02, 0.001, 1, inv_gamma_pdf, 0.02, inf; end;\nvarobs ly;\n"
            "estimation(datafile='dl.m', mode_compute=0, forecast=6, smoother, nograph) ly lx;\n")
    h, w2 = run(tmp_path / "b", hand)
    for a, b in (("y", "ly"), ("x", "lx")):
        np.testing.assert_allclose(r.oo_["forecast"]["Mean"][a], h.oo_["forecast"]["Mean"][b], rtol=1e-10)
    np.testing.assert_allclose(r.oo_["dr"]["ghud"].items[0], h.oo_["dr"]["ghud"].items[0], rtol=1e-12)
    assert len(w) == 1 and not w2


@pytest.mark.parametrize("replicate", [False, True])
def test_stoch_simul_and_forecast(tmp_path, replicate):
    m1 = (DATA / "m1.mod").read_text()
    text = m1[:m1.index("estimated_params;")] + "stoch_simul(order=1, loglinear, irf=0, nograph);\nforecast(periods=6, nograph);\n"
    r, w = run(tmp_path / "a", text, replicate)
    h, _ = run(tmp_path / "b", BY_HAND + "stoch_simul(order=1, irf=0, nograph);\nforecast(periods=6, nograph);\n")
    got, want = r.oo_["dr"]["ghud"].items[0], h.oo_["dr"]["ghud"].items[0]
    assert len(w) == 1
    mean = [(r.oo_["forecast"]["Mean"][a], h.oo_["forecast"]["Mean"][b]) for a, b in (("y", "ly"), ("x", "lx"))]
    if replicate:
        ys = np.array([2.0, 3.0])[np.ravel(r.oo_["dr"]["order_var"]).astype(int) - 1]
        np.testing.assert_allclose(got, want * ys[:, None], rtol=1e-12)           # in levels
        assert max(np.abs(a - b).max() for a, b in mean) > 0.01
    else:
        np.testing.assert_allclose(got, want, rtol=1e-12)
        for a, b in mean:
            np.testing.assert_allclose(a, b, rtol=1e-10)
