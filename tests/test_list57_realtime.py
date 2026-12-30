"""realtime_shock_decomposition with forecast_params (Dynare 7.2 stops; pydyn runs), forward and backward models."""
import warnings

import numpy as np
import pytest

import pydyn

FORWARD = ("z = 0.5*z(+1) + y;\n", " z")


def mod(tmp_path, fp=None, forward=True, line=""):
    rng = np.random.default_rng(1)
    y = x = 0.0
    Y, X = [], []
    for _ in range(30):
        y = 0.8 * y + 0.5 * rng.standard_normal()
        x = 0.5 * x + 0.3 * y + 0.5 * rng.standard_normal()
        Y.append(y)
        X.append(x)
    (tmp_path / "d.m").write_text("y=[%s];\nx=[%s];\n" % tuple(" ".join("%.6f" % v for v in s) for s in (Y, X)))
    eq, z = FORWARD if forward else ("", "")
    text = f"""var y x{z}; varexo e u; parameters a b c;
a=0.8; b=0.5; c=0.3;
model(linear);
y = a*y(-1) + e;
x = b*x(-1) + c*y(-1) + u;
{eq}end;
shocks; var e; stderr 0.5; var u; stderr 0.5; end;
varobs y x;
options_.parameter_set = 'calibration';
"""
    if fp is not None:
        text += "options_.shock_decomp.forecast_params = [%s];\n" % ";".join(map(str, fp))
    text += line
    text += "calib_smoother(datafile=d);\nrealtime_shock_decomposition(forecast=3, nobs=30, save_realtime=[20], presample=4);\n"
    (tmp_path / "m.mod").write_text(text)
    return str(tmp_path / "m.mod")


def run(path, rep=False):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(path, nograph=True, replicate_dynare_bugs=rep)
    ids = [str(x.message).rsplit("#dynare-bug-", 1)[1].rstrip(".") for x in w if issubclass(x.category, pydyn.DynareBugWarning)]
    return res, ids


def pool(res, field="realtime_forecast_shock_decomposition"):
    return np.asarray(res.oo_[field]["pool"], float)


@pytest.mark.parametrize("forward", [True, False])
def test_forecast_params(tmp_path, forward):
    base, ids = run(mod(tmp_path, forward=forward))
    assert ids == []
    same, _ = run(mod(tmp_path, [0.8, 0.5, 0.3], forward=forward))
    np.testing.assert_allclose(pool(same), pool(base), atol=1e-12)
    other, ids = run(mod(tmp_path, [0.5, 0.5, 0.3], forward=forward))
    want = ["realtime-decomp-forecast-params"] if forward else ["realtime-decomp-backward-model", "realtime-decomp-forecast-params"]
    assert ids == want
    # one step ahead from the last vintage: y (first variable) decays with a of forecast_params
    last = np.asarray(other.oo_["realtime_shock_decomposition"]["pool"], float)[0, -1]
    np.testing.assert_allclose(last[30:33], 0.5 * last[29:32], rtol=1e-12)
    np.testing.assert_allclose(last[:30], np.asarray(base.oo_["realtime_shock_decomposition"]["pool"], float)[0, -1, :30])


@pytest.mark.parametrize("forward, line, message", [
    (True, "", "matrix cannot be indexed with"),
    (False, "check;\n", "nonconformant arguments"),
    (False, "options_.qz_criterium = 0.999999;\n", "matrix cannot be indexed with"),
])
def test_forecast_params_stops_as_dynare(tmp_path, forward, line, message):
    with pytest.raises(Exception, match=message):
        run(mod(tmp_path, [0.5, 0.5, 0.3], forward, line), rep=True)
