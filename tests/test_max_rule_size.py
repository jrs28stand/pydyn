# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""options_.occbin.*.max_rule_size: a regime guess whose decision rules explode is a failed evaluation (pydyn's; Inf: as Dynare)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.occbin import Occbin, OccbinExplosionError
from pydyn.occbin_estimation import OccbinEstimation

MOD = Path(__file__).parent / "data" / "absorbing_bound.mod"
SHOCK = np.array([[-0.22, 0.0]])


def _model(folder, scale=1, extra="", **kw):
    text = f"@#define SCALE = {scale}\n" + MOD.read_text() + extra
    (folder / "m.mod").write_text(text)
    m = pydyn.Model(pydyn.run_preprocessor(folder / "m.mod"))
    for k, v in kw.items():
        setattr(m, k, v)
    return m


@pytest.fixture(params=["compiled", "python", "octave"])
def way(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", "0")
    if request.param == "octave":
        from pydyn import reflapack
        monkeypatch.setattr(reflapack, "regroup", lambda: False)
    return request.param


def test_simulation(tmp_path, way):
    ob = Occbin(_model(tmp_path))
    with pytest.raises(OccbinExplosionError, match=r"explode \(error 314\).*7[23] periods the rule of [xz].*max_rule_size") as e:
        ob.simulate(SHOCK, periods=30)
    assert e.value.error_flag == 314 and e.value.period == 1
    free = ob.simulate(SHOCK, periods=30, max_rule_size=np.inf)
    assert free.regime_history[0] == [([1, 0], [1, 83])] and free.piecewise.min() < -1e7
    with pytest.raises(OccbinExplosionError):               # again with the limit, after the rules have been kept without one
        ob.simulate(SHOCK, periods=30, max_rule_size=1e10)
    small = ob.simulate(0.5 * SHOCK, periods=30)            # nothing changes where nothing explodes
    assert np.array_equal(small.piecewise, ob.simulate(0.5 * SHOCK, periods=30, max_rule_size=np.inf).piecewise)
    with pytest.raises(OccbinExplosionError):               # a lower limit
        ob.simulate(2 * SHOCK * 0.5, periods=30, max_rule_size=50)
    with pytest.raises(ValueError, match="max_rule_size"):
        ob.simulate(SHOCK, max_rule_size=-1)


def test_dynare_has_no_limit(tmp_path, way):
    ob = Occbin(_model(tmp_path, _replicate_dynare_bugs=True))
    assert ob.rule_limit is None and ob.simulate(SHOCK, periods=30).regime_history[0] == [([1, 0], [1, 83])]


def test_the_limit_grows_with_the_units(tmp_path, way):
    """z in units a hundred million times smaller: its ordinary rule has entries of 1e8 and more, and the same guesses are accepted."""
    a, b = Occbin(_model(tmp_path)), Occbin(_model(tmp_path, scale=100000000))
    assert np.abs(b.Q).max() > 1e8 and b.rule_limit.max() > 1e18 and b.rule_limit.min() < 1e11
    kw = dict(periods=30, max_check_ahead_periods=200)
    for ob in (a, b):
        with pytest.raises(OccbinExplosionError):
            ob.simulate(2 * SHOCK, **kw)
    ra, rb = (ob.simulate(0.85 * SHOCK, **kw) for ob in (a, b))
    assert ra.regime_history[0][0][1][-1] > 50
    assert ra.regime_history == rb.regime_history


def test_option_of_the_mod_file(tmp_path):
    ob = Occbin(_model(tmp_path, extra="options_.occbin.simul.max_rule_size = Inf;\n"))
    assert ob.max_rule_size == np.inf and ob.simulate(SHOCK, periods=30).piecewise.min() < -1e7
    with pytest.raises(OccbinExplosionError):               # occbin.irf and occbin.forecast go through the same solver
        Occbin(_model(tmp_path)).irf_occbin(periods=100, shocksize=[0.22, 0.01], exo_names=["eg", "er"], shocksigns=["neg"], maxit=100)


def _data(m, n=12):
    out = np.zeros((n, 2))
    out[:, 0], out[:, 1] = -0.1, 0.0
    out[5:, 0], out[5:, 1] = -1e8, -0.25                    # what the exploding path predicts
    return dict(zip(m.varobs, out.T))


@pytest.mark.parametrize("ivf", [False, True])
def test_estimation(tmp_path, way, ivf):
    m = _model(tmp_path)
    kw = {"likelihood.inversion_filter": ivf}
    d = {v: x for v, x in _data(m).items()}
    e = OccbinEstimation(m, data=d, occbin=kw)
    with pytest.warns(UserWarning, match="rejected because the decision rules.*max_rule_size") as w:
        assert e.log_likelihood(e.x0) == -np.inf
    assert sum("max_rule_size" in str(x.message) for x in w) == 1
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*max_rule_size")
        with pytest.raises(Exception, match="max_rule_size"):
            e.run_filter(e.x0)
    with pytest.raises(ValueError, match="max_rule_size"):
        OccbinEstimation(m, data=d, occbin={"likelihood.max_rule_size": "big"})
    e = OccbinEstimation(m, data=d, occbin=dict(kw, **{"likelihood.max_rule_size": np.inf}))
    try:
        e.run_filter(e.x0)
    except Exception as exc:                                # noqa: BLE001 - whatever OccBin makes of it, but not this
        assert "314" not in str(exc) and "max_rule_size" not in str(exc)


def test_estimation_in_a_mod_file(tmp_path):
    line = "options_.occbin.likelihood.max_rule_size = 1e12;\noptions_.occbin.smoother.max_rule_size = Inf;\n"
    m = _model(tmp_path, extra=line)
    e = OccbinEstimation(m, data=_data(m))
    assert e.occbin_options["likelihood.max_rule_size"] == 1e12 and e.occbin_options["smoother.max_rule_size"] == np.inf


def test_pydyn_dynare(tmp_path):
    """The option in a file run by pydyn.dynare(): occbin_solver."""
    shocks = "shocks(surprise);\nvar eg; periods 1; values -0.22;\nend;\noccbin_setup(simul_periods=30);\n"
    text = MOD.read_text()
    (tmp_path / "a.mod").write_text(text + shocks + "options_.occbin.simul.max_rule_size = Inf;\noccbin_solver;\nlow = min(oo_.occbin.simul.piecewise(:,1));\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(str(tmp_path / "a.mod"))
        assert float(np.min(r.oo_["occbin"]["simul"]["piecewise"])) < -1e7
        (tmp_path / "b.mod").write_text(text + shocks + "occbin_solver;\n")
        with pytest.raises(pydyn.ResultsError, match="explode.*max_rule_size"):
            pydyn.dynare(str(tmp_path / "b.mod"))
