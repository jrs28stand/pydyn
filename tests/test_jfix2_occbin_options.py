"""options_.occbin.filter.guess_regime, the initial regimes (init_regime_history, init_binding_indicator of likelihood and smoother),
smoother.linear_smoother and smoother.store_results were accepted and ignored.  Numbers: Dynare 7.2 under Octave 8.4."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import occbin_filter
from pydyn.occbin_estimation import OccbinEstimation

DATA = Path(__file__).resolve().parent / "data" / "jfix2_options"
pytestmark = pytest.mark.filterwarnings("ignore")


def _copy(tmp_path, name):
    for f in ("simdata.mat", f"{name}.mod"):
        shutil.copy(DATA / f, tmp_path)
    return tmp_path / f"{name}.mod"


@pytest.mark.parametrize("name", ["g0", "g1", "g2", "g3", "g4"])
def test_matches_dynare(tmp_path, name):
    ref = np.load(DATA / "octave.npz")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(str(_copy(tmp_path, name)), quiet=True, octave_exact=True, replicate_dynare_bugs=True)
    occ = res.oo_["occbin"]
    assert ("linear_smoother" in occ) == bool(ref[name + "/linear"])
    assert ("etahat" in occ["smoother"]) == bool(ref[name + "/stored"])
    grid = occ["smoother"]["realtime_regime_history"]
    np.testing.assert_array_equal([np.size(e["regime"]) for e in grid.elems], ref[name + "/realtime"])
    for key, value in (("e_u", res.oo_["SmoothedShocks"]["e_u"]), ("y", res.oo_["SmoothedVariables"]["y"])):
        np.testing.assert_allclose(np.ravel(value), ref[f"{name}/{key}"], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(OccbinEstimation(pydyn.Model(pydyn.run_preprocessor(tmp_path / f"{name}.mod"))).log_likelihood([0.01]),
                               ref[name + "/ll"], rtol=1e-9)


def test_history_and_binding_indicator_together(tmp_path):
    """init_regime_history and init_binding_indicator both given, to the likelihood and to the smoother (which prepends the first period of the
    history before check_regimes.m applies row t+1 of the indicator to period t).  Smoother numbers: Dynare 7.2 under Octave 8.4; the
    log likelihood Dynare prints for this case is -6086.1607."""
    ref = np.load(DATA / "both.npz")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(str(_copy(tmp_path, "g5")), quiet=True, octave_exact=True, replicate_dynare_bugs=True)
    occ = res.oo_["occbin"]["smoother"]
    np.testing.assert_array_equal([np.size(e["regime"]) for e in occ["realtime_regime_history"].elems], ref["realtime"])
    np.testing.assert_array_equal(np.concatenate([np.ravel(e["regimestart"]) for e in occ["regime_history"].elems]), ref["regimes"])
    np.testing.assert_allclose(np.ravel(res.oo_["SmoothedShocks"]["e_u"]), ref["e_u"], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(np.ravel(res.oo_["SmoothedVariables"]["y"]), ref["y"], rtol=1e-7, atol=1e-10)
    model = pydyn.Model(pydyn.run_preprocessor(tmp_path / "g5.mod"))
    start = [{"regime": [1, 0], "regimestart": [1, 2 + t % 4]} if t % 3 == 0 else {"regime": [0, 1, 0], "regimestart": [1, 2, 4]} if t == 4
             else {"regime": 0, "regimestart": 1} for t in range(1, 151)]
    bi = np.zeros(150, bool)
    bi[[1, 2, 4, 7, 8, 11]] = True
    est = OccbinEstimation(model, occbin={"likelihood.init_regime_history": start, "likelihood.init_binding_indicator": bi,
                                          "likelihood.first_period_occbin_update": 12})
    assert est.log_likelihood([0.01]) == pytest.approx(float(ref["ll"]), rel=1e-9)


def test_guess_regime_reaches_the_filter(tmp_path, monkeypatch):
    """(The compiled code takes the option too, tests/test_filter_routes.py: here the Python code runs.)"""
    monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", "0")
    seen = []
    algo = occbin_filter._algo

    def spy(ctx, step, regimes0=None, guess_regime=False):
        seen.append((regimes0 is None, guess_regime))
        return algo(ctx, step, regimes0, guess_regime)

    monkeypatch.setattr(occbin_filter, "_algo", spy)
    model = pydyn.Model(pydyn.run_preprocessor(_copy(tmp_path, "g0")))
    OccbinEstimation(model, occbin={"filter.guess_regime": True}).log_likelihood([0.01])
    assert seen and all(guess for first, guess in seen if first)


def test_short_history_refused(tmp_path):
    model = pydyn.Model(pydyn.run_preprocessor(_copy(tmp_path, "g0")))
    history = [{"regime": 0, "regimestart": 1}] * 3
    est = OccbinEstimation(model, occbin={"likelihood.init_regime_history": history, "likelihood.first_period_occbin_update": 5})
    with pytest.raises(ValueError, match="initial regimes cover 3 periods"):
        est.log_likelihood([0.01])


def test_smoother_takes_the_binding_indicator(tmp_path):
    """occbin-smoother-binding-indicator: by default the smoother starts from init_binding_indicator as the likelihood does.  The same
    start given as a regime history (to which the smoother prepends its first period) gives the same numbers."""
    bi = "bi = zeros(8, 1); bi(2:8) = 1;"
    text = (DATA / "g3.mod").read_text()
    a = text.index("bi=") if "bi=" in text else text.index("bi =")
    b = text.index("options_.occbin.likelihood.first_period_occbin_update", a)
    text = text[:a] + bi + "\n" + text[b:]
    # check_regimes.m: period t is bound (from the start, one period long) where row t+1 of the indicator is 1
    history = ("h = struct('regime', {}, 'regimestart', {}); for t = 1:6, h(t).regime = [1 0]; h(t).regimestart = [1 2]; end\n"
               "options_.occbin.smoother.init_regime_history=h;")
    cases = {"bi": text, "history": text.replace("options_.occbin.smoother.init_binding_indicator=bi;", history), "none":
             text.replace("options_.occbin.smoother.init_binding_indicator=bi;", "")}
    shocks, warned = {}, {}          # the real-time regimes of the first periods
    for key, mod in cases.items():
        for rep in (False, True):
            if rep and key == "history":
                continue
            d = tmp_path / f"{key}{rep}"
            d.mkdir()
            shutil.copy(DATA / "simdata.mat", d)
            (d / "m.mod").write_text(mod)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                res = pydyn.dynare(str(d / "m.mod"), quiet=True, replicate_dynare_bugs=rep)
            grid = res.oo_["occbin"]["smoother"]["realtime_regime_history"]
            shocks[key, rep] = [(np.ravel(e["regime"]).tolist(), np.ravel(e["regimestart"]).tolist()) for e in grid.elems][:12]
            warned[key, rep] = sum("occbin-smoother-binding-indicator" in str(x.message) for x in w)
    assert shocks["bi", False] == shocks["history", False]
    assert shocks["bi", True] == shocks["none", True]                              # Dynare: the indicator has no effect
    assert shocks["bi", False] != shocks["bi", True]
    assert warned == {("bi", False): 1, ("bi", True): 1, ("history", False): 0, ("none", False): 0, ("none", True): 0}
