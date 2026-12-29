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


def test_guess_regime_reaches_the_filter(tmp_path, monkeypatch):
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
