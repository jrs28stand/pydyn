"""occbin-posterior-periodic-regimes: for a posterior draw whose OccBin smoother cycles, the bands of the binding regimes take
the regimes its smoothed path belongs to; with replicate_dynare_bugs the last ones tried, as Dynare does."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import results_est

DATA = Path(__file__).resolve().parent / "data" / "occbin_posterior_periodic"
BUG = "occbin-posterior-periodic-regimes"


@pytest.mark.parametrize("exact", [True, False])
def test_periodic_regimes(tmp_path, monkeypatch, exact):
    seen = []
    store = results_est.EstimationMixin._store_occbin_regimes

    def keep(self, smoothers, mcs):
        seen.append(smoothers)
        return store(self, smoothers, mcs)

    monkeypatch.setattr(results_est.EstimationMixin, "_store_occbin_regimes", keep)
    out = {}
    for replicate in (False, True):
        d = tmp_path / str(replicate)
        shutil.copytree(DATA, d)
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            res = pydyn.dynare(str(d / "p.mod"), quiet=True, replicate_dynare_bugs=replicate, octave_exact=exact)
        assert sum(BUG in str(w.message) for w in got) == 1
        out[replicate] = np.ravel(res.oo_["Smoother"]["Occbin_Regime"]["Mean"]["duration"])
        draws = seen[-1]
        assert all(r.occbin.warning_flag == 321 for r in draws)
        T = len(out[replicate])
        hist = [r.occbin.regime_history_iter[-1] if replicate else r.occbin.regime_history for r in draws]
        np.testing.assert_allclose(out[replicate], np.mean([[h[t][0][1][-1] - 1 for t in range(T)] for h in hist], axis=0))
        # the regimes used are those of the draw's own smoothed path: the bound holds exactly where they say it binds
        if not replicate:
            for r in draws:                              # var y pi r u g inot
                gap = np.abs(r.occbin.smoothed[:, 5] - r.occbin.smoothed[:, 2]) > 1e-8
                np.testing.assert_array_equal(gap[:T], [r.occbin.regime_history[t][0][0][0] == 1 for t in range(T)])
    assert np.any(out[False] != out[True])
