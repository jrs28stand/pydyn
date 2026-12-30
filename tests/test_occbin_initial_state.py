# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""filter_initial_state with an OccBin model: every filter starts from the state of the block (Dynare bug
``occbin-initial-state-moved-twice``; Dynare's numbers from Octave 8.4 in tests/data/occbin_initial_state)."""
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn.occbin_estimation import OccbinEstimation

DATA = Path(__file__).parent / "data" / "occbin_initial_state"
Y = loadmat(DATA / "fisdat.mat")["y"][:, 0]
OCTAVE = json.loads((DATA / "octave.json").read_text())


def _model(folder, name, lim=None, replicate=False):
    text = (DATA / f"fis_{name}.mod").read_text()
    if lim is not None:
        text = text.replace("lim=100;", f"lim={lim};")
    (folder / "m.mod").write_text(text)
    shutil.copy(DATA / "fisdat.mat", folder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(folder / "m.mod"))
    m._replicate_dynare_bugs = replicate
    return m


def _est(m, y=Y, me=0.0, **kw):
    e = OccbinEstimation(m, data={"y": np.array(y)}, **kw)
    if me:
        cov = e.covariances
        e.covariances = lambda t: (cov(t)[0], np.array([[me]]))
    return e


def _exact(a0, y=Y, me=0.16, known=False):
    """The log likelihood of x = 0.9 x(-1) + e, y = x + u, by the scalar Kalman filter; ``known``: x(0) is known exactly."""
    m, P, L = 0.9 * a0, 0.25 if known else 0.25 / 0.19, 0.0
    for t in y:
        if np.isfinite(t):
            S, e = P + me, t - m
            L -= 0.5 * (np.log(2 * np.pi * S) + e * e / S)
            m, P = m + P / S * e, P - P * P / S
        m, P = 0.9 * m, 0.81 * P + 0.25
    return L


@pytest.mark.parametrize("first_update", [1, 3])
def test_piecewise_kalman_filter(tmp_path, first_update):
    opt = dict(occbin={"likelihood.first_period_occbin_update": first_update})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert _est(_model(tmp_path, "pkf"), **opt).log_likelihood([0.9]) == pytest.approx(_exact(3.0), abs=1e-10)
    assert any("one period too far" in str(x.message) for x in w) == (first_update == 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dynare = _est(_model(tmp_path, "pkf", replicate=True), **opt).log_likelihood([0.9])
    assert dynare == pytest.approx(_exact(2.7 if first_update == 1 else 3.0), abs=1e-10)


def test_inversion_filter(tmp_path):
    exact = _exact(3.0, me=0.0, known=True)
    for kw in ({}, {"obc_method": "news"}):
        e = _est(_model(tmp_path, "ivf"), **kw)
        assert e.log_likelihood([0.9]) == pytest.approx(exact, abs=1e-8)
    assert e.smoother([0.9]).smoothed0[0] == 3.0
    with pytest.warns(UserWarning, match="filter_initial_state has no effect with the inversion filter"):
        v = _est(_model(tmp_path, "ivf", replicate=True)).log_likelihood([0.9])
    assert v == pytest.approx(_exact(0.0, me=0.0, known=True), abs=1e-8)


GAPS = np.where(np.arange(len(Y)) < 2, np.nan, Y)


@pytest.mark.parametrize("y", [Y, GAPS], ids=["complete", "first two missing"])
@pytest.mark.parametrize("kw", [dict(obc_filter="enkf", obc_enkf_members=2000), dict(obc_filter="enkf", obc_method="occbin", obc_enkf_members=300),
                                dict(obc_filter="enkf", obc_enkf_density="importance", obc_enkf_members=2000), dict(obc_filter="particle", obc_pf_particles=20000),
                                dict(obc_filter="particle", obc_pf_particles=20000, obc_pf_guided_start=False)], ids=lambda k: "-".join(map(str, k.values())))
@pytest.mark.filterwarnings("ignore")
def test_pydyns_own_filters(tmp_path, kw, y):
    e = _est(_model(tmp_path, "ivf"), y, 0.16, **{"obc_method": "news", **kw})
    assert e.log_likelihood([0.9]) == pytest.approx(_exact(3.0, y), abs=0.12)


@pytest.mark.filterwarnings("ignore")
def test_particle_and_kalman_filter_agree_where_the_bound_binds(tmp_path):
    a = _est(_model(tmp_path, "pkfb")).log_likelihood([0.9])
    b = _est(_model(tmp_path, "ivf", lim=1.5), Y, 0.16, obc_filter="particle", obc_method="news", obc_pf_particles=20000).log_likelihood([0.9])
    assert b == pytest.approx(a, abs=0.15)


@pytest.mark.filterwarnings("ignore")
def test_smoothers_and_burnin(tmp_path):
    m = _model(tmp_path, "pkf")
    s = _est(m).smoother([0.9])
    k = _est(m, obc_filter="enkf", obc_method="news", obc_enkf_members=2000).smoother([0.9])
    assert np.allclose(k.smoothed0, s.smoothed0, atol=0.03) and np.allclose(k.smoothed[:, 0], s.smoothed[:, 0], atol=0.03)
    assert np.allclose(s.linear_smoothed[:, 0], s.smoothed[:, 0], atol=1e-8)          # the bound is never reached
    with pytest.raises(pydyn.estimation.EstimationError, match="burnin with a filter_initial_state"):
        _est(m, obc_filter="enkf", obc_method="news", obc_enkf_burnin=5).log_likelihood([0.9])


@pytest.mark.parametrize("name", ["pkf", "pkfb", "ivf", "pkf3", "pkfh", "ppfs"])
@pytest.mark.filterwarnings("ignore")
def test_against_dynare(tmp_path, name):
    """Estimation and smoother with Dynare's behaviour reproduced: Dynare 7.2 under Octave."""
    shutil.copy(DATA / "fisdat.mat", tmp_path)
    shutil.copy(DATA / f"fis_{name}.mod", tmp_path)
    oo = pydyn.dynare(tmp_path / f"fis_{name}.mod", nosave=True, replicate_dynare_bugs=True, octave_exact=True).oo_
    ref = OCTAVE[name]
    assert np.ravel(oo["SmoothedVariables"]["x"]) == pytest.approx(ref["x"], rel=2e-6)
    if "rho" in ref:
        opt = oo["posterior"]["optimization"]
        assert float(np.ravel(opt["mode"])[0]) == pytest.approx(ref["rho"], rel=1e-6)
        assert float(np.ravel(opt["log_density"])[0]) == pytest.approx(ref["log_density"], rel=1e-7)
