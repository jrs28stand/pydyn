"""``occbin.posterior_importance_sampling`` and ``options_.occbin.likelihood.status = false`` against Dynare 7.2 under Octave 8.4
(tests/data/occbin_is: a zero lower bound, a linear Metropolis-Hastings run reweighted by the piecewise Kalman filter)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "occbin_is"
pytestmark = pytest.mark.filterwarnings("ignore")


def run(tmp_path, source):
    shutil.copy(DATA / "simdata.mat", tmp_path)
    (tmp_path / "is.mod").write_text(source)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / "is.mod"), quiet=False, octave_exact=True, replicate_dynare_bugs=True)


def test_matches_dynare(tmp_path, capsys):
    res = run(tmp_path, (DATA / "is.mod").read_text())
    ref = np.load(DATA / "octave.npz")
    assert "occbin.posterior_mean.parameters.rho" in ref.files and 1 < ref["occbin.ESS"] < 9
    for key in ref.files:
        value = res.oo_
        for part in key.split("."):
            value = value[part]
        np.testing.assert_allclose(np.squeeze(np.asarray(value, float)), ref[key], rtol=1e-7, atol=1e-10, err_msg=key)
    out = capsys.readouterr().out
    assert "ESTIMATION RESULTS: OccBin importance sampling from linear MCMC" in out
    assert "The effective sample size (ESS) is 5.71 for 10 draws" in out
    assert loadmat(tmp_path / "is" / "Output" / "is_mhocc_mode.mat")["xparam1"].shape == (3, 1)


def test_refusals(tmp_path):
    source = (DATA / "is.mod").read_text().replace("mh_replic=100", "mh_replic=0").replace("mode_compute=5", "mode_compute=4")
    with pytest.raises(Exception, match="cannot find any mh-history file"):
        run(tmp_path, source)
    with pytest.raises(Exception, match="smoother.status is not supported"):
        run(tmp_path, (DATA / "is.mod").read_text().replace("likelihood.status=false", "smoother.status=false"))


def test_newrat_uses_the_contributions_of_the_piecewise_filter(tmp_path, capsys):
    """mode_compute=5 on an OccBin model: the outer-product Hessian as in Dynare (without it the search ended at -27.632).
    Octave: -27.644723. The paths agree only to the rounding of the filter."""
    data = DATA.parent / "occbin_newrat"
    for f in ("m2n.mod", "nkdat.mat"):
        shutil.copy(data / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(tmp_path / "m2n.mod"), octave_exact=True, replicate_dynare_bugs=True)
    out = capsys.readouterr().out
    value = float(out.split("Final value of minus the log posterior (or likelihood):")[1].split()[0])
    assert abs(value - (-27.644723)) < 2e-5
