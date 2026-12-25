"""The findings of a user's trial of pydyn on a real model (25 Dec 2026), one test or a few for each."""
import warnings

import numpy as np
import pytest

import pydyn


def _ar1_data(path, n=100):
    r = np.random.default_rng(0)
    x, ys = 0.0, []
    for _ in range(n):
        x = 0.5 * x + r.standard_normal()
        ys.append(x)
    path.write_text("y\n" + "\n".join(map(str, ys)))


# A search stopped at once (optim MaxIter=0) from a standard deviation far too large: the Hessian there is not positive definite.
_NOT_A_MODE = """
var y; varexo e; parameters rho; rho=0.5;
model(linear); y=rho*y(-1)+e; end;
shocks; var e; stderr 1; end;
estimated_params;
rho, 0.5, , , uniform_pdf, , , -0.99, 0.99;
stderr e, 30, , , uniform_pdf, , , 0.01, 100;
end;
varobs y;
estimation(datafile=d, mode_compute=4, optim=('MaxIter',0), mh_replic={replic}, mh_nblocks=1, nodisplay{extra});
"""


def _run(tmp_path, replic=0, extra=""):
    _ar1_data(tmp_path / "d.csv")
    (tmp_path / "notmode.mod").write_text(_NOT_A_MODE.format(replic=replic, extra=extra))
    return pydyn.dynare(str(tmp_path / "notmode.mod"))


def test_failed_mode_search_is_said(tmp_path):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _run(tmp_path)
    texts = [str(w.message) for w in seen]
    assert any("Hessian at the mode is not positive definite" in t and "mode_compute=5" in t
               and "mcmc_jumping_covariance" in t for t in texts), texts
    assert not any("encountered in sqrt" in t for t in texts), texts


def test_sampling_after_a_failed_mode_search_says_why(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match="not positive definite.*mode_compute=5.*mcmc_jumping_covariance"):
            _run(tmp_path, replic=20)


def test_sampling_runs_with_a_given_proposal_after_a_failed_mode_search(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _run(tmp_path, replic=20, extra=", mcmc_jumping_covariance=identity_matrix, mh_jscale=0.01")
    assert "posterior_mean" in r.oo_
