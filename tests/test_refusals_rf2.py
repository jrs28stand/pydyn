"""Fixes of the refused acceptance files (docs/REFUSALS.md, pass 'rf2')."""
import warnings

import numpy as np
import pytest

import pydyn

AR_EST = """var y; varexo e;
parameters rho;
rho = 0.5;
model;
y = rho*y(-1) + e;
end;
shocks; var e; stderr 0.1; end;
varobs y;
estimated_params;
rho, uniform_pdf,,, 0.01, 0.95;
stderr e, uniform_pdf,,, 0.01, 1;
end;
"""


def run(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(path))


def _data(tmp_path, n=60):
    rng = np.random.default_rng(3)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + 0.1 * rng.standard_normal()
    (tmp_path / "d.m").write_text("y = [" + "; ".join(f"{v:.8f}" for v in y) + "];\n")


@pytest.mark.parametrize("method", ["hssmc", "dsmh"])
def test_smc_sampler_results(tmp_path, method):
    """posterior_sampling_method hssmc / dsmh: no mode search (mode_compute and mh_replic are reset), the posterior statistics
    of the final particles (GetAllPosteriorDraws, no burn-in), oo_.MarginalDensity.<method>, oo_.posterior.metropolis.{mean,
    Variance} divided by the number of particles, and the parameters set to the posterior mean."""
    _data(tmp_path)
    opts = ("'steps',4,'particles',200,'lambda',2,'scale',.5,'target',.25" if method == "hssmc"
            else "'particles',16,'number_of_parallel_chains',2,'number_of_mh_steps_per_iteration',1,'number_of_iterations_with_particles_selection',2")
    (tmp_path / "s.mod").write_text(AR_EST + f"set_dynare_seed(7);\nestimation(datafile='d.m', mode_compute=4, mh_replic=2000, "
                                    f"posterior_sampling_method='{method}', posterior_sampler_options=({opts}), nograph);\n")
    res = run(tmp_path / "s.mod")
    oo = res.oo_
    assert np.isfinite(float(oo["MarginalDensity"][method]))
    assert "ModifiedHarmonicMean" not in oo["MarginalDensity"]
    pm = oo["posterior_mean"]
    rho, sd = float(pm["parameters"]["rho"]), float(pm["shocks_std"]["e"])
    assert 0.01 < rho < 0.95 and 0.01 < sd < 1
    mean = np.asarray(oo["posterior"]["metropolis"]["mean"], float).ravel()
    np.testing.assert_allclose(mean, [sd, rho], rtol=1e-10)           # xparam order: stderr first, then parameters
    assert np.asarray(oo["posterior"]["metropolis"]["Variance"]).shape == (2, 2)
    assert float(np.ravel(res.M_["params"])[0]) == pytest.approx(rho, rel=1e-12)


def test_smc_posterior_analyses_are_refused(tmp_path):
    _data(tmp_path)
    (tmp_path / "s.mod").write_text(AR_EST + "estimation(datafile='d.m', smoother, posterior_sampling_method='hssmc', "
                                    "posterior_sampler_options=('steps',4,'particles',200), nograph);\n")
    with pytest.raises(Exception, match="SMC sampler"):
        run(tmp_path / "s.mod")
