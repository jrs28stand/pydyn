"""hssmc-final-resampling-log-posterior: when the last stage of hssmc did not resample, the final resampling moves the particles;
the log posteriors, likelihoods and weights have to follow (Dynare 7.2 leaves them)."""
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.estimation import Estimation
from pydyn.samplers import hssmc, sampler_options

from test_init_state_draw import MODELS, _data

BUG = "hssmc-final-resampling-log-posterior"


def _run(tmp_path, replicate, options):
    _data(tmp_path / "dat.m")
    (tmp_path / "m.mod").write_text(MODELS["linear"])
    model = pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))
    model._replicate_dynare_bugs = replicate
    est = Estimation(model, datafile=str(tmp_path / "dat"), posterior_sampling_method="hssmc")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = hssmc(est, opts=sampler_options("hssmc", options, est), seed=2)
    b = est.prior.bounds(est.options["prior_trunc"])
    lp = np.array([est.log_posterior(x, bounds=b) for x in res.particles])
    return res, lp, sum(BUG in str(w.message) for w in seen)


@pytest.mark.parametrize("replicate", [False, True])
def test_final_resampling(tmp_path, replicate):
    res, lp, warned = _run(tmp_path, replicate, "'particles',200,'steps',12,'lambda',1")
    assert "weights" in res.stages[-1] and warned == 1                 # the last stage did not resample
    best = res.particles[np.argmax(res.log_posterior)]
    if replicate:
        assert np.max(np.abs(res.log_posterior - lp)) > 0.1
        assert np.ptp(res.weights) > 0
        assert not np.array_equal(best, res.particles[np.argmax(lp)])  # the "mode" is another particle
    else:
        np.testing.assert_allclose(res.log_posterior, lp, rtol=0, atol=1e-8)
        assert np.array_equal(best, res.particles[np.argmax(lp)])
        assert np.ptp(res.weights) == 0 and np.ptp(res.stages[-1]["weights"]) == 0
    np.testing.assert_array_equal(res.stages[-1]["particles"], res.particles)


def test_same_particles_and_density_in_both_modes(tmp_path):
    a, b = (_run(tmp_path, r, "'particles',200,'steps',12,'lambda',1")[0] for r in (False, True))
    np.testing.assert_array_equal(a.particles, b.particles)
    assert a.log_marginal_density == b.log_marginal_density


def test_silent_when_the_last_stage_resampled(tmp_path):
    res, lp, warned = _run(tmp_path, False, "'particles',200,'steps',3,'lambda',3")
    assert "weights" not in res.stages[-1] and warned == 0
    np.testing.assert_allclose(res.log_posterior, lp, rtol=0, atol=1e-8)
