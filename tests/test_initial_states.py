"""estimate_initial_states_endogenous_prior (dynare_estimation_init.m, set_prior.m, ...), step by step against Dynare 7.2 under Octave 8.4
(fixtures in tests/data/init_states, from tests/estimation/slice/fs2000_estimate_initial_states.mod)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import estimation

DATA = Path(__file__).resolve().parent / "data" / "init_states"


def make(tmp_path, **kw):
    for f in ("fs2000.inc", "fs2000_estimate_initial_states.mod", "fsdat_simul.m"):
        shutil.copy(DATA / f, tmp_path / f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "fs2000_estimate_initial_states.mod"))
        return m, estimation.Estimation(m, estimate_initial_states_endogenous_prior=True, posterior_sampling_method="slice", **kw)


def test_step1_parameter_layout_equals_octave(tmp_path):
    """xparam1 = [shock stderr, init states (decision-rule order), parameters]; names, prior shapes and hyper-parameters of set_prior.m."""
    ref = np.load(DATA / "step1_octave.npz")
    m, e = make(tmp_path)
    assert e.names == list(ref["names"])
    for k in ("p1", "p2", "p3", "p4", "p6", "p7"):
        assert np.array_equal(getattr(e.prior, k), ref[k], equal_nan=True), k
    assert np.array_equal(e.x0[2:6], ref["init"][[int(i) - 1 for i in ref["state_var"]]])       # the steady state of the states
    assert e.options["lik_init"] == 2 and e.options["Harvey_scale_factor"] == 0


def test_option_conflicts_are_dynares(tmp_path):
    m, e = make(tmp_path)
    with pytest.raises(estimation.EstimationError, match="only compatible with slice sampler"):
        estimation.Estimation(m, estimate_initial_states_endogenous_prior=True,
                              posterior_sampling_method="random_walk_metropolis_hastings")
    with pytest.raises(estimation.EstimationError, match="contradictory settings"):
        estimation.Estimation(m, estimate_initial_states_endogenous_prior=True, posterior_sampling_method="slice", diffuse_filter=True)


@pytest.fixture
def octave_mode():
    from pydyn import reflapack
    prev = reflapack.set_exact(True)
    yield
    reflapack.set_exact(prev)


def test_step2_objective_equals_octave(tmp_path, octave_mode):
    """dsge_likelihood.m at six points (the initial states moved by hundreds of percent, the last above its bound): the objective
    ``likelihood - lnpriorendoinitstate - (lnprior - lnpriorinitstate)`` is Octave's, bit for bit (data: Octave's fsdat_simul)."""
    from pydyn import reflapack
    if not reflapack.available():
        pytest.skip("Octave mode not available")
    ref = np.load(DATA / "step2_octave.npz")
    m, e = make(tmp_path, datafile=str(tmp_path / "fsdat_simul"))
    for x, fv, info in zip(ref["PTS"], ref["FV"], ref["INFO"]):
        lp = e.log_posterior(x)
        assert -lp == fv
        assert e.last_code == info
