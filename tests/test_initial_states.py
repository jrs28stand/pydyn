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


def test_step3_smoother_starts_from_the_estimated_initial_state(tmp_path, octave_mode):
    """DsgeSmoother.m with lik_init = 2 and Harvey_scale_factor = 0: a_initial = [a_0, T a_0], P0 = 0, Pstar = R Q R'.  Smoothed, updated
    and filtered variables and shocks equal Octave's evaluate_smoother to 1e-12 (the smoother is numpy's), Init_State exactly."""
    from pydyn import smoother
    ref = np.load(DATA / "step3_octave.npz")
    m, e = make(tmp_path, datafile=str(tmp_path / "fsdat_simul"))
    names = [str(x) for x in ref["names"]]
    for i, x in enumerate(ref["PTS"][:4]):
        sm = smoother.smooth(m, estimation=e, theta=x, filtered_vars=True)
        for fld, attr in (("smoothed", "SmoothedVariables"), ("updated", "UpdatedVariables"), ("filtered", "FilteredVariables")):
            got = np.array([np.asarray(getattr(sm, attr)[v], float).ravel() for v in names])
            assert np.max(np.abs(got - ref[f"{fld}{i}"])) < 1e-12, fld
        got = np.array([sm.SmoothedShocks[v] for v in sm.SmoothedShocks])
        assert np.max(np.abs(got - ref[f"shocks{i}"])) < 1e-12
        assert np.array_equal(np.array([sm.Init_State[v] for v in names]), ref[f"init{i}"])


# ------------------------------------------------------------------------------------------------ step 4: the sampler's routines
def _step4(tmp_path):
    from pydyn.init_states import InitStates
    ref = np.load(DATA / "step4_octave.npz")
    m, e = make(tmp_path, datafile=str(tmp_path / "fsdat_simul"))
    return ref, e, InitStates(e, (ref["lb"], ref["ub"]), (ref["lb"], ref["ub"]))


def test_step4_set_init_state_equals_octave_bit_for_bit(tmp_path, octave_mode):
    """set_init_state.m (null-space projection of the initial states): 120 calls recorded from a run of the target (42 of them modify
    xparam1), the result and ``icheck`` are Octave's, bit for bit."""
    from pydyn import reflapack
    if not reflapack.available():
        pytest.skip("Octave mode not available")
    ref, e, ic = _step4(tmp_path)
    for x, ys0, xo, chk in zip(ref["set_in"], ref["set_ys0"], ref["set_out"], ref["set_icheck"]):
        got, c = ic.set_init_state(x, ys0)
        assert c == bool(chk)
        assert np.array_equal(got, xo)


def test_step4_draw_init_state_from_smoother_equals_octave(tmp_path, octave_mode):
    """draw_init_state_from_smoother.m from Octave's recorded generator states: the first call (initialisation: DsgeSmoother runs
    here too, the Pstar is for OccBin only) and eleven [false 1] / [false 5] draws.  The random numbers consumed, the number of
    likelihood evaluations and the log posterior are Octave's; the states agree to 1e-10 relative (the smoother is numpy's:
    its last bits differ, and set_init_state amplifies them by about 1e2)."""
    from pydyn import reflapack
    from pydyn.octave_rng import OctaveRandom
    if not reflapack.available():
        pytest.skip("Octave mode not available")
    ref, e, ic = _step4(tmp_path)
    for i in range(len(ref["draw_n"])):
        r = OctaveRandom(0, state_u=ref["draw_u_in"][i].astype(np.uint32), state_n=ref["draw_n_in"][i].astype(np.uint32))
        init = True if ref["draw_is_init"][i] else (False, int(ref["draw_n"][i]))
        x, lp, nev = ic.draw(init, ref["draw_xparam1_in"][i], ref["draw_lp_in"][i], r)
        su, sn = r.get_state()
        assert np.array_equal(np.asarray(su, np.uint32), ref["draw_u_out"][i].astype(np.uint32)), i
        assert np.array_equal(np.asarray(sn, np.uint32), ref["draw_n_out"][i].astype(np.uint32)), i
        assert nev == ref["draw_neval"][i], i
        xo = ref["draw_xparam1_out"][i]
        assert np.max(np.abs(x - xo) / np.maximum(1, np.abs(xo))) < 1e-10, i
        assert (np.isnan(lp) and np.isnan(ref["draw_lp_out"][i])) or abs(lp - ref["draw_lp_out"][i]) < 1e-9, i


def test_step4_slice_iteration_with_initial_states_consumes_octaves_random_numbers(tmp_path, octave_mode):
    """slice_sampler.m with estimated initial states, two iterations from Octave's recorded states: the generators end in Octave's
    state and the evaluations per parameter are Octave's (about 20 likelihood evaluations and 10 initial-state draws each)."""
    from pydyn import reflapack, samplers
    from pydyn.octave_rng import OctaveRandom
    if not reflapack.available():
        pytest.skip("Octave mode not available")
    ref, e, ic = _step4(tmp_path)
    lb, ub = e.prior.bounds(e.options["prior_trunc"])
    logpost = lambda x: e.log_posterior(x, bounds=(lb, ub))
    W1 = 0.8 * (ref["ub"] - ref["lb"])
    for i in range(2):
        r = OctaveRandom(0, state_u=ref["slice_u_in"][i].astype(np.uint32), state_n=ref["slice_n_in"][i].astype(np.uint32))
        th, fx, nev, _ = samplers.slice_iteration(logpost, ref["slice_theta_in"][i], ref["lb"], ref["ub"], W1, r, None, False, None,
                                                  None, init_states=ic)
        su, sn = r.get_state()
        assert np.array_equal(np.asarray(su, np.uint32), ref["slice_u_out"][i].astype(np.uint32))
        assert np.array_equal(np.asarray(sn, np.uint32), ref["slice_n_out"][i].astype(np.uint32))
        assert np.array_equal(nev, ref["slice_neval"][i])
        assert np.max(np.abs(th - ref["slice_theta_out"][i]) / np.maximum(1, np.abs(ref["slice_theta_out"][i]))) < 1e-5


# ------------------------------------------------------------------------------------------------ the option is a gate
def test_models_without_the_option_are_bit_identical_to_before_the_port():
    """The objective, a slice chain, a random-walk chain and the smoother of fs2000 without the option, in Octave mode and on the
    numpy path, are bit for bit what the code before the port (git 8e74c5a, which made gate_baseline_8e74c5a.npz with gate.py) gave."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("init_states_gate", DATA / "gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    ref = np.load(DATA / "gate_baseline_8e74c5a.npz")
    got = gate.compute_both()
    assert set(got) == set(k for k in ref.files)
    for k in ref.files:
        assert np.array_equal(got[k], ref[k]), k
