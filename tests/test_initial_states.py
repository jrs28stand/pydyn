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
    e.model._replicate_dynare_bugs = True                   # Dynare's draws (init-state-draw-no-proposal-density)
    return ref, e, InitStates(e, (ref["lb"], ref["ub"]), (ref["lb"], ref["ub"]), replicate_bugs=True)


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
    likelihood evaluations, the log posterior and the states are Octave's, bit for bit (the smoother's alphahat0 and
    state_uncertainty0 are computed with Octave's operations in Octave mode; numpy's smoother differs in the last bits and
    set_init_state amplifies that by about 1e2 per draw)."""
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
        assert np.array_equal(x, xo), i
        assert (np.isnan(lp) and np.isnan(ref["draw_lp_out"][i])) or lp == ref["draw_lp_out"][i], i


def test_step4_slice_iteration_with_initial_states_consumes_octaves_random_numbers(tmp_path, octave_mode):
    """slice_sampler.m with estimated initial states, two iterations from Octave's recorded states: the generators end in Octave's
    state and the evaluations per parameter are Octave's (about 20 likelihood evaluations and 10 initial-state draws each)."""
    from pydyn import reflapack, samplers
    from pydyn.octave_rng import OctaveRandom
    if not reflapack.available():
        pytest.skip("Octave mode not available")
    ref, e, ic = _step4(tmp_path)
    lb, ub = ref["lb"], ref["ub"]                 # Dynare's bounds (Octave's inverse CDFs differ from scipy's by ~1e-9)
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
        assert np.array_equal(th, ref["slice_theta_out"][i])
        assert fx == ref["slice_fx"][i]


def test_step4_chain_equals_octave_bit_for_bit_with_dynares_bounds(tmp_path, octave_mode):
    """Eight draws of the slice sampler with estimated initial states (posterior_sampler_initialization.m's draw from the global
    stream, then slice_sampler.m): the draws and their log posterior equal the metropolis file of a Dynare 7.2 run under
    Octave 8.4, bit for bit, when the sampler gets Dynare's bounds.  With scipy's inverse CDFs the bounds differ by ~1e-9
    relative (the interval widths of the slice sampler), and so do the chains, as in the other slice files."""
    from pydyn import reflapack
    from pydyn.octave_rng import OctaveRandom
    if not reflapack.available():
        pytest.skip("Octave mode not available")
    ref, e, ic = _step4(tmp_path)
    gs = OctaveRandom(0, state_u=ref["chain_u0"].astype(np.uint32), state_n=ref["chain_n0"].astype(np.uint32))
    mc = e.sample(replic=8, nblocks=1, rng="octave", seed=0, init_stream=gs, sampler_bounds=(ref["lb"], ref["ub"]),
                  kernel_bounds=(ref["lb"], ref["ub"]))
    assert np.array_equal(mc.draws[0], ref["chain_x"])
    assert np.array_equal(mc.log_posterior[0], ref["chain_lp"])


# ------------------------------------------------------------------------------------------------ the option is a gate
def test_models_without_the_option_are_bit_identical_to_before_the_port(monkeypatch):
    """The objective, a slice chain, a random-walk chain and the smoother of fs2000 without the option, in Octave mode and on the
    numpy path, are bit for bit what the code before the port (git 8e74c5a, which made gate_baseline_8e74c5a.npz with gate.py) gave.
    Since then the prior bounds with ``prior_trunc`` are Octave's quantiles in Octave mode (pydyn.octave_specfun, tested in
    test_octave_specfun.py), which moves the slice sampler's interval in the last bits: the baseline's bounds are used here."""
    from pydyn import priors as _pr, reflapack as _rl

    def bounds_before(self, q):
        prev = _rl.set_exact(False)
        try:
            return _pr.Prior.bounds(self, q)
        finally:
            _rl.set_exact(prev)
    monkeypatch.setattr(_pr.Prior, "_bounds_octave", bounds_before)
    monkeypatch.setenv("PYDYN_REGROUP", "0")               # the order of the sums of that commit
    import importlib.util
    spec = importlib.util.spec_from_file_location("init_states_gate", DATA / "gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    ref = np.load(DATA / "gate_baseline_8e74c5a.npz")
    got = gate.compute_both()
    assert set(got) == set(k for k in ref.files)
    for k in ref.files:
        if k in ("numpy_smoothed", "numpy_init_state", "numpy_v0"):
            # the numpy path's smoother starts from lyapunov_symm.m's Pstar since the methods-audit fix (#5: scipy's
            # solve_discrete_lyapunov before), which moves the smoothed values in the 14th digit
            np.testing.assert_allclose(got[k], ref[k], rtol=1e-11, atol=1e-12, err_msg=k)
        elif k in ("octave_smoothed", "octave_init_state", "octave_v0"):
            # Octave mode's smoother has since become Dynare's statements with Octave's operators, in decision-rule order: it now
            # equals Octave's to the last bit (tests/test_sw_octave.py) and differs from the baseline in the last bits (1.8e-13)
            np.testing.assert_allclose(got[k], ref[k], rtol=1e-12, atol=1e-12, err_msg=k)
        else:
            assert np.array_equal(got[k], ref[k]), k


def test_dynare_bug_slice_init_state_missing_ys0_is_registered_and_replicated():
    """slice_sampler.m passes no ys0 to set_init_state when it sets the left end of the interval after 30 evaluations; the registry
    and the README know it, replicate_dynare_bugs stops as Octave does, the corrected run passes ys0."""
    from pydyn import dynare_bugs, samplers
    assert "slice-init-state-missing-ys0" in dynare_bugs.BUGS

    class IC:
        index = np.array([1])
        rotated_draws = False
        calls = []

        def tied(self, theta):
            return False

        def ys_of(self, th):
            return np.zeros(3)

        def set_init_state(self, th, ys0):
            self.calls.append(ys0 is not None)
            return np.array(th, float), False

        def draw(self, init, th, fx, r):
            return np.array(th, float), fx, 0

    class R:
        def rand(self, *a):
            return 0.5

    lb, ub = np.array([0.0, 1.0]), np.array([1.0, 1.0])
    def post(x):                                  # the left end is never beaten: 30 steps out in the first parameter
        return -x[0] * 1e12 if x[0] > 0.9 else 0.0
    W1 = np.array([1e-6, 1.0])
    from pydyn.dynare_bugs import DynareBugWarning
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DynareBugWarning)
        with pytest.raises(samplers.SamplerError, match="without ys0"):
            samplers.slice_iteration(post, np.array([0.99, 1.0]), lb, ub, W1, R(), init_states=IC(), replicate_bugs=True)
        ic = IC()
        samplers.slice_iteration(post, np.array([0.99, 1.0]), lb, ub, W1, R(), init_states=ic)      # corrected: ys0 passed everywhere
        assert ic.calls and all(ic.calls)
