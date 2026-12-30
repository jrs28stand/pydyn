"""estimate_initial_states_endogenous_prior combined with the rest of the estimation options, against Dynare 7.2 under Octave 8.4.

Fixtures in tests/data/init_states_eis (from JDyn's test/ref_eis, branch eis): p_*.mod are small fs2000 variants, ``octave_chains.mat``
holds the chains (``x2``, ``logpo2``) Octave 8.4 + Dynare 7.2 writes for them, ``bf_eis.mod`` / ``bf_sm.mod`` are tests/estimation/slice/bf.mod
(OccBin, estimated initial states) with the isoctave guard removed.  Octave mode and replicate_dynare_bugs: the chains are bit-identical, except
OccBin (the piecewise Kalman filter is not in Octave's operation order: 1e-15 in the draws, 1e-12 in the log posterior)."""
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

import pydyn
from pydyn import init_states, replay, samplers
from pydyn.dynare_bugs import DynareBugWarning

DATA = Path(__file__).resolve().parent / "data" / "init_states_eis"
FS2000 = Path(__file__).resolve().parent / "data" / "init_states" / "fs2000.inc"
BF_DATA = DATA / "bf_datafile.mat"          # tests/estimation/slice/datafile.mat of Dynare 7.2
pytestmark = pytest.mark.octave_exact


def run(tmp, name, src=None, replicate=True, files=(), replay_file=None, data_as=None):
    src = src if src is not None else (DATA / f"{name}.mod").read_text()
    (tmp / f"{name}.mod").write_text(src)
    shutil.copy(FS2000, tmp)
    for f in files:
        shutil.copy(f, tmp / (data_as if data_as and Path(f).name == "bf_datafile.mat" else Path(f).name))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if replay_file:
            with replay.using(replay_file):
                res = pydyn.dynare(tmp / f"{name}.mod", replicate_dynare_bugs=replicate)
        else:
            res = pydyn.dynare(tmp / f"{name}.mod", replicate_dynare_bugs=replicate)
    return res, [str(x.message) for x in w if issubclass(x.category, DynareBugWarning)]


def chain(tmp, name, b=1):
    return sio.loadmat(str(tmp / name / "metropolis" / f"{name}_mh1_blck{b}.mat"), squeeze_me=True)


def octave_chains():
    return sio.loadmat(str(DATA / "octave_chains.mat"), squeeze_me=True, struct_as_record=False)


def error_of(tmp, name, src, replicate=True):
    try:
        run(tmp, name, src, replicate)
    except Exception as exc:                                     # noqa: BLE001
        return str(exc)
    return None


@pytest.mark.parametrize("name", ["p_log", "p_fast", "p_dirs", "p_fis", "p_ka2", "p_trend2", "p_load", "p_prev", "p_rot3", "p_nb2", "p_miss2"])
def test_combination_bit_identical_with_octave(tmp_path, name):
    """loglinear, fast rejection, rotated draws, filter_initial_state, kalman_algo 2, observation trends, load_mh_file,
    mh_initialize_from_previous_mcmc, three-block rotated slice, two chains (randg replayed), missing observations."""
    src, files = None, ()
    if name == "p_miss2":     # the .mod file sets two observations to NaN with evalin, which pydyn does not run: the data file of the Octave run
        src = (DATA / "p_miss2.mod").read_text()
        src = re.sub(r"evalin\('base'[^\n]*\n", "", src).replace("datatomfile('fsdat_miss'", "datatomfile('fsdat_unused'")
        src = src.replace("datafile=fsdat_miss", "datafile=fsdat_miss_oct")
        files = (DATA / "fsdat_miss_oct.m",)
    rf = DATA / f"{name}_randg.jsonl"
    _, warned = run(tmp_path, name, src, files=files, replay_file=rf if rf.exists() else None)
    O = octave_chains()
    keys = [k for k in O if k.startswith(name + "_mh")]
    assert keys
    for k in keys:
        c = chain(tmp_path, name, int(k.split("blck")[1]))
        assert np.array_equal(c["x2"], O[k].x2), k
        assert np.array_equal(c["logpo2"], O[k].logpo2), k
    if name == "p_fis":
        assert any("filter-initial-state" in m or "filter_initial_state" in m for m in warned)


def test_occbin_pkf_from_estimated_initial_states_with_fast_rejection(tmp_path):
    """Dynare's tests/estimation/slice/bf.mod (OccBin, PKF, fast rejection, estimated initial states): the 20 slice draws; the
    piecewise Kalman filter is not in Octave's operation order, so 1e-15 in the draws and 1e-12 in the log posterior."""
    run(tmp_path, "bf_eis", files=(BF_DATA,), data_as="datafile.mat")
    c = chain(tmp_path, "bf_eis")
    o = octave_chains()["bf_mh1_blck1"]
    assert c["x2"].shape == o.x2.shape
    assert np.max(np.abs(c["x2"] - o.x2)) < 1e-14
    assert np.max(np.abs(c["logpo2"] - o.logpo2)) < 1e-10


def test_occbin_smoother_from_estimated_initial_states(tmp_path):
    res, _ = run(tmp_path, "bf_sm", files=(BF_DATA, DATA / "bf_mode.mat"), data_as="datafile.mat")
    o = sio.loadmat(str(DATA / "octave_bf_smoother.mat"), squeeze_me=True)
    n = 0
    for k, v in o.items():
        if k.startswith("__"):
            continue
        fld, var = k.split("_", 1)
        got = np.asarray(res.oo_[fld][var], float).ravel()
        assert np.max(np.abs(got - np.ravel(v))) < 1e-13, k
        n += 1
    assert n == 17


P_LOG = (DATA / "p_log.mod").read_text()


@pytest.mark.parametrize("tag, repl, add, message", [
    ("cl", None, "conditional_likelihood", "draw_init_state_from_smoother:: I cannot determine the input arguments for DsgeSmoother"),
    ("dv", None, "dsge_var=0.5", "draw_init_state_from_smoother:: I cannot determine the input arguments for DsgeSmoother"),
    ("ep", None, "endogenous_prior", "Endogenous prior not supported with non-stationary models"),
    ("ka3", None, "kalman_algo=3", "options diffuse_filter, lik_init and/or kalman_algo have contradictory settings"),
    ("df", None, "diffuse_filter", "options diffuse_filter, lik_init and/or kalman_algo have contradictory settings"),
    ("het", None, "heteroskedastic_filter", "nonconformant arguments"),
    ("upd", None, "posterior_sampler_options=('use_prior_draws',1)", "never finds a valid prior draw"),
    ("rotcl", None, "posterior_sampler_options=('draw_init_state_with_rotated_slice',1),conditional_likelihood",
     "draw_init_state_with_rotated_slice with an objective function other than dsge_likelihood"),
    ("nodraw", ("estimate_initial_states_endogenous_prior,", ""), "posterior_sampler_options=('draw_init_state_from_smoother',1)",
     "structure has no member 'values'"),
    ("o2", ("order=1,datafile", "order=2,datafile"), "nodiagnostic", "particle filtering requires measurement error on the observables"),
])
def test_refusals_carry_dynares_messages(tmp_path, tag, repl, add, message):
    src = P_LOG.replace(*repl) if repl else P_LOG
    src = src.replace(",loglinear);", "," + add + ");")
    msg = error_of(tmp_path, "m_" + tag, src)
    assert msg is not None and message in msg, (tag, msg)


def test_bug_mode_hessian_init_states_both_settings(tmp_path):
    """dynare_estimation_1.m reshapes the Hessian with nx leaving out the estimated initial states."""
    src = P_LOG.replace(",loglinear", "").replace("mode_compute=0", "mode_compute=4").replace("mh_replic=2", "mh_replic=0")
    msg = error_of(tmp_path, "p_mode", src)
    assert msg is not None and "reshape: can't reshape 1x169 array to 9x9 array" in msg
    (tmp_path / "c").mkdir()
    assert error_of(tmp_path / "c", "p_mode", src, replicate=False) is None       # corrected: the Hessian over every parameter


def test_bug_draw_init_state_loglinear_rw_center_both_settings(tmp_path, monkeypatch):
    """The random-walk centre after an accepted draw under loglinear (draw_init_state_from_smoother.m line 314).  The branch is reached
    when the smoothed state is worse than the current point: forced here by raising the log posterior handed to the draws."""
    orig = init_states.InitStates.draw

    def draw(self, init, x, lp0, r):
        if init is True or init is np.True_:
            return orig(self, init, x, lp0, r)
        return orig(self, init, x, lp0 + 0.5, r)
    monkeypatch.setattr(init_states.InitStates, "draw", draw)
    src = P_LOG.replace("mh_replic=2", "mh_replic=6")
    out = {}
    for rep in (True, False):
        d = tmp_path / str(rep)
        d.mkdir()
        _, warned = run(d, "p_log", src, replicate=rep)
        # the corrected draw (init-state-draw-no-proposal-density) has no such centre
        assert any("random-walk centre" in m and "REPRODUCING" in m for m in warned) == rep
        assert any("proposes initial states from the smoother" in m and ("REPRODUCING" in m) == rep for m in warned)
        out[rep] = chain(d, "p_log")["x2"]
    assert not np.array_equal(out[True], out[False])


def test_bug_slice_prior_draws_rejection_theta_both_settings():
    """slice_sampler.m line 146 with use_prior_draws and fast_likelihood_evaluation_for_rejection evaluates the current point, not the
    prior draw: a toy posterior whose current point is the mode and whose prior draw is far away."""
    from pydyn.octave_rng import OctaveRandom
    lp = lambda x: -float(np.sum(np.asarray(x) ** 2))
    rej = lambda x, thr: lp(x)
    for rep, kept in ((True, True), (False, False)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DynareBugWarning)
            *_, upd = samplers.slice_iteration(lp, [0.0], [-10.0], [10.0], [1.0], OctaveRandom(1), lambda: [3.0], True, 0.0,
                                               rejection=rej, replicate_bugs=rep)
        assert upd is kept or upd == kept, rep


def test_noted_bug_korder_thread_pool_never_warns():
    from pydyn import dynare_bugs
    assert dynare_bugs.BUGS["korder-thread-pool-pointer-order"].noted


@pytest.mark.parametrize("replicate", [True, False])
def test_skewed_filter_with_estimated_initial_states(tmp_path, replicate):
    """kalman_algo=5: the estimated initial states enter the likelihood (they were ignored).  Dynare 7.2 puts them at the positions of the
    restricted state vector (bug skew-filter-initial-state): its log posterior at this point is -1188131.0047; corrected, it is that of
    kalman_algo=1, which Dynare prints as -2279.3288.  The smoother is Dynare's in both."""
    src = (DATA / "p_ka5.mod").read_text()
    shutil.copy(DATA / "ka5_mode.mat", tmp_path)
    res, _ = run(tmp_path, "p_ka5", src, replicate=replicate)
    o = sio.loadmat(str(DATA / "octave_ka5.mat"))
    for v in ("y", "m", "P"):
        got = np.ravel(res.oo_.SmoothedVariables[v])
        if replicate:
            assert np.array_equal(got, o[v].ravel()), v
        else:
            assert np.allclose(got, o[v].ravel(), rtol=0, atol=1e-10), v
    from pydyn import estimation
    model = res.model
    model._replicate_dynare_bugs = replicate
    kw = dict(data=str(tmp_path / "fsdat_simul.m"), nobs=192, estimate_initial_states_endogenous_prior=True,
              posterior_sampling_method="slice")
    mode = sio.loadmat(str(DATA / "ka5_mode.mat"))["xparam1"].ravel()
    e5, e1 = (estimation.Estimation(model, kalman_algo=a, **kw) for a in (5, 1))
    assert abs(e1.log_posterior(mode) + 2279.3288) < 5e-5
    assert abs(e5.log_posterior(mode) - (-1188131.0047 if replicate else -2279.3288)) < 5e-5
    moved = mode.copy()
    moved[[k for k, n in enumerate(e5.names) if n.startswith("init ")]] += 0.01
    assert abs(e5.log_posterior(moved) - e5.log_posterior(mode)) > 1.0
    with pytest.raises(Exception, match="Dynare 7.2 cannot draw estimated initial states"):
        e5.sample(method="slice", replic=2, nblocks=1)


def test_conditional_likelihood_says_that_the_initial_states_do_not_enter(tmp_path):
    """No chain (mh_replic=0): Dynare 7.2 evaluates this likelihood without the estimated initial states, which keep their flat prior."""
    shutil.copy(DATA / "ka5_mode.mat", tmp_path)
    shutil.copy(FS2000, tmp_path)
    src = (DATA / "p_ka5.mod").read_text()
    (tmp_path / "p_ka5.mod").write_text(src[:src.index("estimation(")] +
        "estimation(order=1,datafile=fsdat_simul,first_obs=5,nobs=180,mh_replic=0,mode_compute=0,mode_file=ka5_mode,"
        "posterior_sampling_method='slice',estimate_initial_states_endogenous_prior,conditional_likelihood);\n")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(tmp_path / "p_ka5.mod")
        from pydyn import estimation
        e = estimation.Estimation(res.model, data=str(tmp_path / "fsdat_simul.m"), first_obs=5, nobs=180, posterior_sampling_method="slice",
                                  estimate_initial_states_endogenous_prior=True, conditional_likelihood=True)
        lp = e.log_posterior(sio.loadmat(str(DATA / "ka5_mode.mat"))["xparam1"].ravel())
    assert abs(lp - 927.6839) < 5e-5                       # Dynare's "Initial value of the log posterior"
    assert any("do not enter this likelihood" in str(x.message) for x in w)
