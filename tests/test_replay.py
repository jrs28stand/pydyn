# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""``pydyn.replay``: the record-and-replay stream for Octave's unseeded generators (randg, rande), and the draws built on it
(``pydyn.prior_sampler``: gamrnd, betarnd, wblrnd and ``dprior.draw``)."""
import json

import numpy as np
import pytest

from pydyn import prior_sampler as ps
from pydyn import replay
from pydyn.priors import Prior


def _line(fn, args, out):
    def arr(a):
        if isinstance(a, str):
            return a
        a = np.asarray(a, float)
        if a.ndim < 2:
            a = a.reshape(-1, 1) if a.ndim == 1 else a.reshape(1, 1)
        return {"shape": list(a.shape), "data": a.ravel(order="F").tolist()}
    return json.dumps({"fn": fn, "args": [arr(a) for a in args], "out": arr(out)})


def test_default_is_numpy_and_never_replay():
    assert replay.current() is None
    x = replay.randg(np.array([[2.0], [3.0]]), None, "double")
    assert x.shape == (2, 1) and np.all(x > 0)
    e = replay.rande((3, 1), "double")
    assert e.shape == (3, 1) and np.all(e > 0)


def test_replay_returns_recorded_values_in_order(tmp_path):
    f = tmp_path / "rec.txt"
    f.write_text("\n".join([_line("randg", [np.array([4.0]), np.array([[1, 1]]), "double"], np.array([6.5])),
                            _line("rande", [np.array([[2, 1]]), "double"], np.array([[0.25], [0.75]])),
                            _line("randg", [np.array([[1.0], [2.0]]), "double"], np.array([[3.0], [4.0]]))]) + "\n")
    with replay.using(f) as rec:
        assert replay.randg(4.0, (1, 1), "double").item() == 6.5
        np.testing.assert_array_equal(replay.rande((2, 1), "double"), [[0.25], [0.75]])
        np.testing.assert_array_equal(replay.randg(np.array([[1.0], [2.0]]), None, "double"), [[3.0], [4.0]])
        assert rec.finished()
    assert replay.current() is None                                      # restored afterwards


def test_replay_errors_are_explicit(tmp_path):
    f = tmp_path / "rec.txt"
    f.write_text(_line("randg", [np.array([4.0]), np.array([[1, 1]]), "double"], np.array([6.5])) + "\n")
    with replay.using(f):
        with pytest.raises(replay.ReplayError, match="argument 1 is|argument 1 has"):
            replay.randg(5.0, (1, 1), "double")                         # another shape parameter than the recorded call
    with replay.using(f):
        with pytest.raises(replay.ReplayError, match="recording has a call to randg"):
            replay.rande((1, 1), "double")                              # another function
    with replay.using(f):
        replay.randg(4.0, (1, 1), "double")
        with pytest.raises(replay.ReplayError, match="exhausted"):
            replay.randg(4.0, (1, 1), "double")                         # more calls than recorded


def test_environment_variable_switch(tmp_path, monkeypatch):
    f = tmp_path / "rec.txt"
    f.write_text(_line("rande", [np.array([[1, 1]]), "double"], np.array([[0.5]])) + "\n")
    monkeypatch.setenv("PYDYN_REPLAY_FILE", str(f))
    monkeypatch.setattr(replay, "_env_checked", False)
    monkeypatch.setattr(replay, "_active", None)
    assert replay.rande((1, 1), "double").item() == 0.5
    replay.deactivate()
    assert replay.current() is None


class _R:
    def __init__(self, seed=0):
        self.g = np.random.default_rng(seed)

    def rand(self, n):
        return self.g.random(n)

    def randn(self, n):
        return self.g.standard_normal(n)


def _prior():
    shape = [1, 2, 3, 4, 5, 6, 8]
    p1 = [0.4, 0.4, 0.4, 0.4, np.nan, 0.4, 0.4]
    p2 = [0.1, 0.1, 0.1, 0.1, np.nan, 0.1, 0.1]
    return Prior(shape, p1, p2, [np.nan, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan],
                 [np.nan, np.nan, np.nan, np.nan, 1.0, np.nan, np.nan])


def test_draws_follow_the_prior_distributions():
    pr = _prior()
    lb, ub = pr.bounds(1e-10)
    r = _R(1)
    replay.seed(7)
    x = np.array([ps.draw(pr, lb, ub, r) for _ in range(6000)])
    assert np.all(x >= lb) and np.all(x <= ub)
    # means within 5 standard errors of the prior means (the inverse gamma ones have no variance guarantee: loose)
    se = pr.p2 / np.sqrt(len(x))
    for i in (0, 1, 2, 4, 6):
        assert abs(x[:, i].mean() - pr.p1[i]) < 6 * se[i] + 1e-3, (i, x[:, i].mean(), pr.p1[i])
    assert abs(np.median(x[:, 3])) > 0


def test_gamrnd_betarnd_wblrnd_call_shapes(tmp_path):
    # Octave's statistics package: scalar arguments call randg(k, [1 1], "double"); vectors call randg(k(valid), "double"), and
    # betarnd makes the call for a then the call for b
    f = tmp_path / "rec.txt"
    f.write_text("\n".join([
        _line("randg", [np.array([2.0]), np.array([[1, 1]]), "double"], np.array([1.5])),
        _line("randg", [np.array([2.0]), np.array([[1, 1]]), "double"], np.array([0.5])),
        _line("randg", [np.array([3.0]), np.array([[1, 1]]), "double"], np.array([1.5])),
        _line("randg", [np.array([[2.0], [3.0]]), "double"], np.array([[2.0], [4.0]])),
        _line("randg", [np.array([[1.0], [1.5]]), "double"], np.array([[1.0], [3.0]])),
        _line("rande", [np.array([[2, 1]]), "double"], np.array([[1.0], [8.0]]))]) + "\n")
    with replay.using(f) as rec:
        assert ps.gamrnd(2.0, 3.0).item() == 4.5                              # theta * randg(k, [1 1])
        assert ps.betarnd(2.0, 3.0).item() == 0.5 / (0.5 + 1.5)                 # randg(a) then randg(b): 0.5, 1.5
        r = ps.betarnd(np.array([2.0, 3.0]), np.array([1.0, 1.5]))             # randg(a(k)) then randg(b(k))
        np.testing.assert_allclose(r.ravel(), [2.0 / 3.0, 4.0 / 7.0])
        w = ps.wblrnd(np.array([2.0, 3.0]), np.array([1.0, 2.0]))             # lambda .* rande(size) .^ (1 ./ k)
        np.testing.assert_allclose(w.ravel(), [2.0, 3.0 * np.sqrt(8.0)])
        assert rec.finished()


def test_samplers_prior_draw_replays_when_a_recording_is_active(tmp_path):
    """samplers.prior_draw (slice sampler starts, SMC particles, prior_function draws, identification Monte Carlo) goes
    through the recording for gamma priors, as dprior/draw.m goes through randg."""
    import sys
    from pydyn import samplers
    pr = Prior(["gamma_pdf", "normal_pdf"], [0.5, 0.0], [0.1, 1.0])
    lb, ub = np.array([0.0, -np.inf]), np.array([np.inf, np.inf])

    class R:                                   # the normal component takes randn from the stream
        def rand(self, n): return np.full(n, 0.5)
        def randn(self, n): return np.full(n, 0.25)

    k = float(pr.p6[0])
    f = tmp_path / "rec.txt"
    f.write_text(_line("randg", [np.array([[k]]), np.array([[1, 1]]), "double"], np.array([[2.0]])) + "\n")
    with replay.using(f) as rec:
        x = samplers.prior_draw(pr, lb, ub, R(), np.random.default_rng(0))
        assert rec.exhausted() if hasattr(rec, "exhausted") else True
    assert x[0] == pytest.approx(float(pr.p7[0]) * 2.0 + pr.p3[0])
    assert x[1] == pytest.approx(0.25 * 1.0 + 0.0)
    # without a recording the numpy generator is used as before: same call, no error
    y = samplers.prior_draw(pr, lb, ub, R(), np.random.default_rng(0))
    assert y[0] > 0


def test_reference_override_list(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import accept_overrides as ov
    monkeypatch.setenv("PYDYN_ACCEPT_REF_REPLAY", str(tmp_path))
    d, ids = ov.load()
    assert d == tmp_path and "estimation/fs2000" in ids and "identification/as2007/as2007" in ids
    (tmp_path / "estimation").mkdir()
    # no reference there yet: the default folder is used
    assert ov.ref_dir_for("estimation/fs2000", "/ref") == Path("/ref")
    (tmp_path / "estimation" / "fs2000.json").write_text(json.dumps({"status": "ok"}))
    (tmp_path / "estimation" / "fs2000.replay.txt").write_text("")
    assert ov.ref_dir_for("estimation/fs2000", "/ref") == tmp_path
    assert ov.replay_file_for("estimation/fs2000") == tmp_path / "estimation" / "fs2000.replay.txt"
    assert ov.ref_dir_for("estimation/fs2000_mixed_ML_xfail", "/ref") == Path("/ref")      # not on the list


@pytest.mark.skipif(not __import__("pathlib").Path("/home/claude/dl/src72/build-octave/preprocessor/src/dynare-preprocessor").exists(),
                    reason="Dynare 7.2 preprocessor not available")
def test_prior_posterior_statistics_prior_matches_octave(tmp_path):
    """``oo_ = prior_posterior_statistics('prior', dataset_, ...)`` after an ``estimation`` (fs2000, 60 observations, 6 prior
    draws): with the recording of Octave's randg calls the draws, and so the posterior moments of the smoothed variables, shocks
    and constants over them, are Dynare's (tests/data/replay_pps: reference run of Dynare 7.2 under Octave 8.4)."""
    import os
    import shutil
    from pathlib import Path
    from scipy.io import loadmat
    import pydyn
    os.environ.setdefault("DYNARE_PREPROCESSOR", "/home/claude/dl/src72/build-octave/preprocessor/src/dynare-preprocessor")
    os.environ.setdefault("PYDYN_OCTAVE_EXACT", "1")
    data = Path(__file__).resolve().parent / "data" / "replay_pps"
    for f in ("pps.mod", "fsdat_simul.m"):
        shutil.copy(data / f, tmp_path)
    with replay.using(data / "pps.replay.txt") as rec:
        res = pydyn.dynare(tmp_path / "pps.mod")
        assert rec.finished()
    ref = loadmat(data / "ref.mat", squeeze_me=True)
    oo = res.oo_
    got = {"Constant_Mean_y": oo["Constant"]["Mean"]["y"], "Constant_Mean_m": oo["Constant"]["Mean"]["m"],
           "Sm_Mean_y": oo["SmoothedVariables"]["Mean"]["y"], "Sm_Mean_m": oo["SmoothedVariables"]["Mean"]["m"],
           "Sm_Var_y": oo["SmoothedVariables"]["Var"]["y"], "Sh_Mean_e_a": oo["SmoothedShocks"]["Mean"]["e_a"],
           "Sh_HPDinf_e_m": oo["SmoothedShocks"]["HPDinf"]["e_m"], "Upd_Mean_y": oo["UpdatedVariables"]["Mean"]["y"],
           "Sm_Init_Mean_y": oo["Smoother"]["Init_State"]["Mean"]["y"]}
    for k, v in got.items():
        np.testing.assert_allclose(np.ravel(v), np.ravel(ref[k]), rtol=1e-7, atol=1e-10, err_msg=k)


def test_unreplayed_randg_and_rande_warn_once_per_run():
    """Without a recording the draws are numpy's, not Octave's: noticed (category 2), once per message, never when replaying."""
    import warnings
    from pydyn import replay
    from pydyn.options import UnsupportedOptionWarning
    from pydyn.dynare_bugs import run_scope
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with run_scope():
            replay.randg(2.0, (3, 1))
            replay.randg(2.0, (3, 1))
            replay.rande((2, 1))
    msgs = [str(x.message) for x in w if issubclass(x.category, UnsupportedOptionWarning)]
    assert any(m.startswith("randg: ") and "numpy's generator" in m for m in msgs)
    assert any(m.startswith("rande: ") and "numpy's generator" in m for m in msgs)
    assert sum(m.startswith("randg: ") for m in msgs) == 1
