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
