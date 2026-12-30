# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Chains in worker processes, one of which dies: the call stops with a message, the draws are kept, and the same call with ``recover`` (in
pydyn.dynare(): ``mh_recover``) gives the numbers of a run without the stop."""
import os
import shutil
import signal
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import _parallel, stopped_chains
from pydyn.estimation import Estimation

DATA = Path(__file__).parent / "data" / "mh_files"
pytestmark = pytest.mark.skipif(not _parallel.available(), reason="no forked processes here")


@pytest.fixture
def two(monkeypatch):
    monkeypatch.setattr(Estimation, "_parallel_workers", lambda self, nchains, replic: min(2, nchains))
    monkeypatch.setattr(stopped_chains, "EVERY", 0.0)


def _killer(monkeypatch, at, chain=1):
    """The process of ``chain`` kills itself in its evaluation ``at``."""
    real, main, seen = Estimation.log_posterior, os.getpid(), [0]
    job = [None]
    run = _parallel._run

    def noted(i, conn):
        job[0] = i
        return run(i, conn)

    def log_posterior(self, *a, **k):
        if os.getpid() != main and job[0] == chain:
            seen[0] += 1
            if seen[0] == at:
                os.kill(os.getpid(), signal.SIGKILL)
        return real(self, *a, **k)
    monkeypatch.setattr(_parallel, "_run", noted)
    monkeypatch.setattr(Estimation, "log_posterior", log_posterior)
    return lambda: (monkeypatch.setattr(Estimation, "log_posterior", real), monkeypatch.setattr(_parallel, "_run", run))


def test_map_forked_results_errors_and_deaths():
    assert _parallel.map_forked(lambda i: (i, np.arange(i * 100000)), range(5), 2)[4][1].size == 400000

    def bad(i):
        if i in (1, 3):
            raise KeyError(i)
        return i
    with pytest.raises(KeyError, match="1"):
        _parallel.map_forked(bad, range(5), 2)

    def dead(i):
        if i == 1:
            os.kill(os.getpid(), signal.SIGKILL)
        return i
    with pytest.raises(_parallel.WorkerDied, match="memory") as e:
        _parallel.map_forked(dead, range(3), 2)
    assert e.value.exitcode == -9 and e.value.job == 1
    with pytest.raises(_parallel.WorkerDied, match="exit code 3"):
        _parallel.map_forked(lambda i: os._exit(3), range(3), 2)


@pytest.fixture(scope="module")
def problem(tmp_path_factory):
    d = tmp_path_factory.mktemp("p")
    src = (DATA / "mhf.mod").read_text()
    (d / "m.mod").write_text(src[:src.index("estimation(order=1")] + "estimation(order=1, datafile='fsdat_simul', nobs=192, mode_compute=0, "
                             "loglinear, mh_replic=0, nograph);\n")
    shutil.copy(DATA.parent / "ad" / "fsdat_simul.m", d)
    m = pydyn.Model(pydyn.run_preprocessor(str(d / "m.mod")))
    x = loadmat(DATA / "mode_in.mat")
    names = [str(np.ravel(v)[0]).strip() for v in np.ravel(x["parameter_names"])]
    return m, names, np.ravel(x["xparam1"]), np.linalg.inv(x["hh"])


def _est(problem):
    m, names, x, V = problem
    est = Estimation(m)
    assert list(est.names) == names
    return est, dict(mode=x, cov=V, jscale=0.8, nblocks=3, replic=40, seed=3)


def _same(a, b):
    assert np.array_equal(a.draws, b.draws) and np.array_equal(a.log_posterior, b.log_posterior)
    assert np.array_equal(a.accepted, b.accepted)


@pytest.mark.parametrize("extra", [{}, {"uniform_stream": True}, {"rng": "octave"}, {"sampler_options": {"proposal_distribution": "rand_multivariate_student"}},
                                   {"method": "independent_metropolis_hastings"}])
def test_sample_stops_and_goes_on(problem, two, monkeypatch, tmp_path, extra):
    monkeypatch.chdir(tmp_path)
    est, kw = _est(problem)
    kw.update(extra)
    whole = est.sample(**kw)
    est, _ = _est(problem)
    undo = _killer(monkeypatch, 15)
    with pytest.raises(stopped_chains.ChainsStopped) as e:
        est.sample(save=str(tmp_path / "chains.npz"), **kw)
    undo()
    text = str(e.value)
    assert "chain 2" in text and "memory" in text and "recover=" in text and "chains.stopped.npz" in text
    st = est.stopped_chains
    assert st is e.value.stopped and st.done[1] >= 14 and st.done[1] < 40
    for j, n in enumerate(st.done):
        assert np.array_equal(st.draws[j], whole.draws[j][:n])
    _same(est.sample(recover=st, **kw), whole)
    again = _est(problem)[0]
    monkeypatch.setattr(Estimation, "_parallel_workers", lambda *a: 1)        # as the message advises
    _same(again.sample(recover=e.value.path, **kw), whole)
    with pytest.raises(pydyn.estimation.EstimationError, match="number of draws"):
        again.sample(recover=st, **dict(kw, replic=50))


def test_file_without_save_and_loaded_chains(problem, two, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    est, kw = _est(problem)
    first = est.sample(**kw)
    whole = est.sample(load=first, replic=30, seed=3)
    undo = _killer(monkeypatch, 5, chain=0)
    with pytest.raises(stopped_chains.ChainsStopped):
        est.sample(load=first, replic=30, seed=3)
    undo()
    files = list(tmp_path.glob("pydyn_stopped_chains_*.npz"))
    assert len(files) == 1
    _same(est.sample(load=first, replic=30, seed=3, recover=files[0]), whole)


def test_other_samplers_refuse_recover(problem):
    est, kw = _est(problem)
    with pytest.raises(Exception, match="recover: only"):
        est.sample(method="hssmc", recover="x.npz", replic=5)


EST = ("estimation(order=1, datafile='fsdat_simul', nobs=192, mode_compute=0, mode_file='mode_in', loglinear, %s mh_replic=%d, "
       "mh_nblocks=2, mh_jscale=0.8, nodiagnostic, nograph);\n")


def _mod(folder, commands):
    src = (DATA / "mhf.mod").read_text()
    folder.mkdir(exist_ok=True)
    (folder / "mhf.mod").write_text(src[:src.index("estimation(order=1")] + commands)
    shutil.copy(DATA / "mode_in.mat", folder)
    shutil.copy(DATA.parent / "ad" / "fsdat_simul.m", folder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(folder / "mhf.mod"))


@pytest.mark.parametrize("second", [False, True])
def test_mh_recover_goes_on_from_the_last_draws(two, monkeypatch, tmp_path, second):
    """The files of the recovered run are those of the run without a stop."""
    a, b = tmp_path / "a", tmp_path / "b"
    first = EST % ("", 19)
    if second:
        _mod(a, first + EST % ("load_mh_file,", 31))
        _mod(b, first)
    else:
        _mod(a, EST % ("", 41))
    undo = _killer(monkeypatch, 15)
    with pytest.raises(Exception, match="mh_recover"):
        _mod(b, EST % (("load_mh_file,", 31) if second else ("", 41)))
    undo()
    assert (b / "mhf" / "metropolis" / "mhf_stopped_chains.mat").is_file()
    _mod(b, EST % ("mh_recover,", 31 if second else 41))
    names = sorted(p.name for p in (a / "mhf" / "metropolis").iterdir())
    assert sorted(p.name for p in (b / "mhf" / "metropolis").iterdir()) == names
    for n in names:
        if "_blck" in n:
            x, y = loadmat(a / "mhf" / "metropolis" / n), loadmat(b / "mhf" / "metropolis" / n)
            for k in ("x2", "logpo2", "accepted_draws_this_chain", "feval_this_chain"):
                assert np.array_equal(x[k], y[k]), (n, k)
            assert repr(x["LastSeeds"]) == repr(y["LastSeeds"])
