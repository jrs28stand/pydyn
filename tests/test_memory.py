"""Memory: a likelihood gives its memory back when it returns, without Python's collector; the store of OccBin's rules has a limit, and what
is freed and computed again has the same bits.  (Found in a Smets-Wouters estimation with the inversion filter, 30 December 2026: 0.6 GB
per wild parameter vector stayed until the collector ran.)"""
import gc
import os
import shutil
import warnings
import weakref
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import _memory
from pydyn import occbin_kernel as ok
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation, _Rejected

REF = Path(os.environ.get("PYDYN_REF", str(Path(__file__).resolve().parent.parent / "reference")))
IVF = {"occbin": {"likelihood_inversion_filter": True}}


def _model(tmp, name="occest_nkm.mod"):
    shutil.copy(REF / name, tmp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(tmp / name))


@pytest.fixture(scope="module")
def nkm(tmp_path_factory):
    r = loadmat(REF / "occest_nkm_lik.mat", squeeze_me=True)
    X = np.atleast_2d(r["X"])
    return _model(tmp_path_factory.mktemp("mem")), np.array(r["data"], float), (X if X.shape[0] == 9 else X.T)[:, 0]


def _estimation(nkm, **kw):
    m, data, _ = nkm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=len(data), first_obs=1, **kw)


@pytest.fixture
def made(monkeypatch):
    """Weak references to every Occbin made, with the collector off."""
    refs, init = [], Occbin.__init__

    def new(self, *a, **k):
        init(self, *a, **k)
        refs.append(weakref.ref(self))
    monkeypatch.setattr(Occbin, "__init__", new)
    gc.collect()
    gc.disable()
    yield refs
    gc.enable()


@pytest.fixture
def stores(monkeypatch):
    """What the stores of the compiled solvers were when they were freed."""
    seen, old = [], ok.Core.__del__

    def delete(self):
        if getattr(self, "h", None):
            seen.append(self.store())
        old(self)
    monkeypatch.setattr(ok.Core, "__del__", delete)
    return seen


CASES = {"pkf": {}, "inversion": IVF, "inversion news": dict(IVF, obc_method="news"), "enkf": dict(obc_filter="enkf", obc_method="news"),
         "enkf importance": dict(obc_filter="enkf", obc_method="news", obc_enkf_density="importance", obc_enkf_members=100),
         "particle": dict(obc_filter="particle", obc_method="news", obc_pf_particles=100),
         "particle order 2": dict(obc_filter="particle", obc_method="news", obc_pf_particles=100, obc_order=2),
         "particle lcp": dict(obc_filter="particle", obc_method="news", obc_pf_particles=100, obc_formulation="lcp")}


@pytest.mark.parametrize("regroup", ["1", "0"])
@pytest.mark.parametrize("case", CASES)
def test_freed_without_the_collector(nkm, made, monkeypatch, case, regroup):
    if regroup == "0" and case.startswith(("enkf", "particle")):
        pytest.skip("same Python objects")
    monkeypatch.setenv("PYDYN_REGROUP", regroup)
    e, g = _estimation(nkm, **CASES[case]), np.random.default_rng(3)
    if "obc_filter" in CASES[case]:                                        # (these filters need measurement errors)
        cov, H = e.covariances, np.diag(.01 * np.nanvar(nkm[1], axis=0))
        e.covariances = lambda theta: (cov(theta)[0], H)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = 0
        for i in range(4):
            made.clear()
            try:
                r = e.run_filter(nkm[2] * (1 + (0 if i == 0 else .15) * g.standard_normal(9)), periods=False)
                values += bool(np.isfinite(r.LIK))
                del r
            except _Rejected:
                pass
            e.last_news_solver = None                                      # (the last one is kept for the user)
            assert made and [r for r in made if r() is not None] == []
    assert values


def test_simulations_freed_without_the_collector(nkm, made):
    m = nkm[0]
    S = np.random.default_rng(1).standard_normal((20, m.n_exo)) * np.sqrt(np.diag(np.array(m.Sigma_e, float)))
    for kw in ({}, dict(obc_method="news"), dict(obc_method="news", obc_formulation="regime"), dict(obc_method="news", obc_formulation="hybrid"),
               dict(obc_method="news", obc_order=2)):
        ob = Occbin(m)
        a = ob.simulate(S, periods=20, **kw).piecewise
        assert np.array_equal(ob.simulate(S, periods=20, **kw).piecewise, a)                   # the kept solver
        del ob
        assert [r for r in made if r() is not None] == []


def test_the_core_does_not_keep_the_occbin(nkm):
    ob = Occbin(nkm[0])
    c = ok.core(ob)
    if c is None:
        pytest.skip("no kernels")
    assert c.ob is ob and ok.core(weakref.proxy(ob)) is c
    del ob
    with pytest.raises(ReferenceError):
        c.ob


#: parameter vectors: ordinary ones and wild ones, with thousands of rules
def _vectors(theta):
    g = np.random.default_rng(1)
    X = [theta * (1 + .3 * g.standard_normal(9)) for _ in range(97)]
    return [theta] + [X[i] for i in (2, 9, 16, 42, 69, 95)]


def _values(e, X):
    out = []
    for x in X:
        try:
            r = e.run_filter(x)
            out.append((r.LIK, np.array(r.lik).tobytes(), repr(getattr(r, "regimes", None))))
        except _Rejected as exc:
            out.append(str(exc))
    return out


@pytest.mark.parametrize("regroup", ["1", "0"])
@pytest.mark.parametrize("filt", ["pkf", "inversion"])
def test_a_full_store_changes_nothing(nkm, stores, monkeypatch, filt, regroup):
    """Limits down to one byte: same bits, the limit is kept to (but for the rules of the guess at work), and the kernel does not give up."""
    if ok._library() is None:
        pytest.skip("no kernels")
    monkeypatch.setenv("PYDYN_REGROUP", regroup)
    e, X = _estimation(nkm, **CASES[filt]), _vectors(nkm[2])
    n, nx = nkm[0].n_endo if hasattr(nkm[0], "n_endo") else len(nkm[0].endo_names), nkm[0].n_exo
    path = 400 * 8 * (n * (n + nx + 1) + n * (n + 1))                        # the largest rules of one guess
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = _values(e, X)
        assert len(stores) >= 5 and stores[0]["trims"] == 0 and max(s["nodes"] for s in stores) > 2000
        gave_up = []
        run = ok.Ivf.run
        monkeypatch.setattr(ok.Ivf, "run", lambda self, *a: (run(self, *a), gave_up.append(self.stopped))[0])
        for limit in (1, 200_000, 2_000_000):
            del stores[:]
            monkeypatch.setattr(Occbin, "rule_memo_bytes", limit)
            assert _values(e, X) == base
            assert sum(s["trims"] for s in stores) > 0 and max(s["most"] for s in stores) <= limit + path
        assert not any(gave_up)


def test_both_stores_share_the_limit(nkm, monkeypatch):
    m = nkm[0]
    monkeypatch.setattr(Occbin, "rule_memo_bytes", 300_000)
    ob = Occbin(m)
    c = ok.core(ob)
    if c is None:
        pytest.skip("no kernels")
    g = np.random.default_rng(0)
    S = g.standard_normal((60, m.n_exo)) * np.sqrt(np.diag(np.array(m.Sigma_e, float))) * 3
    free = Occbin(m)
    free.rule_memo_bytes = 2 ** 28
    for i in range(30):
        ind = g.random((12, ob.k)) < .5
        ind[-1] = False
        for x, y in zip(ob.rules(ind), free.rules(ind)):                     # the store in Python
            assert all(np.array_equal(p, q) for p, q in zip(x, y))
        try:
            a = ob.simulate(S[i:i + 20], periods=20).piecewise               # that of the kernel
        except pydyn.occbin.OccbinError:
            continue
        assert np.array_equal(a, free.simulate(S[i:i + 20], periods=20).piecewise)
        n = m.n_exo + ob.n + 1
        assert ob._rule_bytes <= 300_000 and ob._rule_bytes + c.store()["bytes"] <= 300_000 + 400 * 8 * 2 * ob.n * n


def test_finished_runs_are_collected(monkeypatch):
    size = [10 ** 9]
    monkeypatch.setattr(_memory, "resident", lambda: size[0])                # (the real one depends on what the allocator still holds)
    monkeypatch.setattr(_memory, "_seen", [None])
    monkeypatch.setattr(gc, "isenabled", lambda: True)
    assert not _memory.collect_finished_runs()                               # the first run

    class Run:
        pass
    r = Run()
    r.itself = r
    gone = weakref.ref(r)
    del r
    size[0] += _memory.GROWTH - 1
    assert not _memory.collect_finished_runs()
    size[0] += 1
    assert _memory.collect_finished_runs() and gone() is None
    assert not _memory.collect_finished_runs()                               # nothing new
    size[0] = None                                                           # a system that does not say: every run
    assert _memory.collect_finished_runs()
    monkeypatch.setattr(gc, "isenabled", lambda: False)
    assert not _memory.collect_finished_runs()
