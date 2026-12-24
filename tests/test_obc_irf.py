"""DynareOBC's fast / mean / median IRFs and simulated moments (pydyn/obc_irf.py, docs/OBC_IRFS_MOMENTS.md): against
the real DynareOBC (reference/dynareobc_octave/irf), in cases where nothing binds, and the options."""
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn.obc import OBCError, RegimeOBC
from pydyn.obc_ho import HigherOrderNews
from pydyn.obc_irf import build_engine, simulated_moments
from pydyn.occbin import Occbin
from pydyn.simulate import simulate

REF = Path(os.environ.get("PYDYN_REF", str(Path(__file__).resolve().parent.parent / "reference"))) / "dynareobc_octave" / "irf"
NEWS = dict(obc_method="news", obc_horizon=32, obc_check_ahead=32)
NAMES = ["c", "pi", "R", "Rn", "a", "s", "z", "sn"]


def _model(d, text, name):
    (d / name).write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(d / name, extra_args=("output=third",)))


@pytest.fixture(scope="module")
def nks(tmp_path_factory):
    return Occbin(_model(tmp_path_factory.mktemp("irf"), (REF / "nks_occ.mod").read_text(), "nks_occ.mod"))


@pytest.fixture(scope="module")
def slack(tmp_path_factory):
    """The same model with both bounds far away: nothing ever binds."""
    text = (REF / "nks_occ.mod").read_text()
    for old, new in (("R = 1;", "R = 0.5;"), ("s = slb;", "s = 0.5;"), ("bind Rn < 1; relax Rn >= 1;", "bind Rn < 0.5; relax Rn >= 0.5;"),
                     ("bind sn < slb; relax sn >= slb;", "bind sn < 0.5; relax sn >= 0.5;")):
        assert old in text
        text = text.replace(old, new)
    return Occbin(_model(tmp_path_factory.mktemp("irfs"), text, "slack.mod"))


def _ref(tag):
    r = loadmat(REF / f"irf_{tag}.mat", squeeze_me=True, struct_as_record=False)
    r["names"] = [str(n).strip() for n in r["names"]]
    return r


def _check(ob, out, ref, atol=2e-15):
    """irfs, irfs without the bounds and offsets of DynareOBC for every variable it has."""
    m = ob.model
    seen = 0
    for (exo, _sign), v in out.items():
        for nm in ref["names"]:
            if nm in m._ie and hasattr(ref["irfs"], f"{nm}_{exo}"):
                j, key = m._ie[nm], f"{nm}_{exo}"
                np.testing.assert_allclose(v["piecewise"][:, j], getattr(ref["irfs"], key), rtol=0, atol=atol, err_msg=key)
                np.testing.assert_allclose(v["linear"][:, j], getattr(ref["irfs_nobound"], key), rtol=0, atol=atol, err_msg=key)
                np.testing.assert_allclose(v["offset"][j], np.atleast_1d(getattr(ref["offsets"], key))[0], rtol=0, atol=1e-14)
                seen += 1
    assert seen == len(out) * sum(nm in m._ie for nm in ref["names"] if hasattr(ref["irfs"], f"{nm}_e")) >= len(out) * 5


def _irf(ob, ref, method, order, **kw):
    if method != "fast":
        A = ref["allshocks"]                                        # (shock, period, replication); squeezed with one shock
        kw["obc_irf_shocks"] = (A[None] if A.ndim == 2 else A).transpose(2, 1, 0)
        kw["obc_irf_drop"] = int(ref["drop"])
    return ob.irf_occbin(24, shocksigns=("pos",), obc_irf=method, obc_irf_shock_scale=float(ref["shockscale"]),
                         obc_order=order, **{**NEWS, **kw})


@pytest.mark.parametrize("formulation", ["lcp", "regime"])
@pytest.mark.parametrize("tag,method,order", [("o1_fast", "fast", 1), ("o2_fast", "fast", 2), ("o2_fast_scale3", "fast", 2),
                                              ("o1_slow", "mean", 1), ("o2_slow", "mean", 2), ("o2_median", "median", 2)])
def test_irfs_match_dynareobc(nks, tag, method, order, formulation):
    ref = _ref(tag)
    out = _irf(nks, ref, method, order, obc_formulation=formulation)
    _check(nks, out, ref)
    assert max(np.abs(v["piecewise"] - v["linear"]).max() for v in out.values()) > 1e-3      # the bounds matter


def _inject(ob, ref, tag, order, **more):
    """DynareOBC's root of the conditional covariance and its Sobol points in the cubature solver."""
    kw = dict(NEWS, obc_order=order, obc_cubature=True, obc_cubature_regions=1, obc_qmc_level=6, obc_formulation="lcp",
              **more)
    h = build_engine(ob, kw).h
    R = np.real(ref["Rcc"])[h.news._order]
    np.testing.assert_allclose(h.R @ h.R.T, R @ R.T, rtol=0, atol=1e-16)
    own = h.R, h.xi
    h.R, h.xi = R, loadmat(REF / f"sob_irf_{tag}.mat")["sob"]
    return kw, h, own


@pytest.mark.parametrize("tag,method,order", [("o1_cub", "fast", 1), ("o2_cub", "fast", 2), ("o2_slowcub", "mean", 2)])
def test_cubature_irfs_match_dynareobc(nks, tag, method, order):
    ref = _ref(tag)
    kw, h, own = _inject(nks, ref, tag, order)
    try:
        _check(nks, _irf(nks, ref, method, order, **{k: v for k, v in kw.items() if k != "obc_order"}), ref)
    finally:
        h.R, h.xi = own


@pytest.mark.parametrize("order", [1, 2, 3])
def test_cubature_simulation_matches_dynareobc(nks, order):
    """300 periods with one-region cubature, where it does change the path (the fast IRFs above are barely affected by it)."""
    ref = _ref(f"o{order}_cub")
    kw, h, own = _inject(nks, ref, f"o{order}_cub", order)
    S = loadmat(REF / "shocks2.mat")["ShockSequence"].T[:, None, :]
    idx = [nks.model._ie[n] for n in ref["names"][:7]]
    try:
        eng = build_engine(nks, kw)
        sim = eng.simulate(S, eng.mean_state(1))[1][:, 0] + nks.ys
    finally:
        h.R, h.xi = own
    np.testing.assert_allclose(sim[:, idx], ref["endo"][:7].T, rtol=0, atol=5e-15)
    assert np.abs(ref["endo"][:7] - _ref(f"o{order}_fast")["endo"][:7]).max() > 5e-6


@pytest.mark.parametrize("formulation", ["lcp", "regime"])
@pytest.mark.parametrize("order", [1, 2])
def test_moments_match_dynareobc(nks, order, formulation):
    ref = _ref(f"o{order}_fast")
    mom = loadmat(REF / f"mom_o{order}_fast.mat", squeeze_me=True)
    names = ref["names"][:7]
    idx = [nks.model._ie[n] for n in names]
    S = loadmat(REF / "shocks2.mat")["ShockSequence"].T
    # DynareOBC's own DispMoments on DynareOBC's simulation
    own = simulated_moments(ref["endo"][:7].T, drop=int(ref["drop"]))
    np.testing.assert_allclose(own["mean"], mom["mean"], rtol=0, atol=5e-15)
    np.testing.assert_allclose(own["var"], mom["var"], rtol=0, atol=1e-18)
    for a, b in zip(own["autocorr"], mom["autocorr"]):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)
    # pydyn's simulation and its moments
    res = nks.simulate(S, periods=300, obc_order=order, obc_formulation=formulation, obc_moments=True, **NEWS)
    np.testing.assert_allclose(res.piecewise[100:][:, idx], ref["endo"][:7, 100:].T, rtol=0, atol=5e-15)
    mo = res.moments
    np.testing.assert_allclose(mo["mean"][idx], mom["mean"], rtol=0, atol=5e-15)
    np.testing.assert_allclose(mo["var"][np.ix_(idx, idx)], mom["var"], rtol=0, atol=1e-17)
    for a, b in zip(mo["autocorr"], mom["autocorr"]):
        np.testing.assert_allclose(a[np.ix_(idx, idx)], b, rtol=0, atol=1e-12)
    R, s = res.piecewise[100:, nks.model._ie["R"]], res.piecewise[100:, nks.model._ie["s"]]
    np.testing.assert_allclose(mo["binding_share"], [np.mean(R < 1 + 1e-12), np.mean(s < 0.999 + 1e-12)])
    assert 0 < mo["binding_share"][0] < 1 and mo["nobs"] == 200


def test_moment_formulae():
    """Skewness, excess kurtosis, standard deviation and correlation as DynareOBC defines them (divisor T)."""
    y = np.random.default_rng(0).standard_exponential((500, 3))
    m = simulated_moments(y, drop=10)
    d = y[10:] - y[10:].mean(axis=0)
    s2 = (d ** 2).mean(axis=0)
    np.testing.assert_allclose(m["std"], np.sqrt(s2))
    np.testing.assert_allclose(m["skewness"], (d ** 3).mean(axis=0) / s2 ** 1.5)
    np.testing.assert_allclose(m["kurtosis"], (d ** 4).mean(axis=0) / s2 ** 2 - 3)
    np.testing.assert_allclose(m["corr"], np.corrcoef(y[10:].T))
    with pytest.raises(ValueError, match="at least"):
        simulated_moments(y, drop=496)


@pytest.mark.parametrize("order", [1, 2])
def test_never_binding_moments_are_pydyn_moments(slack, order):
    S = np.random.default_rng(5).standard_normal((250, 2)) * 0.5
    a = slack.simulate(S, periods=250, obc_method="news", obc_order=order, obc_moments=True)
    b = slack.simulate(S, periods=250, obc_method="news", obc_order=order)
    assert a.moments["binding_share"].tolist() == [0.0, 0.0]
    np.testing.assert_allclose(a.piecewise, b.linear, rtol=0, atol=1e-13)
    np.testing.assert_allclose(a.moments["var"], simulated_moments(b.linear, drop=100)["var"], rtol=0, atol=1e-18)


# ------------------------------------------------------------------------------------------------ nothing binds
def _pieces(ob):
    h = HigherOrderNews(ob.model, order=2, horizon=32, check_ahead=32)
    return h, build_engine(ob, dict(NEWS, obc_order=2))


def _shock(ob, nm):
    Sig = np.asarray(ob.model.Sigma_e, float)
    w, V = np.linalg.eigh(Sig + 1e-14 * np.eye(2))
    return ((V * np.sqrt(w)) @ V.T)[:, ob.model._ix[nm]]


def _expected(h, y1, y2, W, T):
    """E of the pruned second-order path (DR order) from first-order y1, second-order y2 and E[x1 x1'] = W."""
    out = []
    for t in range(T):
        if t:
            y2 = h.ghx @ y2[h.ist] + 0.5 * h.ghxx @ W.ravel() + h.c2
            y1 = h.ghx @ y1[h.ist]
            W = h.ghxs @ W @ h.ghxs.T + h.ghus @ h.Sigma @ h.ghus.T
        v = np.empty(h.n)
        v[h.ov] = y1 + y2
        out.append(v)
    return np.array(out)


@pytest.mark.parametrize("method", ["fast", "mean", "median"])
def test_never_binding_order_one_is_the_linear_irf(slack, method):
    ob = slack
    kw = {} if method == "fast" else dict(obc_irf_replications=7, obc_irf_drop=20)
    out = ob.irf_occbin(30, obc_irf=method, obc_method="news", **kw)
    for (nm, sign), v in out.items():
        y, lin = ob.Q @ _shock(ob, nm) * (1 if sign == "pos" else -1), []
        for _ in range(30):
            lin.append(y)
            y = ob.P @ y
        np.testing.assert_allclose(v["piecewise"], np.array(lin), rtol=0, atol=1e-13)
        np.testing.assert_allclose(v["linear"], np.array(lin), rtol=0, atol=1e-13)


def test_never_binding_order_two(slack):
    """Fast IRF = the analytic generalised IRF of the pruned second-order model; mean IRF = the average difference of two
    pruned simulations with the same draws, within its Monte Carlo error of the same."""
    ob = slack
    h, eng = _pieces(ob)
    T, Rn, drop, nm = 20, 4000, 30, "e"
    e = _shock(ob, nm)
    V = eng.V
    u = h.ghus @ e
    y1 = h.ghu @ e
    m2 = eng.m2
    # analytic: E[y | e ADDED to the draw of period 1] - E[y]  (the shock is added to the random one, not put in its place)
    mean = np.empty(h.n)
    mean[h.ov] = m2
    girf = _expected(h, y1, m2 + 0.5 * h.ghuu @ np.outer(e, e).ravel(), V + np.outer(u, u), T) - mean
    fast = ob.irf_occbin(T, exo_names=[nm], shocksigns=("pos",), obc_irf="fast", obc_order=2, obc_method="news")[(nm, "pos")]
    np.testing.assert_allclose(fast["piecewise"], girf, rtol=0, atol=1e-13)
    linear = ob.irf_occbin(T, exo_names=[nm], shocksigns=("pos",), obc_irf="fast", obc_method="news")[(nm, "pos")]
    assert np.abs(girf - linear["piecewise"]).max() > 1e-5                          # second order matters
    # Monte Carlo
    S = np.random.default_rng(11).standard_normal((Rn, drop + T, 2))
    Sig = np.asarray(ob.model.Sigma_e, float)
    w_, V_ = np.linalg.eigh(Sig)
    S = S @ ((V_ * np.sqrt(w_)) @ V_.T)
    out = ob.irf_occbin(T, exo_names=[nm], shocksigns=("pos",), obc_irf="mean", obc_order=2, obc_method="news",
                        obc_irf_shocks=S, obc_irf_drop=drop)[(nm, "pos")]

    def pruned(shocks):
        a, b = np.zeros((h.n, Rn)), np.repeat(m2[:, None], Rn, axis=1)
        path = []
        for t in range(drop + T):
            x, x2, s = a[h.ist], b[h.ist], shocks[:, t].T
            b = h.ghx @ x2 + 0.5 * (h.ghxx @ np.einsum("ir,jr->ijr", x, x).reshape(-1, Rn)
                                    + h.ghuu @ np.einsum("ir,jr->ijr", s, s).reshape(-1, Rn)
                                    + 2 * h.ghxu @ np.einsum("ir,jr->ijr", x, s).reshape(-1, Rn) + h.ghs2[:, None])
            a = h.ghx @ x + h.ghu @ s
            v = np.empty((h.n, Rn))
            v[h.ov] = a + b
            path.append(v.T)
        return np.array(path)[drop:]
    hit = S.copy()
    hit[:, drop] += e
    diff = pruned(hit) - pruned(S)
    np.testing.assert_allclose(out["piecewise"], diff.mean(axis=1), rtol=0, atol=1e-13)
    se = diff.std(axis=1, ddof=1) / np.sqrt(Rn)
    assert np.all(np.abs(out["piecewise"] - girf) <= 4.5 * se + 1e-12)
    assert se.max() < 0.02 * np.abs(girf).max()


# ------------------------------------------------------------------------------------------------ the two constraints
def test_order_two_lcp_gap_with_two_constraints(nks):
    """The precomputed gap map equals the gap of the expected path (its second-order constant was permuted)."""
    h = HigherOrderNews(nks.model, order=2, horizon=32, check_ahead=32, obc_formulation="lcp")
    rng = np.random.default_rng(1)
    y1, y2, o = h.ghu @ rng.standard_normal(2), 1e-4 * rng.standard_normal(h.n), np.zeros(h.n)
    np.testing.assert_allclose(h.gap_from_state(y1, y2, o, o, np.zeros(2)),
                               h.gap_path(h.expected_path(y1, y2, o), o, np.zeros(2)), rtol=0, atol=1e-15)


@pytest.mark.parametrize("method", ["fast", "mean"])
def test_cubature_formulations_and_regions(nks, method):
    """Full cubature average: LCP and regime formulations agree within integration noise; one region and all points differ."""
    kw = dict(obc_irf=method, obc_method="news", obc_order=2, obc_cubature=True, obc_qmc_level=7, exo_names=["e"],
              shocksigns=("pos",))
    if method == "mean":
        kw.update(obc_irf_replications=3, obc_irf_drop=20)
    a = nks.irf_occbin(12, obc_formulation="lcp", **kw)[("e", "pos")]["piecewise"]
    b = nks.irf_occbin(12, obc_formulation="regime", **kw)[("e", "pos")]["piecewise"]
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-4)
    j = nks.model._ie["R"]
    assert np.abs(a[:, j] - b[:, j]).max() < 0.05 * np.abs(a[:, j]).max()


# --------------------------------------------------------------------------- order 3 and obc_linearisation
@pytest.fixture(scope="module")
def one(tmp_path_factory):
    """One constraint, smoothing on the policy rate (reference/dynareobc_octave/nks_occ.mod)."""
    return Occbin(_model(tmp_path_factory.mktemp("irf1"), (REF.parent / "nks_occ.mod").read_text(), "nks_occ.mod"))


@pytest.mark.parametrize("formulation", ["lcp", "regime"])
@pytest.mark.parametrize("model,tag,method", [("nks", "o3_fast", "fast"), ("nks", "o3_slow", "mean"), ("nks", "o3_median", "median"),
                                              ("one", "one_o3_fast", "fast"), ("one", "one_o3_slow", "mean")])
def test_order_three_irfs_match_dynareobc(request, model, tag, method, formulation):
    ob = request.getfixturevalue(model)
    ref = _ref(tag)
    _check(ob, _irf(ob, ref, method, 3, obc_formulation=formulation), ref)
    two = _irf(ob, ref, method, 2, obc_formulation=formulation)
    with pytest.raises(AssertionError):                                            # third order matters at this tolerance
        _check(ob, two, ref)


@pytest.mark.parametrize("formulation", ["lcp", "regime"])
@pytest.mark.parametrize("tag,method,order,lin", [("o2_rss_fast", "fast", 2, "rss"), ("o2_mean_slow", "mean", 2, "mean"),
                                                  ("o3_rss_slow", "mean", 3, "rss")])
def test_linearised_irfs_match_dynareobc(nks, tag, method, order, lin, formulation):
    """obc_linearisation: the IRFs are first order around the point, and so are the offsets."""
    ref = _ref(tag)
    _check(nks, _irf(nks, ref, method, order, obc_formulation=formulation, obc_linearisation=lin), ref)


@pytest.mark.parametrize("tag,method,order,lin", [("o3_cub", "fast", 3, "steady_state"), ("o3_slowcub", "mean", 3, "steady_state"),
                                                  ("o2_slowcub8", "mean", 2, "steady_state"), ("o2_mean_cub", "fast", 2, "mean")])
def test_order_three_and_linearised_cubature_irfs(nks, tag, method, order, lin):
    ref = _ref(tag)
    kw, h, own = _inject(nks, ref, tag, order, obc_linearisation=lin)
    try:
        _check(nks, _irf(nks, ref, method, order, **{k: v for k, v in kw.items() if k != "obc_order"}), ref)
    finally:
        h.R, h.xi = own


def test_order_three_simulation_and_moments(one):
    """DynareOBC's simulation behind the moments (300 periods, 100 dropped): the pruning starts no longer differ."""
    ref = _ref("one_o3_fast")
    S = loadmat(REF.parent / "shocks.mat")["ShockSequence"].reshape(-1, 1)
    res = one.simulate(S, periods=300, obc_order=3, obc_moments=True, **NEWS)
    idx = [one.model._ie[n] for n in ref["names"][:5]]
    np.testing.assert_allclose(res.piecewise[100:][:, idx], ref["endo"][:5, 100:].T, rtol=0, atol=1e-13)
    np.testing.assert_allclose(res.moments["mean"][idx], ref["endo"][:5, 100:].mean(axis=1), rtol=0, atol=1e-13)


@pytest.mark.parametrize("method", ["fast", "mean"])
def test_order_three_never_binding_is_the_pruned_girf(slack, method):
    """pydyn's own pruned third-order simulation (``simulate(order=3, pruning=True)``). 'mean': the same draws, the same
    numbers. 'fast': the analytic generalised IRF, against the average over antithetic draws."""
    ob = slack
    h = HigherOrderNews(ob.model, order=3, horizon=32, check_ahead=32)
    T, drop, Rn = 12, 40, 6 if method == "mean" else 20000
    e = _shock(ob, "e")
    w, V = np.linalg.eigh(np.asarray(ob.model.Sigma_e, float))
    S = np.random.default_rng(3).standard_normal((Rn, drop + T, 2))
    if method == "fast":
        S = np.concatenate([S, -S])
    S = S @ ((V * np.sqrt(w)) @ V.T)
    Rn = len(S)

    def pruned(shocks):
        """The third-order recursion for all replications at once (checked below against ``simulate``)."""
        x = [np.zeros((h.n, Rn)) for _ in range(3)]
        out = []
        for t in range(drop + T):
            x1, x2, x3, u = x[0][h.ist], x[1][h.ist], x[2][h.ist], shocks[:, t].T

            def k(a, b):
                return np.einsum("ir,jr->ijr", a, b).reshape(-1, Rn)
            x3n = (h.ghx @ x3 + h.ghxx @ k(x1, x2) + h.ghxu @ k(x2, u)
                   + (h.dr["ghxxx"] @ k(k(x1, x1), x1) + h.ghuuu @ k(k(u, u), u)) / 6
                   + 0.5 * (h.ghxxu @ k(k(x1, x1), u) + h.ghxuu @ k(k(x1, u), u) + h.ghxss @ x1 + h.ghuss @ u))
            x2n = h.ghx @ x2 + 0.5 * (h.ghxx @ k(x1, x1) + h.ghuu @ k(u, u) + 2 * h.ghxu @ k(x1, u) + h.ghs2[:, None])
            x = [h.ghx @ x1 + h.ghu @ u, x2n, x3n]
            v = np.empty((h.n, Rn))
            v[h.ov] = x[0] + x[1] + x[2]
            out.append(v.T)
        return np.array(out)
    np.testing.assert_allclose(pruned(S)[:, 0], simulate(h.dr, S[0], order=3, pruning=True) - ob.ys, rtol=0, atol=1e-13)
    hit = S.copy()
    hit[:, drop] += e
    diff = pruned(hit)[drop:] - pruned(S)[drop:]
    kw = {} if method == "fast" else dict(obc_irf_shocks=S, obc_irf_drop=drop)
    out = ob.irf_occbin(T, exo_names=["e"], shocksigns=("pos",), obc_irf=method, obc_order=3, obc_method="news", **kw)[("e", "pos")]
    two = ob.irf_occbin(T, exo_names=["e"], shocksigns=("pos",), obc_irf=method, obc_order=2, obc_method="news", **kw)[("e", "pos")]
    third = np.abs(out["piecewise"] - two["piecewise"]).max()
    assert third > 1e-8
    if method == "mean":
        np.testing.assert_allclose(out["piecewise"], diff.mean(axis=1), rtol=0, atol=1e-13)
    else:
        pair = 0.5 * (diff[:, :Rn // 2] + diff[:, Rn // 2:])
        se = pair.std(axis=1, ddof=1) / np.sqrt(Rn // 2)
        assert np.all(np.abs(out["piecewise"] - pair.mean(axis=1)) <= 5 * se + 1e-12)


# ------------------------------------------------------------------------------------------------ options
def test_settings(nks):
    kw = dict(obc_irf="mean", obc_method="news", obc_irf_replications=5, obc_irf_drop=10, exo_names=["u"])
    a = nks.irf_occbin(8, **kw)
    assert set(a) == {("u", "pos"), ("u", "neg")} and a[("u", "pos")]["piecewise"].shape == (8, nks.n)
    np.testing.assert_array_equal(a[("u", "pos")]["piecewise"], nks.irf_occbin(8, **kw)[("u", "pos")]["piecewise"])
    b = nks.irf_occbin(8, obc_irf_seed=1, **kw)
    assert np.abs(a[("u", "pos")]["piecewise"] - b[("u", "pos")]["piecewise"]).max() > 0
    z = nks.irf_occbin(8, obc_irf_around_zero=True, **kw)
    assert not z[("u", "pos")]["offset"].any() and a[("u", "pos")]["offset"].any()
    np.testing.assert_array_equal(z[("u", "pos")]["piecewise"], a[("u", "pos")]["piecewise"])
    one = nks.irf_occbin(8, obc_irf="mean", obc_method="news", obc_irf_replications=1, obc_irf_drop=0, exo_names=["u"])
    two = nks.irf_occbin(8, obc_irf="mean", obc_method="news", obc_irf_drop=0, obc_irf_shocks=np.zeros((1, 8, 2)),
                         exo_names=["u"])                                  # one replication: no future shocks
    np.testing.assert_array_equal(one[("u", "pos")]["piecewise"], two[("u", "pos")]["piecewise"])


def test_default_is_occbin(nks):
    a = nks.irf_occbin(6)
    b = nks.irf_occbin(6, obc_irf="occbin")
    assert a[("e", "pos")]["piecewise"].shape == (7, nks.n) and "offset" not in a[("e", "pos")]
    np.testing.assert_array_equal(a[("e", "pos")]["piecewise"], b[("e", "pos")]["piecewise"])


def test_refusals(nks):
    irf = lambda **k: nks.irf_occbin(6, **{"obc_irf": "fast", "obc_method": "news", **k})       # noqa: E731
    for kw, msg in ((dict(obc_method="occbin"), "need obc_method='news'"), (dict(obc_selection="longest"), "obc_selection"),
                    (dict(obc_formulation="hybrid"), "formulation"), (dict(curb_retrench=True), "OccBin's own solver"),
                    (dict(shocksize=1.0), "obc_irf_shock_scale"), (dict(obc_irf_shocks=np.zeros((2, 3, 2))), "draws no shocks"),
                    (dict(obc_irf="mean", obc_irf_shocks=np.zeros((2, 3, 2))), "shape"), (dict(obc_irf="average"), "obc_irf"),
                    (dict(obc_irf="mean", obc_irf_replications=0), "obc_irf_replications")):
        with pytest.raises((ValueError, NotImplementedError), match=msg):
            irf(**kw)
    with pytest.raises(ValueError, match="need obc_irf"):
        nks.irf_occbin(6, obc_irf_replications=3)
    S = np.zeros((20, 2))
    with pytest.raises(ValueError, match="shocks in every simulated period"):
        nks.simulate(S, periods=40, obc_moments=True)
    with pytest.raises(ValueError, match="too few"):
        nks.simulate(S, periods=20, obc_moments=True)
    with pytest.raises(ValueError, match="obc_milp_time_limit needs"):
        nks.simulate(S, periods=20, obc_milp_time_limit=1)
    with pytest.raises(ValueError, match="obc_milp_time_limit"):
        nks.simulate(S, periods=20, obc_method="news", obc_milp_time_limit=-1)


def test_mod_file_stores_irfs_and_moments(tmp_path, nks):
    text = (REF / "nks_occ.mod").read_text() + (
        "occbin_setup;\nshocks(surprise);\nvar e; periods 1; values 2;\nend;\n"
        "options_.occbin.obc_method = 'news';\noptions_.occbin.obc_irf = 'mean';\noptions_.occbin.obc_irf_replications = 4;\n"
        "options_.occbin.obc_irf_drop = 10;\noptions_.occbin.obc_irf_periods = 9;\noptions_.occbin.obc_moments = true;\n"
        "options_.occbin.obc_moments_periods = 150;\noptions_.occbin.obc_moments_drop = 30;\n"
        "options_.occbin.obc_milp_time_limit = 12;\noccbin_solver;\n")
    (tmp_path / "m.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*S-matrix.*")
        res = pydyn.dynare(tmp_path / "m.mod")
    occ = res.oo_["occbin"]
    ref = nks.irf_occbin(9, shocksigns=("pos",), obc_irf="mean", obc_method="news", obc_irf_replications=4, obc_irf_drop=10)
    j = nks.model._ie["R"]
    np.testing.assert_allclose(np.ravel(occ["irfs"]["R_e"]), ref[("e", "pos")]["piecewise"][:, j], rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.ravel(occ["irfs_without_bounds"]["R_u"]), ref[("u", "pos")]["linear"][:, j], atol=1e-15)
    assert float(np.ravel(occ["irfs_offsets"]["R_e"])[0]) == ref[("e", "pos")]["offset"][j]
    mo = occ["moments"]
    assert float(np.ravel(mo["nobs"])[0]) == 120 and np.asarray(mo["var"]).shape == (nks.n, nks.n)
    assert np.ravel(mo["binding_share"]).shape == (2,) and len(mo["autocorr"].items) == 5
    assert np.asarray(occ["simul"]["piecewise"]).shape[1] == nks.n
    assert "irfs" not in res.oo_ and "mean" not in res.oo_                     # stoch_simul's fields are left alone


def test_time_limit_message_and_default(nks, monkeypatch):
    """A search the limit stops says so, says it proves nothing and how to extend it; the limit is per call."""
    import pydyn.obc as obc

    class Res:
        status, x, success = 1, None, False
    monkeypatch.setattr(obc, "milp", lambda *a, **k: Res())
    rb = RegimeOBC(nks, horizon=8, check_ahead=8)
    rb.milp_time_limit = 0.25
    with pytest.raises(OBCError, match="cut short") as e:
        rb._milp(np.zeros((rb.N + 1, nks.n)), np.zeros(len(rb.cols) * rb.T))
    assert "obc_milp_time_limit = 0.25 s" in str(e.value) and "NOT a proof" in str(e.value) and e.value.status == "not_converged"
    nks.simulate(np.zeros((2, 2)), periods=2, obc_method="news", obc_formulation="regime", obc_milp_time_limit=0.5)
    solver = nks._news[(40, 200, "regime")]
    assert solver.milp_time_limit == 0.5
    nks.simulate(np.zeros((2, 2)), periods=2, obc_method="news", obc_formulation="regime")
    assert solver.milp_time_limit == obc.REGIME_MILP_TIME_LIMIT
    nks.simulate(np.zeros((2, 2)), periods=2, obc_method="news", obc_formulation="regime", obc_milp_time_limit="inf")
    assert np.isinf(solver.milp_time_limit)
