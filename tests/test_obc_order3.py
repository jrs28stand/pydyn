"""``obc_order = 3`` (``pydyn.obc_ho3``) and ``obc_pruning``: against the real DynareOBC (reference/dynareobc_octave/README.md), pydyn's own
pruned simulation (validated against Dynare 7.2) and an exact quadrature of the expected path."""
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn.obc_ho import HigherOrderNews
from pydyn.occbin import Occbin
from pydyn.simulate import simulate

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference" / "dynareobc_octave"
_cache = {}


def model(path, extra=""):
    if (path, extra) not in _cache:
        d = Path(tempfile.mkdtemp(prefix="o3_"))
        (d / path.name).write_text(path.read_text() + extra)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _cache[path, extra] = pydyn.Model(pydyn.run_preprocessor(d / path.name, extra_args=("output=third",)))
    return _cache[path, extra]


def nk(name="nk"):
    return model(REF / f"{name}_occ.mod")


S = loadmat(REF / "shocks.mat", squeeze_me=True)["ShockSequence"].reshape(-1, 1)
HZ = dict(horizon=32, check_ahead=32)


def ref(m, name):
    r = loadmat(REF / name, squeeze_me=True)
    names = [str(n).strip() for n in r["names"]]
    return r, r["endo"][[names.index(n) for n in m.endo_names]].T


@pytest.mark.parametrize("name,prefix", [("nk", ""), ("nks", "nks_")])
@pytest.mark.parametrize("form", ["lcp", "regime"])
def test_order3_matches_dynareobc(name, prefix, form):
    m = nk(name)
    r, E = ref(m, f"{prefix}ref_o3.mat")
    h = HigherOrderNews(m, order=3, pruning="lan_meyer_gohde", obc_formulation=form, **HZ)
    np.testing.assert_allclose(h.simulate(S)["with_bound"], E, rtol=0, atol=1e-13)
    assert np.abs(E - ref(m, f"{prefix}ref_o2.mat")[1]).max() > 1e-6


@pytest.mark.parametrize("order", [2, 3])
def test_pruning_differs_only_at_the_start(order):
    """Endogenous state: the default (stoch_simul) start differs from DynareOBC's for the first periods only."""
    m = nk("nks")
    _, E = ref(m, f"nks_ref_o{order}.mat")
    d = np.abs(HigherOrderNews(m, order=order, **HZ).simulate(S)["with_bound"] - E).max(axis=1)
    assert 1e-5 < d[0] < 1e-3 and d[40:].max() < 1e-11
    X = HigherOrderNews(m, order=order, pruning="lan_meyer_gohde", **HZ).simulate(S)["with_bound"]
    np.testing.assert_allclose(X, E, rtol=0, atol=1e-13)


@pytest.mark.parametrize("name,prefix,order,sob", [("nk", "", 3, "sob_o2cub.mat"), ("nks", "nks_", 2, "nks_sob.mat"),
                                                  ("nks", "nks_", 3, "nks_sob.mat")])
def test_cubature_matches_dynareobc(name, prefix, order, sob):
    """DynareOBC counts a point as relevant at its tolerance eps^(1/4) (relative), pydyn at 1e-8: with DynareOBC's rule put in, the
    runs agree to rounding; with pydyn's rule they differ by up to 8e-6 on the endogenous-state model."""
    m = nk(name)
    r, E = ref(m, f"{prefix}ref_o{order}cub.mat")
    h = HigherOrderNews(m, order=order, cubature=True, qmc_level=9, regions=1, pruning="lan_meyer_gohde", **HZ)
    Rd = np.real(r["Rcc"])
    np.testing.assert_allclose(h.R @ h.R.T, Rd @ Rd.T, rtol=0, atol=1e-16)
    h.R, h.xi = Rd, loadmat(REF / sob)["x"]
    assert np.abs(h.simulate(S)["with_bound"] - E).max() < 2e-5
    tol = np.finfo(float).eps ** 0.25

    def relevant(q):
        P = q[:, None] + h.R @ h.xi
        sup = np.abs(P).max(axis=0)
        sup[sup < tol] = 1
        return np.flatnonzero(~(P / sup >= -tol).all(axis=0))
    h._relevant_points = relevant
    np.testing.assert_allclose(h.simulate(S)["with_bound"], E, rtol=0, atol=1e-13)


@pytest.mark.parametrize("name,prefix", [("nk", ""), ("nks", "nks_")])
@pytest.mark.parametrize("lin", ["rss", "mean"])
def test_linearisation_over_order3_matches_dynareobc(name, prefix, lin):
    m = nk(name)
    r, E = ref(m, f"{prefix}ref_o3{lin}.mat")
    for form in ("lcp", "regime"):
        h = HigherOrderNews(m, order=3, linearisation=lin, obc_formulation=form, **HZ)
        if form == "lcp":
            np.testing.assert_allclose(h.news.Mo[:, :32], r["M"][:64], rtol=0, atol=1e-13)
        np.testing.assert_allclose(h.simulate(S)["with_bound"], E, rtol=0, atol=1e-13)


def _random_components(h, seed=1):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=h.n) * s for s in (0.02, 1e-3, 1e-4, 1e-3, 0.01)] + [rng.normal(size=h.ghu.shape[1]) * 0.01]


@pytest.mark.parametrize("name", ["nk", "nks"])
def test_fast_maps_equal_the_direct_recursion(name):
    m = nk(name)
    h = HigherOrderNews(m, order=3, obc_formulation="lcp", **HZ)
    y1, y2, y3, o, prev, u = _random_components(h)
    a = h.gap_from_state(y1, y2, o, prev, u, y3=y3)
    np.testing.assert_allclose(a, h.gap_path(h.expected_path(y1, y2, o, y3=y3), prev, u), rtol=0, atol=1e-14)
    g = HigherOrderNews(m, order=3, obc_formulation="regime", **HZ)
    for x, z in zip(g.inputs_from_state(y1, y2, o, prev, u, y3=y3), g.inputs_direct(y1, y2, o, prev, u, y3=y3)):
        np.testing.assert_allclose(x, z, rtol=0, atol=1e-14)


def test_expected_path_equals_quadrature():
    """Independent of the moment recursion: Gauss-Hermite (3 nodes, exact for the cubic) over every future shock path, 5 periods."""
    m = nk("nks")
    h = HigherOrderNews(m, order=3, **HZ)
    y1, y2, y3 = _random_components(h)[:3]
    nodes, w = np.polynomial.hermite_e.hermegauss(3)
    w = w / w.sum()
    sd, K = np.sqrt(h.Sigma[0, 0]), 5
    E = np.zeros((K + 1, h.n))

    def rec(k, a, b, c, p):
        E[k] += p * (a + b + c)
        if k < K:
            x1, x2, x3 = a[h.ist], b[h.ist], c[h.ist]
            for z, q in zip(nodes, w):
                u = np.array([sd * z])
                b1 = h.ghx @ x2 + 0.5 * (h.ghxx @ np.kron(x1, x1) + h.ghuu @ np.kron(u, u) + 2 * h.ghxu @ np.kron(x1, u) + h.ghs2)
                rec(k + 1, h.ghx @ x1 + h.ghu @ u, b1, h.step3(x1, x2, x3, u), p * q)
    rec(0, y1, y2, y3, 1.0)
    full = np.empty_like(E)
    full[:, h.ov] = E
    np.testing.assert_allclose(h.expected_path(y1, y2, np.zeros(h.n), y3=y3)[:K + 1], full, rtol=0, atol=1e-14)


def test_never_binding_is_the_pruned_simulation():
    m = nk("nks")
    h = HigherOrderNews(m, order=3, **HZ)
    r = h.simulate(S * 0.05)
    assert not r["wedges"].any()
    np.testing.assert_allclose(r["with_bound"], simulate(h.dr, S * 0.05, order=3, pruning=True), rtol=0, atol=1e-14)


def test_without_a_third_component_it_is_order_two():
    """With the state rows of the second-order coefficients zero the second component of the states is zero; with the third derivatives
    zero as well the third component vanishes, and order 3 must equal order 2 (which still has second-order terms)."""
    m = nk("nks")
    h3, h2 = HigherOrderNews(m, order=3, **HZ), HigherOrderNews(m, order=2, **HZ)
    for h in (h2, h3):
        for nm in ("ghxx", "ghxu", "ghuu", "ghs2"):
            A = getattr(h, nm).copy()
            A[h.ist] = 0
            setattr(h, nm, A)
        h.c2 = 0.5 * (h.ghuu @ h.Sigma.ravel() + h.ghs2)
        h.ghxx_s = h._fold(h.ghxx.reshape(h.n, len(h.ist), len(h.ist)))
    for nm in ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss", "ghxxx_s", "M1"):
        setattr(h3, nm, getattr(h3, nm) * 0)
    h2._build_gap_maps()
    h3._build_gap_maps()
    a = h3.simulate(S)["with_bound"]
    np.testing.assert_allclose(a, h2.simulate(S)["with_bound"], rtol=0, atol=1e-14)
    assert np.abs(a - HigherOrderNews(m, order=1, **HZ).simulate(S)["with_bound"]).max() > 1e-4


@pytest.mark.parametrize("name", ["nk", "nks"])
def test_regime_equals_lcp_with_cubature(name):
    m = nk(name)
    kw = dict(order=3, cubature=True, qmc_level=7, **HZ)
    a = HigherOrderNews(m, obc_formulation="lcp", **kw).simulate(S[:60])["with_bound"]
    b = HigherOrderNews(m, obc_formulation="regime", **kw).simulate(S[:60])["with_bound"]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def test_nkm_order3_runs_and_passes_occbin_test():
    from test_obc_regime_ho import SRC, shocks
    m = model(SRC["nkm"])
    Sn = np.random.default_rng(4).normal(size=(150, m.n_exo)) * np.sqrt(np.diag(m.Sigma_e))
    h = HigherOrderNews(m, order=3, horizon=40, check_ahead=40)
    h.trace = []
    r = h.simulate(Sn)
    nbind = 0
    for tr in h.trace:
        _a, Ycv, _A = h.inputs_direct(tr["y1"], tr["y2"], tr["o_pre"], tr["prev"], tr["u"], y3=tr["y3"])
        path = Ycv + (h.rb._Wcv @ tr["w"]).reshape(h.N, len(h.rb._cv))
        z = np.zeros((h.N, 1), bool) if tr["z"] is None else tr["z"]
        vb, vr = h.rb._violations(z, path)
        assert not vb.any() and not vr.any()
        nbind += int(z.any())
    assert nbind >= 3
    np.testing.assert_allclose(r["without_bound"], simulate(h.dr, Sn, order=3, pruning=True), rtol=0, atol=1e-13)


def test_two_constraints_lcp_constant_is_in_row_order():
    """Regression: with two constraints the LCP's gap constant was permuted twice at order 2 (fast map against the direct recursion)."""
    m = model(ROOT / "reference" / "obc_nk2c.mod")
    for order in (2, 3):
        h = HigherOrderNews(m, order=order, horizon=20, check_ahead=20, obc_formulation="lcp")
        y1, y2, y3, o, prev, u = _random_components(h, seed=0)
        y3 = y3 if order == 3 else None
        a = h.gap_from_state(y1, y2, o, prev, u, y3=y3)
        np.testing.assert_allclose(a, h.gap_path(h.expected_path(y1, y2, o, y3=y3), prev, u), rtol=0, atol=1e-14)


def test_option_routes_and_refusals():
    m = nk("nks")
    ob = Occbin(m)
    _, E = ref(m, "nks_ref_o3.mat")
    r = ob.simulate(S, periods=len(S), obc_method="news", obc_order=3, obc_pruning="lan_meyer_gohde", obc_horizon=32, obc_check_ahead=32)
    np.testing.assert_allclose(r.piecewise, E, rtol=0, atol=1e-13)
    assert r.news["order"] == 3 and r.news["pruning"] == "lan_meyer_gohde"
    native = model(REF / "nks_occ.mod", "\noptions_.occbin.obc_method = 'news';\noptions_.occbin.obc_order = 3;\n"
                                       "options_.occbin.obc_pruning = 'lan_meyer_gohde';\noptions_.occbin.obc_horizon = 32;\n"
                                       "options_.occbin.obc_check_ahead = 32;\n")
    r = Occbin(native).simulate(S, periods=len(S), **Occbin(native).mod_options())
    np.testing.assert_allclose(r.piecewise, E, rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="obc_order"):
        ob.simulate(S, obc_method="news", obc_pruning="lan_meyer_gohde")
    with pytest.raises(ValueError, match="obc_linearisation"):
        ob.simulate(S, obc_method="news", obc_order=3, obc_linearisation="rss", obc_pruning="lan_meyer_gohde")
    with pytest.raises(ValueError, match="obc_method='news'"):
        ob.simulate(S, obc_pruning="lan_meyer_gohde")
    with pytest.raises(ValueError, match="obc_pruning"):
        ob.simulate(S, obc_method="news", obc_order=3, obc_pruning="kim")
    with pytest.raises(ValueError, match="obc_order must be 1, 2 or 3"):
        ob.simulate(S, obc_method="news", obc_order=4)
