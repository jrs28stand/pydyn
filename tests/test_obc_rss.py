"""``obc_linearisation = 'rss' | 'mean'`` (``pydyn.obc_rss``): DynareOBC's FirstOrderAroundRSS / FirstOrderAroundMean, against the real
DynareOBC (reference/dynareobc_octave/README.md), and the internal consistency checks."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn.obc import OBCError
from pydyn.obc_ho import HigherOrderNews
from pydyn.obc_rss import expected_residual
from pydyn.occbin import Occbin

REF = Path(__file__).resolve().parent.parent / "reference" / "dynareobc_octave"
HZ = dict(order=2, horizon=32, check_ahead=32)


def _model(d, name, extra=""):
    text = (REF / f"{name}.mod").read_text() + extra
    (d / f"{name}.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(d / f"{name}.mod"))


@pytest.fixture(scope="module")
def nk(tmp_path_factory):
    m = _model(tmp_path_factory.mktemp("rss"), "nk_occ")
    return m, loadmat(REF / "shocks.mat", squeeze_me=True)["ShockSequence"].reshape(-1, 1)


def _ref(m, name):
    r = loadmat(REF / name, squeeze_me=True)
    names = [str(n).strip() for n in r["names"]]
    return r, r["endo"][[names.index(n) for n in m.endo_names]].T


@pytest.mark.parametrize("lin", ["rss", "mean"])
@pytest.mark.parametrize("form", ["lcp", "regime"])
def test_matches_dynareobc(nk, lin, form):
    m, S = nk
    r, E = _ref(m, f"ref_{lin}.mat")
    h = HigherOrderNews(m, linearisation=lin, obc_formulation=form, **HZ)
    np.testing.assert_allclose(h.ob.ys, r["constant"][:m.n_endo], rtol=0, atol=1e-13)
    if form == "lcp":
        np.testing.assert_allclose(h.news.Mo[:, :32], r["M"][:64], rtol=0, atol=1e-13)
        assert np.abs(h.news.constraints[0].g_ss - r["constant"][m.n_endo]) < 1e-13
        M1 = HigherOrderNews(m, order=1, horizon=32, check_ahead=32).news.Mo
        assert np.abs(M1 - h.news.Mo).max() > 1e-6          # M is linearised at the point, not at the steady state
    np.testing.assert_allclose(h.simulate(S)["with_bound"], E, rtol=0, atol=1e-13)
    assert (E[:, list(m.endo_names).index("R")] < 1 + 1e-9).sum() > 50


@pytest.mark.parametrize("lin", ["rss", "mean"])
def test_cubature_matches_dynareobc(nk, lin):
    m, S = nk
    r, E = _ref(m, f"ref_{lin}cub.mat")
    assert np.abs(E - _ref(m, f"ref_{lin}.mat")[1]).max() > 1e-5
    h = HigherOrderNews(m, linearisation=lin, cubature=True, qmc_level=9, regions=1, **HZ)
    Rd = np.real(r["Rcc"])
    np.testing.assert_allclose(h.R @ h.R.T, Rd @ Rd.T, rtol=0, atol=1e-16)
    h.R, h.xi = Rd, loadmat(REF / "sob_o2cub.mat")["x"]
    np.testing.assert_allclose(h.simulate(S)["with_bound"], E, rtol=0, atol=1e-13)


@pytest.mark.parametrize("lin", ["rss", "mean"])
def test_nonlinear_bound_matches_dynareobc(tmp_path, lin):
    """A floor exp(0.2 a): the constant of the switched equation is its expected residual to second order (DynareOBC's auxiliary
    variable for the max argument), not the residual at the point."""
    m = _model(tmp_path, "nk_nl_occ")
    S = loadmat(REF / "shocks.mat", squeeze_me=True)["ShockSequence"].reshape(-1, 1)
    _, E = _ref(m, f"ref_nl_{lin}.mat")
    for form in ("lcp", "regime"):
        h = HigherOrderNews(m, linearisation=lin, obc_formulation=form, **HZ)
        np.testing.assert_allclose(h.simulate(S)["with_bound"], E, rtol=0, atol=1e-13)


@pytest.mark.parametrize("lin", ["rss", "mean"])
@pytest.mark.parametrize("order", [2, 3])
def test_reference_equations_have_no_constant(nk, lin, order):
    m, _ = nk
    if order == 3:
        import tempfile
        d = Path(tempfile.mkdtemp())
        shutil.copy(REF / "nk_occ.mod", d)
        m = pydyn.Model(pydyn.run_preprocessor(d / "nk_occ.mod", extra_args=("output=third",)))
    h = HigherOrderNews(m, linearisation=lin, order=order, horizon=32, check_ahead=32)
    E, _ = expected_residual(m, h.ob.base.params, h.ob.ys_det, *h.ob._moments)
    assert np.abs(E).max() < 1e-12


@pytest.mark.parametrize("lin", ["rss", "mean"])
def test_zero_variance_is_order_one(nk, lin):
    m, S = nk
    z = 0 * m.Sigma_e
    a = HigherOrderNews(m, order=1, horizon=32, check_ahead=32, Sigma_e=z).simulate(S)["with_bound"]
    b = HigherOrderNews(m, linearisation=lin, Sigma_e=z, **HZ).simulate(S)["with_bound"]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)


@pytest.mark.parametrize("lin", ["rss", "mean"])
def test_regime_equals_lcp_with_full_cubature(nk, lin):
    m, S = nk
    kw = dict(linearisation=lin, cubature=True, qmc_level=7, **HZ)
    a = HigherOrderNews(m, obc_formulation="lcp", **kw).simulate(S[:100])["with_bound"]
    b = HigherOrderNews(m, obc_formulation="regime", **kw).simulate(S[:100])["with_bound"]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)


def test_point_violating_the_bound_is_an_error(nk):
    m, _ = nk
    for form in ("lcp", "regime"):
        with pytest.raises(OBCError, match="risky steady state violates") as err:
            HigherOrderNews(m, linearisation="rss", Sigma_e=200 * m.Sigma_e, obc_formulation=form, **HZ)
        assert err.value.status == "approximation_point"


def test_option_routes_and_refusals(nk, tmp_path):
    m, S = nk
    ob = Occbin(m)
    _, E = _ref(m, "ref_rss.mat")
    r = ob.simulate(S, periods=len(S), obc_method="news", obc_order=2, obc_linearisation="rss", obc_horizon=32, obc_check_ahead=32)
    np.testing.assert_allclose(r.piecewise, E, rtol=0, atol=1e-13)
    assert r.news["linearisation"] == "rss" and r.news["order"] == 2
    np.testing.assert_allclose(r.news["approximation_point"], loadmat(REF / "ref_rss.mat")["constant"].ravel()[:m.n_endo], atol=1e-13)
    native = _model(tmp_path, "nk_occ", "\noptions_.occbin.obc_method = 'news';\noptions_.occbin.obc_order = 2;\n"
                                        "options_.occbin.obc_linearisation = 'mean';\noptions_.occbin.obc_horizon = 32;\n"
                                        "options_.occbin.obc_check_ahead = 32;\n")
    r = Occbin(native).simulate(S, periods=len(S), **Occbin(native).mod_options())
    np.testing.assert_allclose(r.piecewise, _ref(native, "ref_mean.mat")[1], rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="obc_order=2"):
        ob.simulate(S, obc_method="news", obc_linearisation="rss")
    with pytest.raises(ValueError, match="obc_order=2"):
        HigherOrderNews(m, order=1, linearisation="mean")
    with pytest.raises(ValueError, match="obc_method='news'"):
        ob.simulate(S, obc_linearisation="rss")
    with pytest.raises(ValueError, match="obc_linearisation"):
        ob.simulate(S, obc_method="news", obc_order=2, obc_linearisation="ergodic")


@pytest.mark.parametrize("lin", ["rss", "mean"])
def test_nkm_runs_and_passes_occbin_test(lin):
    from test_obc_regime_ho import model, shocks
    m, S = model("nkm"), shocks("nkm")
    h = HigherOrderNews(m, order=2, horizon=40, check_ahead=40, linearisation=lin)
    h.trace = []
    h.simulate(S)
    nbind = 0
    for tr in h.trace:
        _a, Ycv, _A = h.inputs_direct(tr["y1"], tr["y2"], tr["o_pre"], tr["prev"], tr["u"])
        path = Ycv + (h.rb._Wcv @ tr["w"]).reshape(h.N, len(h.rb._cv))
        z = np.zeros((h.N, 1), bool) if tr["z"] is None else tr["z"]
        vb, vr = h.rb._violations(z, path)
        assert not vb.any() and not vr.any()
        nbind += int(z.any())
    assert nbind >= 3
