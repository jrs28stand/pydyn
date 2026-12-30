# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Which code a constrained likelihood filter ran (``last_route``), the note where it is Python, the options of the piecewise Kalman filter that
the compiled code takes since 30 December 2026, and models with variables in very small units."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import enkf_kernel, occbin_kernel as ok
from pydyn.occbin_estimation import OccbinEstimation, SlowRouteWarning

from test_occbin_kernel import REF, _estimation, mode, models        # noqa: F401 - fixtures

pytestmark = pytest.mark.skipif(ok._library() is None, reason="no compiled kernels")
LIFT = "occest_nkm"

OPTIONS = [{"filter.use_relaxation": True}, {"filter.guess_regime": True}, {"likelihood.use_updated_regime": False},
           {"filter.use_relaxation": True, "filter.guess_regime": True}, {"filter.use_relaxation": True, "filter.use_relaxation_tol_period": 0},
           {"filter.use_relaxation": True, "likelihood.brute_force_extra_regime_guess": False}]


@pytest.fixture(scope="module")
def lift(tmp_path_factory):
    """The NK model with a lift-off threshold (several solutions, so that the options matter), and a model with two constraints."""
    d = tmp_path_factory.mktemp("lift")
    src = (REF / "occest_nkm.mod").read_text()
    a = "bind inomnot <=  inomlb; relax inomnot > inomlb;"
    assert a in src
    (d / "one.mod").write_text(src.replace(a, "bind inomnot <=  inomlb; relax inomnot > inomlb+0.0025;"))
    src = (REF / "obc_zlb2.mod").read_text()
    (d / "two.mod").write_text(src + "\nestimated_params;\nstderr e, inv_gamma_pdf, 0.02, inf;\nend;\nvarobs y;\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {k: pydyn.Model(pydyn.run_preprocessor(d / f"{k}.mod")) for k in ("one", "two")}


def _two(m):
    ob = pydyn.Occbin(m)
    g = np.random.default_rng(1)
    sd = float(np.sqrt(m.Sigma_e[0, 0])) or 0.02
    y = ob.simulate(sd * 1.5 * g.standard_normal((60, 1)), periods=60).piecewise[:, m._ie["y"]]
    y[7] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = OccbinEstimation(m, data={"y": y + 0.001 * g.standard_normal(60)})
    return e, e.x0


@pytest.mark.parametrize("change", OPTIONS)
@pytest.mark.parametrize("which", ["one", "two"])
def test_options_of_the_piecewise_kalman_filter(lift, mode, which, change):       # noqa: F811
    e, x0 = _estimation(lift["one"], "occest_nkm", True) if which == "one" else _two(lift["two"])
    base, rng, differ, finite = dict(e.occbin_options), np.random.default_rng(5), 0, 0
    for i in range(10):
        x = x0 * (1 + .1 * rng.standard_normal(x0.size) * (i > 0))
        mode(True, True)
        e.occbin_options = base
        plain = e.log_posterior(x)
        e.occbin_options = dict(base, **change)
        got = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for args in ((False, False), (True, False), (True, True)):
                mode(*args)
                e.last_result = None
                got.append((e.log_posterior(x), e.last_info, e.last_result, e.last_route))
        a, b, c = got
        assert a[:2] == b[:2] and (np.isfinite(a[0]) == np.isfinite(c[0]))
        if not np.isfinite(a[0]):
            continue
        finite += 1
        assert np.array_equal(a[2].lik, b[2].lik) and np.array_equal(a[2].a0, b[2].a0) and a[2].regimes == b[2].regimes
        assert a[0] == pytest.approx(c[0], abs=1e-6)
        assert a[3] == "Python: PYDYN_OCCBIN_KERNEL=0" and c[3].startswith("compiled")
        assert b[3].startswith("Python: likelihood.use_updated_regime" if "likelihood.use_updated_regime" in change else "compiled")
        differ += abs(plain - c[0]) > 1e-6
    assert finite > 4 and (which == "two" or differ)


def _notes(e, x):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for f in (1, 1.0001, 1.0002):
            assert np.isfinite(e.log_likelihood(x * f))
    return [str(x.message) for x in w if x.category is SlowRouteWarning]


def test_the_note_and_the_attribute(models, monkeypatch):                         # noqa: F811
    m = models["occest_nkm"]
    e, x = _estimation(m, "occest_nkm", False)
    assert _notes(e, x) == [] and e.last_route == "compiled"
    e.occbin_options = dict(e.occbin_options, **{"likelihood.IF_likelihood": True})
    said = _notes(e, x)
    assert len(said) == 1 and "likelihood.IF_likelihood is on" in said[0] and e.last_route == "Python: likelihood.IF_likelihood is on"
    for kw, why in ((dict(obc_enkf_update="perturbed"), "obc_enkf_update = 'perturbed'"), (dict(obc_enkf_members=12), "too few")):
        e, x = _estimation(m, "occest_nkm", False, obc_filter="enkf", obc_method="news", **kw)
        said = _notes(e, x)
        assert len(said) == 1 and why in said[0] and why in e.last_route
    e, x = _estimation(m, "occest_nkm", False, obc_filter="enkf", obc_method="news")
    assert _notes(e, x) == [] and e.last_route == "compiled"
    monkeypatch.setenv("PYDYN_OBC_KERNEL", "0")
    assert _notes(e, x) == [] and e.last_route == "Python: PYDYN_OBC_KERNEL=0"


def test_functions_in_a_condition_are_named(tmp_path):
    src = (REF / "occest_nkm.mod").read_text().replace("bind inomnot <=  inomlb;", "bind exp(log(inomnot)) <=  inomlb;")
    (tmp_path / "f.mod").write_text(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "f.mod"))
    e, x = _estimation(m, "occest_nkm", False)
    assert "a bind or relax condition uses a function" in _notes(e, x)[0]


# ------------------------------------------------------------------------------------------------ units
SCALE = 1e6


@pytest.fixture(scope="module")
def small_units(tmp_path_factory):
    """The NK model with a Calvo-like sum in ordinary and in very small units; it does not enter the rest of the model."""
    d, out = tmp_path_factory.mktemp("units"), {}
    src = (REF / "occest_nkm.mod").read_text()
    for k, s in (("a", 1.0), ("b", SCALE)):
        text = src.replace("model;", f"model;\nf1 = {s:.1f}*(yg-STEADY_STATE(yg)) + 0.98*f1(+1) + 0.5*f1(-1)*0.01;\n", 1).replace("steady_state_model;", "steady_state_model;\nf1 = 0;", 1)
        i = text.index("inom    ")
        text = text[:i] + "f1 " + text[i:]
        (d / f"{k}.mod").write_text(text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[k] = pydyn.Model(pydyn.run_preprocessor(d / f"{k}.mod"))
    return out


@pytest.mark.parametrize("filt", ["enkf", "particle"])
def test_large_coefficients_do_not_leave_the_kernel(small_units, monkeypatch, filt):
    kw = dict(obc_filter=filt, obc_method="news", **({"obc_pf_particles": 200} if filt == "particle" else {}))
    for k, m in small_units.items():
        e, x = _estimation(m, "occest_nkm", False, **kw)
        if filt == "particle":
            cov = e.covariances
            H = 1e-4 * np.diag(np.nanvar(e.data, axis=0))
            e.covariances = lambda t: (cov(t)[0], H)
        v = [e.log_likelihood(x * (1 + 1e-5 * i)) for i in range(3)]
        assert e.last_route == "compiled", k
        assert k == "a" or np.abs(e.occbin_at(x).Q).max() > 1e3
        with monkeypatch.context() as mp:
            mp.setattr(enkf_kernel, "run", lambda *a: None)
            mp.setattr(enkf_kernel, "step", lambda *a: None)
            w = [e.log_likelihood(x * (1 + 1e-5 * i)) for i in range(3)]
        assert np.allclose(v, w, rtol=0, atol=1e-6)


def test_another_solution_is_declined(small_units, monkeypatch):
    """The test of the kernel still sees a model whose two solutions are not the same."""
    e, x = _estimation(small_units["a"], "occest_nkm", False, obc_filter="enkf", obc_method="news")
    from pydyn import obc_ho
    real = obc_ho.reference_rules

    def other(*a):
        d = dict(real(*a))
        d["ghx"] = d["ghx"] * (1 + 1e-4)
        return d
    for name in ("obc_ho", "obc_regime_ho"):
        module = getattr(__import__("pydyn." + name), name)
        if hasattr(module, "reference_rules"):
            monkeypatch.setattr(module, "reference_rules", other)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e.log_likelihood(x)
    assert "two solutions of the model" in e.last_route


# ------------------------------------------------------------------------------------------------ the size of the coefficients
def test_scale_of_a_solution(small_units):
    a, b = (pydyn.first_order(small_units[k]).scale for k in "ab")
    assert a.large == {} and list(b.large) == ["f1"] and b.variable == "f1"
    assert b.largest == pytest.approx(b.by_variable["f1"]) and b.by_variable["f1"] == pytest.approx(SCALE * a.by_variable["f1"], rel=1e-6)
    assert b.median == pytest.approx(a.median, rel=1e-6) and set(a.by_variable) == set(small_units["a"].endo_names)
    assert pydyn.Occbin(small_units["b"]).scale.variable == "f1"


def test_order_two_ensemble_filter_names_large_variables(small_units):
    for k, m in small_units.items():
        e, x = _estimation(m, "occest_nkm", False, obc_filter="enkf", obc_method="news", obc_order=2)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            e.log_likelihood(x)
            e.log_likelihood(x * 1.0001)
        said = [str(i.message) for i in w if "order 2" in str(i.message)]
        assert len(said) == (k == "b") and (k == "a" or "f1 (" in said[0])


def test_start_periods(models):                                                   # noqa: F811
    """obc_enkf_start_periods: the simulation of the start at order 2."""
    m, v = models["occest_nkm"], []
    for kw in ({}, {"obc_enkf_start_periods": 200}, {"obc_enkf_start_periods": 20}):
        e, x = _estimation(m, "occest_nkm", False, obc_filter="enkf", obc_method="news", obc_order=2, **kw)
        v.append(e.log_likelihood(x))
    assert v[0] == v[1] != v[2] and abs(v[2] - v[0]) < 2
    for bad in (dict(obc_enkf_start_periods=20), dict(obc_order=2, obc_enkf_start_periods=0)):
        with pytest.raises(ValueError, match="start_periods"):
            _estimation(m, "occest_nkm", False, obc_filter="enkf", obc_method="news", **bad)
