"""Heterogeneous agents (pydyn/heterogeneity) against Dynare 7.2 under Octave: small models of tests/heterogeneity_cases.py, results in
tests/data/heterogeneity/octave.npz. Octave mode is compared bit for bit, the default mode within rounding."""
import contextlib
import io
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import heterogeneity_cases as hc
import pydyn
from pydyn import reflapack

REF = np.load(hc.DATA / "octave.npz")
TOLF = "residuals too large on aggregate equations"


def run(name, folder, exact=False, replicate=None, text=None):
    """Run a case; returns (result or None, printed text, error message)."""
    mod = hc.write(name, folder)
    if text is not None:
        mod.write_text(text)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = pydyn.dynare(mod, octave_exact=exact, replicate_dynare_bugs=exact if replicate is None else replicate)
        except (pydyn.results.ResultsError, RuntimeError) as e:
            return None, hc.printed(buf.getvalue()), str(e)
    return r, hc.printed(buf.getvalue()), ""


def defined(name, text):
    """Without the lines where Dynare prints memory it never set: the report on a time iteration that reached time_iteration_max_iter."""
    if name not in ("unconverged", "two_assets_computed"):
        return text
    return "\n".join(t for t in text.split("\n") if not re.match(r"    Warning: Time iteration|  Iterations: |  Residual norm \(sup\)", t))


def reference(name):
    return {k.split("|", 1)[1]: REF[k] for k in REF.files if k.startswith(name + "|") and k.split("|")[1] not in ("error", "text")}


def compare(name, r, rtol=0.0, skip=()):
    ref, got = reference(name), hc.flat(r.oo_["heterogeneity"])
    assert ref and set(ref) <= set(got), sorted(set(ref) - set(got))[:5]
    for k, v in ref.items():
        if k.startswith(skip):
            continue
        if rtol == 0:
            assert np.array_equal(got[k], v, equal_nan=True), k
        else:
            scale = max(np.abs(v).max(initial=0), 1e-3)
            np.testing.assert_allclose(got[k], v, rtol=0, atol=rtol * scale, err_msg=k)


@pytest.mark.parametrize("name", list(hc.CASES))
def test_octave_mode_bit_for_bit(name, tmp_path):
    if not reflapack.available():
        pytest.skip("Octave mode: the reference BLAS/LAPACK (pydyn.reflapack) are not available")
    r, text, error = run(name, tmp_path, exact=True)
    want = str(REF[f"{name}|error"])
    assert (want in error) if want else not error, error
    assert defined(name, text) == defined(name, str(REF[f"{name}|text"]))                     # residuals, iterations, moments of the distribution
    if not want:
        compare(name, r)


@pytest.mark.parametrize("name", [n for n in hc.CASES if not str(REF[f"{n}|error"])])
def test_default_mode(name, tmp_path):
    """The default numerics (with Dynare's bugs, so that Dynare's results are the reference)."""
    r, _, error = run(name, tmp_path, replicate=True)
    assert not error
    compare(name, r, 1e-9)


@pytest.mark.parametrize("name", [n for n in hc.CASES if str(REF[f"{n}|error"])])
def test_default_mode_stops_as_dynare(name, tmp_path):
    assert str(REF[f"{name}|error"]) in run(name, tmp_path, replicate=True)[2]


@pytest.mark.parametrize("name", ["plain", "two_assets", "two_bounds", "calibrate"])
def test_numpy_fallback(name, tmp_path, monkeypatch):
    from pydyn.heterogeneity import kernels
    monkeypatch.setattr(kernels, "lib", lambda: None)
    r, _, error = run(name, tmp_path, replicate=True)
    assert not error
    compare(name, r, 1e-3 if name == "two_bounds" else 1e-6)          # that one ends within the tolerance of the time iteration


# ------------------------------------------------------------------------------------------------ Dynare's bugs, both modes
def G(r, v, e="Z"):
    return np.asarray(r.oo_["heterogeneity"]["dr"]["G"][v][e])


def bugs(name, folder, rep=False, text=None):
    """``run`` and the ids of the DynareBugWarnings it gave."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", pydyn.DynareBugWarning)
        folder.mkdir(exist_ok=True)
        mod = hc.write(name, folder)
        if text is not None:
            mod.write_text(text)
        r = err = None
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                r = pydyn.dynare(mod, replicate_dynare_bugs=rep)
            except Exception as e:                                # noqa: BLE001
                err = str(e)
    ids = [re.search(r"#dynare-bug-([\w-]+)", str(x.message)).group(1) for x in w if issubclass(x.category, pydyn.DynareBugWarning)]
    return r, err, ids


def test_lagged_input(tmp_path):
    direct, err, ids = bugs("lag_direct", tmp_path)
    assert not err and ids == ["het-lagged-input-stops"]
    aux = bugs("lag_aux", tmp_path)[0]
    for v in ("Y", "r", "w", "K"):
        np.testing.assert_allclose(G(direct, v), G(aux, v), rtol=0, atol=1e-11 * np.abs(G(aux, v)).max())
    assert bugs("lag_direct", tmp_path, rep=True)[1]              # Dynare stops


@pytest.mark.parametrize("name, bug, message", [
    ("unconverged", "het-time-iteration-unconverged", "have not converged"),
    ("missing_value", "het-nan-residuals-pass", "are NaN"),
])
def test_stops_where_dynare_goes_on(tmp_path, name, bug, message):
    _, err, ids = bugs(name, tmp_path)
    assert message in err and ids == [bug]
    _, err, ids = bugs(name, tmp_path, rep=True)
    assert not err and ids == [bug]


def test_converged_run_reaches_no_bug(tmp_path):
    assert bugs("calibrate", tmp_path)[1:] == (None, [])


def test_correlated_shocks(tmp_path):
    r, err, ids = bugs("correlated", tmp_path)
    assert ids == ["het-irf-correlated-shocks", "het-irf-shocks-in-simulation"]
    for v in ("Y", "K"):
        want = 0.01 * G(r, v)[:20, 0] + 0.5 * 0.002 * G(r, v, "D")[:20, 0]
        np.testing.assert_allclose(np.ravel(r.oo_["irfs"][f"{v}_Z"]), want, atol=1e-15)
    text = hc.CASES["correlated"].replace("irf_shocks=(Z),", "")
    free = bugs("correlated", tmp_path, text=text)[0]             # irf_shocks leaves the random path alone
    np.testing.assert_array_equal(r.oo_["endo_simul"], free.oo_["endo_simul"])
    d, err, ids = bugs("correlated", tmp_path, rep=True)
    assert ids == ["het-irf-correlated-shocks", "het-irf-shocks-in-simulation"]
    assert not np.array_equal(d.oo_["endo_simul"], free.oo_["endo_simul"])
    np.testing.assert_allclose(np.ravel(d.oo_["irfs"]["Y_Z"]), 0.01 * G(d, "Y")[:20, 0], atol=1e-15)


@pytest.mark.parametrize("relative", [False, True])
def test_each_shock_alone(tmp_path, relative):
    """pydyn's own setting: one shock only, at its full standard deviation."""
    text = hc.CASES["correlated"].replace("heterogeneity_simulate", "options_.irf_shock_alone = true;\nheterogeneity_simulate", 1)
    if relative:
        text = text.replace("irf_shocks=(Z),", "irf_shocks=(Z),relative_irf,")
    text = text.replace("irf_shocks=(Z),", "")
    r, err, ids = bugs("correlated", tmp_path, text=text)
    assert not err and ids == []
    for e, sd in (("Z", 0.01), ("D", 0.002)):
        np.testing.assert_allclose(np.ravel(r.oo_["irfs"][f"Y_{e}"]), (100 if relative else sd) * G(r, "Y", e)[:20, 0],
                                   rtol=1e-12)
    want = np.ravel(r.oo_["irfs"]["Y_D"]).copy()
    r.heterogeneity_simulate(irf_shock_alone=True, irf=20, relative_irf=relative)        # the same from Python
    np.testing.assert_allclose(np.ravel(r.oo_["irfs"]["Y_D"]), want, rtol=1e-12)


def test_news_with_a_lead(tmp_path):
    old = bugs("news_lead", tmp_path, rep=True)
    assert old[2] == ["het-news-last-shock-lost"]
    r, err, ids = bugs("news_lead", tmp_path)
    assert ids == ["het-news-last-shock-lost"]
    new = np.asarray(r.oo_["endo_simul"])
    assert (old[0].oo_["endo_simul"].shape[1], new.shape[1]) == (4, 5)
    e = np.array([0.01, 0.02, 0, 0, 0.01])
    k = list(np.ravel(r.M_["endo_names"].items)).index("Y")
    np.testing.assert_allclose(new[k], 1 + G(r, "Y")[:5, :5] @ e, atol=1e-13)
    assert np.asarray(bugs("news_one", tmp_path)[0].oo_["endo_simul"]).shape[1] == 1
    assert "Invalid simulation horizon" in bugs("news_one", tmp_path, rep=True)[1]


@pytest.mark.parametrize("rep", [False, True])
def test_derivatives_by_date(tmp_path, rep):
    r, err, ids = bugs("several_dates", tmp_path, rep=rep)
    assert ids == []                                             # nothing reads dr.J
    x = np.asarray(r.oo_["heterogeneity"]["dr"]["J"]["res_X"]["Y"])
    if rep:
        assert x.shape == (1, 2)
    else:
        np.testing.assert_allclose(np.abs(x[np.argsort(x[:, 0])]), np.abs([[-1, 0.2], [0, 0.5], [1, 0.3]]), atol=1e-15)


@pytest.mark.parametrize("line", ["x = oo_.heterogeneity.dr.J.res_X.Y;", "d = oo_.heterogeneity.dr; x = d.J; y = d.J;",
                                  "x = getfield(oo_.heterogeneity.dr, 'J');"])
def test_reading_dr_J_warns_once(tmp_path, line):
    text = hc.CASES["several_dates"] + "\n" + line
    for rep in (False, True):
        r, err, ids = bugs("several_dates", tmp_path, rep=rep, text=text)
        assert not err and ids == ["het-dr-j-overwritten"]


def test_steady_state_operator_and_row_grid(tmp_path):
    r, err, ids = bugs("steady_operator", tmp_path)              # X = Y - its steady state: the same deviation as Y
    assert not err and ids == ["het-steady-state-operator"]
    np.testing.assert_allclose(G(r, "X"), G(r, "Y"), atol=1e-12)
    row, err, ids = bugs("row_grid", tmp_path)
    assert not err and ids == ["het-d-grid-row"]
    np.testing.assert_allclose(G(row, "K"), G(bugs("plain", tmp_path)[0], "K"), atol=1e-12)
    for name in ("steady_operator", "row_grid"):
        assert bugs(name, tmp_path, rep=True)[1]


# ------------------------------------------------------------------------------------------------ kernels, figures
def _same(a, b, exact=True):
    b = np.asarray(b, float)
    a = np.asarray(a, float).reshape(b.shape, order="F")
    if exact:
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * max(1, np.abs(b).max(initial=0)))


@pytest.mark.parametrize("compiled", [True, False])
def test_kernels_against_the_mex_files(compiled, monkeypatch):
    """Random problems with one to three states, unsorted queries on and outside the grids, sparse and full transition matrices."""
    import scipy.io as sio
    import scipy.sparse as sp
    from pydyn.heterogeneity import kernels as K
    if compiled and K.lib() is None:
        pytest.skip("no C kernels")
    if not compiled:
        monkeypatch.setattr(K, "lib", lambda: None)
    D = sio.loadmat(hc.DATA / "kernels.mat", struct_as_record=False)
    for c, o in zip(D["C"].ravel(), D["O"].ravel()):
        c, o = c[0, 0], o[0, 0]
        n, d, Mu, N = int(c.n[0, 0]), c.dims.ravel().astype(int), np.asfortranarray(c.Mu), len(c.q)
        ind, w, h = np.zeros((N, n), np.int32, order="F"), np.zeros((N, n), order="F"), np.asfortranarray(o.h).reshape(N, n)
        for k in range(n):
            ind[:, k], w[:, k] = K.bracket(c.grids[0, k], c.q[:, k])
        _same(ind + 1, o.ind)
        _same(w, o.w)
        _, ri, va = K.phi_e(ind, w, d, Mu)
        P = sp.csc_matrix(o.Phi)
        P.sort_indices()
        np.testing.assert_array_equal(ri, P.indices)
        _same(va, P.data, compiled)
        _same(K.expected_dx(c.x, ind, w, h, Mu, d), o.dx, compiled)
        _same(K.expected_y(*K.corners(ind, w, d), c.y, Mu), o.Ey, compiled)
        _same(K.curly_d(ind, w, h, c.a_hat.reshape(N, -1, n), c.om, Mu, d), o.D, compiled)


@pytest.mark.octave_exact
def test_rouwenhorst_and_logspace():
    import scipy.io as sio
    from pydyn.heterogeneity import rouwenhorst
    from pydyn.matlab import BUILTINS
    D = sio.loadmat(hc.DATA / "kernels.mat", struct_as_record=False)
    for q, o in zip(D["R"], D["Q"].ravel()):
        y, p, P = rouwenhorst(*q)
        o = o[0, 0]
        if q[2] <= 30:                                          # beyond, libgfortran's product of matrices fuses its operations
            _same(y, o.y), _same(p, o.p), _same(P, o.P)
        else:
            _same(y, o.y, False), _same(p, o.p, False), _same(P, o.P, False)
    for k, a in (("L1", (np.log10(0.25), np.log10(200.25), 30)), ("L2", (-1, 2.5, 77)), ("L3", (0, 3, 50))):
        _same(BUILTINS["logspace"](None, [np.float64(v) for v in a], 1), D[k])


def test_figures_as_dynare(tmp_path, monkeypatch):
    """Every graphics call of plot_irfs and plot_simulation (recorded in Octave with stubs) and the LaTeX loaders."""
    from pydyn import gfx
    log = []

    def record(name, f):
        old = getattr(gfx.Gfx, name)

        def new(self, *a, **k):
            log.append(f(*a, **k).rstrip())
            return old(self, *a, **k)
        monkeypatch.setattr(gfx.Gfx, name, new)
    record("figure", lambda n, *a, **k: "figure " + n)
    record("saveas", lambda s, f, *a, **k: "save " + s + " " + ",".join(f))
    record("subplot", lambda *a, **k: "subplot %d %d %d" % a[:3])
    record("plot", lambda x, y, st="", **k: "plot %d %d %s" % (len(x), len(y), st) + "".join(" %.10g" % np.ravel(y)[i] for i in (0, -1)))
    record("title", lambda t, **k: "title " + t)
    record("xlim", lambda x, **k: "xlim %d %d" % tuple(x))
    monkeypatch.setitem(hc.CASES, "figs", hc.CASES["two_assets"].replace(
        "heterogeneity_simulate(irf=20,periods=25);",
        "heterogeneity_simulate(irf=20,periods=25,tex,graph_format=(eps),relative_irf,irf_shocks=(rstar,G));\n"
        "options_.irf_shocks={};\nheterogeneity_simulate(irf=20,periods=0,tex) Y w;"))
    with contextlib.redirect_stdout(io.StringIO()):
        pydyn.dynare(hc.write("figs", tmp_path), nograph=False, replicate_dynare_bugs=True)

    def short(t):
        t = t.split()
        return " ".join(t[:-2] + ["%.10g" % float(v) for v in t[-2:]] if t[0] == "plot" else t)
    want = (hc.DATA / "figures.txt").read_text().splitlines()
    assert len(log) == len(want)
    for a, b in zip(log, want):
        a, b = short(a), short(b)
        if a != b:                                              # the default mode: the last digits of what is drawn
            assert a.split()[:-2] == b.split()[:-2] and a.startswith("plot")
            np.testing.assert_allclose([float(v) for v in a.split()[-2:]], [float(v) for v in b.split()[-2:]], atol=1e-7, rtol=1e-7)
    for k in ("IRF", "simulation"):
        got = (tmp_path / "figs" / "graphs" / f"figs_{k}.tex").read_text()
        dates = lambda t: re.sub(r"% \d\d-.*", "%", t)  # noqa: E731
        assert dates(got) == dates((hc.DATA / f"figures_{k}.tex").read_text())


# ------------------------------------------------------------------------------------------------ use from Python and MATLAB lines
def _python(tmp_path, commands=""):
    """The model of "plain" with its parameters, without the commands; and its steady state as nested dicts."""
    import scipy.io as sio
    text = hc.CASES["plain"].split("heterogeneity_load_steady_state")[0] + commands
    r, _, error = run("plain", tmp_path, text=text)
    assert not error

    def dicts(v):
        if hasattr(v, "_fieldnames"):
            return {k: dicts(getattr(v, k)) for k in v._fieldnames}
        return [str(x) for x in v] if getattr(v, "dtype", None) == object else v
    return r, dicts(sio.loadmat(hc.DATA / "ks_small.mat", squeeze_me=True, struct_as_record=False)["steady_state"])


def test_python_methods(tmp_path):
    r, ss = _python(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        r.heterogeneity_load_steady_state(ss, tolf=10).heterogeneity_solve(truncation_horizon=40).heterogeneity_simulate("Y", irf=20, nograph=True)
    compare("plain", r, 1e-9, skip=("dr.J",))          # dr.J: corrected
    assert [k for k in r.oo_["irfs"]] == ["Y_Z"]
    with contextlib.redirect_stdout(io.StringIO()):
        r.heterogeneity_compute_steady_state(ss, calibration_tolf=0.1, time_iteration_verbosity=0, calibration_verbosity=0)
    beta = r.model.params[r.model.param_names.index("beta")]
    assert abs(beta - ss["params"]["beta"]) > 0 and 0.97 < beta < 0.99
    with pytest.raises(pydyn.results.ResultsError, match="made_up"):
        r.heterogeneity_solve(made_up=1)
    with pytest.raises(pydyn.results.ResultsError, match="Run heterogeneity_solve first"):      # a new steady state
        r.heterogeneity_simulate(irf=20)


def test_functions_in_matlab_lines(tmp_path):
    r, _ = _python(tmp_path, """verbatim;
options_.heterogeneity.check.tolf = 10; options_.heterogeneity.solve.truncation_horizon = 40; options_.irf = 20; options_.nograph = true;
het = struct(); het = heterogeneity.load_steady_state(M_, options_.heterogeneity, het, ssv);
het.dr = heterogeneity.solve(M_, options_.heterogeneity.solve, het);
o2 = oo_; o2.heterogeneity = het;
irfs = heterogeneity.simulate_irfs(M_, options_, o2, {'Y'}, {'Z'});
[i1, w1] = find_bracket_linear_weight([0;1;3], [2;-1;5]);
[y, p, P] = rouwenhorst(0.9, 0.5, 3, 1e-12, 1000);
oo_.heterogeneity = het;
end;
""")
    compare("plain", r, 1e-9, skip=("dr.J",))          # dr.J: corrected
    ws = r.vars
    np.testing.assert_allclose(np.ravel(ws["irfs"]["Y_Z"]), 0.01 * G(r, "Y")[:20, 0], atol=1e-14)
    np.testing.assert_array_equal(np.c_[np.ravel(ws["i1"]), np.ravel(ws["w1"])], [[2, 0.5], [1, 1], [2, 0]])
    np.testing.assert_allclose(np.ravel(ws["p"]) @ np.asarray(ws["P"]), np.ravel(ws["p"]))


@pytest.mark.parametrize("lines, message", [
    ("heterogeneity_solve;", "run heterogeneity_load_steady_state or heterogeneity_compute_steady_state first"),
    (hc.LOAD + "heterogeneity_simulate;", "Run heterogeneity_solve first"),
    (hc.LOAD + "heterogeneity_solve(truncation_horizon=1);", "at least 2"),
    (hc.SOLVE + "heterogeneity_simulate(irf=41);", "exceeds Jacobian truncation horizon 40"),
    ("heterogeneity_load_steady_state(variable=nowhere);", "'nowhere' not found in workspace"),
    ("heterogeneity_load_steady_state(filename=nowhere);", "nowhere"),
    ("ssv=rmfield(ssv,'pol');\n" + hc.LOAD, "pol"),
    ("ssv.agg=rmfield(ssv.agg,'K');\n" + hc.LOAD, "K"),
    ("ssv.shocks.Pi.e(1,1)=5;\n" + hc.LOAD, "Pi"),
    ("ssv.free_parameters=struct('zeta',struct('initial_guess',1));\nheterogeneity_compute_steady_state(variable=ssv);", "zeta"),
])
def test_stops_with_a_message(lines, message, tmp_path):
    text = hc.CASES["plain"].split("heterogeneity_load_steady_state")[0] + lines + "\n"
    r, _, error = run("plain", tmp_path, text=text)
    assert message in error


def test_other_commands_stop(tmp_path):
    """The preprocessor of Dynare refuses the commands for models with one agent; the plain Model class does not solve these models."""
    text = hc.CASES["plain"] + "stoch_simul(order=1);\n"
    with pytest.raises(Exception, match="heterogene"):
        pydyn.dynare(_file(tmp_path, text))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(_file(tmp_path, hc.CASES["plain"].split("load '")[0])))
    assert m.heterogeneous


def test_agents_parameters_and_external_functions_stop(tmp_path):
    plain = hc.CASES["plain"]
    text = plain.replace("var Y r w K", "parameters(heterogeneity=households) q;\nvar Y r w K").replace("+w*e-c-a", "+w*e*q-c-a")
    assert "no values for parameters declared with parameters(heterogeneity" in run("plain", tmp_path, text=text)[2]
    (tmp_path / "myf.m").write_text("function y=myf(x)\ny=x;\nend\n")
    text = "external_function(name=myf,nargs=1);\n" + plain.replace("Va = (1+r)", "Va = myf(1+r)")
    assert "external functions" in run("plain", tmp_path, text=text)[2]


def _file(folder, text):
    f = hc.write("plain", folder)
    f.write_text(text)
    return f


def test_the_package_is_loaded_when_used():
    import subprocess
    code = "import sys, pydyn; sys.exit(any(k.startswith('pydyn.heterogeneity') for k in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent, check=False).returncode == 0


# ------------------------------------------------------------------------------------------------ the toolbox of Auclert et al.
DYNARE = Path(__import__("os").environ.get("DYNARE_SRC", "/home/claude/dl/src72")) / "tests" / "heterogeneity"


@pytest.mark.skipif(not (DYNARE / "ks.mat").exists(), reason="Dynare's tests not found (DYNARE_SRC)")
def test_against_the_sequence_space_toolbox(tmp_path):
    """Impulse responses of the Krusell-Smith model from the Python toolbox of Auclert, Bardoczy, Rognlie and Straub (2021), stored in ks.mat."""
    import shutil
    import scipy.io as sio
    shutil.copy(DYNARE / "ks.mat", tmp_path)
    m = sio.loadmat(DYNARE / "ks.mat", squeeze_me=True, struct_as_record=False)
    text = hc.CASES["plain"].replace("ks_small.mat", "ks.mat")
    text = text.split("heterogeneity_load_steady_state")[0] + "heterogeneity_load_steady_state(variable=ssv);\nheterogeneity_solve(truncation_horizon=300);"
    r, _, error = run("plain", tmp_path, text=text)
    assert not error
    for v in ("Y", "r", "w", "K"):
        want = getattr(m["G_eq"], v).Z
        assert np.abs(G(r, v) - want).max() < 1e-4 * np.abs(want).max()


@pytest.mark.skipif(not (DYNARE / "ks.mod").exists(), reason="Dynare's tests not found (DYNARE_SRC)")
@pytest.mark.parametrize("name", ["ks", "hank_1a"])
def test_dynares_own_checks(name, tmp_path):
    """ks.mod: 76 checks of the functions and their messages; hank_1a.mod: the simulation of the same toolbox."""
    import shutil
    for f in (DYNARE / f"{name}.mod", DYNARE / f"{name}.mat", *DYNARE.glob("*.m")):
        shutil.copy(f, tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(tmp_path / f"{name}.mod")
    assert re.search(r"Passed: (\d+) \(100.0%\)", out.getvalue()) and not re.search(r"Failed: [1-9]", out.getvalue())


@pytest.mark.parametrize("compiled", [True, False])
def test_derivative_at_the_end_of_the_grid(compiled, monkeypatch):
    """The policy 2 a on the grid {0, 1} x {0, 1}: with two states Dynare's compute_expected_dx gives 0 for the slope at a = 1 (Octave run)."""
    from pydyn.heterogeneity import kernels as K
    if not compiled:
        monkeypatch.setattr(K, "lib", lambda: None)
    x, ind, one = np.array([[0.0, 2.0, 0.0, 2.0]]), np.zeros((4, 2), np.int32), np.ones((1, 1))
    for top, at, want in ((False, 0.5, 2), (False, 0, 0), (True, 0, 2)):
        w = np.tile([at, 0.5], (4, 1))
        np.testing.assert_allclose(K.expected_dx(x, ind, w, np.ones((4, 2)), one, [2, 2], top)[0], np.tile([[want], [0]], (1, 4)), atol=1e-15)
        D = K.curly_d(ind, w, np.ones((4, 2)), np.ones((4, 1, 2)) * [1, 0], np.full(4, 0.25), one, [2, 2], top)
        np.testing.assert_allclose(D[:, 0], np.array([-0.5, 0.5, -0.5, 0.5]) * (want / 2), atol=1e-15)


@pytest.mark.parametrize("name", [n for n in hc.CASES if n in ("plain", "two_assets", "two_bounds", "calibrate", "stop_on_error")])
def test_threads_change_nothing(name, tmp_path, monkeypatch):
    """The grid points of a time iteration shared out over five threads: the same bits, and the same point where the solver stops."""
    from pydyn.heterogeneity import steady
    monkeypatch.setattr(steady, "threads", lambda points: 5)
    test_octave_mode_bit_for_bit(name, tmp_path)
    monkeypatch.undo()
    monkeypatch.setenv("PYDYN_PARALLEL", "0")
    assert steady.threads(10**6) == 1
