"""The findings of a user's trial of pydyn on a real model (25 Dec 2026), one test or a few for each."""
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn


def _ar1_data(path, n=100):
    r = np.random.default_rng(0)
    x, ys = 0.0, []
    for _ in range(n):
        x = 0.5 * x + r.standard_normal()
        ys.append(x)
    path.write_text("y\n" + "\n".join(map(str, ys)))


# A search stopped at once (optim MaxIter=0) from a standard deviation far too large: the Hessian there is not positive definite.
_NOT_A_MODE = """
var y; varexo e; parameters rho; rho=0.5;
model(linear); y=rho*y(-1)+e; end;
shocks; var e; stderr 1; end;
estimated_params;
rho, 0.5, , , uniform_pdf, , , -0.99, 0.99;
stderr e, 30, , , uniform_pdf, , , 0.01, 100;
end;
varobs y;
estimation(datafile=d, mode_compute=4, optim=('MaxIter',0), mh_replic={replic}, mh_nblocks=1, nodisplay{extra});
"""


def _run(tmp_path, replic=0, extra=""):
    _ar1_data(tmp_path / "d.csv")
    (tmp_path / "notmode.mod").write_text(_NOT_A_MODE.format(replic=replic, extra=extra))
    return pydyn.dynare(str(tmp_path / "notmode.mod"))


def test_failed_mode_search_is_said(tmp_path):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _run(tmp_path)
    texts = [str(w.message) for w in seen]
    assert any("Hessian at the mode is not positive definite" in t and "mode_compute=5" in t
               and "mcmc_jumping_covariance" in t for t in texts), texts
    assert not any("encountered in sqrt" in t for t in texts), texts


def test_sampling_after_a_failed_mode_search_says_why(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match="not positive definite.*mode_compute=5.*mcmc_jumping_covariance"):
            _run(tmp_path, replic=20)


def test_sampling_runs_with_a_given_proposal_after_a_failed_mode_search(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _run(tmp_path, replic=20, extra=", mcmc_jumping_covariance=identity_matrix, mh_jscale=0.01")
    assert "posterior_mean" in r.oo_


def test_processes_loading_one_mod_file_at_once(tmp_path):
    """The preprocessor's JSON is shared by the processes that run one file: none may see it half written or missing."""
    (tmp_path / "m.mod").write_text("var y; varexo e; parameters rho; rho=0.5; model(linear); y=rho*y(-1)+e; end; "
                                    "shocks; var e; stderr 1; end; stoch_simul(order=1, irf=10, noprint);")
    code = f"import pydyn\nfor k in range(3): pydyn.dynare({str(tmp_path / 'm.mod')!r})"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    procs = [subprocess.Popen([sys.executable, "-c", code], env=env, stderr=subprocess.PIPE, text=True) for _ in range(8)]
    errors = [p.communicate(timeout=600)[1] for p in procs]
    assert [p.returncode for p in procs] == [0] * 8, "\n".join(e[-600:] for e in errors)
    assert not list(tmp_path.glob(".pydyn_*"))


def test_preprocessor_errors_name_the_users_file_and_line(tmp_path):
    (tmp_path / "bad.mod").write_text("var y;\nvarexo e;\nmodel;\ny = nothing + e;\nend;\n")
    with pytest.raises(RuntimeError, match=r"bad\.mod: line 4"):
        pydyn.run_preprocessor(tmp_path / "bad.mod")
    assert not list(tmp_path.glob(".pydyn_*"))


def test_an_installed_pydyn_finds_the_builds_in_the_users_folder(tmp_path, monkeypatch):
    """korder/build.sh and msbvar/build.sh copy what they build to the user's folder, which the package searches."""
    from pydyn import korder
    from pydyn.ms_sbvar import programs
    monkeypatch.setenv("PYDYN_LIB_DIR", str(tmp_path))
    assert korder.library_candidates()[-1] == tmp_path / "libpydyn_korder.so"
    (tmp_path / "msbvar").mkdir()
    f = tmp_path / "msbvar" / "a_program_nowhere_else"
    f.write_text("#!/bin/sh\n")
    f.chmod(0o755)
    assert programs.find("a_program_nowhere_else") == f
    root = Path(__file__).resolve().parent.parent
    for script in ("korder/build.sh", "msbvar/build.sh"):
        assert "${PYDYN_LIB_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/pydyn}" in (root / script).read_text()


def _all_structs(value, path, out):
    from pydyn.matlab import Struct, StructArray
    if isinstance(value, Struct):
        out.append((path, value))
        for k, v in dict.items(value):
            _all_structs(v, f"{path}.{k}", out)
    elif isinstance(value, StructArray):
        for v in value.elems:
            _all_structs(v, path + "()", out)
    elif isinstance(value, np.ndarray) and value.dtype == object:
        for v in value.flat:
            _all_structs(v, path + "{}", out)
    return out


def test_every_struct_of_the_results_allows_attribute_access(tmp_path):
    _ar1_data(tmp_path / "d.csv")
    (tmp_path / "s.mod").write_text("""
var y; varexo e; parameters rho; rho=0.5;
model(linear); y=rho*y(-1)+e; end;
shocks; var e; stderr 1; end;
estimated_params; rho, 0.5, beta_pdf, 0.5, 0.2; end;
varobs y;
stoch_simul(order=1, irf=5, noprint);
estimation(datafile=d, mode_compute=4, mh_replic=0, nodisplay, smoother) y;
oo_.mine.a.b = 1;
oo_.cells = {struct('x', 2)};
""")
    r = pydyn.dynare(str(tmp_path / "s.mod"))
    assert np.asarray(r.oo_.irfs.y_e).shape == (1, 5)
    assert r.oo_.mine.a.b == 1
    for tree in ("M_", "options_", "oo_"):
        structs = _all_structs(getattr(r, tree), tree, [])
        assert structs
        for path, s in structs:
            for k in s:
                if k.isidentifier() and not hasattr(dict, k):
                    assert getattr(s, k) is s[k], f"{path}.{k}"


def _call_file(name):
    from pydyn import matlab as ml
    path = Path(__file__).resolve().parent / "data" / "user_report" / f"{name}.m"
    _, funcs = ml.parse(path.read_text())
    interp = ml.Interpreter(path.parent)
    args = [0.0, 0.0, ml.Struct(params=ml._F(1.0)), ml.Struct()]
    return np.ravel(interp.call_user(funcs[name], funcs, args, 3)[0])


def test_nested_functions_share_the_parents_variables():
    """Octave 8.4's ys of tests/data/user_report/nn_steadystate.m."""
    assert list(_call_file("nn_steadystate")) == [16, 5, 16, 16, 37, 21, 11]


def test_fminsearch_and_conv_give_octaves_numbers():
    """Octave 8.4's ys of tests/data/user_report/f_steadystate.m."""
    expected = [1.9683223879877318, -0.63355223192965471, 0.14373915902853518, 1, 68, 132, 112, 0.29998779296875,
                0.10000000000000001, -0.49999999999999994, -1.0499999999999998, -2.4499999999999997, 1, 4, 3, 6, 9, 7, 1, 1, 1]
    assert list(_call_file("f_steadystate")) == expected


def test_nested_functions_in_a_steady_state_file(tmp_path):
    (tmp_path / "n.mod").write_text("var y; varexo e; parameters rho c ybar; rho=0.5; c=2; "
                                    "model; y = rho*y(-1) + (1-rho)*ybar + e; end; shocks; var e; stderr 1; end; steady;")
    (tmp_path / "n_steadystate.m").write_text("""function [ys, params, check] = n_steadystate(ys, exo, M_, options_)
  params = M_.params; check = 0;
  c = params(2);
  offset = 1;
  x = fzero(@resid, 0);
  params(3) = x;
  ys(1) = x;
  function r = resid(x)
    r = x - c - offset;
  end
end
""")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(str(tmp_path / "n.mod"))
    assert np.ravel(r.oo_.steady_state)[0] == 3.0


def test_numerical_integration_is_refused_by_name():
    from pydyn import matlab as ml
    with pytest.raises(ml.Unsupported, match="not ported.*quadcc"):
        ml.BUILTINS["integral"](None, [], 1)


def test_sqp_failing_as_octaves_says_why():
    """Octave 8.4: ``operator *: nonconformant arguments (op1 is 2x4, op2 is 0x0)`` for this objective and these bounds."""
    from pydyn import fmincon

    def phi(x):
        return 0.5 * (1e18 * (x[0] - 0.3) ** 2 + (x[1] - 0.5) ** 2)

    def grad(x):
        d = np.finfo(float).eps ** (1 / 3) * np.maximum(np.abs(x), 1)
        e = np.eye(2)
        return np.array([(phi(x + e[i] * d[i]) - phi(x - e[i] * d[i])) / (2 * d[i]) for i in range(2)])
    lo, hi = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(fmincon.FminconError, match=r"op1 is 2x4, op2 is 0x0.*mode_compute=5"):
            fmincon.sqp(np.array([0.9, 0.9]), phi, grad, ci_fcn=lambda x: np.concatenate([x - lo, hi - x]),
                        ci_grd=lambda x: np.vstack([np.eye(2), -np.eye(2)]))


def _copy_case(tmp_path, name):
    src = Path(__file__).resolve().parent / "data" / "user_report" / f"{name}.mod"
    (tmp_path / f"{name}.mod").write_text(src.read_text())
    return str(tmp_path / f"{name}.mod")


@pytest.mark.parametrize("replicate", [True, False])
def test_occbin_write_regimes_writes_dynares_cells(tmp_path, replicate):
    """With replicate_dynare_bugs, the cells Dynare 7.2 under Octave hands to xlswrite (in the second call the time column
    follows ``periods``, the regimes are those of the first periods).  By default each row holds the regime of its period."""
    openpyxl = pytest.importorskip("openpyxl")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(_copy_case(tmp_path, "occ_regimes"), replicate_dynare_bugs=replicate)
    head = ["time", "regime_sequence", "starting_period_of_regime"]
    body = [["0", "1"], ["1  0", "1  6"], ["1  0", "1  11"], ["1  0", "1  10"]]
    history = list(r.oo_.occbin.simul.regime_history.elems)
    text = lambda v: "  ".join(str(int(x)) for x in np.ravel(v))      # noqa: E731
    later = [[text(history[t - 1].regime), text(history[t - 1].regimestart)] for t in (2, 3, 4)]
    assert later != body[:3]
    for name, times, rows in (("occ_regimes_occbin_regimes", [1, 2, 3, 4], body),
                              ("sub", [2, 3, 4], body[:3] if replicate else later)):
        ws = openpyxl.load_workbook(tmp_path / "occ_regimes" / "Output" / f"{name}.xlsx")["Regimes"]
        assert [[c.value for c in row] for row in ws.iter_rows()][:len(rows) + 1] == [head] + [[t] + x for t, x in zip(times, rows)]
    assert any("occbin-write-regimes-rows" in str(x.message) for x in w)


def test_shock_decomposition_write_xls(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(_copy_case(tmp_path, "shock_xls"))
    out = tmp_path / "shock_xls" / "Output"
    book = openpyxl.load_workbook(out / "shock_xls_shock_decomposition.xlsx")
    assert book.sheetnames == ["y", "pi"]
    # the initial-condition decomposition has a file of its own (Dynare adds its sheet to the one above)
    assert openpyxl.load_workbook(out / "shock_xls_initval_decomposition.xlsx").sheetnames == ["r"]
    ws = book["y"]
    assert [c.value for c in ws[1]] == ["Decomposition", "e", "u", "v", "Initial values", "Smoot Var", "Steady State"]
    z = np.asarray(r.oo_.shock_decomposition)[0]
    got = np.array([[c.value for c in row][1:6] for row in ws.iter_rows(min_row=2)], float)
    assert np.allclose(got, z.T, rtol=0, atol=1e-12)
    assert ws["A2"].value == 1.0 and ws["G2"].value == 0.0 and ws["G3"].value is None
    flipped = openpyxl.load_workbook(out / "shock_xls_shock_decomposition_my_figv2_flip_diff.xlsx")["y"]
    assert flipped["B2"].value is None and np.isclose(flipped["B3"].value, -(z[0, 1] - z[0, 0]), rtol=0, atol=1e-12)


def test_write_xls_without_openpyxl_says_what_to_install(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match="openpyxl"):
            pydyn.dynare(_copy_case(tmp_path, "occ_regimes"))


def test_dynares_occbin_particle_filter_and_pydyns_own_are_not_mixed(tmp_path):
    _ar1_data(tmp_path / "d.csv")
    (tmp_path / "p.mod").write_text("var y; varexo e; model(linear);\n[name='r', bind='a'] y=-1;\n"
                                    "[name='r', relax='a'] y=0.5*y(-1)+e;\nend; shocks; var e; stderr 1; end;\n"
                                    "occbin_constraints; name 'a'; bind y < -1; relax y > -1; end;\n"
                                    "options_.occbin.filter.particle.status=true;\noptions_.occbin.obc_filter='particle';\n"
                                    "options_.occbin.obc_method='news';\n"
                                    "estimated_params; stderr e, 1, inv_gamma_pdf, 1, 2; end; varobs y; estimation(datafile=d, mode_compute=0);\n")
    with pytest.raises(Exception, match="exclude each other"):
        pydyn.dynare(str(tmp_path / "p.mod"))


def test_irf_by_shock_name_and_short_repr(tmp_path):
    mod = tmp_path / "m.mod"
    mod.write_text("var y c; varexo e u; parameters r; r=0.7; model; y=r*y(-1)+e; c=0.5*c(+1)+y+u; end;\n"
                   "shocks; var e; stderr 0.2; var u; stderr 0.1; var e,u=0.01; end; stoch_simul(order=1, irf=8);\n")
    res = pydyn.dynare(mod, quiet=True)
    sol = pydyn.first_order(pydyn.Model(pydyn.run_preprocessor(mod)))
    y = pydyn.irf(sol, "e", periods=8)
    np.testing.assert_allclose(y[:, 0], res.oo_.irfs.y_e.ravel(), atol=1e-15)
    np.testing.assert_allclose(y[:, 1], res.oo_.irfs.c_e.ravel(), atol=1e-15)
    with pytest.raises(ValueError, match="not a shock of the model"):
        pydyn.irf(sol, "zz")
    text = repr(res)
    assert "m.mod" in text and "2 endogenous" in text and len(text) < 500


def test_model_of_a_mod_file_says_what_to_pass(tmp_path):
    f = tmp_path / "m.mod"
    f.write_text("var y;")
    with pytest.raises(pydyn.ModelError, match="run_preprocessor"):
        pydyn.Model(str(f))


def test_sigma_point_variances_stated_in_the_filter_guide():
    from pydyn.nonlinear_filters import unscented_sigma_points
    from pydyn.nonlinear_estimation import particle_options
    for n, kappa, beta, square in ((30, 1.0, 2.0, 32.0), (30, -27.0, 2.0, 4.0), (30, -27.0, 0.0, 2.0)):
        x, w, wc = unscented_sigma_points(n, 1.0, beta, kappa)
        x = np.asarray(x) if len(x) == len(w) else np.asarray(x).T
        for f, v in ((x[:, 0] ** 2, square), (x[:, 0] * x[:, 1], 0.0)):
            assert np.isclose(wc @ (f - w @ f) ** 2, v)
    assert particle_options({"particle.unscented.kappa": -27.0})[0].unscented_kappa == -27.0
