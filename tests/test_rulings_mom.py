"""The method-of-moments bugs ruled on 25 December (groups B): both branches, the corrected one against an independent value."""
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import dynare_bugs as DB
from pydyn.results import ResultsError

DATA = Path(__file__).resolve().parent / "data" / "mom"

BASE = """var y x; varexo e u; parameters rho a; rho=0.8; a=0.5;
model; y=rho*y(-1)+e; x=a*y+0.3*x(-1)+u; end;
steady_state_model; y=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.05; end;
varobs y x;
stoch_simul(order=1,periods=300,irf=0,nomoments,noprint);
send_endogenous_variables_to_workspace;
save('dat.mat', options_.varobs{:});
matched_moments; y*y; x*x; y*x; y*y(-1); x*x(-1); end;
"""
EST = "estimated_params; rho,0.7,0,0.99; a,0.4,0,2; end;\n"
IRFS = "matched_irfs; var y; varexo e; periods 1 2 3; values 0.1 0.07 0.05; end;\n"
#: nonlinear, so that IRF matching at order 2 draws shocks
RBC = """var c k z; varexo e; parameters rho a be de; rho=0.8; a=0.36; be=0.98; de=0.1;
model; 1/c=be/c(+1)*(a*exp(z(+1))*k^(a-1)+1-de); c+k=exp(z)*k(-1)^a+(1-de)*k(-1); z=rho*z(-1)+e; end;
steady_state_model; z=0; k=((1/be-1+de)/a)^(1/(a-1)); c=k^a-de*k; end;
shocks; var e; stderr 0.05; end;
varobs c;
estimated_params; rho,0.7,0,0.99; a,0.35,0.1,0.6; end;
matched_irfs; var c; varexo e; periods 1 2 3; values 0.02 0.022 0.023; end;
"""


def run(tmp_path, text, name="case", **kw):
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    (d / f"{name}.mod").write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(d / f"{name}.mod"), nograph=True, **kw)
    r.bugs = {b.id for b in DB.BUGS.values() for x in w
              if issubclass(x.category, pydyn.DynareBugWarning) and f"#{b.anchor}." in str(x.message)}
    r.said = " ".join(str(x.message) for x in w)
    return r


def both(tmp_path, text, bug, **kw):
    """``(corrected, as Dynare)``; both runs warn."""
    a, b = run(tmp_path, text, "cor", **kw), run(tmp_path, text, "dyn", replicate_dynare_bugs=True, **kw)
    assert bug in a.bugs and bug in b.bugs, (a.bugs, b.bugs)
    return a, b


def num(x):
    return float(np.ravel(x)[0])


def test_j_test_without_the_penalty(tmp_path):
    from pydyn.mom import optimal_weighting_matrix
    text = BASE + "estimated_params; rho,0.7,0,0.99,normal_pdf,0.2,0.2; a,0.4,0,2,normal_pdf,0.5,0.1; end;\n" + (
        "method_of_moments(mom_method=GMM, datafile='dat.mat', order=1, penalized_estimator, mode_compute=0, weighting_matrix=['identity_matrix'], nograph);\n")
    a, b = both(tmp_path, text, "mom-j-test-includes-penalty")
    mom, nobs = a.oo_["mom"], 300
    W = optimal_weighting_matrix(np.asarray(mom["m_data"], float), np.ravel(mom["model_moments"]), 20)
    d = np.ravel(mom["data_moments"]) - np.ravel(mom["model_moments"])
    distance = nobs * d @ W @ d
    penalty = nobs * (((0.7 - 0.2) / 0.2) ** 2 + ((0.4 - 0.5) / 0.1) ** 2)
    assert num(mom["J_test"]["j_stat"]) == pytest.approx(distance, rel=1e-8)
    assert num(b.oo_["mom"]["J_test"]["j_stat"]) == pytest.approx(distance + penalty, rel=1e-8)


def test_smm_variance_factor(tmp_path):
    """tau = 4: Dynare's standard errors are too small by sqrt(1.25), its J statistic too large by 1.25^2."""
    text = BASE + EST + "method_of_moments(mom_method=SMM, datafile='dat.mat', order=1, simulation_multiple=4, mode_compute=4, nograph);\n"
    a, b = both(tmp_path, text, "mom-smm-variance-factor")
    for k in ("rho", "a"):
        assert num(a.oo_["mom"]["smm_std_at_mode"]["parameters"][k]) == pytest.approx(
            num(b.oo_["mom"]["smm_std_at_mode"]["parameters"][k]) * np.sqrt(1.25), rel=1e-8)
    ja, jb = (num(r.oo_["mom"]["J_test"]["j_stat"]) for r in (a, b))
    assert ja == pytest.approx(jb / 1.25 ** 2, rel=1e-8)
    assert ja == pytest.approx(300 / 1.25 * num(a.oo_["mom"]["Q"]), rel=1e-8)


def test_bounded_shock_support_limits_the_measurement_errors(tmp_path):
    text = BASE + EST.replace("end;", "stderr e,0.1,0,1; stderr y,0.01,0,1; end;") + (
        "method_of_moments(mom_method=SMM, datafile='dat.mat', order=1, bounded_shock_support, mode_compute=0, simulation_multiple=5,"
        " burnin=50, weighting_matrix=['optimal'], nograph);\nhi = max(options_mom_hi);\n")
    text = text.replace("\nhi = max(options_mom_hi);\n", "\n")
    a, b = both(tmp_path, text, "mom-bounded-support-measurement-errors")
    got = {}
    for name, r in (("cor", a), ("dyn", b)):
        from scipy.io import loadmat
        o = loadmat(tmp_path / name / name / "method_of_moments" / f"{name}_mom_results.mat", struct_as_record=False)["options_mom_"][0, 0]
        got[name] = o.mom[0, 0].ME_shock_series
    assert got["cor"].max() == 2 and got["cor"].min() == -2
    assert got["dyn"].max() > 2 and got["dyn"].min() == -2
    np.testing.assert_array_equal(got["cor"], np.minimum(got["dyn"], 2))


def test_duplicate_irf_periods(tmp_path):
    text = BASE + EST + "matched_irfs; var y; varexo e; periods 1:2, 2:3, 4; values 0.1, 0.07, 0.05; end;\n" + (
        "method_of_moments(mom_method=irf_matching, mode_compute=0, nograph);\n")
    with pytest.raises(ResultsError, match="duplicate 'periods'"):
        run(tmp_path, text, "cor")
    b = run(tmp_path, text, "dyn", replicate_dynare_bugs=True)
    assert "mom-duplicate-irf-periods" in b.bugs
    np.testing.assert_array_equal(np.ravel(b.oo_["mom"]["data_moments"]), [0.1, 0.07, 0.07, 0.05])


def test_irf_matching_uses_the_same_shocks_at_every_evaluation(tmp_path):
    text = RBC.replace("values 0.02 0.022 0.023;", "values 0.02 0.022 0.023; weights 1e6, 1e6, 1e6;") + (
        "method_of_moments(mom_method=irf_matching, order=2, mode_compute=4, nograph, replic=20, drop=20);\n")
    a, b = both(tmp_path, text, "mom-irf-new-shocks-each-evaluation")
    for r, same in ((a, True), (b, False)):
        est = r._mom_est
        x = np.array(est.x0, float)
        values = [est.objective(x)[0] for _ in range(2)]
        assert (values[0] == values[1]) is same, values
    # the estimate does not move with the rounding: Octave's arithmetic, and a start that differs in the twelfth digit
    others = (run(tmp_path, text, "exact", octave_exact=True), run(tmp_path, text.replace("rho,0.7,", "rho,0.700000000001,"), "again"))
    for k in ("rho", "a"):
        for what in ("irf_matching_mode", "irf_matching_std_at_mode"):
            x = num(a.oo_["mom"][what]["parameters"][k])
            assert x > 0
            for r in others:
                assert num(r.oo_["mom"][what]["parameters"][k]) == pytest.approx(x, rel=1e-4), (k, what)


def test_irf_table_has_the_right_row_names(tmp_path):
    text = BASE + EST + "matched_irfs; var y; varexo e; periods 1; values 0.11; var x; varexo e; periods 1; values 0.22; end;\n" + (
        "method_of_moments(mom_method=irf_matching, mode_compute=0, nograph);\n")
    a, b = run(tmp_path, text, "cor"), run(tmp_path, text, "dyn", replicate_dynare_bugs=True)
    assert "mom-irf-table-row-names" in a.bugs and "mom-irf-table-row-names" in b.bugs

    def rows(r):
        lines = r.mom_report.split("COMPARISON OF MATCHED DATA IRFS AND MODEL IRFS")[1].splitlines()
        return {" ".join(t[:3]): float(t[3]) for t in (ln.split() for ln in lines) if len(t) == 5 and t[0] in ("y", "x")}
    assert rows(a) == {"y e (1)": 0.11, "x e (1)": 0.22}
    assert rows(b) == {"x e (1)": 0.11, "y e (1)": 0.22}                # Dynare sorts the names, the numbers go by varobs
    assert [t["endogenous"] for t in a.matched_irfs_table()] == ["y", "x"]


def test_analytic_jacobian_with_a_steady_state_that_changes_parameters(tmp_path):
    """g7n's steady state file sets gam, which is estimated: the analytic derivatives leave that out."""
    text = (DATA / "g7n.mod").read_text()
    text = text[:text.index("method_of_moments(")] + (
        "method_of_moments(mom_method=GMM, datafile='dat.mat', order=1, mode_compute=0, weighting_matrix=['identity_matrix'], "
        "analytic_jacobian, nograph);\n")
    a, b = both(tmp_path, text, "mom-jacobian-numerical-switch")
    assert a._mom_est.mom["analytic_derivation_mode"] == -2 and b._mom_est.mom["analytic_derivation_mode"] == 0
    for r, right in ((a, True), (b, False)):
        est = r._mom_est
        x = np.array(est.x0, float)
        J = est.residuals_jacobian(x)
        fd = np.empty_like(J)
        for i in range(len(x)):
            h = 1e-6 * max(abs(x[i]), 0.01)
            d = np.zeros(len(x))
            d[i] = h
            fd[:, i] = (est.residuals(x + d) - est.residuals(x - d)) / (2 * h)
        # the steady state file overrides gam, so the moments do not move with it; Dynare's analytic column is that of a free gam
        k = est.names.index("gam")
        np.testing.assert_allclose(np.delete(J, k, 1), np.delete(fd, k, 1), atol=1e-6 * np.abs(fd).max())
        assert np.all(fd[:, k] == 0)
        assert bool(np.abs(J[:, k]).max() < 1e-10) is right, J[:, k]


def test_prior_restriction_warning():
    from pydyn.matlab import Cell, Struct
    from pydyn.results_mom import default_option_mom_values
    some, none = Cell(["x"], (1, 1)), Cell([], (0, 0))
    for irf, moment, corrected, dynare in ((some, none, 1, 0), (none, some, 1, 0), (some, some, 1, 1), (none, none, 0, 0)):
        for replicate, want in ((False, corrected), (True, dynare)):
            said = []
            o = Struct(mom=Struct(mom_method="GMM"))
            opts = Struct(endogenous_prior_restrictions=Struct(irf=irf, moment=moment))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    default_option_mom_values(o, opts, "m", "m", False, log=lambda *a: None, warn=said.append, replicate=replicate)
            except (KeyError, AttributeError):          # the options that follow are of no concern here
                pass
            assert sum("Endogenous prior restrictions" in s for s in said) == want, (irf, moment, replicate)


def test_dynare_stops_after_the_estimation(tmp_path):
    """A prior-restrictions file, and an irf_matching_file in another folder: the default mode runs."""
    text = BASE + EST + IRFS + "method_of_moments(mom_method=irf_matching, mode_compute=0, nograph);\n"
    folder = tmp_path / "w"
    folder.mkdir()
    (folder / "w_prior_restrictions.m").write_text("function lp = w_prior_restrictions(varargin)\nlp = -1e6;\n")
    assert "mom-prior-restrictions-file" in run(tmp_path, text, "w").bugs
    with pytest.raises(ResultsError, match="error while writing"):
        run(tmp_path, text, "w", replicate_dynare_bugs=True)
    other = tmp_path / "f" / "sub"
    other.mkdir(parents=True)
    (other / "same.m").write_text("function [m, check] = same(m, M_, options_mom_, ys)\ncheck = 0;\nend\n")
    text = text.replace("nograph", "irf_matching_file='sub/same', nograph")
    assert "mom-irf-file-other-folder" in run(tmp_path, text, "f").bugs
    with pytest.raises(ResultsError, match="irf_matching_file"):
        run(tmp_path, text, "f", replicate_dynare_bugs=True)


def test_lsqnonlin_with_a_penalty_where_the_model_does_not_solve(tmp_path):
    text = BASE + "estimated_params; rho,0.7,-5,5,normal_pdf,3,0.01; a,0.4,0,2,normal_pdf,0.5,0.1; end;\n" + (
        "method_of_moments(mom_method=GMM, datafile='dat.mat', order=1, penalized_estimator, mode_compute=13, prior_trunc=0,"
        " weighting_matrix=['identity_matrix'], nograph, optim=('TolFun',1e-14));\n")
    a = run(tmp_path, text, "cor")
    assert "mom-simplex-penalized" in a.bugs
    assert np.isfinite(num(a.oo_["mom"]["Q"]))
    with pytest.raises(ResultsError, match="nonconformant"):
        run(tmp_path, text, "dyn", replicate_dynare_bugs=True)


@pytest.mark.parametrize("method, order, field", [("GMM", 2, "ghxx"), ("SMM", 2, "ghs2"), ("GMM", 3, "verbosity")])
def test_linear_model_above_order_1(tmp_path, method, order, field):
    """A linear model has the rules of order 1 whatever the order (stochastic_solvers.m): the default mode gives order 1's estimate."""
    text = BASE + EST + f"method_of_moments(mom_method={method}, datafile='dat.mat', order=ORDER, mode_compute=4, nograph);\n"
    a, one = run(tmp_path, text.replace("ORDER", str(order)), "cor"), run(tmp_path, text.replace("ORDER", "1"), "one")
    for k in ("rho", "a"):
        name = f"{method.lower()}_mode"
        assert num(a.oo_["mom"][name]["parameters"][k]) == num(one.oo_["mom"][name]["parameters"][k])
    bug = "mom-linear-higher-order-stops"
    assert bug in a.bugs and bug not in one.bugs
    assert a.said.count("Hessian is equal to zero") == 1 and "Hessian" not in one.said          # one warning, not two
    with warnings.catch_warnings(record=True) as w, pytest.raises(ResultsError, match=field):
        warnings.simplefilter("always")
        pydyn.dynare(str(tmp_path / "cor" / "cor.mod"), nograph=True, replicate_dynare_bugs=True)
    said = [str(x.message) for x in w if "Hessian is equal to zero" in str(x.message)]
    # order 3: Dynare stops on 'verbosity' (mom-order-3-stops) before it gets there
    assert len(said) == (1 if order == 2 else 0) and all("REPRODUCING" in t for t in said)


def test_irf_matching_of_a_linear_model_at_order_2(tmp_path):
    """irf.m takes order 1: Dynare runs, and so does pydyn in both modes, without drawing shocks."""
    text = BASE + EST + IRFS + "method_of_moments(mom_method=irf_matching, order=ORDER, mode_compute=4, nograph);\n"
    one = run(tmp_path, text.replace("ORDER", "1"), "one")
    for name, replicate in (("cor", False), ("dyn", True)):
        r = run(tmp_path, text.replace("ORDER", "2"), name, replicate_dynare_bugs=replicate)
        assert "mom-irf-new-shocks-each-evaluation" not in r.bugs
        assert "mom-linear-higher-order-stops" in r.bugs and r.said.count("Hessian is equal to zero") == 1
        for k in ("rho", "a"):
            x, y = (num(q.oo_["mom"]["irf_matching_mode"]["parameters"][k]) for q in (r, one))
            assert x == pytest.approx(y, rel=1e-4), k
