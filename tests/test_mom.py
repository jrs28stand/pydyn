"""method_of_moments (GMM, SMM, IRF matching) against numbers of Dynare 7.2 under Octave 8.4.

tests/data/mom/*.mod are small cases, one per option that changes numbers; mom_octave.json has Octave's oo_.mom.  For the cases with order=3
(g3, g3n, s3, s4) Dynare needed a one-line change of k_order_pert.m (options_.verbosity = 0): as shipped it stops there."""
import json
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.results import ResultsError

DATA = Path(__file__).parent / "data" / "mom"
REF = json.loads((DATA / "mom_octave.json").read_text())
#: relative tolerance where the results are not Octave's to the last bit: g3 (the pruned system's derivatives at order 3 are summed in another order);
#: s3, s4: Dynare's k-order library adds in the order of its threads, two runs in Octave differ as much
TOL = {"g3": 1e-8, "s3": 1e-3, "s4": 1e-9}


def run(tmp_path, text, name="case", **kw):
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    shutil.copy(DATA / "shift_irf.m", d)
    (d / f"{name}.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(d / f"{name}.mod"), nograph=True, **kw)


def flat(x, p=""):
    out = {}
    if hasattr(x, "items"):
        for k, v in x.items():
            out.update(flat(v, f"{p}.{k}" if p else k))
    else:
        out[p] = x
    return out


def compare(r, case, rtol, skip=(), least=4):
    mine = flat(r.oo_["mom"])
    n = 0
    for k, (shape, vals) in REF[case].items():
        if any(k.startswith(s) for s in skip):
            continue
        a = np.asarray(mine[k], float)
        b = np.array(vals, float).reshape(shape, order="F")
        np.testing.assert_allclose(np.ravel(a, order="F"), np.ravel(b, order="F"), rtol=rtol, atol=1e-300, err_msg=f"{case}: {k}")
        n += 1
    assert n >= least


@pytest.mark.parametrize("case", sorted(REF))
def test_octave_mode(tmp_path, case, monkeypatch):
    if case in ("g3", "g3n", "s3", "s4"):            # order 3: Dynare 7.2 stops; its numbers were recorded with the missing field added
        from pydyn import results_mom
        real = results_mom.dynare_bug
        monkeypatch.setattr(results_mom, "dynare_bug", lambda i, rep, run=None: False if i == "mom-order-3-stops" else real(i, rep, run))
    r = run(tmp_path, (DATA / f"{case}.mod").read_text(), case, octave_exact=True, replicate_dynare_bugs=True)
    # GetPosteriorMeanVariance is corrected (registered bug mh-posterior-variance-parts)
    compare(r, case, TOL.get(case, 1e-10), skip=("posterior.metropolis.Variance",) + (("weighting_info.Sw",) if case == "s3" else ()))


@pytest.mark.parametrize("case, rtol, skip", [
    ("g2", 1e-4, ()), ("s5", 1e-5, ()), ("i3", 1e-5, ()), ("i1", 1e-3, ()),
    # three observed variables and two shocks: the inverse of the moments' covariance matrix has no exact digits to compare
    ("g3n", 1e-5, ("weighting_info", "Q", "J_test", "gmm_std_at_mode")), ("g7n", 1e-5, ("weighting_info", "Q", "J_test", "gmm_std_at_mode")),
    # flat objective: the value is the same, not the point
    ("i2", 1e-3, ("irf_matching_", "weighting_info", "model_moments")), ("i6", 1e-3, ("irf_matching_", "model_moments"))])
def test_default_mode(tmp_path, case, rtol, skip, monkeypatch):
    if case == "g3n":
        from pydyn import results_mom
        real = results_mom.dynare_bug
        monkeypatch.setattr(results_mom, "dynare_bug", lambda i, rep, run=None: False if i == "mom-order-3-stops" else real(i, rep, run))
    r = run(tmp_path, (DATA / f"{case}.mod").read_text(), case, replicate_dynare_bugs=True)          # default arithmetic
    compare(r, case, rtol, skip=skip, least=2)


# ------------------------------------------------------------------ parts, bit for bit
def test_simulation_and_filters_bit_for_bit(tmp_path):
    """simult_.m at order 2 (with and without pruning) and order 3 with pruning; HP, one-sided HP and band-pass filters."""
    from pydyn import moments as M, reflapack as R
    f = np.load(DATA / "exact_octave.npz")
    r = run(tmp_path, (DATA / "sim3.mod").read_text(), "sim3", octave_exact=True)
    if not R.available():
        pytest.skip("Octave's LAPACK is not available")
    for k in ("res3", "res2p", "res2"):
        assert np.array_equal(np.asarray(r.oo_[k]), f[k]), k
    y, old = f["flt_y"], R.EXACT
    try:
        R.EXACT = True
        assert np.array_equal(M.hp_filter(y, 1600)[1], f["flt_h"])
        assert np.array_equal(M.one_sided_hp_filter(y, 1600)[1], f["flt_h1"])
        assert np.array_equal(M.one_sided_hp_filter(y, 6.25)[1], f["flt_h2"])
        assert np.array_equal(M.baxter_king_filter(y, 6, 32, 12), f["flt_b"])
        assert np.array_equal(M.baxter_king_filter(y[:, :1], 5, 40, 8), f["flt_b2"])
    finally:
        R.EXACT = old
    np.testing.assert_allclose(M.hp_filter(y, 1600)[1], f["flt_h"], rtol=1e-8, atol=1e-10)


@pytest.fixture(scope="module")
def brock_mirman(tmp_path_factory):
    d = tmp_path_factory.mktemp("bm")
    (d / "bm.mod").write_text((DATA / "brock_mirman.mod").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(d / "bm.mod"), nograph=True).model


def _rules(m, order):
    from pydyn.korder import k_order
    from pydyn.steady import steady_state

    def rules(p, S):
        ys, pp = steady_state(m, np.array(p, float))
        return k_order(m, order=order, ys=np.asarray(ys, float), params=pp, pruning=False, loglinear=False, Sigma_e=S, qz_criterium=1 + 1e-6)
    return rules


@pytest.mark.parametrize("mode, tol", [(0, 1e-11), (-1, 1e-6), (-2, 1e-6)])
def test_solution_derivatives_against_the_true_ones(brock_mirman, mode, tol):
    """Dynare's analytic_derivatives/BrockMirman_PertParamsDerivs.mod: a model whose policy functions are known (symbolic derivatives of the test)."""
    from pydyn.perturbation_params_derivs import solution_derivatives
    m, f = brock_mirman, np.load(DATA / "exact_octave.npz")
    S, p = np.asarray(m.Sigma_e, float), np.asarray(m.params, float).copy()
    est = [m.param_names.index(q) for q in "rhoA betta alph sigA sigX Xss dumepsX dumK dumepsA dumA".split()]
    rules = _rules(m, 3)
    D = solution_derivatives(m, rules(p, S), S, est, range(3), [(0, 1)], 3, params=p, mode=mode, rules=rules)
    names = [k[4:] for k in f.files if k.startswith("sym_")]
    assert len(names) == 15
    for k in names:
        a = f["sym_" + k]
        assert np.max(np.abs(D[k].reshape(a.shape, order="F") - a)) <= tol * max(1.0, np.max(np.abs(a))), k


@pytest.mark.parametrize("order", [1, 2, 3])
def test_pruned_state_space_derivatives(brock_mirman, order):
    """``pruned_system(derivs=...)`` against finite differences of the moments, and the values against pydyn.moments' version."""
    from pydyn.perturbation_params_derivs import solution_derivatives
    from pydyn.pruned_octave import pruned_system
    from pydyn.perturbation import dr_ordering
    m = brock_mirman
    S, p = np.asarray(m.Sigma_e, float) * 0.01, np.asarray(m.params, float).copy()
    rules = _rules(m, order)
    _, st, cnt = dr_ordering(m.lead_lag_incidence)
    indx = cnt["nstatic"] + np.arange(len(st))
    o = dict(qz_criterium=1 - 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_doubling_tol=1e-16, schur_vec_tol=1e-11, ar=2)
    indy, ip = np.arange(4), [m.param_names.index("alph"), m.param_names.index("rhoA")]
    dr = rules(p, S)
    D = solution_derivatives(m, dr, S, ip, [1], [(0, 1)], order, params=p)
    D["dYss"] = np.hstack([np.zeros((m.n_endo, 2)), D["dYss"]])
    r = pruned_system(dr, S, indx, indy, order, 2, o, derivs=D)
    for j, q in enumerate(ip):
        h, v = 1e-6, []
        for s in (h, -h):
            pp = p.copy()
            pp[q] += s
            v.append(pruned_system(rules(pp, S), S, indx, indy, order, 2, o))
        for k in ("E_y", "Var_y"):
            num = (np.asarray(v[0][k]) - np.asarray(v[1][k])) / (2 * h)
            mine = np.asarray(r["d" + k])[..., 2 + j].reshape(num.shape)
            np.testing.assert_allclose(mine, num, atol=2e-6 * max(1.0, np.abs(num).max()))


@pytest.mark.usefixtures("dynare_order3_autocovariances")          # numerical derivatives of Octave's moments
def test_order3_corrected_derivatives(tmp_path):
    """Dynare's analytic standard errors at order 3 are a little wrong (bugs ident-*, whose derivatives they use); pydyn's agree with the
    numerical ones."""
    a = run(tmp_path, (DATA / "g3.mod").read_text(), "g3", octave_exact=True).oo_["mom"]["gmm_std_at_mode"]
    n = REF["g3n"]
    for k, v in flat(a).items():
        assert float(v) == pytest.approx(n["gmm_std_at_mode." + k][1][0], rel=6e-6)
    bad = REF["g3"]["gmm_std_at_mode.shocks_std.eb"][1][0]
    assert abs(bad / n["gmm_std_at_mode.shocks_std.eb"][1][0] - 1) > 2e-5


# ------------------------------------------------------------------ use from Python and from MATLAB lines
def test_python_irf_matching_file_equals_the_m_file(tmp_path):
    def shift_irf(irfs, model):
        y = irfs.copy()
        j = model.endo_names.index("n")
        y[1:, j] = irfs[:-1, j]
        y[0, j] = 0
        y[:, j] *= 100 / model.ys[j] / model.param("gam")
        return y
    r = run(tmp_path, (DATA / "i6.mod").read_text(), "i6", functions={"shift_irf": shift_irf})
    m = run(tmp_path, (DATA / "i6.mod").read_text(), "i6m")
    assert float(r.oo_["mom"]["Q"]) == pytest.approx(float(m.oo_["mom"]["Q"]), rel=1e-12)
    np.testing.assert_allclose(np.asarray(r.oo_["mom"]["model_moments"]), np.asarray(m.oo_["mom"]["model_moments"]), rtol=1e-10)


def test_python_method_and_matlab_call(tmp_path):
    text = (DATA / "i1.mod").read_text()
    i = text.index("method_of_moments(")
    r = run(tmp_path, text[:i], "i1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r.method_of_moments("irf_matching", mode_compute=4, nograph=True)
    compare(r, "i1", 1e-3)
    table = r.matched_irfs_table()
    assert [t["endogenous"] for t in table] == ["c"] * 5 + ["n"] * 3 + ["inv"] * 2 and table[4]["period"] == 6 and table[4]["data"] == 0.003
    assert {t["shock"] for t in table[:8]} == {"ez"} and table[-1]["shock"] == "eb"


def test_fields_of_the_optimisers_set_in_matlab_lines(tmp_path):
    """options_.csminwel.maxiter = 1 before the command counts (it was ignored without a message), the optim option overrides it."""
    text = (DATA / "i1.mod").read_text()
    one = run(tmp_path, text.replace("method_of_moments(", "options_.csminwel.maxiter = 1;\nmethod_of_moments("), "a1")
    opt = run(tmp_path, text.replace("mode_compute=4", "mode_compute=4, optim=('MaxIter',1)"), "a2")
    both = run(tmp_path, text.replace("method_of_moments(", "options_.csminwel.maxiter = 1;\nmethod_of_moments(")
               .replace("mode_compute=4", "mode_compute=4, optim=('MaxIter',1000)"), "a3")
    q = [float(r.oo_["mom"]["Q"]) for r in (one, opt, both)]
    assert q[0] == q[1] > q[2] and q[2] == pytest.approx(REF["i1"]["Q"][1][0], rel=1e-6)


# ------------------------------------------------------------------ checks and messages
@pytest.mark.parametrize("case, old, new, message", [
    ("g1", "matched_moments;", "matched_moments; k*k;", "it is not a varobs"),
    ("g6a", "order=1", "order=1, hp_filter=1600", "only supported for SMM"),
    ("g1", "c; n; inv; c*c; c*n; c*inv; n*n; n*inv; inv*inv; c*c(-1); n*n(-1); inv*inv(-1); c*n(-2);", "c; n;", "at least as many moments as parameters"),
    ("i1", "mode_compute=4", "mode_compute=13", "not yet supported for IRF matching"),
    ("i1", "weights 10, 20;", "weights 10, 0;", "inv"),
    ("i6", "irf_matching_file=shift_irf", "irf_matching_file=nofile", "Could not find"),
])
def test_errors(tmp_path, case, old, new, message):
    text = (DATA / f"{case}.mod").read_text()
    assert old in text
    with pytest.raises((ResultsError, pydyn.ModelError), match=message):
        run(tmp_path, text.replace(old, new), "bad")


@pytest.mark.parametrize("case, message", [("g3n", "verbosity"), ("g7", "dynatol")])
def test_dynare_stops_reproduced(tmp_path, case, message):
    """Fields that default_option_mom_values.m does not hand over stop Dynare: order=3 or k_order_solver, and analytic_standard_errors when the
    steady state changes estimated parameters."""
    text = (DATA / "g7n.mod").read_text().replace("nograph", "analytic_standard_errors, nograph") if case == "g7" else (DATA / f"{case}.mod").read_text()
    with pytest.raises(ResultsError, match=message):
        run(tmp_path, text, case, octave_exact=True, replicate_dynare_bugs=True)


def test_mislabelled_table_and_ignored_restrictions_are_reported(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    (d / "w.mod").write_text((DATA / "i1.mod").read_text())
    (d / "w_prior_restrictions.m").write_text("function lp = w_prior_restrictions(varargin)\nlp = -1e6;\n")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(d / "w.mod"), nograph=True)
    text = " ".join(str(x.message) for x in w)
    assert "is not used by method_of_moments" in text and "mom-irf-table-row-names" in text and "are in another order" not in text
    assert "COMPARISON OF MATCHED DATA IRFS AND MODEL IRFS" in r.mom_report


def test_save_struct(tmp_path):
    from scipy.io import loadmat
    run(tmp_path, "var y; varexo e; model; y=e; end;\ndd.a=[1 2]; dd.b='x';\nsave('f.mat','-struct','dd');\nsave('-v7','g.mat','-struct','dd','a');\n", "s")
    assert loadmat(tmp_path / "s" / "f.mat")["a"].tolist() == [[1, 2]]
    assert "b" not in loadmat(tmp_path / "s" / "g.mat")


def test_tex_files(tmp_path):
    """The TeX tables and figure loaders of a Bayesian IRF matching with TeX and mode_check, line by line against Dynare's."""
    d = tmp_path / "fl"
    d.mkdir()
    (d / "fl.mod").write_text((DATA / "fl.mod").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(d / "fl.mod"), octave_exact=True, replicate_dynare_bugs=True)

    def lines(p):
        return [re.sub(r"^% *\d\d-\w{3}-\d{4} [\d:]+", "%", x) for x in p.read_text().splitlines()]
    files = sorted((DATA / "tex").glob("*.tex"))
    assert len(files) == 11
    for f in files:
        assert lines(d / "fl" / "latex" / f.name) == lines(f), f.name
    assert (d / "fl" / "graphs").is_dir() and list((d / "fl" / "graphs").glob("fl_matched_irf_ez1.*"))
