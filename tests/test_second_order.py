# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Dynare's default second-order solver (dyn_second_order_solver.m, pydyn/second_order.py) against Dynare 7.2 under Octave 8.4.

The references are made by tools/second_order_refs.py (``--kernels`` for kernels.mat) from the models of tests/data/second_order:
``ref_<case>_qz`` (Dynare's default path), ``_cr`` (``dr=cycle_reduction``), ``_lr`` (``dr=logarithmic_reduction``), ``_ko``
(``k_order_solver``).  Each holds oo_.dr's rules and fuu, and the Jacobian and Hessian that dyn_second_order_solver.m was given."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import ResultsError, second_order as so
from pydyn.perturbation import first_order

DATA = Path(__file__).resolve().parent / "data" / "second_order"
CASES = ["burnside", "collard", "ds1", "fs2000", "AFVRR"]
FIELDS = ("ghxx", "ghxu", "ghuu", "ghs2", "fuu")


def _model_file(case, tmp_path, opts=""):
    for f in DATA.glob(f"{case}_*.m"):
        shutil.copy(f, tmp_path)
    p = tmp_path / f"{case}.mod"
    p.write_text((DATA / f"{case}.mod").read_text().replace("@@OPTS@@", opts))
    return p


def _model(case, tmp_path):
    return pydyn.Model(pydyn.run_preprocessor(_model_file(case, tmp_path)))


def _ref(case, variant):
    return loadmat(DATA / f"ref_{case}_{variant}.mat")


def _ulps(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return float(np.max(np.abs(a - b)) / np.spacing(max(np.max(np.abs(b)), 1e-300))) if a.size else 0.0


# ------------------------------------------------------------------------------------------------ the MEX kernels and operators
@pytest.fixture
def one_order(monkeypatch):
    """The library with the BLAS it is linked with (Octave's bits): the default mode uses scipy's."""
    monkeypatch.setenv("PYDYN_REGROUP", "0")


def test_kernels_are_bit_for_bit_dynares(one_order):
    k = loadmat(DATA / "kernels.mat", spmatrix=False)
    eq = np.testing.assert_array_equal
    eq(so.gensylv(2, k["sy_A"], k["sy_B"], k["sy_C"], k["sy_D"]), k["sy_X"])
    eq(so.gensylv(2, k["sy_A"], k["sy_B2"], k["sy_C"], k["sy_D"]), k["sy_X2"])              # zero columns of B
    eq(so.A_times_B_kronecker_C(k["ak_A"], k["ak_B"], k["ak_C"]), k["ak_ABC"])
    eq(so.A_times_B_kronecker_C(k["ak_A2"], k["ak_B"]), k["ak_AB"])
    H = k["sh_H"]
    eq(so.sparse_hessian_times_B_kronecker_C(H, k["sh_B"], None, 1), k["sh_BB"])
    eq(so.sparse_hessian_times_B_kronecker_C(H, k["sh_B"], k["sh_C"], 1), k["sh_BC"])
    eq(so.sparse_hessian_times_B_kronecker_C(H, k["sh_B"], k["sh_C"], 2), k["sh_BC"])        # threads do not change the bits


def test_octave_operators_are_bit_for_bit(one_order):
    k = loadmat(DATA / "kernels.mat", spmatrix=False)
    eq = np.testing.assert_array_equal
    eq(so.mtimes(k["mt_A"], k["mt_B"]), k["mt_AB"])                      # DGEMM
    eq(so.mtimes(k["mt_A"], k["mt_v"]), k["mt_Av"])                      # DGEMV
    eq(so.mtimes(k["mt_r"], k["mt_A"]), k["mt_rA"])                      # row vector times matrix
    eq(so.mtimes(k["mt_r5"], k["mt_v"]), k["mt_rv"])                     # DDOT
    eq(so.sparse_mtimes(k["sm_S"], k["mt_B"]), k["sm_SB"])
    for name in ("full", "upper", "lower", "spd", "diag", "sym"):       # the matrix types Octave's A\B tells apart
        eq(so.left_divide(k[f"ld_{name}"], k["ld_B"]), k[f"ld_{name}_X"])


def test_singular_left_divide_warns_and_falls_back_to_least_squares():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.warns(UserWarning, match="singular to machine precision"):
        x = so.left_divide(A, np.array([[1.0], [2.0]]))
    np.testing.assert_allclose(A @ x, [[1.0], [2.0]], atol=1e-14)         # Octave: the minimum norm solution


# ------------------------------------------------------------------------------------------------ the solver
@pytest.mark.parametrize("case", CASES)
def test_second_order_step_is_bit_for_bit_from_dynares_first_order_rules(case, tmp_path, one_order):
    """Given Dynare's g1, g2, ghx and ghu, dyn_second_order_solver.m's results come out with the same bits."""
    m = _model(case, tmp_path)
    r = _ref(case, "qz")
    g1 = np.asarray(r["g1"], float)
    nk = g1.shape[1]
    t = np.asarray(r["g2"], float)
    rows, c = t[:, 0].astype(int) - 1, t[:, 1].astype(int) - 1
    p, q = c % nk, c // nk
    keep = p <= q
    dr = {"ghx": r["ghx"], "ghu": r["ghu"], "order_var": np.asarray(r["order_var"]).ravel().astype(int) - 1}
    out = so.dyn_second_order_solver(g1, (rows[keep], np.column_stack([p[keep], q[keep]]), t[keep, 2]), dr,
                                     m.lead_lag_incidence, nk, m.n_exo, m.n_exo_det, m.Sigma_e)
    for k in FIELDS:
        np.testing.assert_array_equal(out[k], np.asarray(r[k], float).reshape(out[k].shape), err_msg=k)


@pytest.mark.parametrize("case", CASES)
def test_derivatives_are_bit_for_bit_dynares(case, tmp_path):
    m = _model(case, tmp_path)
    r = _ref(case, "qz")
    g1, (rows, cols, vals), nk = so._derivatives(m, np.asarray(r["ys"], float).ravel(), np.asarray(r["params"], float).ravel())
    np.testing.assert_array_equal(g1, r["g1"])
    t = np.asarray(r["g2"], float)
    ref = {(int(a) - 1, (int(b) - 1) % nk, (int(b) - 1) // nk): v for a, b, v in t}
    mine = {}
    for a, (p, q), v in zip(rows, cols, vals):
        if v != 0:                                          # Octave's sparse() drops the zeros
            mine[(int(a), int(p), int(q))] = v
            mine[(int(a), int(q), int(p))] = v
    assert mine == ref


@pytest.mark.parametrize("variant,opts", [("qz", ""), ("cr", ",dr=cycle_reduction"), ("lr", ",dr=logarithmic_reduction")])
@pytest.mark.parametrize("case", CASES)
def test_stoch_simul_against_dynare(case, variant, opts, tmp_path):
    """pydyn.dynare(order2_solver='dynare') at order 2 with QZ and with the reductions: oo_.dr.{ghx, ghu, ghxx, ghxu, ghuu, ghs2, fuu}.
    What separates the results from Dynare's is pydyn's first-order solution (the step above is bit for bit)."""
    if not (DATA / f"ref_{case}_{variant}.mat").exists():
        pytest.skip("Dynare itself does not solve this case (see test_reduction_needing_an_invertible_current_matrix)")
    ref = _ref(case, variant)
    res = pydyn.dynare(_model_file(case, tmp_path, opts), nosave=True, order2_solver="dynare")
    dr = res.oo_["dr"]
    for k in ("ghx", "ghu") + FIELDS:
        got, want = np.asarray(dr[k], float), np.asarray(ref[k], float).reshape(np.shape(dr[k]))
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-7 * np.max(np.abs(want)), err_msg=f"{case} {variant} {k}")
    if variant != "qz":                                     # the reductions compute no eigenvalues (Dynare's oo_.dr has none)
        assert "eigval" not in dr


@pytest.mark.parametrize("opts,name", [(",dr=cycle_reduction", "cycle"), (",dr=logarithmic_reduction", "logarithmic")])
def test_reduction_needing_an_invertible_current_matrix(opts, name, tmp_path):
    """ds1 has a variable that is not current: Dynare stops (dyn_first_order_solver.m), so does pydyn, at order 2 as at order 1."""
    with pytest.raises(ResultsError, match=f"The {name} reduction algorithm can't be used when the coefficient matrix for current"):
        pydyn.dynare(_model_file("ds1", tmp_path, opts), nosave=True)


def test_dynare_path_agrees_with_the_k_order_library(tmp_path):
    """The two algorithms solve the same equations: the rules agree to rounding (they are not the same bits)."""
    p = _model_file("fs2000", tmp_path)
    a = pydyn.dynare(p, nosave=True, order2_solver="korder").oo_["dr"]
    b = pydyn.dynare(p, nosave=True, order2_solver="dynare").oo_["dr"]
    for k in ("ghx", "ghu") + FIELDS:
        np.testing.assert_allclose(np.asarray(b[k], float), np.asarray(a[k], float), rtol=1e-8, atol=1e-10, err_msg=k)


# ------------------------------------------------------------------------------------------------ which algorithm runs
@pytest.fixture
def spy(monkeypatch):
    calls = []
    import pydyn.korder as ko
    real_ko, real_so = ko.k_order, so.second_order
    monkeypatch.setattr(ko, "k_order", lambda *a, **k: (calls.append("korder"), real_ko(*a, **k))[1])
    monkeypatch.setattr(so, "second_order", lambda *a, **k: (calls.append("dynare"), real_so(*a, **k))[1])
    return calls


def _run(tmp_path, opts="", **kw):
    return pydyn.dynare(_model_file("fs2000", tmp_path, opts), nosave=True, **kw)


def test_selection_of_the_order_2_algorithm(tmp_path, spy):
    _run(tmp_path, order2_solver="korder")
    assert spy == ["korder"]
    spy.clear()
    _run(tmp_path, order2_solver="dynare")
    assert spy == ["dynare"]
    spy.clear()
    _run(tmp_path)                                                       # the default
    assert spy == [so.DYNARE_DEFAULT_ORDER2_SOLVER]


def test_k_order_solver_in_the_mod_file_keeps_the_library(tmp_path, spy):
    res = _run(tmp_path, ",k_order_solver", order2_solver="dynare")
    assert spy == ["korder"]
    assert "ghxx" in res.oo_["dr"]


def test_reductions_at_order_2_always_use_dynares_path(tmp_path, spy):
    for opts in (",dr=cycle_reduction", ",dr=logarithmic_reduction"):
        spy.clear()
        _run(tmp_path, opts, order2_solver="korder")
        assert spy == ["dynare"]


def test_a_reduction_with_k_order_solver_is_dynares_error(tmp_path):
    with pytest.raises(ResultsError, match="not compatible with k_order_solver"):
        _run(tmp_path, ",dr=cycle_reduction,k_order_solver")


def test_fuu_is_stored_by_the_dynare_path(tmp_path):
    dr = _run(tmp_path, order2_solver="dynare").oo_["dr"]
    np.testing.assert_array_equal(np.asarray(dr["fuu"], float).shape, (15, 1))
    ref = _ref("fs2000", "qz")
    np.testing.assert_allclose(np.asarray(dr["fuu"], float), ref["fuu"], rtol=0, atol=1e-9 * np.max(np.abs(ref["fuu"])))


@pytest.mark.parametrize("solver", ["dynare", "korder"])
def test_varexo_det_terms_in_oo_dr(solver, tmp_path):
    """stochastic_solvers.m's varexo_det part (ghud, and at order 2 ghxud, ghudud, ghuud): the cell arrays as Dynare stores them."""
    ref = _ref("exodet", "qz")
    dr = pydyn.dynare(_model_file("exodet", tmp_path), nosave=True, order2_solver=solver).oo_["dr"]
    assert float(dr["exo_det_length"]) == 4
    for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "fuu"):
        want = np.asarray(ref[k], float)
        np.testing.assert_allclose(np.asarray(dr[k], float), want.reshape(np.shape(dr[k])), rtol=0, atol=1e-6 * np.max(np.abs(want)), err_msg=k)
    for k in ("ghud", "ghxud", "ghuud", "ghudud"):
        cell, want = dr[k], ref[k]
        assert tuple(cell.shape) == want.shape, k
        for n, got in enumerate(cell.items):
            w = np.asarray(want[np.unravel_index(n, want.shape, order="F")], float)
            assert np.asarray(got).size == w.size, (k, n)
            if w.size:
                np.testing.assert_allclose(np.asarray(got, float).reshape(w.shape), w, rtol=0, atol=1e-6 * max(np.max(np.abs(w)), 1e-12), err_msg=f"{k}{{{n}}}")


def test_k_order_solver_has_no_varexo_det_terms(tmp_path):
    dr = pydyn.dynare(_model_file("exodet", tmp_path, ",k_order_solver"), nosave=True).oo_["dr"]
    assert "ghud" not in dr and "exo_det_length" not in dr


def test_invalid_option_value(tmp_path):
    with pytest.raises(ValueError, match="order2_solver"):
        _run(tmp_path, order2_solver="matlab")


def test_python_api(tmp_path):
    m = _model("fs2000", tmp_path)
    sol = first_order(m)
    dr = so.second_order(m, sol=sol)
    assert dr["order"] == 2 and dr["ghxx"].shape == (15, 16) and dr["fuu"].shape == (15, 1)
    m.order2_solver = "dynare"
    dr2 = so.order2_rules(m)
    np.testing.assert_array_equal(dr2["ghxx"], so.second_order(m)["ghxx"])
    m.order2_solver = "korder"
    assert "g_2" in so.order2_rules(m)                               # the library's folded tensors


def test_errors_of_stochastic_solvers(tmp_path):
    """The restrictions of stochastic_solvers.m at order 2 on the MATLAB path (the library solves such models)."""
    mod = tmp_path / "fwd.mod"
    mod.write_text("var y; varexo e; parameters b; b=0.5;\nmodel; exp(y) = b*exp(y(+1))+1-b+e; end;\ninitval; y=0; end;\n"
                   "shocks; var e=1; end;\nstoch_simul(order=2,irf=0,nograph,noprint);\n")
    with pytest.raises(ResultsError, match="not implemented for purely forward models"):
        pydyn.dynare(mod, nosave=True, order2_solver="dynare")
    mod.write_text("var y; varexo e; parameters b; b=0.5;\nmodel; exp(y) = b*exp(y(-1))+1-b+e; end;\ninitval; y=0; end;\n"
                   "shocks; var e=1; end;\nstoch_simul(order=2,irf=0,nograph,noprint);\n")
    with pytest.raises(ResultsError, match="not implemented for purely backward models"):
        pydyn.dynare(mod, nosave=True, order2_solver="dynare")
    with pytest.raises(ResultsError, match="[Ll]oglinear"):
        _run(tmp_path, ",loglinear", order2_solver="dynare")


def _sectors(n):
    """n growth models whose productivities are linked."""
    r = range(1, n + 1)
    return "\n".join(
        ["var " + " ".join(f"k{i} a{i} c{i}" for i in r) + ";", "varexo " + " ".join(f"e{i}" for i in r) + ";",
         "parameters alp bet del rho gam; alp=0.33; bet=0.99; del=0.025; rho=0.9; gam=2;", "model;"]
        + [f"c{i}^(-gam) = bet*c{i}(+1)^(-gam)*(alp*exp(a{i}(+1))*k{i}^(alp-1)+1-del);\nc{i} + k{i} = exp(a{i})*k{i}(-1)^alp + (1-del)*k{i}(-1);\n"
           f"a{i} = rho*a{i}(-1) + e{i}" + (f" + 0.05*a{i - 1}(-1);" if i > 1 else ";") for i in r]
        + ["end;", "steady_state_model;"] + [f"a{i} = 0; k{i} = ((1/bet-1+del)/alp)^(1/(alp-1)); c{i} = k{i}^alp - del*k{i};" for i in r]
        + ["end;", "shocks;"] + [f"var e{i}; stderr 0.01;" for i in r] + ["end;", "stoch_simul(order=2,irf=5,nograph,noprint);", ""])


def test_large_models_by_matrix_products(tmp_path):
    """The default mode's route for models with many states: the rules, fuu and the results of stoch_simul are those of Dynare's steps."""
    (tmp_path / "s.mod").write_text(_sectors(7))
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "s.mod"))
    assert m.n_endo == 21 and len(first_order(m).state_var) >= so.FROM_STATES
    pa, pb = {}, {}
    a, b = so.second_order(m, route="dynare", parts=pa), so.second_order(m, parts=pb)
    assert (a["route"], b["route"]) == ("dynare", "products")
    for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "fuu"):
        assert a[k].shape == b[k].shape
        np.testing.assert_allclose(b[k], a[k], rtol=0, atol=1e-10 * np.abs(a[k]).max(), err_msg=k)
    for k in ("LHS", "RHS"):
        np.testing.assert_allclose(pb[k], pa[k], rtol=0, atol=1e-10 * np.abs(pa[k]).max())
    m._order2_as_dynare = True                                       # order2_solver='dynare' given to pydyn.dynare()
    assert so.second_order(m)["route"] == "dynare"
    r = [pydyn.dynare(tmp_path / "s.mod", nosave=True, **kw).oo_ for kw in ({}, {"order2_solver": "dynare"})]
    for f in ("mean", "var"):
        np.testing.assert_allclose(r[0][f], r[1][f], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(r[0]["dr"]["ghxx"], r[1]["dr"]["ghxx"], rtol=0, atol=1e-10 * np.abs(r[1]["dr"]["ghxx"]).max())
    assert sorted(r[0]["dr"]) == sorted(r[1]["dr"])


def test_octave_mode_and_small_models_keep_dynares_steps(tmp_path, monkeypatch):
    assert so.second_order(_model("fs2000", tmp_path))["route"] == "dynare"
    (tmp_path / "s.mod").write_text(_sectors(7))
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "s.mod"))
    monkeypatch.setenv("PYDYN_REGROUP", "0")
    assert so.second_order(m)["route"] == "dynare"
    with pytest.raises(ValueError, match="route"):
        so.second_order(m, route="other")
