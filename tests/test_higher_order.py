# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Perturbation orders 3 and above (docs/HIGHER_ORDER.md) against Dynare 7.2 run by Octave 8.4.

reference/higher_order/*.mod were run by Octave (``res.mat`` saved as ``<name>.mat``); pydyn.dynare runs the same files in
Octave mode and saves the same variables:

* ``ho_burnside``: the Burnside (1998) model at orders 3 (unpruned: k_order_simul), 4 (pruned and not), 5 and 6: rules,
  simulations, GIRFs, simulated moments, simul_replic, forecast;
* ``ho_rbc``: an RBC model with two correlated shocks and auxiliary variables (a lag and a lead of two periods) at orders 3
  and 5, pruned and not, with variance decompositions, relative_irf, irf_shocks and a histval start at order 4;
* ``ho_ramsey``: Ramsey policy with two shocks, welfare at orders 3 and 4 (k_order_welfare, k_order_mean), with and without
  histval;
* ``ho_particle``: nonlinear filters at order 3 (local_state_space_iteration_3, pruned or not; sis, apf, gf, nlkf;
  nonlinear_filter_initialization 1 and 2).

Plus the analytical policy function of the Burnside model at orders 4 to 7 and the Dynare bugs met at higher order.
"""
import shutil
import warnings
from math import factorial
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import korder

REF = Path(__file__).resolve().parent.parent / "reference" / "higher_order"

pytestmark = [pytest.mark.skipif(not korder.have_mex(), reason="k-order library with Dynare's Fortran MEX files not built"),
              pytest.mark.octave_exact]

#: the k-order library's rules are reproducible to about 1e-15 relative only (docs/HIGHER_ORDER.md, "Rounding")
RULE = dict(rtol=1e-12, atol=1e-14)


def _run(tmp_path, name, extra=(), replicate=False):
    for f in (f"{name}.mod",) + tuple(extra):
        shutil.copy(REF / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(tmp_path / f"{name}.mod", replicate_dynare_bugs=replicate)
    return res, loadmat(tmp_path / "res.mat"), loadmat(REF / f"{name}.mat")


def _check(ours, ref, keys, **tol):
    for k in keys:
        a, b = np.asarray(ours[k], float), np.asarray(ref[k], float)
        assert a.shape == b.shape, k
        np.testing.assert_allclose(a, b, err_msg=k, **tol)


@pytest.fixture(scope="module")
def burnside(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("ho_burnside"), "ho_burnside")


@pytest.fixture(scope="module")
def rbc(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("ho_rbc"), "ho_rbc")


def test_burnside_rules_simulations_irfs(burnside):
    _, ours, ref = burnside
    # rules and every path that goes through k_order_simul: bit for bit (the model is small enough for the library)
    _check(ours, ref, ["o3_g3", "o4_g0", "o4_g4", "o5_g5", "o6_g6", "o4p_pg2", "o4p_pg4"], **RULE)
    _check(ours, ref, ["o3_sim", "o3_ex", "o4_sim", "o4p_sim", "o6_sim", "o3_irf", "o4_irf", "o4p_irf", "o5_irf"],
           rtol=1e-13, atol=1e-15)
    _check(ours, ref, ["f4_mean", "f4_lb", "f4_ub"], rtol=1e-12, atol=1e-14)
    # simulated moments: pydyn's disp_moments arithmetic (sums) is not Octave's order of operations (all orders)
    _check(ours, ref, ["o3_mean", "o3_var", "o3_ac", "o4_mean", "o4_var", "o4_skew", "o4_kurt", "o4p_mean"],
           rtol=1e-10, atol=1e-14)
    assert ours["o5_has_mean"].item() == ref["o5_has_mean"].item()     # order 5, periods = 0: no new moments


def test_rbc_aux_vars_two_shocks(rbc):
    _, ours, ref = rbc
    _check(ours, ref, ["r3_g3", "r5_g0", "r5_g5", "r5p_pg5"], **RULE)
    _check(ours, ref, ["r3_sim", "r3p_sim", "r5_sim", "r5p_sim", "r4h_sim", "r3_irf_c", "r3_irf_k", "r3p_irf_y", "r5_irf_c"],
           rtol=1e-11, atol=1e-14)
    _check(ours, ref, ["r3_mean", "r3_var", "r3_vd", "r3p_vd", "r5_vd", "r5_mean"], rtol=1e-10, atol=1e-13)


def test_rbc_oo_dr_of_the_last_call(rbc):
    res, _, ref = rbc
    # the last stoch_simul: order 4, pruned (options_.pruning stays set from the order-5 call, as in Dynare); Dynare's oo_.dr
    # then has g_0 ... g_4 (not the stale g_5) and the pruned rule
    dr = res.oo_["dr"]
    assert [f"g_{i}" for i in range(5)] == [k for k in dr if k.startswith("g_")]
    assert sorted(dr["pruning"]) == [f"g_{i}" for i in range(5)]
    assert "eigval" not in dr and "state_var" not in dr   # k_order_pert's dr has neither


def test_ramsey_welfare_orders_3_and_4(tmp_path):
    _, ours, ref = _run(tmp_path, "ho_ramsey")
    _check(ours, ref, ["w3_W2", "w3_W3", "w4_W0", "w4_W4"], rtol=1e-11, atol=1e-14)
    _check(ours, ref, ["w3_unc", "w3_c0", "w3_css", "w4_unc", "w4_c0", "w4_css"], rtol=1e-12, atol=0)


def test_particle_filters_order_3(tmp_path):
    _, ours, ref = _run(tmp_path, "ho_particle", extra=("first_spec_common.inc",), replicate=True)     # Dynare's apf weights
    _check(ours, ref, ["l_sis", "l_sisp", "l_apf", "l_gf", "l_nlkf", "l_sis2p"], rtol=1e-12, atol=0)
    _check(ours, ref, ["xdraw"], rtol=0, atol=0)         # the global stream after the initialization=2 simulation


# ------------------------------------------------------------------------------------------------ without Octave references
def _burnside_model(tmp_path, order):
    src = (REF / "ho_burnside.mod").read_text()
    src = src[:src.index("set_dynare_seed(2026);")] + f"stoch_simul(order={order}, irf=0, periods=0, nomoments, noprint);\n"
    (tmp_path / "b.mod").write_text(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(tmp_path / "b.mod"))


@pytest.mark.parametrize("k", [4, 5, 7])
def test_burnside_analytical_policy_function(tmp_path, k):
    """tests/decision_rules/k_order/burnside_k_order.mod: g_m,n of y (the Taylor coefficients, folded, sigma summed out)
    against the closed form of Burnside (1998)."""
    m = _burnside_model(tmp_path, k)
    assert m.max_deriv_order == k
    dr = korder.k_order(m, order=k)
    beta, theta, rho, xbar = (m.params[m.param_names.index(p)] for p in ("beta", "theta", "rho", "xbar"))
    sigma2 = m.Sigma_e[0, 0]
    i = np.arange(1, 801)
    c = theta ** 2 * sigma2 / (2 * (1 - rho) ** 2) * (i - 2 * rho * (1 - rho ** i) / (1 - rho)
                                                       + rho ** 2 * (1 - rho ** (2 * i)) / (1 - rho ** 2))
    b = theta * rho * (1 - rho ** i) / (1 - rho)
    row = list(np.asarray(dr["order_var"])).index(m.endo_names.index("y"))
    for o in range(k + 1):
        g = dr[f"g_{o}"][row]
        for mm in range(o + 1):
            v = sum(np.sum(beta ** i * np.exp(theta * xbar * i) * b ** o * rho ** mm * c ** p) / factorial(o) / factorial(p)
                    for p in range((k - o) // 2 + 1) if o + 2 * p > 0)
            assert abs(v - g[o - mm]) < 1e-12, (o, mm)


def test_simulate_order_5_is_the_rule_polynomial(tmp_path):
    m = _burnside_model(tmp_path, 5)
    dr = korder.k_order(m, order=5)
    rng = np.random.default_rng(3)
    e = 0.03 * rng.standard_normal((25, 1))
    y = pydyn.simulate(dr, e, order=5)
    ix, iy = m.endo_names.index("x"), m.endo_names.index("y")
    ov = list(np.asarray(dr["order_var"]))
    xs, ys = dr["ys"][ix], dr["ys"][iy]
    xlag = xs
    for t in range(25):
        yv = ys
        for o in range(6):
            g = dr[f"g_{o}"][ov.index(iy)]
            yv += sum(g[o - mm] * (xlag - xs) ** mm * e[t, 0] ** (o - mm) * factorial(o) / factorial(mm) / factorial(o - mm)
                      for mm in range(o + 1))
        assert abs(yv - y[t, iy]) < 1e-12
        xlag = y[t, ix]


def test_k_order_simul_errors_are_dynare_s(tmp_path):
    m = _burnside_model(tmp_path, 4)
    dr = korder.k_order(m, order=4)
    c = dr["_counts"]
    head = [4.0] + [float(c[k]) for k in ("nstatic", "npred", "nboth", "nfwrd")] + [1.0]
    with pytest.raises(korder.MexError, match="g_2 is not allocated in dr"):
        korder.mex_call("k_order_simul", 1, *head, dr["ys"], np.zeros((1, 3)), dr["ys"],
                        {"g_0": dr["g_0"], "g_1": dr["g_1"]}, False)
    with pytest.raises(korder.MexError, match="11th argument \\(pruning\\) should be a logical scalar"):
        korder.mex_call("k_order_simul", 1, *head, dr["ys"], np.zeros((1, 3)), dr["ys"], {}, 0.0)


def test_k_order_welfare_needs_a_ramsey_model(tmp_path):
    m = _burnside_model(tmp_path, 3)
    with pytest.raises(korder.KOrderError, match="Ramsey-typed"):
        korder.k_order_welfare(m, order=3)


def _particle_model(tmp_path, order, extra_opts):
    src = (REF / "ho_particle.mod").read_text()
    head = src[:src.index("estimation(")]
    head = head.replace("stoch_simul(order=3,", f"stoch_simul(order={order},")
    body = (f"estimation(datafile='my_data.mat',order={order},mode_compute=0,mh_replic=0,number_of_particles=50,"
            f"cova_compute=0,nograph{extra_opts});\n")
    for f in ("first_spec_common.inc",):
        shutil.copy(REF / f, tmp_path)
    (tmp_path / "p.mod").write_text(head + body)
    return tmp_path / "p.mod"


def test_particle_order_4_and_dynare_s_shock_bug(tmp_path):
    """iterate_law_of_motion.m passes zeros(exo_nbr, 1) to local_state_space_iteration_k: Dynare 7.2 stops with the MEX
    file's message (replicate_dynare_bugs); pydyn passes the shocks."""
    mod = _particle_model(tmp_path, 4, ",filter_algorithm=sis")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(mod)
        assert np.isfinite(float(np.ravel(r.oo_["likelihood_at_initial_parameters"])[0]))
        with pytest.raises(pydyn.ResultsError, match="epsilon and yhat don't have the same number of columns"):
            pydyn.dynare(mod, replicate_dynare_bugs=True)


def test_particle_order_4_refuses_pruning(tmp_path):
    mod = _particle_model(tmp_path, 4, ",particle_filter_options=('pruning',true)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.ResultsError, match="Higher order nonlinear filters are not compatible with pruning"):
            pydyn.dynare(mod)


def test_apf_pruning_order_3_dynare_bug(tmp_path):
    """auxiliary_particle_filter.m at order 3 with pruning uses an undefined variable ghx (Octave: 'ghx' undefined)."""
    mod = _particle_model(tmp_path, 3, ",filter_algorithm=apf,particle_filter_options=('pruning',true)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(mod)
        assert np.isfinite(float(np.ravel(r.oo_["likelihood_at_initial_parameters"])[0]))
        with pytest.raises(pydyn.ResultsError, match="'ghx' undefined"):
            pydyn.dynare(mod, replicate_dynare_bugs=True)


def test_welfare_solution_is_kept_for_equal_inputs(tmp_path, monkeypatch):
    """evaluate_planner_objective and ``k_order_welfare(oo_.dr, M_, options_)`` behind it solve once; any other input solves again."""
    res, _, _ = _run(tmp_path, "ho_ramsey")
    m = res.model
    lib = korder.load_library()
    n = []
    real = lib.pydyn_korder_welfare

    class Lib:
        def __getattr__(self, k):
            return (lambda *a: n.append(1) or real(*a)) if k == "pydyn_korder_welfare" else getattr(lib, k)
    monkeypatch.setattr(korder, "_last_welfare", [None, None])
    counting = Lib()
    monkeypatch.setattr(korder, "load_library", lambda: counting)
    ys = np.asarray(res.oo_["dr"]["ys"], float).ravel()
    a = korder.k_order_welfare(m, order=3, ys=ys)
    b = korder.k_order_welfare(m, order=3, ys=ys)
    assert len(n) == 1 and a.keys() == b.keys()
    assert all(a[k].tobytes("K") == b[k].tobytes("K") and a[k].flags.f_contiguous == b[k].flags.f_contiguous for k in a)
    b["W_1"][:] = 7.0                                                     # the caller's own copy
    assert np.array_equal(korder.k_order_welfare(m, order=3, ys=ys)["W_1"], a["W_1"]) and len(n) == 1
    p = m.params.copy()
    p[0] *= 1 + 1e-9
    korder.k_order_welfare(m, order=3, ys=ys, params=p)
    korder.k_order_welfare(m, order=2, ys=ys)
    korder.k_order_welfare(m, order=2, ys=ys, Sigma_e=1.01 * m.Sigma_e)
    korder.k_order_welfare(m, order=2, ys=ys, Sigma_e=1.01 * m.Sigma_e, threads=2)
    assert len(n) == 5
