# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Residual proof for the "chaotic homotopy path" files (deterministic_simulations/homotopy_linearization_condpaths and its
relatives, tools/accept_known.json): what the stored paths are, and how little it takes to move them.

* the final path of a run with homotopy_linearization_fallback is the linear extrapolation endobase + (sim1 - endobase)/share:
  not a solution of the model, and oo_.deterministic_simulation.error is its residual (in Dynare and in pydyn alike);
* sim1, the last completed homotopy simulation, solves the model to rounding (residual of the order of eps * |y|);
* its terminal steady state, solved to steady_tolf, is far from the closed-form one (the Euler equation is multiplied by 1/C,
  about 1e-5, so a residual of 1e-6 says nothing), and one ulp in beta moves the whole path by much more than the 1e-5 by which
  pydyn and Dynare differ (Dynare's own numbers are in tools/homotopy_residuals.py's output).
"""
import numpy as np
import pytest

import pydyn

MOD = """
var Consumption, Capital, LoggedProductivity;
varexo LoggedProductivityInnovation;
parameters beta, alpha, delta, rho;
beta = %s;
alpha = 1/3;
delta = alpha/10;
rho = .9;
model;
  1/Consumption = beta/Consumption(1)*(alpha*exp(LoggedProductivity(1))*Capital^(alpha-1)+1-delta);
  Capital = exp(LoggedProductivity)*Capital(-1)^alpha+(1-delta)*Capital(-1)-Consumption;
  LoggedProductivity = rho*LoggedProductivity(-1)+LoggedProductivityInnovation;
end;
initval;
  LoggedProductivityInnovation = 0;
end;
steady;
endval;
  LoggedProductivityInnovation = 1;
  Consumption = 0.1;
  Capital = 1;
end;
perfect_foresight_controlled_paths;
  exogenize LoggedProductivity;
  periods 8:9;
  values 5;
  endogenize LoggedProductivityInnovation;
end;
perfect_foresight_setup(periods=200, endval_steady);
perfect_foresight_solver(homotopy_max_completion_share = 0.7, homotopy_linearization_fallback, steady_solve_algo = 13);
"""


def run(tmp_path, beta, name):
    (tmp_path / f"{name}.mod").write_text(MOD % beta)
    r = pydyn.dynare(tmp_path / f"{name}.mod")
    return r, r.oo_["deterministic_simulation"]


def residuals(m, endo, exo, ss):
    T = endo.shape[1] - 2
    out = np.empty((3, T))
    for t in range(1, T + 1):
        out[:, t - 1] = m.dynamic_resid(np.concatenate([endo[:, t - 1], endo[:, t], endo[:, t + 1]]), exo[t], m.params, ss)
    return out


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("hom")
    r, ds = run(d, "0.985", "h1")
    return r, ds


def test_final_path_is_the_extrapolation_and_error_is_its_residual(base):
    r, ds = base
    m = r.model
    assert bool(ds["status"]) and bool(ds["homotopy_linearization"]) and float(ds["homotopy_completion_share"]) == 0.7
    endo, exo, ss = np.asarray(r.oo_["endo_simul"]), np.asarray(r.oo_["exo_simul"]).reshape(-1, 1), np.asarray(r.oo_["steady_state"]).ravel()
    res = np.max(np.abs(residuals(m, endo, exo, ss)))
    assert res == pytest.approx(float(ds["error"]), rel=1e-12)           # compute_maxerror.m
    assert res > 1e5                                                       # not a solution of the model (Dynare: 2.19e6)


def test_sim1_solves_the_model_to_rounding_and_its_steady_state_is_not_the_exact_one(base):
    r, ds = base
    m = r.model
    s = ds["sim1"]
    endo, exo = np.asarray(s["endo_simul"]), np.asarray(s["exo_simul"]).reshape(-1, 1)
    ss, xss = np.asarray(s["steady_state"]).ravel(), np.asarray(s["exo_steady_state"]).ravel()
    scale = np.max(np.abs(endo))
    assert np.max(np.abs(residuals(m, endo, exo, ss))) < 1e-14 * scale           # Dynare: 2.3e-10 at scale 8.5e5
    # the terminal steady state: static residual at the solver's tolerance, but far from the closed-form steady state
    P = dict(zip(m.param_names, m.params))
    LP = xss[0] / (1 - P["rho"])
    K = (P["alpha"] * np.exp(LP) / (1 / P["beta"] - 1 + P["delta"])) ** (1 / (1 - P["alpha"]))
    C = np.exp(LP) * K ** P["alpha"] - P["delta"] * K
    assert np.max(np.abs(m.static_resid(ss, xss, m.params))) < 1e-5
    assert np.max(np.abs(ss / np.array([C, K, LP]) - 1)) > 0.3                 # Dynare: 0.53 (pydyn 0.53)


def test_one_ulp_in_beta_moves_the_homotopy_result_far_more_than_pydyn_differs_from_dynare(base, tmp_path):
    """beta one ulp up: the same path to 6e-12; one ulp down: sim1 moves by 41% (the terminal steady state by 53%: the solver of
    steady_tolf lands elsewhere on the flat set of points that satisfy it); beta*(1-1e-15): 9.5%; beta*(1+1e-12): 19%.
    pydyn differs from Dynare's stored sim1 by 1.8e-5 (tools/homotopy_residuals.py)."""
    r, ds = base
    a = np.asarray(ds["sim1"]["endo_simul"])
    moves = []
    for k, beta in enumerate((np.nextafter(0.985, 1.0), np.nextafter(0.985, 0.0), 0.985 * (1 - 1e-15))):
        _, ds2 = run(tmp_path, repr(float(beta)), f"h{k + 2}")
        b = np.asarray(ds2["sim1"]["endo_simul"])
        moves.append(np.max(np.abs(a - b)) / np.max(np.abs(a)))
    assert moves[0] < 1e-9 and moves[1] > 0.1 and moves[2] > 0.01
