"""Dynare bug planner-objective-order2-wyu-kron (evaluate_planner_objective.m at order 2): the cross term Wyu of the conditional
welfare is built from kron(gu,gy) and kron(Gu,Gy) (u slow) next to Uy*gyu and Wy*Gyu (ghxu, y slow) and applied to kron(yhat,u).

tests/data/wyu_kron/wyu_kron.mod: three predetermined variables (k, a, b), two correlated shocks, histval for the state and
oo_.exo_simul(1,:) for the first shock.  Dynare 7.2 under Octave 8.4 gives oo_.planner_objective_value.conditional =
-27.244352550997483 and .unconditional = -28.043043897942418.  The corrected value is checked against the second-order pruned
expectation of the discounted utility computed from the decision rules by a moment recursion (nothing of evaluate_planner_objective
is used)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.dynare_bugs import DynareBugWarning

DATA = Path(__file__).resolve().parent / "data" / "wyu_kron"
OCTAVE_COND, OCTAVE_UNC = -27.244352550997483, -28.043043897942418


def run(tmp_path, replicate, text=None, name="wyu_kron"):
    f = tmp_path / f"{name}.mod"
    if text is None:
        shutil.copy(DATA / "wyu_kron.mod", f)
    else:
        f.write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(f), replicate_dynare_bugs=replicate)
    bugs = [x for x in w if issubclass(x.category, DynareBugWarning) and "planner-objective-order2-wyu-kron" in str(x.message)]
    return r, bugs


def discounted_welfare(r, yh0, u0, Sigma, beta, gam, T=4000):
    """Second-order pruned E[sum beta^t U(c_t)] from the state yh0 and first shock u0 (shocks of t >= 1 random)."""
    dr = r.oo_.dr
    ov = np.asarray(dr["order_var"], int).ravel() - 1
    ys = np.asarray(dr["ys"], float).ravel()
    ns = np.asarray(dr["ghx"]).shape[1]
    ic = int(np.where(ov == 0)[0][0])                       # row of c (declared first)
    gx, gu = np.asarray(dr["ghx"], float), np.asarray(dr["ghu"], float)
    gxx, gxu, guu = (np.asarray(dr[k], float) for k in ("ghxx", "ghxu", "ghuu"))
    gss = np.asarray(dr["ghs2"], float).ravel()
    Sigma = np.atleast_2d(Sigma)
    Gy, Gu, Gyy, Gyu, Guu, Gss = gx[:ns], gu[:ns], gxx[:ns], gxu[:ns], guu[:ns], gss[:ns]
    cy, cu, cyy, cyu, cuu, css = gx[ic], gu[ic], gxx[ic], gxu[ic], guu[ic], gss[ic]
    c0 = ys[0]
    U = lambda c: c ** (1 - gam) / (1 - gam)                # noqa: E731
    U1, U2 = c0 ** (-gam), -gam * c0 ** (-gam - 1)
    Uc = U(c0)
    k = np.kron
    # t = 0: state yh0 and shock u0 known
    c1 = cy @ yh0 + cu @ u0
    c2 = 0.5 * cyy @ k(yh0, yh0) + cyu @ k(yh0, u0) + 0.5 * cuu @ k(u0, u0) + 0.5 * css
    W = Uc + U1 * (c1 + c2) + 0.5 * U2 * c1 ** 2
    x1 = Gy @ yh0 + Gu @ u0                                  # first-order state of t = 1 (deterministic)
    x2 = 0.5 * Gyy @ k(yh0, yh0) + Gyu @ k(yh0, u0) + 0.5 * Guu @ k(u0, u0) + 0.5 * Gss   # E of the second-order part
    M = np.outer(x1, x1)                                     # E[x1 x1'] at t = 1
    vS = Sigma.reshape(-1, order="F")
    for t in range(1, T):
        Ec1sq = cy @ M @ cy + cu @ Sigma @ cu
        Ec = cy @ x1 + cy @ x2 + 0.5 * cyy @ M.reshape(-1, order="F") + 0.5 * cuu @ vS + 0.5 * css
        W += beta ** t * (Uc + U1 * Ec + 0.5 * U2 * Ec1sq)
        x2 = Gy @ x2 + 0.5 * Gyy @ M.reshape(-1, order="F") + 0.5 * Guu @ vS + 0.5 * Gss
        x1 = Gy @ x1
        M = Gy @ M @ Gy.T + Gu @ Sigma @ Gu.T
    return W


def initial_state(r):
    dr = r.oo_.dr
    ys = np.asarray(dr["ys"], float).ravel()
    ov = np.asarray(dr["order_var"], int).ravel() - 1
    hist = {"k": 3.2, "a": 0.05, "b": -0.04}
    names = ["c", "k", "a", "b"]
    return np.array([hist[names[i]] - ys[i] for i in ov[:3]])


def test_replicate_matches_dynare(tmp_path):
    r, bugs = run(tmp_path, True)
    v = r.oo_.planner_objective_value
    assert abs(float(v["conditional"]) - OCTAVE_COND) < 1e-12
    assert abs(float(v["unconditional"]) - OCTAVE_UNC) < 1e-12
    assert len(bugs) == 1 and "REPRODUCING" in str(bugs[0].message)


def test_corrected_value_matches_independent_expectation(tmp_path):
    r, bugs = run(tmp_path, False)
    v = r.oo_.planner_objective_value
    ref = discounted_welfare(r, initial_state(r), np.array([0.03, -0.02]), np.asarray(r.M_.Sigma_e, float), 0.96, 2.0)
    assert abs(float(v["conditional"]) - ref) < 1e-9
    assert abs(float(v["conditional"]) - OCTAVE_COND) > 1e-2            # Dynare's value is off by 7e-2
    assert abs(float(v["unconditional"]) - OCTAVE_UNC) < 1e-12           # the unconditional welfare never used Wyu
    assert len(bugs) == 1 and "corrected behaviour" in str(bugs[0].message)
    # the replicated (Dynare) value does not equal the independent expectation
    r2, _ = run(tmp_path, True)
    assert abs(float(r2.oo_.planner_objective_value["conditional"]) - ref) > 1e-2


def test_one_shock_both_paths_agree(tmp_path):
    text = (DATA / "wyu_kron.mod").read_text()
    text = text.replace("varexo e1 e2;", "varexo e1;").replace("b = rho2*b(-1) + e2;", "b = rho2*b(-1);")
    text = text.replace("var e2; stderr 0.03;\n", "").replace("var e1, e2 = 0.0002;\n", "").replace("[0.03 -0.02]", "[0.03]")
    assert "e2" not in text.split("var c k a b;")[1]
    r1, b1 = run(tmp_path, True, text, "one_a")
    r0, b0 = run(tmp_path, False, text, "one_b")
    assert b1 == [] and b0 == []                                          # the layouts coincide: nothing to warn about
    assert float(r1.oo_.planner_objective_value["conditional"]) == float(r0.oo_.planner_objective_value["conditional"])
    ref = discounted_welfare(r0, initial_state(r0), np.array([0.03]), np.asarray(r0.M_.Sigma_e, float), 0.96, 2.0)
    assert abs(float(r0.oo_.planner_objective_value["conditional"]) - ref) < 1e-9
