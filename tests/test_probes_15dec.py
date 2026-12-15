"""Stroud-Cubature-5 with one shock: setup_integration_nodes.m's warning (printed at every call), nodes and weights of Gauss-Hermite
with 3 nodes, not renormalised (Dynare 7.2 under Octave 8.4, Omega = 0.0123: nodes -0.021304224933097186, -2.5458102861416558e-18,
0.021304224933097197; weights 0.16666666666666677, 0.66666666666666685, 0.16666666666666685)."""
import warnings

import numpy as np

from pydyn.extended_path_stoch import StroudOneShockWarning, integration_nodes

TEXT = "Stroud-Cubature-5 is not defined for a single shock, falling back to Gaussian quadrature with 3 nodes."


def test_stroud5_one_shock_warning_and_values():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("default")
        for _ in range(2):
            nodes, wts = integration_nodes("Stroud-Cubature-5", 5, np.array([[0.0123]]))
    msgs = [str(x.message) for x in w if issubclass(x.category, StroudOneShockWarning)]
    assert msgs == [TEXT, TEXT]
    assert nodes.ravel().tolist() == [-0.021304224933097186, -2.5458102861416558e-18, 0.021304224933097197]
    assert wts.tolist() == [0.16666666666666677, 0.66666666666666685, 0.16666666666666685]
    assert wts.sum() != 1.0                                              # not renormalised, as Dynare


def test_stroud5_two_shocks_no_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        integration_nodes("Stroud-Cubature-5", 5, np.eye(2))
    assert not [x for x in w if issubclass(x.category, StroudOneShockWarning)]


# ---- planner-objective-det-shocks-empty-exo-simul
import pytest
import pydyn
from pydyn.dynare_bugs import DynareBugWarning

BUG = "planner-objective-det-shocks-empty-exo-simul"
MOD = """var c k a; varexo e;
parameters alpha beta delta rho gam phi;
alpha = 0.36; beta = 0.96; delta = 0.1; rho = 0.8; gam = 2; phi = 0.05;
model;
c + k = exp(a)*k(-1)^alpha + (1-delta)*k(-1) - phi*k(-1)^2;
c^(-gam) = beta*c(+1)^(-gam)*(alpha*exp(a(+1))*k^(alpha-1) + 1 - delta - 2*phi*k);
a = rho*a(-1) + e;
end;
initval; k = 3; c = 1; a = 0; end; steady;
shocks; var e; stderr 0.02; end;
%s
planner_objective c^(1-gam)/(1-gam);
osr_params phi;
osr(opt_algo=4, planner_discount=beta, order=2, nograph, noprint) c;
%s
evaluate_planner_objective;
"""
DET = "shocks; var e; periods 1; values 0.03; end;"


def _run(tmp_path, det, sim, replicate):
    (tmp_path / "d.mod").write_text(MOD % (DET if det else "", "oo_.exo_simul = [0.03; 0.03];" if sim else ""))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(tmp_path / "d.mod"), replicate_dynare_bugs=replicate)
    return r, [x for x in w if issubclass(x.category, DynareBugWarning) and BUG in str(x.message)]


def test_det_shocks_empty_exo_simul_corrected_default(tmp_path):
    r, bugs = _run(tmp_path, True, False, False)
    ref, _ = _run(tmp_path, False, True, False)              # the same first shock given through oo_.exo_simul
    assert len(bugs) == 1 and "corrected" in str(bugs[0].message)
    assert float(r.oo_.planner_objective_value["conditional"]) == float(ref.oo_.planner_objective_value["conditional"])


def test_det_shocks_empty_exo_simul_replicate_stops(tmp_path):
    with pytest.raises(Exception, match=r"oo_\(1,_\): out of bound 0"):
        _run(tmp_path, True, False, True)


def test_no_warning_without_the_case(tmp_path):
    _, b1 = _run(tmp_path, False, True, False)
    _, b2 = _run(tmp_path, False, False, True)
    assert b1 == [] and b2 == []
