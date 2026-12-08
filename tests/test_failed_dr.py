"""oo_.dr after a failed stoch_simul(noprint): resol returns the partial decision rule stochastic_solvers.m had filled when it
flagged the Blanchard-Kahn failure (inv_order_var, order_var, ys, ghx = [], ghu = [], state_var, eigval, sdim, edim; Dynare 7.2
reference in the acceptance sweep: stochastic_simulations/example1_noprint)."""
import warnings

import numpy as np

import pydyn

MOD = """var y x; varexo e;
parameters a;
a = 0.5;
model;
y = a*y(+1) + x;
x = 0.5*x(-1) + e;
end;
initval; y = 0; x = 0; e = 0; end;
shocks; var e; stderr 1; end;
steady;
stoch_simul(order=1, irf=0, noprint);
"""


def test_failed_first_order_solution_leaves_partial_dr(tmp_path):
    f = tmp_path / "bkfail.mod"
    f.write_text(MOD.replace("a = 0.5;", "a = 2;"))     # y = 2 y(+1) + x: no explosive root for the forward-looking y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(str(f))
    dr = r.oo_.dr
    assert set(dr) >= {"inv_order_var", "order_var", "ys", "ghx", "ghu", "state_var"}
    assert np.asarray(dr["ghx"]).size == 0 and np.asarray(dr["ghu"]).size == 0
    assert "eigval" in dr
    assert int(np.asarray(dr["sdim"]).item()) + int(np.asarray(dr["edim"]).item()) == np.asarray(dr["eigval"]).size


OCCBIN = """var q r rlag rnot u;
varexo epsu epsr;
parameters betap phip rhop rhor rhou rlb shock_scale_zlb sigmap;
betap = 0.99; phip = 0.2; rhop = 0.5; rhor = 0.8; rhou = 0; rlb = -(1/betap-1); shock_scale_zlb = 1; sigmap = 5;
model;
    [name = 'Asset price']
    q = betap*(1-rhop)*q(1)+rhop*q(-1)-sigmap*r+u;
    [name = 'Shock process u']
    u = rhou*u(-1)+epsu;
    [name = 'Notional rate']
    rnot = (1-rhor)*phip*q+rhor*rlag(-1);
    [name = 'Observed interest rate',relax='zlb']
    r = rnot + epsr;
    [name = 'Observed interest rate',bind='zlb']
    r = rlb + shock_scale_zlb*epsr;
    [name = 'Lag term TR',bind='zlb']
    rlag = rnot;
    [name = 'Lag term TR',relax='zlb']
    rlag = r;
end;
steady;
shocks; var epsr; stderr 0.001; var epsu; stderr 0.15; end;
occbin_constraints;
    name 'zlb'; bind rnot<=rlb;
end;
"""


def test_occbin_constraints_sets_state_space_in_dr(tmp_path):
    """The occbin_constraints statement runs oo_.dr = set_state_space(oo_.dr, M_): oo_.dr has order_var and inv_order_var before any
    solution (Dynare 7.2: estimation/slice/bf, whose estimation is skipped under Octave and which only runs check)."""
    f = tmp_path / "occ.mod"
    f.write_text(OCCBIN + "check;\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(str(f))
    dr = r.oo_.dr
    assert np.asarray(dr["order_var"]).ravel().tolist() == [2, 4, 3, 5, 1]
    assert np.asarray(dr["inv_order_var"]).ravel().tolist() == [5, 1, 3, 2, 4]
    assert "eigval" in dr
