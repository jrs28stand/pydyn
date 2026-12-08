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
