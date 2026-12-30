"""Dynare bugs ruled after the second review (commands).  Numbers marked Octave are from Dynare 7.2."""

import warnings

import numpy as np
import pytest

import pydyn
from pydyn.dynare_bugs import DynareBugWarning


def _run(tmp_path, text, replicate=False, **kw):
    (tmp_path / "m.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("always", DynareBugWarning)
        return pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate, **kw)


_OSR = """var y pi i; varexo e u;
parameters rho phi kap beta;
rho=0.7; phi=1.5; kap=0.1; beta=0.99;
model;
pi=beta*pi(+1)+kap*y+u;
y=rho*y(-1)-0.5*(i-pi(+1))+e+0.05*y^2;
i=phi*pi;
end;
shocks; var e; stderr 0.5; var u; stderr 0.2; end;
stoch_simul(order=3,pruning,noprint,irf=5,nograph);
had=isfield(oo_,'irfs'); if had, a=oo_.irfs.y_e; end
stoch_simul(order=1,irf=0,periods=200,noprint);
k=options_.k_order_solver; n=0; if isfield(oo_,'endo_simul'), n=numel(oo_.endo_simul); end
optim_weights; pi 1; y 0.5; end;
osr_params phi;
osr;
"""


def test_osr_parameter_does_not_stop_order_3(tmp_path):
    with pytest.warns(DynareBugWarning, match="optimal_policy_discount_factor"):
        r = _run(tmp_path, _OSR)
    # Octave, the same file without the osr lines: oo_.irfs.y_e
    np.testing.assert_allclose(np.ravel(r.vars["a"]), [0.456018, 0.291710, 0.185890, 0.118725, 0.075756], atol=5e-7)
    assert r.vars["n"] == 600


def test_osr_parameter_stops_order_3_and_what_follows_under_replicate(tmp_path):
    """Octave: no irfs, options_.k_order_solver stays 1 and the order-1 simulation fails too."""
    with pytest.warns(DynareBugWarning):
        r = _run(tmp_path, _OSR, replicate=True)
    assert not r.vars["had"] and r.vars["k"] == 1 and r.vars["n"] == 0
