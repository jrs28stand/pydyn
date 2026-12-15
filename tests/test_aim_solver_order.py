"""``aim_solver`` (``dr=aim``) beyond order 1: Dynare 7.2's own errors (stochastic_solvers.m line 60, k_order_pert.m line 33).

Checked against Dynare 7.2 under Octave 8.4 (15 Dec 2026): ``order=2``/``order=3``/``dr=aim`` -> 'Option "aim_solver" is incompatible
with order >= 2'; ``order=1, k_order_solver`` and a linear model at ``order=2`` with ``k_order_solver`` -> 'Option aim_solver is
not compatible with k_order_solver'; a linear model at ``order=2`` without it runs (local_order is 1).
"""
import warnings

import numpy as np

import pytest

import pydyn
from pydyn.perturbation import SolverOptionError

RBC = """var y c k a;
varexo e;
parameters alpha beta delta rho sigma;
alpha=0.33; beta=0.99; delta=0.025; rho=0.95; sigma=0.01;
model;
1/c = beta/c(+1)*(alpha*exp(a(+1))*k^(alpha-1)+1-delta);
y = exp(a)*k(-1)^alpha;
k = y - c + (1-delta)*k(-1);
a = rho*a(-1) + e;
end;
initval; a=0; k=((1/beta-1+delta)/alpha)^(1/(alpha-1)); y=k^alpha; c=y-delta*k; end;
shocks; var e; stderr sigma; end;
steady;
stoch_simul(%s, irf=0, nomoments, noprint);
"""
LIN = """var y a;
varexo e;
parameters rho;
rho=0.9;
model(linear);
y = 0.5*y(+1) + a;
a = rho*a(-1) + e;
end;
shocks; var e; stderr 0.01; end;
stoch_simul(%s, irf=0, nomoments, noprint);
"""
ORDER = 'Option "aim_solver" is incompatible with order >= 2'
KORDER = "Option aim_solver is not compatible with k_order_solver"


def _run(tmp_path, text, opts):
    p = tmp_path / "m.mod"
    p.write_text(text % opts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(p)


@pytest.mark.parametrize("opts,msg", [("order=2, aim_solver", ORDER), ("order=3, aim_solver", ORDER), ("order=2, dr=aim", ORDER),
                                      ("order=2, aim_solver, k_order_solver", ORDER),
                                      ("order=1, aim_solver, k_order_solver", KORDER)])
def test_dynare_errors(tmp_path, opts, msg):
    with pytest.raises(pydyn.results.ResultsError, match=msg.replace('"', '.')):
        _run(tmp_path, RBC, opts)


def test_order_one_and_zero_hessian_run(tmp_path):
    _run(tmp_path, RBC, "order=1, aim_solver")
    r = _run(tmp_path, LIN, "order=2, aim_solver")                      # local_order = 1: Dynare solves at order 1
    assert "ghxx" not in r.oo_["dr"]
    with pytest.raises(pydyn.results.ResultsError, match=KORDER):
        _run(tmp_path, LIN, "order=2, aim_solver, k_order_solver")


def test_solvers_called_outside_stoch_simul_refuse(tmp_path):
    """The order-2/k-order solvers that estimation, osr, forecast and extended_path call: a hard error (Dynare's error()),
    not a KOrderError that an estimation would turn into a penalty."""
    from pydyn.korder import k_order
    from pydyn.second_order import order2_rules
    p = tmp_path / "m.mod"
    p.write_text(RBC % "order=2, aim_solver")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(p))            # the statement's options, without running it
    for call in (lambda: k_order(m, order=2), lambda: order2_rules(m, solver="dynare"), lambda: order2_rules(m, solver="korder")):
        with pytest.raises(SolverOptionError, match=ORDER.replace('"', '.')):
            call()


AR2 = """var y z;
varexo e;
parameters a1 a2;
a1 = 1.0; a2 = -0.5;
model;
y = a1*y(-1) + a2*y(-2) + e;
z = 0.5*z(+1) + y;
end;
shocks; var e; stderr 0.1; end;
stoch_simul(%s, irf=0, nomoments, noprint);
"""


def test_order_one_eigval_as_dynare_writes_it(tmp_path):
    """AIM_first_order_solver.m's oo_.dr.eigval: real when the eigenvalues are (Octave narrows them; no complex-to-real cast
    warning), complex when they are (Dynare 7.2 under Octave 8.4: 0.49999999999999989 +- 0.49999999999999994i for AR2;
    pydyn's ghx is QZ's (row 50), so the imaginary part differs in the last bit)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        r = _run(tmp_path, RBC, "order=1, aim_solver")
    e = np.asarray(r.oo_["dr"]["eigval"])
    assert e.dtype == float and e.size == 2
    e = np.ravel(_run(tmp_path, AR2, "order=1, aim_solver").oo_["dr"]["eigval"])
    assert e.dtype == complex
    assert np.allclose(e, [0.49999999999999989 + 0.49999999999999994j, 0.49999999999999989 - 0.49999999999999994j], rtol=0, atol=1e-15)
