"""Dynare bugs ruled after the second review (commands).  Numbers marked Octave are from Dynare 7.2."""

import warnings

import numpy as np
import pytest

import pydyn
from pydyn.dynare_bugs import DynareBugWarning


def _written(tmp_path, text):
    (tmp_path / "m.mod").write_text(text)
    return tmp_path / "m.mod"


def _run(tmp_path, text, replicate=False, **kw):
    _written(tmp_path, text)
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


_VE = """var x y f g;
varexo ex ey;
parameters a b c d w beta;
a=.7; b=.1; c=.2; d=.5; w=.25; beta=.95;
var_model(model_name=toto, eqtags=['X' 'Y']);
var_expectation_model(model_name=ve1, expression=w*x+2*y, auxiliary_model_name=toto, horizon=1, discount=beta);
var_expectation_model(model_name=ve2, expression=x-w*y, auxiliary_model_name=toto, horizon=2:4, discount=beta);
var_expectation_model(model_name=ve3, expression=3*x+w*y-y, auxiliary_model_name=toto, horizon=1, discount=beta);
model;
[name='X'] x=a*x(-1)+b*y(-1)+ex;
[name='Y'] y=c*x(-1)+d*y(-1)+ey;
f=var_expectation(ve1)+var_expectation(ve2);
g=var_expectation(ve3);
end;
var_expectation.initialize('ve1');
var_expectation.update('ve1');
var_expectation.initialize('ve2');
var_expectation.update('ve2');
var_expectation.initialize('ve3');
var_expectation.update('ve3');
w1=M_.params(M_.var_expectation.ve1.param_indices);
w2=M_.params(M_.var_expectation.ve2.param_indices);
w3=M_.params(M_.var_expectation.ve3.param_indices);
"""


@pytest.mark.parametrize("replicate", [False, True])
def test_var_expectation_with_parameters(tmp_path, replicate):
    with pytest.warns(DynareBugWarning, match="index in M_.params"):
        r = _run(tmp_path, _VE, replicate=replicate)
    got = np.array([np.ravel(r.vars[k])[1:] for k in ("w1", "w2", "w3")])
    want = ([[3.705, 1.425], [3.819310, 2.593871], [2.945, 2.66]] if replicate else            # Octave
            [[0.54625, 0.97375], [0.88239, 0.16400], [1.8525, -0.07125]])
    np.testing.assert_allclose(got, want, atol=5e-6)


_GSA = """var x y z w;
varexo e a b;
parameters rho;
rho=0.5;
model(linear);
x=rho*x(-1)+e;
w=0.5*w(-1)+e;
y(+1)=-3*y+a+x;
z(+1)=-4*z+b;
end;
shocks; var e; stderr 1; var a; stderr 1; var b; stderr 1; end;
estimated_params; rho, uniform_pdf, , , 0.1, 1.9; end;
varobs x;
sensitivity(nodisplay,nograph,Nsam=20);
S=load([M_.dname '/gsa/' M_.fname '_prior']);
n=[numel(S.istable) numel(S.iindeterm) numel(S.iunstable)];
k=find(S.lpmat>1); egg=S.egg(:,k(end));
"""


@pytest.mark.parametrize("replicate", [False, True])
def test_gsa_negative_explosive_roots(tmp_path, replicate):
    with pytest.warns(DynareBugWarning, match="by value, not by modulus"):
        r = _run(tmp_path, _GSA, replicate=replicate)
    # Octave: 10 stable, 10 indeterminate (every draw with rho > 1, all explosive), egg(:,j) = -4, -3, 0.5, 1.6187
    assert np.ravel(r.vars["n"]).tolist() == ([10, 10, 10] if replicate else [10, 0, 10])
    np.testing.assert_allclose(np.ravel(r.vars["egg"]).real, [-4, -3, 0.5, 1.6187] if replicate else [0.5, 1.6187, -3, -4], atol=5e-5)


_OLS = """// --+ options: json=compute, stochastic +--
var y w; varexo x u e;
parameters c; c=0.5;
model;
[name='e1'] y = 0.123456789*x + c*u + e;
[name='e2'] w = 0.5*x;
end;
xx=(1:20)'; uu=mod(7*(1:20)',11)+1;
ds=dseries([0.123456789*1e4*xx+2*uu, 1e4*xx, uu], '2000Q1', {'y','x','u'});
dyn_ols(ds, {}, {'e1'});
chat=M_.params(1);
"""


@pytest.mark.parametrize("replicate", [False, True])
def test_constant_of_an_estimated_equation_is_not_rounded(tmp_path, replicate):
    with pytest.warns(DynareBugWarning, match="five significant digits"):
        r = _run(tmp_path, _OLS, replicate=replicate)
    assert float(r.vars["chat"]) == pytest.approx(1.9575666024 if replicate else 2.0, abs=1e-9)      # Octave: 1.9575666024


@pytest.mark.parametrize("replicate", [False, True])
def test_two_constants_that_agree_to_six_digits(tmp_path, replicate):
    """Each constant is the one written at its place, also when the JSON tree gives two of them the same six digits (and a
    lag or a function argument stands between them).  Dynare has 0.12346 for both."""
    text = _OLS.replace("0.123456789*x + c*u + e", "0.1234561*x + 0.1234562*x(-1) + c*u + e").replace(
        "0.123456789*1e4*xx+2*uu, 1e4*xx, uu", "0.1234561*1e4*xx+0.1234562*1e4*[0;xx(1:19)]+2*uu, 1e4*xx, uu")
    with pytest.warns(DynareBugWarning, match="five significant digits"):
        r = _run(tmp_path, text, replicate=replicate)
    if replicate:
        assert abs(float(r.vars["chat"]) - 2.0) > 0.01
    else:
        assert float(r.vars["chat"]) == pytest.approx(2.0, abs=1e-9)


_IDENT = """var x y; varexo e u;
parameters rho kap;
rho=0.7; kap=0.3;
model(linear);
x=rho*x(-1)+e;
y=0.5*y(-1)+kap*x+u;
end;
shocks; var e; stderr 1; var u; stderr 0.5; end;
estimated_params; rho, 0.7, beta_pdf, 0.6, 0.1; end;
varobs x y;
identification(nograph,nodisplay);
r=load([M_.dname '/identification/' M_.fname '_identif.mat']);
i=r.ide_reducedform_point;
ind=i.ind_dREDUCEDFORM; si=i.si_dREDUCEDFORM; nrm=i.norm_dREDUCEDFORM;
"""


@pytest.mark.parametrize("replicate", [False, True])
def test_identification_with_one_parameter_keeps_every_row(tmp_path, replicate):
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(_written(tmp_path, _IDENT)), quiet=True, replicate_dynare_bugs=replicate)
    assert any("one parameter" in str(w.message) for w in got if issubclass(w.category, DynareBugWarning))
    if replicate:                                   # Octave: ind_dREDUCEDFORM = 3, si_dREDUCEDFORM = 1, norm_ = 1
        assert np.ravel(r.vars["ind"]).tolist() == [3]
        np.testing.assert_allclose(np.ravel(r.vars["si"].toarray() if hasattr(r.vars["si"], "toarray") else r.vars["si"]), [1.0])
    else:
        assert np.ravel(r.vars["ind"]).tolist() == [3, 4]
        np.testing.assert_allclose(np.ravel(r.vars["si"]), [1.0, 0.3])
