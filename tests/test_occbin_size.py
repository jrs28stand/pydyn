"""The compiled OccBin filter with many observed series, the bound binding; and the warning when Python takes over."""
import warnings

import numpy as np
import pytest

import pydyn
from pydyn import occbin_kernel
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation

pytestmark = pytest.mark.filterwarnings("ignore::pydyn.DynareBugWarning")


def mod_text(n):
    """A New Keynesian model with a lower bound and ``n`` extra observed series."""
    X = range(1, n + 1)
    head = ("var y p r rn " + " ".join(f"x{i}" for i in X) + "; varexo ey ep er " + " ".join(f"e{i}" for i in X)
            + "; parameters b k s fp fy rr; b=0.99; k=0.1; s=1; fp=1.5; fy=0.125; rr=0.7;\n"
            "model(linear); y=y(+1)-(r-p(+1))/s+0.5*y(-1)-0.5*y+ey; p=b*p(+1)+k*y+0.3*p(-1)+ep; "
            "rn=rr*rn(-1)+(1-rr)*(fp*p+fy*y)+er;\n[name='zlb',relax='ELB'] r=rn;\n[name='zlb',bind='ELB'] r=-0.02;\n")
    extra = "".join(f"x{i}=0.{(3 * i) % 9 + 1}*x{i}(-1)+0.{i % 5 + 1}*y+0.1*r+e{i};\n" for i in X)
    tail = ("end; occbin_constraints; name 'ELB'; bind rn<-0.02; relax rn>-0.02; end;\n"
            "shocks; var ey; stderr 0.02; var ep; stderr 0.005; var er; stderr 0.003; "
            + " ".join(f"var e{i}; stderr 0.01;" for i in X) + " end;\nvarobs y p " + " ".join(f"x{i}" for i in X) + ";\n"
            "estimated_params; k,normal_pdf,0.1,0.02; fp,normal_pdf,1.5,0.1; end;\n")
    return head + extra + tail


def data(json_dir, T):
    """The model's own OccBin simulation of drawn shocks, with ten periods of low demand: the observed series and the number
    of periods at the bound.  (The interest rate is not observed: at the bound it carries no information.)"""
    model = pydyn.Model(json_dir)
    exo = model.exo_names
    sd = np.array([{"ey": 0.02, "ep": 0.005, "er": 0.003}.get(v, 0.01) for v in exo])
    shocks = np.random.default_rng(1).standard_normal((T, len(exo))) * sd
    shocks[20:30, exo.index("ey")] -= 0.1
    path = Occbin(model).simulate(shocks, periods=T).piecewise
    at_bound = int((path[:, model.endo_names.index("r")] < -0.02 + 1e-10).sum())
    return {str(v): path[:, model.endo_names.index(str(v))] for v in model.varobs}, at_bound


def loglik(json_dir, d, theta):
    return OccbinEstimation(pydyn.Model(json_dir), d)._minus_loglik(np.array(theta))


def test_many_series_with_the_bound_binding_compiled_against_python(tmp_path, monkeypatch):
    mod = tmp_path / "m.mod"
    mod.write_text(mod_text(9))                                     # 11 observed series
    json_dir = pydyn.run_preprocessor(mod)
    d, at_bound = data(json_dir, 60)
    assert len(d) == 11 and at_bound >= 5
    calls = []
    run = occbin_kernel.Pkf.run
    monkeypatch.setattr(occbin_kernel.Pkf, "run", lambda self, t: calls.append(t) or run(self, t))
    thetas = ([0.1, 1.5], [0.11, 1.6])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*compiled OccBin filter.*")
        monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", "1")
        fast = [loglik(json_dir, d, th) for th in thetas]
    if not calls:
        pytest.skip("no compiled OccBin filter in this installation")
    del calls[:]
    monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", "0")
    slow = [loglik(json_dir, d, th) for th in thetas]
    assert not calls
    assert np.all(np.isfinite(slow)) and fast[0] != fast[1]
    np.testing.assert_allclose(fast, slow, rtol=1e-10)


def test_too_many_series_warns_that_python_takes_over(tmp_path, monkeypatch):
    mod = tmp_path / "m.mod"
    mod.write_text(mod_text(31))                                    # 33 observed series: beyond the compiled filter's 32
    json_dir = pydyn.run_preprocessor(mod)
    d, _ = data(json_dir, 40)
    monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", "1")
    if occbin_kernel._library() is None:
        pytest.skip("no compiled OccBin filter in this installation")
    with pytest.warns(UserWarning, match="compiled OccBin filter does not take a model of this size"):
        assert np.isfinite(loglik(json_dir, d, [0.1, 1.5]))
