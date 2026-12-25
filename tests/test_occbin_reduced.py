"""The compiled OccBin rules of a model with many variables that are not states (solved through one QR factorisation per regime)
against the Python solver."""
import numpy as np
import pytest

import pydyn
from pydyn import occbin_kernel
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation

pytestmark = pytest.mark.filterwarnings("ignore::pydyn.DynareBugWarning")


def mod_text(ns=4, nw=30):
    Z, W = range(1, ns + 1), range(1, nw + 1)
    s = ("var y p r rn d " + " ".join(f"z{i}" for i in Z) + " " + " ".join(f"w{i}" for i in W)
         + "; varexo ey ep er ed e1; parameters b k s fp fy rr; b=0.99; k=0.1; s=1; fp=1.5; fy=0.125; rr=0.8;\n"
         "model(linear); y=y(+1)-(r-p(+1))/s+0.5*y(-1)-0.5*y+d+ey; d=0.9*d(-1)+ed; p=b*p(+1)+k*y+0.3*p(-1)+ep;\n"
         "rn=rr*rn(-1)+(1-rr)*(fp*p+fy*y)+er;\n[name='zlb',relax='ELB'] r=rn;\n[name='zlb',bind='ELB'] r=-0.01;\n")
    s += "".join(f"z{i}=0.{i % 8 + 1}*z{i}(-1)+0.01*y+e1;\n" for i in Z)
    s += "".join(f"w{i}=0.3*w{i % nw + 1}+0.2*w{i}(+1)+0.1*z{(i - 1) % ns + 1}+0.1*y+0.05*r;\n" for i in W)
    return s + ("end; occbin_constraints; name 'ELB'; bind rn<-0.01; relax rn>-0.01; end;\nshocks; var ey; stderr 0.005; "
                "var ep; stderr 0.003; var er; stderr 0.001; var ed; stderr 0.004; var e1; stderr 0.01; end;\nvarobs y p z1;\n"
                "estimated_params; k,normal_pdf,0.1,0.02; fp,normal_pdf,1.5,0.1; end;\n")


def test_likelihood_compiled_against_python(tmp_path, monkeypatch):
    mod = tmp_path / "m.mod"
    mod.write_text(mod_text())
    json_dir = pydyn.run_preprocessor(mod)
    model = pydyn.Model(json_dir)
    exo = model.exo_names
    sd = np.array([{"ey": .005, "ep": .003, "er": .001, "ed": .004, "e1": .01}[v] for v in exo])
    shocks = np.random.default_rng(3).standard_normal((80, len(exo))) * sd
    shocks[20:40, exo.index("ed")] -= 0.006
    path = Occbin(model).simulate(shocks, periods=80).piecewise
    d = {str(v): path[:, model.endo_names.index(str(v))] for v in model.varobs}
    assert (path[:, model.endo_names.index("r")] < -0.01 + 1e-10).sum() >= 10
    calls = []
    run = occbin_kernel.Pkf.run
    monkeypatch.setattr(occbin_kernel.Pkf, "run", lambda self, t: calls.append(t) or run(self, t))
    thetas = ([0.1, 1.5], [0.11, 1.6])

    def loglik(kernel):
        monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", kernel)
        return [OccbinEstimation(pydyn.Model(json_dir), d)._minus_loglik(np.array(th)) for th in thetas]

    fast = loglik("1")
    if not calls:
        pytest.skip("no compiled OccBin filter in this installation")
    np.testing.assert_allclose(fast, loglik("0"), rtol=1e-10)
