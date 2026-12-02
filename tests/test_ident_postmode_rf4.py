# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf4: ``identification(parameter_set=posterior_mode)`` takes the estimated parameters from ``oo_.posterior_mode``
(``get_posterior_parameters.m``).  After an estimation Dynare's calibration is the posterior mode, so the two parameter sets
must give the same analysis; the prior mean gives another one."""
import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

MOD = """
var y z;
varexo e u;
parameters rho sig;
rho = 0.5; sig = 0.5;
model;
y = rho*y(-1) + sig*e + u;
z = 0.5*z(-1) + e;
end;
shocks; var e = 1; var u = 0.04; end;
varobs y;
estimated_params;
rho, beta_pdf, 0.5, 0.15;
sig, inv_gamma_pdf, 0.5, 2;
end;
estimation(datafile=dat, mode_compute=4, mh_replic=0, nograph, nodisplay, silent_optimizer);
identification(parameter_set=%s, no_identification_strength, no_identification_reducedform, no_identification_minimal, no_identification_spectrum, nodisplay, nograph);
"""


def _run(tmp_path, ps, name):
    d = tmp_path / name
    d.mkdir()
    rng = np.random.default_rng(3)
    e, u = rng.standard_normal(300), 0.2 * rng.standard_normal(300)
    y = np.zeros(300)
    for t in range(1, 300):
        y[t] = 0.7 * y[t - 1] + 0.6 * e[t] + u[t]
    (d / "dat.m").write_text("y = [" + ";".join(f"{v:.12g}" for v in y) + "];\n")
    (d / f"{name}.mod").write_text(MOD % ps)
    pydyn.dynare(d / f"{name}.mod")
    f = d / name / "identification" / f"{name}_identif.mat"
    return loadmat(f, squeeze_me=True, struct_as_record=False)


def test_posterior_mode_is_the_calibration_after_estimation(tmp_path):
    a = _run(tmp_path, "posterior_mode", "pm")
    b = _run(tmp_path, "calibration", "cal")
    c = _run(tmp_path, "prior_mean", "pr")
    ma, mb, mc_ = (x["ide_moments_point"].MOMENTS for x in (a, b, c))
    np.testing.assert_allclose(ma, mb, rtol=1e-9)
    assert np.max(np.abs(ma - mc_)) > 1e-3
    assert a["store_options_ident"].parameter_set == "posterior_mode"
