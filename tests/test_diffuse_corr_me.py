# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The corrected numbers of the bugs ``diffuse-corr-me-double-h`` and ``inv-gamma2-shifted``, against a computation that does not use the
code in question (Dynare's own numbers: tests/data/review/estimation)."""
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.dynare_bugs import DynareBugWarning
from pydyn.estimation import Estimation
from pydyn.priors import Prior

MOD = """var tau z yo xo; varexo et ez %(ex)s; parameters rhoz lam; rhoz=0.6; lam=0.5;
model(linear); tau=tau(-1)+et; z=rhoz*z(-1)+ez; yo=tau%(m1)s; xo=lam*tau+z%(m2)s; end;
shocks; var et; stderr 0.3; var ez; stderr 0.2; %(sh)s end;
varobs yo xo;
estimated_params; rhoz, 0.6, normal_pdf, 0.6, 0.1; lam, 0.5, normal_pdf, 0.5, 0.1; end;
"""


def _data():
    rng = np.random.default_rng(5)
    tau = np.cumsum(0.3 * rng.normal(size=60))
    z = np.zeros(60)
    for t in range(1, 60):
        z[t] = 0.6 * z[t - 1] + 0.2 * rng.normal()
    e = rng.multivariate_normal([0, 0], [[0.04, 0.006], [0.006, 0.01]], 60)
    return {"yo": tau + e[:, 0], "xo": 0.5 * tau + z + e[:, 1]}


def _model(tmp_path, name, **kw):
    f = tmp_path / f"{name}.mod"
    f.write_text(MOD % kw)
    return pydyn.Model(pydyn.run_preprocessor(f))


@pytest.mark.parametrize("missing", [False, True])
def test_measurement_errors_enter_once(tmp_path, missing):
    """The measurement errors written as shocks of the model (two correlated varexo in the observation equations) give the same
    likelihood, for every kalman_algo."""
    data = _data()
    if missing:
        data["yo"][[0, 7]] = np.nan
    me = _model(tmp_path, "me", ex="", m1="", m2="", sh="var yo; stderr 0.2; var xo; stderr 0.1; corr yo,xo=0.3;")
    st = _model(tmp_path, "st", ex="u1 u2", m1="+u1", m2="+u2", sh="var u1; stderr 0.2; var u2; stderr 0.1; corr u1,u2=0.3;")
    ref = [Estimation(st, data=data, diffuse_filter=True, kalman_algo=a) for a in (0, 4)]
    x = ref[0].x0
    val = ref[0].log_likelihood(x)
    assert ref[1].log_likelihood(x) == pytest.approx(val, abs=1e-6)      # (riccati_tol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DynareBugWarning)
        for a in (0, 3, 4):
            assert Estimation(me, data=data, diffuse_filter=True, kalman_algo=a).log_likelihood(x) == pytest.approx(val, abs=1e-6)      # (riccati_tol)


def test_shifted_inv_gamma2_has_the_mean_and_standard_deviation_given():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DynareBugWarning)
        p = Prior([6], [0.5], [0.05], [0.2], [np.nan])
        q = Prior([6], [0.5], [0.05], [0.2], [np.nan], replicate_dynare_bugs=True)
    s, nu = p.p6[0], p.p7[0]                       # lb + X, 1/X ~ gamma(nu/2, 2/s)
    draws = 0.2 + 1 / np.random.default_rng(1).gamma(nu / 2, 2 / s, 400000)
    assert draws.mean() == pytest.approx(0.5, abs=5e-4) and draws.std() == pytest.approx(0.05, rel=0.01)
    assert q.p6[0] == pytest.approx(s * 0.5 / 0.3) and q.p7[0] == nu


def test_no_warning_without_a_lower_bound():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DynareBugWarning)
        Prior([6], [0.5], [0.05])
