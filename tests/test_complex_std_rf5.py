# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf5: complex standard deviations.  display_estimation_results_table.m stores ``stdh = sqrt(diag(invhess))`` in
oo_.posterior_std_at_mode / oo_.mle_std_at_mode: where the inverse Hessian at the mode is not positive definite a negative variance
gives a purely imaginary value (Dynare 7.2 under Octave 8.4 on the observation_trends_and_prefiltering/ML/Trend_* files: g_y =
7.19e-11i and g_p = 7.15e-11i for Trend_prefilter, with oo_.MarginalDensity.LaplaceApproximation = NaN) and a complex inverse (an
indefinite Hessian with a negative diagonal) gives complex values.  pydyn stores them as complex scalars; tools/accept_compare.py
compares real and imaginary parts."""
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference" / "oo"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("cs")
    for f in REF.glob("est_mode4*"):
        shutil.copy(f, d / f.name)
    shutil.copy(REF / "fsdat_simul.m", d / "fsdat_simul.m")
    return pydyn.dynare(d / "est_mode4.mod")


def _std(r, est, inv, complex_inverse):
    n = len(est.names)
    mode = SimpleNamespace(x=np.ones(n), std=np.ones(n), log_posterior=0.0, laplace=np.nan,
                           inv_hessian=None if complex_inverse else inv, inv_hessian_complex=inv if complex_inverse else None)
    r._set_mode(est, mode, np.ones(n))
    return r.oo_["posterior_std_at_mode"], r.oo_["posterior"]["optimization"]["Variance"], r.oo_.get("MarginalDensity")


def test_negative_variance_gives_an_imaginary_std(run):
    est = run._est_ctx["est"]
    n = len(est.names)
    inv = np.eye(n) * 4.0
    inv[1, 1] = -1.9057e-22
    std, var, md = _std(run, est, inv, False)
    vals = [std["parameters"].get(k) for k in std["parameters"]] if "parameters" in std else []
    flat = {}
    for g in ("parameters", "shocks_std", "measurement_errors_std"):
        if g in std:
            flat.update({f"{g}.{k}": v for k, v in std[g].items()})
    name = est.names[1]
    key = next(k for k in flat if k.endswith(name.replace("stderr ", "")))
    assert np.iscomplexobj(flat[key]) and flat[key].real == 0.0
    np.testing.assert_allclose(flat[key].imag, np.sqrt(1.9057e-22), rtol=1e-12)      # sqrt(-x) = i sqrt(x), as MATLAB
    others = [v for k, v in flat.items() if k != key]
    assert all(not np.iscomplexobj(v) and float(v) == 2.0 for v in others)
    assert np.isnan(float(md["LaplaceApproximation"]))


def test_complex_inverse_gives_complex_values(run):
    est = run._est_ctx["est"]
    n = len(est.names)
    inv = np.eye(n, dtype=complex) * 4.0
    inv[0, 0] = -4.0 + 0j
    std, var, _ = _std(run, est, inv, True)
    assert np.iscomplexobj(var) and var.shape == (n, n)


def test_comparer_handles_complex_parts():
    from accept_compare import compare
    ref = np.array([0.5 + 7.19e-11j, 1.0])
    ok, mx, _ = compare(np.array([0.5 + 7.19e-11j, 1.0]), ref, rtol=1e-8)
    assert ok
    ok, _, _ = compare(np.array([0.5 + 3e-3j, 1.0]), ref, rtol=1e-8)          # imaginary part off
    assert not ok
    ok, _, _ = compare(np.array([0.5 + 0j, 1.0 + 1e-3]), ref, rtol=1e-8)       # real part off
    assert not ok
