"""Standard errors of GMM: options_.mom_standard_errors_method ('check', 'adaptive'; off by default) against numbers computed with 50 digits from the
model's equations (own solution at order 2, own pruned moments, derivatives with a step of 1e-14)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).parent / "data" / "mom"
#: 50 digits, rounded. DERIVED: the steady state sets THETA from the target NSS, so that THETA moves with the estimated parameters
EXACT = {False: dict(ALFA=0.00140337439247, BETTA=0.00084310156989, ETAc=0.00619968348976, RHOA=0.0388057130826, RHOB=0.364210531791,
                     RHOZ=2.54138447752, u=0.00379170222453, v=0.0058656281123, w=0.0301968895268),
         True: dict(ALFA=0.0502866604324, BETTA=0.256529898241, ETAc=174.557512505, RHOA=9.5338824734, RHOB=1271.09638973, RHOZ=3382.25055154,
                    u=1.17813632698, v=19.4473028455, w=40.6132207691)}


def run(tmp_path, derived=False, method="", tol="1e-5", more="", **kw):
    text = (DATA / "se_small.mod").read_text().replace("se_tolx=1e-5", f"se_tolx={tol}{more}")
    if method:
        text = text.replace("method_of_moments(", f"options_.mom_standard_errors_method = '{method}';\nmethod_of_moments(")
    (tmp_path / "m.mod").write_text("@#define DERIVED=1\n" * derived + text)
    shutil.copy(DATA / "se_small.mat", tmp_path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(tmp_path / "m.mod"), nograph=True, quiet=True, **kw)
    s = r.oo_["mom"]["gmm_std_at_mode"]
    return {k: float(np.ravel(v)[0]) for g in s.values() for k, v in g.items()}, " ".join(str(x.message) for x in w)


def off(se, derived):
    return max(abs(se[k] / v - 1) for k, v in EXACT[derived].items())


@pytest.mark.parametrize("derived", [False, True])
def test_adaptive_is_exact(tmp_path, derived):
    for more in ("", ", analytic_standard_errors") if derived else ("",):
        se, said = run(tmp_path, derived, "adaptive", "1e-10", more)         # neither option matters
        assert off(se, derived) < 1e-5
        assert "not reliable" not in said


def test_default_step(tmp_path):
    se, _ = run(tmp_path)
    assert off(se, False) < 1e-5


def test_check_warns_and_keeps_the_numbers(tmp_path):
    a, said = run(tmp_path, True, "", "1e-11")
    b, warned = run(tmp_path, True, "check", "1e-11")
    assert a == b and "not reliable" not in said and "not reliable" in warned and "se_tolx=1e-11" in warned
    assert "not reliable" not in run(tmp_path, True, "check", "1e-5")[1]


def test_octave_mode_keeps_dynares(tmp_path):
    a = run(tmp_path, tol="1e-10", octave_exact=True)[0]
    assert a == run(tmp_path, method="adaptive", tol="1e-10", octave_exact=True)[0]


def test_unknown_value(tmp_path):
    with pytest.raises(pydyn.results.ResultsError, match="mom_standard_errors_method"):
        run(tmp_path, method="best")
