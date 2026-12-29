"""Standard errors of GMM: options_.mom_standard_errors_method ('check', the default, 'off', 'adaptive') and the bug
mom-analytic-se-steady-state-parameters, against numbers computed with 50 digits from the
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
        assert "unreliable" not in said


def test_default_step(tmp_path):
    se, _ = run(tmp_path)
    assert off(se, False) < 1e-5


def test_check_warns_and_keeps_the_numbers(tmp_path):
    a, said = run(tmp_path, True, "off", "1e-11")
    b, warned = run(tmp_path, True, "", "1e-11")
    assert a == b and "unreliable" not in said
    assert "unreliable, by roughly" in warned and "se_tolx=1e-11 is too small" in warned and "se_tolx=1e-5" in warned and "'adaptive'" in warned
    assert any(f"% ({k})" in warned for k in ("ETAc", "RHOA", "RHOB", "ALFA"))
    assert "unreliable" not in run(tmp_path, True, "", "1e-5")[1]


def test_check_only_with_finite_differences(tmp_path, monkeypatch):
    from pydyn import mom
    called = []
    monkeypatch.setattr(mom, "_check_step", lambda *a, **k: called.append(1))
    run(tmp_path, more=", analytic_standard_errors")
    run(tmp_path, method="off")
    run(tmp_path, method="adaptive")
    run(tmp_path, method="check", octave_exact=True)
    assert not called
    run(tmp_path)
    assert called


def test_octave_mode_keeps_dynares(tmp_path):
    a = run(tmp_path, tol="1e-10", octave_exact=True)[0]
    assert a == run(tmp_path, method="adaptive", tol="1e-10", octave_exact=True)[0]


# ---- parameters that the steady state computes from the estimated ones (DERIVED: THETA)
BUG = "analytic-se-steady-state-parameters"
#: Dynare 7.2 under Octave 8.4, analytic_standard_errors
OCTAVE = dict(ALFA=0.007444774999139149, BETTA=0.032444042638507836, ETAc=2.45191008750384, RHOA=1.7746131804839365, RHOB=793.9084378582854,
              RHOZ=239.36295799812376, u=0.2003167297471609, v=10.700269415007442, w=3.1773575945148624)


def test_analytic_standard_errors_with_a_parameter_set_in_the_steady_state(tmp_path):
    a, said = run(tmp_path, True, more=", analytic_standard_errors")
    assert BUG in said and off(a, True) < 1e-5
    a, said = run(tmp_path, True, more=", analytic_standard_errors", octave_exact=True)
    assert BUG in said and off(a, True) < 1e-5
    b, said = run(tmp_path, True, more=", analytic_standard_errors", octave_exact=True, replicate_dynare_bugs=True)
    assert BUG in said and b == OCTAVE
    b, said = run(tmp_path, True, more=", analytic_standard_errors", replicate_dynare_bugs=True)
    assert BUG in said and max(abs(b[k] / v - 1) for k, v in OCTAVE.items()) < 1e-6


def test_no_warning_where_it_does_not_matter(tmp_path):
    assert BUG not in run(tmp_path, True)[1]                                                     # numerical derivatives
    assert BUG not in run(tmp_path, True, more=", analytic_jacobian")[1]                         # no optimiser that takes them (mode_compute=0)
    assert BUG not in run(tmp_path, False, more=", analytic_standard_errors")[1]                 # nothing set
    text = (DATA / "se_small.mod").read_text()
    fixed = text.replace("steady_state_model;", "steady_state_model;\nTHETA = 15*2;")       # set, but not from the estimated parameters
    (tmp_path / "m.mod").write_text(fixed.replace("se_tolx=1e-5", "se_tolx=1e-5, analytic_standard_errors"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.dynare(str(tmp_path / "m.mod"), nograph=True, quiet=True)
    assert not any(BUG in str(x.message) for x in w)


def test_analytic_jacobian_in_the_optimiser(tmp_path):
    """csminwel with the wrong gradient stops at a distance of 4688 (Octave), where the numerical gradient reaches 269."""
    text = (DATA / "se_small.mod").read_text().replace("se_small.mat", "se_derived.mat").replace("mode_compute=0", "mode_compute=4, analytic_jacobian")
    i, j = text.index("estimated_params;"), text.index("matched_moments;")
    text = "@#define DERIVED=1\n" + text[:i] + "estimated_params;\nALFA,0.35; ETAc,1.8; RHOA,0.93; stderr u,0.0072;\nend;\n" + text[j:]
    (tmp_path / "m.mod").write_text(text)
    shutil.copy(DATA / "se_derived.mat", tmp_path)
    Q = {}
    for name, kw in (("dynare", dict(octave_exact=True, replicate_dynare_bugs=True)), ("corrected", {})):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = pydyn.dynare(str(tmp_path / "m.mod"), nograph=True, quiet=True, **kw)
        assert sum(BUG in str(x.message) for x in w) == 1
        Q[name] = float(np.ravel(r.oo_["mom"]["Q"])[0])
        if name == "corrected":
            est = r._mom_est
            x = np.array(est.x0, float)
            fd = np.column_stack([(est.residuals(x + d) - est.residuals(x - d)) / (2e-6 * x[k]) for k, d in enumerate(np.diag(1e-6 * x))])
            np.testing.assert_allclose(est.residuals_jacobian(x), fd, atol=1e-5 * np.abs(fd).max())
    assert Q["dynare"] == 4688.224464544471 and Q["corrected"] < 300


def test_unknown_value(tmp_path):
    with pytest.raises(pydyn.results.ResultsError, match="mom_standard_errors_method"):
        run(tmp_path, method="best")
