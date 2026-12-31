"""A message meant for the user is not lost in the places that silence numerical noise (dynare_bugs.quiet_numerics)."""

import importlib
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.dynare_bugs import DynareBugWarning, dynare_bug, quiet_numerics, run_scope
from test_review2_commands import _AR, _write_data

_BUG = "ols-constant-rounded"
_PROBE = "PROBE: a message for the user"
_EST = "estimated_params; rho, 0.6, beta_pdf, 0.5, 0.2; stderr ex, 0.5, inv_gamma_pdf, 0.5, inf; end;\nvarobs yo pio;\n"


def _probes(said):
    return (sum(str(w.message) == _PROBE for w in said),
            sum(issubclass(w.category, DynareBugWarning) and "OLS" in str(w.message).upper() for w in said),
            sum(issubclass(w.category, RuntimeWarning) and "PROBE" in str(w.message) for w in said))


def _say():
    dynare_bug(_BUG, False)
    warnings.warn(_PROBE, UserWarning)
    warnings.warn("PROBE noise", RuntimeWarning)


@pytest.mark.parametrize("command, target", [
    ("stoch_simul(irf=0,nograph);", "pydyn.perturbation:first_order"),
    ("steady;", "pydyn.steady:steady_state"),
    ("check;", "pydyn.perturbation:first_order"),
    ("stoch_simul(irf=0,nograph); forecast(periods=4,nograph);", "pydyn.forecast:forecast"),
    ("calib_smoother(datafile='a.csv');", "pydyn.smoother:smooth"),
    ("calib_smoother(datafile='a.csv'); shock_decomposition(nograph);", "pydyn.smoother:shock_decomposition"),
    ("identification(no_identification_strength,nograph);", "pydyn.identification:Identification.run"),
    (_EST + "estimation(datafile='a.csv',mode_compute=4,mh_replic=0,nograph);", "pydyn.estimation:Estimation.log_prior"),
    (_EST + "estimation(datafile='a.csv',mode_compute=4,mh_replic=40,mh_nblocks=2,nograph,nodiagnostic);",
     "pydyn.results_est:EstimationMixin._run_chains"),
], ids=["stoch_simul", "steady", "check", "forecast", "calib_smoother", "shock_decomposition", "identification",
        "mode", "mcmc"])
def test_a_command_lets_the_message_out_once(tmp_path, monkeypatch, command, target):
    module, _, path = target.partition(":")
    owner = importlib.import_module(module)
    *owners, name = path.split(".")
    for o in owners:
        owner = getattr(owner, o)
    real, calls = getattr(owner, name), []

    def probe(*a, **k):
        calls.append(1)
        _say()
        return real(*a, **k)

    monkeypatch.setattr(owner, name, probe)
    _write_data(tmp_path / "a.csv", 60)
    head = "" if "varobs" in command else "varobs yo pio;\n"
    (tmp_path / "m.mod").write_text(_AR + head + command + "\n")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True)
    assert calls
    assert _probes(said) == (1, 1, 0)


def test_quiet_numerics_outside_a_run_and_nested():
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        with quiet_numerics(), quiet_numerics():
            _say()
            _say()
            np.float64(1.0) / 0.0
    assert [str(w.message) for w in said if w.category is UserWarning] == [_PROBE]
    assert not [w for w in said if issubclass(w.category, RuntimeWarning)]


def test_quiet_numerics_obeys_the_filters_of_the_run():
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=DynareBugWarning)
        with run_scope():
            for _ in range(3):
                with quiet_numerics():
                    _say()
    assert _probes(said) == (1, 0, 0)


def test_a_text_that_changes_at_every_draw_is_capped():
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        with quiet_numerics():
            for i in range(200):
                warnings.warn(f"draw {i}", UserWarning)
    assert len(said) == 20


def test_no_message_about_varobs_in_an_ordinary_estimation(tmp_path):
    """A message for users of the Python class (Estimation(model)) does not come out of a .mod run, which refuses or names each option itself."""
    import warnings

    import numpy as np

    import pydyn
    (tmp_path / "m.mod").write_text("var y; varexo e; parameters r; r=0.5; model(linear); y=r*y(-1)+e; end; shocks; var e; stderr 1; end; "
                                    "varobs y; estimated_params; r, beta_pdf, 0.5, 0.1; end; estimation(datafile='d.csv',nograph,smoother) y;")
    (tmp_path / "d.csv").write_text("y\n" + "\n".join(f"{x:.6f}" for x in np.random.default_rng(0).normal(size=40)) + "\n")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.dynare(tmp_path / "m.mod", quiet=True)
    assert not [x for x in w if "does not act on" in str(x.message)]
