"""pydyn.dynare() prints Dynare's results tables: the text against Octave 8.4 running Dynare 7.2 (tests/data/printing)."""
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).parent / "data" / "printing"
#: progress lines of Octave's run that are not results tables (optimiser iterations, MCMC progress)
NOISE = re.compile(r"^(-+|f at .*|Predicted improvement.*|lambda .*|Norm of dx.*|Improvement on .*|improvement < .*|normal step|"
                   r"warning: possible .*|back and forth .*|Cliff.*|RW Metropolis.*|Taking posterior.*|"
                   r"Estimation::mcmc: (?!Current acceptance).*|marginal density:.*|Initial value of the log posterior.*|"
                   r"DYNARE_SOLVE .*)$")
NUMBER = re.compile(r"-?\d+\.\d+(?:e[+-]\d+)?")


def lines(text):
    return [x for x in text.splitlines() if x.strip() and not NOISE.match(x)]


def same(a, b):
    """Equal layout, and numbers that agree to the accuracy of an optimiser."""
    if a == b:
        return True
    if NUMBER.sub("#", a) != NUMBER.sub("#", b):
        return False
    return np.allclose([float(x) for x in NUMBER.findall(a)], [float(x) for x in NUMBER.findall(b)], rtol=2e-3, atol=2e-4)


def run(tmp_path, name, capsys, text=None, **kw):
    shutil.copy(DATA / "simdata.mat", tmp_path / "simdata.mat")
    mod = tmp_path / f"{name}.mod"
    mod.write_text(text if text is not None else (DATA / f"{name}.mod").read_text())
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(mod, **kw)
    return res, capsys.readouterr().out


@pytest.mark.parametrize("name", ["a", "b2", "l", "c", "e", "f", "ml", "mlnp", "mom", "diag_a", "diag_c", "mcmc", "ident"])
def test_tables_as_under_octave(name, tmp_path, capsys):
    # the draws of the sampler are Octave's only in Octave mode
    _, out = run(tmp_path, name, capsys, **(dict(octave_exact=True, replicate_dynare_bugs=True) if name == "mcmc" else {}))
    ref = lines((DATA / f"{name}.octave.txt").read_text())
    got = lines(out)
    start = got.index(ref[0])
    got = got[start:]
    wrong = [(x, y) for x, y in zip(ref, got) if not same(x, y)]
    assert not wrong, wrong[:5]
    assert len(got) == len(ref)


def test_perfect_foresight_status_line(tmp_path, capsys):
    _, out = run(tmp_path, "d", capsys)
    assert "STEADY-STATE RESULTS:" in out and "Perfect foresight solution found." in out


def test_quiet_and_noprint_print_nothing_and_leave_oo_alone(tmp_path, capsys):
    text = (DATA / "l.mod").read_text()
    loud, out = run(tmp_path, "l", capsys, text)
    assert "value 3" in out and "POLICY AND TRANSITION FUNCTIONS" in out
    hush, out = run(tmp_path, "l", capsys, text, quiet=True)
    assert out == ""
    for field in ("steady_state", "mean", "var", "gamma_y"):
        a, b = loud.oo_[field], hush.oo_[field]
        if field == "gamma_y":
            a, b = a.items[0], b.items[0]
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(loud.oo_["dr"]["ghx"], hush.oo_["dr"]["ghx"])
    # options_.noprint stays on for the later statements, as in Dynare
    silent = (DATA / "a.mod").read_text()
    silent = silent[:silent.index("resid;")] + "steady(noprint);\ncheck;\nstoch_simul(order=1, irf=0, noprint);\n"
    _, out = run(tmp_path, "a", capsys, silent)
    assert "STEADY-STATE" not in out and "MODEL SUMMARY" not in out and "THEORETICAL" not in out


def test_nomoments_nocorr_nofunctions(tmp_path, capsys):
    head = (DATA / "a.mod").read_text()
    head = head[:head.index("resid;")]
    _, out = run(tmp_path, "a", capsys, head + "stoch_simul(order=1, irf=0, nomoments);\n")
    assert "POLICY AND TRANSITION" in out and "THEORETICAL MOMENTS" not in out
    _, out = run(tmp_path, "a", capsys, head + "stoch_simul(order=1, irf=0, nocorr, nofunctions);\n")
    assert "THEORETICAL MOMENTS" in out and "POLICY AND TRANSITION" not in out and "CORRELATIONS" not in out


def test_dyn_table_as_under_octave(capsys):
    """The tables of dyn_ols, sur, the Gibbs samplers and pac.estimate.nls (dyn_table.m), character by character."""
    from pydyn.semistructural.context import table
    table("OLS Estimation of equation 'eq'", ["Dependent Variable: y", "No. Independent Variables: 2",
                                               "Observations: 10 from 1Y to 10Y\n"], ["R^2: 0.5", "s^2: 1"],
          ["a", "beta_long"], ["Estimates", "t-statistic", "Std. Error"], 4,
          np.array([[1.234567, -0.000012345, 123456.7], [np.nan, np.inf, 3]]))
    table("Bayesian estimation (with Gibbs sampling) of equation 'a very long tag of an equation that is wider than the column row'",
          ["x"], ["y"], ["p"], ["Posterior mean", "Posterior std."], 4, np.array([[1.0, 2.0]]))
    assert capsys.readouterr().out == (DATA / "dyn_table.octave.txt").read_text()
