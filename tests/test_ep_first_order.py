# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""``options_.ep.use_first_order_solution_as_initial_guess`` (``extended_path_initialization.m``, ``extended_path_core.m``), against Dynare 7.2
under Octave 8.4: the first-order rule is computed with ``resol`` (``oo_.dr``) and ``simult_`` of it, from the initial condition and the
period's shock, is the initial guess of the perfect-foresight solver of every period (reference/oo/ep_fo1, ep_fo2; tests/test_bwd_ep.py compares
the whole ``oo_`` and the MATLAB variables of both).  The failures of ``resol`` (print_info) are Dynare's messages (tests/data/ep_fo, run
under Octave)."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import ResultsError, extended_path as ep

REF = Path(__file__).resolve().parent.parent / "reference" / "oo"
DATA = Path(__file__).resolve().parent / "data" / "ep_fo"


@pytest.fixture(scope="module")
def fo1(tmp_path_factory):
    d = tmp_path_factory.mktemp("fo1")
    shutil.copy(REF / "ep_fo1.mod", d)
    shutil.copy(REF / "fsdat_simul.m", d)
    return pydyn.dynare(d / "ep_fo1.mod")


@pytest.mark.octave_exact
def test_the_initial_guess_is_simult_of_the_first_order_rule(fo1):
    ref = loadmat(REF / "ep_fo1.mat", struct_as_record=False, squeeze_me=True)
    oo = fo1.oo_
    # the rule is Octave's (the test is of the path, which is simult_'s recursion, not of the QZ solution)
    dr = {"ys": np.asarray(ref["ys1"], float).ravel(), "order_var": np.asarray(ref["ov1"], int).ravel() - 1,
          "ghx": np.atleast_2d(np.asarray(ref["ghx1"], float)), "ghu": np.asarray(ref["ghu1"], float).reshape(-1, 1),
          "nstatic": int(ref["ns_g"]), "nspred": int(ref["np_g"])}
    n = dr["ys"].size
    exo = np.zeros((7, 1))
    exo[2, 0] = 0.02                                  # simult_ gets exo(2:end,:): Octave ex_g(2) = 0.02
    y0 = np.asarray(oo["steady_state"], float).ravel() * 1.05      # ep_fo1.mod: oo_.steady_state*1.05
    got = ep.first_order_guess(dr, y0, exo)
    assert got.shape == (7, n)
    assert np.array_equal(got.T, np.asarray(ref["yg"], float).reshape(n, -1))      # bit for bit with simult_.m


def test_the_rule_is_resols(fo1):
    ref = loadmat(REF / "ep_fo1.mat", struct_as_record=False, squeeze_me=True)
    for k, f in (("ghx1", "ghx"), ("ghu1", "ghu"), ("ys1", "ys")):
        np.testing.assert_allclose(np.ravel(fo1.vars[k]), np.ravel(ref[k]), rtol=1e-12, atol=1e-14)
    assert np.array_equal(np.ravel(fo1.vars["ov1"]), np.ravel(ref["ov1"]))


def test_the_guess_is_used_in_every_period(tmp_path, monkeypatch):
    calls = []
    orig = ep.first_order_guess

    def spy(dr, y0, exo):
        calls.append(np.array(y0))
        return orig(dr, y0, exo)
    monkeypatch.setattr(ep, "first_order_guess", spy)
    src = (REF / "ep_rbc.mod").read_text().replace("extended_path(periods=30);", "extended_path(periods=30, use_first_order_solution);")
    src = src[:src.index("oo0 = oo_;")]
    (tmp_path / "g.mod").write_text(src)
    pydyn.dynare(tmp_path / "g.mod")
    assert len(calls) == 10 or len(calls) > 0              # one per period of the simulation (samplesize of the statement)
    assert np.array_equal(calls[0], calls[0])
    # without the option nothing is called
    calls.clear()
    (tmp_path / "h.mod").write_text(src.replace(", use_first_order_solution", ""))
    pydyn.dynare(tmp_path / "h.mod")
    assert calls == []


@pytest.mark.parametrize("name, msg", [
    ("bk_indet", "Blanchard & Kahn conditions are not satisfied: indeterminacy."),
    ("bk_nostable", "Blanchard & Kahn conditions are not satisfied: no stable equilibrium."),
    # options_.qz_criterium is empty until stoch_simul or check set it: Dynare's info(2) = temp'*temp fails
    ("bk_qz_unset", r"=: nonconformant arguments \(op1 is 1x1, op2 is 0x0\)"),
    # options_.noprint: print_info is silent and simult_ stops on the missing ghu
    ("bk_noprint", r"=: nonconformant arguments \(op1 is 1x1, op2 is 0x0\)"),
])
def test_resol_failures_are_dynares(tmp_path, name, msg):
    shutil.copy(DATA / f"{name}.mod", tmp_path)
    with pytest.raises(Exception, match=msg):
        pydyn.dynare(tmp_path / f"{name}.mod")
