# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""``steady`` from a guess where the residuals are not finite: dynare_solve.m (options_.solve_randomize_initial_guess is on by
default) draws a new guess with ``rand(n, 1)*10`` from Octave's stream, which Dynare seeds at the start of a run.  pydyn.dynare
draws from the run's Octave stream too, so the solver starts where Dynare's starts and stops where Dynare's stops (the default
solve_algo=4 stops at solve_tolf=1e-6, not at the root: here 2e-7 relative from it)."""
import os

import numpy as np
import pytest

import pydyn

needs_pp = pytest.mark.skipif(not os.environ.get("DYNARE_PREPROCESSOR"), reason="DYNARE_PREPROCESSOR not set")

MOD = """
var Consumption, Capital, LoggedProductivity;
varexo LoggedProductivityInnovation;
parameters beta, alpha, delta, rho;
beta = .985;
alpha = 1/3;
delta = alpha/10;
rho = .9;
model;
  1/Consumption = beta/Consumption(1)*(alpha*exp(LoggedProductivity(1))*Capital^(alpha-1)+1-delta);
  Capital = exp(LoggedProductivity)*Capital(-1)^alpha+(1-delta)*Capital(-1)-Consumption;
  LoggedProductivity = rho*LoggedProductivity(-1)+LoggedProductivityInnovation;
end;
initval;
  LoggedProductivityInnovation = 0;
end;
steady;
"""


@needs_pp
def test_steady_from_a_zero_guess_follows_dynares_random_guess(tmp_path):
    """Dynare 7.2 under Octave 8.4 (homotopy_linearization.inc's model, ``steady`` with no endogenous initial values):
    oo_.steady_state = [2.0204925537853557 17.983586951713495 0] (the root is 2.0204918018348885, 17.983594200066577)."""
    f = tmp_path / "hs.mod"
    f.write_text(MOD)
    ss = np.asarray(pydyn.dynare(f).oo_["steady_state"]).ravel()
    np.testing.assert_array_equal(ss, [2.0204925537853557, 17.983586951713495, 0.0])
