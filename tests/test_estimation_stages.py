"""dynare_estimation_1.m with additional_optimizer_steps: the numerical Hessian after EACH optimiser stage (cova_compute), and
the evaluation of the objective for the Laplace approximation.  tests/data/estimation_stages: Dynare's tests/estimation/fs2000.mod
(loglinear) with mode_compute=4, additional_optimizer_steps=[4], and the 593 calls of dsge_likelihood that Dynare 7.2 makes
under Octave 8.4, in order (the parameter vector of each call; found with JDyn)."""
import io
import shutil
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import estimation as E

DATA = Path(__file__).resolve().parent / "data" / "estimation_stages"


@pytest.mark.octave_exact
def test_likelihood_calls_follow_dynare(tmp_path, monkeypatch):
    calls = []
    orig = E.Estimation.log_posterior

    def lp(self, theta, bounds=None):
        calls.append(np.array(theta, float))
        return orig(self, theta, bounds)
    monkeypatch.setattr(E.Estimation, "log_posterior", lp)
    for f in DATA.glob("fs*"):
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        r = pydyn.dynare(tmp_path / "fsa.mod")
    ref = np.load(DATA / "fsa_octave_calls.npz")
    C = ref["calls"]
    # every call of Dynare's, in Dynare's order; pydyn adds two evaluations that keep the persistent state (the value at the end
    # point of a stage and at the mode, which Dynare takes from the optimiser)
    i = j = 0
    extra = []
    while i < len(C) and j < len(calls):
        if np.array_equal(C[i], calls[j]):
            i += 1
        else:
            extra.append(j)
        j += 1
    assert i == len(C) and len(extra) == 2 and j == len(calls)
    assert float(np.ravel(r.oo_["MarginalDensity"]["LaplaceApproximation"])[0]) == float(ref["laplace"])
    assert np.array_equal(np.ravel(r.oo_["posterior"]["optimization"]["mode"]), ref["mode"])
