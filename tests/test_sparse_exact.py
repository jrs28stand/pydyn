"""Exact sparse solves (Octave 8.4): ``A \\ b`` of a sparse matrix, the singular cases included (UMFPACK / SPQR ``dmsolve`` and the "matrix
singular to machine precision" warning), and Dynare's ``lin_solve_robust`` (sim1.m: ``A\\b``, bicgstab, gmres, ``pinv``) on the same
systems, bit for bit against Octave (tests/data/robust: make_cases.py, run_cases.m, octave_results.mat)."""
import os
import warnings

import numpy as np
import pytest
from scipy.io import loadmat

import importlib

from pydyn import reflapack as rl

pf = importlib.import_module("pydyn.perfect_foresight")

D = os.path.join(os.path.dirname(__file__), "data", "robust")
pytestmark = pytest.mark.octave_exact
CS = loadmat(os.path.join(D, "cases.mat"), squeeze_me=True, struct_as_record=False)
RES = loadmat(os.path.join(D, "octave_results.mat"), squeeze_me=True, struct_as_record=False)["results"]
N = int(CS["ncases"])


def same(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


@pytest.fixture(autouse=True)
def _exact():
    old = rl.exact()
    rl.set_exact(True)
    yield
    rl.set_exact(old)


@pytest.mark.parametrize("k", range(N))
def test_backslash_including_singular(k):
    c, ref = CS[f"c{k + 1}"], RES[k]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = pf._octave_backslash(c.A, np.asarray(c.b).ravel())
    assert same(x, ref.bs), c.name
    assert any(issubclass(m.category, rl.OctaveSingularWarning) for m in w) == (str(ref.bs_warn) == "Octave:singular-matrix"), c.name


@pytest.mark.parametrize("k", range(N))
def test_lin_solve_robust(k):
    c, ref = CS[f"c{k + 1}"], RES[k]
    b = np.asarray(c.b).ravel()
    with warnings.catch_warnings():
        warnings.simplefilter("error", rl.OctaveSingularWarning)      # silent in the robust mode, as Dynare switches the warning off
        x = pf._lin_solve_robust(c.A, b, False)
        xnf = pf._lin_solve_robust(c.A, b, True)
    assert same(x, np.zeros_like(b) if np.size(ref.rob) == 1 and ref.rob == 0 else ref.rob), c.name
    assert same(xnf, np.zeros_like(b) if np.size(ref.robnf) == 1 and ref.robnf == 0 else ref.robnf), c.name
