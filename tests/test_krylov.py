"""pydyn.krylov (Octave 8.4's gmres.m and bicgstab.m, statement for statement) against Octave: 44 cases (tests/data/krylov/cases.mat, made
by make_cases.py; octave_results.mat by run_cases.m under Octave 8.4): solution, flag, relres, iteration counts, residual history and
the printout of a one-output call, all bit for bit (every preconditioner form, restarts, x0, the singular preconditioner, NaN)."""
import io
import os
import re
import warnings

import numpy as np
import pytest
from scipy.io import loadmat

from pydyn import krylov, reflapack as rl

D = os.path.join(os.path.dirname(__file__), "data", "krylov")
pytestmark = pytest.mark.octave_exact


def _load():
    cs = loadmat(os.path.join(D, "cases.mat"))
    res = loadmat(os.path.join(D, "octave_results.mat"), squeeze_me=True, struct_as_record=False)["results"]
    return cs, res


def _same(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


def _strip(text):
    """Octave's own ``warning:`` lines (stderr, caught by evalc) are not part of the printout."""
    out, skip = [], False
    for ln in text.split("\n"):
        if ln.startswith("warning:"):
            skip = True
            continue
        if skip and (ln.startswith(" ") or ln.startswith("    ") or ln == ""):
            continue
        skip = False
        out.append(ln)
    return "\n".join(out)


def _field(c, f):
    try:
        v = c[f][0, 0]
    except Exception:
        return None
    return None if isinstance(v, np.ndarray) and v.size == 0 else v


def _sc(v):
    return None if v is None else float(np.ravel(v)[0])


CS, RES = _load()
NCASES = int(np.ravel(CS["ncases"])[0])


@pytest.fixture(autouse=True)
def _exact():
    old = rl.exact()
    rl.set_exact(True)
    yield
    rl.set_exact(old)


@pytest.mark.parametrize("k", range(NCASES))
def test_against_octave(k):
    c = CS[f"case_{k + 1}"]
    ref = RES[k]
    solver = str(np.ravel(c["solver"][0, 0])[0])
    A, b = _field(c, "A"), _field(c, "b")
    M1, M2, x0 = _field(c, "M1"), _field(c, "M2"), _field(c, "x0")
    tol, maxit, restart = _sc(_field(c, "tol")), _sc(_field(c, "maxit")), _sc(_field(c, "restart"))
    x0 = None if x0 is None else x0.ravel()
    out = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if solver == "gmres":
            r = krylov.gmres(A, b, restart, tol, maxit, M1, M2, x0)
            krylov.gmres(A, b, restart, tol, maxit, M1, M2, x0, nargout=1, printf=out.write)
        else:
            r = krylov.bicgstab(A, b, tol, maxit, M1, M2, x0)
            krylov.bicgstab(A, b, tol, maxit, M1, M2, x0, nargout=1, printf=out.write)
    assert _same(r[0], ref.x)
    assert int(r[1]) == int(ref.flag)
    assert _same(r[2], ref.relres)
    assert _same(r[3], ref.iter)
    assert _same(r[4], ref.resvec)
    assert out.getvalue() == _strip(ref.text)


# ----------------------------------------------------------------------------------------------------------- pinv
PD = os.path.join(os.path.dirname(__file__), "data", "pinv")
_PA = loadmat(os.path.join(PD, "cases.mat"))
_PO = loadmat(os.path.join(PD, "octave.mat"))


@pytest.mark.parametrize("name", [k for k in _PO if not k.startswith("_")])
def test_pinv_against_octave(name):
    """``reflapack.pinv`` (economy SVD, Octave's tolerance, ``Vr * inv (D) * Ur'``) is Octave's ``pinv`` bit for bit."""
    assert _same(rl.pinv(_PA[name]), _PO[name]) and rl.pinv(_PA[name]).shape == _PO[name].shape
