# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The balanced growth path package (matlab/+bgp/write.m) against Dynare 7.2 under Octave 8.4.

Cases (tests/data/bgp), each a .mod file and Dynare's oo_.bgp: the generated bgpfun's F and JAC at a given point and the run of
``fsolve`` on it (x, fval, exitflag, iterations).  nk, ramsey, fs2000, solow: the models of Dynare's tests (with rounding-sensitive,
singular problems: the levels are not identified); back: a purely backward model; fwd: a purely forward one; bp: a parameter
below the 12 decimals write.m prints."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import bgp

DATA = Path(__file__).resolve().parent / "data" / "bgp"
pytestmark = pytest.mark.filterwarnings("ignore")


def run(name, tmp_path, text=None, **kw):
    mod = tmp_path / f"{name}.mod"
    mod.write_text(text if text is not None else (DATA / name / f"{name}.mod").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(mod, **kw)


def reference(name):
    return loadmat(DATA / name / "octave.mat", squeeze_me=True)["oo_"]["bgp"].item()


@pytest.mark.parametrize("name", ["nk", "ramsey", "fs2000", "solow", "back", "fwd", "bp"])
def test_bit_identical_in_octave_mode(name, tmp_path):
    res = run(name, tmp_path, octave_exact=True, replicate_dynare_bugs=True)
    ref = reference(name)
    for field in ref.dtype.names:
        want = np.asarray(ref[field].item(), float)
        got = np.asarray(res.oo_["bgp"][field], float)
        np.testing.assert_array_equal(np.squeeze(got), np.squeeze(want), err_msg=field)
    assert (tmp_path / f"+{name}" / "bgpfun.m").read_text().startswith("function [F, JAC] = bgpfun(z)")


@pytest.mark.parametrize("name", ["nk", "back", "fwd", "fs2000"])
def test_python_function(name, tmp_path):
    """pydyn.bgp.bgpfun gives the F and JAC of Dynare's generated function, and JAC is the derivative of F."""
    res = run(name, tmp_path)
    ref = reference(name)
    n = res.model.n_endo
    z = np.concatenate([np.linspace(0.8, 1.3, n), np.linspace(0.99, 1.02, n)])
    F, J = bgp.bgpfun(res, z)
    np.testing.assert_allclose(F, ref["F"].item(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(J, ref["J"].item(), rtol=1e-10, atol=1e-12)
    h = 1e-6
    num = np.column_stack([(bgp.bgpfun(res, z + h * e)[0] - bgp.bgpfun(res, z - h * e)[0]) / (2 * h) for e in np.eye(2 * n)])
    np.testing.assert_allclose(J, num, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("rep", [False, True])
def test_parameters_in_full(tmp_path, rep):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(shutil.copy(DATA / "bp" / "bp.mod", tmp_path), replicate_dynare_bugs=rep)
    ws = [x for x in w if issubclass(x.category, pydyn.DynareBugWarning) and "bgp-params-12-decimals" in str(x.message)]
    assert len(ws) == 1 and ("REPRODUCING" in str(ws[0].message)) == rep
    F = np.asarray(res.oo_["bgp"]["F"], float).ravel()
    if rep:
        assert F[1] == pytest.approx(1.02)
    else:
        np.testing.assert_allclose(F, 0, atol=1e-12)


def test_no_warning_when_no_digit_is_lost(tmp_path):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mod = tmp_path / "back.mod"
        mod.write_text("var x; parameters g; g = 1.02; model; x = g*x(-1); end;\nbgp.write(M_);")
        pydyn.dynare(mod)
    assert not [x for x in w if "bgp-params" in str(x.message)]


@pytest.mark.parametrize("text, message", [
    ("var x; parameters a; a=2; model; x = a; end;\nbgp.write(M_);", "static"),
    ("var x; model; x = 1.02*x(-1); end;\nz = back.bgpfun([1;1]);", "bgp.write"),
    ("var x; model; x = 1.02*x(-1); end;\nbgp.write(M_, 1);", "Invalid call"),
])
def test_errors(text, message, tmp_path):
    with pytest.raises(pydyn.ResultsError, match=message):
        run("back", tmp_path, text=text)


def test_a_file_pydyn_did_not_write_is_kept(tmp_path):
    (tmp_path / "+back").mkdir()
    (tmp_path / "+back" / "bgpfun.m").write_text("mine\n")
    res = run("back", tmp_path, octave_exact=True, replicate_dynare_bugs=True)
    assert (tmp_path / "+back" / "bgpfun.m").read_text() == "mine\n"
    assert "F" in res.oo_["bgp"]
