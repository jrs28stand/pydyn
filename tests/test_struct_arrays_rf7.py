# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf7, item 1: struct arrays in the interpreter.

The Octave 8.4 semantics of creation, indexing, field cs-lists, growth, deletion, concatenation and arrayfun/cellfun over
struct arrays are tested snippet by snippet in tests/test_matlab_octave_cases.py (set ``pydyn_struct``,
reference/matlab_octave_cases).  Here: ``M_.aux_vars`` against what Dynare 7.2 under Octave writes
(reference/rf7/auxvars_octave.txt), the idiom of smoother2histval/fs2000_simul, and the MAT-file round trip."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat, savemat

import pydyn
from pydyn import matlab as M
from pydyn.matlab import Struct, StructArray

REF = Path(__file__).resolve().parent.parent / "reference" / "rf7"


def _octave_rows():
    lines = (REF / "auxvars_octave.txt").read_text().splitlines()
    fields = lines[0].split(":", 1)[1].split()
    rows = []
    for ln in lines[2:]:
        d = {}
        body = ln.split(":", 1)[1]
        for f in fields:
            i = body.find(f" {f}=")
            if i < 0:
                continue
            rest = body[i + len(f) + 2:]
            d[f] = rest.split(" ")[0] if not rest.startswith("[") else rest[1:rest.index("]")]
        rows.append(d)
    return fields, rows


def test_aux_vars_of_a_model(tmp_path):
    shutil.copy(REF / "auxvars.mod", tmp_path)
    r = pydyn.dynare(tmp_path / "auxvars.mod")
    av = r.M_["aux_vars"]
    fields, rows = _octave_rows()
    assert isinstance(av, StructArray) and av.shape == (1, len(rows)) and av.fields == fields
    for e, row in zip(av.elems, rows):
        for f in fields:
            want = row.get(f, "")
            if f == "orig_expr":
                assert e[f] == want
            elif want == "":
                assert np.size(e[f]) == 0
            else:
                assert float(e[f]) == float(want)


def test_aux_vars_idiom_of_fs2000_simul(tmp_path):
    """The lookup of smoother2histval/fs2000_simul: find the auxiliary variable of y(-1) with [s.f], cellfun over {s.f} and s(k).f."""
    shutil.copy(REF / "auxvars.mod", tmp_path)
    code = ("auxid = find([M_.aux_vars.type] == 1 & cellfun(@(x) isequal(x, 3), {M_.aux_vars.orig_index}) & "
            "cellfun(@(x) isequal(x, -1), {M_.aux_vars.orig_lead_lag}));\n"
            "endoid = M_.aux_vars(auxid).endo_index;\n"
            "assert(endoid == 8); assert(numel(M_.aux_vars) == 3); assert(size(M_.aux_vars, 2) == 3);\n")
    text = (REF / "auxvars.mod").read_text() + "\n" + code
    (tmp_path / "auxvars2.mod").write_text(text)
    pydyn.dynare(tmp_path / "auxvars2.mod")           # an assert that fails raises


def test_struct_array_from_mat_file(tmp_path):
    s = np.empty((1, 2), dtype=[("a", object), ("b", object)])
    s[0, 0] = (np.array([[1.0]]), "x")
    s[0, 1] = (np.array([[2.0, 3.0]]), "yy")
    savemat(tmp_path / "t.mat", {"s": s})
    from pydyn.results import mat_value
    v = mat_value(loadmat(tmp_path / "t.mat")["s"])
    assert isinstance(v, StructArray) and v.shape == (1, 2) and v.fields == ["a", "b"]
    assert v.elems[1]["b"] == "yy"
    np.testing.assert_array_equal(v.elems[1]["a"], [[2.0, 3.0]])
