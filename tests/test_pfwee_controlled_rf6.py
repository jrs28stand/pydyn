# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf6: ``oo_.pfwee.controlled_paths_by_period`` (perfect_foresight_with_expectation_errors_setup), a ``periods x periods``
struct array.  reference/rf6/pfwee_cp_octave.txt is what Dynare 7.2 under Octave 8.4 gives for Dynare's own test
ramst_pfwee_controlled_paths.mod (every non-empty element: real period, information period | exogenize_id | endogenize_id |
values | learnt_in, printed with 17 digits)."""
import shutil
from pathlib import Path

import numpy as np

import pydyn
from pydyn.matlab import StructGrid

REF = Path(__file__).resolve().parent.parent / "reference" / "rf6"


def _vec(txt):
    return np.array([float(x) for x in txt.strip().strip("[]").split()])


def test_pfwee_controlled_paths_grid(tmp_path):
    for f in ("ramst_pfwee_controlled_paths.mod", "ramst_pf_controlled_paths_common.inc"):
        shutil.copy(REF / f, tmp_path / f)
    r = pydyn.dynare(tmp_path / "ramst_pfwee_controlled_paths.mod")
    g = r.oo_["pfwee"]["controlled_paths_by_period"]
    assert isinstance(g, StructGrid) and g.shape == (30, 30)
    seen = set()
    for line in (REF / "pfwee_cp_octave.txt").read_text().splitlines():
        head, a, b, v, li = [s.strip() for s in line.split("|")]
        p, q = (int(x) for x in head.split())
        e = g.elems[(q - 1) * 30 + (p - 1)]
        np.testing.assert_array_equal(np.ravel(e["exogenize_id"]), _vec(a))
        np.testing.assert_array_equal(np.ravel(e["endogenize_id"]), _vec(b))
        np.testing.assert_array_equal(np.ravel(e["values"]), _vec(v))
        np.testing.assert_array_equal(np.ravel(e["learnt_in"]), _vec(li))
        seen.add((p, q))
    for k, e in enumerate(g.elems):                      # every other element is empty ([] 0x0)
        if (k % 30 + 1, k // 30 + 1) not in seen:
            assert all(np.size(e[f]) == 0 for f in ("exogenize_id", "endogenize_id", "values", "learnt_in"))


def test_pfwee_controlled_paths_empty_grid(tmp_path):
    """No controlled paths: Dynare still stores the periods x periods struct array of empty fields (here 7x7)."""
    for f in ("pfwee_learnt_in.mod", "pfwee_learnt_in.inc"):
        shutil.copy(REF / f, tmp_path / f)
    r = pydyn.dynare(tmp_path / "pfwee_learnt_in.mod")
    g = r.oo_["pfwee"]["controlled_paths_by_period"]
    assert g.shape == (7, 7) and len(g.elems) == 49
    assert all(np.size(e[f]) == 0 for e in g.elems for f in ("exogenize_id", "endogenize_id", "values", "learnt_in"))
