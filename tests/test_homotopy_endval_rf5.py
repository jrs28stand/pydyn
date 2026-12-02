# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf5: ``homotopy_setup(from_initval_to_endval)``.  Dynare 7.2's JSON drops the option; pydyn reads it from the macro-expanded
source that the same preprocessor run writes with ``savemacro=`` (pydyn.preprocessor).  Reference numbers: Dynare 7.2 under Octave
8.4 on tests/steady_state/homotopy/homotopy_from_initval_to_endval.mod (copied to reference/homotopy)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.preprocessor import homotopy_setup_flags

REF = Path(__file__).resolve().parent.parent / "reference" / "homotopy"
OCTAVE_SS = np.array([6.12244879, 51.02040198, 2.0])      # oo_.steady_state of the Octave run (c, k, AUX_EXO_LEAD_32)


def test_flags_reader_is_robust():
    src = """
    // homotopy_setup(from_initval_to_endval);
    /* homotopy_setup(from_initval_to_endval);
       homotopy_setup(from_initval_to_endval); */
    s = 'homotopy_setup(from_initval_to_endval);';  % homotopy_setup(from_initval_to_endval);
    verbatim;
    disp('homotopy_setup(from_initval_to_endval);'); y = a';
    end;
    homotopy_setup ( from_initval_to_endval
       ...  continuation
       ) ;
    a, 1, 2;
    end;
    homotopy_setup;
    end;
    homotopy_setup(from_initval_to_endval); end;
    """
    assert homotopy_setup_flags(src) == [True, False, True]


def _run(tmp_path, text=None):
    for f in REF.glob("*.mod"):
        shutil.copy(f, tmp_path / f.name)
    if text is not None:
        (tmp_path / "homotopy_from_initval_to_endval.mod").write_text(text)
    return pydyn.dynare(tmp_path / "homotopy_from_initval_to_endval.mod")


def test_against_octave(tmp_path):
    r = _run(tmp_path)
    np.testing.assert_allclose(np.ravel(r.oo_["steady_state"]), OCTAVE_SS, rtol=1e-7)
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".pydyn_macro")] == []     # temporary file removed
    assert (tmp_path / "homotopy_from_initval_to_endval" / "model" / "json" / "pydyn_macro_facts.json").is_file()


def test_requires_an_endval_block(tmp_path):
    txt = (REF / "homotopy_from_initval_to_endval.mod").read_text()
    common = (REF / "common.mod").read_text().replace("endval;\nx = 2;\nend;", "")
    (tmp_path / "common.mod").write_text(common)
    for f in REF.glob("*.mod"):
        if f.name != "common.mod":
            shutil.copy(f, tmp_path / f.name)
    with pytest.raises(Exception, match="without an endval block"):
        pydyn.dynare(tmp_path / "homotopy_from_initval_to_endval.mod")
