"""Where Dynare stops or says nothing: what pydyn says."""
import shutil
import warnings
from pathlib import Path

import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "loose_ends"


def copy(name, tmp_path):
    for f in (name, "dat.csv"):
        shutil.copy(DATA / f, tmp_path)
    return str(tmp_path / name)


@pytest.mark.parametrize("name", ["het.mod", "het_est.mod"])
def test_scale_and_value_in_the_same_period(name, tmp_path):
    with pytest.raises(pydyn.ResultsError, match="Scale and value defined for the same shock"):
        pydyn.dynare(copy(name, tmp_path), quiet=True)


@pytest.mark.parametrize("exact", [True, False])
def test_outputs_ignored_with_a_nonlinear_filter_are_announced(exact, tmp_path):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("default")
        res = pydyn.dynare(copy("fc.mod", tmp_path), quiet=True, octave_exact=exact, replicate_dynare_bugs=exact)
    said = [str(w.message) for w in seen if "is ignored, as in Dynare" in str(w.message)]
    assert len(said) == 1 and "smoother, filtered_vars, filter_step_ahead, forecast" in said[0]
    assert "forecast" not in res.oo_
