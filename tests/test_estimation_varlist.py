"""``options_.varlist`` after ``estimation`` (dynare_estimation.m: ``options_.varlist = check_list_of_variables (...)``), against Dynare 7.2 /
Octave 8.4 runs of ``tests/data/varlist/*.mod`` (fs2000 from a mode file; ``octave.json`` holds size and names the runs left): a column
cell (n x 1), 0 x 1 when no list was given and nothing needs one."""
import json
import shutil
import warnings
from pathlib import Path

import pytest

import pydyn

D = Path(__file__).parent / "data"
REF = json.loads((D / "varlist" / "octave.json").read_text())


@pytest.mark.parametrize("name", sorted(REF))
def test_varlist_after_estimation_is_octaves(tmp_path, name):
    for f in (D / "varlist" / f"{name}.mod", D / "mh_files" / "mode_in.mat", D / "ad" / "fsdat_simul.m"):
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(str(tmp_path / f"{name}.mod"), replicate_dynare_bugs=True, octave_exact=True)
    vl = r.options_["varlist"]
    assert tuple(vl.shape) == tuple(REF[name]["size"])
    assert [str(x) for x in vl.items] == REF[name]["names"]
