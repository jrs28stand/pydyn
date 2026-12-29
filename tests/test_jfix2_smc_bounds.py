"""hssmc and dsmh: the posterior is truncated at estimated_params bounds narrower than the prior, as in Dynare 7.2 (the
bounds are reset to the prior's support only ``if ~issmc``)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
import pydyn.samplers

DATA = Path(__file__).parent / "data" / "jfix2_smc"
OCTAVE = {"hssmc": 145.75493154491923, "dsmh": 145.74272177971747}      # oo_.MarginalDensity of Octave


def run(tmp_path, name, replicate):
    for f in (f"{name}.mod", "d.m"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(str(tmp_path / f"{name}.mod"), replicate_dynare_bugs=replicate, quiet=True)
    return float(np.ravel(r.oo_["MarginalDensity"][name])[0])


@pytest.mark.parametrize("replicate", [True, False])
@pytest.mark.parametrize("name", ["hssmc", "dsmh"])
def test_truncated_as_dynare(tmp_path, name, replicate):
    assert run(tmp_path, name, replicate) == pytest.approx(OCTAVE[name], abs=1e-6)


def test_key_removed_uses_the_prior_support(tmp_path, monkeypatch):
    monkeypatch.setattr(pydyn.samplers, "AS_DYNARE", set())
    assert abs(run(tmp_path, "dsmh", False) - OCTAVE["dsmh"]) > 0.05
