# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The eps loaders of the forecast figures (+forecasts/graph.m) and of occbin_graph (+occbin/graph.m) with ``TeX``, against the
files Dynare 7.2 wrote under Octave 8.4 (tests/data/latex_loaders)."""
import shutil
import warnings
from pathlib import Path

import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "latex_loaders"


@pytest.mark.parametrize("name, files", [("fc2", ["fc2_forcst.tex", "fc2_forcst_ME.tex"]), ("ob2", ["ob2_occbin.tex"])])
def test_loaders(name, files, tmp_path):
    shutil.copy(DATA / f"{name}.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(tmp_path / f"{name}.mod", nograph=False)
    for f in files:
        got = (tmp_path / name / "graphs" / f).read_text().split("\n")
        want = (DATA / f).read_text().split("\n")
        assert got[:1] + got[2:] == want[:1] + want[2:], f            # the second line is the date
