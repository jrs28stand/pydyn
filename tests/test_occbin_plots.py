"""``occbin.plot_irfs`` and ``occbin.plot_regimes`` write Dynare's figure files (tests/data/occbin_plots)."""
import shutil
import warnings
from pathlib import Path

import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "occbin_plots"
pytestmark = pytest.mark.filterwarnings("ignore")


def test_files(tmp_path):
    pytest.importorskip("matplotlib")
    for f in ("simdata.mat", "pl.mod"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(tmp_path / "pl.mod"), quiet=True)
    got = sorted(p.name for p in (tmp_path / "pl" / "graphs").iterdir())
    want = ["pl_occbin_regimes"] + [f"pl_irf_occbin_{e}_{s}_1" for e in ("e_r", "e_u") for s in ("neg", "pos")]
    assert {n.rsplit(".", 1)[0] for n in got} == set(want)
