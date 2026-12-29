"""oo_.surgibbs.<model>.pnames has the shape of the cell the caller passed (surgibbs.m: ``pnames = param_names``; checked in Octave 8.4 +
Dynare 7.2: a row stays 1x3, ``est'`` stays 3x1)."""
import shutil
import warnings
from pathlib import Path

import pydyn

SEMI = Path(__file__).resolve().parent / "data" / "semistructural"


def test_surgibbs_pnames_keeps_the_callers_shape(tmp_path):
    src = (SEMI / "gibbs.mod").read_text()
    src = src[:src.index("ds3 = surgibbs")] + "ds3 = surgibbs(ds, est', [0.1 0.2 0.3], A, 40, 10, 1);\nend;\n"
    (tmp_path / "gibbs.mod").write_text(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(tmp_path / "gibbs.mod", "stochastic")
    shapes = [res.oo_["surgibbs"][f"surgibbs_model_number_{k}"]["pnames"].shape for k in (1, 2)]
    assert shapes == [(1, 3), (3, 1)]
    assert res.oo_["olsgibbs"]["eq7"]["pnames"].shape == (5, 1)          # olsgibbs.m: X.name, a column
