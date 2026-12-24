"""Estimation with and without PYDYN_REGROUP: the same info codes and penalties (rejected draws, unit roots, stochastically singular models)."""
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import _ckernel, estimation

ROOT = Path(__file__).resolve().parent.parent
REF = Path(os.environ.get("PYDYN_REF", str(ROOT / "reference")))
pytestmark = [pytest.mark.filterwarnings("ignore"), pytest.mark.skipif(not _ckernel.quick_ready(), reason="no compiled kernels")]


@pytest.mark.parametrize("name,options,switched_off", [("est_schorfheide", {}, None), ("est_schorfheide", {}, 0), ("est_schorfheide", {"kalman_algo": 2}, 0),
                                                       ("est_nk", {}, None), ("est_ur", {}, None), ("est_ur", {"kalman_algo": 4}, None)])
def test_codes_and_penalties(name, options, switched_off, tmp_path, monkeypatch):
    for f in REF.iterdir():
        if f.name.startswith("est_") and f.suffix in (".mod", ".m", ".csv"):
            shutil.copy(f, tmp_path)
    e = estimation.Estimation(pydyn.Model(pydyn.run_preprocessor(tmp_path / f"{name}.mod", extra_args=("-DVARIANT=0",))), **options)
    rng, codes = np.random.default_rng(1), Counter()
    for _ in range(200):
        x = np.clip(e.x0 * (1 + rng.choice([.01, .2, .6]) * rng.normal(size=e.n)), e.lb, e.ub)
        if switched_off is not None:
            x[switched_off] = 0.0                      # a shock without variance: fewer shocks than observed variables
        r = []
        for g in "01":
            monkeypatch.setenv("PYDYN_REGROUP", g)
            e._solve_cache.clear(), e._ss_cache.clear()
            r.append((e.log_likelihood(x), e.last_code, e.last_penalty))
        (a, c, p), (b, d, q) = r
        codes[c] += 1
        assert c == d
        if c:
            assert p == pytest.approx(q, rel=1e-6)
        elif switched_off is not None:
            assert a == b                              # the definition made it
        else:
            assert abs(a - b) <= 1e-7 * abs(a)
    assert codes[0] > 50 and (name == "est_ur" or len(codes) > 1)
