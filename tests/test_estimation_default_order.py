"""An estimation statement without order= runs at order 1 and sets options_.order = 1, as the preprocessor's
EstimationStatement::writeOutput does (ComputingTasks.cc): compute_moments_varendo then runs (pydyn used to see
stoch_simul's default order 2 and skip the posterior moments).

OPEN (9 Dec): the moments agree with the same file run with an explicit order=1 only to ~1e-12 relative, not bit for bit, so some
code path still depends on whether the statement wrote order; until that is traced the comparison uses rtol 1e-9."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference" / "oo"


def _run(tmp_path, drop_order):
    d = tmp_path / ("no_order" if drop_order else "order1")
    d.mkdir()
    for f in ("est_birf2_mode.mat", "fsdat_simul.m"):
        shutil.copy(REF / f, d / f)
    text = (REF / "est_birf2.mod").read_text()
    assert "estimation(order=1," in text
    (d / "est_birf2.mod").write_text(text.replace("estimation(order=1,", "estimation(") if drop_order else text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(d / "est_birf2.mod")


def test_estimation_without_order_computes_moments_varendo_at_order_1(tmp_path):
    r0 = _run(tmp_path, drop_order=False)
    r1 = _run(tmp_path, drop_order=True)
    assert float(np.asarray(r1.options_["order"]).ravel()[0]) == 1.0
    assert "PosteriorTheoreticalMoments" in r1.oo_
    from pydyn.results import flatten
    a, b = flatten(r0.oo_["PosteriorTheoreticalMoments"]), flatten(r1.oo_["PosteriorTheoreticalMoments"])
    assert a.keys() == b.keys() and len(a) > 0
    for k in a:                                           # the same computation as the run with order=1 (see OPEN above)
        try:
            x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        except (TypeError, ValueError):
            continue                                      # names (cells), not numbers
        np.testing.assert_allclose(y, x, rtol=1e-9, atol=1e-14, err_msg=k)
