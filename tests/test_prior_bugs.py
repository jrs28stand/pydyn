# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Dynare 7.2 bugs of the ``prior`` command found by JDyn (8 Dec): ``prior-order-not-restored``, ``prior-moments-failed-draws``,
``prior-moments-no-saved-dr``. pydyn corrects them by default and reproduces Dynare with ``replicate_dynare_bugs=True``; either way
a ``DynareBugWarning`` names the bug. The draws come from numpy's generators (no replay): only the behaviour is tested."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference" / "prior"
BASE = (REF / "prior_t2.mod").read_text()
HEAD = BASE[:BASE.index("options_.prior_mc = 120;")]


def _mod(tmp_path, name, text):
    p = tmp_path / f"{name}.mod"
    p.write_text(text)
    return p


def _run(path, replicate):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(path, replicate_dynare_bugs=replicate)
    return res, {str(x.message).rsplit("#dynare-bug-", 1)[-1].rstrip(".") for x in w
                 if issubclass(x.category, pydyn.DynareBugWarning)}


def _order(res):
    return float(np.asarray(res.options_["order"]).ravel()[0])


@pytest.mark.parametrize("replicate", [False, True])
def test_prior_order_not_restored(tmp_path, replicate):
    # rho's uniform prior lies above 1: no prior mode (uniform), the mean 1.1 makes the model explosive, prior moments returns early
    text = HEAD.replace("rho, uniform_pdf, , , 0.3, 0.95;", "rho, uniform_pdf, , , 1.05, 1.15;") + "prior moments;\n"
    res, bugs = _run(_mod(tmp_path, "pfail", text), replicate)
    assert "prior-order-not-restored" in bugs
    assert _order(res) == (1.0 if replicate else 2.0)          # Dynare's default order is 2


def test_prior_moments_over_the_draws_that_solve(tmp_path):
    # rho up to 1.05: some draws are explosive. Dynare stops; pydyn computes the moments over the draws that solve
    text = (HEAD.replace("rho, uniform_pdf, , , 0.3, 0.95;", "rho, uniform_pdf, , , 0.3, 1.05;")
            + "options_.prior_mc = 60;\noptions_.order = 1;\n"
              "oo_ = compute_moments_varendo('prior', options_, M_, oo_, estim_params_, {'y';'c'});\n")
    p = _mod(tmp_path, "pdraws", text)
    res, bugs = _run(p, False)
    assert "prior-moments-failed-draws" in bugs
    assert "PriorTheoreticalMoments" in res.oo_
    shutil.rmtree(tmp_path / "pdraws", ignore_errors=True)
    with pytest.raises(Exception, match="matrix cannot be indexed with \\."):
        _run(p, True)


def test_prior_moments_without_saved_decision_rules(tmp_path):
    # MaximumNumberOfMegaBytes tiny: prior_analysis saves no decision rules. Dynare stops; pydyn re-solves each draw
    text = (HEAD + "options_.prior_mc = 40;\noptions_.order = 1;\noptions_.MaximumNumberOfMegaBytes = 1e-5;\n"
                   "oo_ = compute_moments_varendo('prior', options_, M_, oo_, estim_params_, {'y';'c'});\n")
    p = _mod(tmp_path, "pnodr", text)
    res, bugs = _run(p, False)
    assert "prior-moments-no-saved-dr" in bugs
    assert "PriorTheoreticalMoments" in res.oo_
    shutil.rmtree(tmp_path / "pnodr", ignore_errors=True)
    with pytest.raises(Exception, match="matrix cannot be indexed with \\{"):
        _run(p, True)
