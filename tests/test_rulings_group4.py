# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The bugs and traps of the owner's fourth group of rulings (24 Dec 2026): the warning in both modes, the refusals, the traps.
Numbers against Dynare 7.2 under Octave 8.4: the cases of tests/data/review (test_review_cases)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.matlab import sa_parts

ROOT = Path(__file__).parent / "data" / "review"


def run(tmp_path, case, text=None, **kw):
    area, name = case.split("/")
    d = tmp_path / f"{name}{len(list(tmp_path.iterdir()))}"
    shutil.copytree(ROOT / case, d)
    mod = d / f"{name}.mod"
    if text is not None:
        mod.write_text(text(mod.read_text()))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(mod), **kw)
    return res, [str(x.message) for x in w], [str(x.message) for x in w if issubclass(x.category, pydyn.DynareBugWarning)]


@pytest.mark.parametrize("rep", [False, True])
@pytest.mark.parametrize("case, bug", [
    ("solution/ct_param", "change-type-parameter-value"),
    ("solution/loglin_aux", "loglinear-flag-not-cleared"),
    ("deterministic/cal_ivf0", "ivf-shock-mapping-names"),
    ("deterministic/ep_o1a10", "ep-lmmcp-equation-order"),
    ("deterministic/det_tol", "lin-solve-zero-step"),
    ("deterministic/det_tol_gmres", "lin-solve-zero-step"),
    ("estimation/data_xls", "xls-options-ignored"),
])
def test_warns_once_in_both_modes(tmp_path, case, bug, rep):
    _, _, bugs = run(tmp_path, case, replicate_dynare_bugs=rep)
    got = [m for m in bugs if f"#dynare-bug-{bug}." in m]
    assert len(got) == 1 and ("REPRODUCING" in got[0]) == rep


@pytest.mark.parametrize("extra", ["robust_lin_solve", "stack_solve_algo=2", ""])
def test_tight_dynatol_converges_in_one_newton_solve(tmp_path, extra):
    res, _, _ = run(tmp_path, "deterministic/det_tol",
                    lambda s: s.replace("perfect_foresight_solver;", f"perfect_foresight_solver({extra});" if extra else
                                        "perfect_foresight_solver;").replace("model;", "model;" if extra else "model(block);"))
    sim = res.oo_["deterministic_simulation"]
    assert np.all(sim["status"]) and np.ravel(sim["homotopy_iterations"])[0] == 1


def test_block_status_as_dynare_writes_it(tmp_path):
    with_block = lambda s: s.replace("model;", "model(block);")
    res, _, _ = run(tmp_path, "deterministic/det_tol", with_block)
    blocks = res.oo_["deterministic_simulation"]["block"]
    elems = sa_parts(blocks)[1]                 # a plain Struct for one block, else a struct array
    assert elems and all(np.all(b["success"]) and np.size(b["iterations"]) == 0 for b in elems)
    assert any(np.size(b["iter"]) == 1 for b in elems)


def test_no_warning_where_the_two_behaviours_agree(tmp_path):
    for case, old, new in [("solution/ct_param", "r=0.5; q=0.8; t=0.4;", "r=0.5; t=0.4; q=0.8;"),      # q set again after t
                           ("deterministic/cal_ivf0", "[3 2]", "[2 3]"),
                           ("deterministic/ep_o1a10", "iv>0.92", "iv>0.92' ] mu=0;\n%")]:
        if case.endswith("ep_o1a10"):                        # solve_algo 9: no LMMCP
            old, new = "ep.solve_algo=10", "ep.solve_algo=9"
        _, _, bugs = run(tmp_path, case, lambda s: s.replace(old, new))
        assert not bugs, (case, bugs)


def test_data_command_and_estimation_command_give_different_sheets(tmp_path):
    with pytest.raises(pydyn.ResultsError, match="differ"):
        run(tmp_path, "estimation/data_xls", lambda s: s.replace("smoother) y", "smoother,xls_sheet=one) y"))


@pytest.mark.parametrize("rep", [False, True])
def test_trap_lmmcp_above_order_0(tmp_path, rep):
    """extended_path(order>0, lmmcp) ignores lmmcp, as Dynare: the warning names the way that works."""
    _, msgs, _ = run(tmp_path, "deterministic/ep_o1a10",
                     lambda s: s.replace("options_.ep.solve_algo=10;\n", "").replace("order=1)", "order=1,lmmcp)"), replicate_dynare_bugs=rep)
    assert sum("lmmcp option has no effect" in m and "options_.ep.solve_algo = 10" in m for m in msgs) == 1


def test_trap_occbin_irf_without_pos(tmp_path):
    res, msgs, _ = run(tmp_path, "deterministic/occ_irf", lambda s: s.replace("{'neg','pos'}", "{'neg'}"))
    assert sum("occbin.irf returns nothing without 'pos'" in m for m in msgs) == 1
    assert not res.oo_["irf2"]["piecewise"]
    _, msgs, _ = run(tmp_path, "deterministic/occ_irf")
    assert not any("without 'pos'" in m for m in msgs)


def test_analytic_derivation_with_lik_init_4_is_refused(tmp_path):
    with pytest.raises(pydyn.ResultsError, match="Riccati"):
        run(tmp_path, "estimation/data_xls", lambda s: s.replace("smoother) y", "analytic_derivation,lik_init=4) y"))


def test_tune_jscale_with_a_student_proposal(tmp_path):
    """Dynare runs with the estimation option (Gaussian tuning) and stops when options_...rwmh asks for the Student proposal."""
    base = "estimation(mode_compute=4,mh_replic=20,mh_nblocks=1,mh_tune_jscale=0.4,nodiagnostic,nograph"
    tune = lambda s: s.replace("estimation(mode_compute=0,mh_replic=0,nograph,smoother", base)
    _, msgs, _ = run(tmp_path, "estimation/data_xls", lambda s: tune(s).replace(
        "nodiagnostic,", "nodiagnostic,posterior_sampler_options=('proposal_distribution','rand_multivariate_student'),"))
    assert any("tunes the scale with the Gaussian proposal" in m for m in msgs)
    with pytest.raises(pydyn.ResultsError, match="rwmh.proposal_distribution"):
        run(tmp_path, "estimation/data_xls", lambda s: tune(s).replace(
            "data(", "options_.posterior_sampler_options.rwmh.proposal_distribution='rand_multivariate_student';\ndata("))


def _with_line(line, method=""):
    opt = f",posterior_sampling_method='{method}'" if method else ""
    return lambda s: s.replace("data(", line + "\ndata(").replace(
        "estimation(mode_compute=0,mh_replic=0,nograph,smoother", f"estimation(mode_compute=4,mh_replic=20,mh_nblocks=1,nodiagnostic,nograph{opt}")


def test_posterior_sampler_fields_without_effect_or_not_supported(tmp_path):
    """The fields that change the draws are compared with Dynare in tests/data/review/sampler_fields."""
    P = "options_.posterior_sampler_options."
    _, msgs, _ = run(tmp_path, "estimation/data_xls", _with_line(P + "slice.initial_step_size=0.3; " + P + "rwmh.typo=1;"))
    assert sum("has no effect: the sampler is random_walk_metropolis_hastings" in m for m in msgs) == 1
    assert sum("rwmh.typo has no effect: Dynare 7.2 does not read it" in m for m in msgs) == 1
    with pytest.raises(Exception, match="mh_blck"):
        run(tmp_path, "estimation/data_xls", _with_line(P + "slice.use_prior_draws.status=true;", "slice"))
    with pytest.raises(Exception, match="not supported"):
        run(tmp_path, "estimation/data_xls", _with_line(P + "slice.WR=[1;1];", "slice"))
