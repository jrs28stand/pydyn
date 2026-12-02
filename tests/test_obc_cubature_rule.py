"""The split failure rule for cubature points: per-period limit (``cubature_undecided_period_tolerance``) and whole-run limit
(``cubature_undecided_tolerance``) with a start threshold; partial results on failure; strictness; reporting.  Fast: zlb2 at level 7 (one failing class-(b) point in
most periods: 58 of 13,287 relevant points = 0.44% in 60 periods)."""
import warnings

import numpy as np
import pytest

from pydyn.obc_ho import CubatureFailure, HigherOrderNews, resolve_period_tolerance
from pydyn.obc_regime_ho import HigherOrderRegime
from test_obc_regime_ho import model, shocks

KW = dict(order=2, horizon=20, check_ahead=20, cubature=True, qmc_level=7, regions="all")


def _run(cls=HigherOrderRegime, T=60, **kw):
    extra = dict(obc_formulation="lcp") if cls is HigherOrderNews else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(model("zlb2"), **{**KW, **extra, **kw}).simulate(shocks("zlb2", T=T))


def test_period_tolerance_resolution():
    assert resolve_period_tolerance(0.005, None) == 0.02
    assert resolve_period_tolerance(0.01, None) == 0.04                        # relaxing the run limit relaxes the default period limit
    assert resolve_period_tolerance(0.5, None) < 1.0
    assert resolve_period_tolerance(0.005, 0.1) == 0.1
    assert resolve_period_tolerance(0.0, 0.1) == 0.0                           # whole-run limit 0: strict
    h = HigherOrderRegime(model("zlb2"), **KW)
    assert (h.undecided_tolerance, h.undecided_period_tolerance, h.undecided_min_points) == (0.005, 0.02, 3)
    with pytest.raises(ValueError):
        HigherOrderRegime(model("zlb2"), cubature_undecided_period_tolerance=1.0, **KW)


@pytest.mark.parametrize("cls", [HigherOrderRegime, HigherOrderNews])
def test_run_limit_raises_late_with_partial_results(cls):
    base = _run(cls, cubature_failure_tolerance=0.5)                           # nothing raises: the reference path
    rs = base["run_share"]
    assert 0.004 < rs[-1] < 0.005 and base["run_dropped_bc"][-1] == base["dropped_b"].sum()
    tol = 0.0035                                                               # between the early (0.39%) and ... final share
    with pytest.raises(CubatureFailure) as ei:
        _run(cls, cubature_undecided_tolerance=tol, cubature_undecided_run_start=1000)
    e = ei.value
    assert e.scope == "run" and e.partial is not None and e.period == len(e.partial["with_bound"]) < 60
    first = int(np.flatnonzero((base["run_relevant"] >= 1000) & (base["run_share"] > tol) & (base["run_dropped_bc"] > 3))[0]) + 1
    assert e.period == first                                                   # raised in the first period where the running share exceeds the limit
    for k in ("with_bound", "without_bound", "wedges", "relevant", "dropped_b", "run_share"):
        np.testing.assert_allclose(e.partial[k], base[k][:e.period], rtol=0, atol=1e-12)
    assert "partial" in str(e) and "cubature_undecided_tolerance" in str(e)


def test_run_limit_does_not_trip_on_early_small_denominators():
    # first period: 1 of 255 relevant points is 0.39% -- and 2 of 510 etc.; with a limit of 0.1% and the default start (20,000 relevant points) nothing raises
    # before the end of the run, and the end-of-run test then decides (here: 58 of 13,287 > 0.1%, so it raises in the LAST period, with everything computed)
    with pytest.raises(CubatureFailure) as ei:
        _run(cubature_undecided_tolerance=0.001)
    e = ei.value
    assert e.scope == "run" and e.period == 60 and len(e.partial["with_bound"]) == 60


def test_floor_protects_short_runs():
    r = _run(T=3, cubature_undecided_tolerance=0.001)                          # 3 failed points in 3 periods: within the floor of 3 whatever the share
    assert r["run_dropped_bc"][-1] == 3 and r["run_share"][-1] > 0.001
    with pytest.raises(CubatureFailure):
        _run(T=5, cubature_undecided_tolerance=0.001)                          # 4 points: above the floor and above 0.1%


def test_per_period_limit_and_strictness():
    base = _run(cubature_failure_tolerance=0.5)
    mx = float((base["dropped_b"] / np.maximum(base["relevant"], 1)).max())     # 0.76%: the 2% default per-period limit holds
    assert mx < 0.02
    with pytest.raises(CubatureFailure) as ei:                                 # period limit 0 : strict although the run limit is generous
        _run(cubature_undecided_tolerance=0.5, cubature_undecided_period_tolerance=0.0, T=10)
    assert ei.value.scope == "period" and ei.value.period >= 1 and ei.value.partial is not None
    assert len(ei.value.partial["with_bound"]) == ei.value.period - 1
    with pytest.raises(CubatureFailure) as e2:                                 # run limit 0: strict although the period limit is generous
        _run(cubature_undecided_tolerance=0, cubature_undecided_period_tolerance=0.5, T=10)
    assert e2.value.scope == "period"
    with pytest.raises(CubatureFailure) as e3:                                 # both 0
        _run(cubature_undecided_tolerance=0, cubature_undecided_period_tolerance=0, T=10)
    assert e3.value.period == e2.value.period == ei.value.period
    r = _run(cubature_undecided_tolerance=0.5, cubature_undecided_period_tolerance=0.0, cubature_failure_tolerance=0.5, T=10)   # user tolerance covers all
    assert r["dropped"].sum() > 0
    with pytest.raises(CubatureFailure) as e4:                                 # a per-period limit exceeded: 1 of 126 relevant points (0.79%) with the floor 0
        _run(cubature_undecided_period_tolerance=0.001, cubature_undecided_min_points=0, T=60)
    assert e4.value.scope == "period"


def test_results_and_warning_report_both_limits():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = HigherOrderRegime(model("zlb2"), **KW).simulate(shocks("zlb2", T=60))
    msgs = [str(w.message) for w in rec if "cubature:" in str(w.message)]
    assert len(msgs) == 1
    assert "Whole run" in msgs[0] and "0.5%" in msgs[0] and "largest share in one period" in msgs[0] and "2%" in msgs[0] and "OBC_CUBATURE_FAILURES.md" in msgs[0]
    assert r["run_relevant"].shape == (60,) and r["run_relevant"][-1] == r["relevant"].sum()
    assert r["run_dropped_bc"][-1] == (r["dropped_b"] + r["dropped_c"]).sum() and abs(r["run_share"][-1] - 58 / 13287) < 1e-12
