"""The piecewise Kalman filter in periods without data, after a period whose regime search cycles (occbin_filter.AS_DYNARE,
``pkf_cycle_two_states``; docs/GAPS.md).

tests/data/pkf_gap/octave.npz: Dynare 7.2 under Octave 8.4 on the model of its test occbin/filter/NKM.mod (reference/occest_nkm.mod), simulated
data; only the policy rate is observed in period 76, nothing in periods 77-82.  a0, a1, lik: a copy of missing_observations_kalman_filter.m
that saves them; realtime, updated: oo_.occbin.smoother."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import occbin_filter as of
from pydyn.occbin_estimation import OccbinEstimation

HERE = Path(__file__).resolve().parent
THETA = [100, 2, .5, .8, .8, .8, .005, .005, .002]
LAST, GAP = 75, slice(76, 82)            # 0-based: the last period with data before the gap; the gap


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("pkf_gap")
    shutil.copy(HERE.parent / "reference" / "occest_nkm.mod", d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(d / "occest_nkm.mod"))


@pytest.fixture(scope="module")
def ref():
    return np.load(HERE / "data" / "pkf_gap" / "octave.npz")


@pytest.fixture(params=["compiled", "compiled exact", "numpy"])
def path(request, monkeypatch):
    monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", str(int(request.param != "numpy")))
    monkeypatch.setenv("PYDYN_REGROUP", str(int(request.param == "compiled")))


@pytest.fixture
def corrected(monkeypatch):
    monkeypatch.setattr(of, "AS_DYNARE", of.AS_DYNARE - {"pkf_cycle_two_states"})


def estimation(model, data, **occbin):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OccbinEstimation(model, data=data, nobs=len(data), first_obs=1, mode_compute=0, mh_replic=0, occbin=occbin)


def spells(regimes):
    return [r[0][1][-1] - 1 for r in regimes]


def without_shocks(res, t, periods):
    """The path of the filter's states from the filtered state of period t (0-based) if no shock arrives."""
    ob, r = res.occbin, res.context.r
    init = np.zeros(ob.n)
    init[r] = res.a0[:, t]
    sim = ob.simulate(np.zeros((1, ob.n_exo)), init=init, periods=periods, maxit=50)
    return (sim.piecewise[:periods, r] - ob.ys[r]).T, sim


def test_default_is_dynare(model, ref, path):
    res = estimation(model, ref["data"]).run_filter(THETA)
    assert np.allclose(res.lik, ref["lik"], rtol=0, atol=1e-8)
    assert np.allclose(res.a0, ref["a0"], rtol=0, atol=1e-10) and np.allclose(res.a1[:, :120], ref["a1"], rtol=0, atol=1e-10)
    assert spells(res.regimes) == ref["spell"].tolist()
    assert spells(res.regimes)[74:83] == [6, 7, 3, 5, 1, 3, 0, 1, 0]
    assert np.abs(res.a0[:, GAP] - without_shocks(res, LAST, 6)[0]).max() > .01      # not the path that the filter's own state implies


def test_corrected_gap(model, ref, path, corrected):
    res = estimation(model, ref["data"]).run_filter(THETA)
    assert spells(res.regimes)[74:83] == [6, 7, 3, 2, 1, 0, 0, 0, 0]
    mean, sim = without_shocks(res, LAST, 7)
    assert np.abs(res.a0[:, GAP] - mean[:, :6]).max() < 1e-12
    # the first period with data after the gap: its likelihood from the state before the gap, carried over the gap in one go
    ctx, P = res.context, res.P0[LAST]
    for rule in range(7):
        T, R, C = ctx.rule(ctx.ob.rules(sim_indicator(sim, rule), ctx.ob.tmax(sim_indicator(sim, rule)))[0]) if sim_indicator(sim, rule).any() \
            else (ctx.T0, ctx.R0, 0)
        P = T @ P @ T.T + R @ ctx.Q @ R.T
    v = (ref["data"][82] - ctx.ob.ys[[model.endo_names.index(x) for x in ("yg", "inom", "pi")]]) - ctx.Z @ mean[:, 6]
    F = ctx.Z @ P @ ctx.Z.T + ctx.H
    assert spells(res.regimes)[82] == 0
    assert np.isclose(res.lik[82], .5 * (np.linalg.slogdet(F)[1] + v @ np.linalg.solve(F, v) + 3 * np.log(2 * np.pi)), rtol=1e-9)


def sim_indicator(sim, shift):
    """Binding indicator from period 1 + shift on, of the regime found in period 1."""
    regime, start = sim.regime_history[0][0]
    ind = of.backward_map_regime(regime, start)[shift:]
    return np.append(ind, False)[:, None]


def test_flag_keeps_dynare(model, ref, path, corrected, monkeypatch):
    monkeypatch.setattr(model, "_replicate_dynare_bugs", True, raising=False)
    res = estimation(model, ref["data"]).run_filter(THETA)
    assert np.isclose(res.LIK, ref["lik"].sum(), rtol=0, atol=1e-7)


def test_same_bits_without_a_cycle(model, ref, path, monkeypatch):
    data = ref["data"][:75].copy()                      # no search cycles before period 76
    data[40:43] = np.nan
    data[50:55, [0, 2]] = np.nan
    out = []
    for keys in (of.AS_DYNARE, set()):
        monkeypatch.setattr(of, "AS_DYNARE", keys)
        out.append(estimation(model, data).run_filter(THETA))
    a, b = out
    assert a.regimes == b.regimes and all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("lik", "a0", "a1", "P0", "P1", "v", "TT"))


def test_periodic_solution_off_finds_the_period(model, ref):
    """What a user can do today: with filter.periodic_solution = false the filter stops where a search cycles."""
    with pytest.raises(Exception, match="failed in period 76"):
        estimation(model, ref["data"], **{"filter.periodic_solution": False}).run_filter(THETA)


def test_smoother(model, ref, monkeypatch):
    order = [ref["names"].tolist().index(v) for v in model.endo_names]
    sm = estimation(model, ref["data"]).smoother(THETA)
    assert np.allclose(sm.updated + sm.ys, ref["updated"][:, order], rtol=0, atol=1e-9)
    assert spells(sm.realtime_regime_history)[:120] == ref["realtime"][:120].tolist()
    monkeypatch.setattr(of, "AS_DYNARE", of.AS_DYNARE - {"pkf_cycle_two_states"})
    sm = estimation(model, ref["data"]).smoother(THETA)
    assert spells(sm.realtime_regime_history)[74:83] == [6, 7, 3, 2, 1, 0, 0, 0, 0]
