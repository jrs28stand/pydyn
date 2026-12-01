"""horizon_too_short at higher order when the bound binds in the long run (docs/OBC_CUBATURE_FAILURES.md; December 2026 soak, part D, NKM):
the error says where the bound stands at the end of the expected path, at the risky mean and at the steady state.  Found by moving ``inomlb`` of
Dynare's NKM estimation example to the steady-state rate minus a given gap (soak/repro/nkm_o2_inomlb_scan.py)."""
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.obc import OBCError
from pydyn.obc_ho import HigherOrderNews

REF = Path(os.environ.get("PYDYN_REF", str(Path(__file__).resolve().parent.parent / "reference")))


@pytest.fixture(scope="module")
def nkm(tmp_path_factory):
    d = tmp_path_factory.mktemp("nkm_lr")
    shutil.copy(REF / "occest_nkm.mod", d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(d / "occest_nkm.mod", extra_args=("output=second",)))
    sd = np.sqrt(np.diag(np.array(m.Sigma_e, float)))
    S = np.random.default_rng(1).standard_normal((12, m.n_exo)) * sd
    return m, S


def _params(m, gap):
    """Base calibration with inomlb = (steady-state notional rate) - gap, so that inomnot - inomlb = gap at the deterministic steady state."""
    p = np.array(m.params, float)
    ss = HigherOrderNews(m, params=p, order=1).ob.ys[list(m.endo_names).index("inomnot")]
    p[m._ip["inomlb"]] = ss - gap
    return p


def _fail(m, p, S, order, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(OBCError) as e:
            HigherOrderNews(m, params=p, order=order, **kw).simulate(S)
    return e.value


def test_bound_above_steady_state_says_long_run(nkm):
    m, S = nkm
    p = _params(m, -0.005)                                                       # the bound binds at the deterministic steady state
    for order in (1, 2):
        err = _fail(m, p, S, order)
        assert err.status == "horizon_too_short" and err.period == 1
        zlb = err.long_run[0]
        assert zlb["name"] == "zlb" and zlb["steady_state"][0] and zlb["path_end"][0] and zlb["risky_mean"][0]
        assert zlb["steady_state"][1] == pytest.approx(-0.005, abs=1e-9)
        assert "Long-run check" in str(err) and "no finite horizon" in str(err) and "binds at the deterministic steady state already" in str(err)
    err = _fail(m, p, S, 2, horizon=160, check_ahead=160)                         # a longer horizon does not cure it
    assert err.status == "horizon_too_short"


def test_order_two_risky_mean_pushes_the_bound_on(nkm):
    m, S = nkm
    p = _params(m, 0.0001)                                                       # 1 bp of slack at the steady state
    HigherOrderNews(m, params=p, order=1).simulate(S)                              # order 1: fine
    err = _fail(m, p, S, 2)
    z = err.long_run[0]
    assert not z["steady_state"][0] and z["steady_state"][1] == pytest.approx(0.0001, abs=1e-9)
    assert z["risky_mean"][0] and z["risky_mean"][1] < 0 and z["path_end"][0]      # the second-order constant lowers the notional rate by about 3 bp
    assert "risky mean differs from the steady state" in str(err)


def test_no_note_when_the_path_leaves_the_bound(nkm):
    m, S = nkm
    p = _params(m, 0.008)
    HigherOrderNews(m, params=p, order=2).simulate(S)                              # runs
    e = HigherOrderNews(m, params=p, order=2, horizon=1, check_ahead=1)            # a horizon too short for the shocks, not for the long run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            e.simulate(S * 40)
        except OBCError as err:
            assert "Long-run check" not in str(err)
            assert not any(r["steady_state"][0] or r["risky_mean"][0] for r in err.long_run)
            return
    raise AssertionError("expected a horizon_too_short failure")
