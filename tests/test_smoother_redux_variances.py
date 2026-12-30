"""smoother-redux-zero-variances and redux-heteroskedastic: with ``smoother_redux`` every variance equals that of the smoother over all variables, and those
of one period to the next follow from the states with the rules of the expected regimes.  tests/data/redux_heteroskedastic: Dynare 7.2
under Octave 8.4 with ``smoother_redux`` and ``heteroskedastic_filter`` (the first 25 periods)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.results import ResultsError
from test_occbin_kstep_variance import _rules

DATA = Path(__file__).resolve().parent / "data"
FSA, LIN, TWO = DATA / "occbin_smoother_fsa", DATA / "smoother_redux2", DATA / "review" / "deterministic" / "smo_b2"
BUG = "smoother-redux-zero-variances"
BUG_HET = "redux-heteroskedastic"
HET_DATA = DATA / "redux_heteroskedastic"
OPT = "filter_step_ahead=[1 2 8], filter_covariance, smoothed_state_uncertainty"
HET = "heteroskedastic_shocks;\nvar e_u; periods 10:20; scales 3;\nend;\nvarobs"
FIELDS = ("Smoother.Variance", "Smoother.State_uncertainty", "Smoother.Init_State_uncertainty", "FilteredVariablesKStepAheadVariances")


def _get(oo, key):
    for part in key.split("."):
        if part not in oo:
            return None
        oo = oo[part]
    return np.asarray(oo, float)


def _text(case):
    if case.startswith("zlb"):                                     # one constraint
        t = (FSA / "v4d.mod").read_text()
        t = t[:t.index("calib_smoother")] + f"calib_smoother(datafile='sd', smoother_redux, {OPT});\n"
        if case != "zlb-het":
            t = t.replace("heteroskedastic_shocks;\nvar e_u; periods 10:20; scales 3;\nend;\n", "")
        else:
            t = t.replace("smoother_redux,", "smoother_redux, heteroskedastic_filter,")
        if case == "zlb-me":
            t = t.replace("var e_r; stderr 0.005;", "var e_r; stderr 0.005; var y; stderr 0.002; var pi; stderr 0.002;").replace(
                "varobs y;", "varobs y pi;")
        if case == "zlb-diffuse":
            t = t.replace("smoother_redux,", "smoother_redux, diffuse_filter,")
        return t
    if case == "two":
        t = (TWO / "smo_b2.mod").read_text()
        return t[:t.index("calib_smoother")] + f"calib_smoother(datafile=smo_b2_data, smoother_redux, {OPT});\n"
    t = (LIN / "lme.mod").read_text()                               # linear: x depends on a lagged state
    t = t[:t.index("options_.smoothed")] + f"calib_smoother(datafile='sd', smoother_redux, {OPT});\n"
    if case.startswith("lin-het"):
        t = t.replace("varobs", HET).replace("smoother_redux,", "smoother_redux, heteroskedastic_filter,")
    if case.endswith("uni"):
        t = t.replace("smoother_redux,", "smoother_redux, kalman_algo=2,")
    return t


def _run(tmp_path, case, redux=True, replicate=False, **kw):
    from scipy.io import loadmat, savemat
    d = {k: v for k, v in loadmat(FSA / "simdata.mat").items() if not k.startswith("__")}
    if "nan" in case or case == "zlb-me":
        for k in ("y", "pi"):
            d[k] = np.array(d[k], float)
        d["y"].flat[[3, 4, 70, 90]] = np.nan
        d["pi"].flat[[4, 50, 90]] = np.nan
    savemat(tmp_path / "sd.mat", d)
    shutil.copy(TWO / "smo_b2_data.csv", tmp_path)
    text = _text(case)
    if not redux:
        text = text.replace("smoother_redux,", "")
    f = tmp_path / f"m{int(redux)}{int(replicate)}.mod"
    f.write_text(text)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(f), quiet=True, replicate_dynare_bugs=replicate, **kw)
    return res.oo_, sum(BUG in str(w.message) for w in seen)


@pytest.mark.parametrize("case", ["zlb", "zlb-nan", "zlb-me", "zlb-het", "zlb-diffuse", "two", "lin", "lin-nan", "lin-uni", "lin-het",
                                  "lin-het-uni"])
def test_equal_to_the_smoother_over_all_variables(tmp_path, case):
    full, silent = _run(tmp_path, case, redux=False)
    new, warned = _run(tmp_path, case)
    assert silent == 0 and warned == 1
    compared = 0
    for key in FIELDS:
        a, b = _get(new, key), _get(full, key)
        assert (a is None) == (b is None), key
        if b is not None:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-15 * max(1.0, np.abs(b).max()), err_msg=key)
            assert np.abs(b).max() > 0
            compared += 1
    assert compared == 4
    for field in ("SmoothedVariables", "UpdatedVariables", "FilteredVariables"):
        for v in full[field].keys():
            np.testing.assert_allclose(np.ravel(new[field][v]), np.ravel(full[field][v]), rtol=0, atol=1e-14, err_msg=field + v)
    if case == "lin-het-uni":                              # correlated measurement errors in the univariate smoother: Dynare stops
        with pytest.raises(ResultsError, match="nonconformant arguments"):
            _run(tmp_path, case, replicate=True)
        return
    old, warned = _run(tmp_path, case, replicate=True)
    assert warned == 1
    zero = [np.any((_get(old, k) == 0) & (np.abs(_get(new, k)) > 1e-12)) for k in FIELDS]
    print(case, "zeros in Dynare:", zero)
    assert all(zero)


def test_one_step_ahead_from_the_states(tmp_path):
    """Period t's update of the observed y, then the rule of the regime expected for t+1 (solved from the model's equations)."""
    oo, _ = _run(tmp_path, "zlb")
    V = _get(oo, "FilteredVariablesKStepAheadVariances")[0]                      # y pi r u inot
    history = oo["occbin"]["smoother"]["realtime_regime_history"].elems
    Q = np.diag([0.01 ** 2, 0.005 ** 2])
    S, s = None, np.ix_([3, 4], [3, 4])                                          # the states u and inot, given the data up to t
    bound = 0
    for t in range(2, 151):
        reg = history[t - 1]
        path = np.zeros(200, bool)
        for k, first in zip(np.ravel(reg["regime"]), np.ravel(reg["regimestart"])):
            path[int(first) - 1:] = bool(k)
        (T0, R0), (T, R) = _rules(path[:60])[:2]
        P = V[:, :, 1] if S is None else T0 @ S @ T0.T + R0 @ Q @ R0.T
        S = np.zeros((5, 5))
        S[s] = (P - np.outer(P[:, 0], P[0]) / P[0, 0])[s]
        np.testing.assert_allclose(V[:, :, t], T @ S @ T.T + R @ Q @ R.T, rtol=1e-8, atol=1e-14)
        bound += path[1]
    assert bound > 10


def _oct(tmp_path, case, replicate):
    shutil.copy(HET_DATA / f"{case}.mod", tmp_path)
    shutil.copy(FSA / "simdata.mat", tmp_path / "sd.mat")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / f"{case}.mod"), quiet=True, replicate_dynare_bugs=replicate)
    return res.oo_, [str(w.message) for w in seen]


@pytest.mark.parametrize("case", ["hme", "hone", "hone2", "hocc1"])
def test_heteroskedastic_replicates_dynare(tmp_path, case):
    """hme: correlated measurement errors; hone: the first period's shocks are not the baseline's; hone2: the univariate smoother;
    hocc1: OccBin (its linear smoother)."""
    old, seen = _oct(tmp_path, case, True)
    new, seen_new = _oct(tmp_path, case, False)
    for s in (seen, seen_new):
        assert sum(BUG_HET in m for m in s) == (0 if case == "hocc1" else 1)
    ref, differ = np.load(HET_DATA / "octave.npz"), 0
    for key in (k for k in ref.files if k.startswith(case + "/")):
        a, b = old, new
        path = key.split("/")[1].split(".")
        if path[0] == "lin":
            a, b, path = a["occbin"]["linear_smoother"], b["occbin"]["linear_smoother"], path[1:]
        for part in path:
            a, b = a[part], b[part]
        cut = (slice(None),) * (ref[key].ndim - 1) + (slice(0, 25),)
        a, b = (np.squeeze(np.asarray(v, float)) for v in (a, b))
        if ref[key].ndim and a.shape != ref[key].shape:
            a, b = a[cut], b[cut]
        np.testing.assert_allclose(a, ref[key], rtol=0, atol=1e-12, err_msg=key)
        differ += not np.allclose(b, ref[key], rtol=0, atol=1e-9)
    assert differ >= 1
    if case != "hocc1":                                   # the variances several steps ahead: zero outside the reduced state
        k = np.asarray(old["FilteredVariablesKStepAheadVariances"])[1, :, :, 40].diagonal()
        assert np.any(k == 0) and np.all(np.asarray(new["FilteredVariablesKStepAheadVariances"])[1, :, :, 40].diagonal() > 0)


@pytest.mark.parametrize("case", ["m1", "m3", "m4"])
def test_updated_values_after_a_period_without_data(tmp_path, case):
    """redux-updated-after-missing-period (periods 1, 6, 7 and 91 have no observation; m3: after a diffuse phase, where the
    univariate smoother runs, which is right; m4: with
    heteroskedastic_filter) against Dynare 7.2 under Octave 8.4, and against the smoother over all variables."""
    bug = "redux-updated-after-missing-period"
    text, out = (HET_DATA / f"{case}.mod").read_text(), {}
    shutil.copy(HET_DATA / "sm.mat", tmp_path)
    for tag, rep in (("old", True), ("new", False), ("full", False)):
        (tmp_path / f"{tag}.mod").write_text(text.replace("smoother_redux,", "") if tag == "full" else text)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            out[tag] = pydyn.dynare(str(tmp_path / f"{tag}.mod"), quiet=True, replicate_dynare_bugs=rep).oo_
        assert sum(bug in str(w.message) for w in seen) == (tag != "full" and case != "m3")
    ref = np.load(HET_DATA / "missing.npz")
    for key in (k for k in ref.files if k.startswith(case + "/")):
        f, v = key.split("/")[1].split(".")
        np.testing.assert_allclose(np.ravel(out["old"][f][v]), ref[key], rtol=0, atol=1e-12, err_msg=key)
    x, y, z = (np.ravel(out[k]["UpdatedVariables"]["x"]) for k in ("old", "new", "full"))
    np.testing.assert_allclose(y[20:], z[20:], rtol=0, atol=1e-13)
    changed = np.flatnonzero(np.abs(x - y) > 1e-9) + 1
    if case == "m3":
        assert changed.size == 0
        return
    assert 92 in changed and set(changed) <= ({2, 8, 92} if case != "m4" else set(range(151)))


def test_silent_without_variances(tmp_path):
    f = tmp_path / "s.mod"
    shutil.copy(FSA / "simdata.mat", tmp_path / "sd.mat")
    f.write_text(_text("zlb").replace(", " + OPT, ", filtered_vars"))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pydyn.dynare(str(f), quiet=True)
    assert not any(BUG in str(w.message) for w in seen)
