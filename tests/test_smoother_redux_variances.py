"""smoother-redux-zero-variances: with ``smoother_redux`` every variance equals that of the smoother over all variables, and those
of one period to the next follow from the states with the rules of the expected regimes."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import results
from test_occbin_kstep_variance import _rules

DATA = Path(__file__).resolve().parent / "data"
FSA, LIN, TWO = DATA / "occbin_smoother_fsa", DATA / "smoother_redux2", DATA / "review" / "deterministic" / "smo_b2"
BUG = "smoother-redux-zero-variances"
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
    if case.startswith("lin-het"):
        with pytest.raises(results.ResultsError, match="heteroskedastic_filter and replicate_dynare_bugs"):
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


def test_silent_without_variances(tmp_path):
    f = tmp_path / "s.mod"
    shutil.copy(FSA / "simdata.mat", tmp_path / "sd.mat")
    f.write_text(_text("zlb").replace(", " + OPT, ", filtered_vars"))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pydyn.dynare(str(f), quiet=True)
    assert not any(BUG in str(w.message) for w in seen)
