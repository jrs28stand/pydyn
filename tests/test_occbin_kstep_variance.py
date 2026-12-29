"""occbin-k-step-variance-regimes: the k-step-ahead covariances of the OccBin smoother against a calculation of their own.

Each period's expected regimes are those of the real-time filter, and the rules of those regimes are solved here from the model's
equations, A x(+1) + B x + C x(-1) + D e + c = 0, backwards from the rule without the constraint."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "occbin_smoother_fsa"
BUG = "occbin-k-step-variance-regimes"
STEPS = 8


def _rules(binding):
    """T and R of each period of an expected path (``binding``: the constraint per period, slack afterwards); order y pi r u inot."""
    bet, kap, sig, phi, rho = 0.99, 0.1, 1.0, 1.5, 0.7

    def system(bind):
        A, B, C, D = np.zeros((5, 5)), np.zeros((5, 5)), np.zeros((5, 5)), np.zeros((5, 2))
        A[0, [0, 1]] = -1.0, -sig
        B[0, [0, 2]] = 1.0, sig
        A[1, 1] = -bet
        B[1, [1, 0, 3]] = 1.0, -kap, -1.0
        B[2, [4, 1]] = 1.0, -phi
        C[2, 4], D[2, 1] = -0.5, -1.0
        B[3, 3], C[3, 3], D[3, 0] = 1.0, -rho, -1.0
        B[4, 2] = 1.0
        if not bind:
            B[4, 4] = -1.0
        return A, B, C, D

    A, B, C, _ = system(False)
    T = np.zeros((5, 5))
    for _ in range(2000):
        T = -np.linalg.solve(A @ T + B, C)
    out, Tn = [], T
    for bind in binding[::-1]:
        A, B, C, D = system(bind)
        M = A @ Tn + B
        Tn = -np.linalg.solve(M, C)
        out.append((Tn, -np.linalg.solve(M, D)))
    return out[::-1]


def _run(tmp_path, replicate):
    shutil.copy(DATA / "simdata.mat", tmp_path)
    mod = (DATA / "v4d.mod").read_text().replace("smoother_redux, ", "")     # (all the variables, not the restricted set)
    (tmp_path / "v4d.mod").write_text(mod)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / "v4d.mod"), quiet=True, replicate_dynare_bugs=replicate)
    return res.oo_, sum(BUG in str(w.message) for w in seen)


def test_each_step_uses_its_own_periods_rules(tmp_path):
    new, warned = _run(tmp_path, False)
    old, warned_old = _run(tmp_path, True)
    assert warned == 1 and warned_old == 1
    V = np.asarray(new["FilteredVariablesKStepAheadVariances"], float)          # (steps [1 2 8], n, n, T + 8)
    Vd = np.asarray(old["FilteredVariablesKStepAheadVariances"], float)
    history = new["occbin"]["smoother"]["realtime_regime_history"].elems
    Q = np.diag([0.01 ** 2, 0.005 ** 2])
    np.testing.assert_array_equal(V[0], Vd[0])                                   # one step ahead was right
    checked = changed = 0
    for t in range(60, 150):                                                     # 1-based; occbin updates from period 60
        reg = history[t - 1]
        regime, start = np.ravel(reg["regime"]), np.ravel(reg["regimestart"])
        path = np.zeros(200, bool)
        for k, s in enumerate(start):
            path[int(s) - 1:] = bool(regime[k])
        rules = _rules(path[:60])                                                # rules[h]: period t + h
        P = V[0, :, :, t]                                                        # one step ahead: period t + 1
        for h in range(2, STEPS + 1):
            T, R = rules[h]
            P = T @ P @ T.T + R @ Q @ R.T
            if h in (2, 8):
                k = 1 if h == 2 else 2
                np.testing.assert_allclose(V[k, :, :, t + h - 1], P, rtol=1e-8, atol=1e-14)
                changed += not np.allclose(Vd[k, :, :, t + h - 1], P, rtol=1e-6, atol=1e-12)
                checked += 1
    print("checked", checked, "of which Dynare differs", changed)
    assert changed > 0


def test_silence_without_longer_horizons(tmp_path):
    shutil.copy(DATA / "simdata.mat", tmp_path)
    mod = (DATA / "v4d.mod").read_text().replace("filter_step_ahead=[1 2 8]", "filter_step_ahead=[1]")
    (tmp_path / "one.mod").write_text(mod)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pydyn.dynare(str(tmp_path / "one.mod"), quiet=True)
    assert not any(BUG in str(w.message) for w in seen)
