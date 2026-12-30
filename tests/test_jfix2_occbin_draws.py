"""prior_posterior_statistics_core.m's retries of an OccBin smoother draw that fails (smoothed_state_uncertainty): the same sequence
of initial states and draws as Dynare 7.2 under Octave 8.4.  The failures are made here, as in the Octave run (a wrapper of
occbin.DSGE_smoother): the calls from a known initial state number 1, 4, 5, 8 and 9 fail.  The retry from the smoothed mean gives the
states without their steady state (w: 0.0034 instead of about 4), and after it succeeds Dynare draws again
(occbin-mean-retry-without-steady-state: pydyn by default adds the steady state)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import results_est

DATA = Path(__file__).resolve().parent / "data" / "jfix2_draws"
FAIL = {1, 4, 5, 8, 9, 10}


def draws(tmp_path, monkeypatch, replicate):
    """``(res, calls, warnings)``: the initial states (levels) of the smoother calls from a known state."""
    for f in ("simdata.mat", "m.mod"):
        shutil.copy(DATA / f, tmp_path)
    calls, steady = [], []
    original = results_est.EstimationMixin._posterior_occbin_draw

    def wrapped(self, run, est):
        def run2(**kw):
            res = run(**kw)
            if "_occbin_initial_state" in kw:
                calls.append(np.asarray(kw["_occbin_initial_state"], float) + np.asarray(res.occbin.ys, float))
                steady.append(np.asarray(res.occbin.ys, float))
                if len(calls) in FAIL:
                    res.occbin.error_flag = 321
            return res
        return original(self, run2, est)

    monkeypatch.setattr(results_est.EstimationMixin, "_posterior_occbin_draw", wrapped)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, octave_exact=True, replicate_dynare_bugs=replicate)
    return res, np.array(calls), np.array(steady), [x for x in w if "occbin-mean-retry-without-steady-state" in str(x.message)]


def test_retries_are_dynares(tmp_path, monkeypatch):
    res, calls, _, warned = draws(tmp_path, monkeypatch, True)
    assert len(warned) == 1
    ref = np.load(DATA / "octave.npz")
    log = ref["log"][:, 1:]
    assert len(calls) == len(log)
    np.testing.assert_allclose(calls, log, rtol=1e-6, atol=1e-9)
    for key in ref.files:
        if key == "log":
            continue
        value = res.oo_
        for part in key.split("."):
            value = value[part]
        np.testing.assert_allclose(np.squeeze(np.asarray(value, float)), np.squeeze(ref[key]), rtol=1e-6, atol=1e-9, err_msg=key)


def test_corrected_retry_adds_the_steady_state(tmp_path, monkeypatch):
    res, calls, ys, warned = draws(tmp_path, monkeypatch, False)
    assert len(warned) == 1
    ref = np.load(DATA / "octave.npz")
    log = ref["log"][:, 1:]
    assert len(calls) == len(log)
    diff = calls - log
    retries = np.flatnonzero(np.abs(diff).max(axis=1) > 1e-5)
    assert retries.size                                      # only the retries from the mean differ, by the steady state
    np.testing.assert_allclose(diff[retries], ys[retries] * (np.abs(diff[retries]) > 1e-5), rtol=1e-6, atol=1e-5)
    assert np.abs(diff[retries]).max() == pytest.approx(4.0)
