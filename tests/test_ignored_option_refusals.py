# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Estimation options that change what Dynare computes are refused, not silently ignored."""
import shutil
from pathlib import Path

import pytest

import pydyn
from pydyn import ResultsError

REF = Path(__file__).resolve().parent.parent / "reference" / "oo"


def test_estimate_initial_states_endogenous_prior_is_refused(tmp_path):
    """Dynare adds one estimated initial-state parameter per state variable (prior.mean has 13 entries instead of 9 in
    estimation/slice/fs2000_estimate_initial_states) and runs the slice sampler; pydyn used to ignore the option."""
    shutil.copy(REF / "est_conv.mod", tmp_path / "e.mod")
    for f in REF.glob("est_conv*"):
        if f.suffix not in (".mod", ".mat"):
            shutil.copy(f, tmp_path)
    src = (tmp_path / "e.mod").read_text()
    src = src.replace("mode_compute=0,", "mode_compute=0,estimate_initial_states_endogenous_prior,posterior_sampling_method='slice',", 1)
    (tmp_path / "e.mod").write_text(src)
    with pytest.raises(ResultsError, match="estimate_initial_states_endogenous_prior is not supported"):
        pydyn.dynare(tmp_path / "e.mod")


def test_slice_sampler_without_mode_runs_no_optimiser_and_takes_the_mode_from_the_chain(tmp_path):
    """check_posterior_sampler_options.m: the slice sampler (without slice_initialize_with_mode) sets mode_compute=0 and
    cova_compute=0, starts at the prior mode, and marginal_density.m/fill_mh_mode.m then store the highest-kernel draw as
    oo_.posterior_mode with NaN std (estimation/slice/fs2000_slice_use_prior; pydyn used to run newrat first)."""
    import numpy as np
    shutil.copy(REF / "est_conv.mod", tmp_path / "e.mod")
    shutil.copy(REF / "fsdat_simul.m", tmp_path / "fsdat_simul.m")
    for f in REF.glob("est_conv*"):
        if f.suffix not in (".mod", ".mat"):
            shutil.copy(f, tmp_path)
    src = (tmp_path / "e.mod").read_text()
    i = src.index("estimation(order=1")
    src = src[:i] + ("estimation(order=1,datafile=fsdat_simul,nobs=150,first_obs=3,loglinear,mh_replic=12,mh_nblocks=1,mh_drop=0.5,"
                     "silent_optimizer,nograph,nodiagnostic,posterior_sampling_method='slice') gp_obs;\n")
    (tmp_path / "e.mod").write_text(src)
    res = pydyn.dynare(tmp_path / "e.mod")
    assert res.oo_["posterior"]["optimization"]["mode"].size == 0
    mc = res._est_ctx["mc"]
    k = np.unravel_index(np.argmax(mc.log_posterior), mc.log_posterior.shape)
    names = res._est_ctx["est"].names
    pm = res.oo_["posterior_mode"]
    got = [pm["parameters"][n] for n in names if n in pm["parameters"]]
    exp = [mc.draws[k][j] for j, n in enumerate(names) if n in pm["parameters"]]
    np.testing.assert_array_equal(got, exp)
    assert np.isnan(res.oo_["posterior_std_at_mode"]["parameters"][next(iter(pm["parameters"]))])
