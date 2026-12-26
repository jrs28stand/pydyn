"""Estimated initial states with the slice sampler's multimodal rotated directions (``mode_files``) and its ``maximize``
options, and ``maximize`` without them, against Dynare 7.2 under Octave 8.4 (tests/data/init_states_rare)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "init_states_rare"
FS2000 = Path(__file__).resolve().parent / "data" / "init_states" / "fs2000.inc"
pytestmark = [pytest.mark.octave_exact, pytest.mark.filterwarnings("ignore")]


def run(tmp_path, name, text=None):
    for f in (FS2000, DATA / "modes2.mat", DATA / "modes3.mat"):
        shutil.copy(f, tmp_path)
    (tmp_path / f"{name}.mod").write_text(text or (DATA / f"{name}.mod").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True, octave_exact=True, replicate_dynare_bugs=True)


@pytest.mark.parametrize("case", ["mm2", "mm3", "mx", "mx0", "mxb", "mx05"])
def test_draws_match_dynare(tmp_path, case):
    res = run(tmp_path, case)
    ref = np.load(DATA / "octave.npz")
    keys = [k for k in ref.files if k.startswith(case + "/")]
    assert keys
    for key in keys:
        value = res.oo_
        for part in key.split("/")[1].split("."):
            value = value[part]
        np.testing.assert_allclose(float(np.squeeze(value)), float(ref[key]), rtol=1e-8, atol=1e-12, err_msg=key)


@pytest.mark.parametrize("options, match", [
    ("'maximize',1", "mode_compute"),
    ("'mode_files','modes2.mat','draw_init_state_with_rotated_slice',1,'draw_init_state_from_smoother',0", "with modes"),
])
def test_refused(tmp_path, options, match):
    text = (DATA / "base.mod").read_text().replace("estimate_initial_states_endogenous_prior);",
                                                   "estimate_initial_states_endogenous_prior,posterior_sampler_options=("
                                                   + options + "));")
    with pytest.raises(Exception, match=match):
        run(tmp_path, "e", text)


def test_prior_restrictions_with_estimated_initial_states(tmp_path):
    """dsge_likelihood.m subtracts the restriction's value from the objective after the initial states' endogenous prior."""
    from pydyn import estimation
    data = DATA.parent / "init_states"
    for f in ("fs2000.inc", "fs2000_estimate_initial_states.mod", "fsdat_simul.m"):
        shutil.copy(data / f, tmp_path / f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pydyn.Model(pydyn.run_preprocessor(tmp_path / "fs2000_estimate_initial_states.mod"))
        est = estimation.Estimation(model, estimate_initial_states_endogenous_prior=True, posterior_sampling_method="slice",
                                    datafile=str(tmp_path / "fsdat_simul"))
    x = np.load(data / "step2_octave.npz")["PTS"][0]
    plain = est.log_posterior(x)
    est.prior_restrictions = lambda theta: -2.5
    assert est.log_posterior(x) == plain + -2.5
