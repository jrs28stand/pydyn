"""Estimated initial states with the slice sampler's multimodal rotated directions (``mode_files``) and its ``maximize``
options, and ``maximize`` without them, against Dynare 7.2 under Octave 8.4 (tests/data/init_states_rare)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat, savemat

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


def test_refused(tmp_path):
    text = (DATA / "base.mod").read_text().replace("estimate_initial_states_endogenous_prior);",
                                                   "estimate_initial_states_endogenous_prior,posterior_sampler_options=("
                                                   "'maximize',1));")
    with pytest.raises(Exception, match="mode_compute"):
        run(tmp_path, "e", text)


@pytest.mark.parametrize("modes", ["modes2", "modes3", "modes7"])
def test_rotated_state_draws_with_modes(tmp_path, modes):
    """slice-modes-rotated-initial-states: Dynare stops (one, two and six lines between modes; two directions of the states);
    pydyn draws the states along their own directions, and with replicate_dynare_bugs it stops as well."""
    m = loadmat(DATA / "modes3.mat")
    x = m["xparams"]
    extra = [x[:, 0] * (1 + 1e-3 * np.random.default_rng(1 + k).standard_normal(x.shape[0])) for k in range(4)]
    savemat(tmp_path / "modes7.mat", {**{k: v for k, v in m.items() if not k.startswith("__")},
                                      "xparams": np.column_stack([x, *extra])})
    text = (DATA / "mm2.mod").read_text().replace("'mode_files','modes2.mat'",
                                                  f"'mode_files','{modes}.mat','draw_init_state_with_rotated_slice',1")
    with pytest.raises(Exception, match="nvx"):
        run(tmp_path, "rep", text)
    (tmp_path / "new.mod").write_text(text)
    (tmp_path / "fsdat_simul.m").unlink()                       # written by the first run's datatomfile
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for exact in (True, False):
            (tmp_path / "fsdat_simul.m").unlink(missing_ok=True)
            res = pydyn.dynare(str(tmp_path / "new.mod"), quiet=True, octave_exact=exact)
            assert np.isfinite(res.oo_["posterior_mean"]["parameters"]["alp"])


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
