"""Settings that did nothing without a word: method_of_moments, the particle filter for the bound, partial information and estimated
initial states. Each is now honoured, refused as Dynare refuses it, or said."""
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.results import ResultsError

MOM = """var y x; varexo e u; parameters rho a; rho=0.8; a=0.5;
model; y=rho*y(-1)+e; x=a*y+0.3*x(-1)+u; end;
steady_state_model; y=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.05; end;
varobs y x;
{block}
estimated_params; rho, 0.7, 0.01, 0.99{p1}; a, 0.4, 0, 2{p2}; end;
{pre}
method_of_moments(mom_method={method}, mode_compute=4{data}{opt});
"""
MOMENTS = "matched_moments; y*y; x*x; y*x; y*y(-1); x*x(-1); end;"
IRFS = "matched_irfs; var y; varexo e; periods 1 2 3; values 0.1 0.07 0.05; var x; varexo e; periods 1 2 3; values 0.05 0.06 0.05; end;"
PRIORS = (", beta_pdf, 0.7, 0.1", ", normal_pdf, 0.4, 0.3")


def mom(tmp_path, method, pre="", opt="", priors=False):
    """(the run, the messages about things that have no effect)"""
    r, y, x, Y, X = np.random.default_rng(3), 0.0, 0.0, [], []
    for _ in range(120):
        y = 0.8 * y + 0.1 * r.normal()
        x = 0.5 * y + 0.3 * x + 0.05 * r.normal()
        Y.append(y), X.append(x)
    from scipy.io import savemat
    savemat(tmp_path / "d.mat", dict(y=np.array(Y)[:, None], x=np.array(X)[:, None]))
    irf = method == "irf_matching"
    p1, p2 = PRIORS if priors else ("", "")
    (tmp_path / "m.mod").write_text(MOM.format(block=IRFS if irf else MOMENTS, data="" if irf else ", datafile=d", method=method,
                                               pre=pre, opt=opt, p1=p1, p2=p2))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True)
    return out, [str(w.message) for w in seen if "no effect" in str(w.message) or "does not use" in str(w.message)]


@pytest.mark.parametrize("method", ["gmm", "smm", "irf_matching"])
def test_observation_trends_stop_method_of_moments(tmp_path, method):
    # default_option_mom_values.m: isfield(options_,'trend_coeffs'); Octave 8.4 stops with this text
    with pytest.raises(ResultsError, match=f"{method.upper()} does not allow for trend in data"):
        mom(tmp_path, method, pre="observation_trends; y(0.1); end;")


@pytest.mark.parametrize("method, opt, names", [
    ("gmm", ", burnin=100, seed=5, drop=10, bartlett_kernel_lag=4", "method_of_moments(burnin, drop, seed)"),
    ("smm", ", burnin=100, relative_irf, logdata", "method_of_moments(relative_irf)"),
    ("irf_matching", ", weighting_matrix_scaling_factor=10, first_obs=20, replic=5", "method_of_moments(first_obs, weighting_matrix_scaling_factor)"),
    ("gmm", ", mh_nblocks=2, load_mh_file", "method_of_moments(load_mh_file, mh_nblocks): no effect in Dynare 7.2 or in pydyn: there are no priors"),
])
def test_options_of_another_estimator_are_said(tmp_path, method, opt, names):
    with_opt, said = mom(tmp_path, method, opt=opt)
    assert any(t.startswith(names) for t in said), said


def test_messages_leave_the_numbers_and_a_plain_run_is_quiet(tmp_path):
    plain, said = mom(tmp_path, "gmm")
    assert said == []
    other, said = mom(tmp_path, "gmm", pre="filter_initial_state; y(0)=1; end;\nhistval; y(0)=1; end;", opt=", seed=5, simulation_multiple=3")
    assert any(t.startswith("method_of_moments(seed, simulation_multiple)") for t in said)
    assert any("these blocks" in t and "filter_initial_state, histval" in t for t in said), said
    assert np.array_equal(plain.oo_["mom"]["gmm_mode"]["parameters"]["rho"], other.oo_["mom"]["gmm_mode"]["parameters"]["rho"])


def test_sampler_options_without_sampling(tmp_path):
    _, said = mom(tmp_path, "irf_matching", opt=", mh_nblocks=2, mh_drop=0.3", priors=True)
    assert said == ["method_of_moments(mh_drop, mh_nblocks): no effect in Dynare 7.2 or in pydyn: there is no posterior sampling (mh_replic=0)"]


def test_partial_information_names_drop_and_replic(tmp_path):
    (tmp_path / "p.mod").write_text("var y z; varexo e; parameters b; b=0.9; model(linear); y=b*y(+1)+z; z=0.5*z(-1)+e; end;\n"
                                    "shocks; var e; stderr 1; end; varobs y;\n"
                                    "stoch_simul(partial_information, irf=4, drop=10, replic=10, nograph);\n")
    with pytest.warns(UserWarning, match="does not use the options drop, replic with partial_information"):
        pydyn.dynare(str(tmp_path / "p.mod"), quiet=True, nosave=True)
