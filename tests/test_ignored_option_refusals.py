# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Estimation options that change what Dynare computes are refused, not silently ignored."""
import shutil
from pathlib import Path

import pytest

import pydyn
from pydyn import ResultsError

REF = Path(__file__).resolve().parent.parent / "reference" / "oo"


def test_estimate_initial_states_endogenous_prior_refuses_what_never_ends_in_dynare(tmp_path):
    """estimate_initial_states_endogenous_prior is ported with loglinear, trends, missing observations, several chains and the rest
    (tests/test_initial_states_eis.py); use_prior_draws never finds a valid prior draw in Dynare 7.2 and is refused with that reason."""
    shutil.copy(REF / "est_conv.mod", tmp_path / "e.mod")
    for f in REF.glob("est_conv*"):
        if f.suffix not in (".mod", ".mat"):
            shutil.copy(f, tmp_path)
    src = (tmp_path / "e.mod").read_text()
    src = src.replace("mode_compute=0,", "mode_compute=0,estimate_initial_states_endogenous_prior,posterior_sampling_method='slice',"
                      "posterior_sampler_options=('use_prior_draws',1),", 1)
    (tmp_path / "e.mod").write_text(src)
    with pytest.raises((ResultsError, NotImplementedError), match="never finds a valid prior draw"):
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


MY_MINIMIZER = """function [opt_par_values,fval,exitflag,output]=myopt(objective_function_handle,start_par_value,varargin)
H0 = 1e-4*eye(length(start_par_value),length(start_par_value));
[fval,opt_par_values,grad,hessian_mat,output.iterations,output.funcCount,exitflag,output.message] = ...
    csminwel1(objective_function_handle, start_par_value, H0, [], 1e-7, 1000, 2, 1e-6, 0, 0, varargin{:});
end
"""


def _est_mod(tmp_path, mc):
    shutil.copy(REF / "est_conv.mod", tmp_path / "e.mod")
    shutil.copy(REF / "fsdat_simul.m", tmp_path / "fsdat_simul.m")
    src = (tmp_path / "e.mod").read_text()
    i = src.index("estimation(order=1")
    src = src[:i] + ("estimation(order=1,datafile=fsdat_simul,nobs=150,first_obs=3,loglinear,mode_compute=%s,mh_replic=0,"
                     "silent_optimizer,nograph,nodiagnostic) gp_obs;\n" % mc)
    (tmp_path / "e.mod").write_text(src)
    return tmp_path / "e.mod"


def test_mode_compute_user_function_calls_csminwel1(tmp_path):
    """fs2000_w: mode_compute=<function>: dynare_minimize_objective.m feval's the m-file with the objective handle; its call of
    csminwel1 is Dynare's csminwel, so the mode is that of mode_compute=4 (same defaults, same Octave stream)."""
    import numpy as np
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    ref = pydyn.dynare(_est_mod(a, "4"))
    (b / "myopt.m").write_text(MY_MINIMIZER)
    got = pydyn.dynare(_est_mod(b, "myopt"))
    np.testing.assert_array_equal(np.ravel(got.oo_["posterior"]["optimization"]["mode"]),
                                  np.ravel(ref.oo_["posterior"]["optimization"]["mode"]))


def test_mode_compute_unknown_function_is_refused(tmp_path):
    with pytest.raises(ResultsError, match="No minimizer with the provided name"):
        pydyn.dynare(_est_mod(tmp_path, "nosuchfunction"))


def test_mode_compute_python_callable(tmp_path):
    """A Python callable for Estimation.mode(mode_compute=...): (objective, x0) -> (x, fval, exitflag, output)."""
    import numpy as np
    from pydyn.estimation import Estimation
    from pydyn.estimation import csminwel
    res = pydyn.dynare(_est_mod(tmp_path, "4"))
    est = res._est_ctx["est"]
    seen = {}

    def mine(obj, x0):
        r = csminwel(obj, x0, crit=1e-7)
        seen["n"] = r["fcount"]
        return r["x"], r["f"], r["retcode"] * 0 + 1, {"iterations": r["iterations"], "message": r["message"]}
    m = est.mode(mode_compute=mine, compute_hessian=False)
    np.testing.assert_allclose(m.x, res._est_ctx["mode"].x, rtol=1e-9)
    assert seen["n"] > 10
