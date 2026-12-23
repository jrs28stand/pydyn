"""pydyn.dynare passes Dynare's command-line macro options (-D, -I) to the preprocessor and refuses the others."""
import warnings

import numpy as np
import pytest

import pydyn

MOD = """
@#ifndef RHO
@#define RHO = 0.5
@#endif
var y; varexo e; parameters rho;
rho = @{RHO};
model; y = rho*y(-1) + e; end;
steady_state_model; y = 0; end;
shocks; var e; stderr 1; end;
steady;
"""


def _run(tmp_path, *opts):
    f = tmp_path / "macro_opt.mod"
    f.write_text(MOD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(f, *opts)


def _rho(r):
    return float(np.asarray(r.M_["params"]).ravel()[0])


def test_define_reaches_the_preprocessor(tmp_path):
    assert _rho(_run(tmp_path)) == 0.5
    assert _rho(_run(tmp_path, "-DRHO=0.9")) == 0.9


def test_include_path(tmp_path):
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "rho.mod").write_text("@#define RHO = 0.7\n")
    f = tmp_path / "macro_inc.mod"
    f.write_text('@#include "rho.mod"\n' + MOD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _rho(pydyn.dynare(f, "-I" + str(inc))) == 0.7


@pytest.mark.parametrize("opt", ["noclearall", "-D", "-D=1", "fast", 3])
def test_other_options_refused(tmp_path, opt):
    with pytest.raises(ValueError, match="not supported"):
        _run(tmp_path, opt)
