# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``pydyn.perfect_foresight(model)`` replays the file with the parameters, and the options set by MATLAB lines, that each command saw:
the same paths as ``pydyn.dynare()``, which tests/test_review_cases.py compares with Dynare."""
import warnings

import numpy as np
import pytest

import pydyn

RAM = """var c k; varexo x; parameters alph delt bet aa;
alph=.5; delt=.02; bet=.05; aa=.5;
model;
c+k=aa*x*k(-1)^alph+(1-delt)*k(-1);
1/c=(1/(1+bet))*(aa*alph*x(+1)*k^(alph-1)+1-delt)/c(+1);
end;
initval; x=1; k=12; c=1.5; end;
steady;
"""
CASES = {
    "param": "endval; x=1; k=12; c=1.5; end;\naa=.55;\nsteady;\nperfect_foresight_setup(periods=30);\nperfect_foresight_solver;\naa=.6;\n",
    "linear": "shocks; var x; periods 1; values 1.2; end;\noptions_.linear_approximation=true;\nperfect_foresight_setup(periods=30);\n"
              "perfect_foresight_solver;\n",
    "endval_steady": "endval; x=1.1; k=11; c=1.4; end;\noptions_.simul.endval_steady=true;\nperfect_foresight_setup(periods=30);\n"
                     "perfect_foresight_solver;\n",
    "learnt": "shocks(learnt_in=2); var x; periods 3; values (2*aa+0.2); end;\naa=.52;\nsteady;\n"
              "perfect_foresight_with_expectation_errors_setup(periods=30);\nperfect_foresight_with_expectation_errors_solver;\n",
}


@pytest.mark.parametrize("case", CASES)
def test_api_equals_dynare_command(case, tmp_path):
    f = tmp_path / f"{case}.mod"
    f.write_text(RAM + CASES[case])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = np.asarray(pydyn.dynare(str(f)).oo_["endo_simul"], float).T
        m = pydyn.Model(pydyn.run_preprocessor(f))
        np.testing.assert_allclose(pydyn.perfect_foresight(m).endo, want, rtol=1e-10, atol=1e-10)


def test_parameters_changed_from_python_hold_throughout(tmp_path):
    f = tmp_path / "user.mod"
    f.write_text(RAM + "shocks; var x; periods 1; values 1.2; end;\nperfect_foresight_setup(periods=30);\nperfect_foresight_solver;\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(f))
        m.params[m._ip["aa"]] = 0.55
        res = pydyn.perfect_foresight(m)
        same = pydyn.perfect_foresight(m, params=m.params.copy())
    assert res.params[m._ip["aa"]] == 0.55
    np.testing.assert_allclose(res.endo, same.endo, rtol=1e-12)
