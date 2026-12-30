"""sim1_linear.m with a shock so small that lin_solve.m returns a zero step (registered bug lin-solve-zero-step).
Octave (Dynare 7.2): endo_simul stays at zero and the maximum error is the shock, 1e-9, for stack_solve_algo 0, 2 and 3."""
import warnings

import numpy as np
import pytest

import pydyn

MOD = """var y k; varexo e; parameters r b; r=0.9; b=0.5;
model(linear); y=r*y(-1)+0.1*y(+1)*b+e; k=0.8*k(-1)+y; end;
initval; y=0; k=0; end; steady;
shocks; var e; periods 1; values %s; end;
perfect_foresight_setup(periods=30);
perfect_foresight_solver(stack_solve_algo=%d);
"""


def path(tmp_path, value, algo, **kw):
    f = tmp_path / ("t%d.mod" % algo)
    f.write_text(MOD % (value, algo))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(pydyn.dynare(str(f), **kw).oo_["endo_simul"])


@pytest.mark.parametrize("algo", [0, 2, 3])
def test_a_tiny_shock_moves_a_linear_model(tmp_path, algo):
    small, large = path(tmp_path, "1e-9", algo), path(tmp_path, "1", algo)
    np.testing.assert_allclose(small * 1e9, large, rtol=1e-9, atol=1e-12)
    assert not path(tmp_path, "1e-9", algo, replicate_dynare_bugs=True).any()
