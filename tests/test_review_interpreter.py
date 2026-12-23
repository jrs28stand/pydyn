"""Findings of the December 2026 review that the .mod cases of tests/test_review_cases.py cannot hold."""
import os

import pytest

import pydyn

needs_pp = pytest.mark.skipif(not os.environ.get("DYNARE_PREPROCESSOR"), reason="DYNARE_PREPROCESSOR not set")

MOD = """var x y; varexo e u; parameters r; r=0.5;
model(linear);
[name='xx'] x=r*x(-1)+e;
[name='yy'] y=x+u;
end;
shocks; var e; stderr 1; var u; stderr 1; end;
stoch_simul(order=1, irf=0, noprint, nograph);
"""


@needs_pp
@pytest.mark.parametrize("options,endo", [(("exclude_eqs=yy",), ["x"]), (("include_eqs=xx", "nostrict"), ["x"]),
                                          (("stochastic",), ["x", "y"])])
def test_preprocessor_command_line_options(tmp_path, options, endo):
    (tmp_path / "m.mod").write_text(MOD)
    assert list(pydyn.dynare(tmp_path / "m.mod", *options).M_["endo_names"].items) == endo
