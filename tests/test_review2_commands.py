"""Faults found by the second review in commands, MATLAB lines and dseries. Numbers marked Octave are from Dynare 7.2."""

import warnings

import numpy as np
import pytest

import pydyn

_AR = """var x yo pio;
varexo ex ep;
parameters rho kap;
rho=0.7; kap=0.2;
model(linear);
x=rho*x(-1)+ex;
yo=x;
pio=0.5*pio(-1)+kap*x+ep;
end;
shocks; var ex; stderr 0.5; var ep; stderr 0.3; end;
"""


def _write_data(path, n, gaps=()):
    rows, y, p = ["dates,yo,pio"], 0.0, 0.0
    for i in range(n):
        y = 0.7 * y + 0.5 * np.sin(1.7 * i + 0.3)
        p = 0.5 * p + 0.2 * y + 0.3 * np.cos(2.3 * i)
        rows.append(f"{1990 + i // 4}Q{i % 4 + 1},{'NaN' if i in gaps else f'{y:.6f}'},{p:.6f}")
    path.write_text("\n".join(rows) + "\n")


def _run(tmp_path, text, **kw):
    (tmp_path / "m.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, **kw)


@pytest.mark.parametrize("replicate", [False, True])
def test_second_data_command_starts_a_new_sample(tmp_path, replicate):
    _write_data(tmp_path / "a.csv", 60)
    _write_data(tmp_path / "b.csv", 60, gaps=(7, 20))
    est = "estimation(mode_compute=0,mh_replic=0,smoother,consider_all_endogenous,nograph);\n"
    r = _run(tmp_path, _AR + """estimated_params; rho, 0.6, beta_pdf, 0.5, 0.2; stderr ex, 0.5, inv_gamma_pdf, 0.5, inf; end;
varobs yo pio;
data(file='a.csv');
""" + est + "x1=oo_.SmoothedVariables.x;\ndata(file='b.csv',first_obs=1991Q1);\n" + est, replicate_dynare_bugs=replicate)
    assert int(np.ravel(r.options_["nobs"])[0]) == 56                            # Octave: 56
    assert np.size(r["x1"]) == 60
    assert np.size(r.oo_["SmoothedVariables"]["x"]) == 56
