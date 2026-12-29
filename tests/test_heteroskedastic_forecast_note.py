"""estimation(heteroskedastic_filter, forecast=): the note that the forecast uses the standard deviations of the shocks block."""
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.heteroskedastic import HeteroskedasticForecastNote

MOD = """var y; varexo e; parameters rho; rho = 0.7;
model; y = rho*y(-1) + e; end;
steady_state_model; y = 0; end;
shocks; var e; stderr %s; end;
varobs y;
heteroskedastic_shocks; var e; periods %s; %s; end;
estimated_params; rho, 0.7, , , beta_pdf, 0.7, 0.1; end;
estimation(datafile=dd, mode_compute=4, mh_replic=0, nograph, heteroskedastic_filter%s) y;
"""


def _run(tmp_path, *args):
    r, y = np.random.default_rng(1), [0.0]
    for t in range(40):
        y.append(0.7 * y[-1] + (0.01 if t < 20 else 0.002) * r.standard_normal())
    (tmp_path / "dd.m").write_text("y = [" + " ".join("%.15g" % v for v in y[1:]) + "]';\n")
    (tmp_path / "m.mod").write_text(MOD % args)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True)
    return res, [str(x.message) for x in w if issubclass(x.category, HeteroskedasticForecastNote)]


@pytest.mark.parametrize("args, noted, sd", [
    (("0.01", "21:40", "values 0.002", ", forecast=4"), True, 0.01),          # back to 0.01 beyond the sample
    (("0.01", "21:40", "scales 0.2", ", forecast=4"), True, 0.01),
    (("0.002", "1:20", "values 0.01", ", forecast=4"), False, 0.002),         # the way round that keeps the last value
    (("0.01", "21:40", "values 0.002", ""), False, None)])
def test_note(tmp_path, args, noted, sd):
    res, notes = _run(tmp_path, *args)
    assert len(notes) == int(noted)
    if noted:
        assert "e 0.01 in the forecast, 0.002 in the last period" in notes[0]
    if sd is not None:
        f = res.oo_["forecast"]
        width = np.ravel(f["HPDsup"]["y"])[0] - np.ravel(f["HPDinf"]["y"])[0]
        assert width == pytest.approx(2 * 1.6448536269514722 * sd, rel=1e-6)
