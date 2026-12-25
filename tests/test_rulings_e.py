"""Rulings of group E (25 December 2026): nanmean of a row vector, get_irf without a list, and the number of shocks of the inversion
filter (no Dynare bug: an error in both modes)."""
import contextlib
import io
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.matlab import farr

pytestmark = pytest.mark.filterwarnings("ignore")


def run(tmp_path, text, name="m", **kw):
    (tmp_path / f"{name}.mod").write_text(text)
    with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        res = pydyn.dynare(tmp_path / f"{name}.mod", **kw)
    return res, " ".join(str(x.message) for x in w)


MODEL = "var a b; varexo e eta; model(linear); a = 0.5*a(-1) + e; b = 0.8*b(-1) + eta + 0.3*e; end; shocks; var e; stderr 1; var eta; stderr 2; end;\n"


@pytest.mark.parametrize("replicate", [False, True])
def test_nanmean_of_a_row(tmp_path, replicate):
    text = MODEL + "x = nanmean([1 NaN 3]); y = nanmean([1 NaN 3; 3 4 5]); z = nanmean([1; NaN; 3]); d = demean([1 2 3]);"
    res, said = run(tmp_path, text, replicate_dynare_bugs=replicate)
    assert "nanmean-row-vector" in said
    got = {k: np.asarray(farr(res.vars[k]), float).ravel() for k in "xyzd"}
    assert np.array_equal(got["x"], [1, np.nan, 3] if replicate else [2], equal_nan=True)
    assert np.array_equal(got["d"], [0, 0, 0] if replicate else [-1, 0, 1])
    assert np.array_equal(got["y"], [2, 4, 4]) and np.array_equal(got["z"], [2])
    _, said = run(tmp_path, MODEL + "y = nanmean([1 2; 3 4]); w = nanmean(5); r = nanmean([1 3], 1);", "n", replicate_dynare_bugs=replicate)
    assert "nanmean-row-vector" not in said


def test_get_irf_without_a_list(tmp_path):
    from pydyn.results import ResultsError
    text = MODEL + "stoch_simul(order=1,irf=5,nograph,noprint);\n"
    res, said = run(tmp_path, text + "x = get_irf('eta'); y = get_irf('e');")
    assert "get-irf-without-list" in said
    assert np.allclose(farr(res.vars["x"])[:, -1][1:], 2 * 0.8 ** np.arange(5)) and farr(res.vars["y"]).shape == (6, 2)
    with pytest.raises(ResultsError):
        run(tmp_path, text + "x = get_irf('eta');", "n", replicate_dynare_bugs=True)
    _, said = run(tmp_path, text + "y = get_irf('e');", "f", replicate_dynare_bugs=True)
    assert "get-irf-without-list" not in said                            # the first shock: no difference


IVF = """var y r rnot;
varexo e_y e_r e_z;
parameters a;
a=0.5;
model;
rnot = 0.5*y + e_r;
[name='taylor', relax='ELB'] r = rnot;
[name='taylor', bind='ELB'] r = -0.02;
y = a*y(-1) - 0.2*r + e_y + e_z;
end;
occbin_constraints;
name 'ELB'; bind rnot<-0.02; relax rnot>-0.02;
end;
shocks;
var e_y; stderr .01; var e_r; stderr .01; var e_z; stderr SZ;
end;
steady;
varobs y r;
occbin_setup(smoother_inversion_filter, likelihood_inversion_filter);
MAPPING
"""
SMOOTH = "calib_smoother(datafile=d) y r;\n"
ESTIMATE = "estimated_params; a, 0.5, 0, 0.99; end;\nestimation(datafile=d, mode_compute=0, mh_replic=0, smoother, nograph);\n"
MAP = "options_.occbin.likelihood.IVF_shock_observable_mapping = [1;2];"


def data(tmp_path):
    rng = np.random.default_rng(1)
    np.savetxt(tmp_path / "d.csv", 0.004 * rng.standard_normal((20, 2)), delimiter=",", header="y,r", comments="")


@pytest.mark.parametrize("command", [SMOOTH, ESTIMATE], ids=["calib_smoother", "estimation"])
@pytest.mark.parametrize("replicate", [False, True])
def test_inversion_filter_shocks_and_observables(tmp_path, command, replicate):
    from pydyn.results import ResultsError
    data(tmp_path)
    three = IVF.replace("SZ", ".01")
    for mapping, what in ((MAP, "leaves out e_z"), ("", "1 of these shocks is in excess")):
        with pytest.raises(ResultsError) as err:
            run(tmp_path, three.replace("MAPPING", mapping) + command, replicate_dynare_bugs=replicate)
        msg = str(err.value)
        assert all(s in msg for s in ("3 shocks with a variance (e_y, e_r, e_z)", "2 observed variables (y, r)", what,
                                      "Observe another variable, or set the variance of the extra shock to zero"))
    one = IVF.replace("SZ", "0").replace("var e_r; stderr .01;", "var e_r; stderr 0;").replace("MAPPING", "")
    with pytest.raises(ResultsError, match="1 shock with a variance"):
        run(tmp_path, one + command, replicate_dynare_bugs=replicate)
    for mapping, what in (("[1;3]", "zero variance shock"), ("[1;1]", "name each of these shocks once")):
        with pytest.raises(ResultsError, match=what):
            run(tmp_path, IVF.replace("SZ", "0").replace("MAPPING", MAP.replace("[1;2]", mapping)) + command,
                replicate_dynare_bugs=replicate)
    for mapping in (MAP, ""):
        res, _ = run(tmp_path, IVF.replace("SZ", "0").replace("MAPPING", mapping) + command, replicate_dynare_bugs=replicate)
        assert np.any(farr(res.oo_["SmoothedShocks"]["e_y"]) != 0)


def test_inversion_filter_function_checks_too(tmp_path):
    from pydyn import occbin_filter as of
    from pydyn.occbin import Occbin, OccbinError
    res, _ = run(tmp_path, IVF.replace("SZ", ".01").replace("MAPPING", "").replace("occbin_setup", "// occbin_setup"))
    m = res.model
    with pytest.raises(OccbinError, match="leaves out e_z"):
        of.inversion_filter(Occbin(m), np.zeros((3, 2)), [m.endo_names.index("y"), m.endo_names.index("r")], [0, 1])
