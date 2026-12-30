"""``smoother_redux`` after a diffuse phase and with correlated measurement errors against Dynare 7.2 under Octave 8.4
(tests/data/smoother_redux2; ``x`` depends on a lagged state the current variables do not determine)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import results

DATA = Path(__file__).resolve().parent / "data" / "smoother_redux2"
pytestmark = pytest.mark.filterwarnings("ignore")


def run(tmp_path, name, edit=(), replicate=True):
    for f in ("simdata.mat", name + ".mod"):
        shutil.copy(DATA / f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    text = mod.read_text()
    for a, b in edit:
        assert a in text
        text = text.replace(a, b)
    mod.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(mod), quiet=True, octave_exact=replicate, replicate_dynare_bugs=replicate)


@pytest.mark.parametrize("name", ["ldif", "lme"])
def test_matches_dynare(tmp_path, name):
    res = run(tmp_path, name)
    ref = np.load(DATA / f"{name}.npz")
    for key in ref.files:
        value = res.oo_
        for part in key.split("."):
            value = value[part]
        np.testing.assert_allclose(np.squeeze(np.asarray(value)), ref[key], rtol=1e-7, atol=1e-10, err_msg=key)


def test_heteroskedastic_after_a_diffuse_phase(tmp_path):
    """Dynare's values are not ported there; without ``replicate_dynare_bugs`` they are the full smoother's."""
    edit = [("smoother_redux,", "smoother_redux, heteroskedastic_filter,"),
            ("varobs y pi;", "heteroskedastic_shocks;\nvar e_u; periods 10:20; scales 3;\nend;\nvarobs y pi;")]
    with pytest.raises(results.ResultsError, match="heteroskedastic_filter, a diffuse phase and replicate_dynare_bugs"):
        run(tmp_path, "ldif", edit=edit)
    out = []
    for e in (edit, [("smoother_redux,", "heteroskedastic_filter,"), edit[1]]):
        out.append(run(tmp_path, "ldif", edit=e, replicate=False).oo_)
    for key in ("Variance", "State_uncertainty", "Init_State_uncertainty"):
        if key in out[1]["Smoother"]:
            np.testing.assert_allclose(out[0]["Smoother"][key], out[1]["Smoother"][key], rtol=1e-14, atol=0)
    for v in out[1]["UpdatedVariables"].keys():
        np.testing.assert_allclose(out[0]["UpdatedVariables"][v], out[1]["UpdatedVariables"][v], rtol=1e-14, atol=0)
