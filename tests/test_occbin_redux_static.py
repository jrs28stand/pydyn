# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""smoother_redux with OccBin: the variables that are neither observed nor predetermined are DsgeSmoother.m's reconstruction (Dynare's
numbers from Octave 8.4 in tests/data/occbin_redux_static)."""
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).parent / "data" / "occbin_redux_static"
OCTAVE = json.loads((DATA / "octave.json").read_text())


def _run(folder, name, change=None, **kw):
    text = (DATA / f"{name}.mod").read_text()
    if change:
        assert change[0] in text
        text = text.replace(*change)
    (folder / f"{name}.mod").write_text(text)
    for f in ("fisdat.mat", "fismis.mat"):
        shutil.copy(DATA / f, folder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(folder / f"{name}.mod", nosave=True, **kw).oo_


def _value(oo, kind, name):
    for k in (kind, name):
        oo = oo[k] if isinstance(oo, dict) else getattr(oo, k)
    return np.ravel(np.asarray(oo, float))


@pytest.mark.parametrize("name", ["cycle", "lagged", "late", "missing", "shifted"])
@pytest.mark.parametrize("octave", [True, False])
def test_dynares_numbers(tmp_path, name, octave):
    """A search that cycles in period 1 (state of one regime sequence, shock of another), a variable that depends on the lagged state only,
    first_period_occbin_update = 4, missing data, an equation that switches in its constant and its lag.  In the default mode all but the
    first updated value of w (Dynare bug redux-occbin-updated-first-period)."""
    oo = _run(tmp_path, name, **(dict(replicate_dynare_bugs=True, octave_exact=True) if octave else {}))
    for kind, values in OCTAVE[name].items():
        for v, x in values.items():
            start = 1 if not octave and (kind, v) == ("UpdatedVariables", "w") and name in ("lagged", "late", "missing") else 0
            np.testing.assert_allclose(_value(oo, kind, v)[start:], x[start:], rtol=0, atol=3e-14, err_msg=f"{kind}.{v}")


def test_full_smoother_where_the_search_converges(tmp_path):
    """Without a cycle the reconstruction is the smoother over all variables, in period 1 too."""
    redux, full = _run(tmp_path, "lagged"), _run(tmp_path, "lagged", ("smoother_redux,", ""))
    for kind in ("SmoothedVariables", "UpdatedVariables"):
        for v in OCTAVE["lagged"][kind]:
            np.testing.assert_allclose(_value(redux, kind, v), _value(full, kind, v), atol=1e-13)
    assert _value(redux, "UpdatedVariables", "w")[0] == pytest.approx(0.1203, abs=1e-4) and abs(OCTAVE["lagged"]["UpdatedVariables"]["w"][0]) < 1e-15


def test_first_period_warns(tmp_path):
    text = (DATA / "lagged.mod").read_text()
    for f, t in (("a", text), ("b", text.replace("smoother_redux,", ""))):
        (tmp_path / f"{f}.mod").write_text(t)
    shutil.copy(DATA / "fisdat.mat", tmp_path)
    said = []
    for f in "ab":
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pydyn.dynare(tmp_path / f"{f}.mod", nosave=True)
        said.append(sum("redux-occbin-updated-first-period" in str(x.message) for x in w))
    assert said == [1, 0]


@pytest.mark.parametrize("name", ["missing", "variances", "unit_root"])
def test_linear_smoother_beside_it(tmp_path, name):
    """oo_.occbin.linear_smoother: DsgeSmoother.m without the constraints, with the defects of its reduced smoother (a period without data:
    redux-updated-after-missing-period; changing variances: redux-heteroskedastic; no updated shocks in a diffuse phase)."""
    want = json.loads((DATA / "octave_linear.json").read_text())[name]
    lin = _run(tmp_path, name, replicate_dynare_bugs=True, octave_exact=True)["occbin"]["linear_smoother"]
    for k, x in want.items():
        np.testing.assert_allclose(np.asarray(lin[k], float), x, atol=3e-14, err_msg=k)
