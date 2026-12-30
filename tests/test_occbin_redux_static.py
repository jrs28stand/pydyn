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
    first_period_occbin_update = 4, missing data, an equation that switches in its constant and its lag."""
    oo = _run(tmp_path, name, **(dict(replicate_dynare_bugs=True, octave_exact=True) if octave else {}))
    for kind, values in OCTAVE[name].items():
        for v, x in values.items():
            np.testing.assert_allclose(_value(oo, kind, v), x, rtol=0, atol=3e-14, err_msg=f"{kind}.{v}")


def test_full_smoother_where_the_search_converges(tmp_path):
    """Without a cycle the reconstruction is the smoother over all variables; except, in Dynare, period 1 of the updated values of a
    variable that depends on the lagged state only (zero there; not registered as a bug, waiting for a ruling)."""
    redux, full = _run(tmp_path, "lagged"), _run(tmp_path, "lagged", ("smoother_redux,", ""))
    for v in OCTAVE["lagged"]["UpdatedVariables"]:
        np.testing.assert_allclose(_value(redux, "SmoothedVariables", v), _value(full, "SmoothedVariables", v), atol=1e-13)
        a, b = _value(redux, "UpdatedVariables", v), _value(full, "UpdatedVariables", v)
        np.testing.assert_allclose(a[1:], b[1:], atol=1e-13)
        if v == "w":
            assert abs(a[0]) < 1e-15 and b[0] == pytest.approx(0.1203, abs=1e-4)
        else:
            assert a[0] == pytest.approx(b[0], abs=1e-13)


def test_right_value_in_the_first_period(tmp_path, monkeypatch):
    """``first_period=False`` (the correction that waits for a ruling) gives the full smoother's value in period 1 too."""
    from pydyn import occbin_filter as f
    old = f._redux_static
    monkeypatch.setattr(f, "_redux_static", lambda *a, **k: old(*a, **dict(k, first_period=False)))
    redux, full = _run(tmp_path, "lagged"), _run(tmp_path, "lagged", ("smoother_redux,", ""))
    np.testing.assert_allclose(_value(redux, "UpdatedVariables", "w"), _value(full, "UpdatedVariables", "w"), atol=1e-13)
