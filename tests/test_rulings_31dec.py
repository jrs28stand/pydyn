# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The rulings of 31 December 2026 on bugs of Dynare 7.2, with Dynare's results under Octave 8.4."""
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

from pydyn import dseries, dynare_bugs, matlab

DATA = Path(__file__).parent / "data" / "review"

# ------------------------------------------------------------------------------------------ dates and series are handles
_BASE = "d = dates('2000Q1'); a = dseries((1:8)', d, 'u'); r = d:d+7;\n"
_CASES = [tuple(x.strip() for x in line.split(" @ ")) for line in (DATA / "dates_series_objects.txt").read_text().splitlines()
          if not line.startswith("#")]


def _run(code, replicate, monkeypatch):
    """(the variables, the ids of the DynareBugWarnings) of MATLAB code run for a model"""
    host = types.SimpleNamespace(model=types.SimpleNamespace(_replicate_dynare_bugs=replicate))
    monkeypatch.setattr(dseries, "HOST", host)
    init = matlab.Interpreter.__init__

    def with_host(self, *a, **k):
        init(self, *a, **k)
        self.host = host
    monkeypatch.setattr(matlab.Interpreter, "__init__", with_host)
    with warnings.catch_warnings(record=True) as w, dynare_bugs.run_scope(dynare_bugs.Run()):
        warnings.simplefilter("always")
        out = matlab.run(_BASE + code)
    monkeypatch.undo()
    return out, [str(x.message).split("#dynare-bug-")[1].rstrip(".") for x in w if issubclass(x.category, dynare_bugs.DynareBugWarning)]


def _seen(kind, v):
    def dates(x):
        return " ".join(x.strings())
    if kind == "D":
        return f"{dates(v['d'])}|{dates(v['r'])}|{v['a'].init}|{'.'.join(v['a'].names)}|{dates(v['x'])}"
    return " ".join(f"{n}={'.'.join(v[n].names)}|{'.'.join(v[n].tex)}" for n in "ab")


def test_dates_and_series_as_in_dynare_under_replicate(monkeypatch):
    for kind, code, octave in _CASES:
        assert _seen(kind, _run(code, True, monkeypatch)[0]) == octave, code
    assert len(_CASES) > 110


def test_a_shifted_date_and_an_assigned_series_stay_as_they_are(monkeypatch):
    d, ids = _run("e = d; x = +(+d); y = -d; +a.dates; c = a.dates;", False, monkeypatch)
    assert [d[k].strings() for k in "dexy"] == [["2000Q1"], ["2000Q1"], ["2000Q3"], ["1999Q4"]]
    assert d["c"].strings()[0] == "2000Q1" and ids == ["date-unary-shift-changes-operand"]
    d, ids = _run("c = dseries((11:18)', d, 'c', 'C'); e = c; a.v = c; a{'w'} = c; q = c.c;", False, monkeypatch)
    assert d["a"].names == ["u", "v", "w"] and d["c"].names == d["e"].names == ["c"] and d["c"].tex == ["C"]
    assert ids == ["dseries-assignment-renames-source"]
    np.testing.assert_array_equal(d["a"].data[:, 1], np.arange(11., 19))


@pytest.mark.parametrize("code", ["d = +d;", "x = +dates('2000Q3');", "x = -(d+1);", "x = +r(2);", "x = +a.init;", "x = -a.last;",
                                  "a.v = a.u.log();", "a{'v'} = a{'u'};", "a.v = a + 1;", "c = dseries((1:8)', d, 'v'); a.v = c;"])
def test_no_warning_where_nothing_of_the_user_changes(monkeypatch, code):
    out = {}
    for replicate in (False, True):
        v, ids = _run(code + " c = a;", replicate, monkeypatch)
        assert ids == []
        out[replicate] = v["d"].strings(), v["r"].strings(), v["c"].names, v["c"].data.tolist()
    assert out[False] == out[True]
