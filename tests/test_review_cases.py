# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Small .mod files of the independent review of December 2026 (repeated commands, parameters changed between a block and a command,
MATLAB lines ...) against Dynare 7.2 under Octave 8.4.

``tests/data/review/<area>/<case>/`` holds ``<case>.mod``, the files it reads, and Dynare's results: ``octave.mat`` (``oo_`` and some
fields of ``M_``), or ``octave_error.txt`` with the message where Dynare stops.  Every field of Dynare's ``oo_`` must be in pydyn's,
with the same shape and value.  An optional ``case.json`` holds

    "why":     a sentence: the finding, and the reason of any entry below
    "mode":    "octave" (default: Octave mode, Dynare's bugs reproduced) or "default" (pydyn's defaults)
    "rtol":    relative tolerance (default 1e-7)
    "ignore":  field paths (prefixes) of oo_ or M_ that are not compared
    "expect":  {path: value(s)} checked instead of Dynare's value (where pydyn corrects a bug of Dynare)
    "error":   text that pydyn's error message must contain (Dynare stops, or a documented refusal)
    "runs":    true where Dynare stops and pydyn is meant to run
"""
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

ROOT = Path(__file__).parent / "data" / "review"
CASES = sorted(str(p.parent.relative_to(ROOT)) for p in ROOT.glob("*/*/*.mod") if p.stem == p.parent.name)


def flat(x, p="", o=None):
    """{path: array} of a struct read by loadmat, or of pydyn's values once written by savemat (a struct array and a cell of
    structs, as tools/accept_save.m writes one, give the same paths)."""
    o = {} if o is None else o
    if isinstance(x, np.ndarray) and x.dtype.names:
        for i, r in enumerate(x.ravel(order="F")):
            for n in x.dtype.names:
                flat(r[n], f"{p}{'' if x.size == 1 else f'{{{i + 1}}}'}{'.' if p else ''}{n}", o)
    elif isinstance(x, np.ndarray) and x.dtype == object:
        for i, r in enumerate(x.ravel(order="F")):
            # (a struct array saved by Octave is read as an array of structs, pydyn's as a structured array)
            flat(r, f"{p}({i + 1})" if isinstance(r, np.ndarray) and r.dtype.names else f"{p}{{{i + 1}}}", o)
    else:
        o[p] = np.asarray(x)
    return o


def pydyn_results(res, path):
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    from accept_pydyn import write_mat
    write_mat(res, path)
    return loadmat(path, struct_as_record=True)


def mismatch(a, b, rtol):
    """Text describing how pydyn's ``b`` differs from Dynare's ``a`` ('' if it does not)."""
    if a.dtype.kind in "US" or b.dtype.kind in "US":
        s, t = "".join(map(str, a.ravel())), "".join(map(str, b.ravel()))
        return "" if s == t else f"{s!r} against {t!r}"
    if a.size == 0 and b.size == 0:
        return ""
    if a.shape != b.shape:
        return f"shape {a.shape} against {b.shape}"
    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return "finite in one, not in the other"
    m = np.isfinite(a)
    if not m.any():
        return ""
    a, b = a[m].astype(complex), b[m].astype(complex)
    d, s = np.max(np.abs(a - b)), np.max(np.abs(a))
    return "" if d <= rtol * s + 1e-12 else f"relative difference {d / max(s, 1e-300):.1e}"


@pytest.mark.parametrize("case", CASES)
def test_case(case, tmp_path):
    src = ROOT / case
    name = src.name
    opt = json.loads((src / "case.json").read_text()) if (src / "case.json").exists() else {}
    for f in src.iterdir():
        if f.name not in ("octave.mat", "octave_error.txt", "case.json"):
            shutil.copy(f, tmp_path)
    kw = dict(octave_exact=True, replicate_dynare_bugs=True) if opt.get("mode", "octave") == "octave" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "error" in opt or ((src / "octave_error.txt").exists() and not opt.get("runs")):
            with pytest.raises(Exception) as e:
                pydyn.dynare(str(tmp_path / f"{name}.mod"), **kw)
            assert opt.get("error", "") in str(e.value)
            return
        res = pydyn.dynare(str(tmp_path / f"{name}.mod"), **kw)
    got = pydyn_results(res, tmp_path / "zz_review.mat")
    expect, ignore, bad = opt.get("expect", {}), tuple(opt.get("ignore", ())), []
    B = {**{f"oo_.{k}": v for k, v in flat(got["oo_"]).items()}, **{f"M_.{k}": v for k, v in flat(got["M_"]).items()}}
    A = {}
    if (src / "octave.mat").exists():
        ref = loadmat(src / "octave.mat", struct_as_record=True)
        A = {**{f"oo_.{k}": v for k, v in flat(ref["oo_"]).items()}, **{f"M_.{k}": v for k, v in flat(ref["M_"]).items()}}
        A.pop("oo_.time", None)
    A = {k: v for k, v in A.items() if k not in expect and not (ignore and k.startswith(ignore))}
    for k, v in expect.items():
        A[k] = np.asarray(v, float) if not isinstance(v, str) else np.asarray(v)
    for k, a in A.items():
        if k not in B:
            if a.size:
                bad.append(f"{k}: missing")
            continue
        b = B[k].ravel() if k in expect and a.ndim < 2 else B[k]
        m = mismatch(np.atleast_1d(a) if k in expect and a.ndim < 2 else a, b, opt.get("rtol", 1e-7))
        if m:
            bad.append(f"{k}: {m}")
    assert not bad, "\n".join(bad[:20])
