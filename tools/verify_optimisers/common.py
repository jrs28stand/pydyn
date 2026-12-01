"""Shared helpers of the optimiser verification scripts (see docs/OPTIMISERS_VERIFICATION.md)."""
import os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("DYNARE_SRC", "/home/claude/dl/src72"))
OUT = Path(os.environ.get("CHK_OUT", "/home/claude/chk_out"))


def read_octave_log(path):
    """Records of the instrumented Octave run: (calls_before, calls_in_optimiser) lists of (x, fval); the marker n=-1 splits."""
    d = np.fromfile(path, dtype="<f8")
    recs, i = [], 0
    while i < d.size:
        n = int(d[i])
        if n < 0:
            recs.append(None)
            i += 3
            continue
        recs.append((d[i + 1:i + 1 + n].copy(), float(d[i + 1 + n])))
        i += n + 2
    k = recs.index(None)
    return recs[:k], [r for r in recs[k + 1:] if r is not None], recs


def read_state(path):
    d = np.fromfile(path, dtype="<f8")
    assert d.size == 625 * 2 + 10000, d.size
    return dict(rand_state=d[:625], randn_state=d[625:1250], u=d[1250:6250], z=d[6250:])


def read_end(path):
    xs, extra = [], {}
    for ln in Path(path).read_text().split("\n"):
        if not ln.strip():
            continue
        p = ln.split()
        if len(p) == 1:
            xs.append(float(p[0]))
        else:
            extra[p[0]] = float(p[1])
    return np.array(xs), extra


def prepare_scratch(test, scratch):
    """Same layout as tools/accept_pydyn.py (<scratch>/tests/<folder>, plus ../fs2000)."""
    import shutil
    sub = Path(test).parent
    for d in {sub, Path("fs2000")}:
        (scratch / "tests" / d).mkdir(parents=True, exist_ok=True)
        for f in (SRC / "tests" / d).iterdir():
            if f.is_file():
                shutil.copy(f, scratch / "tests" / d / f.name)
    par = Path(test).parent.parent                      # data files of the parent folder (datafile='../fsdat_simul')
    if str(par) != ".":
        for f in (SRC / "tests" / par).iterdir():
            if f.is_file() and f.suffix in (".m", ".mat", ".csv", ".xls", ".xlsx", ".inc"):
                shutil.copy(f, scratch / "tests" / par / f.name)
    return scratch / "tests" / (test + ".mod")
