# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Helpers of tests/test_ms_sbvar.py: the files and figures of a run of the MS-SBVAR toolbox as short arrays.

``python tests/ms_sbvar_compare.py FOLDER`` rebuilds tests/data/ms_sbvar/expected.npz from runs of Dynare 7.2 under Octave 8.4: the folder
holds one subfolder per case with everything the run wrote, ``octfig.mat`` (the drawing calls, reference/fig/r_fig.m), ``octres.mat`` (``oo_``) and,
for the sbvar cases, ``mardd.mat`` (the variables of ms_mardd.m at its end)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA = Path(__file__).resolve().parent / "data" / "ms_sbvar"
KEEP = 24
SKIP = re.compile(r"time stamp|elapsed|degenerate draws", re.IGNORECASE)       # clock times; a count of Dynare's that rests on unset memory
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|inf|nan)", re.IGNORECASE)


def sample(v):
    v = np.asarray(v, float).ravel(order="F")
    return np.concatenate([[v.size], v[::max(1, len(v) // KEEP)]])


def octave_text(p):
    """Matrices and scalars of a file in Octave's text format."""
    out, lines, i = {}, p.read_text().split("\n"), 0
    while i < len(lines):
        m = re.match(r"# name: (\w+)", lines[i])
        i += 1
        if not m:
            continue
        kind = lines[i].split(": ")[1]
        if kind == "scalar":
            out[m[1]] = np.array([float(lines[i + 1])])
        elif kind == "matrix" and lines[i + 1].startswith("# ndims"):
            n = int(np.prod([int(x) for x in lines[i + 2].split()]))
            out[m[1]] = np.array([float(x) for x in lines[i + 3:i + 3 + n]])
        elif kind == "matrix":
            r = int(lines[i + 1].split(": ")[1])
            out[m[1]] = np.array([[float(x) for x in row.split()] for row in lines[i + 3:i + 3 + r]])
    return out


def numbers(p):
    if p.suffix == ".mat":
        try:
            d = octave_text(p)
        except UnicodeDecodeError:
            d = {}
        d = d or {k: v for k, v in loadmat(p).items() if k[0] != "_"}
        return np.concatenate([np.asarray(d[k], float).ravel(order="F") for k in sorted(d)])
    text = "\n".join(line for line in p.read_text(errors="replace").split("\n") if not SKIP.search(line))
    return np.array([float(x) for x in _NUMBER.findall(text)])


def files(folder):
    """``{file: numbers}`` of what the toolbox wrote."""
    out = {}
    for p in sorted(Path(folder).rglob("*")):
        k = p.relative_to(folder).as_posix()
        if p.is_file() and p.suffix in (".out", ".dat", ".prn", ".mat", ".tex") and "/model/" not in k and "_results" not in p.name and p.name \
                not in ("H.dat", "MacroData.mat", "octfig.mat", "octres.mat", "mardd.mat"):
            out[k] = sample(numbers(p))
    return out


def figures(calls):
    """One entry per figure of the lists of :mod:`figcompare`: ``[name, titles and labels, legend]`` and sums of the first series drawn by every
    call (Dynare draws a dotted zero line or a dashed forecast in the same call; pydyn in one of its own, left out here)."""
    texts, data = [], []
    for f in calls:
        drawn = [c for c in f["calls"] if not (c[0] == "plot" and len(c) > 3 and c[3] in ("r:", "--"))]
        texts.append([f["name"] or "", [c[1] for c in drawn if c[0] in ("title", "xlabel", "ylabel")], [list(c[1]) for c in drawn if c[0] == "legend"],
                      [list(c[1]) for c in drawn if c[0] == "subplot"]])
        data.append([sum(float(np.sum(np.abs(c[2]))) for c in drawn if c[0] in ("plot", "fill")),
                     sum(1.0 for c in drawn if c[0] in ("plot", "fill"))])
    return texts, np.array(data, float).reshape(-1, 2)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import figcompare
    out, texts = {}, {}
    for d in sorted(p for p in Path(sys.argv[1]).iterdir() if (DATA / (p.name + ".mod")).is_file()):
        for k, v in files(d).items():
            out[f"{d.name}|{k}"] = v
        ref, saved = figcompare.load_ref(d / "octfig.mat")
        texts[d.name], out[f"{d.name}|figures"] = figures(ref)
        texts[d.name + "|saved"] = [s for _, s in saved]
        if (d / "mardd.mat").is_file():
            m = loadmat(d / "mardd.mat")
            for k in ("vlog_a0p", "vlog_Y_a", "logMarLHres", "vlog_a0_Yao", "vlog_ap_Ya0", "vlogY", "imfhat", "yafyrghate"):
                out[f"{d.name}|mardd|{k}"] = sample(m[k])
    out["texts"] = np.array(json.dumps(texts))
    np.savez_compressed(DATA / "expected.npz", **out)
    print(len(out), "entries")
