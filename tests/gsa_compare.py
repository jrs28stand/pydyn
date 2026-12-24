# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Helpers of tests/test_gsa.py: the .mat files and the figures of a run as flat arrays, short enough to be stored.

``python tests/gsa_compare.py REFERENCE_FOLDER CASE...`` rebuilds tests/data/gsa/expected.npz from Dynare runs under Octave: the folder holds
per case ``files/`` (everything the run wrote), ``gsa_fig.mat`` (a cell ZZF with one struct per saved figure: file, axes) and
``replay.txt`` (the recorded randg numbers, pydyn.replay)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA = Path(__file__).resolve().parent / "data" / "gsa"
KEEP = 20                                     # values kept of an array: every k-th


def flat(x, pre="", out=None):
    """The leaves of a loadmat value: ``{path: array}``."""
    out = {} if out is None else out
    if isinstance(x, np.ndarray) and x.dtype.names:
        for i, r in enumerate(x.ravel(order="F")):
            for n in x.dtype.names:
                flat(r[n], f"{pre}{'' if x.size == 1 else '{%d}' % (i + 1)}.{n}", out)
    elif isinstance(x, np.ndarray) and x.dtype == object:
        for i, r in enumerate(x.ravel(order="F")):
            flat(r, f"{pre}{{{i + 1}}}", out)
    else:
        out[pre] = np.asarray(x)
    return out


def sample(a):
    """Shape and up to KEEP values of an array."""
    a = np.asarray(a)
    if a.dtype.kind in "US":
        return np.array([0.0]), None
    v = np.asarray(a, complex if np.iscomplexobj(a) else float).ravel(order="F")
    if v.dtype == complex:
        v = np.concatenate([v.real, v.imag])
    return np.array(a.shape, float), v[::max(1, len(v) // KEEP)]


def mat_files(folder):
    """``{file|variable: (shape, values)}`` of the files under gsa/, prior/ and Output/<name>_mean.mat."""
    out = {}
    for f in sorted(Path(folder).rglob("*")):
        k = f.relative_to(folder).as_posix()
        if not f.is_file() or not ("/gsa/" in k or "/prior/" in k or (k.endswith(("_mean.mat", "_mode.mat")) and "_mh_" not in k)):
            continue
        if f.suffix != ".mat" and not k.endswith(("_restrictions", "_threshold")):
            continue
        with open(f, "rb") as fh:
            d = loadmat(fh)
        for v in d:
            if v[0] != "_" and v != "estim_params_":
                leaves = flat(d[v], v)
                numbers = [np.asarray(q, float).ravel() for q in leaves.values() if q.dtype.kind in "fiub"]
                if len(leaves) > 8:                      # a big cell or struct: one long vector
                    s = np.concatenate(numbers) if numbers else np.zeros(0)
                    out[f"{k}|{v}"] = sample(s)
                else:
                    for q, w in leaves.items():
                        s = sample(w)
                        if s[1] is not None:
                            out[f"{k}|{q}"] = s
    return out


def _signature(x, y):
    v = np.concatenate([np.ravel(np.asarray(x, float)), np.ravel(np.asarray(y, float))])
    v = v[np.isfinite(v)]
    return [float(len(v)), float(np.sum(v)), float(np.sum(np.abs(v)))]


def reference_figures(path):
    """``{file: [titles, numbers, order]}``: per panel its title and, for each drawn object, count, sum and absolute sum of its data;
    ``order``: the panels sorted by their place in the figure."""
    out = {}
    listed = lambda v: [v] if hasattr(v, "_fieldnames") else list(np.atleast_1d(v)) if np.size(v) else []                    # noqa: E731

    def text(s):
        s = "".join(s) if isinstance(s, np.ndarray) and s.dtype.kind == "U" else "" if isinstance(s, np.ndarray) and s.size == 0 else str(s)
        return s.rstrip()
    for f in np.atleast_1d(loadmat(path, squeeze_me=True, struct_as_record=False)["ZZF"]):
        titles, numbers = [], []
        axes = [ax for ax in listed(f.axes) if text(ax.tag) not in ("legend", "colorbar")]
        # the order of the subplots: rows from the top, then columns
        order = sorted(range(len(axes)), key=lambda i: (-round(float(axes[i].position[1]), 3), axes[i].position[0]))
        for ax in axes:
            prev, titles, kids = None, titles + [text(ax.title)], []
            numbers.append(kids)
            for k in listed(ax.kids):
                t = text(k.type)
                if t == "line" and prev == "hggroup" and np.size(k.y) == 2 and np.all(np.atleast_1d(k.y) == 0):
                    prev = t                              # the base line of a bar plot
                    continue
                if t in ("hggroup", "line", "patch"):
                    kids.append(_signature(k.x, k.y))
                elif t == "image":
                    kids.append(_signature(k.z, k.z))
                prev = t
        out[text(f.file)] = [titles, numbers, order]
    return out


def run_figures(gfx):
    """The same of a pydyn run's recorded figures; the last entry tells whether the panels are subplots (sorted by their place)."""
    out = {}
    for f in gfx.figures:
        if not f.saved:
            continue
        panels, sub = [], False
        for kind, arg, _ in f.calls:
            if kind in ("subplot", "axes") or not panels:
                panels.append([arg[2] if kind == "subplot" else len(panels), "", []])
                sub |= kind == "subplot"
                if kind in ("subplot", "axes"):
                    continue
            cur = panels[-1]
            if kind == "plot":
                x, y = arg[0], np.asarray(arg[1], float)
                if y.ndim == 1:
                    cur[2].append(_signature(np.arange(1, len(y) + 1) if x is None else x, y))
                else:
                    if x is not None and np.ndim(x) == 1 and y.shape[0] != len(x):
                        y = y.T
                    cur[2] += [_signature(x if np.ndim(x) == 1 else x[:, j], y[:, j]) for j in range(y.shape[1])]
            elif kind in ("bar", "stairs", "patch", "area"):
                cur[2].append(_signature(arg[0], arg[1]))
            elif kind == "image":
                cur[2].append(_signature(arg[0], arg[0]))
            elif kind == "title":
                cur[1] = arg[0].rstrip()
        if sub:
            panels.sort(key=lambda c: c[0])
        out[str(f.saved)] = [[p[1] for p in panels], [p[2] for p in panels], sub]
    return out


def main(folder, cases):
    arrays, figures = {}, {}
    for c in cases:
        for k, (shape, v) in mat_files(Path(folder) / c / "files").items():
            arrays[f"{c}|{k}|shape"], arrays[f"{c}|{k}|values"] = shape, v
        figures[c] = {k: v for k, v in reference_figures(Path(folder) / c / "gsa_fig.mat").items() if "/gsa/" in k}
    np.savez_compressed(DATA / "expected.npz", figures=np.frombuffer(json.dumps(figures).encode(), np.uint8), **arrays)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
