# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Comparison of the .tex files a port writes with the ones Dynare 7.2 (Octave 8.4) wrote (docs/LATEX.md).

References: ``<ref_tex>/_tex/<test id>/<path relative to the .mod folder>`` (written by ``tools/accept_octave.py`` with
``PYDYN_ACCEPT_TEX_DIR``); the port's: ``<port_dir>/_tex/<test id>/...`` (``tools/accept_pydyn.py`` keeps them).  A test is
compared only if the reference folder exists (the references of the other tests were made without it).

Rules, per reference file (one row each: ``tex:<path>`` -> match / wrong / not-produced / skipped):

* line endings are normalised and every time stamp (``dd-mmm-yyyy HH:MM:SS``, ``datestr(now,0)``) is blanked;
* the text outside numbers must be identical once runs of blanks are collapsed (the widths of a table's columns depend on the
  magnitudes of its numbers);
* every number must agree: equal printed values; or, within the tolerance class of the file, ``rtol``; or one unit of the last
  printed digit (a value near a rounding boundary): such tokens are counted in the row's detail.  Tolerance classes: ``det`` 1e-8
  relative (default); ``mode`` 1e-3 for the tables of an estimation whose optimiser end point differs (posterior mode); ``mcmc``
  the numbers are not compared (Markov chain output), only the text;
* a file the port writes that Dynare did not is ``wrong``, one Dynare wrote that the port did not is ``not-produced``.
"""
from __future__ import annotations

import re
from pathlib import Path

_STAMP = re.compile(r"\d{2}-[A-Z][a-z]{2}-\d{4} \d{2}:\d{2}:\d{2}")
_NUM = re.compile(r"(?<![\w\\.])(?:[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|[-+]?NaN|[-+]?Inf)(?![\w])")


def normalise(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _STAMP.sub("<date>", text)


def tokens(line):
    """(skeleton with the numbers replaced by ``#``, [number strings])."""
    nums = _NUM.findall(line)
    skel = re.sub(r"\s+", " ", _NUM.sub("#", line)).strip()
    return skel, nums


def _value(s):
    t = s.lstrip("+")
    if t.endswith("NaN"):
        return float("nan")
    if t.endswith("Inf"):
        return float("-inf") if t.startswith("-") else float("inf")
    return float(t)


def _decimals(s):
    m = re.search(r"\.(\d+)", s)
    if "e" in s.lower():
        return None
    return len(m.group(1)) if m else 0


def same_number(a, b, rtol):
    """(ok, rounding): ``a`` (port) vs ``b`` (reference), the strings as printed."""
    if a == b:
        return True, False
    x, y = _value(a), _value(b)
    if x != x and y != y:
        return True, False
    if x != x or y != y:
        return False, False
    if x == y:
        return True, False
    if abs(x - y) <= rtol * max(abs(x), abs(y)) + 1e-12:
        return True, False
    d = _decimals(b)
    if d is not None and abs(x - y) <= 1.0001 * 10.0 ** (-d):
        return True, True
    return False, False


def compare_text(port, ref, mode="det"):
    """(status, detail) of one file."""
    pl, rl = normalise(port).split("\n"), normalise(ref).split("\n")
    if len(pl) != len(rl):
        return "wrong", f"{len(pl)} lines, Dynare wrote {len(rl)}"
    rtol = {"det": 1e-8, "mode": 1e-3}.get(mode, 1e-8)
    rounded = 0
    for k, (p, r) in enumerate(zip(pl, rl), 1):
        ps, pn = tokens(p)
        rs, rn = tokens(r)
        if ps != rs or len(pn) != len(rn):
            return "wrong", f"line {k} differs: {p.strip()[:90]!r} vs Dynare's {r.strip()[:90]!r}"
        if mode == "mcmc":
            continue
        for a, b in zip(pn, rn):
            ok, rnd = same_number(a, b, rtol)
            if not ok:
                return "wrong", f"line {k}: {a} vs Dynare's {b}"
            rounded += rnd
    return "match", (f"{rounded} number(s) differ by one unit of the last printed digit" if rounded else "")


def file_mode(rel, ctx):
    """The tolerance class of a table: mcmc output, estimation mode, or deterministic."""
    if ctx is None:
        return "det"
    name = Path(rel).name
    if ctx.mcmc and ("Posterior_Mean" in name or "Posterior_Mode" in name or "_PostMean" in name or "MH" in name):
        return "mcmc"
    if "Posterior_Mode" in name or "ML_Mode" in name:
        return "mode"
    return "det"


def compare_tex(tid, port_dir, ref_tex_dir, ctx=None):
    """The rows [``tex:<path>``, status, detail] for the test ``tid`` (empty if there is no reference for it)."""
    ref = Path(ref_tex_dir) / "_tex" / tid
    if not ref.is_dir():
        return []
    port = Path(port_dir) / "_tex" / tid
    rows = []
    ref_files = {str(f.relative_to(ref)) for f in ref.rglob("*.tex")}
    port_files = {str(f.relative_to(port)) for f in port.rglob("*.tex")} if port.is_dir() else set()
    for rel in sorted(ref_files):
        if rel not in port_files:
            rows.append([f"tex:{rel}", "not-produced", "Dynare wrote this file"])
            continue
        st, det = compare_text((port / rel).read_text(errors="replace"), (ref / rel).read_text(errors="replace"), file_mode(rel, ctx))
        rows.append([f"tex:{rel}", st, det])
    for rel in sorted(port_files - ref_files):
        rows.append([f"tex:{rel}", "wrong", "pydyn wrote this file, Dynare did not"])
    return rows
