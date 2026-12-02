# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Run the Dynare preprocessor and locate its JSON output."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

#: name of the file written next to ``modfile.json``: facts read from the macro-expanded source that Dynare 7.2's JSON drops
MACRO_FACTS_FILE = "pydyn_macro_facts.json"


def _blank_comments_and_strings(text: str) -> str:
    """The macro-expanded .mod text with comments (``//``, ``%``, ``/* */``), string literals and ``verbatim`` blocks blanked
    out (same length, newlines kept), so that statement keywords can be searched for.  A quote starts a string unless it follows
    an identifier character, a closing bracket or a dot (then it is a transpose)."""
    out = []
    i, n = 0, len(text)
    prev = ""
    while i < n:
        c = text[i]
        two = text[i:i + 2]
        if two == "/*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join("\n" if ch == "\n" else " " for ch in text[i:j]))
            i = j
        elif two == "//" or c == "%":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif c == '"' or (c == "'" and not (prev.isalnum() or prev in "_)]}'.")):
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 1
            j = min(j + 1, n)
            out.append(" " * (j - i))
            i = j
            prev = " "
            continue
        else:
            out.append(c)
            if not c.isspace():
                prev = c
            i += 1
            continue
        prev = " "
    txt = "".join(out)
    # verbatim ... end blocks hold MATLAB code, not Dynare statements
    return re.sub(r"\bverbatim\s*;.*?\bend\s*;", lambda m: re.sub(r"[^\n]", " ", m.group(0)), txt, flags=re.S)


def homotopy_setup_flags(expanded: str) -> list[bool]:
    """``from_initval_to_endval`` of each ``homotopy_setup`` statement of the macro-expanded source, in file order (Dynare 7.2's
    JSON has ``{"statementName": "homotopy", "values": [...]}`` without it).  Comments, line continuations (``...``),
    strings and verbatim blocks are handled; the only option the grammar has is ``from_initval_to_endval``."""
    txt = _blank_comments_and_strings(expanded)
    txt = re.sub(r"\.\.\.[^\n]*\n", " ", txt)
    flags = []
    for m in re.finditer(r"(?<![\w.])homotopy_setup\b\s*(\(([^)]*)\))?\s*;", txt):
        opts = [o.strip() for o in (m.group(2) or "").split(",") if o.strip()]
        flags.append("from_initval_to_endval" in opts)
    return flags


def shocks_surprise_flags(expanded: str) -> list[bool]:
    """``overwrite`` of each ``shocks(surprise ...)`` block of the macro-expanded source, in file order (Dynare 7.2's JSON has
    ``{"statementName": "shocks", "surprise": true, "surprise_shocks": [...]}`` without it, while the generated driver writes
    ``M_.surprise_shocks = [ ... ]`` for ``overwrite`` and ``M_.surprise_shocks = [ M_.surprise_shocks; ... ]`` otherwise)."""
    txt = _blank_comments_and_strings(expanded)
    txt = re.sub(r"\.\.\.[^\n]*\n", " ", txt)
    flags = []
    for m in re.finditer(r"(?<![\w.])shocks\b\s*\(([^)]*)\)\s*;", txt):
        opts = [o.strip() for o in m.group(1).split(",") if o.strip()]
        if "surprise" in opts:
            flags.append("overwrite" in opts)
    return flags


#: the statements for which Dynare's preprocessor writes ``<name>/latex/*.tex`` itself
_LATEX_MODEL_STATEMENT = re.compile(r"(?<![\w.])write_latex_(?:dynamic|static|original|steady_state)_model\b")
LATEX_DIR = "pydyn_latex"


def latex_model_files(exe, expanded: str, stem: str, mod_dir: Path, extra_args=()) -> dict:
    """The ``<name>/latex/*.tex`` files Dynare's preprocessor writes for ``write_latex_*_model`` statements.  The preprocessor
    writes them in its full run (not with ``onlyjson``): run it once more, in a scratch folder next to the .mod file, on the
    macro-expanded source, and keep the .tex files ({file name: text}); the scratch folder is removed.  Empty if the file has no
    such statement (or the second run fails)."""
    if not _LATEX_MODEL_STATEMENT.search(_blank_comments_and_strings(expanded)):
        return {}
    import shutil
    import tempfile
    scratch = Path(tempfile.mkdtemp(prefix=".pydyn_latex_", dir=mod_dir))
    try:
        (scratch / f"{stem}.mod").write_text(expanded)
        res = subprocess.run([exe, f"{stem}.mod", "language=matlab", *extra_args], cwd=scratch, capture_output=True, text=True)
        out = scratch / stem / "latex"
        if res.returncode != 0 or not out.is_dir():
            return {}
        return {p.name: p.read_text() for p in sorted(out.glob("*.tex"))}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def find_preprocessor(explicit: str | None = None) -> str:
    for cand in (explicit, os.environ.get("DYNARE_PREPROCESSOR"), shutil.which("dynare-preprocessor")):
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError(
        "dynare-preprocessor not found; pass its path or set DYNARE_PREPROCESSOR"
    )


def run_preprocessor(mod_file: str | os.PathLike, preprocessor: str | None = None,
                     extra_args: tuple[str, ...] = ()) -> Path:
    """Run the preprocessor on ``mod_file`` and return the directory holding the JSON files."""
    mod_file = Path(mod_file).resolve()
    exe = find_preprocessor(preprocessor)
    # ``savemacro=<file>`` makes the same preprocessor run also write the macro-expanded source (no second run: about 0.3 ms and one
    # temporary file in the .mod folder, removed at once): the JSON drops ``homotopy_setup(from_initval_to_endval)``
    macro = mod_file.parent / f".pydyn_macro_{os.getpid()}_{uuid.uuid4().hex[:8]}.mod"
    cmd = [exe, mod_file.name, "json=compute", "onlyjson", f"savemacro={macro.name}", *extra_args]
    try:
        res = subprocess.run(cmd, cwd=mod_file.parent, capture_output=True, text=True)
        expanded = macro.read_text(errors="replace") if macro.is_file() else None
    finally:
        if macro.is_file():
            macro.unlink()
    if res.returncode != 0:
        raise RuntimeError(f"preprocessor failed:\n{res.stdout}\n{res.stderr}")
    out = mod_file.parent / mod_file.stem / "model" / "json"
    if not (out / "modfile.json").exists():
        raise RuntimeError(f"no JSON output in {out}")
    facts = {"homotopy_setup": homotopy_setup_flags(expanded) if expanded is not None else None,
             "shocks_surprise": shocks_surprise_flags(expanded) if expanded is not None else None}
    (out / MACRO_FACTS_FILE).write_text(json.dumps(facts))
    tex = latex_model_files(exe, expanded, mod_file.stem, mod_file.parent, extra_args) if expanded is not None else {}
    lat = out / LATEX_DIR
    if lat.is_dir():
        shutil.rmtree(lat, ignore_errors=True)
    if tex:
        lat.mkdir()
        for k, v in tex.items():
            (lat / k).write_text(v)
    return out
