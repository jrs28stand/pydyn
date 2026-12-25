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


def bvar_arguments(expanded: str) -> list:
    """The number after each ``bvar_density`` / ``bvar_forecast`` statement and the arguments of each ``bvar_irf(nlags, 'identification')``
    of the macro-expanded source, in file order: ``[["bvar_density", 8], ["bvar_irf", 2, "Cholesky"], ...]`` (Dynare 7.2's JSON has the
    statements and their options without them)."""
    txt = _blank_comments_and_strings(expanded)
    out = []
    for m in re.finditer(r"(?<![\w.])(bvar_density|bvar_forecast)\b\s*(?:\((?:[^()]|\([^()]*\))*\))?\s*(\d+)\s*;"
                         r"|(?<![\w.])(bvar_irf)\b\s*\(\s*(\d+)\s*,([^)]*)\)\s*;", txt):
        if m.group(1):
            out.append([m.group(1), int(m.group(2))])
        else:                                                      # the string itself is blanked in txt, which has the source's length
            name = re.search(r"'([^']*)'|\"([^\"]*)\"", expanded[m.start(5):m.end(5)])
            out.append([m.group(3), int(m.group(4)), (name.group(1) or name.group(2) or "") if name else None])
    return out


#: the statements for which Dynare's preprocessor writes ``<name>/latex/*.tex`` itself
_LATEX_MODEL_STATEMENT = re.compile(r"(?<![\w.])write_latex_(?:dynamic|static|original|steady_state)_model\b")
LATEX_DIR = "pydyn_latex"


RESID_M_FILE = "pydyn_resid_m.json"
#: the generated MATLAB functions whose text fixes the order in which Dynare evaluates the residuals (see :func:`model_files`)
SVAR_LINES = "svar_identification"                 # key of model_files for the driver lines of that block
RESID_M_NAMES = ("static_resid_tt", "static_resid", "dynamic_resid_tt", "dynamic_resid")
#: heterogeneous agents: every generated function and the driver's ``M_`` lines, read by :mod:`pydyn.heterogeneity` (the JSON has neither the
#: equations of the agents nor ``M_.heterogeneity``)
HET_M_FILE = "pydyn_heterogeneity_m.json"
HET_FILES = "heterogeneity_files"                  # key of model_files for them


def failure_message(mod_file, res) -> str:
    """What to say about a failed run ``res`` of the preprocessor: its own output, or the known reason of a crash."""
    if "bad_variant_access" in (res.stderr or "") + (res.stdout or ""):
        txt = _blank_comments_and_strings(Path(mod_file).read_text(errors="replace"))
        if re.search(r"\bmarkov_switching\b[^;]*\bduration\s*=\s*\[", txt):
            return ("the preprocessor of Dynare 7.2 crashes on markov_switching(duration = [vector]) (std::bad_variant_access). Give one number and "
                    "set the others in MATLAB lines after the statement: options_.ms.ms_chain(1).regime(2).duration = 4;")
    return f"preprocessor failed:\n{res.stdout}\n{res.stderr}"


def svar_identification_lines(driver: str) -> list | None:
    """The lines the driver has for the ``svar_identification`` block (one per file): the JSON leaves out the lags of the restrictions."""
    at = driver.find("% SVAR IDENTIFICATION\n")
    if at < 0:
        return None
    lines = driver[at:].split("\n")[2:]
    n = next((i for i, line in enumerate(lines) if not re.match(r"options_\.ms\.(?:upper_cholesky|lower_cholesky|constants_exclusion|Qi|Ri|nlags)\b", line)),
             len(lines))
    return lines[:n]


def heterogeneity_lines(driver: str) -> list:
    """The driver's assignments to ``M_.heterogeneity(1)...`` and ``M_.heterogeneity_aggregates`` (some run over several lines), without
    the variances of the shocks; ``false`` where the driver looks for a generated file."""
    out, until = [], None
    for line in driver.split("\n"):
        if until is not None:
            out.append(line)
            if line.strip() == until:
                until = None
        elif re.match(r"M_\.(?:heterogeneity(?:\(\d+\)\.|_aggregates\b)|equations_tags\b)", line) and not re.match(r"M_\.heterogeneity\(\d+\)\.Sigma_e\(", line):
            out.append(re.sub(r"exist\(.*", "false;", line))
            text = line.rstrip()
            until = "};" if text.endswith("{") else "]);" if "int32([" in text and not text.endswith("]);") else None
    return out


def model_files(exe, expanded: str, stem: str, mod_dir: Path, extra_args=()) -> tuple[dict, dict]:
    """What Dynare's preprocessor writes in its full run (not with ``onlyjson``) and pydyn needs: the ``<name>/latex/*.tex`` files of
    the ``write_latex_*_model`` statements ({file name: text}) and the text of the generated MATLAB residual functions
    ``+<name>/static_resid_tt.m``, ``static_resid.m``, ``dynamic_resid_tt.m``, ``dynamic_resid.m`` ({name: text}).

    The JSON has the residuals as expression text without the preprocessor's temporary terms, and the printer drops the parentheses
    of a right operand of the same precedence (``a*(b*c)`` is printed ``a*b*c``), so evaluating the JSON text multiplies in another
    order than the MATLAB function Dynare runs, where ``b*c`` may be the temporary term ``T(5)``: the last bit of a residual differs,
    which decides a steady-state check at ``solve_tolf`` when the equation is a difference of numbers of order 1e13
    (estimation/hssmc/dsge_base_hssmc).  Run the preprocessor once more, in a scratch folder next to the .mod file, on the
    macro-expanded source, and keep the files; the scratch folder is removed.  Empty dicts if the second run fails."""
    import shutil
    import tempfile
    want_tex = bool(_LATEX_MODEL_STATEMENT.search(_blank_comments_and_strings(expanded)))
    scratch = Path(tempfile.mkdtemp(prefix=".pydyn_latex_", dir=mod_dir))
    try:
        (scratch / f"{stem}.mod").write_text(expanded)
        res = subprocess.run([exe, f"{stem}.mod", "language=matlab", "nolog", *extra_args], cwd=scratch, capture_output=True, text=True)
        if res.returncode != 0:
            return {}, {}
        out = scratch / stem / "latex"
        tex = {p.name: p.read_text() for p in sorted(out.glob("*.tex"))} if want_tex and out.is_dir() else {}
        mdir = scratch / f"+{stem}"
        mfiles = {n: (mdir / f"{n}.m").read_text() for n in RESID_M_NAMES if (mdir / f"{n}.m").is_file()}
        if "svar_identification" in expanded and (mdir / "driver.m").is_file():
            mfiles[SVAR_LINES] = svar_identification_lines((mdir / "driver.m").read_text(errors="replace"))
        if "heterogeneity_dimension" in expanded and (mdir / "driver.m").is_file():
            files = {f.stem: f.read_text(errors="replace") for f in sorted(mdir.glob("*.m")) if f.stem != "driver"}
            files["driver"] = "\n".join(heterogeneity_lines((mdir / "driver.m").read_text(errors="replace")))
            mfiles[HET_FILES] = files
        return tex, mfiles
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
        if "stof" in (res.stderr or "") + (res.stdout or ""):
            raise RuntimeError("the preprocessor of Dynare 7.2 cannot write the model as JSON, which pydyn needs: a model "
                               "equation has a number outside the range of a single-precision float (above about 3.4e38, or non-zero and below "
                               "1.2e-38 in absolute value, e.g. 1e-300; NumConstNode::writeJsonAST calls std::stof). Dynare itself accepts "
                               "the file. Give the number to a parameter (tiny = 1e-300;) and use the parameter in the equation")
        raise RuntimeError(failure_message(mod_file, res))
    out = mod_file.parent / mod_file.stem / "model" / "json"
    if not (out / "modfile.json").exists():
        raise RuntimeError(f"no JSON output in {out}")
    facts = {"homotopy_setup": homotopy_setup_flags(expanded) if expanded is not None else None,
             "shocks_surprise": shocks_surprise_flags(expanded) if expanded is not None else None,
             "bvar": bvar_arguments(expanded) if expanded is not None else None,
             "macro_options": list(extra_args)}           # -D/-I: later macro passes (pydyn.epilogue.macro_expanded_text) reuse them
    tex, mfiles = model_files(exe, expanded, mod_file.stem, mod_file.parent, extra_args) if expanded is not None else ({}, {})
    facts[SVAR_LINES] = mfiles.pop(SVAR_LINES, None)
    het = mfiles.pop(HET_FILES, None)
    (out / HET_M_FILE).unlink(missing_ok=True)
    if het:
        (out / HET_M_FILE).write_text(json.dumps(het))
    (out / MACRO_FACTS_FILE).write_text(json.dumps(facts))
    rm = out / RESID_M_FILE
    rm.unlink(missing_ok=True)
    if len(mfiles) == len(RESID_M_NAMES):
        rm.write_text(json.dumps(mfiles))
    lat = out / LATEX_DIR
    if lat.is_dir():
        shutil.rmtree(lat, ignore_errors=True)
    if tex:
        lat.mkdir()
        for k, v in tex.items():
            (lat / k).write_text(v)
    return out
