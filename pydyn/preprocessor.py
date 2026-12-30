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
import tempfile
import time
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
    mod_dir = mod_file.parent
    # Several processes may load one .mod file at once, and the preprocessor writes <name>/model/json in place.  So it never
    # runs there: the macro pass writes only the expanded source (``onlymacro``; the JSON drops
    # ``homotopy_setup(from_initval_to_endval)``), the run that writes the JSON works on that source in a folder of this run's
    # own, and the finished files replace the shared ones, one rename each.
    macro = mod_file.parent / f".pydyn_macro_{os.getpid()}_{uuid.uuid4().hex[:8]}.mod"
    scratch = Path(tempfile.mkdtemp(prefix=".pydyn_pre_", dir=mod_dir))
    try:
        res = subprocess.run([exe, mod_file.name, f"savemacro={macro.name}", "onlymacro", *extra_args], cwd=mod_dir,
                             capture_output=True, text=True)
        expanded = macro.read_text(errors="replace") if res.returncode == 0 and macro.is_file() else None
        if expanded is not None:
            shutil.copyfile(macro, scratch / mod_file.name)
            res = subprocess.run([exe, mod_file.name, "json=compute", "onlyjson", *extra_args], cwd=scratch,
                                 capture_output=True, text=True)
        if res.returncode != 0 or expanded is None:
            # the messages must give the user's own file and line numbers: what a run on the file itself says
            own = subprocess.run([exe, mod_file.name, "json=compute", "onlyjson", *extra_args], cwd=mod_dir,
                                 capture_output=True, text=True)
            res = own if own.returncode != 0 else res
            _stop(mod_file, res)
        made = scratch / mod_file.stem / "model" / "json"
        if not (made / "modfile.json").exists():
            raise RuntimeError(f"no JSON output of the preprocessor for {mod_file}:\n{res.stdout}\n{res.stderr}")
        _publish(mod_file, exe, expanded, made, extra_args)
    finally:
        macro.unlink(missing_ok=True)
        shutil.rmtree(scratch, ignore_errors=True)
    return mod_dir / mod_file.stem / "model" / "json"


def _stop(mod_file, res):
    if "stof" in (res.stderr or "") + (res.stdout or ""):
        raise RuntimeError("the preprocessor of Dynare 7.2 cannot write the model as JSON, which pydyn needs: a model "
                           "equation has a number outside the range of a single-precision float (above about 3.4e38, or non-zero and below "
                           "1.2e-38 in absolute value, e.g. 1e-300; NumConstNode::writeJsonAST calls std::stof). Dynare itself accepts "
                           "the file. Give the number to a parameter (tiny = 1e-300;) and use the parameter in the equation")
    raise RuntimeError(failure_message(mod_file, res))


def _replace(src: Path, dst: Path):
    """``os.replace``, again for a moment where the system refuses it while another process reads ``dst`` (Windows)."""
    for attempt in range(50):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


def _publish(mod_file: Path, exe: str, expanded: str, made: Path, extra_args):
    """Add pydyn's own files to the JSON of this run (in ``made``) and move everything into <name>/model/json."""
    facts = {"homotopy_setup": homotopy_setup_flags(expanded),
             "shocks_surprise": shocks_surprise_flags(expanded),
             "bvar": bvar_arguments(expanded),
             "macro_options": list(extra_args)}           # -D/-I: later macro passes (pydyn.epilogue.macro_expanded_text) reuse them
    tex, mfiles = model_files(exe, expanded, mod_file.stem, mod_file.parent, extra_args)
    facts[SVAR_LINES] = mfiles.pop(SVAR_LINES, None)
    het = mfiles.pop(HET_FILES, None)
    if het:
        (made / HET_M_FILE).write_text(json.dumps(het))
    (made / MACRO_FACTS_FILE).write_text(json.dumps(facts))
    if len(mfiles) == len(RESID_M_NAMES):
        (made / RESID_M_FILE).write_text(json.dumps(mfiles))
    if tex:
        (made / LATEX_DIR).mkdir()
        for k, v in tex.items():
            (made / LATEX_DIR / k).write_text(v)
    out = mod_file.parent / mod_file.stem / "model" / "json"
    out.mkdir(parents=True, exist_ok=True)
    names = {p.name for p in made.iterdir() if p.is_file()}
    for name in sorted(names):
        _replace(made / name, out / name)
    for name in ("steady_state_model.json", "params_derivs.json", "static_params_derivs.json", RESID_M_FILE, HET_M_FILE):
        if name not in names:                     # left by an earlier version of the file
            (out / name).unlink(missing_ok=True)
    lat = out / LATEX_DIR
    if tex:
        lat.mkdir(exist_ok=True)
        for k in tex:
            _replace(made / LATEX_DIR / k, lat / k)
    for p in list(lat.glob("*")) if lat.is_dir() else []:
        if p.name not in tex:
            p.unlink(missing_ok=True)
    if not tex:
        try:
            lat.rmdir()
        except OSError:
            pass
